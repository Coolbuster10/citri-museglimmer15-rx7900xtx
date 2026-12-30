require 'json'
require 'securerandom'

module Citri
  module Engine
    module NemoChonk
      # Chats in the format of the model's own template (tokenizer.chat_template), and the
      # function calls it writes: [TOOL_CALLS]name[ARGS]{json}.
      class Chat
        EFFORTS = %w[low high max].freeze
        ROLES = %w[system developer user assistant tool].freeze
        # Message text is marked with bytes that valid UTF-8 never contains, so that the names of
        # control tokens in it stay text (Vocab's tokenizer helper reads these marks).
        OPEN = "\xFF".b.freeze
        CLOSE = "\xFE".b.freeze

        # shown: the tools that the prompt describes, if not all that may be called.
        def initialize(messages, tools: [], tool_choice: 'auto', effort: nil, resume: false, shown: nil)
          raise ArgumentError, 'messages must be a nonempty array' unless messages.is_a?(Array) && !messages.empty?
          raise ArgumentError, 'tool_choice must be auto or none, a tool call cannot be forced' unless ['auto', 'none', nil].include?(tool_choice)
          raise ArgumentError, 'tools must be an array' unless tools.nil? || tools.is_a?(Array)
          @effort = effort || 'high'
          raise ArgumentError, "reasoning_effort must be one of #{EFFORTS.join(', ')}" unless EFFORTS.include?(@effort)
          @tools = tool_choice == 'none' ? [] : (tools || []).map { |tool| specification(tool) }
          @shown = shown.is_a?(Array) && !@tools.empty? ? shown.map { |tool| specification(tool) } : @tools
          @messages = messages.each do |m|
            raise ArgumentError, 'invalid chat message' unless m.is_a?(Hash) && ROLES.include?(m['role'])
          end
          @resume = resume
          return unless resume
          unless @messages.last['role'] == 'assistant' && (@messages.last['tool_calls'] || []).empty?
            raise ArgumentError, 'only the text of an assistant message can be continued'
          end
        end

        # The schemas of the tools' arguments by name.
        def schemas = @tools.to_h { |tool| tool['function'].values_at('name', 'parameters') }

        # Whether the message to continue ends while the model was still thinking.
        def thinking?
          return false unless @resume
          m = @messages.last
          [nil, '', []].include?(m['content']) && ![nil, ''].include?(m['reasoning_content'] || m['reasoning'])
        end

        # The prompt without the token that begins every text, which the tokenizer adds.
        def prompt
          out = +''.b
          calls, results = [], []
          first_user = true
          state = nil
          @messages.each_with_index do |m, i|
            role = role_of(m)
            first = i.zero? || role_of(@messages[i - 1]) != role
            last = i + 1 == @messages.size || role_of(@messages[i + 1]) != role
            state = {text: false} if first || role == 'system'
            case role
            when 'system' then out << '[SYSTEM_PROMPT]' << content(m, state) << '[/SYSTEM_PROMPT]'
            when 'user'
              out << settings if first_user
              first_user = false
              out << '[INST]' if first
              out << content(m, state)
              out << '[/INST]' if last
            when 'assistant'
              reasoning = m['reasoning_content'] || m['reasoning']
              if reasoning && reasoning != ''
                out << '[THINK]' << mark(reasoning)
                out << '[/THINK]' unless thinking? && i + 1 == @messages.size
                state[:text] = false
              end
              out << content(m, state)
              calls = [] if first
              calls += list(m['tool_calls'], 'tool_calls')
              if last
                calls.each { |call| out << render_call(call) }
                out << '</s>' unless @resume && i + 1 == @messages.size
              end
            when 'tool'
              results << m
              next unless last
              ids = calls.map { |c| c['id'] }
              ordered = ids.compact.flat_map { |id| results.select { |r| r['tool_call_id'] == id } }
              ordered += results.reject { |r| r['tool_call_id'] && ids.include?(r['tool_call_id']) }
              ordered.each { |r| out << '[TOOL_RESULTS]' << content(r, {text: false}) << '[/TOOL_RESULTS]' }
              calls, results = [], []
            end
          end
          out
        end

        # A call the model wrote, as the API returns it, or nil if its arguments are no JSON object.
        def self.call(name, arguments)
          name = name.strip
          return if name.empty? || !JSON.parse(arguments).is_a?(Hash)
          {id: SecureRandom.alphanumeric(9), type: 'function', function: {name: name, arguments: arguments.strip}}
        rescue JSON::ParserError
          nil
        end

        # JSON as the template's tojson writes it.
        def self.json(value)
          case value
          when Hash then "{#{value.map { |k, v| "#{JSON.generate(k.to_s)}: #{json(v)}" }.join(', ')}}"
          when Array then "[#{value.map { |v| json(v) }.join(', ')}]"
          else JSON.generate(value)
          end
        end

        private

        def role_of(m) = m['role'] == 'developer' ? 'system' : m['role']

        def specification(tool)
          f = tool['function'] if tool.is_a?(Hash) && tool['type'] == 'function'
          raise ArgumentError, 'expected a function tool definition' unless f.is_a?(Hash) && f['name'].is_a?(String) && !f['name'].empty?
          {'type' => 'function', 'function' => {'name' => f['name'], 'description' => f['description'] || '', 'parameters' => f['parameters'] || {}}}
        end

        def settings
          tools = @shown.empty? ? '' : "[AVAILABLE_TOOLS]#{mark(Chat.json(@shown))}[/AVAILABLE_TOOLS]".b
          (+tools).b << "[MODEL_SETTINGS]#{Chat.json({'reasoning_effort' => @effort})}[/MODEL_SETTINGS]"
        end

        def content(message, state)
          separator = state[:text] ? "\n\n" : ''
          body = message['content']
          case body
          when nil, '', [] then return ''.b
          when String
            state[:text] = true
            return mark(separator + body)
          when Array then nil
          else raise ArgumentError, 'expected message text'
          end
          body.each_with_object(+''.b) do |part, out|
            raise ArgumentError, 'expected a content part' unless part.is_a?(Hash)
            case part['type']
            when 'text'
              next if part['text'].nil? || part['text'] == ''
              out << mark(separator + checked(part['text']))
              separator = ''
              state[:text] = true
            when 'thinking'
              raise ArgumentError, 'thinking belongs to the assistant' unless message['role'] == 'assistant'
              out << '[THINK]' << mark(part['thinking'])
              out << '[/THINK]' unless part['closed'] == false
              separator = ''
              state[:text] = false
            else raise ArgumentError, 'this engine reads text only'
            end
          end
        end

        def render_call(call)
          f = call['function'] if call.is_a?(Hash)
          raise ArgumentError, 'expected a function call' unless f.is_a?(Hash) && f['name'].is_a?(String)
          arguments = f['arguments']
          arguments = Chat.json(arguments || {}) unless arguments.is_a?(String) && arguments != ''
          '[TOOL_CALLS]'.b << mark(f['name']) << '[ARGS]' << mark(arguments)
        end

        def list(value, name)
          raise ArgumentError, "#{name} must be an array" unless value.nil? || value.is_a?(Array)
          value || []
        end

        def checked(text)
          raise ArgumentError, 'expected message text' unless text.is_a?(String)
          text = text.dup.force_encoding('UTF-8')
          text.valid_encoding? ? text : text.scrub
        end

        def mark(text) = OPEN + checked(text).b + CLOSE
      end
    end
  end
end
