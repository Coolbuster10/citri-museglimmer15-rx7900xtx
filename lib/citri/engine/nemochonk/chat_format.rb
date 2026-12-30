require 'json'
require_relative 'chat'

module Citri
  module Engine
    module NemoChonk
      # Chat writes the format of NemoChonk's template itself. Another file of the model can bring another
      # template, so this renders the file's own one for conversations of every kind that Chat knows, and
      # refuses the file unless both write the same. What a file may choose is how much it thinks by default.
      class ChatFormat
        SPECIALS = %w[[SYSTEM_PROMPT] [/SYSTEM_PROMPT] [AVAILABLE_TOOLS] [/AVAILABLE_TOOLS] [MODEL_SETTINGS] [/MODEL_SETTINGS]
                      [INST] [/INST] [THINK] [/THINK] [TOOL_CALLS] [ARGS] [TOOL_RESULTS] [/TOOL_RESULTS] </s>].freeze
        TOOLS = [
          {'type' => 'function', 'function' => {'name' => 'read_file', 'description' => "Reads <one> \"file\" & 'more', é", 'parameters' => {
            'type' => 'object', 'properties' => {'path' => {'type' => 'string', 'enum' => ['a', 'b']}, 'lines' => {'type' => 'integer', 'default' => 1.5}}}}},
          {'type' => 'function', 'function' => {'name' => 'now', 'strict' => true}}
        ].freeze
        CALLS = [['aaaaaaaaa', 'read_file', {'path' => "x\n y ", 'deep' => {'k' => [1, nil, true, 'é']}}], ['bbbbbbbbb', 'now', {}]].map do |id, name, arguments|
          {'id' => id, 'type' => 'function', 'function' => {'name' => name, 'arguments' => Chat.json(arguments)}}
        end.freeze
        user = {'role' => 'user', 'content' => " Hello, <b>é</b>\n "}
        answer = {'role' => 'assistant', 'content' => " Hi.\n", 'reasoning_content' => "\nHm. "}
        calling = {'role' => 'assistant', 'content' => '', 'reasoning_content' => 'Look.', 'tool_calls' => CALLS}
        results = [{'role' => 'tool', 'tool_call_id' => 'bbbbbbbbb', 'content' => 'two'}, {'role' => 'tool', 'tool_call_id' => 'aaaaaaaaa', 'content' => " one\n"}]
        parts = {'role' => 'user', 'content' => [{'type' => 'text', 'text' => 'See '}, {'type' => 'text', 'text' => "this\n"}]}
        # [messages, whether with tools]
        CONVERSATIONS = [
          [[user], false], [[user], true],
          [[{'role' => 'system', 'content' => " Be brief.\n"}, user, answer, user], false],
          [[user, answer, {'role' => 'system', 'content' => 'Now long.'}, user, user], true],
          [[user, answer.except('reasoning_content'), user, calling, *results], true],
          [[user, calling.merge('content' => ' Wait. '), *results, answer, user], true],
          [[parts, answer, answer, parts], false]
        ].freeze

        # The effort of requests that do not choose one.
        attr_reader :default

        def self.of(gguf, vocab) = new(gguf.metadata['tokenizer.chat_template'], check_tokens(gguf, vocab))

        def initialize(source, first_token)
          raise ArgumentError, 'the file has no chat template' unless source.is_a?(String) && !source.empty?
          @source, @begin = source, first_token
          @default = Chat::EFFORTS.find { |effort| own(*CONVERSATIONS.first, {}) == ours(*CONVERSATIONS.first, effort) } or raise ArgumentError, different(false, nil)
          CONVERSATIONS.each do |messages, tools|
            Chat::EFFORTS.each do |effort|
              raise ArgumentError, different(tools, effort) unless own(messages, tools, {'reasoning_effort' => effort}) == ours(messages, tools, effort)
            end
          end
        end

        # The engine finds these by their text, or counts on them. Returns the token that begins every text.
        def self.check_tokens(gguf, vocab)
          count, rows = gguf.metadata.dig('tokenizer.ggml.tokens', :array_length), gguf.tensors.fetch('token_embd.weight').dims.last
          raise ArgumentError, "the file has #{count} tokens for #{rows} rows of the model" unless count == rows
          names = Base::Vocab.specials(vocab).to_h { |id, text, _| [id, text] }
          known = names.invert
          missing = SPECIALS.reject { |text| known.key?(text) && Base::Vocab.tokens(vocab, text, true, false) == [known[text]] }
          raise ArgumentError, "the file's tokenizer lacks #{missing.join(', ')}" unless missing.empty?
          raise ArgumentError, "the file's tokenizer does not end an answer at </s>" unless Base::Vocab.eog?(vocab, known['</s>'])
          first = names[gguf.metadata['tokenizer.ggml.bos_token_id']].to_s
          raise ArgumentError, "the file's tokenizer does not begin a text with a token of its own" if first.empty? || Base::Vocab.tokens(vocab, 'a', true, true).first != known[first]
          first
        end
        private_class_method :check_tokens

        private

        # Without the token that begins every text, which the tokenizer adds.
        def own(messages, tools, options)
          Base::Template.render(@source, JSON.generate({'messages' => messages, 'add_generation_prompt' => true, 'bos_token' => @begin, 'eos_token' => '</s>',
                                                        **(tools ? {'tools' => TOOLS} : {}), **options})).delete_prefix(@begin)
        rescue ArgumentError => e
          "error: #{e.message.lines.first}"
        end

        def ours(messages, tools, effort)
          Chat.new(messages, tools: tools ? TOOLS : [], effort: effort).prompt.delete(Chat::OPEN + Chat::CLOSE).force_encoding('UTF-8')
        end

        def different(tools, effort)
          "the file's chat template writes another format than NemoChonk's (#{['with tools', 'without tools'][tools ? 0 : 1]}#{", reasoning_effort #{effort}" if effort})"
        end
      end
    end
  end
end
