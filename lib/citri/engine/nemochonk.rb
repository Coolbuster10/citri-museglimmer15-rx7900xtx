require 'citri/open_ai'
require_relative 'museglimmer15/rx7900xtx/chat'
require_relative 'nemochonk/model'
require_relative 'nemochonk/session'
require_relative 'nemochonk/sampling'
require_relative 'nemochonk/chat_format'
require_relative 'nemochonk/draft'
require_relative 'nemochonk/arguments'

module Citri
  module Engine
    module NemoChonk
      # NemoChonk Nano, text only, behind the OpenAI-compatible API of the citri core.
      class Service
        include Citri::OpenAI

        # Another chat is worth keeping only while this much memory stays available.
        KEEP_FREE = 1280 << 20
        def self.available = File.read('/proc/meminfo')[/^MemAvailable:\s+(\d+)/, 1].to_i << 10

        # How often a tool call that nobody could run is written again.
        REWRITES = 2

        attr_reader :model_id, :context_size, :default_seed, :max_output_tokens
        # budget: the most tokens of thinking, or nil. thinking: whether the answer begins in the middle of it.
        # tools: the schemas of the tools' arguments by name.
        Prepared = Struct.new(:ids, :sampling, :chat, :prefix, :budget, :thinking, :tools) do
          def prompt_tokens = ids.size
        end

        def initialize(path, context_size: 65_536, model_id: nil, reasoning: nil, chat_cache_mib: 256, draft: false)
          @draft = draft
          @context_size = context_size
          gguf = GGUF.new(path)
          metadata = gguf.metadata
          @model_id = model_id || metadata.fetch('general.name', File.basename(path, '.gguf'))
          @vocab = Base::Vocab.open(path)
          format = ChatFormat.of(gguf, @vocab)
          @reasoning = reasoning || format.default
          specials = Base::Vocab.specials(@vocab)
          @specials = specials.sort_by { |_, text, _| -text.bytesize }
          ids = specials.to_h { |id, text, _| [text, id] }
          @think, @end_think, @call, @arguments, @instruction, @end = %w[[THINK] [/THINK] [TOOL_CALLS] [ARGS] [INST] </s>].map { |name| ids.fetch(name) }
          @model = Model.new(gguf, context_size, check: draft)
          @session = Session.new(@model, budget: chat_cache_mib << 20, room: -> { Service.available - KEEP_FREE })
          @defaults = {temperature: metadata.fetch('general.sampling.temp', 1.0), top_p: metadata.fetch('general.sampling.top_p', 1.0),
                       min_p: metadata.fetch('general.sampling.min_p', 0.0), top_k: metadata.fetch('general.sampling.top_k', 0)}
        end

        # What the model would take, without taking it. Raises for anything in the file that could not be run.
        def self.check(path, context_size: 65_536, draft: false, **)
          gguf = GGUF.new(path)
          vocab = Base::Vocab.open(path)
          ChatFormat.of(gguf, vocab)
          work, graphs = Model.layout(gguf, context_size, check: draft)
          File.open(path, 'rb') { |io| graphs.each { |graph| graph.check_halves(io) } }
          {gpu_bytes: work.bytes + graphs.sum(&:bytes), bytes_per_token: Graph::CACHED}
        ensure
          Base::Vocab.close(vocab) if vocab
        end

        def close
          Base::Vocab.close(@vocab)
          @model.close
        end

        def properties
          {model_path: File.basename(@model.gguf.path), modalities: {vision: false, audio: false, video: false},
           chat_template: @model.gguf.metadata['tokenizer.chat_template'],
           chat_template_caps: {reasoning_effort_levels: Chat::EFFORTS},
           default_generation_settings: {n_ctx: @context_size, params: @defaults.merge(reasoning_effort: @reasoning, seed: -1, n_predict: -1)}}
        end

        def prepare(request)
          data = request.data
          options = request.sampling.dup
          OpenAI.note_once('reasoning_temperature is not supported and ignored') if options.delete(:reasoning_temperature)
          sampling = Sampling.new(**@defaults, **options)
          unless request.chat
            text = data['prompt']
            raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
            return Prepared.new(Base::Vocab.tokens(@vocab, text), sampling, false)
          end
          budget = data['thinking_budget_tokens'] || -1
          raise ArgumentError, 'thinking_budget_tokens must be an integer of at least -1' unless budget.is_a?(Integer) && budget >= -1
          chat = chat_of(request)
          ids = Base::Chat.tokens(@vocab, @specials, chat.prompt)
          Prepared.new(ids, sampling, true, ids.index(@instruction)&.succ, (budget unless budget == -1), chat.thinking?, chat.schemas)
        end

        def continues_messages? = true

        def render(request) = chat_of(request).prompt.delete(Chat::OPEN + Chat::CLOSE).force_encoding('UTF-8')

        def tokenize(text, special:, parse:) = Base::Vocab.tokens(@vocab, text, parse, special)

        def detokenize(ids)
          size = @model.gguf.tensors.fetch('token_embd.weight').dims.last
          raise ArgumentError, 'expected token ids of this model' unless ids.all? { |id| id < size }
          names = @specials.to_h { |id, text, _| [id, text] }
          ids.map { |id| (names[id] || Base::Vocab.piece(@vocab, id)).b }.join.force_encoding('UTF-8').scrub
        end

        def complete(prepared, request, limit, timings, &emit)
          reader = Reader.new(request.stops, &emit)
          reader.switch(:reasoning_content) if (thinking = prepared.thinking)
          thought = 0
          rng = Random.new(request.seed)
          ids = prepared.ids
          known = @session.start(ids, reuse: request.reuse)
          timings.start_prompt(ids.size - known, known)
          @session.read(ids, known, prefix: prepared.prefix) { |count| timings.advance_prompt(count) }
          timings.finish_prompt
          recent = ids.last(Sampling::PENALTY_WINDOW)
          finish = 'length'
          text = Continuation.new(@session, (Draft.new(ids) if @draft))
          row = 0
          written = [] # since the prompt
          sampling = prepared.sampling
          rule = Rule.new(rule_tokens, prepared.tools || {}) if prepared.chat
          call = nil # where the current tool call begins in `written`
          rewrites = 0
          while timings.predicted_n < limit
            id = if thinking && prepared.budget && thought >= prepared.budget
                   @end_think # room for the answer
                 else
                   sampling.greedy? ? @model.greedy(row) : sampling.draw(@model.candidates(row), recent, rng)
                 end
            if rule && !(rule.free? && id != @call) && !(following = rule.after(id))
              id = allowed(rule, row, sampling, recent, rng)
              following = id && rule.after(id)
            end
            rule = following if following
            thought += 1 if thinking
            thinking = id == @think || thinking && id != @end_think && id != @call
            timings.record_token
            @session.spare if (timings.predicted_n % 32).zero?
            call = written.size if id == @call
            if id && (Base::Vocab.eog?(@vocab, id) || !write(reader, id, prepared.chat))
              finish = 'stop'
              break
            end
            if id.nil? || rule&.done? && call && !reader.end_call
              # Nobody could run this call. It is written again from its start, and neither shown nor repaired.
              raise AnswerFailed, UNUSABLE if (rewrites += 1) > REWRITES
              warn "nemochonk: a tool call could not be used and is written again (#{rewrites} of #{REWRITES})"
              text.finish
              written = written.first(call + 1)
              ids = prepared.ids + written
              reader.drop_call
              reader.switch(:name)
              @session.read(ids, @session.start(ids), prefix: prepared.prefix)
              text = Continuation.new(@session, (Draft.new(ids) if @draft))
              row = 0
              recent = ids.last(Sampling::PENALTY_WINDOW)
              rule = Rule.new(rule_tokens, prepared.tools).after(@call)
              sampling = Sampling.new(**@defaults) if sampling.greedy? # which would write the same again
              next
            end
            call, rewrites, sampling = nil, 0, prepared.sampling if call && rule.done?
            written << id
            recent = [*recent, id].last(Sampling::PENALTY_WINDOW)
            row = text.next(id, limit - timings.predicted_n) if timings.predicted_n < limit
          end
          reader.finish
          finish == 'stop' && reader.calls.positive? ? 'tool_calls' : finish
        rescue Model::GPUFailure => e
          # Nobody can use this process any more. AIMD reports that it ended.
          warn "nemochonk: the GPU failed: #{e.message}"
          Thread.new { sleep 1; exit!(1) }
          text = nil
          raise
        ensure
          text&.finish # also when nobody reads the answer any more
          warn "nemochonk: #{text.accepted} of #{text.checked} drafted tokens were right" if text&.checked&.positive?
        end

        private

        def chat_of(request)
          data = request.data
          settings = data.fetch('chat_template_kwargs', nil) || {}
          raise ArgumentError, 'expected a chat_template_kwargs object' unless settings.is_a?(Hash)
          settings = settings.compact
          # The model's template keeps earlier thoughts whatever preserve_thinking says.
          (settings.keys - %w[reasoning_effort preserve_thinking tools]).each { |name| OpenAI.note_once("chat_template_kwargs #{name.inspect} is not supported and ignored") }
          Chat.new(data['messages'], tools: data['tools'], tool_choice: data['tool_choice'], resume: data['continue_final_message'], shown: settings['tools'],
                   effort: effort(data['reasoning_effort'] || settings['reasoning_effort']))
        end

        NEAREST_EFFORT = {'none' => 'low', 'off' => 'low', 'minimal' => 'low', 'medium' => 'high', 'xhigh' => 'max'}.freeze

        def effort(asked)
          return asked || @reasoning if asked.nil? || Chat::EFFORTS.include?(asked)
          level = NEAREST_EFFORT.fetch(asked, @reasoning)
          OpenAI.note_once("reasoning_effort #{asked.inspect} is not possible, #{level || 'the default'} is used")
          level
        end

        UNUSABLE = 'The model tried to use a tool, but wrote a call that cannot be run, three times in a row. Nothing was run. Ask it to try again.'.freeze

        # One of the likeliest tokens that may stand here. Nil if none of the candidates may: a guess could make a call that the model did not mean.
        def allowed(rule, row, sampling, recent, rng)
          fitting = @model.candidates(row).lazy.select { |id, _| rule.after(id) }.first(Sampling::PENALTY_WINDOW)
          return @end if fitting.empty? && !rule.inside?
          sampling.draw(fitting, recent, rng) unless fitting.empty?
        end

        def rule_tokens
          @rule_tokens ||= Rule::Tokens.new(@call, @arguments, @specials.to_h { |id, _, _| [id, true] }, ->(id) { Base::Vocab.piece(@vocab, id) },
                                            ->(id) { Base::Vocab.eog?(@vocab, id) })
        end

        def write(reader, id, chat)
          case (id if chat)
          when @think then reader.switch(:reasoning_content)
          when @end_think then reader.switch(:content)
          when @call then reader.switch(:name)
          when @arguments then reader.switch(:arguments)
          else reader.write(Base::Vocab.piece(@vocab, id))
          end
        end

        # Sorts the model's text into the API's fields.
        class Reader
          attr_reader :calls

          def initialize(stops, &emit)
            @stops, @emit, @calls = stops, emit, 0
            @name = @arguments = nil
            @field = :content
          end

          # Another field begins. False if a stop sequence ended the answer.
          def switch(field)
            return true if field == :arguments && @field != :name
            finish unless field == :arguments
            @field = field
            @name = +''.b if field == :name
            @arguments = +''.b if field == :arguments
            true
          end

          def write(bytes)
            case @field
            when :name then @name << bytes
            when :arguments then @arguments << bytes
            else return (@output ||= output(@field)).write(bytes)
            end
            true
          end

          # What is left of an unfinished call is dropped: it cannot be run, and it is not meant for the reader of the chat.
          def finish
            @output&.finish
            @output = nil
            drop_call
          end

          # Sends the call that is now complete. False if nobody could run it.
          def end_call
            name, arguments = [@name, @arguments || ''.b].map { |s| s.dup.force_encoding('UTF-8').scrub }
            call = Chat.call(name, arguments) or return false
            @emit.call(:tool_calls, [call.merge(index: @calls)])
            @calls += 1
            drop_call
            true
          end

          def drop_call
            @name = @arguments = nil
            @field = :content
          end

          private

          def output(field) = Citri::OpenAI::Output.new(@stops) { |text| @emit.call(field, text) }
        end
      end
    end
  end
end
