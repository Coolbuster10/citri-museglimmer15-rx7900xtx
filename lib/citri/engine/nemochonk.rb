require 'citri/open_ai'
require_relative 'museglimmer15/rx7900xtx/chat'
require_relative 'nemochonk/model'
require_relative 'nemochonk/session'
require_relative 'nemochonk/sampling'
require_relative 'nemochonk/chat'
require_relative 'nemochonk/draft'

module Citri
  module Engine
    module NemoChonk
      # NemoChonk Nano, text only, behind the OpenAI-compatible API of the citri core.
      class Service
        include Citri::OpenAI

        # Another chat is worth keeping only while this much memory stays available.
        KEEP_FREE = 1280 << 20
        def self.available = File.read('/proc/meminfo')[/^MemAvailable:\s+(\d+)/, 1].to_i << 10

        attr_reader :model_id, :context_size, :default_seed, :max_output_tokens
        Prepared = Struct.new(:ids, :sampling, :chat, :prefix) do
          def prompt_tokens = ids.size
        end

        def initialize(path, context_size: 65_536, model_id: nil, reasoning: nil, chat_cache_mib: 256, draft: false)
          @reasoning = reasoning
          @draft = draft
          @model = Model.new(path, context_size, check: draft)
          @context_size = context_size
          metadata = @model.gguf.metadata
          @model_id = model_id || metadata.fetch('general.name', File.basename(path, '.gguf'))
          @vocab = Base::Vocab.open(path)
          specials = Base::Vocab.specials(@vocab)
          @specials = specials.sort_by { |_, text, _| -text.bytesize }
          ids = specials.to_h { |id, text, _| [text, id] }
          @think, @end_think, @call, @arguments, @instruction = %w[[THINK] [/THINK] [TOOL_CALLS] [ARGS] [INST]].map { |name| ids.fetch(name) }
          @session = Session.new(@model, budget: chat_cache_mib << 20, room: -> { Service.available - KEEP_FREE })
          @defaults = {temperature: metadata.fetch('general.sampling.temp', 1.0), top_p: metadata.fetch('general.sampling.top_p', 1.0),
                       min_p: metadata.fetch('general.sampling.min_p', 0.0), top_k: metadata.fetch('general.sampling.top_k', 0)}
        end

        def close
          Base::Vocab.close(@vocab)
          @model.close
        end

        def properties
          {model_path: File.basename(@model.gguf.path), modalities: {vision: false, audio: false, video: false},
           chat_template: @model.gguf.metadata['tokenizer.chat_template'],
           chat_template_caps: {reasoning_effort_levels: Chat::EFFORTS},
           default_generation_settings: {n_ctx: @context_size, params: @defaults.merge(reasoning_effort: @reasoning || 'high', seed: -1, n_predict: -1)}}
        end

        def prepare(request)
          data = request.data
          options = request.sampling.dup
          options.delete(:reasoning_temperature)
          sampling = Sampling.new(**@defaults, **options)
          unless request.chat
            text = data['prompt']
            raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
            return Prepared.new(Base::Vocab.tokens(@vocab, text), sampling, false)
          end
          settings = data.fetch('chat_template_kwargs', nil) || {}
          raise ArgumentError, 'expected a chat_template_kwargs object' unless settings.is_a?(Hash)
          chat = Chat.new(data['messages'], tools: data['tools'], tool_choice: data['tool_choice'],
                          effort: data['reasoning_effort'] || settings['reasoning_effort'] || @reasoning)
          ids = Base::Chat.tokens(@vocab, @specials, chat.prompt)
          Prepared.new(ids, sampling, true, ids.index(@instruction)&.succ)
        end

        def complete(prepared, request, limit, timings, &emit)
          reader = Reader.new(request.stops, &emit)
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
          while timings.predicted_n < limit
            id = prepared.sampling.greedy? ? @model.greedy(row) : prepared.sampling.draw(@model.candidates(row), recent, rng)
            timings.record_token
            if Base::Vocab.eog?(@vocab, id) || !write(reader, id, prepared.chat)
              finish = 'stop'
              break
            end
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

          def finish
            @output&.finish
            @output = nil
            return unless @name
            name, arguments = [@name, @arguments || ''.b].map { |s| s.dup.force_encoding('UTF-8').scrub }
            if (call = Chat.call(name, arguments))
              @emit.call(:tool_calls, [call.merge(index: @calls)])
              @calls += 1
            else
              # Not a call that anyone could run, so the reader of the chat gets to see it.
              @emit.call(:content, "#{name}#{arguments}")
            end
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
