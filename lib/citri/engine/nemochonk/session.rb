module Citri
  module Engine
    module NemoChonk
      # The chat in GPU memory, and others in ordinary memory. Reading a prompt starts from what is
      # already known of it. The attention caches are valid up to any earlier position, but the
      # recurrent state only where a copy was made: after the system prompt with the tools, and
      # before the last token of recent prompts.
      class Session
        CHECKPOINTS = 3
        GAIN = 256 # tokens that make another chat worth fetching, or this one worth keeping
        Chat = Struct.new(:ids, :state, :caches) do
          def bytes = (state + caches).flatten.sum(&:bytesize)
        end
        attr_reader :ids

        # room: how many bytes of memory may be taken now.
        def initialize(model, budget: 256 << 20, room: -> { budget })
          @model, @budget, @room = model, budget, room
          @ids, @checkpoints, @chats = [], {}, []
        end

        # Gives the memory of kept chats back when it is short, the oldest first.
        def spare
          forget(@chats.first) while @chats.any? && @room.call.negative?
        end

        # Makes the model ready to read ids[n..], of which there is at least one; returns n.
        def start(ids, reuse: true)
          spare
          common = reuse ? Session.common(@ids, ids) : 0
          known = known_until(common, ids.size)
          other = (@chats.select { |c| c.ids.size < ids.size && ids[0, c.ids.size] == c.ids }.max_by { |c| c.ids.size } if reuse)
          other = nil if other && other.ids.size < known + GAIN
          @chats.delete_if { |c| c.equal?(other) } # `keep` must not make room by forgetting this one
          keep if other || @ids.size - known > GAIN && common < @ids.size / 2
          return fetch(other) if other
          return known if known == @ids.size
          if known.zero?
            @model.reset
          else
            @model.import_state(known, @checkpoints.fetch(known))
          end
          forget_after(known)
          known
        end

        # Reads the prompt's tokens from `known` on, with a copy of the state at `prefix` (the end
        # of the system prompt) and before the last token. Yields the number of tokens of each batch.
        def read(ids, known, prefix: nil, &progress)
          stops = [prefix, ids.size - 1].compact.select { |n| n > known && n < ids.size }.uniq.sort
          [*stops, ids.size].each do |stop|
            append(ids[known...stop], &progress)
            known = stop
            checkpoint(prefix) if stop < ids.size
          end
        end

        def append(ids)
          @model.read(ids) do |part|
            @ids.concat(part)
            yield part.size if block_given?
          end
        end

        # Reads drafted tokens behind the chat. `accept` then says how many to keep.
        def check(tokens)
          @model.check(tokens)
          @checked = tokens
        end

        def accept(count)
          @model.accept(count)
          @ids.concat(@checked.first(count))
        end

        def self.common(a, b)
          n = [a.size, b.size].min
          return n if a[0, n] == b[0, n]
          (0...n).bsearch { |i| a[0..i] != b[0..i] }
        end

        private

        def known_until(common, size)
          return @ids.size if common == @ids.size && common < size
          @checkpoints.keys.select { |n| n <= common && n < size }.max || 0
        end

        def forget_after(count)
          @ids = @ids.first(count)
          @checkpoints.keys.each { |n| drop(n) if n > count }
        end

        # Gives the memory of a copy back at once, not when Ruby next looks for garbage, unless a kept chat uses it.
        def drop(count)
          state = @checkpoints.delete(count)
          state.flatten.each(&:clear) if @chats.none? { |c| c.state.equal?(state) }
        end

        def forget(chat)
          @chats.delete_if { |c| c.equal?(chat) }
          chat.caches.flatten.each(&:clear)
          chat.state.flatten.each(&:clear) if @checkpoints.each_value.none? { |state| state.equal?(chat.state) }
        end

        def checkpoint(prefix)
          recent = @checkpoints.keys.sort - [prefix]
          # When memory is short, the one that is made now has to do.
          recent.first([recent.size + 1 - (@room.call.positive? ? CHECKPOINTS - 1 : 1), 0].max).each { |n| drop(n) }
          @checkpoints[@ids.size] = @model.export_state
        end

        # Keeps the chat up to its last checkpoint: what was written after it is often sent back
        # in another form.
        def keep
          count = @checkpoints.keys.max or return
          return if count < GAIN
          forget(@chats.first) while @chats.any? && @room.call < size_of(count)
          return if @room.call < size_of(count)
          chat = Chat.new(@ids.first(count), @checkpoints[count], @model.export_caches(count))
          @chats.reject! { |c| c.ids.size <= count && chat.ids[0, c.ids.size] == c.ids }
          @chats << chat
          forget(@chats.first) while @chats.sum(&:bytes) > @budget
        end

        def size_of(count) = @checkpoints[count].flatten.sum(&:bytesize) + count * @model.bytes_per_token

        def fetch(chat)
          @model.import_caches(chat.caches)
          @model.import_state(chat.ids.size, chat.state)
          @checkpoints.delete_if { |_, state| state.equal?(chat.state) } # so that it is not cleared with the others
          forget_after(Session.common(@ids, chat.ids)) # what both begin with, such as the system prompt
          @ids = chat.ids.dup
          @checkpoints[@ids.size] = chat.state
          @ids.size
        end
      end
    end
  end
end
