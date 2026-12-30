require_relative 'graph'

module Citri
  module Engine
    module NemoChonk
      # The text model: tokens in, the likeliest next tokens out.
      class Model
        # After one, what is in GPU memory cannot be trusted.
        GPUFailure = Class.new(StandardError)
        BATCHES = [128, 256].freeze
        # A batch of fewer tokens takes longer than the same tokens one at a time, or than
        # batches of the size before.
        WORTH = {128 => 10, 256 => 160}.freeze
        attr_reader :graphs, :work, :position, :name, :gguf, :capacity

        def initialize(path, capacity, layers: nil, batches: BATCHES, check: false, tally: false, profile: false)
          @gguf = path.is_a?(GGUF) ? path : GGUF.new(path)
          path = @gguf.path
          @file = File.open(path, 'rb')
          @file.advise(:random)
          @embedding = @gguf.tensors.fetch('token_embd.weight')
          @width, @capacity, @batches = @embedding.dims.first, capacity, batches
          @life = Compute::Lifetime.new
          @position = 0
          @work, @graphs = Model.layout(@gguf, capacity, layers: layers, batches: batches, check: check, tally: tally)
          @work.open(@life)
          @graphs.each { |g| g.open(@life, profile: profile) }
          @graphs.each do |g|
            g.load
            GC.start # the buffers, since memory is short
          end
          @name = Compute.device_name(@work.ctx).to_s
        end

        # The working data and the graphs, which take no GPU memory yet. Raises for a file that the kernels cannot read.
        def self.layout(gguf, capacity, layers: nil, batches: BATCHES, check: false, tally: false)
          type = gguf.tensors.fetch('token_embd.weight').type
          raise ArgumentError, "unsupported #{type} embedding" unless type == 'BF16'
          whole = layers.nil?
          layers ||= (0...gguf.metadata.fetch('nemochonk.block_count') - gguf.metadata.fetch('nemochonk.nextn_predict_layers', 0)).to_a
          groups = Graph.split(gguf, layers, capacity)
          make = lambda do |work|
            groups.each_with_index.map do |group, i|
              Graph.new(gguf, group, capacity, work, batches: batches, embed: whole && i.zero?, head: whole && i + 1 == groups.size, check: check, tally: tally)
            end
          end
          work = Work.fit(batches.max || 1, &make)
          [work, make.(work)]
        end

        # How many of `count` waiting tokens to read at once.
        def self.batch_size(count, batches = BATCHES)
          size = batches.reverse.find { |b| count >= [WORTH.fetch(b), b].min }
          size ? [size, count].min : 1
        end

        # Reads tokens, yielding after each batch how many it had; the greedy token after the last.
        def read(tokens)
          raise ArgumentError, 'the context is full' if @position + tokens.size > @capacity
          at = 0
          while at < tokens.size
            part = tokens[at, Model.batch_size(tokens.size - at, @batches)]
            embed(part)
            run(part.size)
            at += part.size
            yield part if block_given?
          end
          greedy
        end

        # Reads up to Graph::CHECK tokens with exactly the results they have one at a time. `row` of
        # `greedy` and `candidates` is then the token's place. `accept` must follow.
        def check(tokens)
          raise ArgumentError, 'the context is full' if @position + tokens.size > @capacity
          embed(tokens)
          submit(tokens.size, 1 + @batches.size)
        end

        # The first `count` tokens of the last check were right: the state moves past them. The
        # attention caches need no undoing, since nothing reads them beyond the position.
        def accept(count)
          submit(count, 2 + @batches.size)
          @position += count
        end

        def greedy(row = 0) = @work.arena[candidate_offset(row) + 4, 4].unpack1('L')

        # Up to Graph::CANDIDATES pairs of token and logit after the last token, the likeliest first.
        def candidates(row = 0)
          count = @work.arena[candidate_offset(row), 4].unpack1('L')
          @work.arena[candidate_offset(row) + 8, 8 * count].unpack('Le' * count).each_slice(2).sort_by { |id, logit| [-logit, id] }
        end

        # Runs the layers on `count` tokens whose input is in the working data.
        def run(count, batch: count > 1)
          submit(count, batch ? 1 + @batches.index { |b| b >= count } : 0)
          @position += count
        end

        def reset
          @graphs.each(&:reset)
          @position = 0
        end

        def export_state = @graphs.map(&:export_state)
        def export_caches(count) = @graphs.map { |g| g.export_caches(count) }
        def import_caches(data) = @graphs.zip(data) { |g, part| g.import_caches(part) }

        def import_state(position, data)
          @graphs.zip(data) { |g, part| g.import_state(part) }
          @position = position
        end

        def bytes_per_token = Graph::CACHED
        def bytes = @work.bytes + @graphs.sum(&:bytes)
        def close = @life.close

        private

        def embed(tokens)
          rows = tokens.map { |t| @file.pread(2 * @width, @embedding.offset + 2 * @width * t) }.join
          @work.arena[@graphs.first.embedding * 4, rows.bytesize] = rows
        end

        def submit(count, mode)
          @work.arena[0, 8] = [@position, count].pack('L2')
          Compute.check(Compute.run_chain(@graphs.map(&:ctx), @graphs.size, mode, mode.zero?))
        rescue RuntimeError => e
          raise GPUFailure, e.message
        end

        def candidate_offset(row) = (@work[:candidates, 2 + 2 * Graph::CANDIDATES] + row * (2 + 2 * Graph::CANDIDATES)) * 4
      end
    end
  end
end
