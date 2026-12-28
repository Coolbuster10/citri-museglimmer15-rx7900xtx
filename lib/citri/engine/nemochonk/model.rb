require_relative 'graph'

module Citri
  module Engine
    module NemoChonk
      # The text model: tokens in, the greedy next token out.
      class Model
        attr_reader :graphs, :work, :position, :name

        def initialize(path, capacity, layers: nil, batch: 512, profile: false)
          @gguf = GGUF.new(path)
          @file = File.open(path, 'rb')
          @file.advise(:random)
          @embedding = @gguf.tensors.fetch('token_embd.weight')
          raise "unsupported #{@embedding.type} embedding" unless @embedding.type == 'BF16'
          @width, @capacity, @batch = @embedding.dims.first, capacity, batch
          @life = Compute::Lifetime.new
          @position = 0
          whole = layers.nil?
          layers ||= (0...@gguf.metadata.fetch('nemochonk.block_count')).to_a
          groups = Graph.split(@gguf, layers, capacity)
          @work = Work.new([batch, 1].max)
          @graphs = groups.each_with_index.map do |group, i|
            Graph.new(@gguf, group, capacity, @work, batch: batch, embed: whole && i.zero?, head: whole && i + 1 == groups.size)
          end
          @work.open(@life)
          @graphs.each { |g| g.open(@life, profile: profile) }
          @name = Compute.device_name(@work.ctx).to_s
        end

        # Reads tokens; the greedy token after the last one.
        def read(tokens)
          raise ArgumentError, 'the context is full' if @position + tokens.size > @capacity
          tokens.each_slice([@batch, 1].max) do |part|
            rows = part.map { |t| @file.pread(2 * @width, @embedding.offset + 2 * @width * t) }.join
            @work.arena[@graphs.first.embedding * 4, rows.bytesize] = rows
            run(part.size)
          end
          @work.arena[@graphs.last.token * 4, 4].unpack1('L')
        end

        # Runs the layers on `count` tokens whose input is in the working data.
        def run(count, batch: count > 1)
          @work.arena[0, 8] = [@position, count].pack('L2')
          Compute.check(Compute.run_chain(@graphs.map(&:ctx), @graphs.size, batch ? 1 : 0, !batch))
          @position += count
        end

        def reset
          @graphs.each(&:reset)
          @position = 0
        end

        def bytes = @work.bytes + @graphs.sum(&:bytes)
        def close = @life.close
      end
    end
  end
end
