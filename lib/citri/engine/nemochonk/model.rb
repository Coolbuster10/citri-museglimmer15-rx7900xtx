require_relative 'graph'

module Citri
  module Engine
    module NemoChonk
      # The whole text model: one token in, the greedy next token out.
      class Model
        attr_reader :graphs, :position, :name

        def initialize(path, capacity, profile: false)
          @gguf = GGUF.new(path)
          @file = File.open(path, 'rb')
          @file.advise(:random)
          @embedding = @gguf.tensors.fetch('token_embd.weight')
          raise "unsupported #{@embedding.type} embedding" unless @embedding.type == 'BF16'
          @width = @embedding.dims.first
          @life = Compute::Lifetime.new
          @position = 0
          groups = Graph.split(@gguf, (0...@gguf.metadata.fetch('nemochonk.block_count')).to_a, capacity)
          @graphs = []
          groups.each_with_index do |layers, i|
            graph = Graph.new(@gguf, layers, capacity, head: i + 1 == groups.size)
            @graphs << graph.open(parent: @graphs.first&.ctx, previous: @graphs.last, profile: profile, lifetime: @life)
          end
          @name = Compute.device_name(@graphs.first.ctx).to_s
        end

        def step(token)
          row = @file.pread(2 * @width, @embedding.offset + 2 * @width * token).unpack('v*').map { |x| x << 16 }.pack('L*')
          first = @graphs.first
          first.arena[first.streams * 4, 12 * @width] = row * 3
          at = [@position].pack('L')
          @graphs.each { |g| g.arena[g.position * 4, 4] = at }
          Compute.check(Compute.run_chain(@graphs.map(&:ctx), @graphs.size, 0, true))
          @position += 1
          last = @graphs.last
          last.arena[last.token * 4, 4].unpack1('L')
        end

        def reset
          @graphs.each(&:reset)
          @position = 0
        end

        def bytes = @graphs.sum(&:bytes)
        def close = @life.close
      end
    end
  end
end
