require_relative '../museglimmer15/rx7900xtx/compute'
require_relative '../museglimmer15/rx7900xtx/gguf'
require_relative '../museglimmer15/rx7900xtx/weights'

module Citri
  module Engine
    module NemoChonk
      Base = MuseGlimmer15::RX7900XTX
      Compute = Base::Compute
      Weights = Base::Weights
      GGUF = Base::GGUF

      # Consecutive layers in one Vulkan buffer, which the file is read into and the shaders
      # read from: there is no second copy of the weights. The three residual streams come from
      # the previous group and go to the next one.
      class Graph
        MIXED = 16_896 # channels of a delta layer's query, three keys and three values
        HEADS = 24     # delta heads
        SPARSE = 2048  # positions that attention reads at most
        PARTS = 16
        RING = 4
        TILED = %w[IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS Q8_0].freeze
        PLAIN = %w[IQ1_S IQ1_M].freeze
        attr_reader :ctx, :arena, :layers, :state

        # Layers per group: a storage buffer holds less than 4 GiB.
        def self.split(model, layers, capacity, limit: 4_000_000_000)
          groups, bytes = [[]], 0
          layers.each do |l|
            size = model.tensors.each_value.sum { |t| t.name.start_with?("blk.#{l}.") ? stored_bytes(t) : 0 } + capacity * 1280 + 1_000_000
            if bytes + size > limit
              groups << []
              bytes = 0
            end
            groups.last << l
            bytes += size
          end
          groups
        end

        def self.stored_bytes(t) = Weights.row_size(t) * t.dims.drop(1).reduce(1, :*)

        def initialize(model, layers, capacity, first: true, head: false)
          @model, @layers, @capacity, @head = model, layers, capacity, head
          @words = 0
          @weights, @kernels, @steps, @state, @constants = [], {}, [], [], {}
          @tables = File.binread(File.join(Base::ROOT, 'build/iq-tables.bin'))
          @table = reserve(@tables.bytesize / 4)
          @width = meta('embedding_length')
          @eps = bits(meta('attention.layer_norm_rms_epsilon'))
          @layer_eps = bits(meta('attention.layer_norm_epsilon'))
          @position = reserve(1)
          @streams = reserve(3 * @width)
          @read = reserve(2 * @width)
          @quant = reserve(2 * @width / 32 * 10)
          @sums = reserve(256)
          layers.each_with_index { |l, i| build_layer(l, layers[i + 1], i.zero?) }
          build_head if head
        end

        attr_reader :position, :streams, :token

        def bytes = @words * 4

        def open(parent: nil, previous: nil, profile: false, lifetime:)
          @ctx = Compute.create(bytes, File.binread(kernel_path('square')), parent, profile ? 1 : 0, 0, 0, 0, nil, true)
          lifetime.defer { Compute.free(@ctx) }
          @arena = Compute.mapped(@ctx)
          @kernels.each_key do |name, *constants|
            code = File.binread(kernel_path(name))
            Compute.check(Compute.add_wave32_variant(@ctx, code, code.bytesize, constants.size, constants.pack('L*')))
          end
          load_weights
          Compute.link(@ctx, previous.ctx, @streams * 4, previous.streams * 4, 3 * @width * 4) if previous
          @steps.each do |kernel, groups, params, joined|
            x, y, z = groups
            Compute.public_send(joined ? :record_grid : :record_grid_unjoined, @ctx, @kernels.fetch(kernel) + 1,
                                (params + [0] * (16 - params.size)).pack('L16'), x, y || 1, z || 1)
          end
          Compute.check(Compute.finish(@ctx))
          self
        end

        def reset
          @state.each { |offset, words| @arena[offset * 4, words * 4] = "\0" * (words * 4) }
        end

        # GPU milliseconds of the last run by kernel, when opened with profile.
        def times
          buffer = "\0" * (8 * @steps.size)
          count = Compute.last_times(@ctx, buffer, @steps.size)
          sums = Hash.new(0.0)
          buffer.unpack('d*').first(count).each_with_index { |ms, i| sums[@steps[i][4]] += ms }
          sums
        end

        private

        def meta(key) = @model.metadata.fetch("nemochonk.#{key}")
        def bits(x) = [x].pack('e').unpack1('L<')
        def kernel_path(name) = File.join(Base::ROOT, "build/nemo/#{name}.spv")

        def reserve(words)
          @words = (@words + 63) & ~63
          offset = @words
          @words += words
          raise RangeError, 'group exceeds a storage buffer' if @words >= 2**30
          offset
        end

        # A buffer that every layer of the group reuses.
        def scratch(name, words) = (@scratch ||= {})[name] ||= reserve(words)

        def keep(words)
          offset = reserve(words)
          @state << [offset, words]
          offset
        end

        # Dispatches of one stage do not read each other's results; its last one ends with a barrier.
        def stage(*dispatches)
          dispatches = dispatches.compact
          dispatches.each_with_index { |d, i| @steps << [d[0], d[1], d[2], i + 1 == dispatches.size, d[3]] }
        end

        def run(kernel, groups, *params, constants: [], label: kernel)
          key = [kernel, *constants]
          @kernels[key] ||= @kernels.size
          [key, Array(groups), params, label]
        end

        def tensor(name) = @model.tensors.fetch(@layer ? "blk.#{@layer}.#{name}" : name)
        def tensor?(name) = @model.tensors.key?("blk.#{@layer}.#{name}")

        # How a tensor is stored: F32 matrices that hold BF16 values take half the space.
        def weight(name, half: false)
          t = tensor(name)
          mode = if half && t.type == 'F32' then :half
                 elsif TILED.include?(t.type) then :compact
                 else :plain
                 end
          size = Graph.stored_bytes(t) / (mode == :half ? 2 : 1)
          offset = reserve((size + 3) / 4)
          @weights << [offset, t, mode]
          offset
        end

        def format(t)
          return 16 if %w[F32 BF16].include?(t.type)
          raise "unsupported #{t.type} matrix #{t.name}" unless (TILED + PLAIN).include?(t.type)
          32 + GGUF::TYPES.index(t.type)
        end

        def project(name, x, quant, out, add: 0, experts: nil, own: 0)
          t = tensor("#{name}.weight")
          cols, rows, count = t.dims
          lanes = cols < 1024 ? 8 : 32
          offset = weight("#{name}.weight", half: true)
          stride = count ? Graph.stored_bytes(t) / count / 4 : 0
          groups = (rows + 128 / lanes - 1) / (128 / lanes)
          grid = groups > 65_535 ? [groups / 4, 4] : [groups, 1]
          run('project', [*grid, experts ? meta('expert_used_count') : 1], x, quant, out, cols, offset, rows, add, experts || 0, stride, own,
              @table, constants: [format(t), lanes], label: "project #{name}")
        end

        # Applies an update to the streams, then reads them for what comes next: `reads` are
        # [read weights, norm] tensor names of layer `layer` (nil: the output head).
        def advance(update, mix, write, layer, reads)
          here = @layer
          values = []
          values += update.zero? ? [[:zeros, 12]] : [[:tensor, tensor(mix), 9], [:tensor, tensor(write), 3]]
          @layer = layer
          norms = reads.map { |read, norm| values << [:tensor, tensor(read), 3]; weight(norm) }
          @layer = here
          hc = reserve(18)
          @constants[hc] = values
          stage(run('streams', @width / 32, @streams, @width, update, hc, reads.size, @read, @sums))
          return if reads.empty?
          stage(run('normalize', [@width / 32, reads.size], @read, @width, @sums, norms[0], norms[1] || 0, @eps, @quant))
        end

        def moe?(layer) = @model.tensors.key?("blk.#{layer}.ffn_gate_inp.weight")

        def layer_reads(layer)
          reads = [['hc_attn_read.weight', 'attn_norm.weight']]
          reads << ['hc_moe_read.weight', 'ffn_pre_exp_norm.weight'] if moe?(layer)
          reads
        end

        def build_layer(layer, following, first)
          @layer = layer
          advance(0, nil, nil, layer, layer_reads(layer)) if first
          after = following ? [following, layer_reads(following)] : @head ? [nil, [['hc_head_read.weight', 'output_norm.weight']]] : [layer, []]
          routed = moe?(layer) ? route : []
          update = tensor?('ssm_a.weight') ? delta(routed) : attention(routed)
          if tensor?('ffn_norm.weight')
            advance(update, 'hc_attn_mix.weight', 'hc_attn_write.weight', layer, [['hc_ffn_read.weight', 'ffn_norm.weight']])
            update = feed_forward(moe?(layer))
            advance(update, 'hc_ffn_mix.weight', 'hc_ffn_write.weight', *after)
          else
            advance(update, 'hc_attn_mix.weight', 'hc_attn_write.weight', *after)
          end
        end

        # The routed experts work on the second read, side by side with the token mixer: one
        # list of dispatches for each of its stages.
        def route
          used, latent, ff = meta('expert_used_count'), meta('moe_latent_size'), meta('expert_feed_forward_length')[@layer]
          x, quant = @read + @width, @quant + @width / 32 * 10
          logits, down = scratch(:logits, meta('expert_count')), scratch(:down, latent)
          down_quant = scratch(:down_quant, latent / 32 * 10)
          ids, weights = scratch(:ids, 16), scratch(:weights, 16)
          up, up_quant, out = scratch(:up, used * ff), scratch(:up_quant, used * ff / 32 * 10), scratch(:out, used * latent)
          @latent_quant = scratch(:latent_quant, latent / 32 * 10)
          [[project('ffn_gate_inp', x, quant, logits), project('ffn_latent_down', x, quant, down)],
           [run('route', 1, logits, weight('exp_probs_b.bias'), meta('expert_count'), used, bits(meta('expert_weights_scale')), ids, weights),
            run('pack', latent / 32, down, down_quant)],
           [project('ffn_up_exps', down, down_quant, up, experts: ids)],
           [run('square', [ff / 32, used], up, up_quant, label: 'square experts')],
           [project('ffn_down_exps', up, up_quant, out, experts: ids, own: 1)],
           [run('latent', 1, out, latent, used, weights, weight('ffn_routed_norm.weight'), @eps, @latent_quant)]]
        end

        def interleave(*lists)
          lists.map(&:size).max.times { |i| stage(*lists.flat_map { |l| l[i] || [] }) }
        end

        def feed_forward(moe)
          update = scratch(:update, @width)
          suffix = moe ? '_shexp' : ''
          ff = tensor("ffn_up#{suffix}.weight").dims.last
          up, quant = scratch(:shared, 12_288), scratch(:shared_quant, 12_288 / 32 * 10)
          routed = scratch(:routed, @width) if moe
          stage(project("ffn_up#{suffix}", @read, @quant, up), (project('ffn_latent_up', 0, @latent_quant, routed) if moe))
          stage(run('square', ff / 32, up, quant))
          stage(project("ffn_down#{suffix}", up, quant, update, add: routed || 0))
          update
        end

        def delta(routed)
          raw, mixed = scratch(:raw, MIXED), scratch(:mixed, MIXED)
          alpha, beta, gate = scratch(:alpha, 24), scratch(:beta, 72), scratch(:gate, 1536)
          out, quant, update = scratch(:delta, 1536), scratch(:delta_quant, 480), scratch(:update, @width)
          mixer = [[project('attn_q', @read, @quant, raw), project('attn_k', @read, @quant, raw + 3072), project('attn_v', @read, @quant, raw + 12_288),
                    project('attn_gate', @read, @quant, gate), project('ssm_alpha', @read, @quant, alpha), project('ssm_beta', @read, @quant, beta)],
                   [run('mix_qkv', MIXED / 128, raw, weight('ssm_conv1d.weight', half: true), keep(RING * MIXED), @position, MIXED, 4 * HEADS, mixed, RING)],
                   [run('delta', 2 * HEADS, mixed, alpha, beta, weight('ssm_dt.bias'), weight('ssm_a.weight'), keep(HEADS * 64 * 128), out, HEADS)],
                   [run('delta_out', HEADS, out, gate, weight('ssm_norm.weight'), @eps, quant)],
                   [project('attn_output', out, quant, update)]]
          interleave(mixer, routed)
          update
        end

        def attention(routed)
          q, k, v = scratch(:query, 4096), scratch(:key, 256), scratch(:value, 256)
          keys, values, index_keys = reserve(@capacity * 128), reserve(@capacity * 128), reserve(@capacity * 64)
          index, scores, partial = scratch(:index, 128), scratch(:scores, 16 * SPARSE), scratch(:partial, PARTS * 4096)
          out, quant, update = scratch(:attention, 4096), scratch(:attention_quant, 1280), scratch(:update, @width)
          chosen = scratch(:chosen, SPARSE)
          mixer = [[project('attn_q', @read, @quant, q), project('attn_k', @read, @quant, k), project('attn_v', @read, @quant, v),
                    project('indexer.attn_k', @read, @quant, index)],
                   [run('cache', 1, k, v, keys, values, @position, index, index_keys, weight('indexer.k_norm.weight'), weight('indexer.k_norm.bias'), @layer_eps)],
                   *choose(index_keys, chosen),
                   [run('scores', 16, q, keys, @position, chosen, scores, SPARSE)],
                   [run('softmax', 16, scores, @position, SPARSE)],
                   [run('values', [4, PARTS], scores, values, @position, chosen, partial, SPARSE)],
                   [run('gather', 128, partial, PARTS, out, quant)],
                   [project('attn_output', out, quant, update)]]
          interleave(mixer, routed)
          update
        end

        # The positions that sparse attention reads (when there are more than SPARSE).
        def choose(_index_keys, _chosen)
          raise ArgumentError, 'sparse attention is not implemented' if @capacity > SPARSE
          []
        end

        def build_head
          @layer = nil
          count = tensor('output.weight').dims.last
          logits, blocks = scratch(:logits_out, count), count / 256
          stage(project('output', @read, @quant, logits))
          values, places = scratch(:best_values, blocks), scratch(:best_places, blocks)
          stage(run('largest', blocks, logits, count, 256, 0, values, places))
          @token = reserve(1)
          stage(run('largest', 1, values, blocks, blocks, places, scratch(:best, 1), @token))
          @logits = logits
        end

        def load_weights
          @arena[@table * 4, @tables.bytesize] = @tables
          reset
          File.open(@model.path, 'rb') do |io|
            @constants.each do |offset, values|
              data = values.map { |kind, t, n| kind == :zeros ? "\0" * (t * 4) : read(io, t, 0, n * 4) }.join
              @arena[offset * 4, data.bytesize] = data
            end
            @weights.sort_by { |_, t,| t.offset }.each { |offset, t, mode| load_tensor(io, t, mode, @arena + offset * 4) }
          end
        end

        def read(io, t, from, size)
          io.pread(size, t.offset + from).tap { |data| raise EOFError unless data.bytesize == size }
        end

        # Packs in ordinary memory: the arena is write-combined, fast only in sequence. The file's
        # pages leave the page cache at once, since the model fills most of memory.
        def load_tensor(io, t, mode, dest)
          row = Weights.row_size(t)
          rows = t.dims.drop(1).reduce(1, :*)
          chunk = [32 * 1024**2 / row / 4 * 4, 4].max
          packed = "\0" * (chunk * row)
          at = 0
          (0...rows).step(chunk) do |start|
            count = [chunk, rows - start].min
            size = count * row
            data = read(io, t, start * row, size)
            io.advise(:dontneed, t.offset + start * row, size)
            case mode
            when :half
              raise "#{t.name} is not BF16" unless Weights.exact_bf16(data, packed, size / 4)
              data, size = packed, size / 2
            when :compact
              raise "invalid tiles in #{t.name}" unless Weights.compact_tiles(GGUF::TYPES.index(t.type), data, packed, t.dims.first, count).zero?
              data = packed
            end
            dest[at, size] = data.bytesize == size ? data : data.byteslice(0, size)
            at += size
          end
        end
      end
    end
  end
end
