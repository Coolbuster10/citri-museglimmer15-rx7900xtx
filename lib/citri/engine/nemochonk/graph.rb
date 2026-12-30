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

      # Working data of one token or one batch, which all groups of layers share: named
      # buffers with a row for each token of the largest batch. Those of a set are in use at the
      # same time, and never while another set is: all sets lie in one pool. How large that is
      # shows only when all graphs are made, so the first ones are made to find out (Work.fit).
      class Work
        attr_reader :ctx, :arena

        def self.fit(rows)
          yield(probe = new(rows))
          new(rows, pool: probe.pool)
        end

        def initialize(rows, pool: nil)
          @rows, @buffers, @sets = rows, {}, Hash.new(0)
          @pool = pool
          @words = 64 + (pool || 0) # POSITION and COUNT come first
        end

        def pool = @sets.values.max || 0

        def [](name, words, rows: @rows, set: nil)
          @buffers[name] ||= begin
            size = (words * rows + 63) & ~63
            offset = set ? 64 + @sets[set] : @words
            set ? @sets[set] += size : @words += size
            raise RangeError, "#{set} buffers exceed the pool" if @pool && pool > @pool
            raise RangeError, 'working data exceeds a storage buffer' if @words >= 2**30
            [offset, words]
          end
          offset, size = @buffers.fetch(name)
          raise ArgumentError, "#{name} needs #{words} words, not #{size}" if words > size
          offset
        end

        def bytes = @words * 4

        def open(lifetime)
          @ctx = Compute.create(bytes, File.binread(Graph.kernel_path('spread')), nil, 0, 0, 0, 0, nil, true)
          lifetime.defer { Compute.free(@ctx) }
          @arena = Compute.mapped(@ctx)
          self
        end
      end

      # Consecutive layers in one Vulkan buffer, which the file is read into and the shaders
      # read from: there is no second copy of the weights. Each has a schedule for one token
      # and one for a batch of the prompt.
      class Graph
        MIXED = 16_896 # channels of a delta layer's query, three keys and three values
        HEADS = 24     # delta heads
        SPARSE = 2048  # positions that attention reads at most
        PARTS = 16     # partial sums of an attention head
        CHUNK = 32     # tokens of a batch whose attention runs at once
        RING = 4
        CACHE_WORDS = {keys: 66, values: 66, index: 33}.freeze # for a token and layer: bytes, with a scale for each 64
        CACHED = 8 * 4 * CACHE_WORDS.values.sum # bytes of the attention caches for a token
        TILED = %w[IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS Q8_0].freeze
        PLAIN = %w[IQ1_S IQ1_M].freeze
        PAGE = 4096
        LOADED_AT_ONCE = 8 * 1024**2 # bytes of the file
        CANDIDATES = 1024 # tokens that the CPU samples from
        CHECK = 8 # the last token and the drafted ones that are read with it
        attr_reader :ctx, :arena, :layers, :state

        # Layers per group: a storage buffer holds less than 4 GiB.
        def self.split(model, layers, capacity, limit: 4_000_000_000)
          groups, bytes = [[]], 0
          layers.each do |l|
            size = model.tensors.each_value.sum { |t| t.name.start_with?("blk.#{l}.") ? stored_bytes(t) : 0 } + capacity * CACHED / 8 + 1_000_000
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
        def self.kernel_path(name) = File.join(Base::ROOT, "build/nemo/#{name}.spv")

        # check: also schedules that read a few drafted tokens. The first uses the arithmetic of
        # single tokens but leaves the recurrent state as it is. The second then takes the state
        # past the tokens that turned out right.
        def initialize(model, layers, capacity, work, batches: [], embed: false, head: false, check: false, tally: false)
          @tallies = {} if tally # layer to the place of its experts' counts
          @model, @layers, @capacity, @work = model, layers, capacity, work
          @words = 0
          @kernels, @state, @caches, @constants, @stored, @kept = {}, [], [], {}, {}, {}
          @tables = File.binread(File.join(Base::ROOT, 'build/iq-tables.bin'))
          @table = reserve(@tables.bytesize / 4)
          @width = meta('embedding_length')
          @eps = bits(meta('attention.layer_norm_rms_epsilon'))
          @layer_eps = bits(meta('attention.layer_norm_epsilon'))
          @most = check ? CHECK : 1 # rows of what a batch of the prompt does not need
          @schedules = [[:one, 1], *batches.map { |n| [:batch, n] }, *([[:check, CHECK], [:accept, CHECK]] if check)].map do |kind, tokens|
            @kind, @tokens, @steps = kind, tokens, []
            kind == :accept ? accept : schedule(embed, head)
            @steps
          end
        end

        def bytes = @words * 4

        # Reads the start of each matrix that the file stores as F32. Loading checks all of it.
        def check_halves(io)
          @stored.each_value do |_, t, mode|
            next unless mode == :half
            data = io.pread([4 * t.dims.reduce(:*), 65_536].min, t.offset)
            raise ArgumentError, "#{t.name} is F32 with more precision than BF16" unless data.unpack('S<*').each_slice(2).all? { |low, _| low.zero? }
          end
        end

        def streams = @work[:streams, 3 * @width]
        def embedding = @work[:embedding, @width / 2]

        # Takes the memory. A model that does not fit fails here, before anything is read.
        def open(lifetime, profile: false)
          @ctx = Compute.create(bytes, File.binread(Graph.kernel_path('spread')), @work.ctx, profile ? 1 : 0, 0, 1, 0, nil, true)
          lifetime.defer { Compute.free(@ctx) }
          Compute.check(Compute.bind_shared_buffer(@ctx, 1, @work.ctx))
          @arena = Compute.mapped(@ctx)
          self
        end

        def load
          @kernels.each_key do |name, *constants|
            code = File.binread(Graph.kernel_path(name))
            Compute.check(Compute.add_wave32_variant(@ctx, code, code.bytesize, constants.size, constants.pack('L*')))
          end
          load_weights
          Compute.check(Compute.remap(@ctx)) # the weights are not touched by the CPU again
          @arena = Compute.mapped(@ctx)
          record(@schedules[0])
          Compute.check(Compute.time_segments(@ctx)) if @schedules[1]
          @schedules.drop(1).each_with_index do |steps, i|
            Compute.check(i.zero? ? Compute.begin_prompt(@ctx) : Compute.begin_extra(@ctx, i - 1))
            record(steps, segments: true)
          end
          self
        end

        def reset
          @state.each { |offset, words| @arena[offset * 4, words * 4] = "\0" * (words * 4) }
        end

        # The recurrent state, which unlike the attention caches cannot go back to an earlier
        # position, and the first `count` positions of the caches: copies in ordinary memory.
        def export_state = @state.map { |offset, words| @arena[offset * 4, words * 4] }
        def export_caches(count) = @caches.map { |offset, words| @arena[offset * 4, words * count * 4] }

        def import_state(data) = @state.zip(data) { |(offset, words), bytes| @arena[offset * 4, words * 4] = bytes }
        def import_caches(data) = @caches.zip(data) { |(offset, _), bytes| @arena[offset * 4, bytes.bytesize] = bytes }

        # How often each expert of each layer was chosen.
        def tallies = @tallies.transform_values { |offset| @arena[offset * 4, meta('expert_count') * 4].unpack('L*') }

        # GPU milliseconds of the last run by kernel, when opened with profile (of the batch
        # with CITRI_PROFILE_PROMPT set, else of a single token).
        def times
          steps = @schedules[ENV['CITRI_PROFILE_PROMPT'] ? -1 : 0]
          buffer = "\0" * (8 * steps.size)
          count = Compute.last_times(@ctx, buffer, steps.size)
          sums = Hash.new(0.0)
          buffer.unpack('d*').first(count).each_with_index { |ms, i| sums[steps[i][4]] += ms }
          sums
        end

        private

        def record(steps, segments: false)
          joined = 0
          steps.each_with_index do |(kernel, groups, params, last), i|
            x, y, z = groups
            Compute.public_send(last ? :record_grid : :record_grid_unjoined, @ctx, @kernels.fetch(kernel) + 1,
                                (params + [0] * (16 - params.size)).pack('L16'), x, y || 1, z || 1)
            # A job packs whole segments up to its time limit, and a barrier ends one.
            joined += 1 if last
            Compute.check(Compute.split(@ctx)) if segments && last && (joined % 6).zero? && i + 1 < steps.size
          end
          Compute.check(Compute.finish(@ctx))
        end

        def meta(key) = @model.metadata.fetch("nemochonk.#{key}")
        def bits(x) = [x].pack('e').unpack1('L<')
        def batch? = @kind == :batch && @tokens > 1 # the head reads one row, also after a batch
        def check? = @kind == :check

        def reserve(words)
          @words = (@words + 63) & ~63
          offset = @words
          @words += words
          raise RangeError, 'group exceeds a storage buffer' if @words >= 2**30
          offset
        end

        # State of the current layer, zero at the start of a text.
        def keep(name, words)
          @kept[[@layer, name]] ||= reserve(words).tap { |offset| @state << [offset, words] }
        end

        def cache(name)
          words = CACHE_WORDS.fetch(name)
          @kept[[@layer, name]] ||= reserve(@capacity * words).tap { |offset| @caches << [offset, words] }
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

        # One workgroup row per token. `input`: writes a dense projection's input, whose form
        # depends on the kernel that reads it.
        def each_token(kernel, groups, *params, input: false, tokens: @tokens, **options)
          x, y = groups
          run(kernel, [x, y || 1, tokens], *params, constants: input ? [batch? ? 1 : 0] : [], **options)
        end

        def tensor(name) = @model.tensors.fetch(@layer ? "blk.#{@layer}.#{name}" : name)
        def tensor?(name) = @model.tensors.key?("blk.#{@layer}.#{name}")
        def moe?(layer) = @model.tensors.key?("blk.#{layer}.ffn_gate_inp.weight")

        # How a tensor is stored: F32 matrices that hold BF16 values take half the space.
        def weight(name, half: false)
          t = tensor(name)
          @stored[t.name] ||= begin
            mode = if half && t.type == 'F32' then :half
                   elsif TILED.include?(t.type) then :compact
                   else :plain
                   end
            [reserve((Graph.stored_bytes(t) / (mode == :half ? 2 : 1) + 3) / 4), t, mode]
          end
          @stored[t.name].first
        end

        def format(t)
          return 16 if %w[F32 BF16].include?(t.type)
          raise "unsupported #{t.type} matrix #{t.name}" unless (TILED + PLAIN).include?(t.type)
          32 + GGUF::TYPES.index(t.type)
        end

        # x: floats, quant: the same as projection input. stride: words between tokens' outputs.
        def project(name, x, quant, out, add: 0, stride: nil)
          t = tensor("#{name}.weight")
          cols, rows = t.dims
          offset, label = weight("#{name}.weight", half: true), "project #{name}"
          if batch?
            if format(t) == 16
              raise ArgumentError, "#{name} has no batch output stride" if stride
              return run('columns', [rows / 4, @tokens / 16], x, out, cols, offset, rows, label: label)
            end
            return run('matrix', [rows / 128, @tokens / 128], quant, out, cols, offset, rows, add, stride || rows, @table,
                       constants: [format(t)], label: label)
          end
          lanes = cols < 1024 ? 8 : 32
          groups = (rows + 128 / lanes - 1) / (128 / lanes)
          grid = groups > 65_535 ? [groups / 4, 4] : [groups, 1]
          return run('check', grid, x, quant, out, cols, offset, rows, add, stride || rows, @table, constants: [format(t), lanes], label: label) if check?
          run('project', grid, x, quant, out, cols, offset, rows, add, 0, 0, 0, @table, constants: [format(t), lanes], label: label)
        end

        # All of a token's experts. own: each has an input of its own.
        def experts(name, quant, out, ids, own: false)
          t = tensor("#{name}.weight")
          cols, rows, count = t.dims
          offset, stride, used = weight("#{name}.weight"), Graph.stored_bytes(t) / count / 4, meta('expert_used_count')
          if batch?
            kernel, per_group = own ? ['expert_down', 4] : ['expert_up', 32]
            return run(kernel, [rows / per_group, 1, count], quant, out, cols, offset, rows, stride, used, *jobs, @table,
                       constants: [0, format(t)], label: "project #{name}")
          end
          lanes = cols < 1024 ? 8 : 32
          run('project', [rows / (128 / lanes), 1, used * @tokens], 0, quant, out, cols, offset, rows, 0, ids, stride, own ? 1 : used, @table, used,
              constants: [format(t), lanes], label: "project #{name}")
        end

        def jobs = [@work[:starts, 1024, rows: 1], @work[:jobs, meta('expert_used_count')]]

        # Words of a projection input's 32 elements.
        def input_words = batch? ? 16 : 10

        # The normed reads of the streams, as floats and as projection input: `row` 0 or 1.
        def reading(row)
          [@work[:read, 2 * @width] + row * @tokens * @width, @work[:quant, 2 * @width / 32 * 16] + row * @tokens * @width / 32 * input_words]
        end

        # Applies an update to the streams, then reads them for what comes next: `reads` are
        # [read weights, norm] tensor names of layer `layer` (nil: the output head, which only
        # the last token of a batch needs).
        def advance(update, mix, write, layer, reads)
          here = @layer
          head = layer.nil?
          values = update.zero? ? [[nil, nil, 12]] : [[tensor(mix), 9], [tensor(write), 3]]
          @layer = layer
          norms = reads.map { |read, norm| values << [tensor(read), 3]; weight(norm) }
          @layer = here
          constants = (@constants[values] ||= reserve(18))
          last = head && !check?
          tokens, @tokens = @tokens, last ? 1 : @tokens
          floats, quant = reading(0)
          sums = @work[:sums, 256]
          stage(each_token('streams', @width / 32, streams, @width, update, constants, reads.size, floats, sums, last ? 1 : 0))
          stage(each_token('normalize', [@width / 32, reads.size], floats, @width, sums, norms[0], norms[1] || 0, @eps, quant, input: true)) unless reads.empty?
          @tokens = tokens
        end

        def layer_reads(layer)
          reads = [['hc_attn_read.weight', 'attn_norm.weight']]
          reads << ['hc_moe_read.weight', 'ffn_pre_exp_norm.weight'] if moe?(layer)
          reads
        end

        def schedule(embed, head)
          @layer = nil
          stage(each_token('spread', @width / 64, embedding, streams, @width)) if embed
          @layers.each_with_index do |layer, i|
            following = @layers[i + 1]
            after = following ? [following, layer_reads(following)] : head ? [nil, [['hc_head_read.weight', 'output_norm.weight']]] : [layer, []]
            build_layer(layer, i.zero?, after)
          end
          build_head if head
        end

        def build_layer(layer, first, after)
          @layer = layer
          advance(0, nil, nil, layer, layer_reads(layer)) if first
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
          used, count, latent, ff = meta('expert_used_count'), meta('expert_count'), meta('moe_latent_size'), meta('expert_feed_forward_length')[@layer]
          x, quant = reading(1)
          logits, down, down_quant = @work[:logits, count], @work[:down, latent], @work[:down_quant, latent / 32 * 10]
          ids, weights = @work[:ids, used], @work[:weights, used]
          up_quant, out = @work[:up_quant, used * ff / 32 * 10], @work[:expert_out, used * latent]
          scale = bits(meta('expert_weights_scale'))
          stages = [[project('ffn_gate_inp', x, quant, logits), project('ffn_latent_down', x, quant, down)],
                    [each_token('route', 1, logits, weight('exp_probs_b.bias'), count, used, scale, ids, weights),
                     each_token('pack', latent / 32, down, down_quant, constants: [0])]]
          count_them = run('tally', 1, ids, used, @tallies[@layer] ||= reserve(count)) if @tallies
          if batch?
            stages << [run('sort', 1, ids, count, used, *jobs), count_them]
            stages << [experts('ffn_up_exps', down_quant, up_quant, ids)]
          else
            up = @work[:up, used * ff, rows: @most]
            stages << [experts('ffn_up_exps', down_quant, up, ids), count_them]
            stages << [run('square', [ff / 32, used, @tokens], up, up_quant, constants: [0], label: 'square experts')]
          end
          stages << [experts('ffn_down_exps', up_quant, out, ids, own: true)]
          stages << [each_token('latent', 1, out, latent, used, weights, weight('ffn_routed_norm.weight'), @eps, latent_quant, input: true)]
        end

        def latent_quant = @work[:latent_quant, meta('moe_latent_size') / 32 * 16]

        def interleave(*lists)
          lists.map(&:size).max.times { |i| stage(*lists.flat_map { |l| l[i] || [] }) }
        end

        def feed_forward(moe)
          update = @work[:update, @width]
          x, quant = reading(0)
          suffix = moe ? '_shexp' : ''
          ff = tensor("ffn_up#{suffix}.weight").dims.last
          up, up_quant = @work[:shared, 12_288, set: :feed_forward], @work[:shared_quant, 12_288 / 32 * 16, set: :feed_forward]
          routed = @work[:routed, @width] if moe
          stage(project("ffn_up#{suffix}", x, quant, up), (project('ffn_latent_up', 0, latent_quant, routed) if moe))
          stage(each_token('square', ff / 32, up, up_quant, input: true))
          stage(project("ffn_down#{suffix}", up, up_quant, update, add: routed || 0))
          update
        end

        def delta(routed)
          x, quant = reading(0)
          raw, mixed, alpha, beta = mixer_inputs
          gate = @work[:gate, 1536, set: :delta]
          out, out_quant, update = @work[:delta, 1536, set: :delta], @work[:delta_quant, 1536 / 32 * 16, set: :delta], @work[:update, @width]
          history = keep(:history, RING * MIXED)
          stride = MIXED unless @kind == :one
          mixer = [[project('attn_q', x, quant, raw, stride: stride), project('attn_k', x, quant, raw + 3072, stride: stride),
                    project('attn_v', x, quant, raw + 12_288, stride: stride), project('attn_gate', x, quant, gate),
                    project('ssm_alpha', x, quant, alpha), project('ssm_beta', x, quant, beta)],
                   [each_token('mix_qkv', MIXED / 128, raw, weight('ssm_conv1d.weight', half: true), history, MIXED, 4 * HEADS, mixed, RING)],
                   [step(mixed, alpha, beta, out, peek: check?),
                    (run('remember', MIXED / 128, raw, history, MIXED, RING) if batch?)].compact,
                   [each_token('delta_out', HEADS, out, gate, weight('ssm_norm.weight'), @eps, out_quant, input: true)],
                   [project('attn_output', out, out_quant, update)]]
          interleave(mixer, routed)
          update
        end

        def step(mixed, alpha, beta, out, peek: false)
          run('delta', 2 * HEADS, mixed, alpha, beta, weight('ssm_dt.bias'), weight('ssm_a.weight'), keep(:delta, HEADS * 64 * 128), out, HEADS, MIXED, peek ? 1 : 0)
        end

        # Of a check, each layer keeps its own until the state may move.
        def mixer_inputs
          {raw: MIXED, mixed: MIXED, alpha: HEADS, beta: 3 * HEADS}.map do |name, words|
            %i[check accept].include?(@kind) ? @work[[name, @layer], words, rows: CHECK] : @work[name, words, set: :delta]
          end
        end

        # COUNT is now the number of tokens to keep. Repeats the recurrent steps of a check.
        def accept
          steps = @layers.flat_map do |layer|
            @layer = layer
            next [] unless tensor?('ssm_a.weight')
            raw, mixed, alpha, beta = mixer_inputs
            [step(mixed, alpha, beta, @work[:delta, 1536, set: :delta]), run('remember', MIXED / 128, raw, keep(:history, RING * MIXED), MIXED, RING)]
          end
          stage(*steps)
        end

        def attention(routed)
          x, quant = reading(0)
          q, k, v = @work[:query, 4096, set: :attention], @work[:key, 256, set: :attention], @work[:value, 256, set: :attention]
          keys, values, index_keys = cache(:keys), cache(:values), cache(:index)
          index, out_quant, update = @work[:index, 128, set: :attention], @work[:attention_quant, 128 * 16, set: :attention], @work[:update, @width]
          rows = [@tokens, CHUNK].min
          scores, partial = @work[:scores, 16 * SPARSE, rows: CHUNK, set: :attention], @work[:partial, PARTS * 4096, rows: CHUNK, set: :attention]
          chosen = @work[:chosen, SPARSE, rows: CHUNK, set: :attention]
          sparse = @capacity > SPARSE
          if sparse
            normed, queries, shares = @work[:index_normed, @width, set: :attention], @work[:index_query, 512, set: :attention], @work[:index_shares, 4, set: :attention]
            ranks = @work[:ranks, @capacity, rows: CHUNK, set: :attention]
          end
          mixer = [[project('attn_q', x, quant, q), project('attn_k', x, quant, k), project('attn_v', x, quant, v), project('indexer.attn_k', x, quant, index),
                    (each_token('index_query', @width / 32, x, @width, weight('indexer.q_norm.weight'), weight('indexer.q_norm.bias'), @layer_eps, normed) if sparse),
                    (project('indexer.proj', x, quant, shares) if sparse)].compact,
                   [each_token('cache', 1, k, v, keys, values, index, index_keys, weight('indexer.k_norm.weight'), weight('indexer.k_norm.bias'), @layer_eps),
                    (project('indexer.attn_q_b', normed, 0, queries) if sparse)].compact]
          (0...@tokens).step(CHUNK) do |from|
            if sparse
              mixer << [each_token('rank', (@capacity + 4095) / 4096 * 16, queries, shares, index_keys, ranks, SPARSE, from, @capacity, tokens: rows)]
              mixer << [each_token('choose', 1, ranks, chosen, SPARSE, from, @capacity, tokens: rows)]
            end
            mixer << [each_token('scores', 16, q, keys, chosen, scores, SPARSE, from, tokens: rows)]
            mixer << [each_token('softmax', 16, scores, SPARSE, from, tokens: rows)]
            mixer << [each_token('values', [4, PARTS], scores, values, chosen, partial, SPARSE, from, tokens: rows)]
            mixer << [each_token('gather', 128, partial, PARTS, out_quant, from, tokens: rows, input: true)]
          end
          mixer << [project('attn_output', 0, out_quant, update)]
          interleave(mixer, routed)
          update
        end

        # Reads one row, also after a batch, but all of a check.
        def build_head
          @layer, @tokens = nil, check? ? CHECK : 1
          count = tensor('output.weight').dims.last
          logits, out = @work[:logits_out, count, rows: @most], @work[:candidates, 2 + 2 * CANDIDATES, rows: @most]
          stage(project('output', *reading(0), logits))
          stage(*Array.new(@tokens) { |i| run('candidates', 1, logits + i * count, count, CANDIDATES, out + i * (2 + 2 * CANDIDATES)) })
        end

        def load_weights
          @arena[@table * 4, @tables.bytesize] = @tables
          reset
          @tallies&.each_value { |offset| @arena[offset * 4, meta('expert_count') * 4] = "\0" * (meta('expert_count') * 4) }
          size = LOADED_AT_ONCE + @stored.each_value.map { |_, t,| 4 * Weights.row_size(t) }.max + 2 * PAGE
          @buffers = Array.new(2) { IO::Buffer.new((size + PAGE - 1) / PAGE * PAGE, IO::Buffer::MAPPED) }
          open_model do |io|
            @constants.each do |values, offset|
              data = values.map { |t, n, zeros| t ? read(io, t, 0, n * 4).get_string : "\0" * (zeros * 4) }.join
              @arena[offset * 4, data.bytesize] = data
            end
            @stored.each_value.sort_by { |_, t,| t.offset }.each { |offset, t, mode| load_tensor(io, t, mode, @arena + offset * 4) }
          end
        ensure
          @buffers&.each(&:free)
          @buffers = nil
        end

        # Past the page cache where the file system allows it, which is faster. It also saves memory
        # that is short now: Linux does not count pages as available that were freed a moment ago.
        def open_model(&)
          File.open(@model.path, File::RDONLY | File::DIRECT, &)
        rescue Errno::EINVAL
          File.open(@model.path, 'rb', &)
        end

        # A part of a tensor, valid until the next one is read. Direct reads begin and end at pages.
        def read(io, t, from, size)
          skip = (t.offset + from) % PAGE
          buffer = @buffers.first
          buffer.slice(0, (skip + size + PAGE - 1) / PAGE * PAGE).pread(io, t.offset + from - skip, skip + size)
          io.advise(:dontneed, t.offset + from, size)
          buffer.slice(skip, size)
        end

        # Packs in ordinary memory: the arena is write-combined, fast only in sequence.
        def load_tensor(io, t, mode, dest)
          row = Weights.row_size(t)
          rows = t.dims.drop(1).reduce(1, :*)
          chunk = [LOADED_AT_ONCE / row / 4 * 4, 4].max
          packed = @buffers.last
          at = 0
          (0...rows).step(chunk) do |start|
            count = [chunk, rows - start].min
            size = count * row
            data = read(io, t, start * row, size)
            case mode
            when :half
              raise "#{t.name} is not BF16" unless Weights.exact_bf16(data, packed, size / 4)
              data, size = packed, size / 2
            when :compact
              raise "invalid tiles in #{t.name}" unless Weights.compact_tiles(GGUF::TYPES.index(t.type), data, packed, t.dims.first, count).zero?
              data = packed
            end
            dest[at, size] = data
            at += size
          end
        end
      end
    end
  end
end
