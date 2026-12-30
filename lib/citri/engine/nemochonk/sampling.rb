module Citri
  module Engine
    module NemoChonk
      # Draws a token from the likeliest ones, in llama.cpp's order: penalties, top-k, top-p,
      # min-p, temperature. Takes every number that llama.cpp takes. A top-k of 0 or below sets no limit
      # besides the candidates that the GPU returns.
      class Sampling
        PENALTY_WINDOW = 64
        attr_reader :temperature, :top_k, :top_p, :min_p, :presence_penalty, :repetition_penalty

        def initialize(temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0, repetition_penalty: 1.0)
          @temperature = nearest('temperature', temperature) { |v| [v, 0.0].max }
          @top_k = Integer(top_k)
          @top_p = nearest('top_p', top_p) { |v| v.clamp(0.0, 1.0) }
          @min_p = nearest('min_p', min_p) { |v| v.clamp(0.0, 1.0) }
          @presence_penalty = nearest('presence_penalty', presence_penalty) { |v| v }
          @repetition_penalty = nearest('repetition_penalty', repetition_penalty) { |v| v.positive? ? v : 1.0 }
        end

        def penalties? = !@presence_penalty.zero? || @repetition_penalty != 1.0
        def greedy? = @temperature.zero? && !penalties?

        # candidates: pairs of token and logit, the likeliest first. recent: the tokens before.
        def draw(candidates, recent, rng)
          candidates = penalize(candidates, recent) if penalties?
          return candidates.first.first if @temperature.zero?
          candidates = candidates.first(@top_k) if @top_k.positive?
          peak = candidates.first.last
          shares = candidates.map { |_, logit| Math.exp(logit - peak) }
          count = shares.size
          if @top_p < 1
            limit, sum = @top_p * shares.sum, 0.0
            count = shares.index { |s| (sum += s) >= limit }&.succ || count
          end
          count = [shares.first(count).index { |s| s < @min_p } || count, 1].max
          weights = candidates.first(count).map { |_, logit| Math.exp((logit - peak) / @temperature) }
          rest = rng.rand * weights.sum
          at = weights.index { |w| (rest -= w).negative? } || count - 1
          candidates[at].first
        end

        private

        def nearest(name, value)
          value = Float(value)
          raise ArgumentError, "#{name} must be a finite number" unless value.finite?
          near = yield(value)
          OpenAI.note_once("#{name} #{value} is not possible, #{near} is used") unless near == value
          near
        end

        def penalize(candidates, recent)
          seen = recent.last(PENALTY_WINDOW).to_h { |id| [id, true] }
          candidates.map do |id, logit|
            next [id, logit] unless seen[id]
            [id, (logit.positive? ? logit / @repetition_penalty : logit * @repetition_penalty) - @presence_penalty]
          end.sort_by { |id, logit| [-logit, id] }
        end
      end
    end
  end
end
