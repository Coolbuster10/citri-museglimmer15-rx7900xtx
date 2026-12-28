module Citri
  module Engine
    module NemoChonk
      # Guesses that a text goes on as it did where its last tokens stood before, and learns
      # whether that pays: guesses are compared with what comes next even when they are not used.
      class Draft
        LONGEST = Graph::CHECK - 1
        KEY = 3 # tokens that must be the same
        # By how many tokens before the guess are the same: up to 4, 8, 16, or more. How many of a
        # guess were right on average, to begin with cautiously.
        GROUPS = [4, 8, 16].freeze
        START = [0.2, 0.6, 1.5, 3.0].freeze
        LEARN = 0.25
        WORTH = 1.15 # a check must promise this much more than single tokens
        attr_reader :right

        def initialize(ids)
          @ids, @places, @right, @trial = [], {}, START.dup, nil
          ids.each { |id| add(id) }
        end

        # The next token of the text.
        def add(id)
          if @trial
            guess, group, count = @trial
            count += 1 if (hit = guess[count] == id)
            if hit && count < guess.size
              @trial[2] = count
            else
              @right[group] += LEARN * (count - @right[group])
              @trial = nil
            end
          end
          # The place after the last three tokens is known only now, so that they do not find themselves.
          @places[key(@ids)] = @ids.size if @ids.size >= KEY
          @ids << id
        end

        # Up to `limit` tokens that are worth checking after the last one, often none. costs[n]: the
        # time to check n tokens and accept some, in units of a single token.
        def guess(limit, costs)
          return [] unless @ids.size >= KEY && (at = @places[key(@ids)])
          tokens = @ids[at, LONGEST]
          same = (1..32).find { |n| at < n || @ids[at - n] != @ids[-n] } || 33
          group = GROUPS.index { |n| same - 1 <= n } || GROUPS.size
          @trial ||= [tokens, group, 0]
          most = [tokens.size, limit].min
          best = (1..most).max_by { |n| gain(n, group, costs) }
          best && gain(best, group, costs) > WORTH ? tokens.first(best) : []
        end

        private

        def gain(count, group, costs) = (1 + [@right[group], count].min) / costs[count + 1]
        def key(ids) = (ids[-3] << 40) | (ids[-2] << 20) | ids[-1]
      end

      # Reads what was written, one token at a time or together with a guess of what follows.
      # `next` returns the row of the model's results that the following token is drawn from.
      class Continuation
        # Times to begin with, in units of a single token, for each number of tokens in a check.
        COSTS = (0..Graph::CHECK).map { |n| 1.0 + 0.2 * n }.freeze
        attr_reader :checked, :accepted

        def initialize(session, draft, clock: -> { Process.clock_gettime(Process::CLOCK_MONOTONIC) })
          @session, @draft, @clock = session, draft, clock
          @single, @costs, @guess = nil, COSTS.dup, nil
          @checked = @accepted = 0
        end

        def next(id, left)
          @draft&.add(id)
          if @guess && @guess[@kept - 1] == id
            @accepted += 1
            @kept += 1
            return @kept - 1
          end
          finish
          guess = left > 1 && @draft ? @draft.guess(left - 1, @costs) : []
          if guess.empty?
            seconds = time { @session.append([id]) }
            @single = @single ? @single + 0.1 * (seconds - @single) : seconds
          else
            @spent = time { @session.check([id, *guess]) }
            @guess, @kept = guess, 1
            @checked += guess.size
          end
          0
        end

        # Keeps the part of the open check that was right.
        def finish
          return unless @guess
          size, @guess = @guess.size + 1, nil
          @spent += time { @session.accept(@kept) }
          @costs[size] += 0.2 * (@spent / @single - @costs[size]) if @single
        end

        private

        def time
          start = @clock.call
          yield
          @clock.call - start
        end
      end
    end
  end
end
