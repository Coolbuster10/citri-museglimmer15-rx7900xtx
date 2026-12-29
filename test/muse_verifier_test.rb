require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_verifier'

class MuseVerifierTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX
  MODES = M::MuseVerifierGraph::WIDTH_MODES

  class Probe < M::MuseVerifier
    attr_reader :calls, :position, :tokens

    def initialize(batch: 512, capacity: 4096, wide: true)
      @batch, @capacity, @position, @tokens, @wide, @calls = batch, capacity, 0, [], wide, []
    end

    def widest = @wide ? 16 : 8

    private

    def forward(ids, mode, head, pad: ids.size)
      raise 'prefill must not run the head' if head
      @calls << [ids.size, mode, pad]
      @position += ids.size
    end
  end

  def test_short_tail_uses_sixteen_rows_when_wide
    (1...M::MuseVerifier::TAIL_BATCH).each do |n|
      probe = Probe.new(wide: true)
      yielded = []
      probe.prefill((1..n).to_a, tails: true) { |pos, count| yielded << [pos, count] }
      expected = (1..n).each_slice(16).map do |chunk|
        width = chunk.size > 8 ? 16 : chunk.size
        [chunk.size, width == 1 ? 0 : MODES.fetch(width), width]
      end
      assert_equal expected, probe.calls, "n=#{n}"
      assert_equal n, probe.position
      assert_equal (1..n).to_a, probe.tokens
      assert_equal n, yielded.sum(&:last)
      pos = 0
      yielded.each do |first, count|
        assert_equal pos, first
        pos += count
      end
    end
  end

  def test_short_tail_stays_at_eight_rows_when_narrow
    (1...M::MuseVerifier::TAIL_BATCH).each do |n|
      probe = Probe.new(wide: false)
      probe.prefill((1..n).to_a, tails: true)
      expected = (1..n).each_slice(8).map do |chunk|
        [chunk.size, chunk.size == 1 ? 0 : MODES.fetch(chunk.size), chunk.size]
      end
      assert_equal expected, probe.calls, "n=#{n}"
      assert_equal n, probe.position
    end
  end

  def test_batched_prefill_is_unchanged
    probe = Probe.new(wide: true)
    probe.prefill(Array.new(512 + 12, 1), tails: true)
    assert_equal [[512, 1, 512], [12, MODES.fetch(16), 16]], probe.calls

    probe = Probe.new(wide: true)
    probe.prefill(Array.new(12, 1), tails: false)
    assert_equal [[12, 1, 512]], probe.calls
  end

  def test_batched_tail_takes_the_narrowest_batch
    { 64 => 128, 128 => 128, 129 => 256, 256 => 256, 257 => 384, 384 => 384, 385 => 512, 511 => 512 }.each do |n, width|
      mode = M::MuseVerifierGraph::TAIL_MODES.fetch(width, 1)
      probe = Probe.new
      probe.prefill(Array.new(512 + n, 1), tails: true)
      assert_equal [[512, 1, 512], [n, mode, width]], probe.calls
    end
    probe = Probe.new(batch: 256)
    probe.prefill(Array.new(200, 1), tails: true)
    assert_equal [[200, 1, 256]], probe.calls
  end

  # The tokens each row's penalties count, as written for the output head.
  def penalized(history, ids, parents)
    verifier = Probe.new
    seen = parents ? verifier.send(:branch_words, ids.size, 16, parents).last : verifier.send(:chain_words, ids.size, 16)
    written = nil
    arena = Object.new
    arena.define_singleton_method(:[]=) { |_, _, data| written = data }
    head = M::MuseGlimmer.allocate
    head.instance_variable_set(:@penalty_input, 0)
    head.write_penalties(arena, M::Sampling.new(presence_penalty: 0.25, repetition_penalty: 1.5), history, ids, seen.unpack('L<*'))
    size = M::Sampling::HISTORY
    written.unpack("L<#{size}e2"*ids.size).each_slice(size+2).map do |row|
      assert_equal [0.25, 1.5], row.last(2)
      row.first(size) - [0xffffffff]
    end
  end

  def test_penalties_count_the_tokens_of_a_rows_own_branch
    assert_equal [[7, 1], [7, 1, 2], [7, 1, 2, 3], [7, 1, 4], [7, 1, 4, 5]], penalized([7], [1, 2, 3, 4, 5], [nil, 0, 1, 0, 3])
    assert_equal [[7, 1], [7, 1, 2], [7, 1, 2, 3]], penalized([7], [1, 2, 3], nil)
    # The oldest tokens leave, and none counts twice.
    history = (100...100+M::Sampling::HISTORY).to_a
    assert_equal [history.drop(1)+[1], history.drop(2)+[1, 2], history.drop(2)+[1]], penalized(history, [1, 2, 1], [nil, 0, 0])
    assert_equal [[], []], penalized(nil, [1, 2], nil)
  end
end
