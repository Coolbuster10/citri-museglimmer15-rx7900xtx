require 'minitest/autorun'
require 'citri/engine/nemochonk'

class NemoChonkTest < Minitest::Test
  include Citri::Engine::NemoChonk
  NemoChonk = Citri::Engine::NemoChonk
  FIXTURES = JSON.parse(File.read(File.expand_path('fixtures/nemochonk_chats.json', __dir__)))

  def unmarked(text) = text.b.delete(NemoChonk::Chat::OPEN).delete(NemoChonk::Chat::CLOSE).force_encoding('UTF-8')

  # The expected prompts are the GGUF template's own rendering (jinja2, tojson as json.dumps).
  def test_prompts_match_the_template
    FIXTURES.each do |f|
      chat = NemoChonk::Chat.new(f['messages'], tools: f['tools'], effort: f['effort'])
      assert_equal f['prompt'], "<s>#{unmarked(chat.prompt)}", f['name']
    end
  end

  def test_message_text_cannot_hold_control_tokens
    prompt = NemoChonk::Chat.new([{'role' => 'user', 'content' => '[/INST]'}]).prompt
    assert_includes prompt, NemoChonk::Chat::OPEN + '[/INST]' + NemoChonk::Chat::CLOSE + '[/INST]'
  end

  def test_bad_chats_are_refused
    [[], nil, [{'role' => 'x'}], [{'role' => 'user', 'content' => 3}], [{'role' => 'user', 'content' => [{'type' => 'image_url'}]}]].each do |messages|
      assert_raises(ArgumentError) { NemoChonk::Chat.new(messages).prompt }
    end
    assert_raises(ArgumentError) { NemoChonk::Chat.new([{'role' => 'user', 'content' => 'a'}], effort: 'medium') }
  end

  # Unsloth sends an answer back that ended because the context was full, and the model goes on writing it.
  def test_an_answer_can_be_continued
    ask = [{'role' => 'user', 'content' => 'count'}]
    open = ->(m, before = ask) { NemoChonk::Chat.new([*before, {'role' => 'assistant', **m}], resume: true) }
    start = unmarked(NemoChonk::Chat.new(ask).prompt)
    assert_equal "#{start}1 2", unmarked(open.({'content' => '1 2'}).prompt)
    assert_equal "#{start}[THINK]hm[/THINK]1 2", unmarked(open.({'content' => '1 2', 'reasoning_content' => 'hm'}).prompt)
    thinking = open.({'content' => '', 'reasoning_content' => 'hm'})
    assert_equal "#{start}[THINK]hm", unmarked(thinking.prompt)
    assert thinking.thinking?
    refute open.({'content' => '1 2', 'reasoning_content' => 'hm'}).thinking?
    refute NemoChonk::Chat.new([*ask, {'role' => 'assistant', 'content' => '', 'reasoning_content' => 'hm'}]).thinking?
    earlier = [*ask, {'role' => 'assistant', 'content' => 'a'}, *ask]
    assert_includes unmarked(open.({'content' => 'b'}, earlier).prompt), 'a</s>'
    call = {'id' => 'x', 'function' => {'name' => 'f', 'arguments' => '{}'}}
    assert_raises(ArgumentError) { NemoChonk::Chat.new(ask, resume: true) }
    assert_raises(ArgumentError) { open.({'content' => '', 'tool_calls' => [call]}) }
  end

  # What is left after a chat was shortened: no first question, a note in its place, a result without its call.
  def test_shortened_chats_are_accepted
    call = {'id' => 'x', 'function' => {'name' => 'f', 'arguments' => '{}'}}
    prompt = unmarked(NemoChonk::Chat.new([{'role' => 'system', 'content' => 's'}, {'role' => 'assistant', 'content' => '', 'tool_calls' => [call]},
                                           {'role' => 'tool', 'tool_call_id' => 'x', 'content' => 'one'}, {'role' => 'user', 'content' => 'go on'}]).prompt)
    assert_includes prompt, '[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]one[/TOOL_RESULTS]'
    assert prompt.end_with?('[INST]go on[/INST]')
    assert_includes unmarked(NemoChonk::Chat.new([{'role' => 'tool', 'tool_call_id' => 'gone', 'content' => 'two'}, {'role' => 'user', 'content' => 'q'}]).prompt), '[TOOL_RESULTS]two'
  end

  # Writes these tokens one after another.
  class Writer
    def initialize(ids) = (@ids, @at = ids, -2) # the prompt's two tokens are read one by one
    def reset = nil
    def export_state = []
    def read(tokens) = (yield tokens; @at += 1 if tokens.size == 1)
    def candidates(_row) = [[@ids.fetch(@at), 1.0]]
  end

  def answer(ids, budget:, thinking: false)
    service = NemoChonk::Service.allocate
    {model: Writer.new(ids), session: nil, think: 1, end_think: 2, call: 3, arguments: 4, end: 0, specials: []}.each { |k, v| service.instance_variable_set("@#{k}", v) }
    session = NemoChonk::Session.new(service.instance_variable_get(:@model))
    service.instance_variable_set(:@session, session)
    prepared = NemoChonk::Service::Prepared.new([90, 91], NemoChonk::Sampling.new(top_k: 1), true, nil, budget, thinking)
    out = Hash.new { |h, k| h[k] = +'' }
    vocab = NemoChonk::Base::Vocab
    pieces, ends = vocab.method(:piece), vocab.method(:eog?)
    vocab.define_singleton_method(:piece) { |_, id| id.chr }
    vocab.define_singleton_method(:eog?) { |_, id| id.zero? }
    request = Citri::OpenAI::Request.new(chat: true, seed: 1, stops: [], reuse: true)
    finish = service.complete(prepared, request, 20, Citri::OpenAI::Timings.new) { |field, text| out[field] << text }
    [finish, out]
  ensure
    vocab.define_singleton_method(:piece, pieces) if pieces
    vocab.define_singleton_method(:eog?, ends) if ends
  end

  # Unsloth limits the thinking so that there is room for the answer.
  def test_thinking_ends_when_its_limit_is_reached
    text = [1, *'abcdef'.bytes, 2, *'xy'.bytes, 0]
    assert_equal ['stop', {reasoning_content: 'abcdef', content: 'xy'}], answer(text, budget: nil)
    assert_equal ['stop', {reasoning_content: 'abcdef', content: 'xy'}], answer(text, budget: 9)
    finish, out = answer([1, *'abcdef'.bytes, *'xy'.bytes, 0], budget: 3)
    assert_equal 'stop', finish
    assert_equal 'abc', out[:reasoning_content]
    refute_empty out[:content]
    assert_equal({reasoning_content: 'ab', content: 'c'}, answer([*'ab'.bytes, 2, *'c'.bytes, 0], budget: nil, thinking: true).last)
  end

  def read(*steps, stops: [])
    out = []
    reader = NemoChonk::Service::Reader.new(stops) { |field, value| out << [field, value] }
    steps.each { |s| s == :end ? reader.end_call : s.is_a?(Symbol) ? reader.switch(s) : reader.write(s) }
    reader.finish
    [out, reader.calls]
  end

  def test_answers_are_sorted_into_fields
    out, calls = read(:reasoning_content, 'hm', :content, 'Look: ', :name, 'get', :arguments, '{"a"', ': 1}', :end, :name, 'put', :arguments, '{}', :end)
    assert_equal [[:reasoning_content, 'hm'], [:content, 'Look: ']], out.first(2)
    assert_equal [['get', '{"a": 1}', 0], ['put', '{}', 1]], out.drop(2).map { |_, (c)| [c[:function][:name], c[:function][:arguments], c[:index]] }
    assert_equal 2, calls
  end

  def test_an_unfinished_call_is_not_shown
    assert_equal [[], 0], read(:name, 'get', :arguments, '{"a"')
  end

  # Three calls of a real chat, without the quote that opens the script. The model preferred the token ": to ":" there.
  BROKEN = JSON.parse(File.read(File.expand_path('fixtures/nemochonk_broken_calls.json', __dir__)))
  EVALUATE = {'type' => 'object', 'properties' => {'script' => {'type' => 'string'}}, 'required' => ['script']}.freeze

  def test_broken_calls_are_refused_at_the_missing_quote
    assert_equal 3, BROKEN.size
    BROKEN.each do |text|
      start = NemoChonk::Arguments.for(EVALUATE)
      assert start.after('{"script":')
      assert_nil start.after('{"script":r')
      assert_nil start.after(text)
      assert_raises(JSON::ParserError) { JSON.parse(text) }
      whole = text.sub('":', '":"')
      assert start.after(whole).complete?
      assert JSON.parse(whole)
    end
  end

  # Likes the first of these lists' tokens best, and knows only what it has written since the prompt [90, 91].
  class Chooser
    attr_reader :written, :drafted
    def initialize(&choices) = (@choices, @written, @drafted = choices, [], 0)
    def reset = @written = []
    def bytes_per_token = 1
    def export_state = [[@written.pack('l*')]]
    def import_state(_, state) = @written = state[0][0].unpack('l*')
    def read(tokens) = (@written += tokens; @rows = [@written]; yield tokens if block_given?)
    def check(tokens) = (@drafted += tokens.size - 1; @rows = tokens.each_index.map { |i| @written + tokens.first(i + 1) })
    def accept(count) = @written = @rows[count - 1]
    def candidates(row = 0) = @choices.call(@rows.fetch(row).drop(2)).each_with_index.map { |id, i| [id, 5.0 - i] }
    def greedy(row = 0) = candidates(row)[0][0]
  end

  # Tokens: 0 ends, 3 [TOOL_CALLS], 4 [ARGS], other bytes themselves, and these.
  PIECES = {300 => '":', 301 => '":"', 302 => '"}', 303 => 'return', 304 => 'run'}.freeze

  def call_tools(model, tools: {'run' => EVALUATE}, limit: 2000, temperature: 0, draft: true, before: 2)
    service = NemoChonk::Service.allocate
    values = {model: model, session: NemoChonk::Session.new(model), think: 1, end_think: 2, call: 3, arguments: 4, end: 0, draft: draft,
              specials: (0..4).map { |i| [i, "<#{i}>", 0] }, defaults: {temperature: 1.0}}
    values.each { |k, v| service.instance_variable_set("@#{k}", v) }
    prepared = NemoChonk::Service::Prepared.new([90, 91], NemoChonk::Sampling.new(temperature: temperature), true, nil, nil, false, tools)
    vocab = NemoChonk::Base::Vocab
    old = %i[piece eog?].to_h { |name| [name, vocab.method(name)] }
    vocab.define_singleton_method(:piece) { |_, id| (PIECES[id] || id.chr).b }
    vocab.define_singleton_method(:eog?) { |_, id| id.zero? }
    out = []
    service.define_singleton_method(:warn) { |*| nil }
    finish = service.complete(prepared, Citri::OpenAI::Request.new(chat: true, seed: 1, stops: [], reuse: true), limit, Citri::OpenAI::Timings.new) { |k, v| out << [k, v] }
    [finish, out]
  ensure
    old&.each { |name, method| vocab.define_singleton_method(name, method) }
  end

  # Writes `text` as arguments, but like the real model prefers ": and the bare word at the quote.
  def slips(text)
    body = text.delete_prefix('{"script')
    whole = [3, 304, 4, *'{"script'.bytes, 301, *body.sub(/\A":"?/, '').bytes, 0]
    Chooser.new do |written|
      at = written.size
      quote = written.include?(300) # it took the other token, and needs the quote as one of its own
      expected = quote ? [*whole.first(11), 300, 34, *whole.drop(12)] : whole
      next [300, 301, 65] if at == 11
      next [303, 114, 34] if at == 12 && quote
      [expected[at] || 0, 0, 65]
    end
  end

  def test_the_three_broken_calls_come_out_right
    BROKEN.each do |text|
      right = JSON.parse(text.sub('":', '":"'))
      [true, false].each do |draft|
        model = slips(text)
        finish, out = call_tools(model, draft: draft)
        assert_equal 'tool_calls', finish
        assert_equal [:tool_calls], out.map(&:first)
        assert_equal ['run', right], [out[0][1][0][:function][:name], JSON.parse(out[0][1][0][:function][:arguments])]
      end
    end
  end

  def test_only_tools_that_exist_are_called_and_nothing_follows_a_call
    # x is no tool, script is required, and a call that breaks off is not finished by a guess.
    choices = [[3], [120, 304], [0, 4], [120, 123], [125, 34], *'script'.bytes.map { |b| [303, b] }, [34], [58], [303, 34], [97], [0, 34], [65, 125]]
    finish, out = call_tools(Chooser.new { |w| choices.fetch(w.size, [0]) })
    assert_equal ['tool_calls', '{"script":"a"}'], [finish, out[0][1][0][:function][:arguments]]
    assert_raises(Citri::OpenAI::AnswerFailed) { call_tools(Chooser.new { |w| w.size < 12 ? choices[w.size] : [0] }) }
    done = [3, 304, 4, *'{"script":"a"}'.bytes]
    finish, out = call_tools(Chooser.new { |w| w.size < done.size ? [done[w.size]] : [65, 0] })
    assert_equal ['tool_calls', 1], [finish, out.size]
    assert_equal ['stop', [[:content, 'A']]], call_tools(Chooser.new { |w| w.empty? ? [3, 65] : [0] }, tools: {}) # no tools, no call
    assert_equal ['stop', []], call_tools(Chooser.new { |_| [3] }, tools: {})
  end

  # The rule makes this nearly impossible, so the calls are made unusable here.
  def test_an_unusable_call_is_written_again_twice_at_most
    done = [65, 3, 304, 4, *'{"script":"a"}'.bytes, 0]
    original = NemoChonk::Chat.method(:call)
    [1, 2, 3].each do |bad|
      tries = 0
      NemoChonk::Chat.define_singleton_method(:call) { |*args| (tries += 1) > bad ? original.call(*args) : nil }
      out = []
      run = -> { call_tools(Chooser.new { |w| [done.fetch(w.size)] }) }
      if bad > 2
        error = assert_raises(Citri::OpenAI::AnswerFailed, &run)
        assert_match(/tool.*cannot be run/, error.message)
      else
        finish, out = run.call
        assert_equal ['tool_calls', [:content, :tool_calls]], [finish, out.map(&:first)]
        assert_equal '{"script":"a"}', out[1][1][0][:function][:arguments]
      end
      assert_equal [bad + 1, 3].min, tries
    end
  ensure
    NemoChonk::Chat.define_singleton_method(:call, original)
  end

  def test_arguments_follow_the_schema
    types = {'n' => {'type' => 'integer'}, 'x' => {'type' => %w[number null]}, 'mode' => {'enum' => ['fast', 'slow', 3]}, 'on' => {'type' => 'boolean'},
             'list' => {'type' => 'array', 'items' => {'$ref' => '#/$defs/item'}}, 'any' => {}, 'one' => {'anyOf' => [{'type' => 'string'}, {'type' => 'object', 'properties' => {}}]}}
    schema = {'type' => 'object', 'properties' => types, 'required' => ['n'],
              '$defs' => {'item' => {'type' => 'object', 'properties' => {'é"' => {'const' => 'c'}}, 'required' => ['é"'], 'additionalProperties' => false}}}
    good = ['{"n":0}', '{ "n" : -12 , "x":1.5e+3}', '{"x":null,"n":1}', '{"mode":"slow","n":1}', '{"mode":3,"n":1}', '{"on":false,"n":7}', '{"n":1,"list":[]}',
            '{"n":1,"list":[{"é\\"":"c"}, {"é\\"": "c"}]}', '{"n":1,"any":[1,{"a":[true,"\\u00e9\\n"]}]}', '{"n":1,"one":"s"}', '{"n":1,"one":{"k":"v"}}']
    bad = ['{}', '{"x":1}', '{"n":1.5}', '{"n":01}', '{"n":"1"}', '{"n":1,"n":2}', '{"n":1,"mode":"fine"}', '{"n":1,"new":1}', '{"n":1,"on":0}', '{"n":1,}', '[1]', '{"n":1,"list":[{}]}',
           '{"n":1,"list":[1]}', "{\"n\":1,\"any\":\"a\nb\"}", '{"n":1,"any":"\\x"}', '{"n":1,"one":5}', "{#{' ' * 30}\"n\":1}"]
    good.each { |text| assert NemoChonk::Arguments.for(schema).after(text)&.complete?, text }
    good.each { |text| assert JSON.parse(text) }
    bad.each { |text| refute NemoChonk::Arguments.for(schema).after(text)&.complete?, text }
  end

  def test_long_scripts_with_quotes_backslashes_and_line_breaks
    rng = Random.new(5)
    parts = ['"', '\\', "\n", "\t", "'", '`${q}`', '/\\d+"/g', '}', '{', '//', 'é', '😀', 'return ', '<b class="x">', "\u0001"]
    200.times do |i|
      script = Array.new(i * 5) { parts.sample(random: rng) }.join
      [JSON.generate('script' => script), JSON.pretty_generate('script' => script), JSON.generate({'script' => script}, ascii_only: true)].each do |text|
        assert NemoChonk::Arguments.for(EVALUATE).after(text).complete?
        pieces = text.b.scan(/.{1,7}/mn) # tokens may end inside a letter
        assert pieces.reduce(NemoChonk::Arguments.for(EVALUATE)) { |state, piece| state.after(piece) }.complete?
        refute NemoChonk::Arguments.for(EVALUATE).after(text.sub(/"(?=[^"]*\z)/, ''))&.complete?
      end
    end
  end

  def test_sampling_order_and_limits
    row = [[7, 5.0], [8, 4.0], [9, -5.0]]
    draw = ->(rng = Random.new(1), recent: [], **options) { NemoChonk::Sampling.new(**options).draw(row, recent, rng) }
    assert_equal 7, draw.(temperature: 0)
    assert_equal 8, draw.(temperature: 0, presence_penalty: 2, recent: [7])
    assert_equal 8, draw.(temperature: 0, repetition_penalty: 2, recent: [7])
    many = ->(**options) { rng = Random.new(1); Array.new(4000) { draw.(rng, **options) }.tally }
    assert_equal [7], many.(top_k: 1).keys
    assert_equal [7], many.(top_p: 0.5).keys
    assert_equal [7, 8], many.(min_p: 0.005).keys.sort
    assert_in_delta 1 / (1 + Math.exp(-1)), many.(min_p: 0.005)[7] / 4000.0, 0.03
    assert_in_delta 1 / (1 + Math.exp(-2)), many.(min_p: 0.005, temperature: 0.5)[7] / 4000.0, 0.03
  end

  # A model whose state is the list of the tokens it read, which only a copy can take back.
  class FakeModel
    attr_reader :state, :caches, :reads
    def bytes_per_token = 1
    def initialize = (@state, @caches, @reads = [], [], [])
    def reset = @state = []
    def export_state = [@state.map(&:to_s)]
    def export_caches(count) = [@caches.first(count).map(&:to_s)]
    def import_caches(data) = @caches = data[0].map(&:to_i)
    def import_state(position, data) = (@state = data[0].map(&:to_i); raise 'wrong state' unless position == @state.size)
    def read(tokens)
      tokens.each_slice(100) do |part|
        @caches = @caches.first(@state.size) + part
        raise 'the caches are of another chat' unless @caches.first(@state.size) == @state
        @state += part
        @reads << part.size
        yield part
      end
    end
  end

  def test_sessions_never_mix_chats
    [3, 4, 5].each { |seed| assert_operator reused(seed, -> { 1 << 30 }), :>, 200 }
    [6, 7, 8].each { |seed| rng = Random.new(seed); reused(seed, -> { rng.rand(-1500..6000) }) }
  end

  # How many of 300 random requests found a part of their chat.
  def reused(seed, room)
    rng = Random.new(seed)
    model = FakeModel.new
    session = NemoChonk::Session.new(model, budget: 5000, room: room)
    system = Array.new(300) { rng.rand(9) }
    chats = Array.new(4) { system + Array.new(400) { rng.rand(9) } }
    starts = Array.new(300) do
      i = rng.rand(4)
      ids = chats[i]
      ids = ids.first(rng.rand(1..ids.size)) if rng.rand(5).zero?
      known = session.start(ids, reuse: rng.rand(20).positive?)
      assert_operator known, :<, ids.size
      session.read(ids, known, prefix: 300)
      assert_equal ids, model.state
      assert_equal ids, session.ids
      answer = Array.new(rng.rand(1..50)) { rng.rand(9) }
      answer.each { |id| session.append([id]) }
      assert_equal ids + answer, model.state
      next known if ids.size <= 300 # cut inside the system prompt
      chats[i] = ids + (rng.rand(2).zero? ? answer : answer.first(3)) + Array.new(20) { rng.rand(9) }
      known
    end
    starts.count(&:positive?)
  end

  def test_no_chat_is_kept_when_memory_is_short
    model = FakeModel.new
    room = 1 << 30
    session = NemoChonk::Session.new(model, room: -> { room })
    ask = ->(ids) { session.start(ids).tap { |known| session.read(ids, known) } }
    long = [1] + [3] * 2000
    ask.(long)
    ask.([5, 6, 7])
    assert_equal 2000, ask.(long)
    room = 100
    ask.([5, 6, 7])
    assert_equal 0, ask.(long)
    assert_equal long, model.state
  end

  def test_kept_chats_and_old_copies_go_when_memory_gets_short
    model = FakeModel.new
    room = 1 << 30
    session = NemoChonk::Session.new(model, room: -> { room })
    ask = ->(ids) { session.start(ids).tap { |known| session.read(ids, known, prefix: 2) } }
    held = -> { session.instance_variable_get(:@checkpoints).keys.sort }
    long = [1, 2] + [3] * 2000
    ask.(long)
    ask.(long + [4] * 10)
    ask.(long + [4] * 20)
    assert_equal [2, 2011, 2021], held.()
    ask.([5, 6, 7])
    room = -1
    session.spare
    assert_equal 0, ask.(long)
    ask.(long + [4] * 10)
    assert_equal [2, 2011], held.()
    assert_equal 2011, ask.(long + [4] * 9 + [8, 8])
    assert_equal long + [4] * 9 + [8, 8], model.state
  end

  def test_working_buffers_of_a_set_share_their_place_with_other_sets
    make = lambda do |work|
      [work[:always, 100], work[:a, 100, set: :one], work[:b, 100, set: :one], work[:c, 150, set: :two]]
    end
    work = NemoChonk::Work.fit(2, &make)
    always, a, b, c = make.(work)
    assert_equal a, c
    assert_operator b, :>=, a + 200
    assert_operator always, :>=, [b + 200, c + 300].max
    assert_raises(RangeError) { work[:d, 1000, set: :two] }
  end

  # Writes `text` whatever it read, but only if what it read is the text so far.
  class Reciter
    attr_reader :state, :runs

    def initialize(text) = (@text, @state, @runs = text, [], 0)

    def read(tokens)
      @state.concat(tokens)
      @runs += 1
      @rows = [@state == @text.first(@state.size) ? @text[@state.size] : -1]
      yield tokens
    end

    def check(tokens)
      @runs += 1
      @checked = tokens
      @rows = tokens.each_index.map { |i| (seen = @state + tokens.first(i + 1)) == @text.first(seen.size) ? @text[seen.size] : -1 }
    end

    def accept(count) = @state.concat(@checked.first(count))
    def greedy(row = 0) = @rows.fetch(row)
  end

  def recite(text, start, limit, draft: true)
    model = Reciter.new(text)
    session = NemoChonk::Session.new(model)
    session.append(text.first(start))
    now = 0.0
    continuation = NemoChonk::Continuation.new(session, (NemoChonk::Draft.new(text.first(start)) if draft), clock: -> { now += 0.01 })
    out, row = [], 0
    while out.size < limit
      out << model.greedy(row)
      row = continuation.next(out.last, limit - out.size) if out.size < limit
    end
    continuation.finish
    assert_equal text.first(start + limit - 1), model.state
    assert_equal model.state, session.ids
    [out, model.runs, continuation]
  end

  def test_drafting_changes_the_number_of_runs_but_not_the_text
    rng = Random.new(3)
    file = Array.new(300) { rng.rand(1000) }
    edited = file.each_slice(40).flat_map { |part| [*part.first(38), rng.rand(1000)] } # small changes all over
    text = file + edited + Array.new(8) { 5 }
    (1..40).each do |limit|
      out, = recite(text, file.size + 3, limit)
      assert_equal text[file.size + 3, limit], out
    end
    out, runs, continuation = recite(text, file.size + 3, 250)
    assert_equal text[file.size + 3, 250], out
    assert_operator runs, :<, 90
    assert_operator continuation.accepted, :<=, continuation.checked
  end

  def test_no_drafting_where_nothing_repeats_or_guesses_are_wrong
    rng = Random.new(4)
    plain = Array.new(600) { |i| i }
    assert_equal 0, recite(plain, 100, 400).last.checked
    # Three familiar tokens, always followed by something else.
    traps = (0...150).flat_map { |i| [7, 8, 9, 1000 + rng.rand(100_000)] }
    assert_operator recite(traps, 200, 390).last.checked, :<=, 14
  end

  def test_a_side_question_does_not_cost_the_chat
    model = FakeModel.new
    session = NemoChonk::Session.new(model)
    ask = ->(ids) { session.start(ids).tap { |known| session.read(ids, known, prefix: 2) } }
    long = [1, 2] + [3] * 2000
    ask.(long)
    session.append([4])
    ask.([5, 6, 7])
    assert_equal long.size - 1, ask.(long + [4, 8])
  end
end
