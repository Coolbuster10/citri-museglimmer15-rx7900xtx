require 'minitest/autorun'
require 'stringio'
require 'rack/mock_request'
require 'citri/engine/nemochonk'

# Every request that Unsloth Desktop sends gets an answer, without a model.
class UnslothRequestsTest < Minitest::Test
  NemoChonk = Citri::Engine::NemoChonk
  LIST = JSON.parse(File.read(File.join(__dir__, 'unsloth_requests.json')))
  TOOL = LIST['answered']['tools'][1]['tools'][0]

  # The real service up to the model, which says "x".
  class Service < NemoChonk::Service
    attr_reader :seen

    def initialize
      @context_size, @model_id, @reasoning, @vocab, @specials, @instruction = 4096, 'fake', 'high', :vocab, [], 1
      @defaults = {temperature: 0.6, top_p: 0.95, min_p: 0.0, top_k: 0}
      @seen = []
    end

    def tokenize(text, **) = text.bytes

    def complete(prepared, _request, _limit, timings)
      @seen << prepared
      timings.start_prompt(prepared.prompt_tokens, 0)
      timings.finish_prompt
      timings.record_token
      yield :content, 'x'
      ['stop', 0]
    end
  end

  def setup
    Citri::OpenAI.instance_variable_get(:@told).clear
    @service = Service.new
    @kept = [[NemoChonk::Base::Vocab, :tokens], [NemoChonk::Base::Chat, :tokens]].map { |owner, name| [owner, name, owner.method(name)] }
    @kept.each { |owner, name, _| owner.define_singleton_method(name) { |*, **| [1, 2] } }
  end

  def teardown = @kept.each { |owner, name, method| owner.define_singleton_method(name, method) }

  def post(path, data)
    status, _, body = @service.call(Rack::MockRequest.env_for(path, method: 'POST', input: JSON.generate(data), 'CONTENT_TYPE' => 'application/json'))
    return [status, body.join] unless body.respond_to?(:call)
    io = StringIO.new
    body.call(io)
    [status, io.string]
  end

  def test_every_request_is_answered
    LIST['answered'].each do |name, (path, data)|
      # Unsloth's check after loading. The core has no such route, and Unsloth then goes on without it.
      next if path == '/completion'
      status, body = nil
      capture_io { status, body = post(path, data) }
      assert_equal 200, status, "#{name}: #{body}"
      refute_includes body, '"error"', name
    end
  end

  def test_every_value_that_unsloth_allows
    chat = LIST['answered']['chat'][1]
    drawn = LIST['ranges'].to_h do |field, values|
      @service.seen.clear
      values.each do |value|
        capture_io do
          status, body = post('/v1/chat/completions', chat.merge(field => value))
          assert_equal 200, status, "#{field} #{value}: #{body}"
        end
      end
      row = [[7, 3.0], [8, 2.0], [9, 1.0]]
      [field, @service.seen.map { |prepared| rng = Random.new(1); Array.new(300) { prepared.sampling.draw(row, [], rng) }.uniq.size }]
    end
    assert_equal [3, 3, 1, 3, 3, 3, 3, 3], drawn['top_k']
    assert_equal [1, 1, 1, 3], drawn['top_p']
    assert_equal [3, 3, 1], drawn['min_p']
    assert_equal 1, drawn['temperature'][0]
  end

  def test_what_is_not_possible_is_logged_once
    chat = LIST['answered']['chat'][1].merge('a_later_field' => 1, 'chat_template_kwargs' => {'reasoning_effort' => 'medium'})
    _, log = capture_io { 3.times { post('/v1/chat/completions', chat) } }
    assert_equal ['citri: "a_later_field" is not supported and ignored', 'citri: reasoning_effort "medium" is not possible, high is used'],
                 log.lines(chomp: true).grep(/not (supported|possible)/)
  end

  def test_a_promised_form_is_refused
    chat = LIST['answered']['chat'][1].merge('tools' => [TOOL])
    LIST['refused'].each do |field, values|
      values.each do |value|
        status, body = post('/v1/chat/completions', chat.merge(field => value))
        assert_equal 400, status, field
        assert_includes JSON.parse(body).dig('error', 'message'), field
      end
    end
  end

  def test_the_prompt_shows_the_tools_that_it_should
    _, data = LIST['answered']['more tools may be called than the prompt shows']
    chat = NemoChonk::Chat.new(data['messages'], tools: data['tools'], shown: data['chat_template_kwargs']['tools'])
    assert_includes chat.prompt, '"lookup"'
    refute_includes chat.prompt, '"now"'
    assert_equal %w[lookup now], chat.schemas.keys
  end
end
