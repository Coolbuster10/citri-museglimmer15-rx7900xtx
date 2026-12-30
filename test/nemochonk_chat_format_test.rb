require 'minitest/autorun'
require 'citri/engine/nemochonk'

# The file's own chat template decides whether the engine may write the chats itself.
class NemoChonkChatFormatTest < Minitest::Test
  ChatFormat, Template, Chat = Citri::Engine::NemoChonk::ChatFormat, Citri::Engine::MuseGlimmer15::RX7900XTX::Template, Citri::Engine::NemoChonk::Chat

  def test_json_is_written_as_templates_do
    ChatFormat::TOOLS.each { |tool| assert_equal Template.render('{{ tool | tojson }}', JSON.generate(tool: tool)), Chat.json(tool) }
  end

  def test_other_templates_are_refused
    ["{{ messages[0].content }}", '{% broken', '', nil].each { |source| assert_raises(ArgumentError) { ChatFormat.new(source, '<s>') } }
  end

  # NEMOCHONK_CHAT_TEMPLATE names a file with the model's own template, which is not part of this repository.
  def test_the_models_own_template
    skip 'set NEMOCHONK_CHAT_TEMPLATE' unless ENV['NEMOCHONK_CHAT_TEMPLATE']
    source = File.read(ENV['NEMOCHONK_CHAT_TEMPLATE'])
    assert_equal 'high', ChatFormat.new(source, '<s>').default
    %w([SYSTEM_PROMPT] [AVAILABLE_TOOLS] [INST] [/INST] [THINK] [ARGS] [TOOL_RESULTS]).each do |text|
      assert_includes source, text
      assert_raises(ArgumentError, text) { ChatFormat.new(source.gsub(text, text.sub(']', 'X]')), '<s>') }
    end
  end
end
