require 'json'

module Citri
  module Engine
    module NemoChonk
      # Follows the arguments of a tool call byte by byte, and knows which bytes keep them valid JSON for the tool's
      # schema: types, enum and const, the names of properties and which are required, items, anyOf, oneOf and local
      # $ref. Limits such as pattern, minimum or maxLength are left to the tool.
      #
      # Never changes: `after` returns the state behind some bytes, or nil if they cannot stand there. Where a schema
      # allows several forms, all that still fit are followed. A form is a list of open frames, [frame, rest].
      class Arguments
        TYPES = %w[object array string number integer boolean null].freeze
        LITERALS = {'boolean' => %w[true false], 'null' => %w[null]}.freeze
        SPACE = " \n\r\t".bytes.freeze
        BLANKS = 24 # in a row. A model that writes more does not stop any more
        DEEPEST = 32 # frames
        QUOTE, ESCAPE, COMMA, COLON = '"\\,:'.bytes
        # A number's states, and what each byte leads to.
        DIGITS = '0123456789'.bytes.freeze
        NUMBER = {
          start: {'-' => :minus, '0' => :zero, '1-9' => :whole}, minus: {'0' => :zero, '1-9' => :whole}, zero: {'.' => :dot, 'e' => :power},
          whole: {'0-9' => :whole, '.' => :dot, 'e' => :power}, dot: {'0-9' => :part}, part: {'0-9' => :part, 'e' => :power},
          power: {'+' => :sign, '-' => :sign, '0-9' => :last}, sign: {'0-9' => :last}, last: {'0-9' => :last}
        }.transform_values do |ways|
          ways.flat_map { |on, to| (on == '0-9' ? DIGITS : on == '1-9' ? DIGITS.drop(1) : on == 'e' ? 'eE'.bytes : on.bytes).map { |b| [b, to] } }.to_h
        end.freeze
        ENDS = %i[zero whole part last].freeze # where a number may be complete

        Any = {}.freeze
        Obj = Struct.new(:properties, :required, :others) # others: the schema of properties without a name here, or nil

        # The start of an object for this schema.
        def self.for(schema)
          root = schema.is_a?(Hash) ? schema : Any
          new(root, [[[:value, root.merge('type' => 'object')], nil]], 0)
        end

        def initialize(root, forms, blanks) = (@root, @forms, @blanks = root, forms, blanks)

        def after(bytes)
          forms, blanks = @forms, @blanks
          bytes.each_byte do |byte|
            space = SPACE.include?(byte) && forms.any? { |frame, _| frame && !%i[string key].include?(frame[0]) }
            blanks = space ? blanks + 1 : 0
            forms = forms.flat_map { |form| step(form, byte) }.uniq
            return if forms.empty? || blanks > BLANKS
          end
          Arguments.new(@root, forms, blanks)
        end

        def complete? = @forms.include?(nil)

        private

        # The forms that this one can have after a byte.
        def step(form, byte)
          return [] unless form
          frame, rest = form
          case frame[0]
          when :value
            return [form] if SPACE.include?(byte)
            starts(frame[1], rest, byte)
          when :literal
            text, at = frame[1], frame[2]
            return [] unless text.getbyte(at) == byte
            [at + 1 == text.bytesize ? rest : [[:literal, text, at + 1], rest]]
          when :string then string(form, byte)
          when :number
            to = NUMBER[frame[1]][byte]
            return %i[dot power].include?(to) && frame[2] ? [] : [[[:number, to, frame[2]], rest]] if to
            ENDS.include?(frame[1]) ? step(rest, byte) : []
          when :key then key(frame, rest, byte)
          when :colon
            return [form] if SPACE.include?(byte)
            byte == COLON ? [[[:value, frame[1]], rest]] : []
          when :object then object(form, byte)
          when :array
            return [form] if SPACE.include?(byte)
            _, items, state = frame
            return [rest] if byte == 93 && state != :more
            inside = [[:array, items, :next], rest]
            return starts(items, inside, byte) if state == :first || state == :more
            byte == COMMA ? [[[:array, items, :more], rest]] : []
          end
        end

        def string((frame, rest), byte)
          case frame[1]
          when :text
            return [rest] if byte == QUOTE
            return [[[:string, :escape], rest]] if byte == ESCAPE
            byte >= 32 ? [[frame, rest]] : []
          when :escape
            return [[[:string, 4], rest]] if byte == 117
            '"\\/bfnrt'.include?(byte.chr) ? [[[:string, :text], rest]] : []
          else
            return [] unless byte.chr.match?(/\h/)
            [[[:string, frame[1] == 1 ? :text : frame[1] - 1], rest]]
          end
        end

        # frame: the object's schema, the names so far, and whether a name may, must or cannot come next.
        def object(form, byte)
          frame, rest = form
          return [form] if SPACE.include?(byte)
          _, type, seen, state = frame
          return (type.required - seen).empty? ? [rest] : [] if byte == 125 && state != :more
          return byte == COMMA && more?(type, seen) ? [[[:object, type, seen, :more], rest]] : [] if state == :next
          byte == QUOTE && more?(type, seen) ? [[[:key, type, seen, ''.b, false], rest]] : []
        end

        def more?(type, seen) = type.others || (type.properties.keys - seen).any?

        def key((_, type, seen, text, escaped), rest, byte)
          if byte == QUOTE && !escaped
            name = JSON.parse("\"#{text.dup.force_encoding('UTF-8')}\"") rescue (return [])
            schema = type.properties.fetch(name) { type.others }
            return [] if schema.nil? || seen.include?(name)
            return [[[:colon, schema], [[:object, type, [*seen, name], :next], rest]]]
          end
          return [] if byte < 32
          text += byte.chr
          return [] unless type.others || (type.properties.keys - seen).any? { |name| JSON.generate(name).b.byteslice(1..-2).start_with?(text) }
          [[[:key, type, seen, text, byte == ESCAPE && !escaped], rest]]
        end

        # The forms of a value of this schema that begin with this byte.
        def starts(schema, rest, byte)
          depth, open = 0, rest
          (depth += 1; open = open[1]) while open
          return [] if depth > DEEPEST
          kinds(schema).flat_map do |kind, detail|
            case kind
            when :literal then detail.getbyte(0) == byte ? step([[:literal, detail, 0], rest], byte) : []
            when 'string' then byte == QUOTE ? [[[:string, :text], rest]] : []
            when 'number', 'integer' then step([[:number, :start, kind == 'integer'], rest], byte)
            when 'array' then byte == 91 ? [[[:array, detail, :first], rest]] : []
            when 'object' then byte == 123 ? [[[:object, detail, [], :first], rest]] : []
            end
          end
        end

        # What a value of this schema can be: pairs of a type or :literal, and its details.
        def kinds(schema, depth = 0)
          schema = Any unless schema.is_a?(Hash) && depth < 8
          if (path = schema['$ref']).is_a?(String)
            target = path.start_with?('#') ? path.split('/').drop(1).reduce(@root) { |at, name| at.is_a?(Hash) ? at[name.gsub('~1', '/').gsub('~0', '~')] : nil } : nil
            return kinds(target, depth + 1)
          end
          return schema['enum'].map { |v| [:literal, JSON.generate(v).b] } if schema['enum'].is_a?(Array) && schema['enum'].any?
          return [[:literal, JSON.generate(schema['const']).b]] if schema.key?('const')
          own = schema.reject { |k, _| %w[anyOf oneOf allOf].include?(k) }
          several = schema['anyOf'] || schema['oneOf']
          return several.flat_map { |s| kinds(join([own, s]), depth + 1) }.uniq if several.is_a?(Array) && several.any?
          return kinds(join([own, *schema['allOf']]), depth + 1) if schema['allOf'].is_a?(Array)
          types = [*schema['type']] & TYPES
          types = schema['properties'] ? ['object'] : schema['items'] ? ['array'] : TYPES if types.empty?
          types.flat_map do |type|
            case type
            when 'boolean', 'null' then LITERALS[type].map { |text| [:literal, text.b] }
            when 'array' then [[type, schema['items'] || Any]]
            when 'object' then [[type, object_of(schema)]]
            else [[type, nil]]
            end
          end
        end

        def join(schemas)
          schemas = schemas.select { |s| s.is_a?(Hash) }
          schemas.reduce(Any) do |all, one|
            all.merge(one) { |k, a, b| k == 'properties' ? a.merge(b) : k == 'required' ? a | b : b }
          end
        end

        # As in llama.cpp, names that the schema does not have are only allowed where it says so or names none.
        def object_of(schema)
          properties = schema['properties'].is_a?(Hash) ? schema['properties'] : {}
          others = schema.fetch('additionalProperties', properties.empty?)
          others = others == true ? Any : others.is_a?(Hash) ? others : nil
          required = [*schema['required']]
          required &= properties.keys unless others
          Obj.new(properties, required, others)
        end
      end

      # Follows what the model writes and knows which tokens may come next. Outside of a tool call that is every token
      # but the one that begins a call when there are no tools. Never changes, as above.
      class Rule
        Tokens = Struct.new(:call, :arguments, :control, :piece, :eog)

        # tools: the schemas by name. control: the ids of all control tokens.
        def initialize(tokens, tools, state = nil, value = nil) = (@tokens, @tools, @state, @value = tokens, tools, state, value)

        def inside? = !@state.nil? && @state != :done
        def done? = @state == :done

        # Whether anything has to be checked.
        def free? = @state.nil? && @tools.any?

        # The rule after this token, or nil if it cannot stand here.
        def after(id)
          t = @tokens
          return (with(:name, ''.b) if @tools.any?) if id == t.call && !inside?
          return self if @state.nil?
          return (self if t.eog.call(id)) if @state == :done
          if id == t.arguments
            return @state == :name && @tools.key?(@value.dup.force_encoding('UTF-8')) ? with(:arguments, Arguments.for(@tools[@value.dup.force_encoding('UTF-8')])) : nil
          end
          return if t.control.key?(id) || t.eog.call(id)
          bytes = t.piece.call(id).b
          return if bytes.empty?
          if @state == :name
            text = @value + bytes
            return (with(:name, text) if @tools.any? { |name, _| name.b.start_with?(text) })
          end
          value = @value.after(bytes) or return
          with(value.complete? ? :done : :arguments, value)
        end

        private

        def with(state, value) = Rule.new(@tokens, @tools, state, value)
      end
    end
  end
end
