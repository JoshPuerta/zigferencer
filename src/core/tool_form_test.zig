//! The tests of `tool_form.zig`.
//!
//! Goldens. Each golden follows the template lines that it names, in the template dumps of the
//! model files. The JSON bytes follow the Python `json.dumps` rules of the module header.
//!
//! Invariants. A rendered call parses back to its name and its arguments in every form. A body
//! that breaks the grammar of its form returns an error. Each plain range holds request text only.

const std = @import("std");
const limits = @import("limits.zig");
const prop = @import("utils/prop.zig");
const tool_form = @import("tool_form.zig");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const ObjectMap = std.json.ObjectMap;
const ToolForm = tool_form.ToolForm;
const Out = tool_form.Out;
const testing = std.testing;

// -- constants --------------------------------------------------------------

const forms = [_]ToolForm{ .qwen35_xml, .bonsai_xml, .qwen4_xml, .llama_json, .inkling_json };

const weather_tool =
    \\{"type": "function", "function": {"name": "get_weather", "description": "Get the weather.",
    \\ "parameters": {"type": "object", "properties": {"city": {"type": "string"},
    \\ "days": {"type": "integer"}}, "required": ["city"]}}}
;

const bare_tool =
    \\{"name": "add", "parameters": {"type": "object", "properties": {}}}
;

const weather_args =
    \\{"city": "Paris é\n\"q\"", "days": 3, "units": {"metric": true, "z": [1, 2.5]},
    \\ "flag": true, "none": null, "ratio": 1.5, "big": 1e16, "small": 1e-05, "list": [1, "a"]}
;

const inkling_args =
    \\{"b": 1, "B": {"z": 1, "y": [1, 2]}, "a": "x"}
;

/// Qwen3.5-9B and Bonsai lines 45-60 and 47-53: the head, each tool after a newline, the tail.
const qwen35_tools_golden =
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"func" ++
    "tion\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather" ++
    ".\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"" ++
    "string\"}, \"days\": {\"type\": \"integer\"}}, \"required\": [\"city\"]}}}\n{\"name" ++
    "\": \"add\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}\n</tools>\n" ++
    "\nIf you choose to call a function ONLY reply in the following format with NO suffix" ++
    ":\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>" ++
    "\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the " ++
    "second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_c" ++
    "all>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: a" ++
    "n inner <function=...></function> block must be nested within <tool_call></tool_call" ++
    "> XML tags\n- Required parameters MUST be specified\n- You may provide optional reas" ++
    "oning for your function call in natural language BEFORE the function call, but NOT a" ++
    "fter\n- If there is no function call available, answer the question like normal with" ++
    " your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// Qwen4 lines 55-71: each tool on its own line, a bare tool wrapped as a function entry.
const qwen4_tools_golden =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou " ++
    "are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"" ++
    "type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"G" ++
    "et the weather.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\":" ++
    " {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}, \"required\": [\"city\"" ++
    "]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"add\", \"parameters\": {\"" ++
    "type\": \"object\", \"properties\": {}}}}\n</tools>\n\nIf you choose to call a funct" ++
    "ion, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={" ++
    "parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

/// Llama-3.1 Q8_0 lines 54-62: the instruction, then each tool as `tojson(indent=4)` and two
/// newlines. The user content that follows belongs to the chat render.
const llama_tools_golden =
    "Given the following functions, please respond with a JSON for a function call with i" ++
    "ts proper arguments that best answers the given prompt.\n\nRespond in the format {\"" ++
    "name\": function name, \"parameters\": dictionary of argument name and its value}.Do" ++
    " not use variables.\n\n{\n    \"type\": \"function\",\n    \"function\": {\n        " ++
    "\"name\": \"get_weather\",\n        \"description\": \"Get the weather.\",\n        " ++
    "\"parameters\": {\n            \"type\": \"object\",\n            \"properties\": {" ++
    "\n                \"city\": {\n                    \"type\": \"string\"\n           " ++
    "     },\n                \"days\": {\n                    \"type\": \"integer\"\n   " ++
    "             }\n            },\n            \"required\": [\n                \"city" ++
    "\"\n            ]\n        }\n    }\n}\n\n{\n    \"name\": \"add\",\n    \"parameter" ++
    "s\": {\n        \"type\": \"object\",\n        \"properties\": {}\n    }\n}\n\n";

/// Inkling lines 23-38: four keys per tool, the list sorted and compact.
const inkling_tools_golden =
    "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Get the weather.\"," ++
    "\"name\":\"get_weather\",\"parameters\":{\"properties\":{\"city\":{\"type\":\"string" ++
    "\"},\"days\":{\"type\":\"integer\"}},\"required\":[\"city\"],\"type\":\"object\"},\"" ++
    "type\":\"function\"},{\"description\":\"\",\"name\":\"add\",\"parameters\":{\"proper" ++
    "ties\":{},\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>";

/// Qwen3.5-9B lines 112-127 and 122: a scalar takes the Python `str`, a mapping `tojson`.
const qwen35_call_golden =
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis \xc3\xa9\n\"q\"\n</para" ++
    "meter>\n<parameter=days>\n3\n</parameter>\n<parameter=units>\n{\"metric\": true, \"z" ++
    "\": [1, 2.5]}\n</parameter>\n<parameter=flag>\nTrue\n</parameter>\n<parameter=none>" ++
    "\nNone\n</parameter>\n<parameter=ratio>\n1.5\n</parameter>\n<parameter=big>\n1e+16\n" ++
    "</parameter>\n<parameter=small>\n1e-05\n</parameter>\n<parameter=list>\n[1, \"a\"]\n" ++
    "</parameter>\n</function>\n</tool_call>";

/// Bonsai line 138: every non-string takes `tojson`.
const bonsai_call_golden =
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis \xc3\xa9\n\"q\"\n</para" ++
    "meter>\n<parameter=days>\n3\n</parameter>\n<parameter=units>\n{\"metric\": true, \"z" ++
    "\": [1, 2.5]}\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=none>" ++
    "\nnull\n</parameter>\n<parameter=ratio>\n1.5\n</parameter>\n<parameter=big>\n1e+16\n" ++
    "</parameter>\n<parameter=small>\n1e-05\n</parameter>\n<parameter=list>\n[1, \"a\"]\n" ++
    "</parameter>\n</function>\n</tool_call>";

/// Qwen4 lines 81-91: a non-string takes `tojson`.
const qwen4_call_golden =
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis \xc3\xa9\n\"q\"\n</para" ++
    "meter>\n<parameter=days>\n3\n</parameter>\n<parameter=units>\n{\"metric\": true, \"z" ++
    "\": [1, 2.5]}\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=none>" ++
    "\nnull\n</parameter>\n<parameter=ratio>\n1.5\n</parameter>\n<parameter=big>\n1e+16\n" ++
    "</parameter>\n<parameter=small>\n1e-05\n</parameter>\n<parameter=list>\n[1, \"a\"]\n" ++
    "</parameter>\n</function>\n</tool_call>";

/// Llama-3.1 Q8_0 lines 85-89: the name with no escape, the arguments with `tojson`.
const llama_call_golden =
    "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris \xc3\xa9\\n\\\"q\\\"" ++
    "\", \"days\": 3, \"units\": {\"metric\": true, \"z\": [1, 2.5]}, \"flag\": true, \"n" ++
    "one\": null, \"ratio\": 1.5, \"big\": 1e+16, \"small\": 1e-05, \"list\": [1, \"a\"]}" ++
    "}";

/// Inkling lines 113-120: the top keys sorted, a nested object in its own order, compact.
const inkling_call_golden =
    "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"" ++
    "args\":{\"B\":{\"z\":1,\"y\":[1,2]},\"a\":\"x\",\"b\":1}}<|end_message|>";

const float_values = [_]f64{
    0.0,    -0.0,  1.0,     1.5,           0.1,   1e15,      1e16,   1.25e16,
    0.0001, 1e-05, 1.5e-07, 123456789.125, 1e100, -2.5e-300, 5e-324,
};

/// The Python `repr` of each value of `float_values`.
const float_golden =
    "0.0 -0.0 1.0 1.5 0.1 1000000000000000.0 1e+16 1.25e+16 0.0001 1e-05 1.5e-07 12345678" ++
    "9.125 1e+100 -2.5e-300 5e-324";

// -- helpers ----------------------------------------------------------------

fn parseValue(arena: Allocator, text: []const u8) !Value {
    return std.json.parseFromSliceLeaky(Value, arena, text, .{});
}

/// A JSON array nested `depth` levels deep.
fn nested(arena: Allocator, depth: usize) ![]const u8 {
    const text = try arena.alloc(u8, 2 * depth);
    @memset(text[0..depth], '[');
    @memset(text[depth..], ']');
    return text;
}

/// The plain ranges are sorted, disjoint, not empty, and inside the text.
fn expectPlainShape(out: *const Out) !void {
    var last_end: usize = 0;
    for (out.plain.items, 0..) |range, i| {
        try testing.expect(range.start < range.end);
        try testing.expect(range.end <= out.text.items.len);
        if (i > 0) {
            try testing.expect(range.start > last_end);
        }
        last_end = range.end;
    }
}

fn inPlain(out: *const Out, at: usize) bool {
    for (out.plain.items) |range| {
        if (range.start <= at and at < range.end) return true;
    }
    return false;
}

fn checkRoundTrip(_: void, seed: u64) !void {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng = std.Random.DefaultPrng.init(seed);
    const random = prng.random();

    const name = try genName(arena, random);
    var args: ObjectMap = .empty;
    var properties: ObjectMap = .empty;
    const arg_count = random.uintAtMost(usize, 6);
    for (0..arg_count) |_| {
        const key = try genText(arena, random, "abcxyz_0 <\xc3\xa9", 1, 8);
        if (args.contains(key)) continue;
        const value = try genValue(arena, random, 3);
        try args.put(arena, key, value);
        var schema: ObjectMap = .empty;
        try schema.put(arena, "type", .{ .string = schemaType(value) });
        try properties.put(arena, key, .{ .object = schema });
    }

    var parameters: ObjectMap = .empty;
    try parameters.put(arena, "type", .{ .string = "object" });
    try parameters.put(arena, "properties", .{ .object = properties });
    var function: ObjectMap = .empty;
    try function.put(arena, "name", .{ .string = name });
    try function.put(arena, "parameters", .{ .object = parameters });
    var tool: ObjectMap = .empty;
    try tool.put(arena, "type", .{ .string = "function" });
    try tool.put(arena, "function", .{ .object = function });
    const tools = [_]Value{.{ .object = tool }};

    for (forms) |form| {
        var out: Out = .init(arena);
        try tool_form.renderCall(form, &out, .{ .name = name, .arguments = args });
        try expectPlainShape(&out);
        const call = callText(form, out.text.items);
        const parsed = try tool_form.parseCall(form, arena, call, &tools);
        try testing.expectEqualStrings(name, parsed.name);
        const back = try parseValue(arena, parsed.arguments_json);
        try testing.expect(jsonEqual(.{ .object = args }, back));

        // The tool section renders, and holds the tool name.
        var section: Out = .init(arena);
        try tool_form.renderTools(form, &section, &tools);
        try testing.expect(std.mem.find(u8, section.text.items, name) != null);
    }
}

/// The body between the call tags that the scan of the reply hands to the parse.
fn callText(form: ToolForm, text: []const u8) tool_form.CallText {
    switch (form) {
        .none => unreachable,
        .qwen35_xml, .bonsai_xml, .qwen4_xml => {
            const open = "<tool_call>";
            const close = "</tool_call>";
            std.debug.assert(std.mem.startsWith(u8, text, open));
            std.debug.assert(std.mem.endsWith(u8, text, close));
            return .{ .body = text[open.len .. text.len - close.len] };
        },
        .llama_json => return .{ .body = text },
        .inkling_json => {
            const header = "<|message_model|>";
            const open = "<|content_invoke_tool_json|>";
            const close = "<|end_message|>";
            const open_at = std.mem.find(u8, text, open).?;
            std.debug.assert(std.mem.endsWith(u8, text, close));
            return .{
                .body = text[open_at + open.len .. text.len - close.len],
                .header = text[header.len..open_at],
            };
        },
    }
}

fn genName(arena: Allocator, random: std.Random) ![]const u8 {
    const alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-";
    return genText(arena, random, alphabet, 1, limits.openai_max_tool_name_bytes);
}

/// A text from whole alphabet entries. A multibyte entry keeps its bytes together, so the text
/// stays valid UTF-8. No `</` appears, because the XML forms end a value at its first close tag.
fn genText(
    arena: Allocator,
    random: std.Random,
    alphabet: []const u8,
    min: usize,
    max: usize,
) ![]u8 {
    const len = random.intRangeAtMost(usize, min, max);
    var text: std.ArrayList(u8) = .empty;
    for (0..len) |_| {
        const at = random.uintLessThan(usize, alphabet.len);
        if (alphabet[at] >= 0x80) {
            const start = if (alphabet[at] < 0xc0) at - 1 else at;
            try text.appendSlice(arena, alphabet[start .. start + 2]);
        } else if (alphabet[at] == '/' and text.items.len > 0 and text.getLast() == '<') {
            try text.append(arena, '_');
        } else {
            try text.append(arena, alphabet[at]);
        }
    }
    return text.items;
}

fn genValue(arena: Allocator, random: std.Random, depth: u32) !Value {
    const kinds: u32 = if (depth == 0) 5 else 7;
    switch (random.uintLessThan(u32, kinds)) {
        0 => return .null,
        1 => return .{ .bool = random.boolean() },
        2 => return .{ .integer = random.int(i64) >> random.uintLessThan(u6, 63) },
        3 => return .{ .float = genFloat(random) },
        4 => {
            const alphabet = "ab Z9<>/\"\\\n\t\x01{}[]:,\xc3\xa9";
            return .{ .string = try genText(arena, random, alphabet, 0, 12) };
        },
        5 => {
            var array: std.json.Array = .init(arena);
            for (0..random.uintAtMost(usize, 3)) |_| {
                try array.append(try genValue(arena, random, depth - 1));
            }
            return .{ .array = array };
        },
        else => {
            var object: ObjectMap = .empty;
            for (0..random.uintAtMost(usize, 3)) |_| {
                const key = try genText(arena, random, "kq\"\n\xc3\xa9", 0, 4);
                try object.put(arena, key, try genValue(arena, random, depth - 1));
            }
            return .{ .object = object };
        },
    }
}

/// A finite float: a short decimal, a power of ten at the edge of the fixed form, or any bits.
fn genFloat(random: std.Random) f64 {
    switch (random.uintLessThan(u32, 3)) {
        0 => return @as(f64, @floatFromInt(random.intRangeAtMost(i32, -9999, 9999))) / 8.0,
        1 => {
            const exponent = random.intRangeAtMost(i32, -7, 18);
            return std.math.pow(f64, 10, @floatFromInt(exponent));
        },
        else => while (true) {
            const value: f64 = @bitCast(random.int(u64));
            if (std.math.isFinite(value)) return value;
        },
    }
}

fn schemaType(value: Value) []const u8 {
    return switch (value) {
        .null => "null",
        .bool => "boolean",
        .integer, .number_string => "integer",
        .float => "number",
        .string => "string",
        .array => "array",
        .object => "object",
    };
}

/// Deep equality of two JSON values. A float equals in its bits, so `-0.0` differs from `0.0`.
fn jsonEqual(a: Value, b: Value) bool {
    switch (a) {
        .null => return b == .null,
        .bool => |x| return b == .bool and b.bool == x,
        .integer => |x| return b == .integer and b.integer == x,
        .float => |x| return b == .float and
            @as(u64, @bitCast(b.float)) == @as(u64, @bitCast(x)),
        .number_string => |x| return b == .number_string and std.mem.eql(u8, x, b.number_string),
        .string => |x| return b == .string and std.mem.eql(u8, x, b.string),
        .array => |x| {
            if (b != .array or b.array.items.len != x.items.len) return false;
            for (x.items, b.array.items) |left, right| {
                if (!jsonEqual(left, right)) return false;
            }
            return true;
        },
        .object => |x| {
            if (b != .object or b.object.count() != x.count()) return false;
            var it = x.iterator();
            while (it.next()) |entry| {
                const right = b.object.get(entry.key_ptr.*) orelse return false;
                if (!jsonEqual(entry.value_ptr.*, right)) return false;
            }
            return true;
        },
    }
}

// -- tests ------------------------------------------------------------------

test "renderTools writes the tool section of each template" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tools = [_]Value{ try parseValue(arena, weather_tool), try parseValue(arena, bare_tool) };

    const cases = [_]struct { form: ToolForm, golden: []const u8 }{
        .{ .form = .qwen35_xml, .golden = qwen35_tools_golden },
        .{ .form = .bonsai_xml, .golden = qwen35_tools_golden },
        .{ .form = .qwen4_xml, .golden = qwen4_tools_golden },
        .{ .form = .llama_json, .golden = llama_tools_golden },
        .{ .form = .inkling_json, .golden = inkling_tools_golden },
    };
    for (cases) |case| {
        var out: Out = .init(testing.allocator);
        defer out.deinit();
        try tool_form.renderTools(case.form, &out, &tools);
        try testing.expectEqualStrings(case.golden, out.text.items);
        try expectPlainShape(&out);
    }
}

test "renderCall writes the past call of each template" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const args = (try parseValue(arena, weather_args)).object;
    const sorted_args = (try parseValue(arena, inkling_args)).object;

    const cases = [_]struct { form: ToolForm, args: ObjectMap, golden: []const u8 }{
        .{ .form = .qwen35_xml, .args = args, .golden = qwen35_call_golden },
        .{ .form = .bonsai_xml, .args = args, .golden = bonsai_call_golden },
        .{ .form = .qwen4_xml, .args = args, .golden = qwen4_call_golden },
        .{ .form = .llama_json, .args = args, .golden = llama_call_golden },
        .{ .form = .inkling_json, .args = sorted_args, .golden = inkling_call_golden },
    };
    for (cases) |case| {
        var out: Out = .init(testing.allocator);
        defer out.deinit();
        const call: tool_form.ToolCall = .{ .name = "get_weather", .arguments = case.args };
        try tool_form.renderCall(case.form, &out, call);
        try testing.expectEqualStrings(case.golden, out.text.items);
        try expectPlainShape(&out);
    }
}

test "floats take the Python repr in every JSON form" {
    var out: Out = .init(testing.allocator);
    defer out.deinit();
    for (float_values, 0..) |value, i| {
        if (i > 0) {
            try out.writeTemplate(" ");
        }
        try out.writeJson(.{ .float = value }, .python);
    }
    try testing.expectEqualStrings(float_golden, out.text.items);
}

test "renderCalls writes the separators of each form" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const empty = (try parseValue(arena, "{}")).object;
    const calls = [_]tool_form.ToolCall{
        .{ .name = "a", .arguments = empty },
        .{ .name = "b", .arguments = empty },
    };

    // Qwen3.5-9B lines 110-118: two newlines after a content, one between two calls.
    var qwen35: Out = .init(testing.allocator);
    defer qwen35.deinit();
    try tool_form.renderCalls(.qwen35_xml, &qwen35, &calls, true);
    try testing.expectEqualStrings("\n\n<tool_call>\n<function=a>\n</function>\n</tool_call>" ++
        "\n<tool_call>\n<function=b>\n</function>\n</tool_call>", qwen35.text.items);

    // Qwen4 lines 73-92 and 201-203: no separator before or between the calls.
    var qwen4: Out = .init(testing.allocator);
    defer qwen4.deinit();
    try tool_form.renderCalls(.qwen4_xml, &qwen4, &calls, true);
    try testing.expectEqualStrings("<tool_call>\n<function=a>\n</function>\n</tool_call>" ++
        "<tool_call>\n<function=b>\n</function>\n</tool_call>", qwen4.text.items);

    // Llama-3.1 Q8_0 lines 70-72: the template raises on two calls.
    var llama: Out = .init(testing.allocator);
    defer llama.deinit();
    try testing.expectError(
        error.TooManyCalls,
        tool_form.renderCalls(.llama_json, &llama, &calls, false),
    );
}

test "a plain range holds request text and never a tag" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const args = (try parseValue(arena, "{\"k\": \"<tool_call>\"}")).object;

    for (forms) |form| {
        var out: Out = .init(testing.allocator);
        defer out.deinit();
        try tool_form.renderCall(form, &out, .{ .name = "f", .arguments = args });
        try expectPlainShape(&out);

        // The request value holds a tag text. It must sit inside a plain range.
        const text = out.text.items;
        const value_at = std.mem.find(u8, text, "\"<tool_call>\"") orelse
            std.mem.find(u8, text, "\n<tool_call>\n").? + 1;
        try testing.expect(inPlain(&out, value_at));
        // The call tag of an XML form is template text.
        if (std.mem.startsWith(u8, text, "<tool_call>")) {
            try testing.expect(!inPlain(&out, 0));
        }
        if (std.mem.startsWith(u8, text, "<|message_model|>")) {
            try testing.expect(!inPlain(&out, 0));
        }
    }
}

test "parseCall reads the forms that a model writes" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tools = [_]Value{ try parseValue(arena, weather_tool), try parseValue(arena, bare_tool) };

    const Case = struct { form: ToolForm, body: []const u8, header: ?[]const u8, want: []const u8 };
    const cases = [_]Case{
        // The render body of Qwen3.5: the schema keeps the city a string and the days a number.
        .{
            .form = .qwen35_xml,
            .body = "\n<function=get_weather>\n<parameter=city>\n42\n</parameter>\n" ++
                "<parameter=days>\n3\n</parameter>\n</function>\n",
            .header = null,
            .want = "{\"city\":\"42\",\"days\":3}",
        },
        // No newlines around the markup, and Python literals for an undeclared key.
        .{
            .form = .qwen4_xml,
            .body = "<function=get_weather><parameter=city>Oslo</parameter>" ++
                "<parameter=flag>True</parameter><parameter=x>None</parameter></function>",
            .header = null,
            .want = "{\"city\":\"Oslo\",\"flag\":true,\"x\":null}",
        },
        // A value of several lines keeps its inner newlines.
        .{
            .form = .bonsai_xml,
            .body = "\n<function=add>\n<parameter=text>\na\n\nb\n</parameter>\n</function>\n",
            .header = null,
            .want = "{\"text\":\"a\\n\\nb\"}",
        },
        .{
            .form = .llama_json,
            .body = " {\"name\": \"add\", \"parameters\": {\"a\": 1.50, \"b\": [true]}}\n",
            .header = null,
            .want = "{\"a\":1.50,\"b\":[true]}",
        },
        .{
            .form = .inkling_json,
            .body = "{\"name\":\"add\",\"args\":{\"a\":\"x\"}}",
            .header = "add",
            .want = "{\"a\":\"x\"}",
        },
    };
    for (cases) |case| {
        const call: tool_form.CallText = .{ .body = case.body, .header = case.header };
        const parsed = try tool_form.parseCall(case.form, arena, call, &tools);
        try testing.expectEqualStrings(case.want, parsed.arguments_json);
    }
}

test "parseCall returns an error for a malformed body" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tools = [_]Value{ try parseValue(arena, weather_tool), try parseValue(arena, bare_tool) };

    const xml = ToolForm.qwen35_xml;
    const Case = struct {
        form: ToolForm,
        body: []const u8,
        header: ?[]const u8 = null,
        want: anyerror,
    };
    const cases = [_]Case{
        .{ .form = xml, .body = "", .want = error.NoFunction },
        .{ .form = xml, .body = "I will call add.", .want = error.NoFunction },
        .{ .form = xml, .body = "<function=add>\n<parameter=a>\n1\n", .want = error.NoClose },
        .{
            .form = xml,
            .body = "<function=add>\n<parameter=a>\n1\n</parameter>\n",
            .want = error.NoClose,
        },
        // The first close ends the value, so the text after it breaks the grammar.
        .{
            .form = xml,
            .body = "<function=add>\n<parameter=a>\nx</parameter>y\n</parameter>\n</function>",
            .want = error.BadParameter,
        },
        .{ .form = xml, .body = "<function=sub>\n</function>", .want = error.UnknownTool },
        .{ .form = xml, .body = "<function=a b>\n</function>", .want = error.BadName },
        .{
            .form = xml,
            .body = "<function=add>\n<parameter=\n>\n1\n</parameter>\n</function>",
            .want = error.BadKey,
        },
        .{
            .form = xml,
            .body = "<function=add>\n<parameter=\xff>\n1\n</parameter>\n</function>",
            .want = error.BadKey,
        },
        .{
            .form = xml,
            .body = "<function=add>\n<parameter=a>\nx\xffy\n</parameter>\n</function>",
            .want = error.BadParameter,
        },
        .{
            .form = xml,
            .body = "<function=add>\n<parameter=a>\n1\n</parameter>\n<parameter=a>\n2\n" ++
                "</parameter>\n</function>",
            .want = error.DuplicateArg,
        },
        .{ .form = xml, .body = "<function=add>\n</function>\nmore", .want = error.TrailingText },
        .{ .form = .llama_json, .body = "add.call(a=1)", .want = error.BadJson },
        .{
            .form = .llama_json,
            .body = "{\"name\": \"add\", \"parameters\": {}} x",
            .want = error.BadJson,
        },
        .{
            .form = .llama_json,
            .body = "{\"name\": \"add\", \"parameters\": {}, \"id\": 1}",
            .want = error.BadShape,
        },
        .{
            .form = .llama_json,
            .body = "{\"name\": \"add\", \"arguments\": {}}",
            .want = error.BadShape,
        },
        .{
            .form = .llama_json,
            .body = "{\"name\": \"add\", \"parameters\": [1]}",
            .want = error.BadShape,
        },
        .{
            .form = .llama_json,
            .body = "{\"name\": \"sub\", \"parameters\": {}}",
            .want = error.UnknownTool,
        },
        .{
            .form = .inkling_json,
            .body = "{\"name\":\"add\",\"args\":{}}",
            .header = "get_weather",
            .want = error.NameMismatch,
        },
        .{ .form = .inkling_json, .body = "{\"name\":\"add\"}", .want = error.BadShape },
    };
    for (cases) |case| {
        const call: tool_form.CallText = .{ .body = case.body, .header = case.header };
        const result = tool_form.parseCall(case.form, arena, call, &tools);
        try testing.expectError(case.want, result);
    }
}

test "every bound returns an error at the limit plus one" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tool = try parseValue(arena, bare_tool);

    // Tools.
    const tools_ok = try arena.alloc(Value, limits.openai_max_tools);
    @memset(tools_ok, tool);
    const tools_over = try arena.alloc(Value, limits.openai_max_tools + 1);
    @memset(tools_over, tool);
    var out: Out = .init(testing.allocator);
    defer out.deinit();
    try tool_form.renderTools(.qwen4_xml, &out, tools_ok);
    try testing.expectError(
        error.TooManyTools,
        tool_form.renderTools(.qwen4_xml, &out, tools_over),
    );
    const empty_call: tool_form.CallText = .{ .body = "<function=add>\n</function>" };
    _ = try tool_form.parseCall(.qwen35_xml, arena, empty_call, tools_ok);
    try testing.expectError(
        error.TooManyTools,
        tool_form.parseCall(.qwen35_xml, arena, empty_call, tools_over),
    );

    // Body bytes.
    const long = try arena.alloc(u8, limits.tool_call_body_max_bytes + 1);
    @memset(long, ' ');
    try testing.expectError(
        error.BodyTooLong,
        tool_form.parseCall(.llama_json, arena, .{ .body = long }, &.{tool}),
    );
    try testing.expectError(
        error.BadJson,
        tool_form.parseCall(.llama_json, arena, .{ .body = long[1..] }, &.{tool}),
    );

    // Arguments, in the render and in the parse.
    const args_max = limits.openai_max_tool_args;
    var args: ObjectMap = .empty;
    var body: std.ArrayList(u8) = .empty;
    try body.appendSlice(arena, "<function=add>\n");
    for (0..args_max + 1) |i| {
        const key = try std.fmt.allocPrint(arena, "k{d}", .{i});
        try args.put(arena, key, .{ .integer = 1 });
        if (i == args_max) {
            const parsed = try tool_form.parseCall(
                .qwen35_xml,
                arena,
                .{ .body = try std.fmt.allocPrint(arena, "{s}</function>", .{body.items}) },
                &.{tool},
            );
            try testing.expect(parsed.arguments_json.len > 2);
        }
        try body.print(arena, "<parameter={s}>\n1\n</parameter>\n", .{key});
    }
    try body.appendSlice(arena, "</function>");
    try testing.expectError(
        error.TooManyArgs,
        tool_form.parseCall(.qwen35_xml, arena, .{ .body = body.items }, &.{tool}),
    );
    try testing.expectError(
        error.TooManyArgs,
        tool_form.renderCall(.qwen4_xml, &out, .{ .name = "add", .arguments = args }),
    );

    // Calls of one message.
    const calls = try arena.alloc(tool_form.ToolCall, limits.openai_max_tool_calls + 1);
    @memset(calls, .{ .name = "add", .arguments = .empty });
    try tool_form.renderCalls(.qwen4_xml, &out, calls[0..limits.openai_max_tool_calls], false);
    try testing.expectError(
        error.TooManyCalls,
        tool_form.renderCalls(.qwen4_xml, &out, calls, false),
    );

    // Name bytes.
    const name_max = "n" ** limits.openai_max_tool_name_bytes;
    try testing.expect(tool_form.nameValid(name_max));
    try testing.expect(!tool_form.nameValid(name_max ++ "n"));
    try testing.expectError(
        error.BadName,
        tool_form.renderCall(.llama_json, &out, .{ .name = name_max ++ "x", .arguments = .empty }),
    );

    // JSON depth, in the render and in the parse.
    const depth = limits.tool_json_depth_max;
    const nest_ok = try nested(arena, depth);
    const nest_over = try nested(arena, depth + 1);
    try out.writeJson(try parseValue(arena, nest_ok), .python);
    const over = try parseValue(arena, nest_over);
    try testing.expectError(error.TooDeep, out.writeJson(over, .python));
    const inner_ok = try nested(arena, depth - 1);
    const call_format = "{{\"name\": \"add\", \"parameters\": {{\"a\": {s}}}}}";
    const call_ok = try std.fmt.allocPrint(arena, call_format, .{inner_ok});
    _ = try tool_form.parseCall(.llama_json, arena, .{ .body = call_ok }, &.{tool});
    const call_over = try std.fmt.allocPrint(arena, call_format, .{nest_ok});
    try testing.expectError(
        error.TooDeep,
        tool_form.parseCall(.llama_json, arena, .{ .body = call_over }, &.{tool}),
    );
}

test "a rendered call parses back to its name and arguments in every form" {
    try prop.forAll(
        .{ .site = 0x7001_F0A3, .cases = 300 },
        {},
        u64,
        prop.genSeed(void),
        checkRoundTrip,
    );
}
