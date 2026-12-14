//! The tool syntax of each chat family: the render of a tool list and of a past call, and the
//! parse of a call body that a model writes. Pure functions over values. No server state.
//!
//! Byte form. A render writes the bytes that the template of the family writes, because the model
//! learned its calls from those bytes. The templates write JSON with the rules of the Python
//! `json.dumps`: no escape of a non-ASCII character, `", "` and `": "` as separators unless the
//! template names others, `", "` becomes `","` under an indent, and a float as its shortest
//! round-trip text in the Python form. The `qwen35_xml` form writes a scalar argument with the
//! Python `str`, so `true` becomes `True` and `null` becomes `None`.
//!
//! Plain ranges. `Out` records each byte range that came from a request: a name, a key, a value,
//! a tool JSON. The encoder matches no special token inside those ranges, so the text of a client
//! cannot write a control token of the template.
//!
//! Parse. `parseCall` reads the body that a model writes between the call tags of its family. It
//! accepts what the render of the family writes and the free white space and newlines that a model
//! adds around the markup. A body that does not parse returns an error and never stops the process.
//! The name must name a declared tool. An XML argument takes the JSON type that the schema of the
//! tool declares for its key, so a declared string stays a string.
//!
//! New syntax. Add a `ToolForm` value and its prong in each switch of the api section.

const std = @import("std");
const bpe = @import("tokenizer/bpe.zig");
const limits = @import("limits.zig");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const ObjectMap = std.json.ObjectMap;
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

const xml_call_open = "<tool_call>";
const xml_call_close = "</tool_call>";
const xml_function_open = "<function=";
const xml_function_close = "</function>";
const xml_parameter_open = "<parameter=";
const xml_parameter_close = "</parameter>";

const inkling_header = "<|message_model|>";
const inkling_call_open = "<|content_invoke_tool_json|>";
const inkling_block_close = "<|end_message|>";
const inkling_declare = "<|message_system|>tool_declare<|content_xml|>";

const qwen35_tools_head =
    \\# Tools
    \\
    \\You have access to the following functions:
    \\
    \\<tools>
;

const qwen35_tools_tail =
    \\
    \\</tools>
    \\
    \\If you choose to call a function ONLY reply in the following format with NO suffix:
    \\
    \\<tool_call>
    \\<function=example_function_name>
    \\<parameter=example_parameter_1>
    \\value_1
    \\</parameter>
    \\<parameter=example_parameter_2>
    \\This is the value for the second parameter
    \\that can span
    \\multiple lines
    \\</parameter>
    \\</function>
    \\</tool_call>
    \\
    \\<IMPORTANT>
    \\Reminder:
    \\- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
    \\- Required parameters MUST be specified
    \\- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
    \\- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
    \\</IMPORTANT>
;

const qwen4_tools_head =
    \\# Tools
    \\
    \\You may call one or more functions to assist with the user query.
    \\
    \\You are provided with function signatures within <tools></tools> XML tags:
    \\<tools>
    \\
;

const qwen4_tools_tail =
    \\</tools>
    \\
    \\If you choose to call a function, use exactly this format:
    \\<tool_call>
    \\<function={function-name}>
    \\<parameter={parameter-name}>
    \\{parameter-value}
    \\</parameter>
    \\</function>
    \\</tool_call>
;

const llama_tools_head =
    \\Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.
    \\
    \\Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}.Do not use variables.
    \\
    \\
;

// -- types ------------------------------------------------------------------

/// The call syntax of a chat family. `none` marks a family with no tool syntax: every function
/// here asserts that its form is not `none`.
pub const ToolForm = enum { none, qwen35_xml, bonsai_xml, qwen4_xml, llama_json, inkling_json };

/// A call from a request: a past call of an assistant message.
pub const ToolCall = struct { name: []const u8, arguments: ObjectMap };

/// A call from a reply. `arguments_json` is a JSON object in the minified form of `std.json`.
pub const ParsedCall = struct { name: []const u8, arguments_json: []const u8 };

/// The text of one call in a reply. `header` is the name that Inkling writes before its call tag.
/// A null header skips the check of that name.
pub const CallText = struct { body: []const u8, header: ?[]const u8 = null };

/// The JSON forms of the templates, as the Python `json.dumps` writes them.
pub const JsonForm = enum { python, python_indent4, compact, compact_sorted };

pub const PlainRange = bpe.PlainRange;

pub const RenderError = error{
    OutOfMemory,
    BadName,
    BadKey,
    BadTool,
    TooManyTools,
    TooManyArgs,
    TooManyCalls,
    TooDeep,
};

pub const ParseError = error{
    OutOfMemory,
    BodyTooLong,
    TooManyTools,
    TooManyArgs,
    TooDeep,
    NoFunction,
    NoClose,
    BadName,
    BadKey,
    BadParameter,
    DuplicateArg,
    UnknownTool,
    BadJson,
    BadShape,
    NameMismatch,
    TrailingText,
};

/// A render target: the text and the sorted, disjoint, non-empty ranges of it that came from a
/// request. Two adjacent request ranges merge into one.
pub const Out = struct {
    gpa: Allocator,
    text: std.ArrayList(u8) = .empty,
    plain: std.ArrayList(PlainRange) = .empty,

    pub fn init(gpa: Allocator) Out {
        return .{ .gpa = gpa };
    }

    pub fn deinit(out: *Out) void {
        out.text.deinit(out.gpa);
        out.plain.deinit(out.gpa);
        out.* = undefined;
    }

    /// Write text of the template. The encoder can match a special token inside it.
    pub fn writeTemplate(out: *Out, text: []const u8) error{OutOfMemory}!void {
        try out.text.appendSlice(out.gpa, text);
    }

    /// Write text of a request as one plain range.
    pub fn writeRequest(out: *Out, text: []const u8) error{OutOfMemory}!void {
        const start = out.text.items.len;
        try out.text.appendSlice(out.gpa, text);
        try out.markPlain(start);
    }

    /// Write a JSON value of a request in one template form, as one plain range.
    pub fn writeJson(out: *Out, value: Value, form: JsonForm) RenderError!void {
        const start = out.text.items.len;
        try writeValue(out, value, form, 0);
        try out.markPlain(start);
    }

    fn markPlain(out: *Out, start: usize) error{OutOfMemory}!void {
        const end = out.text.items.len;
        assert(start <= end);
        if (start == end) return;

        if (out.plain.items.len > 0) {
            const last = &out.plain.items[out.plain.items.len - 1];
            assert(last.end <= start);
            if (last.end == start) {
                last.end = end;
                return;
            }
        }
        try out.plain.append(out.gpa, .{ .start = start, .end = end });
    }
};

/// The two Python texts of a number: the `tojson` filter and the `str` of the `string` filter.
const PyText = enum { json, str };

/// The JSON types that a tool schema declares for one argument.
const TypeSet = struct { string: bool = false, other: bool = false, null_ok: bool = false };

// -- api --------------------------------------------------------------------

/// True for a tool name of the OpenAI rule: 1 to 64 bytes of letters, digits, `_`, and `-`. Each
/// form writes a name with no escape, so a name outside the rule cannot round-trip.
pub fn nameValid(name: []const u8) bool {
    if (name.len == 0) return false;
    if (name.len > limits.openai_max_tool_name_bytes) return false;

    for (name) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '-') return false;
    }
    return true;
}

/// Render the tool section of a form: the text that the template writes for a non-empty tool
/// list, without the role header around it. Inkling writes its whole declare block.
pub fn renderTools(form: ToolForm, out: *Out, tools: []const Value) RenderError!void {
    assert(form != .none);
    assert(tools.len > 0);
    if (tools.len > limits.openai_max_tools) return error.TooManyTools;

    const start = out.text.items.len;
    switch (form) {
        .none => unreachable,
        .qwen35_xml, .bonsai_xml => {
            try out.writeTemplate(qwen35_tools_head);
            for (tools) |tool| {
                try out.writeTemplate("\n");
                try out.writeJson(tool, .python);
            }
            try out.writeTemplate(qwen35_tools_tail);
        },
        .qwen4_xml => {
            try out.writeTemplate(qwen4_tools_head);
            for (tools) |tool| {
                try writeQwen4Tool(out, tool);
                try out.writeTemplate("\n");
            }
            try out.writeTemplate(qwen4_tools_tail);
        },
        .llama_json => {
            try out.writeTemplate(llama_tools_head);
            for (tools) |tool| {
                try out.writeJson(tool, .python_indent4);
                try out.writeTemplate("\n\n");
            }
        },
        .inkling_json => {
            try out.writeTemplate(inkling_declare);
            const list_start = out.text.items.len;
            try out.writeTemplate("[");
            for (tools, 0..) |tool, i| {
                if (i > 0) {
                    try out.writeTemplate(",");
                }
                try writeInklingSpec(out, tool);
            }
            try out.writeTemplate("]");
            try out.markPlain(list_start);
            try out.writeTemplate(inkling_block_close);
        },
    }
    assert(out.text.items.len > start);
}

/// Render one past call as the template writes it, from its open tag to its close tag. The Llama
/// form is the whole assistant text: the template writes no tag around a custom call.
pub fn renderCall(form: ToolForm, out: *Out, call: ToolCall) RenderError!void {
    assert(form != .none);
    if (!nameValid(call.name)) return error.BadName;
    if (call.arguments.count() > limits.openai_max_tool_args) return error.TooManyArgs;

    const start = out.text.items.len;
    switch (form) {
        .none => unreachable,
        .qwen35_xml, .bonsai_xml, .qwen4_xml => try writeXmlCall(form, out, call),
        .llama_json => {
            try out.writeTemplate("{\"name\": \"");
            try out.writeRequest(call.name);
            try out.writeTemplate("\", \"parameters\": ");
            try out.writeJson(.{ .object = call.arguments }, .python);
            try out.writeTemplate("}");
        },
        .inkling_json => try writeInklingCall(out, call),
    }
    assert(out.text.items.len > start);
}

/// Render the calls of one assistant message with the separators of the form. `after_content`
/// is true when the message writes a non-empty content before its calls.
pub fn renderCalls(
    form: ToolForm,
    out: *Out,
    calls: []const ToolCall,
    after_content: bool,
) RenderError!void {
    assert(form != .none);
    assert(calls.len > 0);
    if (calls.len > limits.openai_max_tool_calls) return error.TooManyCalls;
    // The Llama template raises on more than one call in a message.
    if (form == .llama_json and calls.len != 1) return error.TooManyCalls;

    for (calls, 0..) |call, i| {
        switch (form) {
            .none => unreachable,
            .qwen35_xml, .bonsai_xml => {
                if (i > 0) {
                    try out.writeTemplate("\n");
                } else if (after_content) {
                    try out.writeTemplate("\n\n");
                }
            },
            .qwen4_xml, .llama_json, .inkling_json => {},
        }
        try renderCall(form, out, call);
    }
}

/// Parse the body of one call that a model wrote. The arena holds every allocation of the result.
/// `tools` holds the tool values of the request, in the OpenAI form or bare.
pub fn parseCall(
    form: ToolForm,
    arena: Allocator,
    call: CallText,
    tools: []const Value,
) ParseError!ParsedCall {
    assert(form != .none);
    if (call.body.len > limits.tool_call_body_max_bytes) return error.BodyTooLong;
    if (tools.len > limits.openai_max_tools) return error.TooManyTools;

    const parsed = switch (form) {
        .none => unreachable,
        .qwen35_xml, .bonsai_xml, .qwen4_xml => try parseXml(arena, call.body, tools),
        .llama_json => try parseJsonCall(arena, call.body, tools, "parameters"),
        .inkling_json => try parseJsonCall(arena, call.body, tools, "args"),
    };
    if (call.header) |header| {
        if (!std.mem.eql(u8, header, parsed.name)) return error.NameMismatch;
    }

    assert(nameValid(parsed.name));
    assert(parsed.arguments_json.len >= 2);
    assert(parsed.arguments_json[0] == '{');
    return parsed;
}

// -- helpers ----------------------------------------------------------------

fn writeXmlCall(form: ToolForm, out: *Out, call: ToolCall) RenderError!void {
    try out.writeTemplate(xml_call_open ++ "\n" ++ xml_function_open);
    try out.writeRequest(call.name);
    try out.writeTemplate(">\n");

    var it = call.arguments.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        if (!keyValid(key)) return error.BadKey;

        try out.writeTemplate(xml_parameter_open);
        try out.writeRequest(key);
        try out.writeTemplate(">\n");
        try writeXmlValue(form, out, entry.value_ptr.*);
        try out.writeTemplate("\n" ++ xml_parameter_close ++ "\n");
    }
    try out.writeTemplate(xml_function_close ++ "\n" ++ xml_call_close);
}

/// A string writes as it is in every XML form. Qwen3.5 writes a list or a mapping with `tojson`
/// and any other value with the Python `str`. Bonsai and Qwen4 write a non-string with `tojson`.
fn writeXmlValue(form: ToolForm, out: *Out, value: Value) RenderError!void {
    if (value == .string) return out.writeRequest(value.string);

    const start = out.text.items.len;
    switch (form) {
        .qwen35_xml => switch (value) {
            .array, .object => try writeValue(out, value, .python, 1),
            else => try writePyStr(out, value),
        },
        .bonsai_xml, .qwen4_xml => try writeValue(out, value, .python, 1),
        .none, .llama_json, .inkling_json => unreachable,
    }
    try out.markPlain(start);
}

/// The Qwen4 template wraps a tool that is not already a `function` entry.
fn writeQwen4Tool(out: *Out, tool: Value) RenderError!void {
    if (tool != .object) return error.BadTool;

    const start = out.text.items.len;
    const kind = tool.object.get("type");
    const function = tool.object.get("function");
    const kind_text = if (kind) |k| (if (k == .string) k.string else "") else "";
    if (std.mem.eql(u8, kind_text, "function") and function != null) {
        try writeValue(out, tool, .python, 0);
    } else {
        try out.writeTemplate("{\"type\": \"function\", \"function\": ");
        try writeValue(out, function orelse tool, .python, 1);
        try out.writeTemplate("}");
    }
    try out.markPlain(start);
}

/// The Inkling template builds each entry from four keys, in sorted order, with an empty
/// description, empty parameters, and the type `function` as defaults.
fn writeInklingSpec(out: *Out, tool: Value) RenderError!void {
    if (tool != .object) return error.BadTool;
    const function = tool.object.get("function") orelse tool;
    if (function != .object) return error.BadTool;
    const name = function.object.get("name") orelse return error.BadTool;

    const description = truthyOr(function.object.get("description"), .{ .string = "" });
    const parameters = truthyOr(function.object.get("parameters"), .{ .object = .empty });
    const kind = truthyOr(tool.object.get("type"), .{ .string = "function" });
    try out.writeTemplate("{\"description\":");
    try writeValue(out, description, .compact_sorted, 1);
    try out.writeTemplate(",\"name\":");
    try writeValue(out, name, .compact_sorted, 1);
    try out.writeTemplate(",\"parameters\":");
    try writeValue(out, parameters, .compact_sorted, 1);
    try out.writeTemplate(",\"type\":");
    try writeValue(out, kind, .compact_sorted, 1);
    try out.writeTemplate("}");
}

/// The Inkling template sorts the argument keys and leaves the order of a nested object.
fn writeInklingCall(out: *Out, call: ToolCall) RenderError!void {
    try out.writeTemplate(inkling_header);
    try out.writeRequest(call.name);
    try out.writeTemplate(inkling_call_open);

    const start = out.text.items.len;
    try out.writeTemplate("{\"name\":");
    try writeString(out, call.name);
    try out.writeTemplate(",\"args\":{");

    const order = try sortedOrder(out.gpa, call.arguments, true);
    defer out.gpa.free(order);
    const keys = call.arguments.keys();
    const values = call.arguments.values();
    for (order, 0..) |index, i| {
        if (i > 0) {
            try out.writeTemplate(",");
        }
        try writeString(out, keys[index]);
        try out.writeTemplate(":");
        try writeValue(out, values[index], .compact, 1);
    }
    try out.writeTemplate("}}");
    try out.markPlain(start);
    try out.writeTemplate(inkling_block_close);
}

/// The XML forms read a key up to the first `>` and refuse a newline in it.
fn keyValid(key: []const u8) bool {
    if (key.len == 0) return false;
    if (!std.unicode.utf8ValidateSlice(key)) return false;
    if (std.mem.findScalar(u8, key, '>') != null) return false;
    return std.mem.findScalar(u8, key, '\n') == null;
}

/// The Python truth of a JSON value: null, false, zero, and an empty text or container are false.
fn truthyOr(value: ?Value, default: Value) Value {
    const v = value orelse return default;
    const truthy = switch (v) {
        .null => false,
        .bool => |b| b,
        .integer => |i| i != 0,
        .float => |f| f != 0,
        .number_string => |s| (std.fmt.parseFloat(f64, s) catch 1) != 0,
        .string => |s| s.len > 0,
        .array => |a| a.items.len > 0,
        .object => |o| o.count() > 0,
    };
    return if (truthy) v else default;
}

/// The recursion holds one frame per nesting level, so the depth bound keeps the stack bounded.
/// The arguments object of a call is level 0.
fn writeValue(out: *Out, value: Value, form: JsonForm, depth: u32) RenderError!void {
    if (depth >= limits.tool_json_depth_max) return error.TooDeep;

    switch (value) {
        .null => try out.writeTemplate("null"),
        .bool => |b| try out.writeTemplate(if (b) "true" else "false"),
        .integer => |i| try writeInteger(out, i),
        .float => |f| try writePyFloat(out, f, .json),
        .number_string => |s| try writePyNumber(out, s, .json),
        .string => |s| try writeString(out, s),
        .array => |array| {
            if (array.items.len == 0) return out.writeTemplate("[]");
            try out.writeTemplate("[");
            for (array.items, 0..) |item, i| {
                try writeSeparator(out, form, depth + 1, i == 0);
                try writeValue(out, item, form, depth + 1);
            }
            try writeClose(out, form, depth);
            try out.writeTemplate("]");
        },
        .object => |object| {
            if (object.count() == 0) return out.writeTemplate("{}");
            const order = try sortedOrder(out.gpa, object, form == .compact_sorted);
            defer out.gpa.free(order);

            try out.writeTemplate("{");
            for (order, 0..) |index, i| {
                try writeSeparator(out, form, depth + 1, i == 0);
                try writeString(out, object.keys()[index]);
                try out.writeTemplate(switch (form) {
                    .python, .python_indent4 => ": ",
                    .compact, .compact_sorted => ":",
                });
                try writeValue(out, object.values()[index], form, depth + 1);
            }
            try writeClose(out, form, depth);
            try out.writeTemplate("}");
        },
    }
}

/// Python writes `", "` with no indent, and `","` then a newline and the indent with one.
fn writeSeparator(out: *Out, form: JsonForm, depth: u32, first: bool) error{OutOfMemory}!void {
    switch (form) {
        .python => if (!first) try out.writeTemplate(", "),
        .compact, .compact_sorted => if (!first) try out.writeTemplate(","),
        .python_indent4 => {
            if (!first) {
                try out.writeTemplate(",");
            }
            try writeIndent(out, depth);
        },
    }
}

fn writeClose(out: *Out, form: JsonForm, depth: u32) error{OutOfMemory}!void {
    if (form == .python_indent4) {
        try writeIndent(out, depth);
    }
}

fn writeIndent(out: *Out, depth: u32) error{OutOfMemory}!void {
    assert(depth <= limits.tool_json_depth_max + 1);
    try out.text.append(out.gpa, '\n');
    try out.text.appendNTimes(out.gpa, ' ', 4 * @as(usize, depth));
}

/// The escapes of the Python encoder with `ensure_ascii` off: the quote, the backslash, and the
/// control bytes below 0x20. Every other byte goes out as it is.
fn writeString(out: *Out, text: []const u8) error{OutOfMemory}!void {
    try out.text.append(out.gpa, '"');
    for (text) |c| {
        switch (c) {
            '"' => try out.writeTemplate("\\\""),
            '\\' => try out.writeTemplate("\\\\"),
            '\n' => try out.writeTemplate("\\n"),
            '\r' => try out.writeTemplate("\\r"),
            '\t' => try out.writeTemplate("\\t"),
            0x08 => try out.writeTemplate("\\b"),
            0x0c => try out.writeTemplate("\\f"),
            0x00...0x07, 0x0b, 0x0e...0x1f => {
                var buf: [6]u8 = undefined;
                const text_escape = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c}) catch unreachable;
                try out.writeTemplate(text_escape);
            },
            else => try out.text.append(out.gpa, c),
        }
    }
    try out.text.append(out.gpa, '"');
}

fn writeInteger(out: *Out, value: i64) error{OutOfMemory}!void {
    var buf: [24]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, "{d}", .{value}) catch unreachable;
    try out.writeTemplate(text);
}

/// The Python `str` of a scalar, the `string` filter of the Qwen3.5 template.
fn writePyStr(out: *Out, value: Value) error{OutOfMemory}!void {
    switch (value) {
        .null => try out.writeTemplate("None"),
        .bool => |b| try out.writeTemplate(if (b) "True" else "False"),
        .integer => |i| try writeInteger(out, i),
        .float => |f| try writePyFloat(out, f, .str),
        .number_string => |s| try writePyNumber(out, s, .str),
        .string, .array, .object => unreachable,
    }
}

/// A number that `std.json` kept as text: Python reads an integer text as an exact integer and any
/// other number text as a float.
fn writePyNumber(out: *Out, text: []const u8, form: PyText) error{OutOfMemory}!void {
    if (std.json.isNumberFormattedLikeAnInteger(text)) {
        const zero = std.mem.eql(u8, text, "-0");
        return out.writeTemplate(if (zero) "0" else text);
    }
    const value = std.fmt.parseFloat(f64, text) catch return out.writeTemplate(text);
    try writePyFloat(out, value, form);
}

/// The Python `repr` of a float: the shortest round-trip digits, a fixed form for a decimal
/// exponent in -4..15 with at least one fraction digit, else `d.ddde+XX`.
fn writePyFloat(out: *Out, value: f64, form: PyText) error{OutOfMemory}!void {
    if (std.math.isNan(value)) return out.writeTemplate(if (form == .json) "NaN" else "nan");
    if (std.math.isInf(value)) {
        const text = switch (form) {
            .json => if (value > 0) "Infinity" else "-Infinity",
            .str => if (value > 0) "inf" else "-inf",
        };
        return out.writeTemplate(text);
    }

    var buf: [std.fmt.float.min_buffer_size]u8 = undefined;
    const sci = std.fmt.float.render(&buf, value, .{ .mode = .scientific }) catch unreachable;
    const negative = sci[0] == '-';
    const body = sci[@intFromBool(negative)..];
    const e_at = std.mem.findScalar(u8, body, 'e').?;
    const exponent = std.fmt.parseInt(i32, body[e_at + 1 ..], 10) catch unreachable;

    var digits_buf: [std.fmt.float.min_buffer_size]u8 = undefined;
    var n: usize = 0;
    for (body[0..e_at]) |c| {
        if (c == '.') continue;
        digits_buf[n] = c;
        n += 1;
    }
    while (n > 1 and digits_buf[n - 1] == '0') {
        n -= 1;
    }
    const digits = digits_buf[0..n];
    assert(digits.len >= 1);

    if (negative) {
        try out.writeTemplate("-");
    }
    if (digits.len == 1 and digits[0] == '0') return out.writeTemplate("0.0");

    if (exponent >= -4 and exponent < 16) {
        if (exponent < 0) {
            try out.writeTemplate("0.");
            try out.text.appendNTimes(out.gpa, '0', @intCast(-exponent - 1));
            return out.writeTemplate(digits);
        }
        const whole: usize = @intCast(exponent + 1);
        if (digits.len <= whole) {
            try out.writeTemplate(digits);
            try out.text.appendNTimes(out.gpa, '0', whole - digits.len);
            return out.writeTemplate(".0");
        }
        try out.writeTemplate(digits[0..whole]);
        try out.writeTemplate(".");
        return out.writeTemplate(digits[whole..]);
    }

    try out.writeTemplate(digits[0..1]);
    if (digits.len > 1) {
        try out.writeTemplate(".");
        try out.writeTemplate(digits[1..]);
    }
    var exp_buf: [8]u8 = undefined;
    const exp_text = std.fmt.bufPrint(&exp_buf, "e{c}{d:0>2}", .{
        @as(u8, if (exponent < 0) '-' else '+'),
        @abs(exponent),
    }) catch unreachable;
    try out.writeTemplate(exp_text);
}

/// The key order of an object: the insertion order, or the byte order of the keys, which is
/// the code point order of the Python sort for UTF-8 text.
fn sortedOrder(gpa: Allocator, object: ObjectMap, sorted: bool) error{OutOfMemory}![]u32 {
    const order = try gpa.alloc(u32, object.count());
    for (order, 0..) |*index, i| {
        index.* = @intCast(i);
    }
    if (sorted) {
        std.mem.sort(u32, order, object.keys(), keyLess);
    }
    return order;
}

fn keyLess(keys: [][]const u8, a: u32, b: u32) bool {
    return std.mem.lessThan(u8, keys[a], keys[b]);
}

fn parseXml(arena: Allocator, body: []const u8, tools: []const Value) ParseError!ParsedCall {
    var at = skipSpace(body, 0);
    if (!std.mem.startsWith(u8, body[at..], xml_function_open)) return error.NoFunction;
    at += xml_function_open.len;

    const name_end = std.mem.findScalarPos(u8, body, at, '>') orelse return error.NoFunction;
    const name = body[at..name_end];
    if (!nameValid(name)) return error.BadName;
    const function = findTool(tools, name) orelse return error.UnknownTool;
    at = name_end + 1;

    var args: ObjectMap = .empty;
    // Each pass reads one parameter or the function close, so the bound is the argument cap.
    for (0..limits.openai_max_tool_args + 1) |count| {
        at = skipSpace(body, at);
        if (std.mem.startsWith(u8, body[at..], xml_function_close)) {
            at += xml_function_close.len;
            break;
        }
        if (at == body.len) return error.NoClose;
        if (!std.mem.startsWith(u8, body[at..], xml_parameter_open)) return error.BadParameter;
        if (count == limits.openai_max_tool_args) return error.TooManyArgs;
        at += xml_parameter_open.len;

        const key_end = std.mem.findScalarPos(u8, body, at, '>') orelse return error.NoClose;
        const key = body[at..key_end];
        if (!keyValid(key)) return error.BadKey;

        // The first close ends the value, so a value cannot hold the close text.
        var value_start = key_end + 1;
        if (value_start < body.len and body[value_start] == '\n') {
            value_start += 1;
        }
        const close = std.mem.findPos(u8, body, value_start, xml_parameter_close) orelse
            return error.NoClose;
        var raw = body[value_start..close];
        if (raw.len > 0 and raw[raw.len - 1] == '\n') {
            raw = raw[0 .. raw.len - 1];
        }
        // The JSON writer writes a text that is not UTF-8 as an array of numbers.
        if (!std.unicode.utf8ValidateSlice(raw)) return error.BadParameter;

        const entry = try args.getOrPut(arena, key);
        if (entry.found_existing) return error.DuplicateArg;
        entry.value_ptr.* = try xmlValue(arena, raw, typesOf(function, key));
        at = close + xml_parameter_close.len;
    } else unreachable;

    if (skipSpace(body, at) != body.len) return error.TrailingText;
    const json = try std.json.Stringify.valueAlloc(arena, Value{ .object = args }, .{});
    return .{ .name = name, .arguments_json = json };
}

/// A declared string keeps its text. Any other value is JSON, a Python literal of the
/// Qwen3.5 render, or else the text as a string.
fn xmlValue(arena: Allocator, raw: []const u8, types: TypeSet) ParseError!Value {
    if (types.string and !types.other) {
        const is_null = std.mem.eql(u8, raw, "null") or std.mem.eql(u8, raw, "None");
        if (types.null_ok and is_null) return .null;
        return .{ .string = raw };
    }

    if (jsonDepth(raw) >= limits.tool_json_depth_max) return error.TooDeep;
    const options: std.json.ParseOptions = .{ .parse_numbers = false };
    if (std.json.parseFromSliceLeaky(Value, arena, raw, options)) |value| {
        return value;
    } else |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
    }

    if (std.mem.eql(u8, raw, "True")) return .{ .bool = true };
    if (std.mem.eql(u8, raw, "False")) return .{ .bool = false };
    if (std.mem.eql(u8, raw, "None")) return .null;
    return .{ .string = raw };
}

/// The types of `parameters.properties.<key>.type` in a tool schema, a name or a list of names.
fn typesOf(function: Value, key: []const u8) TypeSet {
    var set: TypeSet = .{};
    const parameters = function.object.get("parameters") orelse return set;
    if (parameters != .object) return set;
    const properties = parameters.object.get("properties") orelse return set;
    if (properties != .object) return set;
    const property = properties.object.get(key) orelse return set;
    if (property != .object) return set;
    const kind = property.object.get("type") orelse return set;

    switch (kind) {
        .string => |name| addType(&set, name),
        .array => |names| for (names.items) |name| {
            if (name == .string) {
                addType(&set, name.string);
            }
        },
        else => {},
    }
    return set;
}

fn addType(set: *TypeSet, name: []const u8) void {
    if (std.mem.eql(u8, name, "string")) {
        set.string = true;
    } else if (std.mem.eql(u8, name, "null")) {
        set.null_ok = true;
    } else {
        set.other = true;
    }
}

/// The Llama form `{"name": N, "parameters": {}}` and the Inkling form `{"name":N,"args":{}}`.
fn parseJsonCall(
    arena: Allocator,
    body: []const u8,
    tools: []const Value,
    args_key: []const u8,
) ParseError!ParsedCall {
    if (jsonDepth(body) > limits.tool_json_depth_max + 1) return error.TooDeep;
    const options: std.json.ParseOptions = .{ .parse_numbers = false };
    const value = std.json.parseFromSliceLeaky(Value, arena, body, options) catch |err|
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.BadJson,
        };

    if (value != .object) return error.BadShape;
    if (value.object.count() != 2) return error.BadShape;
    const name = value.object.get("name") orelse return error.BadShape;
    const args = value.object.get(args_key) orelse return error.BadShape;
    if (name != .string) return error.BadShape;
    if (args != .object) return error.BadShape;
    if (args.object.count() > limits.openai_max_tool_args) return error.TooManyArgs;
    if (!nameValid(name.string)) return error.BadName;
    _ = findTool(tools, name.string) orelse return error.UnknownTool;

    const json = try std.json.Stringify.valueAlloc(arena, args, .{});
    return .{ .name = name.string, .arguments_json = json };
}

/// The function object of the tool with this name: the `function` entry, or the tool itself.
fn findTool(tools: []const Value, name: []const u8) ?Value {
    assert(tools.len <= limits.openai_max_tools);
    for (tools) |tool| {
        if (tool != .object) continue;
        const function = tool.object.get("function") orelse tool;
        if (function != .object) continue;
        const tool_name = function.object.get("name") orelse continue;
        if (tool_name != .string) continue;
        if (std.mem.eql(u8, tool_name.string, name)) return function;
    }
    return null;
}

fn skipSpace(text: []const u8, from: usize) usize {
    var at = from;
    while (at < text.len and std.ascii.isWhitespace(text[at])) : (at += 1) {}
    return at;
}

/// The deepest bracket nesting of a JSON text, read outside its strings. The writer of
/// `std.json` recurses per level, so a parse refuses a deep text before it.
fn jsonDepth(text: []const u8) usize {
    var depth: usize = 0;
    var deepest: usize = 0;
    var in_string = false;
    var escaped = false;
    for (text) |c| {
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        switch (c) {
            '"' => in_string = true,
            '[', '{' => {
                depth += 1;
                deepest = @max(deepest, depth);
            },
            ']', '}' => depth -|= 1,
            else => {},
        }
    }
    return deepest;
}

// -- tests ------------------------------------------------------------------

test {
    _ = @import("tool_form_test.zig");
}
