//! The reply fold of the OpenAI frontend. The HTTP shell feeds it the channel and the text of each
//! token event of a turn, and the fold gives the reply field of the text or a parsed call. At the
//! end the shell drains the held text with `release`, and the fold gives the finish reason.
//!
//! Channels. The reply scan of the scheduler classifies every token, so the fold reads no token id.
//! A reasoning token goes to the reasoning fields, and a content token goes to `content`. A tag
//! and markup belong to no reply field, so the fold drops their text.
//!
//! Trim. A template writes newlines between a think close and the reply, so the fold drops the
//! newlines that lead the content after each close.
//!
//! Calls. The scan opens a call only on a turn with tools on. The fold collects the body of a call
//! in the arena and parses it at the close with the tool form of the family. A body that does not
//! parse goes back to `content` with the tag texts of the format, because a control tag has an
//! empty piece. A family that writes the call name in markup before the call tag gets that markup
//! as the header of the call, so the parse checks the name.
//!
//! Hold. A family whose call is the whole reply (`llama_json`) writes no tag. With tools on, the
//! fold holds the content while its first byte that is not white space is `{`. The release at the
//! end decides: a reply that parses as a call is a call, and any other reply is content.
//!
//! Finish. `tool_calls` needs the end of sequence and a parsed call. A stop match is `stop`.
//!
//! Bounds. The body, the markup, and the hold grow only with the tokens of one turn, and the
//! request budget bounds the tokens.
//!
//! Invariant. Only a close sets `trim`, and only a content piece with a byte other than a newline
//! clears it. A call opens only with tools on. After `release` returns null, no call is open and
//! no text is held.

const std = @import("std");
const Allocator = std.mem.Allocator;
const protocol = @import("../protocol.zig");
const chat_format = @import("../../core/chat_format.zig");
const tool_form = @import("../../core/tool_form.zig");
const limits = @import("../../core/limits.zig");
const prop = @import("../../core/utils/prop.zig");

const log = std.log.scoped(.serve_openai);

// -- types ------------------------------------------------------------------

/// One output of the fold: the text of a reply field, or one parsed call.
pub const Out = union(enum) {
    reasoning: []const u8,
    content: []const u8,
    call: Call,
};

/// The reply field of an output.
pub const Field = std.meta.Tag(Out);

/// A parsed call. `index` counts the calls of the turn from 0. The arena holds the texts.
pub const Call = struct {
    index: u8,
    name: []const u8,
    arguments_json: []const u8,
};

/// The tools of a turn with tools on.
pub const Tools = struct {
    format: *const chat_format.Format,
    /// The tool values of the request, which the parse reads.
    specs: []const std.json.Value,
    /// It holds the call bodies, the hold, and the parsed calls.
    arena: Allocator,
};

pub const Options = struct {
    /// The request asks for no reasoning text. The turn still reasons, and the usage counts it.
    exclude_reasoning: bool = false,
    /// Null for a turn with tools off.
    tools: ?Tools = null,
};

/// The state of the hold of a whole-reply call.
const Hold = enum {
    /// Every content byte so far is white space.
    deciding,
    /// The first content byte that is not white space is `{`.
    holding,
    /// The content goes out as it comes.
    passing,
};

/// The fold of the token events of one turn into the reply fields.
pub const ReplyFold = struct {
    exclude_reasoning: bool,
    tools: ?Tools,
    /// A close sets it. The first content piece with a byte other than a newline clears it.
    trim: bool = false,
    in_call: bool = false,
    body: std.ArrayList(u8) = .empty,
    /// The markup text since the last event of another channel.
    markup: std.ArrayList(u8) = .empty,
    /// The markup before the open tag of the call that is open.
    header: ?[]const u8 = null,
    hold: Hold,
    held: std.ArrayList(u8) = .empty,
    calls: u8 = 0,

    pub fn init(options: Options) ReplyFold {
        const whole_reply = if (options.tools) |t| t.format.tools == .llama_json else false;
        if (options.tools) |t| std.debug.assert(t.format.tools != .none);

        return .{
            .exclude_reasoning = options.exclude_reasoning,
            .tools = options.tools,
            .hold = if (whole_reply) .deciding else .passing,
        };
    }

    /// The output of one token event, or null when the event adds no text to the reply.
    pub fn feed(
        self: *ReplyFold,
        channel: protocol.Channel,
        text: []const u8,
    ) Allocator.Error!?Out {
        if (channel != .markup and channel != .call_tag) {
            self.markup.clearRetainingCapacity();
        }

        switch (channel) {
            .reasoning => {
                if (self.exclude_reasoning) return null;
                return .{ .reasoning = text };
            },
            .content => {
                if (!self.trim) return self.holdContent(text);

                const reply = std.mem.trimStart(u8, text, "\n");
                if (reply.len == 0) return null;

                self.trim = false;
                return self.holdContent(reply);
            },
            .close_tag => {
                self.trim = true;
                return null;
            },
            .open_tag => return null,
            .markup => {
                const tools = self.tools orelse return null;
                if (tools.format.outside == .markup) {
                    try self.markup.appendSlice(tools.arena, text);
                }
                return null;
            },
            .call_tag => {
                if (self.in_call) return try self.closeCall();
                return try self.openCall();
            },
            .call => {
                std.debug.assert(self.in_call);
                try self.body.appendSlice(self.tools.?.arena, text);
                return null;
            },
        }
    }

    /// The output that the fold still holds at the end of the turn, or null when it holds none.
    /// It gives at most one output, so a second call returns null.
    pub fn release(self: *ReplyFold) Allocator.Error!?Out {
        if (self.in_call) {
            // A call that stays open at the end is no call.
            const tools = self.tools.?;
            self.in_call = false;
            const open = tools.format.tagText(.call_open).?;
            const text = try std.mem.concat(tools.arena, u8, &.{ open, self.body.items });
            log.info("reply: a call stays open at the end, so its text goes to the content", .{});
            return .{ .content = text };
        }

        switch (self.hold) {
            .passing => return null,
            .deciding => {
                self.hold = .passing;
                if (self.held.items.len == 0) return null;
                return .{ .content = self.held.items };
            },
            .holding => {
                self.hold = .passing;
                const call = try self.parse(self.held.items, null);
                return call orelse .{ .content = self.held.items };
            },
        }
    }

    /// The OpenAI finish reason of a turn that the scheduler ended with `reason`. A stop string
    /// that matched cancels the turn, and the reply ends as at a stop. Call it after `release`.
    pub fn finishReason(
        self: *const ReplyFold,
        reason: protocol.FinishReason,
        stopped: bool,
    ) []const u8 {
        std.debug.assert(!self.in_call);
        std.debug.assert(self.hold == .passing);
        if (stopped) return "stop";

        return switch (reason) {
            .eos => if (self.calls > 0) "tool_calls" else "stop",
            .cancelled => "stop",
            .max_tokens, .context_full => "length",
        };
    }

    fn holdContent(self: *ReplyFold, text: []const u8) Allocator.Error!?Out {
        if (self.hold == .passing) return .{ .content = text };

        const arena = self.tools.?.arena;
        try self.held.appendSlice(arena, text);
        if (self.hold == .holding) return null;

        const first = std.mem.trimStart(u8, self.held.items, &std.ascii.whitespace);
        if (first.len == 0) return null;
        if (first[0] == '{') {
            self.hold = .holding;
            return null;
        }

        self.hold = .passing;
        return .{ .content = self.held.items };
    }

    fn openCall(self: *ReplyFold) Allocator.Error!?Out {
        // The scan opens a call only when the request turns tools on.
        const tools = self.tools.?;
        std.debug.assert(!self.in_call);

        self.in_call = true;
        self.body.clearRetainingCapacity();
        self.header = if (tools.format.outside == .markup)
            try tools.arena.dupe(u8, self.markup.items)
        else
            null;
        self.markup.clearRetainingCapacity();

        // A tag call ends the whole-reply form, so the held text is content.
        if (self.hold == .passing) return null;
        self.hold = .passing;
        if (self.held.items.len == 0) return null;
        return .{ .content = self.held.items };
    }

    fn closeCall(self: *ReplyFold) Allocator.Error!Out {
        const tools = self.tools.?;
        std.debug.assert(self.in_call);

        self.in_call = false;
        const body = try tools.arena.dupe(u8, self.body.items);
        if (try self.parse(body, self.header)) |call| return call;

        const open = tools.format.tagText(.call_open).?;
        const close = tools.format.tagText(.call_close) orelse
            tools.format.tagText(.block_close) orelse "";
        return .{ .content = try std.mem.concat(tools.arena, u8, &.{ open, body, close }) };
    }

    /// The call of `body`, or null when it does not parse. A parse failure is the text of the
    /// model, so it never stops the turn.
    fn parse(self: *ReplyFold, body: []const u8, header: ?[]const u8) Allocator.Error!?Out {
        const tools = self.tools.?;
        const call_text: tool_form.CallText = .{ .body = body, .header = header };
        const form = tools.format.tools;
        const parsed = tool_form.parseCall(form, tools.arena, call_text, tools.specs) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            log.info("reply: a call of {d} bytes does not parse ({t}), so it is content", .{
                body.len, err,
            });
            return null;
        };

        std.debug.assert(self.calls < limits.openai_max_tool_calls);
        const index = self.calls;
        self.calls += 1;
        return .{ .call = .{
            .index = index,
            .name = parsed.name,
            .arguments_json = parsed.arguments_json,
        } };
    }
};

// -- tests ------------------------------------------------------------------

const TestEvent = struct { channel: protocol.Channel, text: []const u8 };

const TestReply = struct {
    reasoning: []const u8,
    content: []const u8,
    calls: []const Call = &.{},
    /// The count of content outputs before the end of the turn.
    early_content: usize = 0,
    finish: []const u8 = "",
};

fn foldAll(arena: Allocator, options: Options, events: []const TestEvent) !TestReply {
    return foldEnd(arena, options, events, .eos);
}

fn foldEnd(
    arena: Allocator,
    options: Options,
    events: []const TestEvent,
    reason: protocol.FinishReason,
) !TestReply {
    var fold: ReplyFold = .init(options);
    var reasoning: std.ArrayList(u8) = .empty;
    var content: std.ArrayList(u8) = .empty;
    var calls: std.ArrayList(Call) = .empty;
    var early: usize = 0;
    for (events) |ev| {
        const out = try fold.feed(ev.channel, ev.text) orelse continue;
        early += @intFromBool(out == .content);
        try collect(arena, out, &reasoning, &content, &calls);
    }

    var released: u32 = 0;
    while (try fold.release()) |out| {
        released += 1;
        try std.testing.expect(released <= 1);
        try collect(arena, out, &reasoning, &content, &calls);
    }

    return .{
        .reasoning = reasoning.items,
        .content = content.items,
        .calls = calls.items,
        .early_content = early,
        .finish = fold.finishReason(reason, false),
    };
}

fn collect(
    arena: Allocator,
    out: Out,
    reasoning: *std.ArrayList(u8),
    content: *std.ArrayList(u8),
    calls: *std.ArrayList(Call),
) !void {
    switch (out) {
        .reasoning => |t| try reasoning.appendSlice(arena, t),
        .content => |t| try content.appendSlice(arena, t),
        .call => |c| try calls.append(arena, c),
    }
}

test "the fold splits a prompt-form turn at its close and drops the tags" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const events = [_]TestEvent{
        .{ .channel = .open_tag, .text = "<think>" },
        .{ .channel = .reasoning, .text = "Let me" },
        .{ .channel = .reasoning, .text = " think.\n" },
        .{ .channel = .close_tag, .text = "</think>" },
        .{ .channel = .content, .text = "\n\n" },
        .{ .channel = .content, .text = "\nAnswer." },
        .{ .channel = .markup, .text = "<think>" },
        .{ .channel = .content, .text = "\n" },
    };
    const got = try foldAll(arena_state.allocator(), .{}, &events);
    try std.testing.expectEqualStrings("Let me think.\n", got.reasoning);
    try std.testing.expectEqualStrings("Answer.\n", got.content);
}

test "the fold keeps the content of a model-form turn and drops its markup" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    // The header and block tags of a model that opens its own blocks carry empty pieces.
    const events = [_]TestEvent{
        .{ .channel = .markup, .text = "" },
        .{ .channel = .open_tag, .text = "" },
        .{ .channel = .reasoning, .text = "r" },
        .{ .channel = .close_tag, .text = "" },
        .{ .channel = .markup, .text = "" },
        .{ .channel = .markup, .text = "" },
        .{ .channel = .content, .text = "A" },
        .{ .channel = .markup, .text = "" },
    };
    const got = try foldAll(arena_state.allocator(), .{}, &events);
    try std.testing.expectEqualStrings("r", got.reasoning);
    try std.testing.expectEqualStrings("A", got.content);
}

test "an excluded reasoning gives no reasoning text and keeps the content" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const events = [_]TestEvent{
        .{ .channel = .reasoning, .text = "r" },
        .{ .channel = .close_tag, .text = "</think>" },
        .{ .channel = .content, .text = "\n\nA" },
    };
    const got = try foldAll(arena_state.allocator(), .{ .exclude_reasoning = true }, &events);
    try std.testing.expectEqualStrings("", got.reasoning);
    try std.testing.expectEqualStrings("A", got.content);
}

test "finishReason: the end of sequence and a stop match are stop, a full budget is length" {
    var fold: ReplyFold = .init(.{});
    try std.testing.expectEqual(@as(?Out, null), try fold.release());
    const Case = struct { reason: protocol.FinishReason, stopped: bool, want: []const u8 };
    const cases = [_]Case{
        .{ .reason = .eos, .stopped = false, .want = "stop" },
        .{ .reason = .cancelled, .stopped = false, .want = "stop" },
        .{ .reason = .max_tokens, .stopped = false, .want = "length" },
        .{ .reason = .context_full, .stopped = false, .want = "length" },
        .{ .reason = .max_tokens, .stopped = true, .want = "stop" },
        .{ .reason = .cancelled, .stopped = true, .want = "stop" },
    };
    for (cases) |c| {
        try std.testing.expectEqualStrings(c.want, fold.finishReason(c.reason, c.stopped));
    }
}

const test_specs_json =
    \\[{"type":"function","function":{"name":"get_weather","parameters":
    \\{"type":"object","properties":{"city":{"type":"string"}}}}}]
;

fn testTools(arena: Allocator, format: *const chat_format.Format) !Tools {
    const specs = try std.json.parseFromSliceLeaky(std.json.Value, arena, test_specs_json, .{});
    return .{ .format = format, .specs = specs.array.items, .arena = arena };
}

const qwen_body = "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n";

test "a closed call parses into its name and arguments, and the finish is tool_calls" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const tools = try testTools(arena, &chat_format.qwen35);
    const events = [_]TestEvent{
        .{ .channel = .content, .text = "Let me check." },
        .{ .channel = .call_tag, .text = "<tool_call>" },
        .{ .channel = .call, .text = qwen_body[0..20] },
        .{ .channel = .call, .text = qwen_body[20..] },
        .{ .channel = .call_tag, .text = "</tool_call>" },
    };
    const got = try foldAll(arena, .{ .tools = tools }, &events);
    try std.testing.expectEqualStrings("Let me check.", got.content);
    try std.testing.expectEqual(@as(usize, 1), got.calls.len);
    try std.testing.expectEqual(@as(u8, 0), got.calls[0].index);
    try std.testing.expectEqualStrings("get_weather", got.calls[0].name);
    try std.testing.expectEqualStrings("{\"city\":\"Paris\"}", got.calls[0].arguments_json);
    try std.testing.expectEqualStrings("tool_calls", got.finish);

    // A turn that ends at its budget is length, with its call.
    const full = try foldEnd(arena, .{ .tools = tools }, &events, .max_tokens);
    try std.testing.expectEqual(@as(usize, 1), full.calls.len);
    try std.testing.expectEqualStrings("length", full.finish);
}

test "a call that does not parse or stays open goes back to the content with its tag texts" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    // The Qwen4 tags are control tokens, so their pieces are empty.
    const tools = try testTools(arena, &chat_format.qwen4);
    const unknown = [_]TestEvent{
        .{ .channel = .call_tag, .text = "" },
        .{ .channel = .call, .text = "\n<function=other>\n</function>\n" },
        .{ .channel = .call_tag, .text = "" },
    };
    const bad = try foldAll(arena, .{ .tools = tools }, &unknown);
    try std.testing.expectEqual(@as(usize, 0), bad.calls.len);
    try std.testing.expectEqualStrings(
        "<tool_call>\n<function=other>\n</function>\n</tool_call>",
        bad.content,
    );
    try std.testing.expectEqualStrings("stop", bad.finish);

    const open = [_]TestEvent{
        .{ .channel = .call_tag, .text = "" },
        .{ .channel = .call, .text = qwen_body },
    };
    const cut = try foldEnd(arena, .{ .tools = tools }, &open, .max_tokens);
    try std.testing.expectEqual(@as(usize, 0), cut.calls.len);
    try std.testing.expectEqualStrings("<tool_call>" ++ qwen_body, cut.content);
    try std.testing.expectEqualStrings("length", cut.finish);
}

test "the markup before an Inkling call is its header, and the parse checks the name" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const tools = try testTools(arena, &chat_format.inkling);
    const body = "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}";
    for ([_][]const u8{ "get_weather", "other" }) |name| {
        const events = [_]TestEvent{
            .{ .channel = .markup, .text = "" },
            .{ .channel = .markup, .text = "" },
            .{ .channel = .content, .text = "A" },
            .{ .channel = .markup, .text = "" },
            .{ .channel = .markup, .text = "" },
            .{ .channel = .markup, .text = name },
            .{ .channel = .call_tag, .text = "" },
            .{ .channel = .call, .text = body },
            .{ .channel = .call_tag, .text = "" },
        };
        const got = try foldAll(arena, .{ .tools = tools }, &events);
        const named = std.mem.eql(u8, name, "get_weather");
        try std.testing.expectEqual(@intFromBool(named), got.calls.len);
        if (!named) {
            const text = "A<|content_invoke_tool_json|>" ++ body ++ "<|end_message|>";
            try std.testing.expectEqualStrings(text, got.content);
        }
    }
}

test "the Llama hold keeps a reply that opens with a brace until the end of the turn" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const tools = try testTools(arena, chat_format.formatOf(.llama3));
    const call = [_]TestEvent{
        .{ .channel = .content, .text = " \n" },
        .{ .channel = .content, .text = "{\"name\": \"get_weather\", " },
        .{ .channel = .content, .text = "\"parameters\": {\"city\": \"Paris\"}}" },
    };
    const got = try foldAll(arena, .{ .tools = tools }, &call);
    try std.testing.expectEqual(@as(usize, 0), got.early_content);
    try std.testing.expectEqualStrings("", got.content);
    try std.testing.expectEqual(@as(usize, 1), got.calls.len);
    try std.testing.expectEqualStrings("{\"city\":\"Paris\"}", got.calls[0].arguments_json);
    try std.testing.expectEqualStrings("tool_calls", got.finish);

    // A held reply that is no call is content at the end, and a reply of text passes at once.
    const object = [_]TestEvent{.{ .channel = .content, .text = "{\"a\": 1}" }};
    const held = try foldAll(arena, .{ .tools = tools }, &object);
    try std.testing.expectEqual(@as(usize, 0), held.early_content);
    try std.testing.expectEqualStrings("{\"a\": 1}", held.content);
    try std.testing.expectEqualStrings("stop", held.finish);

    const text = [_]TestEvent{
        .{ .channel = .content, .text = " " },
        .{ .channel = .content, .text = "Hi {" },
    };
    const passed = try foldAll(arena, .{ .tools = tools }, &text);
    try std.testing.expectEqual(@as(usize, 1), passed.early_content);
    try std.testing.expectEqualStrings(" Hi {", passed.content);

    // With tools off, a reply that opens with a brace passes at once.
    const off = try foldAll(arena, .{}, &object);
    try std.testing.expectEqual(@as(usize, 1), off.early_content);
}

/// A random stream of the channels of a turn with tools off. The reference fold cuts the stream
/// at each close. Each part after a close drops the newlines that lead its joined content.
fn checkFold(_: void, seed: u64) anyerror!void {
    const pieces = [_][]const u8{ "a", "b c", " ", "\n", "\n\n", "\nd", "e\n", "", "\xc3\xa9" };
    const channels = [_]protocol.Channel{ .content, .reasoning, .open_tag, .close_tag, .markup };
    const run_max = 24;
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const arena = arena_state.allocator();

    // Build the stream and the reference fields.
    var events: std.ArrayList(TestEvent) = .empty;
    var want_reasoning: std.ArrayList(u8) = .empty;
    var want_content: std.ArrayList(u8) = .empty;
    var part: std.ArrayList(u8) = .empty;
    var after_close = false;
    for (0..r.uintLessThan(usize, run_max + 1)) |_| {
        const channel = channels[r.uintLessThan(usize, channels.len)];
        const text = pieces[r.uintLessThan(usize, pieces.len)];
        try events.append(arena, .{ .channel = channel, .text = text });
        switch (channel) {
            .reasoning => try want_reasoning.appendSlice(arena, text),
            .content => try part.appendSlice(arena, text),
            .close_tag => {
                const kept = std.mem.trimStart(u8, part.items, "\n");
                try want_content.appendSlice(arena, if (after_close) kept else part.items);
                part.clearRetainingCapacity();
                after_close = true;
            },
            .open_tag, .markup => {},
            .call_tag, .call => unreachable,
        }
    }

    const last = if (after_close) std.mem.trimStart(u8, part.items, "\n") else part.items;
    try want_content.appendSlice(arena, last);

    // Check the fold against the reference, with and without the reasoning.
    const got = try foldAll(arena, .{}, events.items);
    try std.testing.expectEqualStrings(want_reasoning.items, got.reasoning);
    try std.testing.expectEqualStrings(want_content.items, got.content);

    const excluded = try foldAll(arena, .{ .exclude_reasoning = true }, events.items);
    try std.testing.expectEqualStrings("", excluded.reasoning);
    try std.testing.expectEqualStrings(want_content.items, excluded.content);
}

test "property: the fold gives the reasoning text and the content with the newlines after a close" {
    try prop.forAll(
        .{ .site = 0x5E1D_F01D, .cases = 2000 },
        {},
        u64,
        prop.genSeed(void),
        checkFold,
    );
}
