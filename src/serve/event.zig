//! The values that cross the two internal boundaries of the serve layer. `Request` flows from a
//! reader thread to the engine thread, and `OutEvent` flows from the engine thread to a writer
//! thread. `Codec` carries the text and token knowledge (chat template, tokenizer, piece table)
//! that the scheduler needs without owning it.
//!
//! Ownership. `OutEvent` is a fixed-size value. Token text, error detail, and model name are
//! inline bounded arrays, so the bounded output queues hold plain copies and need no ownership
//! rule. `Request` is the one value that owns bytes across a thread hop. The reader dupes
//! system-prompt, turn, and pair text into the gpa, and the scheduler frees it after tokenizing.
//!
//! Synthesized requests. The server makes `conn_closed` when a connection drops, and the
//! scheduler then sweeps the sessions of that connection. A writer task makes `wakeup` after it
//! drains a queue that had parked an event, so an idle engine loop runs a tick and retries the
//! park. Neither request carries a reply.
//!
//! Tools. A binary session renders its tools at the open and the results of its calls at a
//! later turn. The KV holds the sampled reply, so no past call renders again. The codec cuts
//! each part from the conversation render of the family, so the tool text of every family has
//! one source. The render of a system message and a user message ends with the first turn wrap
//! of that message, so the text before that wrap is the system block with the tool list. A family
//! whose template puts the tools in the user turn has no such cut, and the open refuses it.
//!
//! Writer hand-offs. The writer task is the single writer of the stream. So the reader hands it
//! the PONG for a peer PING, and the ERROR that refuses a handshake, through the out-queue.

const std = @import("std");
const Allocator = std.mem.Allocator;
const protocol = @import("protocol.zig");
const zmtp = @import("zmtp.zig");
const limits = @import("../core/limits.zig");
const chat = @import("../core/chat.zig");
const chat_format = @import("../core/chat_format.zig");
const reply_scan = @import("reply_scan.zig");
const tool_form = @import("../core/tool_form.zig");
const bpe = @import("../core/tokenizer/bpe.zig");
const vocab_mod = @import("../core/tokenizer/vocab.zig");

const log = std.log.scoped(.serve);

// -- types ------------------------------------------------------------------

/// One decoded client frame plus its origin, handed to the engine thread.
/// The request owns text payloads in the gpa. The scheduler frees them.
pub const Request = struct {
    conn: u32,
    request_id: u32,
    session_id: u32,
    body: Body,

    pub const Body = union(enum) {
        hello,
        session_open: struct {
            sampling: protocol.Sampling,
            system_prompt: []u8,
            /// The JSON tool list of the open, duped into the gpa. Empty is no tools.
            tools: []u8 = &.{},
        },
        session_clone: struct { sampling: protocol.Sampling },
        generate: struct {
            max_tokens: u32,
            sampling: ?protocol.Sampling,
            text: []u8,
            /// The byte ranges of `text` that came from a request, for a text that a frontend
            /// rendered. The reader dupes them into the gpa with the text.
            plain: []const chat.PlainRange = &.{},
            /// The think switch of the turn: true turns thinking on, false turns it off. Null
            /// takes the server-wide mode.
            think_open: ?bool = null,
            /// Think tokens before the forced close, 0 unbounded. Null takes the server value.
            think_budget: ?u32 = null,
            /// True restarts the sampling stream at the `sampling` seed. False ignores that seed.
            reseed: bool = false,
            /// The tools of the turn. The default is off, so the scan opens no call.
            tools: reply_scan.ToolsTurn = .{},
            /// True when `text` holds the tool result records of `protocol.ToolResults`.
            tool_results: bool = false,
        },
        /// The pair records of a `session_append`, as the decoder checked them, duped into the gpa.
        session_append: struct {
            n: u16,
            bytes: []u8,

            pub fn pairs(self: @This()) protocol.AppendPairs {
                return .{ .n = self.n, .bytes = self.bytes };
            }
        },
        session_keep: struct { ttl_ms: u32 },
        session_resume: struct { token: protocol.Token },
        cancel,
        session_close,
        stats,
        ping,
        shutdown,
        /// Synthesized when a connection drops.
        conn_closed,
        /// Synthesized by a writer task to wake an idle engine. The scheduler treats it as a no-op.
        wakeup,
    };
};

/// One server frame for a connection's writer task. Its size is fixed by
/// construction. The writer converts it to a `protocol.ServerMsg`.
pub const OutEvent = struct {
    request_id: u32,
    session_id: u32,
    body: Body,

    pub const Body = union(enum) {
        hello_ack: struct {
            max_seq: u32,
            max_sessions: u16,
            max_batch: u16,
            vocab_size: u32,
            eos_id: u32,
            think_mode: protocol.ThinkMode,
            think_budget: u32,
            tool_form: protocol.ToolForm,
            resume_ttl_max_ms: u32,
            recommended_think: protocol.Sampling,
            recommended_plain: protocol.Sampling,
            name_len: u8,
            name: [limits.max_model_name_bytes]u8,
        },
        session_opened: struct { kv_pos: u32 },
        token: struct {
            token_id: u32,
            channel: protocol.Channel,
            text_len: u16,
            text: [limits.max_token_text_bytes]u8,
        },
        done: struct {
            finish_reason: protocol.FinishReason,
            turn_prompt_tokens: u32,
            gen_tokens: u32,
            kv_pos: u32,
            prefill_ms: f32,
            decode_ms: f32,
            reasoning_tokens: u32,
        },
        err: struct { code: protocol.ErrorCode, detail_len: u8, detail: [64]u8 },
        stats_ack: struct {
            sessions_open: u16,
            sessions_decoding: u16,
            tokens_generated_total: u64,
            uptime_ms: u64,
        },
        pong,
        session_closed,
        shutdown_ack,
        appended: protocol.Appended,
        kept: struct { granted_ms: u32, token: protocol.Token },
        resumed: protocol.Resumed,
        /// The PONG for a peer PING.
        zmtp_pong: struct { len: u8, context: [zmtp.max_ping_context_bytes]u8 },
        /// The ERROR that refuses a handshake.
        zmtp_error: struct { len: u8, reason: [64]u8 },
    };

    pub fn token(
        request_id: u32,
        session_id: u32,
        id: u32,
        channel: protocol.Channel,
        piece: []const u8,
    ) OutEvent {
        comptime std.debug.assert(limits.max_token_text_bytes <= std.math.maxInt(u16));
        std.debug.assert(piece.len <= limits.max_token_text_bytes);
        var body: Body = .{
            .token = .{
                .token_id = id,
                .channel = channel,
                .text_len = @intCast(piece.len),
                .text = undefined,
            },
        };
        @memcpy(body.token.text[0..piece.len], piece);
        return .{ .request_id = request_id, .session_id = session_id, .body = body };
    }

    pub fn fail(
        request_id: u32,
        session_id: u32,
        code: protocol.ErrorCode,
        detail: []const u8,
    ) OutEvent {
        std.debug.assert(detail.len <= 64);

        var body: Body = .{
            .err = .{ .code = code, .detail_len = @intCast(detail.len), .detail = undefined },
        };
        @memcpy(body.err.detail[0..detail.len], detail);
        return .{ .request_id = request_id, .session_id = session_id, .body = body };
    }

    pub fn zmtpPong(context: []const u8) OutEvent {
        std.debug.assert(context.len <= zmtp.max_ping_context_bytes);

        var body: Body = .{ .zmtp_pong = .{ .len = @intCast(context.len), .context = undefined } };
        @memcpy(body.zmtp_pong.context[0..context.len], context);
        return .{ .request_id = 0, .session_id = 0, .body = body };
    }

    pub fn zmtpError(reason: []const u8) OutEvent {
        std.debug.assert(reason.len <= 64);

        var body: Body = .{ .zmtp_error = .{ .len = @intCast(reason.len), .reason = undefined } };
        @memcpy(body.zmtp_error.reason[0..reason.len], reason);
        return .{ .request_id = 0, .session_id = 0, .body = body };
    }
};

/// How the text of a turn enters the context. `system` and `open_first` start the sequence, with
/// BOS from the encoder. The other two continue one.
pub const TurnKind = enum { system, open_first, first_after_system, continuation };

/// The tool text of one binary request.
pub const ToolText = union(enum) {
    /// The system block of a session open with its tool list, a JSON array.
    open: struct { system_prompt: []const u8, tools_json: []const u8 },
    /// The results of the calls of the last reply, then the open reply.
    results: protocol.ToolResults,
};

pub const ToolTextError = error{
    OutOfMemory,
    /// The tool list is not a JSON array of 1 to `limits.openai_max_tools` tools of the form.
    ToolsUnusable,
    /// The family puts its tools or results where no binary turn can cut them.
    ToolsUnsupported,
};

/// The text and token codec over the vocab and chat template of the loaded model. The scheduler
/// is generic over this shape, so its tests can run a fake with no model on disk.
pub const Codec = struct {
    vocab: *const vocab_mod.Vocab,
    kind: chat.Kind,
    /// id -> displayable bytes, built at server start. Each piece fits the token text bound, and
    /// the piece of a control token is empty.
    pieces: []const []const u8,
    eos_id: u32,

    /// Wrap `text` for its place in the conversation and tokenize. `open` is the think switch that
    /// the scheduler resolved, so the wrap tail and the entry agree. The caller owns the ids.
    pub fn turnTokens(
        self: *const Codec,
        gpa: Allocator,
        turn: TurnKind,
        text: []const u8,
        plain: []const chat.PlainRange,
        open: bool,
    ) ![]u32 {
        // The binary reader passes the raw text of a client, never a rendered one.
        std.debug.assert(plain.len == 0);

        const kind = renderKind(self.kind, open);
        const prompt = switch (turn) {
            .system => try chat.promptSystemAlloc(gpa, kind, text),
            .open_first => try chat.promptAlloc(gpa, kind, text),
            .first_after_system => try chat.promptFirstTurnAlloc(gpa, kind, text),
            .continuation => try chat.promptContinuationAlloc(gpa, kind, text),
        };

        defer gpa.free(prompt.text);

        const sequence_start = turn == .system or turn == .open_first;
        const ids = try bpe.encodePromptAlloc(
            self.vocab,
            gpa,
            prompt.text,
            prompt.plain(),
            sequence_start,
        );
        log.debug("encode: {t} turn, {d} B -> {d} tokens", .{ turn, text.len, ids.len });
        return ids;
    }

    /// Tokenize one kept pair at `order`, the user wrap and the reply apart. The reply encodes as
    /// plain text, so a sampled user-defined tag in it gets other ids than the live turn sampled.
    /// A sampled control token sent no text, so the reply holds none. The caller owns the ids.
    pub fn pairTokens(
        self: *const Codec,
        gpa: Allocator,
        order: chat.PairOrder,
        user: []const u8,
        assistant: []const u8,
    ) ![]u32 {
        const prompt = try chat.promptPairUserAlloc(gpa, self.kind, order, user);
        defer gpa.free(prompt.text);

        const start = order == .open_first;
        const head = try bpe.encodePromptAlloc(self.vocab, gpa, prompt.text, prompt.plain(), start);
        defer gpa.free(head);

        const whole: []const chat.PlainRange = &.{.{ .start = 0, .end = assistant.len }};
        const reply = try bpe.encodePromptAlloc(self.vocab, gpa, assistant, whole, false);
        defer gpa.free(reply);

        const ids = try std.mem.concat(gpa, u32, &.{ head, reply });
        log.debug(
            "encode: {t} pair, {d}+{d} B -> {d}+{d} tokens",
            .{ order, user.len, assistant.len, head.len, reply.len },
        );
        return ids;
    }

    pub fn piece(self: *const Codec, id: u32) []const u8 {
        std.debug.assert(id < self.pieces.len);

        return self.pieces[id];
    }

    /// The call syntax of the family. The server names it in `hello_ack`.
    pub fn toolForm(self: *const Codec) tool_form.ToolForm {
        return chat_format.formatOf(self.kind).tools;
    }

    /// Render and tokenize the tool text of a binary request. An open starts the sequence, and
    /// results continue it. `open` is the think switch of the turn. The caller owns the ids.
    pub fn toolTokens(
        self: *const Codec,
        gpa: Allocator,
        text: ToolText,
        open: bool,
    ) (ToolTextError || bpe.EncodeError)![]u32 {
        std.debug.assert(self.eos_id < self.vocab.tokens.len);

        const eos_text = self.vocab.tokens[self.eos_id];
        var prompt = try toolPromptAlloc(gpa, renderKind(self.kind, open), text, eos_text);
        defer prompt.deinit(gpa);

        const start = text == .open;
        const ids = try bpe.encodePromptAlloc(self.vocab, gpa, prompt.text, prompt.plain(), start);
        log.debug(
            "encode: {t} tool text, {d} B -> {d} tokens",
            .{ text, prompt.text.len, ids.len },
        );
        return ids;
    }
};

/// The tool text of `text` for `kind`, cut from the conversation render of the family. An open
/// ends where the first turn wrap starts. Results start at the end text of the reply, because
/// the KV never decoded that token, and they end with the open reply.
pub fn toolPromptAlloc(
    gpa: Allocator,
    kind: chat.Kind,
    text: ToolText,
    eos_text: []const u8,
) ToolTextError!chat.Prompt {
    std.debug.assert(eos_text.len > 0);
    if (chat_format.formatOf(kind).tools == .none) return error.ToolsUnsupported;

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var messages: [limits.openai_max_tool_calls + 2]chat.Message = undefined;
    var n: usize = 0;
    var tools: []const std.json.Value = &.{};
    switch (text) {
        .open => |o| {
            tools = try toolList(arena, o.tools_json);
            if (o.system_prompt.len > 0) {
                messages[n] = .{ .role = .system, .content = o.system_prompt };
                n += 1;
            }
            messages[n] = .{ .role = .user, .content = cut_marker };
            n += 1;
        },
        .results => |r| {
            std.debug.assert(r.n >= 1);
            std.debug.assert(r.n <= limits.openai_max_tool_calls);

            messages[0] = .{ .role = .user, .content = cut_marker };
            messages[1] = .{ .role = .assistant, .content = cut_marker };
            n = 2;
            var it = r.iterator();
            while (it.next()) |result| : (n += 1) {
                messages[n] = .{ .role = .tool, .content = result.content, .name = result.name };
            }
        },
    }

    const whole = chat.promptConversationAlloc(arena, kind, .{
        .messages = messages[0..n],
        .tools = tools,
    }) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.NoFirstMessage,
        error.ToolsUnsupported,
        error.CallNameMismatch,
        => error.ToolsUnsupported,
        else => error.ToolsUnusable,
    };
    const ranges = whole.plain();

    // Find the cut, the first byte of the part that this request adds.
    const span: struct { start: usize, end: usize } = switch (text) {
        .open => blk: {
            const first = try chat.promptFirstTurnAlloc(arena, kind, cut_marker);
            if (!std.mem.endsWith(u8, whole.text, first.text)) return error.ToolsUnsupported;
            break :blk .{ .start = 0, .end = whole.text.len - first.text.len };
        },
        .results => blk: {
            // The second range is the reply marker, so the end text of the reply follows it.
            std.debug.assert(ranges.len >= 2);
            const reply = whole.text[ranges[1].start..ranges[1].end];
            std.debug.assert(std.mem.eql(u8, reply, cut_marker));
            const at = std.mem.findPos(u8, whole.text, ranges[1].end, eos_text) orelse {
                return error.ToolsUnsupported;
            };
            break :blk .{ .start = at, .end = whole.text.len };
        },
    };
    std.debug.assert(span.start < span.end);

    // Copy the part and the plain ranges inside it. A template that writes no end text after the
    // reply puts the cut at the first end text of a result, so a range that crosses the cut ends
    // the request.
    var plain: std.ArrayList(chat.PlainRange) = .empty;
    errdefer plain.deinit(gpa);
    for (ranges) |range| {
        if (range.end <= span.start or range.start >= span.end) continue;
        if (range.start < span.start) return error.ToolsUnsupported;
        if (range.end > span.end) return error.ToolsUnsupported;
        try plain.append(gpa, .{
            .start = range.start - span.start,
            .end = range.end - span.start,
        });
    }

    const out = try gpa.dupe(u8, whole.text[span.start..span.end]);
    errdefer gpa.free(out);
    return .{ .text = out, .conversation_plain = try plain.toOwnedSlice(gpa) };
}

// -- helpers ----------------------------------------------------------------

/// The user text of the render that the cut drops. Any text works, and one byte keeps the render
/// short.
const cut_marker = "x";

/// The tools of a JSON list, in the arena.
fn toolList(arena: Allocator, json: []const u8) ToolTextError![]const std.json.Value {
    const value = std.json.parseFromSliceLeaky(std.json.Value, arena, json, .{}) catch |err| {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.ToolsUnusable,
        };
    };
    if (value != .array) return error.ToolsUnusable;

    const items = value.array.items;
    if (items.len == 0 or items.len > limits.openai_max_tools) return error.ToolsUnusable;
    for (items) |tool| {
        if (tool != .object) return error.ToolsUnusable;
    }

    return items;
}

/// The kind that renders a turn with the think switch `open`. An open switch keeps the effort of
/// the server when it thinks. A family with no thinking mode renders one way, and the scheduler
/// refuses an open turn on it first.
fn renderKind(kind: chat.Kind, open: bool) chat.Kind {
    const out = chat.resolveThinking(kind, if (open) .on else .off) catch kind;
    std.debug.assert(std.meta.activeTag(out) == std.meta.activeTag(kind));
    if (chat_format.formatOf(kind).hasThink()) std.debug.assert(chat.canThink(out) == open);

    return out;
}

// -- tests ------------------------------------------------------------------

test "a token event carries a piece at the full text bound" {
    const long = [_]u8{'x'} ** limits.max_token_text_bytes;
    const ev = OutEvent.token(1, 2, 3, .content, &long);
    try std.testing.expectEqual(@as(u16, limits.max_token_text_bytes), ev.body.token.text_len);
    try std.testing.expectEqualSlices(u8, &long, ev.body.token.text[0..ev.body.token.text_len]);
}

test "renderKind: the switch picks the think tail of the turn wrap" {
    const gpa = std.testing.allocator;
    const qwen_on: chat.Kind = .{ .chatml_qwen = .high };
    const qwen_off: chat.Kind = .{ .chatml_qwen = .none };
    for ([_]chat.Kind{ qwen_on, qwen_off }) |server| {
        for ([_]bool{ true, false }) |open| {
            const kind = renderKind(server, open);
            try std.testing.expectEqual(open, chat.thinkOpen(kind));
            const want = try chat.promptFirstTurnAlloc(gpa, if (open) qwen_on else qwen_off, "hi");
            defer gpa.free(want.text);

            const got = try chat.promptFirstTurnAlloc(gpa, kind, "hi");
            defer gpa.free(got.text);

            try std.testing.expectEqualStrings(want.text, got.text);
        }
    }

    // The open tail differs from the closed tail, so the switch is visible.
    const open_text = try chat.promptContinuationAlloc(gpa, renderKind(qwen_off, true), "x");
    defer gpa.free(open_text.text);

    const closed_text = try chat.promptContinuationAlloc(gpa, renderKind(qwen_on, false), "x");
    defer gpa.free(closed_text.text);

    try std.testing.expect(!std.mem.eql(u8, open_text.text, closed_text.text));
    // A family with no thinking mode renders one way.
    try std.testing.expectEqual(chat.Kind.chatml_smollm2, renderKind(.chatml_smollm2, false));
    try std.testing.expectEqual(chat.Kind.llama3, renderKind(.llama3, true));
}

test "renderKind: an open switch keeps the server effort, and a closed one renders none" {
    const Case = struct { server: chat.Kind, open: bool, want: chat.Kind };
    const bonsai_xhigh: chat.Kind = .{ .chatml_bonsai = .xhigh };
    const cases = [_]Case{
        .{ .server = bonsai_xhigh, .open = true, .want = bonsai_xhigh },
        .{ .server = bonsai_xhigh, .open = false, .want = .{ .chatml_bonsai = .none } },
        .{ .server = .{ .chatml_qwen4 = .none }, .open = true, .want = .{ .chatml_qwen4 = .high } },
        .{ .server = .{ .inkling = .high }, .open = false, .want = .{ .inkling = .none } },
        .{ .server = .{ .inkling = .low }, .open = true, .want = .{ .inkling = .low } },
    };
    for (cases) |c| {
        try std.testing.expectEqual(c.want, renderKind(c.server, c.open));
    }
}

const test_tools_json =
    \\[{"type": "function", "function": {"name": "get_weather", "description": "The weather.",
    \\"parameters": {"type": "object", "properties": {"city": {"type": "string"}},
    \\"required": ["city"]}}}]
;

/// The tool families and the end text of each, from the template of the family.
const ToolFamily = struct { kind: chat.Kind, eos: []const u8 };
const tool_families = [_]ToolFamily{
    .{ .kind = .{ .chatml_qwen = .none }, .eos = "<|im_end|>" },
    .{ .kind = .{ .chatml_qwen = .high }, .eos = "<|im_end|>" },
    .{ .kind = .{ .chatml_bonsai = .medium }, .eos = "<|im_end|>" },
    .{ .kind = .{ .chatml_bonsai = .xhigh }, .eos = "<|im_end|>" },
    .{ .kind = .{ .chatml_qwen4 = .high }, .eos = "<|im_end|>" },
    .{ .kind = .{ .chatml_qwen4 = .none }, .eos = "<|im_end|>" },
    .{ .kind = .{ .inkling = .high }, .eos = "<|content_model_end_sampling|>" },
};

fn expectPlainIn(prompt: *const chat.Prompt, texts: []const []const u8) !void {
    const ranges = prompt.plain();
    try std.testing.expectEqual(texts.len, ranges.len);
    for (ranges, texts) |range, want| {
        try std.testing.expectEqualStrings(want, prompt.text[range.start..range.end]);
    }
}

test "toolPromptAlloc: the open block and any first turn give the conversation render" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const list = try std.json.parseFromSliceLeaky(std.json.Value, arena, test_tools_json, .{});
    const tools = list.array.items;
    for (tool_families) |f| {
        for ([_][]const u8{ "", "Be brief." }) |system| {
            var block = try toolPromptAlloc(gpa, f.kind, .{ .open = .{
                .system_prompt = system,
                .tools_json = test_tools_json,
            } }, f.eos);
            defer block.deinit(gpa);

            // A user text other than the marker of the cut.
            const user = "What is the weather in Paris?";
            var messages: [2]chat.Message = undefined;
            var n: usize = 0;
            if (system.len > 0) {
                messages[0] = .{ .role = .system, .content = system };
                n = 1;
            }
            messages[n] = .{ .role = .user, .content = user };
            const whole = try chat.promptConversationAlloc(arena, f.kind, .{
                .messages = messages[0 .. n + 1],
                .tools = tools,
            });
            const first = try chat.promptFirstTurnAlloc(arena, f.kind, user);
            const joined = try std.mem.concat(arena, u8, &.{ block.text, first.text });
            try std.testing.expectEqualStrings(whole.text, joined);
            try std.testing.expect(std.mem.find(u8, block.text, "get_weather") != null);
        }
    }
}

test "toolPromptAlloc: the results start at the end text of the reply and end with the open reply" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var buf: [128]u8 = undefined;
    const results = [_]protocol.ToolResult{
        .{ .name = "get_weather", .content = "{\"temp\": 21}" },
        .{ .name = "get_time", .content = "noon" },
    };
    const records = try protocol.toolResultsOf(protocol.encodeToolResults(&results, &buf));
    for (tool_families) |f| {
        var part = try toolPromptAlloc(gpa, f.kind, .{ .results = records }, f.eos);
        defer part.deinit(gpa);

        try std.testing.expect(std.mem.startsWith(u8, part.text, f.eos));
        // The part does not depend on the user text or on the reply.
        const messages = [_]chat.Message{
            .{ .role = .user, .content = "Weather and time?" },
            .{ .role = .assistant, .content = "I call the tools." },
            .{ .role = .tool, .content = results[0].content, .name = results[0].name },
            .{ .role = .tool, .content = results[1].content, .name = results[1].name },
        };
        const whole = try chat.promptConversationAlloc(arena, f.kind, .{ .messages = &messages });
        try std.testing.expect(std.mem.endsWith(u8, whole.text, part.text));
        // Each result is request text, and nothing else of the part is.
        for (part.plain()) |range| {
            const t = part.text[range.start..range.end];
            const known = for (results) |r| {
                if (std.mem.eql(u8, t, r.content) or std.mem.eql(u8, t, r.name)) break true;
            } else false;
            try std.testing.expect(known);
        }
    }
}

test "toolPromptAlloc: Qwen3.5 results share one user turn, and Qwen4 results take a turn each" {
    const gpa = std.testing.allocator;
    var buf: [64]u8 = undefined;
    const results = [_]protocol.ToolResult{
        .{ .name = "f", .content = "a" },
        .{ .name = "g", .content = "b" },
    };
    const records = try protocol.toolResultsOf(protocol.encodeToolResults(&results, &buf));

    const text: ToolText = .{ .results = records };
    var qwen = try toolPromptAlloc(gpa, .{ .chatml_qwen = .high }, text, "<|im_end|>");
    defer qwen.deinit(gpa);
    try std.testing.expectEqualStrings("<|im_end|>\n<|im_start|>user\n<tool_response>\na\n" ++
        "</tool_response>\n<tool_response>\nb\n</tool_response><|im_end|>\n" ++
        "<|im_start|>assistant\n<think>\n", qwen.text);
    try expectPlainIn(&qwen, &.{ "a", "b" });

    var qwen4 = try toolPromptAlloc(gpa, .{ .chatml_qwen4 = .none }, text, "<|im_end|>");
    defer qwen4.deinit(gpa);
    try std.testing.expectEqualStrings("<|im_end|>\n<|im_start|>tool\na\n<|im_end|>\n" ++
        "<|im_start|>tool\nb\n<|im_end|>\n<|im_start|>assistant\n<think></think>", qwen4.text);
    try expectPlainIn(&qwen4, &.{ "a", "b" });
}

test "toolPromptAlloc refuses a family that cannot cut, and a tool list that is no list of tools" {
    const gpa = std.testing.allocator;
    const open: ToolText = .{ .open = .{ .system_prompt = "", .tools_json = test_tools_json } };
    // The Llama template writes its tools into the first user message.
    try std.testing.expectError(
        error.ToolsUnsupported,
        toolPromptAlloc(gpa, .llama3, open, "<|eot_id|>"),
    );
    try std.testing.expectError(
        error.ToolsUnsupported,
        toolPromptAlloc(gpa, .chatml_smollm2, open, "<|im_end|>"),
    );

    const qwen: chat.Kind = .{ .chatml_qwen = .none };
    for ([_][]const u8{ "", "[]", "{}", "[1]", "[{}, 2]", "not json" }) |json| {
        const bad: ToolText = .{ .open = .{ .system_prompt = "", .tools_json = json } };
        const got = toolPromptAlloc(gpa, qwen, bad, "<|im_end|>");
        try std.testing.expectError(error.ToolsUnusable, got);
    }
}

test "toolPromptAlloc refuses results when the first end text after the reply is in a result" {
    const gpa = std.testing.allocator;
    var buf: [64]u8 = undefined;
    // The Qwen template ends the reply with its turn end, so a model end text of another form
    // first appears inside the result.
    const results = [_]protocol.ToolResult{.{ .name = "f", .content = "a<|endoftext|>b" }};
    const records = try protocol.toolResultsOf(protocol.encodeToolResults(&results, &buf));
    const text: ToolText = .{ .results = records };
    for ([_]chat.Kind{ .{ .chatml_qwen = .none }, .{ .chatml_qwen4 = .none } }) |kind| {
        const got = toolPromptAlloc(gpa, kind, text, "<|endoftext|>");
        try std.testing.expectError(error.ToolsUnsupported, got);
    }
}

test "toolPromptAlloc leaks nothing when an allocation fails" {
    const open: ToolText = .{ .open = .{ .system_prompt = "S", .tools_json = test_tools_json } };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkToolPrompt, .{open});
}

fn checkToolPrompt(gpa: Allocator, text: ToolText) !void {
    var prompt = toolPromptAlloc(gpa, .{ .chatml_qwen4 = .high }, text, "<|im_end|>") catch |err| {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => err,
        };
    };
    prompt.deinit(gpa);
}
