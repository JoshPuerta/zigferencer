//! The reply scan of a turn: the tag rules of the server, and the scan state of one turn. The
//! scheduler holds both by value and feeds each accepted token to `ReplyTurn.accept`, which gives
//! the channel of the token.
//!
//! Regions. A turn is outside every block (`out`), inside a reasoning block, inside a text block,
//! or inside a call. A tag id moves the region by its action in the rules. Inside a block, only a
//! tag that closes the block acts, so a call never opens inside reasoning or text. Outside every
//! block, a tag that opens nothing is markup: structure that belongs to no reply field.
//!
//! Calls. A call opens only when the turn has tools on and fewer than `calls_max` closed calls.
//! Its close tag, or end-of-sequence in a family that writes no close, closes it and counts it.
//!
//! Think block. A prompt form opens the block in the render, so an open turn starts inside it, and
//! its first event is the echo: the open id alone, which counts as no generated token and never
//! enters the KV. A model form starts outside, and the model opens each block with its open id.
//! A think budget forces ids: at the budget, the close and the text after it replace the sampled
//! ones. A model form that opens a block past the budget, or with the switch off, gets the forced
//! ids at once, so the block holds no token.
//!
//! Invariant. The closed calls stay at or under the cap, and an open call has room for its close.
//! A positive budget holds the count at or under the budget. The forced ids left are a
//! suffix of the forced ids of the config, so a turn holds at most `limits.think_force_ids_max`.
//! The close leads them, so the token after the budget is the close.
//!
//! Requests. `begin` reads request data, so it refuses a request that the config cannot serve
//! before any assert reads the request.

const std = @import("std");
const chat_format = @import("../core/chat_format.zig");
const limits = @import("../core/limits.zig");
const protocol = @import("protocol.zig");
const TagAction = chat_format.TagAction;
const log = std.log.scoped(.serve);

// -- constants --------------------------------------------------------------

/// The id that names no token. A config without tags holds it.
pub const no_token: u32 = std.math.maxInt(u32);

// -- types ------------------------------------------------------------------

/// One tag of the reply as an id, and what it does.
pub const TagRule = struct { id: u32, action: TagAction };

/// The tag rules of the model as ids. The scheduler sees ids only, so the launcher encodes the
/// tag texts of the chat format and passes the ids here.
pub const ReplyTags = struct {
    /// Only the first `rules_len` entries hold rules.
    rules: [limits.reply_tags_max]TagRule = @splat(.{ .id = no_token, .action = .header }),
    rules_len: u8 = 0,
    think_opens: chat_format.ThinkOpens = .prompt,
    outside: chat_format.Outside = .content,
    /// A turn can reason unless its request says otherwise.
    open_default: bool = false,
    /// Think tokens before the forced close. Zero is unbounded.
    budget: u32 = 0,
    /// The ids forced at the budget: the close, then the text after it.
    force: [limits.think_force_ids_max]u32 = @splat(no_token),
    force_len: u8 = 0,
    /// The most calls in one reply. Zero opens no call.
    calls_max: u8 = 0,
    /// End-of-sequence inside a call closes the call, for a family that writes no call close.
    call_ends_at_eos: bool = false,

    pub fn ruleSlice(self: *const ReplyTags) []const TagRule {
        return self.rules[0..self.rules_len];
    }

    /// The action of `id`, or null when `id` is no tag. The rules hold at most
    /// `limits.reply_tags_max` entries, so a linear search is enough.
    pub fn actionOf(self: *const ReplyTags, id: u32) ?TagAction {
        for (self.ruleSlice()) |r| {
            if (r.id == id) return r.action;
        }

        return null;
    }

    /// The id of the first rule with `action`, or null.
    pub fn idOf(self: *const ReplyTags, action: TagAction) ?u32 {
        for (self.ruleSlice()) |r| {
            if (r.action == action) return r.id;
        }

        return null;
    }

    /// The id that ends a think block: the think close, else the block close.
    pub fn closeId(self: *const ReplyTags) ?u32 {
        return self.idOf(.think_close) orelse self.idOf(.block_close);
    }

    pub fn hasThink(self: *const ReplyTags) bool {
        return self.idOf(.think_open) != null and self.closeId() != null;
    }

    /// True when a reply can hold a call: a cap, an open tag, and a close tag or the end rule.
    pub fn hasCalls(self: *const ReplyTags) bool {
        if (self.calls_max == 0) return false;
        if (self.idOf(.call_open) == null) return false;
        const close = self.idOf(.call_close) orelse self.idOf(.block_close);
        return close != null or self.call_ends_at_eos;
    }

    /// The open id that a prompt form echoes as the first event of an open turn.
    pub fn echoId(self: *const ReplyTags) u32 {
        std.debug.assert(self.think_opens == .prompt);
        return self.idOf(.think_open).?;
    }

    /// The think mode that `hello_ack` reports.
    pub fn mode(self: *const ReplyTags) protocol.ThinkMode {
        if (!self.hasThink()) return .none;
        return if (self.open_default) .on else .off;
    }
};

/// The two refusals of a think request.
pub const ScanError = error{
    /// The request opens the block or sets a budget, and the model has no think tags.
    NoThinkTags,
    /// The budget is positive, and the model has no forced close.
    NoForcedClose,
};

/// The refusals of a turn that asks for tools.
pub const ToolsError = ScanError || error{
    /// The request turns tools on, and the model has no call tags.
    NoCallTags,
};

pub const Region = enum { out, reasoning, text, call };

/// The tools of one turn, as its request asks. The default is off, so a turn opens no call.
pub const ToolsTurn = struct {
    on: bool = false,
    /// The call cap of the request. Null takes the cap of the config. The turn takes the lower cap.
    calls_max: ?u8 = null,
};

/// The scan state of one turn: the region, the count inside reasoning blocks, the budget, the
/// forced ids left, and the closed calls.
pub const ReplyTurn = struct {
    region: Region = .out,
    /// The think switch that the render of the turn read. In the prompt form it opens the block,
    /// in the model form it lets the model reason.
    think_on: bool = false,
    /// A model form with the switch off: every block gets the forced close at once.
    closed: bool = false,
    /// Tokens accepted inside reasoning blocks, the close excluded.
    n: u32 = 0,
    /// Think tokens before the forced close, from the request or the server.
    budget: u32 = 0,
    /// The forced ids still left are `forced[forced_head..forced_len]`. A load happens only on an
    /// empty queue, so the queue needs no wraparound.
    forced: [limits.think_force_ids_max]u32 = @splat(no_token),
    forced_len: u8 = 0,
    forced_head: u8 = 0,
    /// The request rendered tools and lets the model call them.
    tools_on: bool = false,
    /// The call cap of the config, kept with the turn so that the invariant reads it.
    call_cap: u8 = 0,
    /// Calls closed in the turn.
    k: u8 = 0,

    /// The scan state of a new turn with tools off. `beginTools` holds the rules.
    pub fn begin(
        tags: *const ReplyTags,
        open_request: ?bool,
        budget_request: ?u32,
    ) ScanError!ReplyTurn {
        return beginTools(tags, open_request, budget_request, .{}) catch |err| switch (err) {
            error.NoThinkTags => error.NoThinkTags,
            error.NoForcedClose => error.NoForcedClose,
            // A turn with tools off asks for no call tags.
            error.NoCallTags => unreachable,
        };
    }

    /// The scan state of a new turn, or the refusal of its request. The switch resolves once, so
    /// the render of the turn and its scan state read the same flag.
    pub fn beginTools(
        tags: *const ReplyTags,
        open_request: ?bool,
        budget_request: ?u32,
        tools: ToolsTurn,
    ) ToolsError!ReplyTurn {
        // The decode of a request bounds its budget.
        if (budget_request) |b| std.debug.assert(b <= limits.max_model_ctx);

        // A closed block is the only mode of a model with no tags, so that switch passes.
        const open = open_request orelse tags.open_default;
        if ((open or budget_request != null) and !tags.hasThink()) return error.NoThinkTags;

        const budget = budget_request orelse tags.budget;
        std.debug.assert(budget <= limits.max_model_ctx);
        if (budget > 0 and tags.force_len == 0) return error.NoForcedClose;
        if (tools.on and !tags.hasCalls()) return error.NoCallTags;

        const prompt_form = tags.think_opens == .prompt;
        const turn: ReplyTurn = .{
            .region = if (open and prompt_form) .reasoning else .out,
            .think_on = open,
            .closed = !open and !prompt_form,
            .budget = budget,
            .tools_on = tools.on,
            .call_cap = @min(tags.calls_max, tools.calls_max orelse tags.calls_max),
        };
        if (turn.think_on) std.debug.assert(tags.hasThink());
        if (turn.closed) std.debug.assert(tags.force_len >= 1);
        if (turn.tools_on) std.debug.assert(tags.hasCalls());
        if (turn.budget > 0) {
            std.debug.assert(tags.hasThink());
            std.debug.assert(tags.force_len >= 1);
        }
        turn.assertInvariant();
        return turn;
    }

    /// The next forced id, or null when none is left.
    pub fn takeForced(self: *ReplyTurn) ?u32 {
        self.assertInvariant();
        if (self.forced_head == self.forced_len) return null;

        const id = self.forced[self.forced_head];
        self.forced_head += 1;
        std.debug.assert(id != no_token);
        self.assertInvariant();
        return id;
    }

    /// The channel of one accepted token, and its move of the scan state. A forced id follows the
    /// rule of a sampled one. Inside a reasoning block every id but a close counts, as the
    /// end-of-sequence id does. A count at a positive budget queues the forced ids.
    pub fn accept(
        self: *ReplyTurn,
        tags: *const ReplyTags,
        token: u32,
        eos_id: u32,
    ) protocol.Channel {
        self.assertInvariant();
        defer self.assertInvariant();

        const action = tags.actionOf(token);
        switch (self.region) {
            .reasoning => {
                if (action == .think_close or action == .block_close) {
                    self.region = .out;
                    return .close_tag;
                }

                self.n += 1;
                if (self.budget > 0 and self.n == self.budget) {
                    self.loadForced(tags);
                }
                return .reasoning;
            },
            .text => {
                if (token == eos_id) return .content;
                if (action == .block_close) {
                    self.region = .out;
                    return .markup;
                }

                return .content;
            },
            .call => {
                if (token == eos_id) {
                    // The scheduler ends the turn on it, so a call that stays open is no call.
                    if (!tags.call_ends_at_eos) return .content;
                    return self.closeCall();
                }

                if (action == .call_close or action == .block_close) return self.closeCall();
                return .call;
            },
            .out => {
                if (token == eos_id) return .content;
                const a = action orelse return switch (tags.outside) {
                    .content => .content,
                    .markup => .markup,
                };
                switch (a) {
                    .think_open => if (tags.think_opens == .model) {
                        self.region = .reasoning;
                        // A block past the budget or on a closed turn holds no token.
                        const spent = self.budget > 0 and self.n >= self.budget;
                        if (self.closed or spent) {
                            self.loadForced(tags);
                        }
                        return .open_tag;
                    },
                    .text_open => {
                        self.region = .text;
                        return .markup;
                    },
                    .call_open => if (self.tools_on) {
                        if (self.k < self.call_cap) {
                            self.region = .call;
                            return .call_tag;
                        }
                        log.info("reply scan: a call past the cap of {d} is markup", .{
                            self.call_cap,
                        });
                    },
                    // A stray tag, a header, or a call tag with tools off opens nothing.
                    .think_close, .call_close, .block_close, .header => {},
                }

                return .markup;
            },
        }
    }

    fn closeCall(self: *ReplyTurn) protocol.Channel {
        std.debug.assert(self.region == .call);
        std.debug.assert(self.k < self.call_cap);

        self.region = .out;
        self.k += 1;
        return .call_tag;
    }

    fn loadForced(self: *ReplyTurn, tags: *const ReplyTags) void {
        std.debug.assert(tags.force_len >= 1);
        std.debug.assert(self.forced_head == self.forced_len);

        @memcpy(self.forced[0..tags.force_len], tags.force[0..tags.force_len]);
        self.forced_len = tags.force_len;
        self.forced_head = 0;
    }

    fn assertInvariant(self: *const ReplyTurn) void {
        std.debug.assert(self.forced_head <= self.forced_len);
        std.debug.assert(self.forced_len <= limits.think_force_ids_max);
        if (self.budget > 0) std.debug.assert(self.n <= self.budget);
        if (self.closed) std.debug.assert(!self.think_on);
        std.debug.assert(self.k <= self.call_cap);
        if (self.region == .call) {
            std.debug.assert(self.tools_on);
            std.debug.assert(self.k < self.call_cap);
        }
    }
};

// -- api --------------------------------------------------------------------

/// The boot rules, asserted. The forced ids start with the close, because a request can bring its
/// own budget. No forced id ends a turn or opens a block, so a load happens on an empty queue.
pub fn assertReplyTags(t: ReplyTags, eos_id: u32, vocab_size: u32) void {
    std.debug.assert(t.rules_len <= limits.reply_tags_max);
    std.debug.assert(t.force_len <= limits.think_force_ids_max);

    for (t.ruleSlice(), 0..) |r, i| {
        std.debug.assert(r.id != eos_id);
        std.debug.assert(r.id < vocab_size);
        for (t.ruleSlice()[i + 1 ..]) |other| {
            std.debug.assert(other.id != r.id);
        }
    }

    for (t.force[0..t.force_len]) |id| {
        std.debug.assert(id != eos_id);
        std.debug.assert(id < vocab_size);
        std.debug.assert(t.actionOf(id) != .think_open);
    }

    if (t.force_len >= 1) {
        std.debug.assert(t.hasThink());
        std.debug.assert(t.force[0] == t.closeId().?);
    }

    if (t.budget > 0) std.debug.assert(t.force_len >= 1);
    if (t.open_default) std.debug.assert(t.hasThink());
    if (t.think_opens == .model) std.debug.assert(t.force_len >= 1);
}

// -- tests ------------------------------------------------------------------

const prop = @import("../core/utils/prop.zig");

const test_eos: u32 = 0;
const test_open: u32 = 1;
const test_close: u32 = 2;
const test_vocab: u32 = 16;
const stream_max = 64;

fn testRules(comptime rules: []const TagRule) [limits.reply_tags_max]TagRule {
    var out: [limits.reply_tags_max]TagRule = @splat(.{ .id = no_token, .action = .header });
    @memcpy(out[0..rules.len], rules);
    return out;
}

/// The prompt form of the Qwen families: the tags, the call tags, a close with one separator, and
/// no server budget.
const qwen_rules = [_]TagRule{
    .{ .id = test_open, .action = .think_open },
    .{ .id = test_close, .action = .think_close },
    .{ .id = 4, .action = .call_open },
    .{ .id = 5, .action = .call_close },
};
const test_qwen: ReplyTags = .{
    .rules = testRules(&qwen_rules),
    .rules_len = qwen_rules.len,
    .force = .{ test_close, 3, no_token, no_token },
    .force_len = 2,
};

/// The think tags alone, the config of the scan before call tags.
const test_think: ReplyTags = blk: {
    var t = test_qwen;
    t.rules_len = 2;
    break :blk t;
};

/// The model form of Inkling: a thinking block, a text block, a call block, the block close, and
/// the message header. The forced ids close the block and open a text block of a new message.
const ink_think: u32 = 6;
const ink_text: u32 = 7;
const ink_call: u32 = 8;
const ink_end: u32 = 9;
const ink_header: u32 = 10;
const inkling_rules = [_]TagRule{
    .{ .id = ink_think, .action = .think_open },
    .{ .id = ink_text, .action = .text_open },
    .{ .id = ink_call, .action = .call_open },
    .{ .id = ink_end, .action = .block_close },
    .{ .id = ink_header, .action = .header },
};
const test_inkling: ReplyTags = .{
    .rules = testRules(&inkling_rules),
    .rules_len = inkling_rules.len,
    .think_opens = .model,
    .outside = .markup,
    .open_default = true,
    .force = .{ ink_end, ink_header, ink_text, no_token },
    .force_len = 3,
};

/// The Llama call tags and no think tags.
const llama_rules = [_]TagRule{
    .{ .id = 11, .action = .call_open },
    .{ .id = 12, .action = .call_close },
};
const test_llama: ReplyTags = .{ .rules = testRules(&llama_rules), .rules_len = llama_rules.len };

/// The tool configs: the Qwen tags with two calls at most, Inkling with the cap of its format, and
/// Llama with one call that end-of-sequence closes.
const test_qwen_tools: ReplyTags = blk: {
    var t = test_qwen;
    t.calls_max = 2;
    break :blk t;
};
const test_inkling_tools: ReplyTags = blk: {
    var t = test_inkling;
    t.calls_max = limits.openai_max_tool_calls;
    break :blk t;
};
const test_llama_tools: ReplyTags = blk: {
    var t = test_llama;
    t.calls_max = 1;
    t.call_ends_at_eos = true;
    break :blk t;
};

/// The channel rule of the think block before the scan: inside the block, the close is the close
/// tag and every other id is reasoning, and outside it every id is content.
fn turnChannel(open: bool, token: u32, close_id: u32) protocol.Channel {
    if (!open) return .content;
    return if (token == close_id) .close_tag else .reasoning;
}

/// The channel that the version 3 wire carries. That reader folds markup into content and knows
/// no call.
fn wireV3(c: protocol.Channel) protocol.Channel {
    std.debug.assert(c != .call_tag);
    std.debug.assert(c != .call);

    const out: protocol.Channel = if (c == .markup) .content else c;
    std.debug.assert(@intFromEnum(out) <= @intFromEnum(protocol.Channel.close_tag));
    return out;
}

const test_configs = [_]ReplyTags{
    .{},
    test_think,
    test_qwen,
    test_inkling,
    test_llama,
    test_qwen_tools,
    test_inkling_tools,
    test_llama_tools,
};

test "assertReplyTags holds for every test config" {
    for (test_configs) |t| {
        assertReplyTags(t, test_eos, test_vocab);
    }
}

/// One turn: its open flag, its budget, and the sampled ids, whose length follows the case size.
const StreamCase = struct { open: bool, budget: u32, sampled: [stream_max]u32, len: u32 };

fn genStream(_: void, random: std.Random, size: u32) StreamCase {
    std.debug.assert(size < stream_max);

    var case: StreamCase = .{
        .open = random.uintLessThan(u8, 4) != 0,
        .budget = random.uintLessThan(u32, size + 2),
        .sampled = undefined,
        .len = size + 1,
    };
    for (case.sampled[0..case.len]) |*id| {
        // The vocab skips the end of sequence, which ends the turn before the next token.
        id.* = 1 + random.uintLessThan(u32, test_vocab - 1);
    }
    return case;
}

/// Feed the stream the way the scheduler does: a forced id replaces the sampled one, and the scan
/// reads the token after. The count stays in a positive budget, a turn at its budget takes the
/// forced ids in order with the close first, and the forced ids left are a suffix of the config.
fn checkBudget(tags: *const ReplyTags, case: StreamCase) !void {
    var turn = try ReplyTurn.begin(tags, case.open, case.budget);
    // The index into the forced ids of the config of the next forced id, while a queue is left.
    var forced_next: ?u8 = null;

    for (case.sampled[0..case.len]) |sampled| {
        const queued = turn.forced_head < turn.forced_len;
        const token = turn.takeForced() orelse sampled;
        if (queued and forced_next == null) {
            forced_next = 0;
        }
        if (forced_next) |i| {
            try std.testing.expectEqual(tags.force[i], token);
            forced_next = if (i + 1 < tags.force_len) i + 1 else null;
        }

        const n_before = turn.n;
        const region_before = turn.region;
        _ = turn.accept(tags, token, test_eos);
        if (turn.budget > 0) {
            try std.testing.expect(turn.n <= turn.budget);
        }
        // A count moves only inside a reasoning block.
        if (region_before != .reasoning) {
            try std.testing.expectEqual(n_before, turn.n);
        }

        const left = turn.forced[turn.forced_head..turn.forced_len];
        try std.testing.expect(std.mem.endsWith(u32, tags.force[0..tags.force_len], left));
    }
}

fn checkStreamQwen(_: void, case: StreamCase) anyerror!void {
    try checkBudget(&test_qwen, case);
}

fn checkStreamInkling(_: void, case: StreamCase) anyerror!void {
    try checkBudget(&test_inkling, case);
}

test "property: the think count stays in its budget, and the budget forces the close ids" {
    const opts: prop.Options = .{ .site = 0x7468_696e_0001, .max_size = stream_max - 1 };
    try prop.forAll(opts, {}, StreamCase, genStream, checkStreamQwen);
    const ink: prop.Options = .{ .site = 0x7468_696e_0002, .max_size = stream_max - 1 };
    try prop.forAll(ink, {}, StreamCase, genStream, checkStreamInkling);
}

/// The scan of a prompt-form config with think tags alone, seen through the version 3 wire, gives
/// the channels of the think block rule on every stream.
fn checkRefinesTurn(_: void, case: StreamCase) anyerror!void {
    var turn = try ReplyTurn.begin(&test_think, case.open, case.budget);
    var open = case.open;
    for (case.sampled[0..case.len]) |sampled| {
        const token = turn.takeForced() orelse sampled;
        const want = turnChannel(open, token, test_close);
        if (open and token == test_close) {
            open = false;
        }

        try std.testing.expectEqual(want, wireV3(turn.accept(&test_think, token, test_eos)));
        try std.testing.expectEqual(open, turn.region == .reasoning);
    }
}

test "property: the scan of the think tags refines the think block rule" {
    const opts: prop.Options = .{ .site = 0x7468_696e_0003, .max_size = stream_max - 1 };
    try prop.forAll(opts, {}, StreamCase, genStream, checkRefinesTurn);
}

const Edge = struct {
    tags: *const ReplyTags,
    from: Region,
    token: u32,
    to: Region,
    channel: protocol.Channel,
};

fn e(tags: *const ReplyTags, from: Region, token: u32, to: Region, ch: protocol.Channel) Edge {
    return .{ .tags = tags, .from = from, .token = token, .to = to, .channel = ch };
}

test "scan edges: one case per row of the transition table" {
    const edges = [_]Edge{
        // End-of-sequence keeps the region. Inside reasoning it counts as reasoning.
        e(&test_qwen, .reasoning, test_eos, .reasoning, .reasoning),
        e(&test_inkling, .out, test_eos, .out, .content),
        e(&test_inkling, .text, test_eos, .text, .content),
        // Reasoning closes on the think close or the block close.
        e(&test_qwen, .reasoning, test_close, .out, .close_tag),
        e(&test_inkling, .reasoning, ink_end, .out, .close_tag),
        // Every other id inside reasoning is reasoning, a tag too.
        e(&test_qwen, .reasoning, 7, .reasoning, .reasoning),
        e(&test_qwen, .reasoning, test_open, .reasoning, .reasoning),
        e(&test_qwen, .reasoning, 4, .reasoning, .reasoning),
        e(&test_inkling, .reasoning, ink_header, .reasoning, .reasoning),
        // A text block ends on the block close, and holds content.
        e(&test_inkling, .text, ink_end, .out, .markup),
        e(&test_inkling, .text, 3, .text, .content),
        // The model form opens a block from outside. The prompt form does not.
        e(&test_inkling, .out, ink_think, .reasoning, .open_tag),
        e(&test_qwen, .out, test_open, .out, .markup),
        e(&test_inkling, .out, ink_text, .text, .markup),
        // A stray close, a header, and a call tag with tools off are markup.
        e(&test_qwen, .out, test_close, .out, .markup),
        e(&test_qwen, .out, 4, .out, .markup),
        e(&test_qwen, .out, 5, .out, .markup),
        e(&test_inkling, .out, ink_header, .out, .markup),
        e(&test_inkling, .out, ink_end, .out, .markup),
        e(&test_inkling, .out, ink_call, .out, .markup),
        e(&test_llama, .out, 11, .out, .markup),
        e(&test_llama, .out, 12, .out, .markup),
        // A plain id outside goes where the format puts it.
        e(&test_qwen, .out, 7, .out, .content),
        e(&test_llama, .out, 7, .out, .content),
        e(&test_inkling, .out, 3, .out, .markup),
    };
    for (edges) |edge| {
        var turn: ReplyTurn = .{ .region = edge.from, .think_on = true };
        try std.testing.expectEqual(edge.channel, turn.accept(edge.tags, edge.token, test_eos));
        try std.testing.expectEqual(edge.to, turn.region);
    }
}

test "the inkling reply splits into reasoning, markup, and content" {
    const T = struct { id: u32, ch: protocol.Channel };
    // The model writes a header, a reasoning block, a header, a text block, and the end.
    const stream = [_]T{
        .{ .id = ink_header, .ch = .markup },
        .{ .id = ink_think, .ch = .open_tag },
        .{ .id = 3, .ch = .reasoning },
        .{ .id = 3, .ch = .reasoning },
        .{ .id = ink_end, .ch = .close_tag },
        .{ .id = ink_header, .ch = .markup },
        .{ .id = ink_text, .ch = .markup },
        .{ .id = 3, .ch = .content },
        .{ .id = ink_end, .ch = .markup },
        .{ .id = test_eos, .ch = .content },
    };
    var turn = try ReplyTurn.begin(&test_inkling, null, null);
    try std.testing.expectEqual(Region.out, turn.region);
    for (stream) |s| {
        try std.testing.expectEqual(s.ch, turn.accept(&test_inkling, s.id, test_eos));
    }
    try std.testing.expectEqual(@as(u32, 2), turn.n);
}

test "the model form forces a reopened block closed at the budget and on a closed turn" {
    // A budget of 2: the first block reaches it, and the scan queues the close sequence.
    var turn = try ReplyTurn.begin(&test_inkling, true, 2);
    _ = turn.accept(&test_inkling, ink_think, test_eos);
    _ = turn.accept(&test_inkling, 3, test_eos);
    _ = turn.accept(&test_inkling, 3, test_eos);
    for (test_inkling.force[0..test_inkling.force_len]) |want| {
        const id = turn.takeForced().?;
        try std.testing.expectEqual(want, id);
        _ = turn.accept(&test_inkling, id, test_eos);
    }
    try std.testing.expectEqual(Region.text, turn.region);

    // The text block ends, and the model opens a second block. It holds no token.
    _ = turn.accept(&test_inkling, ink_end, test_eos);
    const reopen = turn.accept(&test_inkling, ink_think, test_eos);
    try std.testing.expectEqual(protocol.Channel.open_tag, reopen);
    try std.testing.expectEqual(@as(?u32, ink_end), turn.takeForced());
    const close = turn.accept(&test_inkling, ink_end, test_eos);
    try std.testing.expectEqual(protocol.Channel.close_tag, close);
    try std.testing.expectEqual(@as(u32, 2), turn.n);

    // A closed turn forces every block closed, with no budget.
    var closed = try ReplyTurn.begin(&test_inkling, false, null);
    try std.testing.expect(closed.closed);
    _ = closed.accept(&test_inkling, ink_think, test_eos);
    try std.testing.expectEqual(@as(?u32, ink_end), closed.takeForced());
    try std.testing.expectEqual(@as(u32, 0), closed.n);
}

test "begin admits or refuses each think request as its config allows" {
    const no_tags: ReplyTags = .{};
    const no_force: ReplyTags = blk: {
        var t = test_think;
        t.force_len = 0;
        break :blk t;
    };
    const server_budget: ReplyTags = blk: {
        var t = test_think;
        t.open_default = true;
        t.budget = 3;
        break :blk t;
    };
    const Case = struct {
        tags: *const ReplyTags,
        open: ?bool,
        budget: ?u32,
        want: ScanError!ReplyTurn,
    };
    const open_turn: ReplyTurn = .{ .region = .reasoning, .think_on = true };
    const cases = [_]Case{
        .{ .tags = &no_tags, .open = null, .budget = null, .want = .{} },
        .{ .tags = &no_tags, .open = false, .budget = null, .want = .{} },
        .{ .tags = &no_tags, .open = true, .budget = null, .want = error.NoThinkTags },
        .{ .tags = &no_tags, .open = null, .budget = 0, .want = error.NoThinkTags },
        .{ .tags = &no_force, .open = true, .budget = null, .want = open_turn },
        .{ .tags = &no_force, .open = null, .budget = 0, .want = .{} },
        .{ .tags = &no_force, .open = true, .budget = 5, .want = error.NoForcedClose },
        .{ .tags = &test_think, .open = true, .budget = null, .want = open_turn },
        .{ .tags = &server_budget, .open = null, .budget = null, .want = .{
            .region = .reasoning,
            .think_on = true,
            .budget = 3,
        } },
        .{ .tags = &server_budget, .open = false, .budget = null, .want = .{ .budget = 3 } },
        .{ .tags = &server_budget, .open = null, .budget = 7, .want = .{
            .region = .reasoning,
            .think_on = true,
            .budget = 7,
        } },
        .{ .tags = &server_budget, .open = null, .budget = 0, .want = open_turn },
        // The model form starts outside, and its switch off closes every block.
        .{ .tags = &test_inkling, .open = null, .budget = null, .want = .{ .think_on = true } },
        .{ .tags = &test_inkling, .open = false, .budget = null, .want = .{ .closed = true } },
        .{ .tags = &test_llama, .open = true, .budget = null, .want = error.NoThinkTags },
    };

    for (cases) |c| {
        const got = ReplyTurn.begin(c.tags, c.open, c.budget);
        if (c.want) |want| {
            try std.testing.expectEqual(want, try got);
        } else |err| {
            try std.testing.expectError(err, got);
        }
    }
}

/// One turn of the call property: a config, its tool switch, and the sampled ids.
const CallCase = struct {
    config: u8,
    tools_on: bool,
    open: bool,
    sampled: [stream_max]u32,
    len: u32,
};

const call_configs = [_]*const ReplyTags{
    &test_qwen_tools,
    &test_inkling_tools,
    &test_llama_tools,
};

fn genCalls(_: void, random: std.Random, size: u32) CallCase {
    std.debug.assert(size < stream_max);

    var case: CallCase = .{
        .config = random.uintLessThan(u8, call_configs.len),
        .tools_on = random.boolean(),
        .open = random.boolean(),
        .sampled = undefined,
        .len = size + 1,
    };
    for (case.sampled[0..case.len]) |*id| {
        // End-of-sequence comes only last, because the scheduler ends the turn on it.
        id.* = 1 + random.uintLessThan(u32, test_vocab - 1);
    }
    if (random.boolean()) {
        case.sampled[case.len - 1] = test_eos;
    }
    return case;
}

/// The call invariants of the model on one stream: the closed calls stay at or under the cap, a
/// call opens only from outside every block, tools off sends no call channel, and the call tags
/// count two for each closed call and one for an open call.
fn checkCalls(_: void, case: CallCase) anyerror!void {
    const tags = call_configs[case.config];
    // A model with no think tags takes only a closed turn.
    const open = case.open and tags.hasThink();
    var turn = try ReplyTurn.beginTools(tags, open, null, .{ .on = case.tools_on });
    var call_tags: u32 = 0;
    for (case.sampled[0..case.len]) |sampled| {
        const token = turn.takeForced() orelse sampled;
        const before = turn.region;
        const channel = turn.accept(tags, token, test_eos);
        if (turn.region == .call) {
            try std.testing.expect(before == .call or before == .out);
        }
        if (!case.tools_on) {
            try std.testing.expect(channel != .call and channel != .call_tag);
        }
        if (channel == .call_tag) {
            call_tags += 1;
        }

        try std.testing.expect(turn.k <= tags.calls_max);
        const open_call: u32 = @intFromBool(turn.region == .call);
        try std.testing.expectEqual(2 * @as(u32, turn.k) + open_call, call_tags);
    }
}

test "property: the calls of a turn stay in the cap and open only outside every block" {
    const opts: prop.Options = .{ .site = 0x6361_6c6c_0001, .max_size = stream_max - 1 };
    try prop.forAll(opts, {}, CallCase, genCalls, checkCalls);
}

const CallEdge = struct {
    tags: *const ReplyTags,
    from: Region,
    tools_on: bool,
    k: u8,
    token: u32,
    to: Region,
    channel: protocol.Channel,
};

fn ce(
    tags: *const ReplyTags,
    from: Region,
    tools_on: bool,
    k: u8,
    token: u32,
    to: Region,
    channel: protocol.Channel,
) CallEdge {
    return .{
        .tags = tags,
        .from = from,
        .tools_on = tools_on,
        .k = k,
        .token = token,
        .to = to,
        .channel = channel,
    };
}

test "call edges: a call opens outside every block and closes on its tag or the end rule" {
    const edges = [_]CallEdge{
        // A call opens from outside, with tools on, under the cap.
        ce(&test_qwen_tools, .out, true, 0, 4, .call, .call_tag),
        ce(&test_inkling_tools, .out, true, 0, ink_call, .call, .call_tag),
        ce(&test_llama_tools, .out, true, 0, 11, .call, .call_tag),
        // At the cap, or with tools off, the call tag is markup.
        ce(&test_qwen_tools, .out, true, 2, 4, .out, .markup),
        ce(&test_llama_tools, .out, true, 1, 11, .out, .markup),
        ce(&test_qwen_tools, .out, false, 0, 4, .out, .markup),
        // Inside reasoning or a text block, a call tag is text of the block.
        ce(&test_qwen_tools, .reasoning, true, 0, 4, .reasoning, .reasoning),
        ce(&test_inkling_tools, .reasoning, true, 0, ink_call, .reasoning, .reasoning),
        ce(&test_inkling_tools, .text, true, 0, ink_call, .text, .content),
        // A call holds every id but its close, an open tag too.
        ce(&test_qwen_tools, .call, true, 0, 7, .call, .call),
        ce(&test_qwen_tools, .call, true, 0, test_open, .call, .call),
        ce(&test_qwen_tools, .call, true, 1, 4, .call, .call),
        // The call close and the block close close a call.
        ce(&test_qwen_tools, .call, true, 1, 5, .out, .call_tag),
        ce(&test_inkling_tools, .call, true, 0, ink_end, .out, .call_tag),
        ce(&test_llama_tools, .call, true, 0, 12, .out, .call_tag),
        // End-of-sequence closes a Llama call. In a family with a close tag, it stays content.
        ce(&test_llama_tools, .call, true, 0, test_eos, .out, .call_tag),
        ce(&test_qwen_tools, .call, true, 0, test_eos, .call, .content),
    };
    for (edges) |edge| {
        var turn: ReplyTurn = .{
            .region = edge.from,
            .think_on = true,
            .tools_on = edge.tools_on,
            .call_cap = edge.tags.calls_max,
            .k = edge.k,
        };
        try std.testing.expectEqual(edge.channel, turn.accept(edge.tags, edge.token, test_eos));
        try std.testing.expectEqual(edge.to, turn.region);
        const closed = edge.from == .call and edge.to == .out;
        try std.testing.expectEqual(edge.k + @intFromBool(closed), turn.k);
    }
}

/// Feed `ids` the way the scheduler does, from the turn start, and check each channel.
fn expectRun(
    tags: *const ReplyTags,
    eos_id: u32,
    open: bool,
    tools_on: bool,
    ids: []const u32,
    want: []const protocol.Channel,
) !ReplyTurn {
    std.debug.assert(ids.len == want.len);

    var turn = try ReplyTurn.beginTools(tags, open, null, .{ .on = tools_on });
    for (ids, want) |sampled, channel| {
        const token = turn.takeForced() orelse sampled;
        try std.testing.expectEqual(channel, turn.accept(tags, token, eos_id));
    }
    return turn;
}

test "the scan gives the channels of the call anchors of the model" {
    const vocab: u32 = 64;

    // The Qwen config of the model: a budget of 2, the close and one forced id, one call.
    const qwen_anchor_rules = [_]TagRule{
        .{ .id = 3, .action = .think_close },
        .{ .id = 2, .action = .think_open },
        .{ .id = 4, .action = .call_open },
        .{ .id = 5, .action = .call_close },
    };
    const qwen: ReplyTags = .{
        .rules = testRules(&qwen_anchor_rules),
        .rules_len = qwen_anchor_rules.len,
        .budget = 2,
        .force = .{ 3, 0, no_token, no_token },
        .force_len = 2,
        .calls_max = 1,
    };
    assertReplyTags(qwen, 7, vocab);
    // The budget forces the close, one call opens and closes, and a second call is markup.
    const turn = try expectRun(&qwen, 7, true, true, &.{ 8, 8, 8, 1, 4, 9, 5, 4, 9, 5, 7 }, &.{
        .reasoning, .reasoning, .close_tag, .content, .call_tag, .call,
        .call_tag,  .markup,    .content,   .markup,  .content,
    });
    try std.testing.expectEqual(@as(u8, 1), turn.k);
    // With tools off, the call tags are markup.
    _ = try expectRun(&qwen, 7, true, false, &.{ 8, 8, 8, 1, 4, 9, 5, 7 }, &.{
        .reasoning, .reasoning, .close_tag, .content, .markup, .content, .markup, .content,
    });
    // End-of-sequence inside a Qwen call stays content, and the call stays open.
    const open_call = try expectRun(&qwen, 7, false, true, &.{ 4, 9, 7 }, &.{
        .call_tag, .call, .content,
    });
    try std.testing.expectEqual(Region.call, open_call.region);

    // The Inkling config of the model: the header is markup, and the block close ends the call.
    const ink_anchor_rules = [_]TagRule{
        .{ .id = 10, .action = .block_close },
        .{ .id = 8, .action = .think_open },
        .{ .id = 4, .action = .text_open },
        .{ .id = 49, .action = .call_open },
        .{ .id = 1, .action = .header },
    };
    const ink: ReplyTags = .{
        .rules = testRules(&ink_anchor_rules),
        .rules_len = ink_anchor_rules.len,
        .think_opens = .model,
        .outside = .markup,
        .budget = 2,
        .force = .{ 10, 1, 4, no_token },
        .force_len = 3,
        .calls_max = limits.openai_max_tool_calls,
    };
    assertReplyTags(ink, 6, vocab);
    const ink_anchor_call = try expectRun(&ink, 6, true, true, &.{ 1, 49, 20, 21, 10, 6 }, &.{
        .markup, .call_tag, .call, .call, .call_tag, .content,
    });
    try std.testing.expectEqual(@as(u8, 1), ink_anchor_call.k);
    // A call tag inside a text block is text of the block.
    const ink_text_call = try expectRun(&ink, 6, true, true, &.{ 1, 4, 49, 20, 10, 6 }, &.{
        .markup, .markup, .content, .content, .markup, .content,
    });
    try std.testing.expectEqual(@as(u8, 0), ink_text_call.k);

    // The Llama config of the model: end-of-sequence closes the call.
    const llama_anchor_rules = [_]TagRule{
        .{ .id = 11, .action = .call_open },
        .{ .id = 12, .action = .call_close },
    };
    const llama: ReplyTags = .{
        .rules = testRules(&llama_anchor_rules),
        .rules_len = llama_anchor_rules.len,
        .calls_max = 1,
        .call_ends_at_eos = true,
    };
    assertReplyTags(llama, 0, vocab);
    const llama_call = try expectRun(&llama, 0, false, true, &.{ 3, 11, 5, 6, 0 }, &.{
        .content, .call_tag, .call, .call, .call_tag,
    });
    try std.testing.expectEqual(Region.out, llama_call.region);
    try std.testing.expectEqual(@as(u8, 1), llama_call.k);
}

test "beginTools refuses tools on a model with no call tags" {
    const no_cap = ReplyTurn.beginTools(&test_qwen, null, null, .{ .on = true });
    try std.testing.expectError(error.NoCallTags, no_cap);
    const cap_only: ReplyTags = blk: {
        var t = test_think;
        t.calls_max = 2;
        break :blk t;
    };
    const no_tags = ReplyTurn.beginTools(&cap_only, null, null, .{ .on = true });
    try std.testing.expectError(error.NoCallTags, no_tags);

    const on = try ReplyTurn.beginTools(&test_qwen_tools, true, null, .{ .on = true });
    try std.testing.expect(on.tools_on);
    try std.testing.expectEqual(test_qwen_tools.calls_max, on.call_cap);
    const off = try ReplyTurn.beginTools(&test_qwen_tools, true, null, .{});
    try std.testing.expect(!off.tools_on);

    // A request cap lowers the cap of the config, and never raises it.
    const one = try ReplyTurn.beginTools(&test_qwen_tools, true, null, .{
        .on = true,
        .calls_max = 1,
    });
    try std.testing.expectEqual(@as(u8, 1), one.call_cap);
    const wide = try ReplyTurn.beginTools(&test_qwen_tools, true, null, .{
        .on = true,
        .calls_max = std.math.maxInt(u8),
    });
    try std.testing.expectEqual(test_qwen_tools.calls_max, wide.call_cap);
}

test "tools off: a call that the model writes gives no call channel in any family" {
    // Each stream holds a call open tag, a body, and the close of the family.
    const Case = struct { tags: *const ReplyTags, ids: []const u32 };
    const cases = [_]Case{
        .{ .tags = &test_qwen_tools, .ids = &.{ test_close, 4, 7, 5, 3, test_eos } },
        .{ .tags = &test_inkling_tools, .ids = &.{ ink_header, ink_call, 3, ink_end, test_eos } },
        .{ .tags = &test_llama_tools, .ids = &.{ 11, 3, 12, 11, 3, test_eos } },
    };
    for (cases) |c| {
        var turn = try ReplyTurn.begin(c.tags, c.tags.hasThink(), null);
        try std.testing.expect(!turn.tools_on);
        for (c.ids) |sampled| {
            const token = turn.takeForced() orelse sampled;
            const channel = turn.accept(c.tags, token, test_eos);
            try std.testing.expect(channel != .call and channel != .call_tag);
            try std.testing.expect(turn.region != .call);
        }
        try std.testing.expectEqual(@as(u8, 0), turn.k);
    }
}
