//! The reply scan of a turn: the tag rules of the server, and the scan state of one turn. The
//! scheduler holds both by value and feeds each accepted token to `ReplyTurn.accept`, which gives
//! the channel of the token.
//!
//! Regions. A turn is outside every block (`out`), inside a reasoning block, or inside a text
//! block. A tag id moves the region by its action in the rules. Outside every block, a tag that
//! opens nothing is markup: structure that belongs to no reply field.
//!
//! Think block. A prompt form opens the block in the render, so an open turn starts inside it, and
//! its first event is the echo: the open id alone, which counts as no generated token and never
//! enters the KV. A model form starts outside, and the model opens each block with its open id.
//! A think budget forces ids: at the budget, the close and the text after it replace the sampled
//! ones. A model form that opens a block past the budget, or with the switch off, gets the forced
//! ids at once, so the block holds no token.
//!
//! Invariant. A positive budget holds the count at or under the budget. The forced ids left are a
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

pub const Region = enum { out, reasoning, text };

/// The scan state of one turn: the region, the count inside reasoning blocks, the budget, and the
/// forced ids left.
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

    /// The scan state of a new turn, or the refusal of its request. The switch resolves once, so
    /// the render of the turn and its scan state read the same flag.
    pub fn begin(
        tags: *const ReplyTags,
        open_request: ?bool,
        budget_request: ?u32,
    ) ScanError!ReplyTurn {
        // The decode of a request bounds its budget.
        if (budget_request) |b| std.debug.assert(b <= limits.max_model_ctx);

        // A closed block is the only mode of a model with no tags, so that switch passes.
        const open = open_request orelse tags.open_default;
        if ((open or budget_request != null) and !tags.hasThink()) return error.NoThinkTags;

        const budget = budget_request orelse tags.budget;
        std.debug.assert(budget <= limits.max_model_ctx);
        if (budget > 0 and tags.force_len == 0) return error.NoForcedClose;

        const prompt_form = tags.think_opens == .prompt;
        const turn: ReplyTurn = .{
            .region = if (open and prompt_form) .reasoning else .out,
            .think_on = open,
            .closed = !open and !prompt_form,
            .budget = budget,
        };
        if (turn.think_on) std.debug.assert(tags.hasThink());
        if (turn.closed) std.debug.assert(tags.force_len >= 1);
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
    /// end-of-sequence id does, and a count at a positive budget queues the forced ids.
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
                    // A stray tag, a header, or a call tag with tools off opens nothing.
                    .think_close, .call_open, .call_close, .block_close, .header => {},
                }

                return .markup;
            },
        }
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

/// The channel rule of the think block before the scan: inside the block, the close is the close
/// tag and every other id is reasoning, and outside it every id is content.
fn turnChannel(open: bool, token: u32, close_id: u32) protocol.Channel {
    if (!open) return .content;
    return if (token == close_id) .close_tag else .reasoning;
}

/// The channel that the version 3 wire carries.
fn wireV3(c: protocol.Channel) protocol.Channel {
    return protocol.wireChannelV3(c);
}

test "assertReplyTags holds for every test config" {
    for ([_]ReplyTags{ .{}, test_think, test_qwen, test_inkling, test_llama }) |t| {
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
