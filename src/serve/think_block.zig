//! The think block of a turn: the think config of the server, and the think state of one turn.
//! The scheduler holds both by value and feeds each accepted token to `ThinkTurn.accept`.
//!
//! Think block. A turn can open inside a think block. Its first event is the echo: the `<think>` id
//! alone, which counts as no generated token and never enters the KV. A think budget forces ids:
//! at the budget, the close tag and its separator replace the sampled ones. A new turn starts a
//! new `ThinkTurn`. `done` counts the tokens inside the block.
//!
//! Invariant. A positive budget holds the count at or under the budget. The forced ids left are a
//! suffix of the forced ids of the config, so a turn holds at most `limits.think_force_ids_max`.
//! The close leads them, so the token after the budget is the close.
//!
//! Requests. `begin` reads request data, so it refuses a request that the config cannot serve
//! before any assert reads the request.

const std = @import("std");
const limits = @import("../core/limits.zig");
const protocol = @import("protocol.zig");

// -- constants --------------------------------------------------------------

/// The id that names no token. A think config without tags holds it.
pub const no_token: u32 = std.math.maxInt(u32);

// -- types ------------------------------------------------------------------

/// The think tags as ids. The scheduler sees ids only, so the launcher encodes
/// the tags and passes the ids here.
pub const Think = struct {
    /// A turn opens inside the block unless its request says otherwise.
    open_default: bool = false,
    /// `<think>`, echoed as the first event of an open turn.
    open_id: u32 = no_token,
    /// `</think>`, which closes the block.
    close_id: u32 = no_token,
    /// Think tokens before the forced close. Zero is unbounded.
    budget: u32 = 0,
    /// The ids forced at the budget: the close, then its separator.
    force: [limits.think_force_ids_max]u32 = @splat(no_token),
    force_len: u8 = 0,

    pub fn hasTags(self: *const Think) bool {
        return self.open_id != no_token and self.close_id != no_token;
    }

    /// The think mode that `hello_ack` reports.
    pub fn mode(self: *const Think) protocol.ThinkMode {
        if (!self.hasTags()) return .none;
        return if (self.open_default) .on else .off;
    }
};

/// The two refusals of a think request.
pub const ThinkError = error{
    /// The request opens the block or sets a budget, and the model has no think tags.
    NoThinkTags,
    /// The budget is positive, and the model has no forced close.
    NoForcedClose,
};

/// The think state of one turn: the open flag, the count inside the block, the budget, and the
/// forced ids left.
pub const ThinkTurn = struct {
    /// The turn is inside the think block.
    open: bool = false,
    /// Tokens accepted inside the block, the close excluded.
    n: u32 = 0,
    /// Think tokens before the forced close, from the request or the server.
    budget: u32 = 0,
    /// The forced ids still left are `forced[forced_head..forced_len]`.
    /// A turn loads the queue once, so it needs no wraparound.
    forced: [limits.think_force_ids_max]u32 = @splat(no_token),
    forced_len: u8 = 0,
    forced_head: u8 = 0,

    /// The think state of a new turn, or the refusal of its request. The switch resolves once, so
    /// the render of the turn and its think state read the same flag.
    pub fn begin(
        think: *const Think,
        open_request: ?bool,
        budget_request: ?u32,
    ) ThinkError!ThinkTurn {
        // The decode of a request bounds its budget.
        if (budget_request) |b| std.debug.assert(b <= limits.max_model_ctx);

        // A closed block is the only mode of a model with no tags, so that switch passes.
        const open = open_request orelse think.open_default;
        if ((open or budget_request != null) and !think.hasTags()) return error.NoThinkTags;

        const budget = budget_request orelse think.budget;
        std.debug.assert(budget <= limits.max_model_ctx);
        if (budget > 0 and think.force_len == 0) return error.NoForcedClose;

        const turn: ThinkTurn = .{ .open = open, .budget = budget };
        if (turn.open) std.debug.assert(think.hasTags());
        if (turn.budget > 0) {
            std.debug.assert(think.hasTags());
            std.debug.assert(think.force_len >= 1);
        }
        turn.assertInvariant();
        return turn;
    }

    /// The next forced id, or null when none is left.
    pub fn takeForced(self: *ThinkTurn) ?u32 {
        self.assertInvariant();
        if (self.forced_head == self.forced_len) return null;

        const id = self.forced[self.forced_head];
        self.forced_head += 1;
        std.debug.assert(id != no_token);
        self.assertInvariant();
        return id;
    }

    /// The think bookkeeping of one accepted token. The close id closes the block and counts
    /// nothing. Every other id counts, and a count at a positive budget queues the forced ids.
    pub fn accept(self: *ThinkTurn, think: *const Think, token: u32) void {
        self.assertInvariant();
        if (!self.open) return;

        if (token == think.close_id) {
            self.open = false;
            return;
        }

        self.n += 1;
        if (self.budget > 0 and self.n == self.budget) {
            std.debug.assert(think.force_len >= 1);
            std.debug.assert(self.forced_head == self.forced_len);

            @memcpy(self.forced[0..think.force_len], think.force[0..think.force_len]);
            self.forced_len = think.force_len;
            self.forced_head = 0;
        }

        self.assertInvariant();
    }

    fn assertInvariant(self: *const ThinkTurn) void {
        std.debug.assert(self.forced_head <= self.forced_len);
        std.debug.assert(self.forced_len <= limits.think_force_ids_max);
        if (self.budget > 0) std.debug.assert(self.n <= self.budget);
    }
};

// -- api --------------------------------------------------------------------

/// The channel of a token accepted while the block is `open`. The flag is
/// the one before the think bookkeeping, so a forced id follows the rule of
/// a sampled one.
pub fn tokenChannel(open: bool, token: u32, close_id: u32) protocol.Channel {
    if (!open) return .content;
    return if (token == close_id) .close_tag else .reasoning;
}

/// The think config the launcher builds. The forced ids start with the close for every server
/// budget, because a request can bring its own budget. A nonzero server budget needs forced ids.
/// No forced id and no close is the end-of-sequence id, so a forced id never ends a turn.
pub fn assertThinkConfig(t: Think, eos_id: u32, vocab_size: u32) void {
    std.debug.assert(t.force_len <= limits.think_force_ids_max);

    for (t.force[0..t.force_len]) |id| {
        std.debug.assert(id != eos_id);
        std.debug.assert(id < vocab_size);
    }

    if (t.close_id != no_token) {
        std.debug.assert(t.close_id != eos_id);
        std.debug.assert(t.close_id < vocab_size);
    }

    if (t.open_id != no_token) std.debug.assert(t.open_id < vocab_size);

    if (t.force_len >= 1) {
        std.debug.assert(t.hasTags());
        std.debug.assert(t.force[0] == t.close_id);
    }

    if (t.budget > 0) std.debug.assert(t.force_len >= 1);

    if (t.open_default) std.debug.assert(t.hasTags());
}

// -- tests ------------------------------------------------------------------

const prop = @import("../core/utils/prop.zig");

const test_eos: u32 = 0;
const test_open: u32 = 1;
const test_close: u32 = 2;
const test_vocab: u32 = 16;
const stream_max = 64;

/// The tags, a close with one separator, and no server budget.
const test_think: Think = .{
    .open_id = test_open,
    .close_id = test_close,
    .force = .{ test_close, 3, no_token, no_token },
    .force_len = 2,
};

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

/// Feed the stream the way the scheduler does: a forced id replaces the sampled one, and the
/// bookkeeping comes after. The count stays in a positive budget, and a turn at its budget takes
/// the forced ids in order, the close first.
fn checkStream(_: void, case: StreamCase) anyerror!void {
    var turn = try ThinkTurn.begin(&test_think, case.open, case.budget);
    // The index into the forced ids of the config of the next forced id, while a queue is left.
    var forced_next: ?u8 = null;

    for (case.sampled[0..case.len]) |sampled| {
        const at_budget = turn.open and turn.budget > 0 and turn.n == turn.budget;
        const token = turn.takeForced() orelse sampled;
        if (at_budget) {
            try std.testing.expectEqual(@as(?u8, null), forced_next);
            forced_next = 0;
        }
        if (forced_next) |i| {
            try std.testing.expectEqual(test_think.force[i], token);
            forced_next = if (i + 1 < test_think.force_len) i + 1 else null;
        }

        turn.accept(&test_think, token);
        if (at_budget) {
            try std.testing.expect(!turn.open);
        }
        if (turn.budget > 0) {
            try std.testing.expect(turn.n <= turn.budget);
        }

        // The forced ids left are a suffix of the forced ids of the config.
        const left = turn.forced[turn.forced_head..turn.forced_len];
        const force = test_think.force[0..test_think.force_len];
        try std.testing.expect(std.mem.endsWith(u32, force, left));
    }
}

test "property: the think count stays in its budget, and the budget forces the close ids" {
    const opts: prop.Options = .{ .site = 0x7468_696e_0001, .max_size = stream_max - 1 };
    try prop.forAll(opts, {}, StreamCase, genStream, checkStream);
}

test "begin admits or refuses each think request as its config allows" {
    const no_tags: Think = .{};
    const no_force: Think = .{ .open_id = test_open, .close_id = test_close };
    const server_budget: Think = blk: {
        var t = test_think;
        t.open_default = true;
        t.budget = 3;
        break :blk t;
    };
    const Case = struct {
        think: *const Think,
        open: ?bool,
        budget: ?u32,
        want: ThinkError!ThinkTurn,
    };
    const cases = [_]Case{
        .{ .think = &no_tags, .open = null, .budget = null, .want = .{} },
        .{ .think = &no_tags, .open = false, .budget = null, .want = .{} },
        .{ .think = &no_tags, .open = true, .budget = null, .want = error.NoThinkTags },
        .{ .think = &no_tags, .open = null, .budget = 0, .want = error.NoThinkTags },
        .{ .think = &no_force, .open = true, .budget = null, .want = .{ .open = true } },
        .{ .think = &no_force, .open = null, .budget = 0, .want = .{} },
        .{ .think = &no_force, .open = true, .budget = 5, .want = error.NoForcedClose },
        .{ .think = &test_think, .open = true, .budget = null, .want = .{ .open = true } },
        .{ .think = &server_budget, .open = null, .budget = null, .want = .{
            .open = true,
            .budget = 3,
        } },
        .{ .think = &server_budget, .open = false, .budget = null, .want = .{ .budget = 3 } },
        .{ .think = &server_budget, .open = null, .budget = 7, .want = .{
            .open = true,
            .budget = 7,
        } },
        .{ .think = &server_budget, .open = null, .budget = 0, .want = .{ .open = true } },
    };

    for (cases) |c| {
        const got = ThinkTurn.begin(c.think, c.open, c.budget);
        if (c.want) |want| {
            try std.testing.expectEqual(want, try got);
        } else |err| {
            try std.testing.expectError(err, got);
        }
    }
}
