//! The reasoning split of the OpenAI frontend. The HTTP shell feeds it each token event of a turn.
//!
//! Reasoning split. `ReasoningSplit` routes the token events of one turn to `reasoning_content`
//! and `content`. Each think tag is one token, so a two-state machine over the token ids splits
//! the stream, and a tag never straddles two events. It drops the tags and the newlines that lead
//! the reply after a close. A close outside the block is plain reply text, so a turn that opens
//! closed and never sees `<think>` keeps every byte as content.
//!
//! Invariant. `trim` holds only in the `content` field, so a newline drop follows a close only.

const std = @import("std");
const Allocator = std.mem.Allocator;
const chat = @import("../../core/chat.zig");
const prop = @import("../../core/utils/prop.zig");

// -- types ------------------------------------------------------------------

/// The reply field that a piece of token text goes to.
pub const Field = enum { reasoning, content };

pub const Routed = struct { field: Field, text: []const u8 };

/// Routes the token events of one turn to `reasoning_content` and `content`.
pub const ReasoningSplit = struct {
    tags: ?chat.ThinkIds,
    field: Field,
    /// A close sets it. The first piece with a byte other than a newline clears it.
    trim: bool = false,

    /// `open` is true when the turn opens inside the think block. Only a
    /// model with think tags can open one.
    pub fn init(tags: ?chat.ThinkIds, open: bool) ReasoningSplit {
        if (open) std.debug.assert(tags != null);
        if (tags) |t| std.debug.assert(t.open != t.close);
        return .{ .tags = tags, .field = if (open) .reasoning else .content };
    }

    /// The field and the text of one token event. Null drops the event: a
    /// tag, or a piece of newlines alone right after a close.
    pub fn route(self: *ReasoningSplit, id: u32, text: []const u8) ?Routed {
        if (self.trim) std.debug.assert(self.field == .content);

        const tags = self.tags orelse return .{ .field = .content, .text = text };
        if (id == tags.open) {
            self.field = .reasoning;
            self.trim = false;
            return null;
        }

        if (id == tags.close and self.field == .reasoning) {
            self.field = .content;
            self.trim = true;
            return null;
        }

        if (!self.trim) return .{ .field = self.field, .text = text };

        const reply = std.mem.trimStart(u8, text, "\n");
        if (reply.len == 0) return null;

        self.trim = false;
        return .{ .field = .content, .text = reply };
    }
};

// -- tests ------------------------------------------------------------------

const test_tags: chat.ThinkIds = .{ .open = 1, .close = 2 };

const TestEvent = struct { id: u32, text: []const u8 };

const TestSplit = struct { reasoning: []const u8, content: []const u8 };

fn splitAll(
    arena: Allocator,
    tags: ?chat.ThinkIds,
    open: bool,
    events: []const TestEvent,
) !TestSplit {
    var split: ReasoningSplit = .init(tags, open);
    var reasoning: std.ArrayList(u8) = .empty;
    var content: std.ArrayList(u8) = .empty;
    for (events) |ev| {
        const routed = split.route(ev.id, ev.text) orelse continue;
        switch (routed.field) {
            .reasoning => try reasoning.appendSlice(arena, routed.text),
            .content => try content.appendSlice(arena, routed.text),
        }
    }

    return .{ .reasoning = reasoning.items, .content = content.items };
}

test "ReasoningSplit: a turn that opens in the block splits at the natural close" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const events = [_]TestEvent{
        .{ .id = 1, .text = "<think>" },
        .{ .id = 10, .text = "Let me" },
        .{ .id = 11, .text = " think.\n" },
        .{ .id = 2, .text = "</think>" },
        .{ .id = 12, .text = "\n\n" },
        .{ .id = 13, .text = "Answer." },
        .{ .id = 14, .text = "\n" },
    };
    const got = try splitAll(arena_state.allocator(), test_tags, true, &events);
    try std.testing.expectEqualStrings("Let me think.\n", got.reasoning);
    try std.testing.expectEqualStrings("Answer.\n", got.content);
}

test "ReasoningSplit: a turn that opens closed keeps every piece as content" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    // A close outside the block is reply text, and no newline drops after it.
    const events = [_]TestEvent{
        .{ .id = 10, .text = "Hi" },
        .{ .id = 2, .text = "</think>" },
        .{ .id = 12, .text = "\n\n" },
        .{ .id = 11, .text = " there" },
    };
    const got = try splitAll(arena_state.allocator(), test_tags, false, &events);
    try std.testing.expectEqualStrings("", got.reasoning);
    try std.testing.expectEqualStrings("Hi</think>\n\n there", got.content);
}

test "ReasoningSplit: a block with no close before the finish is all reasoning" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const events = [_]TestEvent{
        .{ .id = 1, .text = "<think>" },
        .{ .id = 10, .text = "a" },
        .{ .id = 12, .text = "\n\n" },
        .{ .id = 11, .text = "b" },
    };
    const got = try splitAll(arena_state.allocator(), test_tags, true, &events);
    try std.testing.expectEqualStrings("a\n\nb", got.reasoning);
    try std.testing.expectEqualStrings("", got.content);
}

test "ReasoningSplit: the newlines after the close drop across events" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const spread = [_]TestEvent{
        .{ .id = 1, .text = "<think>" },
        .{ .id = 10, .text = "r" },
        .{ .id = 2, .text = "</think>" },
        .{ .id = 12, .text = "\n" },
        .{ .id = 13, .text = "\n\n" },
        .{ .id = 14, .text = "\n\nA\n" },
        .{ .id = 15, .text = "\n" },
    };
    const got = try splitAll(arena, test_tags, true, &spread);
    try std.testing.expectEqualStrings("r", got.reasoning);
    try std.testing.expectEqualStrings("A\n\n", got.content);

    // A close right after the echo leaves the reasoning empty.
    const immediate = [_]TestEvent{
        .{ .id = 1, .text = "<think>" },
        .{ .id = 2, .text = "</think>" },
        .{ .id = 14, .text = "A" },
    };
    const empty = try splitAll(arena, test_tags, true, &immediate);
    try std.testing.expectEqualStrings("", empty.reasoning);
    try std.testing.expectEqualStrings("A", empty.content);
}

test "ReasoningSplit: a model with no think tags passes every piece through" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const events = [_]TestEvent{
        .{ .id = 1, .text = "<think>" },
        .{ .id = 10, .text = "a" },
        .{ .id = 2, .text = "</think>" },
        .{ .id = 12, .text = "\n\n" },
    };
    const got = try splitAll(arena_state.allocator(), null, false, &events);
    try std.testing.expectEqualStrings("", got.reasoning);
    try std.testing.expectEqualStrings("<think>a</think>\n\n", got.content);
}

fn checkReasoningSplit(_: void, seed: u64) anyerror!void {
    const pieces = [_][]const u8{ "a", "b c", " ", "\n", "\n\n", "\nd", "e\n", "", "\xc3\xa9" };
    const run_max = 12;
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const arena = arena_state.allocator();

    // Build the shapes the scheduler emits: an open turn echoes the tag and can close.
    const open = r.boolean();
    const closes = open and r.boolean();
    var events: std.ArrayList(TestEvent) = .empty;
    var untagged: std.ArrayList(u8) = .empty;
    var want_reasoning: std.ArrayList(u8) = .empty;
    var tail: std.ArrayList(u8) = .empty;
    if (open) {
        try events.append(arena, .{ .id = test_tags.open, .text = "<think>" });
        for (0..r.uintLessThan(usize, run_max + 1)) |_| {
            const k = r.uintLessThan(usize, pieces.len);
            try events.append(arena, .{ .id = 10 + @as(u32, @intCast(k)), .text = pieces[k] });
            try want_reasoning.appendSlice(arena, pieces[k]);
            try untagged.appendSlice(arena, pieces[k]);
        }
    }

    if (closes) {
        try events.append(arena, .{ .id = test_tags.close, .text = "</think>" });
    }

    if (!open or closes) {
        for (0..r.uintLessThan(usize, run_max + 1)) |_| {
            const k = r.uintLessThan(usize, pieces.len);
            try events.append(arena, .{ .id = 10 + @as(u32, @intCast(k)), .text = pieces[k] });
            try tail.appendSlice(arena, pieces[k]);
            try untagged.appendSlice(arena, pieces[k]);
        }
    }

    // Check the split against the model.
    const want_content = if (closes) std.mem.trimStart(u8, tail.items, "\n") else tail.items;
    const dropped = tail.items.len - want_content.len;

    const got = try splitAll(arena, test_tags, open, events.items);
    try std.testing.expectEqualStrings(want_reasoning.items, got.reasoning);
    try std.testing.expectEqualStrings(want_content, got.content);
    const at = got.reasoning.len;
    for (untagged.items[at..][0..dropped]) |b| {
        try std.testing.expectEqual(@as(u8, '\n'), b);
    }

    const joined = try std.mem.concat(arena, u8, &.{ got.reasoning, got.content });
    const kept = try std.mem.concat(
        arena,
        u8,
        &.{ untagged.items[0..at], untagged.items[at + dropped ..] },
    );
    try std.testing.expectEqualStrings(kept, joined);
}

test "ReasoningSplit property: the two fields equal the stream minus tags and dropped newlines" {
    try prop.forAll(
        .{ .site = 0x5E1D_7A65, .cases = 2000 },
        {},
        u64,
        prop.genSeed(void),
        checkReasoningSplit,
    );
}
