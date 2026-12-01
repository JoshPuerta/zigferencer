//! The two id sets of each entry of the session table. The presence set holds the ids accepted
//! since the turn began. The context set holds every id fed to the session since it opened.
//!
//! Layout. Each set of an entry is `words` words at `at * words`, one bit per vocab id. An entry
//! keeps its sets across a reset of its table entry, because the sets live outside it.
//!
//! Memory. The words are arena memory, and no function reallocates them, because the session pool
//! keeps slices of them inside the sampler params of each session.
//!
//! Invariant. The five writes keep every id of a presence set in the context set of its entry.

const std = @import("std");
const Allocator = std.mem.Allocator;
const sampler = @import("../runtime/sampler.zig");

// -- types ------------------------------------------------------------------

const SessionIdSets = @This();

// -- state ------------------------------------------------------------------

/// The presence sets of every entry, in entry order.
presence: []u64,
/// The context sets of every entry, in entry order.
context: []u64,
words: usize,
vocab_size: u32,
entries: u16,

// -- api --------------------------------------------------------------------

/// Both sets of `entries` entries over `vocab_size` ids, all clear.
pub fn init(arena: Allocator, entries: u16, vocab_size: u32) Allocator.Error!SessionIdSets {
    std.debug.assert(entries >= 1);

    const words = sampler.setWords(vocab_size);
    const presence = try arena.alloc(u64, words * entries);
    @memset(presence, 0);
    const context = try arena.alloc(u64, words * entries);
    @memset(context, 0);

    const sets: SessionIdSets = .{
        .presence = presence,
        .context = context,
        .words = words,
        .vocab_size = vocab_size,
        .entries = entries,
    };
    sets.assertShape();
    return sets;
}

pub fn presenceOf(self: *const SessionIdSets, at: usize) []u64 {
    return self.setAt(self.presence, at);
}

pub fn contextOf(self: *const SessionIdSets, at: usize) []u64 {
    return self.setAt(self.context, at);
}

/// Clear both sets of entry `at` for a new session.
pub fn clearBoth(self: *SessionIdSets, at: usize) void {
    @memset(self.presenceOf(at), 0);
    @memset(self.contextOf(at), 0);
}

/// Clear the presence set of entry `at` for a new turn.
pub fn clearPresence(self: *SessionIdSets, at: usize) void {
    @memset(self.presenceOf(at), 0);
}

/// Give entry `to` the context of entry `from` and an empty presence set, for a clone.
pub fn copyContext(self: *SessionIdSets, to: usize, from: usize) void {
    std.debug.assert(to != from);

    @memset(self.presenceOf(to), 0);
    @memcpy(self.contextOf(to), self.contextOf(from));
}

/// Mark ids that enter the KV of entry `at` in its context set.
pub fn markFed(self: *SessionIdSets, at: usize, ids: []const u32) void {
    sampler.markIds(self.contextOf(at), self.vocab_size, ids);
}

/// Mark an accepted id in both sets of entry `at`. The id enters the KV at the next step.
pub fn markAccepted(self: *SessionIdSets, at: usize, id: u32) void {
    sampler.markId(self.presenceOf(at), self.vocab_size, id);
    sampler.markId(self.contextOf(at), self.vocab_size, id);
}

/// The host bytes of both sets of one entry over `vocab_size` ids. The boot RAM line sizes them.
pub fn bytesPerEntry(vocab_size: u32) u64 {
    return 2 * @as(u64, sampler.setWords(vocab_size)) * @sizeOf(u64);
}

// -- helpers ----------------------------------------------------------------

fn setAt(self: *const SessionIdSets, sets: []u64, at: usize) []u64 {
    std.debug.assert(at < self.entries);
    self.assertShape();

    return sets[at * self.words ..][0..self.words];
}

fn assertShape(self: *const SessionIdSets) void {
    std.debug.assert(self.words == sampler.setWords(self.vocab_size));
    std.debug.assert(self.presence.len == @as(usize, self.entries) * self.words);
    std.debug.assert(self.context.len == @as(usize, self.entries) * self.words);
}

// -- tests ------------------------------------------------------------------

const prop = @import("../core/utils/prop.zig");

const test_entries: u16 = 3;
/// Two full words and a partial third, so a mark can land in any word of a set.
const test_vocab: u32 = 150;
const writes_max = 64;

const Write = struct { kind: u8, at: usize, from: usize, id: u32, id2: u32 };

/// A sequence of writes whose length follows the case size.
const WriteCase = struct { writes: [writes_max]Write, len: u32 };

fn genWrites(_: void, random: std.Random, size: u32) WriteCase {
    std.debug.assert(size <= writes_max);

    var case: WriteCase = .{ .writes = undefined, .len = size + 1 };
    for (case.writes[0..case.len]) |*w| {
        const at = random.uintLessThan(usize, test_entries);
        w.* = .{
            .kind = random.uintLessThan(u8, 5),
            .at = at,
            .from = (at + 1 + random.uintLessThan(usize, test_entries - 1)) % test_entries,
            .id = random.uintLessThan(u32, test_vocab),
            .id2 = random.uintLessThan(u32, test_vocab),
        };
    }
    return case;
}

fn apply(sets: *SessionIdSets, w: Write) void {
    switch (w.kind) {
        0 => sets.clearBoth(w.at),
        1 => sets.clearPresence(w.at),
        2 => sets.copyContext(w.at, w.from),
        3 => sets.markFed(w.at, &.{ w.id, w.id2 }),
        else => sets.markAccepted(w.at, w.id),
    }
}

fn checkPresenceInContext(_: void, case: WriteCase) anyerror!void {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    var sets = try init(arena_state.allocator(), test_entries, test_vocab);

    for (case.writes[0..case.len]) |w| {
        apply(&sets, w);
        var at: usize = 0;
        while (at < test_entries) : (at += 1) {
            for (sets.presenceOf(at), sets.contextOf(at)) |p, c| {
                try std.testing.expectEqual(@as(u64, 0), p & ~c);
            }
        }
    }
}

fn checkOtherEntries(_: void, case: WriteCase) anyerror!void {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var sets = try init(arena, test_entries, test_vocab);
    const before_presence = try arena.alloc(u64, sets.presence.len);
    const before_context = try arena.alloc(u64, sets.context.len);

    for (case.writes[0..case.len]) |w| {
        @memcpy(before_presence, sets.presence);
        @memcpy(before_context, sets.context);
        apply(&sets, w);

        var other: usize = 0;
        while (other < test_entries) : (other += 1) {
            if (other == w.at) continue;
            const lo = other * sets.words;
            const hi = lo + sets.words;
            try std.testing.expectEqualSlices(u64, before_presence[lo..hi], sets.presence[lo..hi]);
            try std.testing.expectEqualSlices(u64, before_context[lo..hi], sets.context[lo..hi]);
        }
    }
}

test "property: every id of a presence set stays in the context set of its entry" {
    const opts: prop.Options = .{ .site = 0x1d5e_7001, .max_size = writes_max - 1 };
    try prop.forAll(opts, {}, WriteCase, genWrites, checkPresenceInContext);
}

test "property: a write at one entry changes no word of another entry" {
    const opts: prop.Options = .{ .site = 0x1d5e_7002, .max_size = writes_max - 1 };
    try prop.forAll(opts, {}, WriteCase, genWrites, checkOtherEntries);
}

test "bytesPerEntry is the byte length of both sets of one entry" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    for ([_]u32{ 1, 64, 65, test_vocab, 1_000 }) |vocab| {
        const sets = try init(arena_state.allocator(), 2, vocab);
        const bytes = std.mem.sliceAsBytes(sets.presenceOf(1)).len +
            std.mem.sliceAsBytes(sets.contextOf(1)).len;
        try std.testing.expectEqual(@as(u64, bytes), bytesPerEntry(vocab));
    }
}
