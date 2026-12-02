//! The stop matcher of the OpenAI frontend. The HTTP shell feeds it each content piece of a turn.
//!
//! Stop. `StopMatcher` cuts the reply text before the first stop string. It holds back the longest
//! tail that can still start a stop string, at most `limits.openai_max_stop_bytes - 1` bytes, so no
//! emitted byte belongs to a later match.
//!
//! Bound. `feed` takes at most `limits.max_token_text_bytes`, so the buffer never overflows.

const std = @import("std");
const Allocator = std.mem.Allocator;
const limits = @import("../../core/limits.zig");

// -- types ------------------------------------------------------------------

/// Cuts the content text of one turn before the first stop string. Feed each content piece in
/// order, and emit what `feed` returns. At the natural end of the turn, emit what `finish`
/// returns. The returned text borrows the matcher until the next call.
pub const StopMatcher = struct {
    const hold_max = limits.openai_max_stop_bytes - 1;

    stops: []const []const u8,
    /// `buf[start..len]` holds the bytes held back, and `buf[0..start]` the text of the last call.
    buf: [hold_max + limits.max_token_text_bytes]u8 = undefined,
    start: usize = 0,
    len: usize = 0,
    done: bool = false,

    pub const Out = struct {
        text: []const u8,
        /// The text ends just before a stop string, so the turn must stop.
        stopped: bool,
    };

    pub fn init(stops: []const []const u8) StopMatcher {
        std.debug.assert(stops.len <= limits.openai_max_stops);
        for (stops) |stop| {
            std.debug.assert(stop.len >= 1 and stop.len <= limits.openai_max_stop_bytes);
        }

        return .{ .stops = stops };
    }

    pub fn feed(self: *StopMatcher, piece: []const u8) Out {
        std.debug.assert(!self.done);
        std.debug.assert(piece.len <= limits.max_token_text_bytes);

        // Move the held bytes to the front, and append the piece.
        const held = self.len - self.start;
        std.debug.assert(held <= hold_max);
        std.mem.copyForwards(u8, self.buf[0..held], self.buf[self.start..self.len]);
        @memcpy(self.buf[held..][0..piece.len], piece);
        self.len = held + piece.len;
        const text = self.buf[0..self.len];

        // The earliest start of any stop string wins.
        var cut: ?usize = null;
        for (self.stops) |stop| {
            const at = std.mem.find(u8, text, stop) orelse continue;
            if (cut == null or at < cut.?) {
                cut = at;
            }
        }

        if (cut) |at| {
            self.done = true;
            self.start = 0;
            self.len = 0;
            return .{ .text = text[0..at], .stopped = true };
        }

        // Hold back the longest tail that is a proper prefix of a stop string.
        var keep: usize = 0;
        for (self.stops) |stop| {
            var k = @min(stop.len - 1, text.len);
            while (k > keep) : (k -= 1) {
                if (std.mem.endsWith(u8, text, stop[0..k])) {
                    keep = k;
                    break;
                }
            }
        }

        std.debug.assert(keep <= hold_max);
        self.start = text.len - keep;
        return .{ .text = text[0..self.start], .stopped = false };
    }

    /// The held bytes at the natural end of the turn. No stop string can complete them.
    pub fn finish(self: *StopMatcher) []const u8 {
        std.debug.assert(!self.done);
        self.done = true;
        return self.buf[self.start..self.len];
    }
};

// -- tests ------------------------------------------------------------------

/// Feed `pieces` and return the emitted text, whether a stop cut it, and the held bytes that a
/// natural end flushes.
const MatchRun = struct { text: []const u8, stopped: bool };

fn runMatcher(arena: Allocator, stops: []const []const u8, pieces: []const []const u8) !MatchRun {
    var m: StopMatcher = .init(stops);
    var out: std.ArrayList(u8) = .empty;
    for (pieces) |piece| {
        const o = m.feed(piece);
        try out.appendSlice(arena, o.text);
        if (o.stopped) return .{ .text = out.items, .stopped = true };
    }

    try out.appendSlice(arena, m.finish());
    return .{ .text = out.items, .stopped = false };
}

test "StopMatcher: the reply ends just before the first stop string, in every split" {
    const Case = struct {
        stops: []const []const u8,
        pieces: []const []const u8,
        text: []const u8,
        stopped: bool,
    };
    const cases = [_]Case{
        // Inside one piece, across two, and across three.
        .{ .stops = &.{"END"}, .pieces = &.{"abcENDxyz"}, .text = "abc", .stopped = true },
        .{ .stops = &.{"END"}, .pieces = &.{ "abcE", "NDxyz" }, .text = "abc", .stopped = true },
        .{ .stops = &.{"END"}, .pieces = &.{ "abE", "N", "Dx" }, .text = "ab", .stopped = true },
        // Overlapping candidates: the first "aab" fails, the second one matches.
        .{ .stops = &.{"aab"}, .pieces = &.{ "xa", "a", "aab" }, .text = "xaa", .stopped = true },
        // Two stop strings: the earlier position wins, whatever the list order.
        .{ .stops = &.{ "yz", "bc" }, .pieces = &.{"abcxyz"}, .text = "a", .stopped = true },
        // A stop string that is a prefix of another one.
        .{ .stops = &.{ "abc", "ab" }, .pieces = &.{ "xa", "bc" }, .text = "x", .stopped = true },
        // A two-byte code point split at the boundary, inside a stop string.
        .{
            .stops = &.{"\u{e9}t"},
            .pieces = &.{ "caf\xc3", "\xa9t!" },
            .text = "caf",
            .stopped = true,
        },
        // A held prefix that never completes flushes at the end.
        .{ .stops = &.{"END"}, .pieces = &.{ "abcE", "N" }, .text = "abcEN", .stopped = false },
        .{ .stops = &.{"END"}, .pieces = &.{ "abcE", "Nx" }, .text = "abcENx", .stopped = false },
        // No stop string passes every byte at once.
        .{ .stops = &.{}, .pieces = &.{ "ab", "c" }, .text = "abc", .stopped = false },
    };
    for (cases, 0..) |c, i| {
        errdefer std.debug.print("StopMatcher case {d}\n", .{i});

        var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena_state.deinit();

        const got = try runMatcher(arena_state.allocator(), c.stops, c.pieces);
        try std.testing.expectEqualStrings(c.text, got.text);
        try std.testing.expectEqual(c.stopped, got.stopped);
    }
}

test "StopMatcher: a held tail stays below the longest stop string" {
    var m: StopMatcher = .init(&.{"abcd"});
    // Every byte can start the stop string, so each call holds the longest matching tail.
    try std.testing.expectEqualStrings("", m.feed("a").text);
    try std.testing.expectEqualStrings("", m.feed("b").text);
    try std.testing.expectEqualStrings("", m.feed("c").text);
    // "abca" holds no stop string, and only its last "a" can still start one.
    try std.testing.expectEqualStrings("abc", m.feed("a").text);
    try std.testing.expectEqualStrings("a", m.finish());
}
