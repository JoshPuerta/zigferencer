//! The codec fake of the serve tests. `serve/server.zig` and `serve/scheduler_test.zig` drive a
//! scheduler over it, and the canned-logits runner of `runtime/testing/test_fakes.zig` gives the
//! token chain. Test code imports this file.
//!
//! Fake codec. A byte encodes to `byte % vocab`, and the piece of id i is the digit '0' + i. A test
//! that reads the turn kinds or the think switch sets a log, and the default leaves both off.

const std = @import("std");
const Allocator = std.mem.Allocator;
const chat = @import("../core/chat.zig");
const event = @import("event.zig");
const scheduler = @import("scheduler.zig");
const test_vocab = @import("../runtime/testing/test_fakes.zig").vocab;
const kindOfOrder = scheduler.kindOfOrder;

// -- types ------------------------------------------------------------------

pub const FakeCodec = struct {
    piece_table: [test_vocab][1]u8,
    /// The turn kinds that the scheduler asked for, in order, when a test reads them.
    kinds: ?*KindLog = null,
    /// The think switch of each render, in order, when a test reads it.
    opens: ?*OpenLog = null,

    pub const OpenLog = struct {
        seen: [16]bool = undefined,
        n: usize = 0,

        fn add(self: *OpenLog, open: bool) void {
            std.debug.assert(self.n < self.seen.len);

            self.seen[self.n] = open;
            self.n += 1;
        }
    };

    pub const KindLog = struct {
        seen: [16]event.TurnKind = undefined,
        n: usize = 0,

        fn add(self: *KindLog, turn: event.TurnKind) void {
            std.debug.assert(self.n < self.seen.len);

            self.seen[self.n] = turn;
            self.n += 1;
        }
    };

    pub fn initFake() FakeCodec {
        var t: [test_vocab][1]u8 = undefined;
        for (&t, 0..) |*p, i| {
            p[0] = @intCast('0' + i);
        }

        return .{ .piece_table = t };
    }

    pub fn turnTokens(
        self: *const FakeCodec,
        gpa: Allocator,
        turn: event.TurnKind,
        text: []const u8,
        plain: []const chat.PlainRange,
        open: bool,
    ) ![]u32 {
        _ = plain;
        if (self.kinds) |k| {
            k.add(turn);
        }

        if (self.opens) |o| {
            o.add(open);
        }

        const ids = try gpa.alloc(u32, text.len);
        for (text, 0..) |b, i| {
            ids[i] = @intCast(b % test_vocab);
        }

        return ids;
    }

    /// The pair renders as the user bytes then the reply bytes. A reply
    /// written as the pieces of its ids therefore re-encodes to those ids.
    pub fn pairTokens(
        self: *const FakeCodec,
        gpa: Allocator,
        order: chat.PairOrder,
        user: []const u8,
        assistant: []const u8,
    ) ![]u32 {
        if (self.kinds) |k| {
            k.add(kindOfOrder(order));
        }

        const ids = try gpa.alloc(u32, user.len + assistant.len);
        for (user, 0..) |b, i| {
            ids[i] = @intCast(b % test_vocab);
        }

        for (assistant, 0..) |b, i| {
            ids[user.len + i] = @intCast(b % test_vocab);
        }

        return ids;
    }

    pub fn piece(self: *const FakeCodec, id: u32) []const u8 {
        return &self.piece_table[id];
    }
};
