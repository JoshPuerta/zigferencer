//! The reply fold of the OpenAI frontend. The HTTP shell feeds it the channel and the text of each
//! token event of a turn, and the fold gives the reply field of the text. At the end it gives the
//! finish reason of the reply.
//!
//! Channels. The reply scan of the scheduler classifies every token, so the fold reads no token id.
//! A reasoning token goes to the reasoning fields, and a content token goes to `content`. A tag
//! and markup belong to no reply field, so the fold drops their text.
//!
//! Trim. A template writes newlines between a think close and the reply, so the fold drops the
//! newlines that lead the content after each close.
//!
//! Tools. A turn with tools off gets no call channel from the scan, and this fold serves only such
//! turns. A fold for tools adds a variant of `Out` for a parsed call, and the finish rule of
//! `finishReason` then reads the calls of the turn.
//!
//! Invariant. Only a close sets `trim`, and only a content piece with a byte other than a newline
//! clears it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const protocol = @import("../protocol.zig");
const prop = @import("../../core/utils/prop.zig");

// -- types ------------------------------------------------------------------

/// One output of the fold: the text of a reply field.
pub const Out = union(enum) {
    reasoning: []const u8,
    content: []const u8,
};

/// The reply field of an output.
pub const Field = std.meta.Tag(Out);

pub const Options = struct {
    /// The request asks for no reasoning text. The turn still reasons, and the usage counts it.
    exclude_reasoning: bool = false,
};

/// The fold of the token events of one turn into the reply fields.
pub const ReplyFold = struct {
    exclude_reasoning: bool,
    /// A close sets it. The first content piece with a byte other than a newline clears it.
    trim: bool = false,

    pub fn init(options: Options) ReplyFold {
        return .{ .exclude_reasoning = options.exclude_reasoning };
    }

    /// The output of one token event, or null when the event adds no text to the reply.
    pub fn feed(self: *ReplyFold, channel: protocol.Channel, text: []const u8) ?Out {
        switch (channel) {
            .reasoning => {
                if (self.exclude_reasoning) return null;
                return .{ .reasoning = text };
            },
            .content => {
                if (!self.trim) return .{ .content = text };

                const reply = std.mem.trimStart(u8, text, "\n");
                if (reply.len == 0) return null;

                self.trim = false;
                return .{ .content = reply };
            },
            .close_tag => {
                self.trim = true;
                return null;
            },
            .open_tag, .markup => return null,
            // The scan opens a call only when the request turns tools on.
            .call_tag, .call => unreachable,
        }
    }

    /// The OpenAI finish reason of a turn that the scheduler ended with `reason`. A stop string
    /// that matched cancels the turn, and the reply ends as at a stop.
    pub fn finishReason(
        self: *const ReplyFold,
        reason: protocol.FinishReason,
        stopped: bool,
    ) []const u8 {
        // The turn has no call, so the state of the fold does not change the reason.
        _ = self;
        if (stopped) return "stop";

        return switch (reason) {
            .eos, .cancelled => "stop",
            .max_tokens, .context_full => "length",
        };
    }
};

// -- tests ------------------------------------------------------------------

const TestEvent = struct { channel: protocol.Channel, text: []const u8 };

const TestReply = struct { reasoning: []const u8, content: []const u8 };

fn foldAll(arena: Allocator, options: Options, events: []const TestEvent) !TestReply {
    var fold: ReplyFold = .init(options);
    var reasoning: std.ArrayList(u8) = .empty;
    var content: std.ArrayList(u8) = .empty;
    for (events) |ev| {
        switch (fold.feed(ev.channel, ev.text) orelse continue) {
            .reasoning => |t| try reasoning.appendSlice(arena, t),
            .content => |t| try content.appendSlice(arena, t),
        }
    }

    return .{ .reasoning = reasoning.items, .content = content.items };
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
    const fold: ReplyFold = .init(.{});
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
