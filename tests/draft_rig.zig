//! The draft source and the stream helpers of the Qwen draft round tests. Not a test.
//!
//! Two tests share this file: the CPU test and the fused GPU test. Each one runs the draft loop of
//! `generate.decode` against the plain loop and compares the streams. The type of the runner, the
//! size of the token buffer, and the storage of the draft logits are the only parameters.
//!
//! Comptime. `Tokens` takes the size of its buffer. `DraftSource` takes the type of the runner
//! that it wraps. Each test file fixes both once, at the top of the file.

const std = @import("std");
const zigferencer = @import("zigferencer");

const StepRow = zigferencer.step_row.StepRow;

// -- types ------------------------------------------------------------------

/// The token ids that a decode emits, in order. The buffer holds `max` ids.
pub fn Tokens(comptime max: usize) type {
    return struct {
        ids: [tokens_max]u32 = undefined,
        len: usize = 0,

        const Self = @This();

        pub const tokens_max = max;

        pub fn onToken(self: *Self, id: u32) !void {
            self.ids[self.len] = id;
            self.len += 1;
        }
    };
}

/// The draft entries of `generate.decode` in front of a runner with drafting on. Each draft is
/// the token of the plain stream at its position in `right_pct` percent of the draws, and a
/// random token in the others.
pub fn DraftSource(comptime Runner: type) type {
    return struct {
        runner: *Runner,
        draft_rows_max: u32,
        logits: []f32,
        /// The plain stream. Entry `i` is the token at position `first_pos + i`.
        plain: []const u32,
        first_pos: u32,
        right_pct: u32,
        prng: std.Random.DefaultPrng,
        /// The storage of the draft logits. Its length is the vocabulary size.
        draft_logits: []f32,

        const Self = @This();

        pub fn step(self: *Self, id: u32, pos: u32) ![]f32 {
            return self.runner.step(id, pos);
        }

        pub fn stepBatch(self: *Self, rows: []const StepRow) !void {
            return self.runner.stepBatch(rows);
        }

        pub fn commitDrafts(self: *Self, slot: u32, matched: u32) !void {
            return self.runner.commitDrafts(slot, matched);
        }

        /// The draft logits after the token at `pos`: all the weight on the draft of `pos + 1`.
        pub fn draftStep(self: *Self, slot: u32, token: u32, pos: u32, from: anytype) ![]f32 {
            _ = token;
            _ = from;
            std.debug.assert(slot == 0);
            std.debug.assert(pos >= self.first_pos);

            const random = self.prng.random();
            const next = pos + 1 - self.first_pos;
            const right = next < self.plain.len and random.uintLessThan(u32, 100) < self.right_pct;
            const vocab: u32 = @intCast(self.draft_logits.len);
            const draft = if (right) self.plain[next] else random.uintLessThan(u32, vocab);
            @memset(self.draft_logits, 0);
            self.draft_logits[draft] = 1;
            return self.draft_logits;
        }
    };
}

/// One case of the stream compare.
pub const StreamCase = struct {
    /// The count of draft rows of the runner with drafting on.
    draft_max: u32,
    /// The rate of right drafts of the `DraftSource`. Null: the drafts of the next-token block.
    right_pct: ?u32,
    max_tokens: u32,
    ignore_eos: bool,
};

// -- api --------------------------------------------------------------------

/// The two logit rows hold the same bytes.
pub fn expectBytesEqual(want: []const f32, got: []const f32) !void {
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
}
