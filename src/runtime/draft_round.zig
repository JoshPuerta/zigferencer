//! The control unit of a draft round: pure functions and no state. The caller owns the loop and
//! the effects: the draft steps, the verify step, the picks, and the commit.
//!
//! Model. A draft round with `k` drafts steps the pending token and the `k` drafts as one verify
//! run. The caller picks a token from the logits of each row in order and emits it. The draft round
//! goes on to the next row only while the pick equals the draft of its row. So `taken`, the count
//! of emitted tokens, holds `1 <= taken <= k + 1`, and the first `taken - 1` drafts matched. The
//! commit keeps the first `taken` rows, and the last emitted token becomes the pending token. The
//! result equals `taken` plain decode steps for every value of the drafts.
//!
//! Caps. `draftCount` keeps every verify row inside the window and every pick inside the token
//! cap. A cap cuts only the drafts of one draft round, never an emitted token.

const std = @import("std");
const assert = std.debug.assert;
const limits = @import("../core/limits.zig");

// -- constants --------------------------------------------------------------

/// The `emit_left` of a turn with no token cap.
pub const emit_unbounded: u32 = std.math.maxInt(u32);

/// The draft that `onToken` gets for the row after the last draft. No token id equals it, because
/// `limits.max_vocab` bounds every id.
pub const no_draft: u32 = std.math.maxInt(u32);

comptime {
    assert(no_draft >= limits.max_vocab);
}

// -- types ------------------------------------------------------------------

/// What bounds the drafts of one draft round.
pub const Caps = struct {
    /// The drafts that the run allows, at most `limits.max_draft_rows`.
    draft_max: u32,
    /// `max_seq - pos`: the rows that the window can still take. At least 1.
    window_left: u32,
    /// The tokens that the turn can still emit, or `emit_unbounded`.
    emit_left: u32,
};

/// The progress of the picks of one draft round.
pub const Match = struct {
    /// The emitted tokens of the draft round.
    taken: u32 = 0,
    /// No pick follows.
    done: bool = false,
};

// -- api --------------------------------------------------------------------

/// The drafts of the next draft round. The last verify row stays inside the window, and the picks
/// of all `1 + count` rows stay inside the token cap. A cap with no room left gives 0.
pub fn draftCount(caps: Caps) u32 {
    assert(caps.draft_max <= limits.max_draft_rows);
    assert(caps.window_left >= 1);

    const count = @min(caps.draft_max, caps.window_left - 1, caps.emit_left -| 1);

    assert(count <= caps.draft_max);
    assert(count < caps.window_left);
    if (caps.emit_left >= 1) assert(1 + count <= caps.emit_left);
    return count;
}

/// Count the emitted `token` of row `m.taken` of a draft round with `k` drafts. `draft` is the
/// draft of that row, or `no_draft` for the row after the last draft. The caller sets `proceed` to
/// false when this token must end the draft round, for example at the end of sequence.
pub fn onToken(m: Match, k: u32, draft: u32, token: u32, proceed: bool) Match {
    assert(!m.done);
    assert(m.taken <= k);
    assert(k <= limits.max_draft_rows);
    assert(token != no_draft);
    assert((draft == no_draft) == (m.taken == k));

    const taken = m.taken + 1;
    // The row after the last draft has no draft to match, so its pick always ends the draft round.
    const done = !proceed or taken > k or token != draft;

    assert(taken >= 1);
    assert(taken <= k + 1);
    if (!done) assert(token == draft);
    return .{ .taken = taken, .done = done };
}

// -- tests ------------------------------------------------------------------

test "draftCount: the count keeps each cap, and one cap is tight" {
    // Every cap value up to 9 covers the zero cap, the bound, and one past it.
    for (0..limits.max_draft_rows + 1) |draft_max| {
        for (1..10) |window_left| {
            for ([_]u32{ 0, 1, 2, 3, 5, 9, emit_unbounded }) |emit_left| {
                const caps: Caps = .{
                    .draft_max = @intCast(draft_max),
                    .window_left = @intCast(window_left),
                    .emit_left = emit_left,
                };
                const count = draftCount(caps);
                try std.testing.expect(count <= caps.draft_max);
                try std.testing.expect(count + 1 <= caps.window_left);
                if (emit_left >= 1) {
                    try std.testing.expect(count + 1 <= emit_left);
                }

                const tight = count == caps.draft_max or count + 1 == caps.window_left or
                    count + 1 >= emit_left;
                try std.testing.expect(tight);
            }
        }
    }
}

test "onToken: taken stays in 1..k+1, and the emitted tokens before the last equal the drafts" {
    const drafts = [_]u32{ 4, 5, 6, 7, 8, 9, 10 };
    // For every k and every first mismatch, emit the drafts up to the mismatch.
    for (0..limits.max_draft_rows + 1) |k_usize| {
        const k: u32 = @intCast(k_usize);
        for (0..k + 1) |miss| {
            for ([_]bool{ true, false }) |proceed| {
                var emitted: [limits.max_draft_rows + 1]u32 = undefined;
                var m: Match = .{};
                while (!m.done) {
                    const i = m.taken;
                    const draft = if (i < k) drafts[i] else no_draft;
                    const token = if (i == miss) 1 else draft;
                    emitted[i] = token;
                    m = onToken(m, k, draft, token, proceed);
                }

                try std.testing.expect(m.taken >= 1);
                try std.testing.expect(m.taken <= k + 1);
                const want: u32 = if (proceed) @intCast(miss + 1) else 1;
                try std.testing.expectEqual(want, m.taken);
                const matched = m.taken - 1;
                try std.testing.expectEqualSlices(u32, drafts[0..matched], emitted[0..matched]);
            }
        }
    }
}
