//! The batch row every runner steps, and the row rule they all hold. A runner of any family
//! can depend on this file without depending on another runner.
//!
//! Row rule. Rows that share a slot are adjacent and ascend by exactly one position. The
//! `want_logits` rows form a suffix of the batch, so their hidden states are contiguous. The
//! lm_head then runs as one batched projection, and prompt rows skip it. A batch row sees exactly
//! the inputs of its solo call.
//!
//! Draft rows. A verify run is the run of one slot: one row with `draft` false, then at most
//! `limits.max_draft_rows` rows with `draft` true. Every row of a verify run wants logits. So the
//! picks of all its rows come from one step, and the runner can find the draft rows by the flag.
//! A step holds at most one verify run, because a runner holds one set of draft state and sizes
//! its logits rows for the draft rows of one run. `verifyRun` gives the verify run of a step as a
//! value, which a runner keeps until the commit.
//!
//! Error split. A bad slot, a broken adjacency, or a broken suffix is a programmer error (assert).
//! A position past the window is runtime data (typed error). A row count past `rows_max` and a
//! draft count past `limits.max_draft_rows` are typed errors in every build mode, because a
//! ReleaseFast overflow writes past the row scratch. A broken verify run is a typed error in every
//! build mode too, because the draft flag selects the GDN state that a row writes.

const std = @import("std");
const Allocator = std.mem.Allocator;
const limits = @import("../core/limits.zig");

// -- types ------------------------------------------------------------------

pub const Error = error{
    MissingTensor,
    UnsupportedWeightDtype,
    PositionOutOfRange,
    TooManyRows,
    BadDraftRun,
} || Allocator.Error;

/// One row of a batched forward step. The header states the row rule.
pub const StepRow = struct {
    /// KV slot to read and write.
    slot: u32,
    token: u32,
    /// Position to write at. Attention spans `0..=pos`.
    pos: u32,
    /// Compute the final norm and lm_head for this row. The j-th `want_logits` row of a step lands
    /// at `logits[j * vocab_size ..]`.
    want_logits: bool,
    /// The token is a draft. The header states the verify run rule.
    draft: bool = false,
};

/// The verify run of one step: the pending row of one slot, then its draft rows.
pub const VerifyRun = struct {
    /// The pending row, then the `drafts` draft rows. The other entries are undefined.
    rows: [1 + limits.max_draft_rows]StepRow,
    /// The draft rows, at least 1.
    drafts: u32,

    pub fn slot(self: *const VerifyRun) u32 {
        return self.rows[0].slot;
    }

    /// The first `matched` draft rows, the rows that a commit of `matched` keeps.
    pub fn draftRows(self: *const VerifyRun, matched: u32) []const StepRow {
        std.debug.assert(matched <= self.drafts);

        return self.rows[1..][0..matched];
    }
};

/// What `commitDrafts` of a runner with drafting on can take after its last step.
pub const DraftCommit = union(enum) {
    /// No step ran since the last commit.
    none,
    /// The last step held no draft row. A commit of 0 rows can follow, and so can a step.
    no_drafts,
    /// The last step held this verify run. Its commit must come before the next step.
    verify_run: VerifyRun,
};

/// The logits that one prompt chunk asks for.
pub const ChunkLogits = enum {
    /// The last row of the chunk wants logits: the chunk ends the prompt.
    last_row,
    /// No row wants logits: a later chunk of the same prompt follows.
    none,
};

// -- api --------------------------------------------------------------------

/// Check the row rule that every runner shares, so they cannot drift. Returns the count of
/// `want_logits` rows. The header splits the asserts from the typed errors.
pub fn validateRows(
    rows: []const StepRow,
    slot_count: u32,
    rows_max: u32,
    max_seq: u32,
) error{ PositionOutOfRange, TooManyRows, BadDraftRun }!u32 {
    std.debug.assert(rows.len >= 1);

    if (rows.len > rows_max) return error.TooManyRows;

    var seen_logits = false;
    var n_logits: u32 = 0;
    var run_drafts: u32 = 0;
    var verify_runs: u32 = 0;
    // Check each row against its neighbors and count the logits suffix.
    for (rows, 0..) |r, i| {
        std.debug.assert(r.slot < slot_count);

        if (r.pos >= max_seq) return error.PositionOutOfRange;

        const same_slot = i > 0 and rows[i - 1].slot == r.slot;
        if (!same_slot) {
            run_drafts = 0;
        }

        if (r.draft) {
            try checkDraftRow(rows, i);
            if (run_drafts == 0) {
                verify_runs += 1;
                if (verify_runs > 1) return error.BadDraftRun;
            }

            run_drafts += 1;
            if (run_drafts > limits.max_draft_rows) return error.TooManyRows;
        } else if (same_slot and rows[i - 1].draft) {
            return error.BadDraftRun;
        }

        if (same_slot) {
            // The chunked-prefill shape: consecutive ascending positions.
            std.debug.assert(rows[i - 1].pos + 1 == r.pos);
        } else if (i > 0) {
            // A slot's rows are adjacent. It must not reappear later.
            for (rows[0 .. i - 1]) |prev| {
                std.debug.assert(prev.slot != r.slot);
            }
        }

        if (seen_logits) std.debug.assert(r.want_logits);

        if (r.want_logits) {
            seen_logits = true;
            n_logits += 1;
        }
    }

    return n_logits;
}

/// The verify run of `rows`, which passed `validateRows`. Null: no row is a draft. A runner
/// takes at most `draft_rows_max` draft rows in the verify run of a step. The count 0 is a runner
/// with drafting off, which takes no draft row.
pub fn verifyRun(
    rows: []const StepRow,
    draft_rows_max: u32,
) error{ TooManyRows, BadDraftRun }!?VerifyRun {
    std.debug.assert(rows.len >= 1);
    std.debug.assert(draft_rows_max <= limits.max_draft_rows);

    var run: ?VerifyRun = null;
    var i: usize = 0;
    // Each pass ends at the next row or after one run of draft rows, so `rows.len` bounds it.
    while (i < rows.len) : (i += 1) {
        if (!rows[i].draft) continue;
        if (draft_rows_max == 0) return error.BadDraftRun;

        // `validateRows` takes one verify run, with the pending row before its first draft row.
        std.debug.assert(run == null);
        std.debug.assert(i >= 1);
        std.debug.assert(!rows[i - 1].draft);
        std.debug.assert(rows[i - 1].slot == rows[i].slot);
        var end = i;
        while (end < rows.len and rows[end].draft) {
            end += 1;
        }

        const drafts: u32 = @intCast(end - i);
        if (drafts > draft_rows_max) return error.TooManyRows;

        var found: VerifyRun = .{ .rows = undefined, .drafts = drafts };
        @memcpy(found.rows[0 .. 1 + drafts], rows[i - 1 .. end]);
        run = found;
        i = end - 1;
    }

    if (run) |r| {
        std.debug.assert(r.drafts >= 1);
        std.debug.assert(r.drafts <= draft_rows_max);
    }
    return run;
}

/// The rows of a prompt chunk on slot 0: `tokens` at `start_pos` onward. With `.last_row`, the
/// last row wants logits. With `.none`, no row does. `out` must hold `tokens.len` rows.
pub fn chunkRows(
    out: []StepRow,
    tokens: []const u32,
    start_pos: u32,
    logits: ChunkLogits,
) []const StepRow {
    std.debug.assert(tokens.len >= 1);
    std.debug.assert(tokens.len <= out.len);

    // A position past the `u32` range saturates, so `validateRows` refuses it as past the window.
    for (tokens, out[0..tokens.len], 0..) |token, *r, i| {
        r.* = .{
            .slot = 0,
            .token = token,
            .pos = start_pos +| @as(u32, @intCast(i)),
            .want_logits = logits == .last_row and i == tokens.len - 1,
        };
    }

    return out[0..tokens.len];
}

/// Start of the `want_logits` suffix. The lm_head runs for that suffix only, so the prompt rows of
/// a prefill chunk skip the costliest matmul in the model.
pub fn wantLogitsFirst(rows: []const StepRow) u32 {
    var first: u32 = @intCast(rows.len);
    while (first > 0 and rows[first - 1].want_logits) {
        first -= 1;
    }

    return first;
}

/// The index of the first row that starts a slot at a position other than `next_pos[slot]`, or
/// null. The rows of a slot ascend by one, so the first row of a slot names its start.
pub fn firstBadStart(rows: []const StepRow, next_pos: []const u32) ?usize {
    for (rows, 0..) |r, i| {
        const starts_slot = i == 0 or rows[i - 1].slot != r.slot;
        if (starts_slot and r.pos != next_pos[r.slot]) return i;
    }

    return null;
}

/// Set the next position of each slot to one past its last row.
pub fn noteEnds(rows: []const StepRow, next_pos: []u32) void {
    for (rows, 0..) |r, i| {
        const ends_slot = i + 1 == rows.len or rows[i + 1].slot != r.slot;
        if (ends_slot) {
            next_pos[r.slot] = r.pos + 1;
        }
    }
}

// -- helpers ----------------------------------------------------------------

/// The rule of draft row `i`: it follows the pending row or another draft row of its slot, and it
/// wants logits. The pending row is the first row of its slot and wants logits too. Each check
/// reads at most two rows before `i`.
fn checkDraftRow(rows: []const StepRow, i: usize) error{BadDraftRun}!void {
    std.debug.assert(i < rows.len);
    std.debug.assert(rows[i].draft);

    if (i == 0) return error.BadDraftRun;
    if (!rows[i].want_logits) return error.BadDraftRun;

    const prev = rows[i - 1];
    if (prev.slot != rows[i].slot) return error.BadDraftRun;
    if (prev.draft) return;
    if (!prev.want_logits) return error.BadDraftRun;
    if (i >= 2 and rows[i - 2].slot == prev.slot) return error.BadDraftRun;
}

// -- tests ------------------------------------------------------------------

test "validateRows: a row count past the cap is a typed error" {
    const rows = [_]StepRow{
        .{ .slot = 0, .token = 1, .pos = 0, .want_logits = false },
        .{ .slot = 0, .token = 1, .pos = 1, .want_logits = true },
    };
    try std.testing.expectError(error.TooManyRows, validateRows(&rows, 1, 1, 16));
    try std.testing.expectEqual(@as(u32, 1), try validateRows(&rows, 1, 2, 16));
}

test "validateRows: a step holds one verify run of at most max_draft_rows drafts" {
    const n = limits.max_draft_rows;
    var rows: [2 * (2 + n)]StepRow = undefined;
    // Slot 0 takes a full verify run, and slot 1 takes one draft past the bound.
    for (0..2) |slot| {
        const run = rows[slot * (2 + n) ..][0 .. 2 + n];
        for (run, 0..) |*r, i| {
            r.* = .{
                .slot = @intCast(slot),
                .token = @intCast(i),
                .pos = @intCast(10 + i),
                .want_logits = true,
                .draft = i > 0,
            };
        }
    }

    const first = rows[0 .. 1 + n];
    try std.testing.expectEqual(@as(u32, 1 + n), try validateRows(first, 2, 16, 32));
    // A second verify run needs logits rows and draft state that no runner holds.
    const both = [_]StepRow{ rows[0], rows[1], rows[2 + n], rows[3 + n] };
    try std.testing.expectError(error.BadDraftRun, validateRows(&both, 2, 16, 32));
    const beside = [_]StepRow{ rows[0], rows[1], rows[2 + n] };
    try std.testing.expectEqual(@as(u32, 3), try validateRows(&beside, 2, 16, 32));
    const over = rows[2 + n ..];
    try std.testing.expectError(error.TooManyRows, validateRows(over, 2, 16, 32));
    try std.testing.expectError(error.PositionOutOfRange, validateRows(first, 2, 16, 10 + n));
}

test "validateRows: a malformed verify run is a typed error" {
    const pending: StepRow = .{ .slot = 0, .token = 1, .pos = 4, .want_logits = true };
    const draft: StepRow = .{ .slot = 0, .token = 2, .pos = 5, .want_logits = true, .draft = true };
    const other: StepRow = .{ .slot = 1, .token = 3, .pos = 9, .want_logits = true };
    var no_logits_draft = draft;
    no_logits_draft.want_logits = false;
    var no_logits_pending = pending;
    no_logits_pending.want_logits = false;
    var prompt = pending;
    prompt.pos = 3;
    prompt.want_logits = false;
    var after = pending;
    after.pos = 6;

    const cases = [_][]const StepRow{
        // A draft row first in the step.
        &.{draft},
        // A draft row after the row of another slot.
        &.{ pending, other, draft },
        &.{ other, draft },
        // A draft row with no logits, then a pending row with no logits.
        &.{ pending, no_logits_draft },
        &.{ no_logits_pending, draft },
        // A pending row that is not the first row of its slot.
        &.{ prompt, pending, draft },
        // A row that is not a draft after a draft row of its slot.
        &.{ pending, draft, after },
    };
    for (cases) |rows| {
        try std.testing.expectError(error.BadDraftRun, validateRows(rows, 2, 8, 16));
    }

    const good = [_]StepRow{ other, pending, draft };
    try std.testing.expectEqual(@as(u32, 3), try validateRows(&good, 2, 8, 16));
}

test "verifyRun: the value holds the verify run, inside the draft rows of the runner" {
    const other: StepRow = .{ .slot = 1, .token = 3, .pos = 9, .want_logits = true };
    var rows: [3 + limits.max_draft_rows]StepRow = undefined;
    rows[0] = other;
    for (rows[1..], 0..) |*r, i| {
        r.* = .{
            .slot = 0,
            .token = @intCast(20 + i),
            .pos = @intCast(4 + i),
            .want_logits = true,
            .draft = i > 0,
        };
    }

    // A step with no draft row holds no verify run, with drafting on or off.
    try std.testing.expectEqual(null, try verifyRun(rows[0..2], 0));
    try std.testing.expectEqual(null, try verifyRun(rows[0..2], limits.max_draft_rows));

    // Every draft count: the value holds the pending row and the draft rows, in step order.
    for (1..limits.max_draft_rows + 1) |k| {
        const step = rows[0 .. 2 + k];
        _ = try validateRows(step, 2, 16, 32);
        const run = (try verifyRun(step, @intCast(k))).?;
        try std.testing.expectEqual(@as(u32, @intCast(k)), run.drafts);
        try std.testing.expectEqual(@as(u32, 0), run.slot());
        try std.testing.expectEqual(@as(u32, 4), run.rows[0].pos);
        try std.testing.expectEqualSlices(StepRow, step[1..], run.rows[0 .. 1 + k]);
        const kept = run.draftRows(@intCast(k - 1));
        try std.testing.expectEqualSlices(StepRow, step[2..][0 .. k - 1], kept);
        try std.testing.expectError(error.BadDraftRun, verifyRun(step, 0));
        if (k > 1) {
            try std.testing.expectError(error.TooManyRows, verifyRun(step, @intCast(k - 1)));
        }
    }
}

test "chunkRows: a chunk past the window is a typed error, at the u32 ceiling too" {
    var buf: [4]StepRow = undefined;
    const tokens = [_]u32{ 7, 8, 9 };
    const rows = chunkRows(&buf, &tokens, 13, .last_row);
    try std.testing.expectEqual(@as(u32, 1), try validateRows(rows, 1, 4, 16));
    try std.testing.expectEqual(@as(u32, 15), rows[2].pos);
    try std.testing.expect(!rows[1].want_logits);
    try std.testing.expect(rows[2].want_logits);

    try std.testing.expectError(error.PositionOutOfRange, validateRows(rows, 1, 4, 15));
    const top = chunkRows(&buf, &tokens, std.math.maxInt(u32) - 1, .last_row);
    try std.testing.expectError(error.PositionOutOfRange, validateRows(top, 1, 4, 16));
}

test "chunkRows: a chunk with no logits holds no want_logits row" {
    var buf: [4]StepRow = undefined;
    const tokens = [_]u32{ 7, 8, 9 };
    const rows = chunkRows(&buf, &tokens, 0, .none);
    try std.testing.expectEqual(@as(u32, 0), try validateRows(rows, 1, 4, 16));
    try std.testing.expectEqual(@as(u32, 3), wantLogitsFirst(rows));
    for (rows, 0..) |r, i| {
        try std.testing.expect(!r.want_logits);
        try std.testing.expectEqual(@as(u32, @intCast(i)), r.pos);
    }
}

test "firstBadStart and noteEnds: the first row of a slot names its start, the last sets the next" {
    var next_pos = [_]u32{ 3, 0 };
    const rows = [_]StepRow{
        .{ .slot = 0, .token = 1, .pos = 3, .want_logits = false },
        .{ .slot = 0, .token = 2, .pos = 4, .want_logits = true },
        .{ .slot = 1, .token = 3, .pos = 1, .want_logits = true },
    };
    try std.testing.expectEqual(@as(?usize, 2), firstBadStart(&rows, &next_pos));
    try std.testing.expectEqual(@as(?usize, null), firstBadStart(rows[0..2], &next_pos));
    noteEnds(&rows, &next_pos);
    try std.testing.expectEqualSlices(u32, &.{ 5, 2 }, &next_pos);
    try std.testing.expectEqual(@as(?usize, null), firstBadStart(&.{}, &next_pos));
}
