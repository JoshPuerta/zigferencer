//! Lean per-run timers and counts for the decode step. Values only.
//!
//! Stat. It folds one timed host step into a sum, a max, a min, and a count, so a run keeps its
//! summary in fixed space and the hot path allocates nothing.
//!
//! DecodeHost. It names the seven host steps of one decode step: the input stage, record, submit,
//! speculate, wait, the logits copy, and the sampler argmax. The fused runners fill the steps up
//! to the copy and the ring counts. The decode loop fills the argmax. The bench report prints the
//! result.
//!
//! Ring counts. A hit submits a buffer that the previous step recorded. A miss records on the
//! critical path. A wasted record is a speculative record that no step submitted. The ring counts
//! it when it discards the record, so the last speculation of a run counts in the window that
//! discards it.

const std = @import("std");
const limits = @import("limits.zig");
const nsToMs = @import("utils/time.zig").nsToMs;

// -- types ------------------------------------------------------------------

pub const Stat = struct {
    sum_ns: u64 = 0,
    max_ns: u64 = 0,
    /// Smallest sample. It reads as maxInt while the summary is empty, so use `minMs`.
    min_ns: u64 = std.math.maxInt(u64),
    count: u64 = 0,

    /// Fold one sample of `ns` nanoseconds.
    pub fn add(self: *Stat, ns: u64) void {
        self.sum_ns += ns;
        self.max_ns = @max(self.max_ns, ns);
        self.min_ns = @min(self.min_ns, ns);
        self.count += 1;
        std.debug.assert(self.max_ns <= self.sum_ns);
    }

    /// Fold another summary into this one.
    pub fn merge(self: *Stat, other: Stat) void {
        self.sum_ns += other.sum_ns;
        self.max_ns = @max(self.max_ns, other.max_ns);
        self.min_ns = @min(self.min_ns, other.min_ns);
        self.count += other.count;
    }

    /// Sum in milliseconds.
    pub fn sumMs(self: Stat) f64 {
        return nsToMs(self.sum_ns);
    }

    /// Mean in milliseconds. An empty summary has mean zero.
    pub fn avgMs(self: Stat) f64 {
        if (self.count == 0) return 0;
        return nsToMs(self.sum_ns) / @as(f64, @floatFromInt(self.count));
    }

    pub fn maxMs(self: Stat) f64 {
        return nsToMs(self.max_ns);
    }

    /// Smallest sample in milliseconds. An empty summary has minimum zero.
    pub fn minMs(self: Stat) f64 {
        if (self.count == 0) return 0;
        return nsToMs(self.min_ns);
    }
};

/// The outcomes of the decode record ring.
pub const RingCounts = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    speculated: u64 = 0,
    wasted: u64 = 0,

    pub fn merge(self: *RingCounts, other: RingCounts) void {
        inline for (std.meta.fields(RingCounts)) |f| {
            @field(self, f.name) += @field(other, f.name);
        }
    }
};

pub const DecodeHost = struct {
    /// The input row into the input stage: the embedding, and the engram entries of a model with
    /// an engram table. They read the mapped file, so a cold page of the file shows here.
    stage: Stat = .{},
    /// The record on the critical path. A ring hit adds a sample near zero.
    record: Stat = .{},
    submit: Stat = .{},
    /// The record of the predicted next step while the GPU runs this one.
    speculate: Stat = .{},
    wait: Stat = .{},
    copy: Stat = .{},
    argmax: Stat = .{},
    ring: RingCounts = .{},

    pub fn merge(self: *DecodeHost, other: DecodeHost) void {
        inline for (std.meta.fields(DecodeHost)) |f| {
            @field(self, f.name).merge(@field(other, f.name));
        }
    }

    /// True when a fused runner timed at least one step.
    pub fn hasDevice(self: DecodeHost) bool {
        return self.record.count > 0;
    }
};

/// The counts of the draft rounds of a decode. `matched_at[i]` counts the draft rounds whose draft
/// `i` matched. A match of draft `i` needs a match of every draft before it, so the entries do not
/// ascend.
pub const DraftCounts = struct {
    draft_rounds: u64 = 0,
    drafts: u64 = 0,
    matched: u64 = 0,
    matched_at: [limits.max_draft_rows]u64 = @splat(0),
    /// The host time of each draft step, so a report can give the share of the block in a round.
    draft_step: Stat = .{},

    /// Fold one draft round of `drafts` drafts, of which the first `matched` matched.
    pub fn add(self: *DraftCounts, drafts: u32, matched: u32) void {
        std.debug.assert(drafts <= limits.max_draft_rows);
        std.debug.assert(matched <= drafts);

        self.draft_rounds += 1;
        self.drafts += drafts;
        self.matched += matched;
        for (self.matched_at[0..matched]) |*m| {
            m.* += 1;
        }

        std.debug.assert(self.matched <= self.drafts);
        std.debug.assert(self.matched_at[0] <= self.draft_rounds);
    }

    pub fn merge(self: *DraftCounts, other: DraftCounts) void {
        self.draft_rounds += other.draft_rounds;
        self.drafts += other.drafts;
        self.matched += other.matched;
        for (&self.matched_at, other.matched_at) |*m, o| {
            m.* += o;
        }

        self.draft_step.merge(other.draft_step);
    }
};

// -- tests ------------------------------------------------------------------

test "Stat: sum, max, count, and mean follow the samples" {
    var s: Stat = .{};
    try std.testing.expectEqual(@as(f64, 0), s.avgMs());
    s.add(1_000_000);
    s.add(3_000_000);
    s.add(2_000_000);
    try std.testing.expectEqual(@as(u64, 6_000_000), s.sum_ns);
    try std.testing.expectEqual(@as(u64, 3_000_000), s.max_ns);
    try std.testing.expectEqual(@as(u64, 3), s.count);
    try std.testing.expectEqual(@as(f64, 2.0), s.avgMs());
    try std.testing.expectEqual(@as(f64, 3.0), s.maxMs());
    try std.testing.expectEqual(@as(f64, 1.0), s.minMs());
    try std.testing.expectEqual(@as(f64, 0), (Stat{}).minMs());
}

test "DecodeHost: merge adds counts and keeps the larger max per host step" {
    var a: DecodeHost = .{};
    var b: DecodeHost = .{};
    a.record.add(4_000_000);
    b.record.add(8_000_000);
    b.argmax.add(500_000);
    try std.testing.expect(!(DecodeHost{}).hasDevice());
    a.merge(b);
    try std.testing.expect(a.hasDevice());
    try std.testing.expectEqual(@as(u64, 2), a.record.count);
    try std.testing.expectEqual(@as(u64, 8_000_000), a.record.max_ns);
    try std.testing.expectEqual(@as(f64, 6.0), a.record.avgMs());
    try std.testing.expectEqual(@as(f64, 4.0), a.record.minMs());
    try std.testing.expectEqual(@as(u64, 1), a.argmax.count);
    try std.testing.expectEqual(@as(u64, 0), a.wait.count);
    a.ring.hits = 3;
    b.ring = .{ .hits = 4, .misses = 1, .speculated = 5, .wasted = 1 };
    a.merge(b);
    try std.testing.expectEqual(
        RingCounts{ .hits = 7, .misses = 1, .speculated = 5, .wasted = 1 },
        a.ring,
    );
}
