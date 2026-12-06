//! The decode core: greedy generation from a runner. `run` and `bench-model` share this one
//! control loop.
//!
//! Comptime. `@hasDecl` and `@hasField` find the optional sink and runner hooks, so an absent hook
//! costs nothing.
//!
//! Ownership. The loop owns the sequencing (sample, step, stop) and the timing. The caller owns
//! the per-token effect and passes it in as a `sink` value, because boundaries are values. A sink
//! streams the detokenized piece, or folds the id into a hash. The caller picks the prefill because
//! it varies: chunked, or a cache restore. `prefillChunks` lives here too.
//! `decode` picks up from the `last_logits` and `pos` that prefill left.
//!
//! Sink. A sink is any value with `onToken(id: u32) !void`. The loop hands every sampled id to the
//! sink, the terminal EOS included. A hash therefore counts EOS, and a streamer can choose not to
//! print it. A sink can also declare `onStep(pos: u32, ns: u64) void`. The loop then hands it the
//! position each step wrote and the wall time since the previous mark. The first mark is the first
//! token. A sink without `onStep` makes no clock read per step.
//!
//! Stop conditions. The three stops are asymmetric on purpose. EOS and a full cache stop before
//! the loop steps the last token. The token budget stops after the step and commits the KV of that
//! token, so a follow-up turn resumes with it in context.
//!
//! Draft loop. A runner that declares `draftStep` and `commitDrafts` and holds `draft_rows_max > 0`
//! decodes in draft rounds, with `draft_round.zig` as the control unit. A runner type without both
//! declarations compiles the plain loop alone. The draft loop needs four runner entries:
//!   - `draft_rows_max: u32`, the most drafts of one draft round, at most `max_draft_rows`.
//!   - `draftStep(slot, token, pos, from) ![]f32`, the draft logits after `token` at `pos`. `from`
//!     is `.last_hidden` for the first draft and `.chained` for the others.
//!   - `stepBatch(rows) !void`, one verify run on slot 0, with the logits rows at `logits`.
//!   - `commitDrafts(slot, matched) !void` after each verify run, a failed one too, before any
//!     other step.
//! A runner can also declare `feedFor(index, pick) u32`, the id that it takes for the emitted token
//! `index` in place of `pick`. The draft loop feeds that id and matches each draft against it, so a
//! run with forced ids keeps the plain stream of those ids. The plain loop leaves the id to `step`.
//! Each draft round equals `taken` plain steps, so the stream, `pos_end`, and `steps` equal those
//! of the plain loop. Each stop keeps its plain form. The token cap ends with a verify run of the
//! pending token alone and no pick. The sink gets one `onStep` for each verify run, with the
//! position of its first row.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const draft_round = @import("draft_round.zig");
const limits = @import("../core/limits.zig");
const sampler = @import("sampler.zig");
const step_row = @import("step_row.zig");
const StepRow = step_row.StepRow;
const step_stats = @import("../core/step_stats.zig");
const time = @import("../core/utils/time.zig");
const span = @import("../core/span.zig");
const log = std.log.scoped(.run);

/// The test runner fails a test that logs an error, and a test of a failed pick expects this line.
const refusal_level: std.log.Level = if (builtin.is_test) .debug else .err;

// -- types ------------------------------------------------------------------

/// Timing and extent of one decode. The fields match the per-turn value of `bench`.
pub const Generated = struct {
    ttft_ms: f64,
    /// Decode wall time from the first token to the stop, divided by `steps`. Zero with no step.
    itl_ms: f64,
    tokens_generated: u32,
    /// Positions the loop stepped: one for each plain step, `taken` for each draft round. An EOS
    /// or a full-cache stop leaves the last token unstepped.
    steps: u32,
    pos_end: u32,
    /// Host time of the decode host steps. A fused runner fills the first four, and every runner
    /// gets the argmax step. A zero count means the step did not run.
    host: step_stats.DecodeHost = .{},
    /// The draft rounds of the draft loop. All zero for the plain loop.
    draft: step_stats.DraftCounts = .{},
};

/// The end of a prefill: the next position and the logits of the last row.
pub const Prefilled = struct {
    pos: u32,
    last_logits: []f32,
};

/// A sink or a runner arrives by pointer or by value. `@hasDecl` and `@hasField` need the struct.
fn Pointee(comptime T: type) type {
    return switch (@typeInfo(T)) {
        .pointer => |p| p.child,
        else => T,
    };
}

// -- api --------------------------------------------------------------------

/// Decode up to `max_tokens` ids greedily from `last_logits` at `pos`, and hand each one to
/// `sink.onToken`. The caller captures `t_start` before prefill, so TTFT spans prefill plus the
/// first token.
pub fn decode(
    runner: anytype,
    last_logits_in: []f32,
    pos_in: u32,
    max_tokens: u32,
    max_seq: u32,
    eos_id: u32,
    ignore_eos: bool,
    io: Io,
    t_start: Io.Clock.Timestamp,
    sink: anytype,
) !Generated {
    std.debug.assert(max_seq > 0);
    std.debug.assert(last_logits_in.len > 0);

    if (comptime hasDrafts(@TypeOf(runner))) {
        if (runner.draft_rows_max > 0) {
            return decodeDrafts(
                runner,
                last_logits_in,
                pos_in,
                max_tokens,
                max_seq,
                eos_id,
                ignore_eos,
                io,
                t_start,
                sink,
            );
        }
    }

    // Detect the optional sink and runner hooks at comptime.
    const has_on_step = comptime @hasDecl(Pointee(@TypeOf(sink)), "onStep");
    const host_out = decodeHost(runner);
    if (host_out) |h| {
        h.* = .{};
    }

    var argmax: step_stats.Stat = .{};

    log.debug(
        "decode start: pos {d}, budget {d} tokens, max_seq {d}",
        .{ pos_in, max_tokens, max_seq },
    );

    // Return at once when the budget is zero.
    var pos = pos_in;
    if (max_tokens == 0) {
        return .{
            .ttft_ms = time.msBetween(t_start, Io.Clock.Timestamp.now(io, .awake)),
            .itl_ms = 0,
            .tokens_generated = 0,
            .steps = 0,
            .pos_end = pos,
        };
    }

    // Sample and emit the first token.
    var last_logits = last_logits_in;
    var id = try timedGreedy(last_logits, io, &argmax);
    const t_first = Io.Clock.Timestamp.now(io, .awake);
    var t_mark = t_first;
    try sink.onToken(id);
    var n: u32 = 1;
    var steps: u32 = 0;

    // Step and sample until a stop condition holds.
    var stop: []const u8 = "eos";
    while (true) {
        if (!ignore_eos and id == eos_id) break; // EOS: stop before stepping it.

        if (pos >= max_seq) {
            stop = "cache_full";
            break; // Cache full: nowhere to write the next token.
        }

        const sp = span.begin(.decode_step);
        last_logits = try runner.step(id, pos);
        sp.end();
        steps += 1;
        if (comptime has_on_step) {
            const t_now = Io.Clock.Timestamp.now(io, .awake);
            sink.onStep(pos, time.elapsedNs(t_mark, t_now));
            t_mark = t_now;
        }

        pos += 1;
        if (n >= max_tokens) {
            stop = "budget";
            break; // Budget reached. The step above already committed it.
        }

        id = try timedGreedy(last_logits, io, &argmax);
        try sink.onToken(id);
        n += 1;
    }

    log.debug("decode stop: {s}, {d} tokens produced, {d} steps", .{ stop, n, steps });

    // Check the loop counters and build the result.
    const t_end = Io.Clock.Timestamp.now(io, .awake);

    std.debug.assert(n <= max_tokens);
    std.debug.assert(pos <= max_seq);
    std.debug.assert(pos - pos_in == steps);
    std.debug.assert(steps == n or steps + 1 == n);
    var host: step_stats.DecodeHost = if (host_out) |h| h.* else .{};
    host.argmax = argmax;
    return .{
        .ttft_ms = time.msBetween(t_start, t_first),
        .itl_ms = if (steps > 0)
            time.msBetween(t_first, t_end) / @as(f64, @floatFromInt(steps))
        else
            0,
        .tokens_generated = n,
        .steps = steps,
        .pos_end = pos,
        .host = host,
    };
}

/// Prefill `prompt_ids` from position zero in chunks of at most `prefill_batch_max` rows. Only the
/// last chunk asks for logits, because decode reads no other. The callers refuse a prompt past
/// `max_seq` first, so the bound at `max_seq` cuts nothing.
pub fn prefillChunks(runner: anytype, prompt_ids: []const u32) !Prefilled {
    std.debug.assert(prompt_ids.len >= 1);
    std.debug.assert(runner.prefill_batch_max >= 1);

    const window: u32 = runner.max_seq;
    const end: u32 = @intCast(@min(prompt_ids.len, @as(usize, window)));
    // The last chunk exists, so the logits at the return exist.
    std.debug.assert(end >= 1);
    var pos: u32 = 0;
    var last_logits: ?[]f32 = null;

    // Each chunk writes its KV rows before its rows attend, so the chunks compose. Each pass
    // feeds at least one token, so the loop ends in `end` passes.
    while (pos < end) {
        const chunk: u32 = @min(runner.prefill_batch_max, end - pos);
        const ids = prompt_ids[pos..][0..chunk];

        const sp = span.beginArg(.prefill_chunk, chunk);
        if (pos + chunk < end) {
            try runner.prefillBatchNoLogits(ids, pos);
        } else {
            last_logits = try runner.prefillBatch(ids, pos);
        }

        sp.end();

        pos += chunk;
    }

    std.debug.assert(pos == end);
    return .{ .pos = pos, .last_logits = last_logits.? };
}

// -- helpers ----------------------------------------------------------------

/// The draft loop of `decode`. The header states the runner entries and the equality with the
/// plain loop.
fn decodeDrafts(
    runner: anytype,
    last_logits_in: []f32,
    pos_in: u32,
    max_tokens: u32,
    max_seq: u32,
    eos_id: u32,
    ignore_eos: bool,
    io: Io,
    t_start: Io.Clock.Timestamp,
    sink: anytype,
) !Generated {
    const draft_max: u32 = runner.draft_rows_max;
    std.debug.assert(draft_max >= 1);
    std.debug.assert(draft_max <= limits.max_draft_rows);

    const has_on_step = comptime @hasDecl(Pointee(@TypeOf(sink)), "onStep");
    const host_out = decodeHost(runner);
    if (host_out) |h| {
        h.* = .{};
    }

    const vocab = last_logits_in.len;
    var argmax: step_stats.Stat = .{};
    var counts: step_stats.DraftCounts = .{};

    log.debug(
        "decode start: pos {d}, budget {d} tokens, max_seq {d}, drafts {d}",
        .{ pos_in, max_tokens, max_seq, draft_max },
    );

    var pos = pos_in;
    if (max_tokens == 0) {
        return .{
            .ttft_ms = time.msBetween(t_start, Io.Clock.Timestamp.now(io, .awake)),
            .itl_ms = 0,
            .tokens_generated = 0,
            .steps = 0,
            .pos_end = pos,
        };
    }

    var id = try timedGreedy(last_logits_in, io, &argmax);
    const t_first = Io.Clock.Timestamp.now(io, .awake);
    var t_mark = t_first;
    try sink.onToken(id);
    var n: u32 = 1;
    var steps: u32 = 0;

    // Each pass steps at least one position, so the loop ends in `max_seq - pos_in` passes. The
    // stops come in the order of the plain loop, so each stop leaves the plain state.
    var stop: []const u8 = "eos";
    var drafts: [limits.max_draft_rows]u32 = undefined;
    var rows: [1 + limits.max_draft_rows]StepRow = undefined;
    while (true) {
        if (!ignore_eos and id == eos_id) break;

        if (pos >= max_seq) {
            stop = "cache_full";
            break;
        }

        const count = draft_round.draftCount(.{
            .draft_max = draft_max,
            .window_left = max_seq - pos,
            .emit_left = max_tokens - n,
        });
        const fed = feedFor(runner, n - 1, id);
        const k = try draftTokens(runner, fed, pos, drafts[0..count], io, &counts.draft_step);
        rows[0] = .{ .slot = 0, .token = fed, .pos = pos, .want_logits = true };
        for (drafts[0..k], rows[1..][0..k], 1..) |d, *r, i| {
            r.* = .{
                .slot = 0,
                .token = d,
                .pos = pos + @as(u32, @intCast(i)),
                .want_logits = true,
                .draft = true,
            };
        }

        const sp = span.begin(.decode_step);
        try runner.stepBatch(rows[0 .. 1 + k]);
        sp.end();

        // The plain loop holds every step before a failed pick or sink call. So a failure at row
        // `m.taken` keeps the rows up to it, and the state equals that of the plain loop.
        var m: draft_round.Match = .{};
        var committed = false;
        errdefer if (!committed) commitAfterError(runner, m.taken);

        if (comptime has_on_step) {
            const t_now = Io.Clock.Timestamp.now(io, .awake);
            sink.onStep(pos, time.elapsedNs(t_mark, t_now));
            t_mark = t_now;
        }

        if (n >= max_tokens) {
            // The token cap leaves zero drafts, so the run above is the commit step of the plain
            // loop.
            std.debug.assert(k == 0);
            committed = true;
            try runner.commitDrafts(0, 0);
            pos += 1;
            steps += 1;
            stop = "budget";
            break;
        }

        // A row with logits that are not finite fails at its pick, as the plain step of that
        // token does. The error commit above then keeps the plain state.
        while (!m.done) {
            const i = m.taken;
            id = try timedGreedy(runner.logits[i * vocab ..][0..vocab], io, &argmax);
            try sink.onToken(id);
            n += 1;
            const at_eos = !ignore_eos and id == eos_id;
            const draft = if (i < k) drafts[i] else draft_round.no_draft;
            m = draft_round.onToken(m, k, draft, feedFor(runner, n - 1, id), !at_eos);
        }

        const matched = m.taken - 1;
        committed = true;
        try runner.commitDrafts(0, matched);
        counts.add(k, matched);
        pos += m.taken;
        steps += m.taken;
    }

    log.debug(
        "decode stop: {s}, {d} tokens produced, {d} steps, {d} draft rounds",
        .{ stop, n, steps, counts.draft_rounds },
    );

    const t_end = Io.Clock.Timestamp.now(io, .awake);

    std.debug.assert(n <= max_tokens);
    std.debug.assert(pos <= max_seq);
    std.debug.assert(pos - pos_in == steps);
    std.debug.assert(steps == n or steps + 1 == n);
    std.debug.assert(counts.draft_rounds + counts.matched <= steps);
    std.debug.assert(steps <= counts.draft_rounds + counts.matched + 1);
    var host: step_stats.DecodeHost = if (host_out) |h| h.* else .{};
    host.argmax = argmax;
    return .{
        .ttft_ms = time.msBetween(t_start, t_first),
        .itl_ms = if (steps > 0)
            time.msBetween(t_first, t_end) / @as(f64, @floatFromInt(steps))
        else
            0,
        .tokens_generated = n,
        .steps = steps,
        .pos_end = pos,
        .host = host,
        .draft = counts,
    };
}

/// Draft up to `out.len` tokens after the pending `id` at `pos`, and return the count. Draft
/// logits that are not finite end the drafts, so the draft round runs with the drafts made so far.
/// `stat` gets the host time of each draft step.
fn draftTokens(
    runner: anytype,
    id: u32,
    pos: u32,
    out: []u32,
    io: Io,
    stat: *step_stats.Stat,
) !u32 {
    std.debug.assert(out.len <= limits.max_draft_rows);
    const count_in = stat.count;

    var token = id;
    var made: u32 = 0;
    while (made < out.len) : (made += 1) {
        const t0 = Io.Clock.Timestamp.now(io, .awake);
        const logits = if (made == 0)
            try runner.draftStep(0, token, pos, .last_hidden)
        else
            try runner.draftStep(0, token, pos + made, .chained);
        stat.add(time.elapsedNs(t0, Io.Clock.Timestamp.now(io, .awake)));
        sampler.checkLogits(logits) catch break;
        token = sampler.greedy(logits);
        out[made] = token;
    }

    std.debug.assert(made <= out.len);
    std.debug.assert(stat.count - count_in >= made);
    return made;
}

/// Commit the first `matched` draft rows of a draft round that failed. The error of the draft
/// round goes to the caller, so a failure here can only go to the log.
fn commitAfterError(runner: anytype, matched: u32) void {
    std.debug.assert(matched <= limits.max_draft_rows);

    runner.commitDrafts(0, matched) catch |err| {
        log.err("the commit of a failed draft round failed: {s}", .{@errorName(err)});
    };
}

/// The id that the runner takes for the emitted token `index`: `pick`, or the id of its `feedFor`.
fn feedFor(runner: anytype, index: u32, pick: u32) u32 {
    if (comptime @hasDecl(Pointee(@TypeOf(runner)), "feedFor")) return runner.feedFor(index, pick);
    return pick;
}

/// True when the runner type declares the draft entries.
fn hasDrafts(comptime T: type) bool {
    return @hasDecl(Pointee(T), "draftStep") and @hasDecl(Pointee(T), "commitDrafts");
}

/// Greedy argmax with its wall time folded into `stat`. A row with a NaN, a +inf, or no finite
/// logit ends the turn with an error, because argmax over it names no real token.
fn timedGreedy(logits: []const f32, io: Io, stat: *step_stats.Stat) sampler.Error!u32 {
    sampler.checkLogits(logits) catch |err| {
        const message = "the logits of a step hold a NaN, a +inf, or no finite value. " ++
            "A model weight can hold a non-finite value";
        switch (refusal_level) {
            .err => log.err(message, .{}),
            else => log.debug(message, .{}),
        }

        return err;
    };

    const t0 = Io.Clock.Timestamp.now(io, .awake);
    const id = sampler.greedy(logits);
    const t1 = Io.Clock.Timestamp.now(io, .awake);
    stat.add(time.elapsedNs(t0, t1));
    span.record(.sample, t0.raw, t1.raw);
    return id;
}

/// The decode host times of a runner that declares them, or null.
fn decodeHost(runner: anytype) ?*step_stats.DecodeHost {
    const R = Pointee(@TypeOf(runner));
    if (comptime @hasDecl(R, "decodeHost")) return runner.decodeHost();
    return null;
}

// -- tests ------------------------------------------------------------------

// A canned-logits runner plus a recording sink test the control loop without a model.
// Each fixed logits vector names the next token, and the recorder captures what the loop emitted.
const FakeRunner = struct {
    seq: []const []f32,
    i: usize = 0,

    fn step(self: *FakeRunner, id: u32, pos: u32) ![]f32 {
        _ = id;
        _ = pos;
        defer self.i += 1;

        return self.seq[self.i];
    }
};

const Recorder = struct {
    buf: []u32,
    n: usize = 0,

    fn onToken(self: *Recorder, id: u32) !void {
        self.buf[self.n] = id;
        self.n += 1;
    }
};

test "decode: greedy walk, EOS is emitted then ends the run (not stepped)" {
    const io = std.testing.io;
    var l0 = [_]f32{ 0, 9, 0, 0 }; // -> 1
    var l1 = [_]f32{ 0, 0, 9, 0 }; // -> 2
    var l2 = [_]f32{ 0, 0, 0, 9 }; // -> 3 (eos)
    var seq = [_][]f32{ &l1, &l2 };
    var fake: FakeRunner = .{ .seq = &seq };
    var rec_buf: [8]u32 = undefined;
    var rec: Recorder = .{ .buf = &rec_buf };
    const g = try decode(
        &fake,
        &l0,
        0,
        16,
        100,
        3,
        false,
        io,
        Io.Clock.Timestamp.now(io, .awake),
        &rec,
    );
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, rec.buf[0..rec.n]);
    try std.testing.expectEqual(@as(u32, 3), g.tokens_generated);
    try std.testing.expectEqual(@as(u32, 2), g.steps); // N - 1: the EOS is never stepped
    try std.testing.expectEqual(@as(u32, 2), g.pos_end); // stepped 1 and 2, not the EOS 3
}

test "decode: budget stop commits the last token's step" {
    const io = std.testing.io;
    var l0 = [_]f32{ 9, 0, 0, 0 }; // -> 0
    var l1 = [_]f32{ 0, 9, 0, 0 }; // -> 1
    var seq = [_][]f32{ &l1, &l1 }; // step(0)->1, then the trailing commit step
    var fake: FakeRunner = .{ .seq = &seq };
    var rec_buf: [8]u32 = undefined;
    var rec: Recorder = .{ .buf = &rec_buf };
    const g = try decode(
        &fake,
        &l0,
        0,
        2,
        100,
        99,
        false,
        io,
        Io.Clock.Timestamp.now(io, .awake),
        &rec,
    );
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, rec.buf[0..rec.n]);
    try std.testing.expectEqual(@as(u32, 2), g.tokens_generated);
    try std.testing.expectEqual(
        @as(u32, 2),
        g.steps,
    ); // N: the budget stop steps the last token too
    try std.testing.expectEqual(@as(u32, 2), g.pos_end); // both tokens stepped (KV committed)
}

test "decode: stops at the cache cap without stepping past it" {
    const io = std.testing.io;
    var l0 = [_]f32{ 0, 9, 0, 0 }; // -> 1
    var l1 = [_]f32{ 0, 0, 9, 0 }; // -> 2
    var seq = [_][]f32{&l1};
    var fake: FakeRunner = .{ .seq = &seq };
    var rec_buf: [8]u32 = undefined;
    var rec: Recorder = .{ .buf = &rec_buf };
    // pos 4, cap 5: emit 1, step (pos->5), emit 2, pos>=cap -> stop.
    const g = try decode(
        &fake,
        &l0,
        4,
        16,
        5,
        99,
        false,
        io,
        Io.Clock.Timestamp.now(io, .awake),
        &rec,
    );
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, rec.buf[0..rec.n]);
    try std.testing.expectEqual(@as(u32, 1), g.steps);
    try std.testing.expectEqual(@as(u32, 5), g.pos_end);
}

// A sink that declares `onStep` records every step the loop reports.
const StepRecorder = struct {
    tokens: u32 = 0,
    pos: [8]u32 = undefined,
    n_steps: u32 = 0,

    fn onToken(self: *StepRecorder, id: u32) !void {
        _ = id;
        self.tokens += 1;
    }

    fn onStep(self: *StepRecorder, pos: u32, ns: u64) void {
        _ = ns;
        self.pos[self.n_steps] = pos;
        self.n_steps += 1;
    }
};

test "decode: onStep fires once per step with the position the step wrote" {
    const io = std.testing.io;
    var l0 = [_]f32{ 9, 0, 0, 0 }; // -> 0
    var l1 = [_]f32{ 0, 9, 0, 0 }; // -> 1
    var l3 = [_]f32{ 0, 0, 0, 9 }; // -> 3 (eos)

    // A budget stop at N = 3 from pos 7: three steps at 7, 8, 9.
    var seq_budget = [_][]f32{ &l1, &l1, &l1 };
    var fake_budget: FakeRunner = .{ .seq = &seq_budget };
    var budget: StepRecorder = .{};
    const gb = try decode(
        &fake_budget,
        &l0,
        7,
        3,
        100,
        99,
        false,
        io,
        Io.Clock.Timestamp.now(io, .awake),
        &budget,
    );
    try std.testing.expectEqual(@as(u32, 3), gb.steps);
    try std.testing.expectEqual(gb.steps, budget.n_steps);
    try std.testing.expectEqualSlices(u32, &.{ 7, 8, 9 }, budget.pos[0..budget.n_steps]);
    try std.testing.expectEqual(@as(u32, 10), gb.pos_end);

    // An EOS stop at N = 3 from pos 2: two steps at 2 and 3, the EOS unstepped.
    var seq_eos = [_][]f32{ &l1, &l3 };
    var fake_eos: FakeRunner = .{ .seq = &seq_eos };
    var eos: StepRecorder = .{};
    const ge = try decode(
        &fake_eos,
        &l0,
        2,
        16,
        100,
        3,
        false,
        io,
        Io.Clock.Timestamp.now(io, .awake),
        &eos,
    );
    try std.testing.expectEqual(@as(u32, 3), eos.tokens);
    try std.testing.expectEqual(@as(u32, 2), ge.steps);
    try std.testing.expectEqual(ge.steps, eos.n_steps);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, eos.pos[0..eos.n_steps]);
}

// A counting runner records each prefill call, so the test sees which chunks ask for logits.
const ChunkRunner = struct {
    const calls_max = 8;

    max_seq: u32,
    prefill_batch_max: u32,
    pos: [calls_max]u32 = undefined,
    len: [calls_max]u32 = undefined,
    first_id: [calls_max]u32 = undefined,
    n_calls: usize = 0,
    n_logits: usize = 0,
    logits_call: usize = 0,
    logits: [4]f32 = .{ 0, 1, 2, 3 },

    fn record(self: *ChunkRunner, ids: []const u32, pos: u32) void {
        self.pos[self.n_calls] = pos;
        self.len[self.n_calls] = @intCast(ids.len);
        self.first_id[self.n_calls] = ids[0];
        self.n_calls += 1;
    }

    fn prefillBatch(self: *ChunkRunner, ids: []const u32, pos: u32) ![]f32 {
        self.logits_call = self.n_calls;
        self.record(ids, pos);
        self.n_logits += 1;
        return &self.logits;
    }

    fn prefillBatchNoLogits(self: *ChunkRunner, ids: []const u32, pos: u32) !void {
        self.record(ids, pos);
    }
};

test "prefillChunks: exactly the last chunk asks for logits, and the chunks tile the prompt" {
    // Each id equals its position, so a chunk shows which ids it got.
    var prompt: [12]u32 = undefined;
    for (&prompt, 0..) |*id, i| {
        id.* = @intCast(i);
    }

    const cases = [_]struct { len: usize, calls: usize, end: u32 }{
        .{ .len = 1, .calls = 1, .end = 1 },
        .{ .len = 4, .calls = 1, .end = 4 },
        .{ .len = 5, .calls = 2, .end = 5 },
        .{ .len = 8, .calls = 2, .end = 8 },
        .{ .len = 12, .calls = 3, .end = 10 },
    };
    for (cases) |c| {
        var runner: ChunkRunner = .{ .max_seq = 10, .prefill_batch_max = 4 };
        const got = try prefillChunks(&runner, prompt[0..c.len]);

        try std.testing.expectEqual(c.calls, runner.n_calls);
        try std.testing.expectEqual(@as(usize, 1), runner.n_logits);
        try std.testing.expectEqual(c.end, got.pos);
        try std.testing.expectEqual(@as(usize, 4), got.last_logits.len);
        try std.testing.expectEqual(runner.n_calls - 1, runner.logits_call);
        var next: u32 = 0;
        for (0..runner.n_calls) |i| {
            try std.testing.expectEqual(next, runner.pos[i]);
            try std.testing.expectEqual(next, runner.first_id[i]);
            try std.testing.expect(runner.len[i] >= 1 and runner.len[i] <= 4);
            next += runner.len[i];
        }

        try std.testing.expectEqual(c.end, next);
    }
}

// A runner whose next token is a hash of every committed token. A wrong commit changes the state,
// so the stream shows it. The drafts are right or random by a seeded draw.
const DraftFake = struct {
    const vocab = 6;
    const rows_max = 1 + limits.max_draft_rows;
    const runs_max = 64;
    const From = enum { last_hidden, chained };

    draft_rows_max: u32,
    max_seq: u32,
    /// The committed state and position.
    state: u64,
    pos: u32,
    prng: std.Random.DefaultPrng,
    /// The percent of drafts that equal the next token of the trunk.
    right_pct: u32,
    /// The percent of draft steps whose logits are not finite.
    nan_pct: u32,
    /// The percent of trunk states whose logits are not finite. A state sets it, so the plain
    /// twin meets the same row.
    trunk_nan_pct: u32,
    logits: [rows_max * vocab]f32 = undefined,
    draft_logits: [vocab]f32 = undefined,
    run_state: [rows_max]u64 = undefined,
    run_len: u32 = 0,
    chain: u64 = 0,
    draft_pos: u32 = 0,
    /// The first position of each verify run.
    run_pos: [runs_max]u32 = undefined,
    runs: u32 = 0,
    /// The matched count of the last commit.
    last_matched: u32 = 0,
    last_k: u32 = 0,

    fn mix(state: u64, token: u32) u64 {
        return std.hash.Wyhash.hash(state, std.mem.asBytes(&token));
    }

    fn next(state: u64) u32 {
        return @intCast((state >> 32) % vocab);
    }

    fn oneHot(out: []f32, token: u32) void {
        @memset(out, 0);
        out[token] = 9;
    }

    fn trunkRow(self: *const DraftFake, out: []f32, state: u64) void {
        if (state % 100 < self.trunk_nan_pct) {
            @memset(out, std.math.nan(f32));
            return;
        }

        oneHot(out, next(state));
    }

    fn step(self: *DraftFake, id: u32, pos: u32) ![]f32 {
        std.debug.assert(self.run_len == 0);
        std.debug.assert(pos == self.pos);

        self.state = mix(self.state, id);
        self.pos += 1;
        self.trunkRow(self.logits[0..vocab], self.state);
        return self.logits[0..vocab];
    }

    fn stepBatch(self: *DraftFake, rows: []const StepRow) !void {
        _ = try step_row.validateRows(rows, 1, rows_max, self.max_seq);
        std.debug.assert(rows.len - 1 <= self.draft_rows_max);
        std.debug.assert(self.run_len == 0);
        std.debug.assert(rows[0].pos == self.pos);
        std.debug.assert(!rows[0].draft);

        var state = self.state;
        for (rows, 0..) |r, i| {
            state = mix(state, r.token);
            self.run_state[i] = state;
            self.trunkRow(self.logits[i * vocab ..][0..vocab], state);
        }

        self.run_len = @intCast(rows.len);
        self.run_pos[self.runs] = rows[0].pos;
        self.runs += 1;
    }

    fn commitDrafts(self: *DraftFake, slot: u32, matched: u32) !void {
        std.debug.assert(slot == 0);
        std.debug.assert(matched < self.run_len);

        self.state = self.run_state[matched];
        self.pos += matched + 1;
        self.last_k = self.run_len - 1;
        self.last_matched = matched;
        self.run_len = 0;
    }

    fn draftStep(self: *DraftFake, slot: u32, token: u32, pos: u32, from: From) ![]f32 {
        std.debug.assert(slot == 0);
        std.debug.assert(self.run_len == 0);
        std.debug.assert(pos < self.max_seq);

        switch (from) {
            .last_hidden => {
                std.debug.assert(pos == self.pos);
                self.chain = mix(self.state, token);
            },
            .chained => {
                std.debug.assert(pos == self.draft_pos + 1);
                self.chain = mix(self.chain, token);
            },
        }

        self.draft_pos = pos;
        const random = self.prng.random();
        if (random.uintLessThan(u32, 100) < self.nan_pct) {
            @memset(&self.draft_logits, std.math.nan(f32));
            return &self.draft_logits;
        }

        const right = random.uintLessThan(u32, 100) < self.right_pct;
        const token_out = if (right) next(self.chain) else random.uintLessThan(u32, vocab);
        oneHot(&self.draft_logits, token_out);
        return &self.draft_logits;
    }
};

// A sink that records the stream and the step positions, and fails at the token `fail_at`.
const StreamRecorder = struct {
    const len_max = 64;

    fail_at: u32,
    ids: [len_max]u32 = undefined,
    n: u32 = 0,
    step_pos: [len_max]u32 = undefined,
    n_steps: u32 = 0,

    fn onToken(self: *StreamRecorder, id: u32) !void {
        if (self.n == self.fail_at) return error.SinkFailed;

        self.ids[self.n] = id;
        self.n += 1;
    }

    fn onStep(self: *StreamRecorder, pos: u32, ns: u64) void {
        _ = ns;
        self.step_pos[self.n_steps] = pos;
        self.n_steps += 1;
    }
};

const property_seeds = 24000;

test "decode: a draft loop gives the stream, pos_end, steps, and state of the plain loop" {
    const io = std.testing.io;
    const eos_id = 3;
    const n_rows = 1 + limits.max_draft_rows;
    // A matched count of `m` with `k` drafts at an EOS stop counts in `eos_at[k][m]`.
    var eos_at = std.mem.zeroes([n_rows][n_rows]u32);
    // Failures at a verify row past the first, by a trunk row that is not finite or by the sink.
    var nan_late: u32 = 0;
    var sink_late: u32 = 0;

    var seed: u64 = 0;
    while (seed < property_seeds) : (seed += 1) {
        var prng: std.Random.DefaultPrng = .init(seed);
        const random = prng.random();
        const pos_in = random.uintLessThan(u32, 5);
        const max_seq = pos_in + 1 + random.uintLessThan(u32, 40);
        const max_tokens = random.uintLessThan(u32, 40);
        // Every second seed takes right drafts and no failure, so an EOS stop meets every
        // offset of every draft count many times.
        const full = seed % 2 == 0;
        const ignore_eos = !full and random.uintLessThan(u32, 4) == 0;
        const state0 = random.int(u64);
        const draft_max = 1 + random.uintLessThan(u32, limits.max_draft_rows);
        // Drafts are advisory: a wrong or random chain changes the count of draft rounds only.
        const right_pcts = [_]u32{ 0, 50, 90, 100 };
        const right_pct = if (full) 100 else right_pcts[random.uintLessThan(usize, 4)];
        const nan_pct = if (full) 0 else ([_]u32{ 0, 0, 10 })[random.uintLessThan(usize, 3)];
        const trunk_nan_pcts = [_]u32{ 0, 0, 0, 5 };
        const trunk_nan_pct = if (full) 0 else trunk_nan_pcts[random.uintLessThan(usize, 4)];
        const fail_at = if (!full and random.uintLessThan(u32, 4) == 0)
            random.uintLessThan(u32, 40)
        else
            std.math.maxInt(u32);

        var plain: DraftFake = .{
            .draft_rows_max = 0,
            .max_seq = max_seq,
            .state = state0,
            .pos = pos_in,
            .prng = .init(seed +% 1),
            .right_pct = right_pct,
            .nan_pct = nan_pct,
            .trunk_nan_pct = trunk_nan_pct,
        };
        var fake = plain;
        fake.draft_rows_max = draft_max;
        var l0: [DraftFake.vocab]f32 = undefined;
        DraftFake.oneHot(&l0, DraftFake.next(state0));

        var want: StreamRecorder = .{ .fail_at = fail_at };
        const t0 = Io.Clock.Timestamp.now(io, .awake);
        const gp = decode(
            &plain,
            &l0,
            pos_in,
            max_tokens,
            max_seq,
            eos_id,
            ignore_eos,
            io,
            t0,
            &want,
        );
        var got: StreamRecorder = .{ .fail_at = fail_at };
        const gd = decode(
            &fake,
            &l0,
            pos_in,
            max_tokens,
            max_seq,
            eos_id,
            ignore_eos,
            io,
            t0,
            &got,
        );

        // The stream and the committed state hold for a stop and for a failure alike.
        try std.testing.expectEqualSlices(u32, want.ids[0..want.n], got.ids[0..got.n]);
        try std.testing.expectEqual(plain.state, fake.state);
        try std.testing.expectEqual(plain.pos, fake.pos);
        try std.testing.expectEqual(@as(u32, 0), fake.run_len);
        try std.testing.expectEqual(fake.runs, got.n_steps);
        try std.testing.expectEqualSlices(
            u32,
            fake.run_pos[0..fake.runs],
            got.step_pos[0..got.n_steps],
        );
        for (want.step_pos[0..want.n_steps], 0..) |p, i| {
            try std.testing.expectEqual(pos_in + @as(u32, @intCast(i)), p);
        }

        const want_ok = gp catch |want_err| {
            try std.testing.expectError(want_err, gd);
            if (fake.last_matched >= 1) {
                switch (want_err) {
                    error.NonFiniteLogits => nan_late += 1,
                    error.SinkFailed => sink_late += 1,
                    else => {},
                }
            }

            continue;
        };
        const got_ok = try gd;
        try std.testing.expectEqual(want_ok.tokens_generated, got_ok.tokens_generated);
        try std.testing.expectEqual(want_ok.steps, got_ok.steps);
        try std.testing.expectEqual(want_ok.pos_end, got_ok.pos_end);
        try std.testing.expectEqual(got_ok.pos_end, fake.pos);
        try std.testing.expectEqual(want_ok.steps, want.n_steps);
        try std.testing.expectEqual(@as(u64, 0), want_ok.draft.draft_rounds);

        const counts = got_ok.draft;
        try std.testing.expect(counts.matched <= counts.drafts);
        var matched_sum: u64 = 0;
        for (counts.matched_at) |c| {
            matched_sum += c;
        }

        try std.testing.expectEqual(counts.matched, matched_sum);
        // Each draft round steps `1 + matched` positions, and the token cap adds one plain step.
        const draft_round_steps = counts.draft_rounds + counts.matched;
        try std.testing.expect(draft_round_steps <= got_ok.steps);
        try std.testing.expect(got_ok.steps <= draft_round_steps + 1);

        const n = got_ok.tokens_generated;
        const eos_stop = n > 0 and !ignore_eos and got.ids[n - 1] == eos_id;
        if (eos_stop and counts.draft_rounds > 0) {
            eos_at[fake.last_k][fake.last_matched] += 1;
        }
    }

    // The EOS stop came at every offset of a draft round, for every draft count, 50 times at least.
    var eos_min: u32 = std.math.maxInt(u32);
    for (0..n_rows) |k| {
        for (0..k + 1) |m| {
            eos_min = @min(eos_min, eos_at[k][m]);
        }
    }

    try std.testing.expect(eos_min >= 50);
    try std.testing.expect(nan_late >= 1);
    try std.testing.expect(sink_late >= 1);
}
