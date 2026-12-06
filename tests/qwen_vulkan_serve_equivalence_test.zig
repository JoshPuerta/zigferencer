//! Batching gate for the qwen fused runner on the GPU. The greedy token streams that the multi-slot
//! `stepBatch` produces must equal the reference streams of the CPU runner exactly.
//!
//! Equality. Greedy tokens are exact across backends. The per-kernel numerics stay under the
//! tolerance each kernel declares.
//!
//! Batched decode. Two sessions decode interleaved through `Sessions(QwenFused)`. This drives
//! the same-slot runs of chunked prefill through the per-run GDN dispatches and the per-row rope
//! and attention. The test then clones one session. The fork must continue the stream of its
//! source, which pins the device-side slot copy.
//!
//! Residency. One physical VRAM slot carries two logical sessions. The residency layer evicts the
//! KV and the GDN recurrent state of one session to a RAM blob and restores the other on every
//! interleaved step. This is the worst-case thrash, and the streams must still match the CPU
//! reference, because a faithful swap is invisible at the boundary. The layer drives the real fused
//! runner.
//!
//! Prefix restore. This is the prefix-cache path of the serve scheduler. A cold session feeds the
//! whole prompt. A warm session restores the first `n` rows from a blob and prefills the one-token
//! suffix only. The qwen blob holds the recurrent state and the conv ring of every GDN layer beside
//! the KV rows. Both are point-in-time, so the restore is faithful only at the position of the
//! snapshot. Warm must equal cold. The batched decode test already pins the GPU stream against the
//! CPU reference, so this test does not repeat it.
//!
//! Verify-run shape. A run of same-slot rows with logits on every row, in one `stepBatch`, must
//! give each row the logits bytes of a single `step`, up to the per-row matvec bound. One row
//! past the bound records the match count and never fails.
//!
//! Middle chunks. A prefill chunk that a later chunk follows records no head. The last chunk
//! then reads nothing that the head wrote, so its logits equal those of a prefill whose every
//! chunk records the head, bit for bit.
//!
//! The verify-run tests open their context through `vulkan_device.zig`, so the environment can
//! select the software device.
//!
//! The Qwen3.5-2B fixture comes from `test_fixtures.path`. The tests return `error.SkipZigTest`
//! without a Vulkan device.

const std = @import("std");
const zigferencer = @import("zigferencer");
const test_policy = @import("test_policy.zig");
const vulkan_device = @import("vulkan_device.zig");
const loader = zigferencer.loader;
const vocab_mod = zigferencer.vocab;
const bpe = zigferencer.bpe;
const QwenCpu = zigferencer.family.Of(.qwen35).Cpu;
const Sessions = zigferencer.session.Sessions;
const Residency = zigferencer.serve_residency.Residency;
const limits = zigferencer.limits;
const vulkan_ctx = zigferencer.vulkan_ctx;
const QwenFused = zigferencer.family.Of(.qwen35).Fused;

// -- fixtures ---------------------------------------------------------------

const prompts = [_][]const u8{ "The dragon flew over", "Tell me a story about" };
const n_decode: usize = 11;
const n_tokens = n_decode + 1;

const Stream = struct { tokens: [n_tokens]u32 };

/// Build the plan for the fused runner: `n_slots` slots, the narrower test
/// window past one slot, and no device budget.
fn fusedPlan(
    loaded: *const loader.Loaded,
    n_slots: u32,
    kv_dtype: zigferencer.dtype.KvDtype,
) !zigferencer.kv_budget.KvPlan {
    return fusedPlanBatch(loaded, n_slots, n_slots, kv_dtype);
}

/// `fusedPlan` with its own decode batch. The batch caps at `limits.max_batch`, so a plan with
/// more slots than that needs a batch of its own.
fn fusedPlanBatch(
    loaded: *const loader.Loaded,
    n_slots: u32,
    batch: u32,
    kv_dtype: zigferencer.dtype.KvDtype,
) !zigferencer.kv_budget.KvPlan {
    const fakes = zigferencer.test_fakes;
    const window = if (n_slots <= 1) fakes.test_window else fakes.test_serve_window;
    return zigferencer.kv_budget.kvPlan(
        QwenFused.kvCaps(
            loaded,
            limits.contextCeiling(loaded.card.context_length, null),
            0,
            .other,
            n_slots,
            kv_dtype,
        ),
        QwenFused.kvCostModel(loaded.card, kv_dtype),
        .{
            .window = @min(loaded.card.context_length, window),
            .slots = n_slots,
            .batch = batch,
        },
    );
}

fn batchedDecodeGate(kv_dtype: zigferencer.dtype.KvDtype) !void {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const fixture = try zigferencer.test_fixtures.path(arena, "Qwen3.5-2B-Q8_0");

    var loaded = try loader.load(io, arena, fixture);
    defer loaded.close();

    var v = try vocab_mod.buildFromParsed(arena, loaded.parsed);
    var prompt_ids: [prompts.len][]const u32 = undefined;
    for (prompts, 0..) |p, i| {
        prompt_ids[i] = try bpe.encodeAlloc(&v, arena, p, true);
    }

    // -- cpu reference: each prompt alone on the batched CPU runner ---------
    var reference: [prompts.len]Stream = undefined;
    for (prompt_ids, 0..) |ids, p| {
        var cpu_pool: test_policy.Pool = undefined;
        try test_policy.startPool(&cpu_pool, io, test_policy.policy());
        defer cpu_pool.deinit();

        var runner = try QwenCpu.init(arena, &loaded, .{
            .plan = zigferencer.kv_budget.pinned(1, zigferencer.test_fakes.test_window),
            .max_rows = 0,
            .pool = &cpu_pool,
            .policy = test_policy.policy(),
            .kv_dtype = kv_dtype,
        });
        var pool = try Sessions(QwenCpu).init(arena, &runner);
        const sid = try pool.create(0, .{});
        reference[p].tokens[0] = (try pool.feed(sid, ids, true)).?;
        for (1..n_tokens) |k| {
            var out: [1]u32 = undefined;
            try pool.decodeBatch(&.{sid}, &out);
            reference[p].tokens[k] = out[0];
        }
    }

    // -- gpu run: both sessions interleaved on one 3-slot fused runner ------
    const ctxp = try arena.create(vulkan_ctx.Context);
    ctxp.* = vulkan_ctx.Context.init(arena, .{}) catch return error.SkipZigTest;
    defer ctxp.deinit();

    const fused = QwenFused.init(
        gpa,
        ctxp,
        &loaded,
        try fusedPlan(&loaded, 3, kv_dtype),
        kv_dtype,
    ) catch
        return error.SkipZigTest;
    defer fused.deinit();

    var pool = try Sessions(QwenFused).init(arena, fused);

    var sids: [prompts.len]u32 = undefined;
    for (prompt_ids, 0..) |ids, p| {
        sids[p] = try pool.create(0, .{});
        const first = (try pool.feed(sids[p], ids, true)).?;
        try std.testing.expectEqual(reference[p].tokens[0], first);
    }

    // Each tick evicts slot 1, corrupts it with the state of slot 0, and restores the blob.
    // One buffer holds the widest blob, and each round slices it to the committed rows.
    const blob_max = try arena.alloc(u8, @intCast(fused.evictSlotBytesFor(fused.max_seq)));
    for (1..n_tokens) |k| {
        const rows = pool.posOf(sids[1]);
        const blob = blob_max[0..@intCast(fused.evictSlotBytesFor(rows))];
        try fused.evictSlot(1, rows, blob);
        try fused.cloneSlotState(0, 1, rows); // corrupt slot 1
        try fused.restoreSlot(1, rows, blob); // must fully undo it
        var out: [prompts.len]u32 = undefined;
        try pool.decodeBatch(&sids, &out);
        for (0..prompts.len) |p| {
            try std.testing.expectEqual(reference[p].tokens[k], out[p]);
        }
    }

    // -- clone: the fork and its source continue identically ----------------
    // The pair must emit the same token every tick. A missed state region diverges them.
    const target = try pool.clone(sids[0], 0, .{});
    var pair: [2]u32 = undefined;
    for (0..4) |_| {
        try pool.decodeBatch(&.{ sids[0], target }, &pair);
        try std.testing.expectEqual(pair[0], pair[1]);
    }
}

/// The rows of one chunk of the middle-chunk test.
const chunk_rows: usize = 2;

/// Prefill `ids` on slot 0 in chunks of `chunk_rows`, and return the logits of the last chunk.
fn prefillInChunks(
    fused: *QwenFused,
    ids: []const u32,
    head: enum { every_chunk, last_chunk },
) ![]f32 {
    var pos: usize = 0;
    while (pos + chunk_rows < ids.len) : (pos += chunk_rows) {
        const chunk = ids[pos..][0..chunk_rows];
        switch (head) {
            .every_chunk => _ = try fused.prefillBatch(chunk, @intCast(pos)),
            .last_chunk => try fused.prefillBatchNoLogits(chunk, @intCast(pos)),
        }
    }

    return fused.prefillBatch(ids[pos..], @intCast(pos));
}

/// The logits of one decode row stepped alone, and of the same row in a step of `rows` rows.
const MixedLogits = struct { alone: []f32, mixed: []f32 };

/// Prefill `ids` on slot 0, clone it to slot 1, and step one decode row of slot 0 alone. Then step
/// `rows - 1` prompt rows of slot 2 and the same decode row on slot 1 in one step.
fn mixedStepLogits(
    arena: std.mem.Allocator,
    fused: *QwenFused,
    ids: []const u32,
    rows: u32,
) !MixedLogits {
    std.debug.assert(rows >= 2);
    const vocab_size = fused.card.vocab_size;
    try fused.resetSlotState(0);
    const token = zigferencer.sampler.greedy(try fused.prefillBatch(ids, 0));
    const pos: u32 = @intCast(ids.len);
    try fused.cloneSlotState(0, 1, pos);
    try fused.resetSlotState(2);

    try fused.stepBatch(&.{.{ .slot = 0, .token = token, .pos = pos, .want_logits = true }});
    const alone = try arena.dupe(f32, fused.logits[0..vocab_size]);

    const step = try arena.alloc(zigferencer.step_row.StepRow, rows);
    for (step[0 .. rows - 1], 0..) |*row, i| {
        row.* = .{ .slot = 2, .token = ids[i % ids.len], .pos = @intCast(i), .want_logits = false };
    }
    step[rows - 1] = .{ .slot = 1, .token = token, .pos = pos, .want_logits = true };
    try fused.stepBatch(step);
    const mixed = try arena.dupe(f32, fused.logits[0..vocab_size]);
    return .{ .alone = alone, .mixed = mixed };
}

/// The logits of one decode row stepped alone, and of the same row on two clones in one step.
const PairLogits = struct { alone: []f32, pair: []f32 };

/// Prefill `ids` on slot 0 and clone it to slots 1 and 2. Step one decode row of slot 0 alone, then
/// the same row on slots 1 and 2 in one step with both logits rows.
fn pairStepLogits(arena: std.mem.Allocator, fused: *QwenFused, ids: []const u32) !PairLogits {
    const vocab_size = fused.card.vocab_size;
    try fused.resetSlotState(0);
    const token = zigferencer.sampler.greedy(try fused.prefillBatch(ids, 0));
    const pos: u32 = @intCast(ids.len);
    try fused.cloneSlotState(0, 1, pos);
    try fused.cloneSlotState(0, 2, pos);

    try fused.stepBatch(&.{.{ .slot = 0, .token = token, .pos = pos, .want_logits = true }});
    const alone = try arena.dupe(f32, fused.logits[0..vocab_size]);

    try fused.stepBatch(&.{
        .{ .slot = 1, .token = token, .pos = pos, .want_logits = true },
        .{ .slot = 2, .token = token, .pos = pos, .want_logits = true },
    });
    const pair = try arena.dupe(f32, fused.logits[0 .. 2 * vocab_size]);
    return .{ .alone = alone, .pair = pair };
}

// -- tests ------------------------------------------------------------------

test "qwen GPU batched decode matches the CPU reference streams (greedy, exact)" {
    try batchedDecodeGate(.f32);
}

test "qwen GPU batched decode at kv f16 matches the f16 CPU reference" {
    // KV bytes differ across backends by design, so the gate reads tokens and never cache bits.
    try batchedDecodeGate(.f16);
}

test "qwen GPU residency over-subscription: 2 sessions, 1 VRAM slot, streams match" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const fixture = try zigferencer.test_fixtures.path(arena, "Qwen3.5-2B-Q8_0");

    var loaded = try loader.load(io, arena, fixture);
    defer loaded.close();

    var v = try vocab_mod.buildFromParsed(arena, loaded.parsed);
    var prompt_ids: [prompts.len][]const u32 = undefined;
    for (prompts, 0..) |p, i| {
        prompt_ids[i] = try bpe.encodeAlloc(&v, arena, p, true);
    }

    // CPU reference: each prompt alone.
    var reference: [prompts.len]Stream = undefined;
    for (prompt_ids, 0..) |ids, p| {
        var cpu_pool: test_policy.Pool = undefined;
        try test_policy.startPool(&cpu_pool, io, test_policy.policy());
        defer cpu_pool.deinit();

        var runner = try QwenCpu.init(arena, &loaded, .{
            .plan = zigferencer.kv_budget.pinned(1, zigferencer.test_fakes.test_window),
            .max_rows = 0,
            .pool = &cpu_pool,
            .policy = test_policy.policy(),
            .kv_dtype = .f32,
        });
        var pool = try Sessions(QwenCpu).init(arena, &runner);
        const sid = try pool.create(0, .{});
        reference[p].tokens[0] = (try pool.feed(sid, ids, true)).?;
        for (1..n_tokens) |k| {
            var out: [1]u32 = undefined;
            try pool.decodeBatch(&.{sid}, &out);
            reference[p].tokens[k] = out[0];
        }
    }

    // Two logical sessions share one VRAM slot.
    const ctxp = try arena.create(vulkan_ctx.Context);
    ctxp.* = vulkan_ctx.Context.init(arena, .{}) catch return error.SkipZigTest;
    defer ctxp.deinit();

    const fused = QwenFused.init(
        gpa,
        ctxp,
        &loaded,
        try fusedPlan(&loaded, 1, .f32),
        .f32,
    ) catch
        return error.SkipZigTest;
    defer fused.deinit();

    var sessions = try Sessions(QwenFused).init(arena, fused);
    var res = try Residency(
        Sessions(QwenFused),
    ).init(arena, gpa, &sessions, 2, null);
    defer res.deinit();

    var sids: [prompts.len]u32 = undefined;
    for (prompt_ids, 0..) |ids, p| {
        sids[p] = try res.create(0, .{});
        const first = (try res.feed(sids[p], ids, true)).?; // the second feed evicts the first
        try std.testing.expectEqual(reference[p].tokens[0], first);
    }

    for (1..n_tokens) |k| {
        for (0..prompts.len) |p| {
            var out: [1]u32 = undefined;
            try res.decodeBatch(&.{sids[p]}, &out); // one slot: a swap each step
            try std.testing.expectEqual(reference[p].tokens[k], out[0]);
        }
    }

    res.destroy(sids[0]);
    res.destroy(sids[1]);
}

test "qwen GPU prefix restore: a warm-restored prefix continues bit-exactly" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const fixture = try zigferencer.test_fixtures.path(arena, "Qwen3.5-2B-Q8_0");

    var loaded = try loader.load(io, arena, fixture);
    defer loaded.close();

    var v = try vocab_mod.buildFromParsed(arena, loaded.parsed);
    const ids = try bpe.encodeAlloc(&v, arena, prompts[0], true);
    std.debug.assert(ids.len >= 2); // the split needs a prefix row and a suffix row
    const n: u32 = @intCast(ids.len - 1);

    const ctxp = try arena.create(vulkan_ctx.Context);
    ctxp.* = vulkan_ctx.Context.init(arena, .{}) catch return error.SkipZigTest;
    defer ctxp.deinit();

    const fused = QwenFused.init(
        gpa,
        ctxp,
        &loaded,
        try fusedPlan(&loaded, 2, .f32),
        .f32,
    ) catch
        return error.SkipZigTest;
    defer fused.deinit();

    var pool = try Sessions(QwenFused).init(arena, fused);

    // Cold: feed the prefix without logits, snapshot those rows, then feed the suffix.
    var cold_stream: Stream = undefined;
    const cold = try pool.create(0, .{});
    _ = try pool.feed(cold, ids[0..n], false);
    const blob = try arena.alloc(u8, @intCast(pool.snapshotBytesFor(n)));
    try pool.snapshotPrefix(cold, n, blob);
    cold_stream.tokens[0] = (try pool.feed(cold, ids[n..], true)).?;
    const cold_pos = pool.posOf(cold);
    for (1..n_tokens) |k| {
        var out: [1]u32 = undefined;
        try pool.decodeBatch(&.{cold}, &out);
        cold_stream.tokens[k] = out[0];
    }

    // Warm: a fresh session seeded from the blob, then the identical suffix.
    var warm_stream: Stream = undefined;
    const warm = try pool.create(0, .{});
    try pool.restorePrefix(warm, n, blob);
    warm_stream.tokens[0] = (try pool.feed(warm, ids[n..], true)).?;
    try std.testing.expectEqual(cold_pos, pool.posOf(warm));
    for (1..n_tokens) |k| {
        var out: [1]u32 = undefined;
        try pool.decodeBatch(&.{warm}, &out);
        warm_stream.tokens[k] = out[0];
    }

    try std.testing.expectEqualSlices(u32, &cold_stream.tokens, &warm_stream.tokens);
}

test "qwen GPU middle prefill chunks: a chunk with no head leaves the last logits bit-equal" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const fixture = try zigferencer.test_fixtures.path(arena, "Qwen3.5-2B-Q8_0");

    var loaded = try loader.load(io, arena, fixture);
    defer loaded.close();

    var v = try vocab_mod.buildFromParsed(arena, loaded.parsed);
    const ids = try bpe.encodeAlloc(&v, arena, prompts[1], true);
    std.debug.assert(ids.len > 2 * chunk_rows); // at least two middle chunks

    const ctxp = try arena.create(vulkan_ctx.Context);
    ctxp.* = vulkan_ctx.Context.init(arena, .{}) catch return error.SkipZigTest;
    defer ctxp.deinit();

    const fused = QwenFused.init(gpa, ctxp, &loaded, try fusedPlan(&loaded, 1, .f32), .f32) catch
        return error.SkipZigTest;
    defer fused.deinit();

    // Every chunk with its head, then the same chunks with no head on the middle ones.
    const with_head = try arena.dupe(f32, try prefillInChunks(fused, ids, .every_chunk));
    try fused.resetSlotState(0);
    const last_only = try prefillInChunks(fused, ids, .last_chunk);
    try std.testing.expectEqualSlices(
        u32,
        std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(with_head)),
        std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(last_only)),
    );
}

test "qwen GPU mixed step: a decode row keeps its one-row logits up to the per-row bound" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const fixture = try zigferencer.test_fixtures.path(arena, "Qwen3.5-2B-Q8_0");

    var loaded = try loader.load(io, arena, fixture);
    defer loaded.close();

    var v = try vocab_mod.buildFromParsed(arena, loaded.parsed);
    const ids = try bpe.encodeAlloc(&v, arena, prompts[0], true);

    const ctxp = try arena.create(vulkan_ctx.Context);
    ctxp.* = vulkan_ctx.Context.init(arena, .{}) catch return error.SkipZigTest;
    defer ctxp.deinit();

    const fused = QwenFused.init(gpa, ctxp, &loaded, try fusedPlan(&loaded, 3, .f32), .f32) catch
        return error.SkipZigTest;
    defer fused.deinit();

    // Up to the bound of the driver, each row of a step takes the one-row matvec.
    const bound = limits.rowMatvecMax(ctxp.driver);
    for ([_]u32{ 2, bound }) |rows| {
        if (rows < 2) continue;
        const got = try mixedStepLogits(arena, fused, ids, rows);
        try std.testing.expectEqualSlices(
            u32,
            std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got.alone)),
            std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got.mixed)),
        );
    }

    // One row past the bound takes the batch kernel, so only the greedy token must match.
    const past = try mixedStepLogits(arena, fused, ids, bound + 1);
    const sampler = zigferencer.sampler;
    try std.testing.expectEqual(sampler.greedy(past.alone), sampler.greedy(past.mixed));

    // Two decode rows with logits run the lm_head over two rows, the main serve shape.
    if (bound < 2) return;
    const two = try pairStepLogits(arena, fused, ids);
    const vocab_size = fused.card.vocab_size;
    for (0..2) |r| {
        const logits = two.pair[r * vocab_size ..][0..vocab_size];
        try std.testing.expectEqualSlices(
            u32,
            std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(two.alone)),
            std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(logits)),
        );
    }
}

// -- verify-run shape: same-slot rows with logits ---------------------------

/// The slots of the verify-run tests: slot 0 steps one token at a time, slot 1 takes the batch
/// run, and slot 2 holds the prefilled base. `logit_rows_max` is `max_batch + 1` rows here, which
/// covers the longest run of the tests.
const run_slots: u32 = 10;
const run_rows_max: u32 = 9;

fn bitsEqual(a: []const f32, b: []const f32) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
}

/// The base state of the verify-run tests: the prompt prefilled on slot 0 and copied to slot 2.
fn prefillBase(fused: *QwenFused, ids: []const u32) !struct { token: u32, pos: u32 } {
    try fused.resetSlotState(0);
    const token = zigferencer.sampler.greedy(try fused.prefillBatch(ids, 0));
    const pos: u32 = @intCast(ids.len);
    try fused.cloneSlotState(0, 2, pos);
    return .{ .token = token, .pos = pos };
}

test "qwen GPU one-row stepBatch: the logits bytes equal those of step" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const fixture = try zigferencer.test_fixtures.path(arena, "Qwen3.5-2B-Q8_0");

    var loaded = try loader.load(io, arena, fixture);
    defer loaded.close();

    var v = try vocab_mod.buildFromParsed(arena, loaded.parsed);
    const ids = try bpe.encodeAlloc(&v, arena, prompts[0], true);

    const ctxp = try arena.create(vulkan_ctx.Context);
    ctxp.* = try vulkan_device.openContext(arena);
    defer ctxp.deinit();

    const fused = QwenFused.init(
        gpa,
        ctxp,
        &loaded,
        try fusedPlanBatch(&loaded, run_slots, limits.max_batch, .f32),
        .f32,
    ) catch return error.SkipZigTest;
    defer fused.deinit();

    const vocab_size = fused.card.vocab_size;
    const base = try prefillBase(fused, ids);
    try fused.cloneSlotState(2, 1, base.pos);

    const single = try arena.dupe(f32, try fused.step(base.token, base.pos));
    try fused.stepBatch(&.{
        .{ .slot = 1, .token = base.token, .pos = base.pos, .want_logits = true },
    });
    try std.testing.expect(bitsEqual(single, fused.logits[0..vocab_size]));
}

test "qwen GPU same-slot run with logits on every row: each row equals a single step" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const fixture = try zigferencer.test_fixtures.path(arena, "Qwen3.5-2B-Q8_0");

    var loaded = try loader.load(io, arena, fixture);
    defer loaded.close();

    var v = try vocab_mod.buildFromParsed(arena, loaded.parsed);
    const ids = try bpe.encodeAlloc(&v, arena, prompts[0], true);

    const ctxp = try arena.create(vulkan_ctx.Context);
    ctxp.* = try vulkan_device.openContext(arena);
    defer ctxp.deinit();

    const fused = QwenFused.init(
        gpa,
        ctxp,
        &loaded,
        try fusedPlanBatch(&loaded, run_slots, limits.max_batch, .f32),
        .f32,
    ) catch return error.SkipZigTest;
    defer fused.deinit();

    const vocab_size = fused.card.vocab_size;
    const base = try prefillBase(fused, ids);

    // The reference: one `step` for each token on slot 0. Each token is the greedy pick of the
    // row before it, so the run feeds a real continuation.
    var tokens: [run_rows_max]u32 = undefined;
    const single = try arena.alloc(f32, run_rows_max * vocab_size);
    tokens[0] = base.token;
    for (0..run_rows_max) |i| {
        const logits = try fused.step(tokens[i], base.pos + @as(u32, @intCast(i)));
        @memcpy(single[i * vocab_size ..][0..vocab_size], logits);
        if (i + 1 < run_rows_max) {
            tokens[i + 1] = zigferencer.sampler.greedy(logits);
        }
    }

    // Up to the per-row bound the run must equal the single steps. One row past the bound the
    // batch kernel takes over and rounds in another order, so that case records and never fails.
    const bound = limits.rowMatvecMax(ctxp.driver);
    std.debug.assert(bound + 1 <= run_rows_max);
    for ([_]u32{ 2, 4, bound, bound + 1 }) |n| {
        try fused.cloneSlotState(2, 1, base.pos);
        var rows: [run_rows_max]zigferencer.step_row.StepRow = undefined;
        for (rows[0..n], 0..) |*row, i| {
            row.* = .{
                .slot = 1,
                .token = tokens[i],
                .pos = base.pos + @as(u32, @intCast(i)),
                .want_logits = true,
            };
        }
        try fused.stepBatch(rows[0..n]);

        var n_equal: u32 = 0;
        for (0..n) |i| {
            const got = fused.logits[i * vocab_size ..][0..vocab_size];
            const want = single[i * vocab_size ..][0..vocab_size];
            if (bitsEqual(got, want)) {
                n_equal += 1;
            }
        }
        if (n <= bound) {
            try std.testing.expectEqual(n, n_equal);
        } else {
            std.debug.print(
                "record: {d}-row run past the bound {d}: {d} of {d} rows bit-equal\n",
                .{ n, bound, n_equal, n },
            );
        }
    }
}
