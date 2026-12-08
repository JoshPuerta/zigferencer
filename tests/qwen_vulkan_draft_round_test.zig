//! The runner invariant of a draft round on the qwen fused runner: a verify run and its commit
//! equal plain steps of the same runner type, byte for byte.
//!
//! Invariant. For every draft count `k` and every `matched` from 0 to `k`: the logits of each row
//! of the verify run equal the logits of the one-row step of that row on a twin runner. After
//! `commitDrafts(0, matched)` the trunk regions of the slot equal the regions of the twin after
//! the pending token and the first `matched` drafts. Three more steps then give equal logits.
//! Every compare of a trunk value reads bytes, so no tolerance hides a difference.
//!
//! Twin. The twin is a fused runner with drafting off. Its slot 0 steps the pending token and the
//! matched drafts through `step`, the decode entry of a run with drafting off, so it holds the
//! state of plain decode. Its slot 1 is a fork of slot 0 that steps the draft rows after the
//! matched ones. So each verify row has a one-row step to compare.
//!
//! Drafts. The grid takes each draft from a seeded generator, because the invariant holds for
//! every draft value. The stream cases run the draft loop of `generate.decode` with the drafts of
//! the next-token block and with the drafts of a `DraftSource`, which equal the plain stream at a
//! set rate. The stream and the slot must then equal those of the plain loop on a twin.
//!
//! Block. No bit of the next-token block reaches a trunk value, and its Q4_0 matrices take another
//! kernel in a step of several rows. So the test holds the block to a bound: the draft logits of
//! the fused runner stay inside `logits_bound` of the draft logits of the CPU runner at the same
//! position, for the first draft step and for a chained one.
//!
//! Picks. The CPU runner steps the committed tokens of the grid. At each one, the pick of the
//! fused runner must equal the pick of the CPU runner, unless the two best CPU logits lie inside
//! twice `logits_bound`, where a tolerance of the GPU kernels can turn the pick.
//!
//! Sequences. The window of the test file holds 64 positions, so the grid runs as several
//! sequences. Each one starts with a reset of the slot and a prefill of the prompt, which also
//! drives the reset and the prefill chunk of a runner with drafting on.
//!
//! Files. Each file is `test_gguf` at its device shape: the trunk alone, the trunk with a Q8_0
//! block, the trunk with a Q4_0 block, and the rotated twin with Q2_0 folded matrices, F32 gate
//! projections, and a Q4_0 block, the dtypes of a file with ternary weights and drafts.
//!
//! Device. `vulkan_device.zig` opens the context, on the software device when the environment
//! asks for it, and it skips the test when Vulkan cannot start.

const std = @import("std");
const zigferencer = @import("zigferencer");
const test_policy = @import("test_policy.zig");
const vulkan_device = @import("vulkan_device.zig");
const draft_rig = @import("draft_rig.zig");
const loader = zigferencer.loader;
const limits = zigferencer.limits;
const generate = zigferencer.generate;
const sampler = zigferencer.sampler;
const test_gguf = zigferencer.test_gguf;
const KvDtype = zigferencer.dtype.KvDtype;
const KvPlan = zigferencer.kv_budget.KvPlan;
const StepRow = zigferencer.step_row.StepRow;
const Context = zigferencer.vulkan_ctx.Context;
const QwenCpu = zigferencer.family.Of(.qwen35).Cpu;
const QwenFused = zigferencer.family.Of(.qwen35).Fused;
const QwenLayer = zigferencer.family.Of(.qwen35).Layer;
const Tokens = draft_rig.Tokens(48);
const DraftSource = draft_rig.DraftSource(QwenFused);
const StreamCase = draft_rig.StreamCase;
const expectBytesEqual = draft_rig.expectBytesEqual;

// -- fixtures ---------------------------------------------------------------

/// The window of every runner: the context of the test file.
const window: u32 = 64;
const vocab = test_gguf.tokens.len;
const prompt = [_]u32{ 2, 5, 3, 7, 4 };
const tail_steps: u32 = 3;
const k_max: u32 = limits.max_draft_rows;

/// The largest difference of two logits of the fused runner and of the CPU runner, as a part of
/// the largest logit. `tests/qwen_vulkan_rotation_test.zig` derives the same bound for the same
/// file shape from the tolerances of the GPU kernels.
const logits_bound: f32 = 1e-2;

const kv_dtypes = [_]KvDtype{ .f32, .f16 };

/// The file with the dtypes of a model with ternary weights and a next-token block.
const ternary_file: test_gguf.Options = .{
    .nextn_layers = 1,
    .hadamard_block = limits.hadamard_block,
    .folded_dtype = .q2_0,
    .ssm_gate_dtype = .f32,
    .shape = .device,
};

/// The files of the header, in its order.
const files = [_]test_gguf.Options{
    .{ .shape = .device },
    .{ .nextn_layers = 1, .nextn_dtype = .q8_0, .shape = .device },
    .{ .nextn_layers = 1, .nextn_dtype = .q4_0, .shape = .device },
    ternary_file,
};

comptime {
    // One sequence holds the prompt, the largest draft round with its tail, and its draft rows.
    std.debug.assert(prompt.len + k_max + 1 + tail_steps + k_max <= window);
}

/// Write the file of `options` into `tmp` and load it as a `run` boot does.
fn loadFile(
    arena: std.mem.Allocator,
    tmp: *std.testing.TmpDir,
    options: test_gguf.Options,
) !loader.Loaded {
    const io = std.testing.io;
    const built = try test_gguf.build(arena, QwenLayer, options);
    const name = "draft.gguf";
    const file = try tmp.dir.createFile(io, name, .{});
    defer file.close(io);

    var buffer: [4096]u8 = undefined;
    var w = file.writer(io, &buffer);
    try w.interface.writeAll(built.bytes);
    try w.interface.flush();

    const path = try std.fmt.allocPrint(arena, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, name });
    return loader.loadWith(io, arena, path, .{ .prefault = false, .quiet = true });
}

/// The plan of a fused runner of `n_slots` slots, with the reservations that the runner checks
/// before it allocates, and no device budget.
fn fusedPlan(loaded: *const loader.Loaded, n_slots: u32, kv_dtype: KvDtype) !KvPlan {
    const ceiling = limits.contextCeiling(loaded.card.context_length, null);
    return zigferencer.kv_budget.kvPlan(
        QwenFused.kvCaps(loaded, ceiling, 0, .other, n_slots, kv_dtype),
        QwenFused.kvCostModel(loaded.card, kv_dtype),
        .{ .window = window, .slots = n_slots, .batch = n_slots },
    );
}

/// The largest absolute value of `logits`.
fn scaleOf(logits: []const f32) f32 {
    var scale: f32 = 0;
    for (logits) |v| {
        scale = @max(scale, @abs(v));
    }

    return scale;
}

/// The logits `got` of the fused runner stay inside `logits_bound` of the logits `want` of the CPU
/// runner.
fn expectInsideBound(want: []const f32, got: []const f32, what: []const u8) !void {
    const scale = scaleOf(want);
    try std.testing.expect(scale > 0);
    for (want, got, 0..) |a, b, i| {
        if (@abs(a - b) <= logits_bound * scale) continue;

        const text = "{s}, logit {d}: cpu {e}, gpu {e}, largest {e}\n";
        std.debug.print(text, .{ what, i, a, b, scale });
        return error.DraftLogitsPastBound;
    }
}

/// The pick of `gpu` equals the pick of `cpu`, unless the two best CPU logits lie inside twice the
/// bound. It returns true when the margin held the pick to the CPU pick.
fn expectSamePick(cpu: []const f32, gpu: []const f32) !bool {
    const pick = sampler.greedy(cpu);
    var second: f32 = -std.math.inf(f32);
    for (cpu, 0..) |v, i| {
        if (i != pick) {
            second = @max(second, v);
        }
    }

    if (cpu[pick] - second <= 2 * logits_bound * scaleOf(cpu)) return false;

    try std.testing.expectEqual(pick, sampler.greedy(gpu));
    return true;
}

/// The slot `want_slot` of the twin and the slot `got_slot` of the runner with drafting on hold
/// the same trunk bytes over `n_rows` positions.
fn expectSlotsEqual(
    arena: std.mem.Allocator,
    twin: *QwenFused,
    want_slot: u32,
    drafted: *QwenFused,
    got_slot: u32,
    n_rows: u32,
) !void {
    const bytes = twin.snapshotBytes(n_rows);
    try std.testing.expectEqual(bytes, drafted.snapshotBytes(n_rows));
    const want = try arena.alloc(u8, bytes);
    const got = try arena.alloc(u8, bytes);
    try twin.evictSlot(want_slot, n_rows, want);
    try drafted.slotStateInto(got_slot, n_rows, got);
    if (std.mem.eql(u8, want, got)) return;

    const at = std.mem.indexOfDiff(u8, want, got).?;
    std.debug.print("slot bytes differ at {d} of {d}, {d} rows\n", .{ at, bytes, n_rows });
    return error.SlotDiffersFromTwin;
}

/// One sequence on a runner with drafting on, its twin, and the CPU runner.
const Rig = struct {
    arena: std.mem.Allocator,
    drafted: *QwenFused,
    twin: *QwenFused,
    cpu: *QwenCpu,
    pos: u32 = 0,
    /// The token that no step has consumed.
    pending: u32 = 0,
    /// The committed picks that the margin of the CPU logits held to the CPU pick.
    picks_held: u32 = 0,

    /// Reset slot 0 of every runner, prefill the prompt but its last token, and leave that token
    /// pending. The prefill logits of the two fused runners must hold the same bytes.
    fn start(self: *Rig) !void {
        try self.drafted.resetSlotState(0);
        try self.twin.resetSlotState(0);
        try self.cpu.resetSlotState(0);

        const head = prompt[0 .. prompt.len - 1];
        var want: [vocab]f32 = undefined;
        @memcpy(&want, (try self.twin.prefillBatch(head, 0))[0..vocab]);
        try expectBytesEqual(&want, (try self.drafted.prefillBatch(head, 0))[0..vocab]);
        _ = try self.cpu.prefillBatch(head, 0);
        self.pos = prompt.len - 1;
        self.pending = prompt[prompt.len - 1];
        try self.expectBlock();
    }

    /// Start a new sequence when the window has no room for `positions` more.
    fn ensureRoom(self: *Rig, positions: u32) !void {
        if (self.pos + positions <= window) return;

        try self.start();
        std.debug.assert(self.pos + positions <= window);
    }

    fn hasBlock(self: *const Rig) bool {
        return self.drafted.n_blocks > 0;
    }

    /// The first draft step of the next draft round, and a chained one after it, stay inside the
    /// bound of the same draft steps of the CPU runner.
    fn expectBlock(self: *Rig) !void {
        if (!self.hasBlock()) return;
        // A sequence can end at the last position of the window, where no draft step fits.
        if (self.pos >= window) return;

        const want = try self.cpu.draftStep(0, self.pending, self.pos, .last_hidden);
        const got = try self.drafted.draftStep(0, self.pending, self.pos, .last_hidden);
        try expectInsideBound(want, got, "first draft step");
        if (self.pos + 1 >= window) return;

        const draft = sampler.greedy(want);
        const want_next = try self.cpu.draftStep(0, draft, self.pos + 1, .chained);
        const got_next = try self.drafted.draftStep(0, draft, self.pos + 1, .chained);
        try expectInsideBound(want_next, got_next, "chained draft step");
    }

    /// The twin and the CPU runner step the pending token. `got` must hold the bytes of the twin
    /// logits and the pick of the CPU runner. It returns the pick.
    fn expectPlain(self: *Rig, got: []const f32) !u32 {
        const want = try self.twin.step(self.pending, self.pos);
        try expectBytesEqual(want[0..vocab], got);
        const cpu = try self.cpu.step(self.pending, self.pos);
        self.picks_held += @intFromBool(try expectSamePick(cpu, want[0..vocab]));
        self.pos += 1;
        return sampler.greedy(want[0..vocab]);
    }

    /// The tail steps after a commit. The header states what each must equal.
    fn tail(self: *Rig) !void {
        for (0..tail_steps) |_| {
            const got = try self.drafted.step(self.pending, self.pos);
            self.pending = try self.expectPlain(got[0..vocab]);
        }

        try expectSlotsEqual(self.arena, self.twin, 0, self.drafted, 0, self.pos);
        try self.expectBlock();
    }

    /// One verify run of `k` drafts from `random`, its commit of `matched` rows, and the tail
    /// steps. The header states what each part must equal.
    fn draftRound(self: *Rig, random: std.Random, k: u32, matched: u32) !void {
        std.debug.assert(matched <= k);
        std.debug.assert(k <= self.drafted.draft_rows_max);

        try self.ensureRoom(1 + k + tail_steps);
        var rows: [1 + k_max]StepRow = undefined;
        for (rows[0 .. 1 + k], 0..) |*r, i| {
            r.* = .{
                .slot = 0,
                .token = if (i == 0) self.pending else random.uintLessThan(u32, vocab),
                .pos = self.pos + @as(u32, @intCast(i)),
                .want_logits = true,
                .draft = i > 0,
            };
        }

        try self.drafted.stepBatch(rows[0 .. 1 + k]);
        var kept_pick: u32 = undefined;
        for (rows[0 .. 1 + k], 0..) |r, i| {
            const got = self.drafted.logits[i * vocab ..][0..vocab];
            errdefer std.debug.print("k {d}, matched {d}, verify row {d}\n", .{ k, matched, i });
            if (i <= matched) {
                // A kept row: the twin and the CPU runner step it on slot 0.
                self.pending = r.token;
                kept_pick = try self.expectPlain(got);
                continue;
            }

            // A dropped row: the twin steps it on a fork of slot 0.
            if (i == matched + 1) {
                try self.twin.cloneSlotState(0, 1, r.pos);
            }

            var row = r;
            row.slot = 1;
            row.draft = false;
            try self.twin.stepBatch(&.{row});
            try expectBytesEqual(self.twin.logits[0..vocab], got);
        }

        try self.drafted.commitDrafts(0, matched);
        self.pending = kept_pick;
        try expectSlotsEqual(self.arena, self.twin, 0, self.drafted, 0, self.pos);
        if (self.hasBlock()) {
            try std.testing.expectEqual(matched, self.drafted.hidden_index[0]);
        }

        try self.expectBlock();
        try self.tail();
    }
};

/// The grid of the header on the file of `options`: every draft count of `counts` with every
/// matched count.
fn expectGrid(options: test_gguf.Options, kv_dtype: KvDtype, counts: []const u32) !void {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const ctxp = try arena.create(Context);
    ctxp.* = try vulkan_device.openContext(arena);
    defer ctxp.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var loaded = try loadFile(arena, &tmp, options);
    defer loaded.close();

    var pool: test_policy.Pool = undefined;
    try test_policy.startPool(&pool, io, test_policy.policy());
    defer pool.deinit();

    const has_block = options.nextn_layers > 0;
    var cpu = try QwenCpu.init(arena, &loaded, .{
        .plan = zigferencer.kv_budget.pinned(1, window),
        .max_rows = prompt.len,
        .pool = &pool,
        .policy = test_policy.policy(),
        .kv_dtype = kv_dtype,
        .draft_rows_max = if (has_block) k_max else 0,
    });
    const twin_plan = try fusedPlan(&loaded, 2, kv_dtype);
    const twin = try QwenFused.init(gpa, ctxp, &loaded, twin_plan, kv_dtype);
    defer twin.deinit();

    const plan = try fusedPlan(&loaded, 1, kv_dtype);
    const drafted = try QwenFused.initDrafts(gpa, ctxp, &loaded, plan, kv_dtype, k_max);
    defer drafted.deinit();

    try std.testing.expectEqual(@as(u32, @intFromBool(has_block)), drafted.n_blocks);

    var rig: Rig = .{ .arena = arena, .drafted = drafted, .twin = twin, .cpu = &cpu };
    try rig.start();
    var prng = std.Random.DefaultPrng.init(0xD4AF_7);
    var rounds: u32 = 0;
    for (counts) |k| {
        for (0..k + 1) |matched| {
            try rig.draftRound(prng.random(), k, @intCast(matched));
            rounds += 1;
        }
    }

    // The margin must hold some picks, or the pick compare proves nothing.
    try std.testing.expect(rig.picks_held > rounds);
}

/// The order of the rows of two slots in one step.
const Order = enum { plain_first, verify_first };

/// One step of a plain row of slot 0 and a verify run of `k` drafts of slot 1, in each order, on a
/// runner of two slots. The twin holds the plain sequence on slot 2 and the verify sequence on
/// slot 0, with its fork on slot 1. A commit on slot 1 must leave slot 0 as the step left it.
fn expectTwoSlots(options: test_gguf.Options, kv_dtype: KvDtype) !void {
    const gpa = std.testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const ctxp = try arena.create(Context);
    ctxp.* = try vulkan_device.openContext(arena);
    defer ctxp.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var loaded = try loadFile(arena, &tmp, options);
    defer loaded.close();

    const twin_plan = try fusedPlan(&loaded, 3, kv_dtype);
    const twin = try QwenFused.init(gpa, ctxp, &loaded, twin_plan, kv_dtype);
    defer twin.deinit();

    const plan = try fusedPlan(&loaded, 2, kv_dtype);
    const drafted = try QwenFused.initDrafts(gpa, ctxp, &loaded, plan, kv_dtype, k_max);
    defer drafted.deinit();

    // Step the prompt on both slots of the runner with drafting on, one row of each slot in a
    // step. The plain sequence feeds the prompt in the reverse order, so the slots differ.
    var pos: u32 = 0;
    var plain_token: u32 = undefined;
    var verify_token: u32 = undefined;
    for (prompt, 0..) |token, i| {
        const other = prompt[prompt.len - 1 - i];
        try drafted.stepBatch(&.{
            .{ .slot = 0, .token = other, .pos = pos, .want_logits = true },
            .{ .slot = 1, .token = token, .pos = pos, .want_logits = true },
        });
        const verify = try twin.step(token, pos);
        try expectBytesEqual(verify[0..vocab], drafted.logits[vocab..][0..vocab]);
        verify_token = sampler.greedy(verify[0..vocab]);
        try twin.stepBatch(&.{.{ .slot = 2, .token = other, .pos = pos, .want_logits = true }});
        try expectBytesEqual(twin.logits[0..vocab], drafted.logits[0..vocab]);
        plain_token = sampler.greedy(twin.logits[0..vocab]);
        pos += 1;
    }

    // Each case steps the plain slot by one position and the verify slot by `matched + 1`.
    var plain_pos = pos;
    var verify_pos = pos;
    var prng = std.Random.DefaultPrng.init(0x2_5107);
    const random = prng.random();
    const cases = [_]struct { k: u32, matched: u32, order: Order }{
        .{ .k = 1, .matched = 0, .order = .plain_first },
        .{ .k = 1, .matched = 1, .order = .verify_first },
        .{ .k = 3, .matched = 1, .order = .plain_first },
        .{ .k = 3, .matched = 3, .order = .verify_first },
        .{ .k = 6, .matched = 0, .order = .verify_first },
        .{ .k = 6, .matched = 4, .order = .plain_first },
        .{ .k = 6, .matched = 6, .order = .plain_first },
    };
    for (cases) |case| {
        errdefer std.debug.print("two slots: k {d}, matched {d}, {t}\n", .{
            case.k, case.matched, case.order,
        });
        std.debug.assert(verify_pos + case.k < window);

        var rows: [2 + k_max]StepRow = undefined;
        const run_first: usize = if (case.order == .plain_first) 1 else 0;
        const plain_index: usize = if (case.order == .plain_first) 0 else 1 + case.k;
        for (rows[run_first..][0 .. 1 + case.k], 0..) |*r, i| {
            r.* = .{
                .slot = 1,
                .token = if (i == 0) verify_token else random.uintLessThan(u32, vocab),
                .pos = verify_pos + @as(u32, @intCast(i)),
                .want_logits = true,
                .draft = i > 0,
            };
        }

        const plain_row: StepRow = .{
            .slot = 0,
            .token = plain_token,
            .pos = plain_pos,
            .want_logits = true,
        };
        rows[plain_index] = plain_row;
        try drafted.stepBatch(rows[0 .. 2 + case.k]);

        // The plain row equals a one-row step of its sequence on the twin.
        var twin_plain = plain_row;
        twin_plain.slot = 2;
        try twin.stepBatch(&.{twin_plain});
        const got_plain = drafted.logits[plain_index * vocab ..][0..vocab];
        try expectBytesEqual(twin.logits[0..vocab], got_plain);
        plain_token = sampler.greedy(twin.logits[0..vocab]);
        plain_pos += 1;
        const plain_hidden: ?u32 = if (drafted.n_blocks > 0) drafted.hidden_index[0] else null;

        // Each verify row equals a one-row step on the twin: the kept rows on slot 0, the others
        // on its fork.
        for (rows[run_first..][0 .. 1 + case.k], 0..) |r, i| {
            const got = drafted.logits[(run_first + i) * vocab ..][0..vocab];
            if (i <= case.matched) {
                const want = try twin.step(r.token, r.pos);
                try expectBytesEqual(want[0..vocab], got);
                if (i == case.matched) {
                    verify_token = sampler.greedy(want[0..vocab]);
                }

                continue;
            }

            if (i == case.matched + 1) {
                try twin.cloneSlotState(0, 1, r.pos);
            }

            var row = r;
            row.slot = 1;
            row.draft = false;
            try twin.stepBatch(&.{row});
            try expectBytesEqual(twin.logits[0..vocab], got);
        }

        try drafted.commitDrafts(1, case.matched);
        verify_pos += case.matched + 1;
        try expectSlotsEqual(arena, twin, 0, drafted, 1, verify_pos);
        try expectSlotsEqual(arena, twin, 2, drafted, 0, plain_pos);
        if (plain_hidden) |index| {
            try std.testing.expectEqual(index, drafted.hidden_index[0]);
            try std.testing.expectEqual(case.matched, drafted.hidden_index[1]);
        }
    }
}

/// The draft loop of `generate.decode` on a runner with `draft_max` draft rows gives the stream,
/// the counts, and the slot of the plain loop on a twin, for every case of the header.
fn expectStreams(options: test_gguf.Options, kv_dtype: KvDtype, draft_max: u32) !void {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const ctxp = try arena.create(Context);
    ctxp.* = try vulkan_device.openContext(arena);
    defer ctxp.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var loaded = try loadFile(arena, &tmp, options);
    defer loaded.close();

    const plan = try fusedPlan(&loaded, 1, kv_dtype);
    const twin = try QwenFused.init(gpa, ctxp, &loaded, plan, kv_dtype);
    defer twin.deinit();

    const drafted = try QwenFused.initDrafts(gpa, ctxp, &loaded, plan, kv_dtype, draft_max);
    defer drafted.deinit();

    const eos = loaded.card.eos_token_id;
    const first_pos: u32 = prompt.len;
    const rates = [_]?u32{ 0, 60, 100, null };
    const n_rates: usize = if (options.nextn_layers > 0) rates.len else rates.len - 1;
    var matched_total: u64 = 0;
    for ([_]u32{ 1, 2, 40 }) |max_tokens| {
        for ([_]bool{ true, false }) |ignore_eos| {
            std.debug.assert(prompt.len + max_tokens + draft_max <= window);

            // The plain loop on the twin.
            try twin.resetSlotState(0);
            var want: Tokens = .{};
            const plain = try generate.decode(
                twin,
                (try generate.prefillChunks(twin, &prompt)).last_logits,
                first_pos,
                max_tokens,
                window,
                eos,
                ignore_eos,
                io,
                std.Io.Clock.Timestamp.now(io, .awake),
                &want,
            );
            try std.testing.expectEqual(@as(u64, 0), plain.draft.draft_rounds);

            for (rates[0..n_rates]) |right_pct| {
                const case: StreamCase = .{
                    .draft_max = draft_max,
                    .right_pct = right_pct,
                    .max_tokens = max_tokens,
                    .ignore_eos = ignore_eos,
                };
                errdefer std.debug.print("stream case {any}\n", .{case});

                // The draft loop on the runner with drafting on.
                try drafted.resetSlotState(0);
                const last = (try generate.prefillChunks(drafted, &prompt)).last_logits;
                var source: DraftSource = .{
                    .runner = drafted,
                    .draft_rows_max = draft_max,
                    .logits = drafted.logits,
                    .plain = want.ids[0..want.len],
                    .first_pos = first_pos,
                    .right_pct = right_pct orelse 0,
                    .prng = .init(0x57_4EA4 + @as(u64, right_pct orelse 0)),
                    .draft_logits = try arena.alloc(f32, vocab),
                };
                var got: Tokens = .{};
                const t0 = std.Io.Clock.Timestamp.now(io, .awake);
                const drafts = if (right_pct == null) try generate.decode(
                    drafted,
                    last,
                    first_pos,
                    max_tokens,
                    window,
                    eos,
                    ignore_eos,
                    io,
                    t0,
                    &got,
                ) else try generate.decode(
                    &source,
                    last,
                    first_pos,
                    max_tokens,
                    window,
                    eos,
                    ignore_eos,
                    io,
                    t0,
                    &got,
                );

                try std.testing.expectEqualSlices(u32, want.ids[0..want.len], got.ids[0..got.len]);
                try std.testing.expectEqual(plain.tokens_generated, drafts.tokens_generated);
                try std.testing.expectEqual(plain.steps, drafts.steps);
                try std.testing.expectEqual(plain.pos_end, drafts.pos_end);
                try expectSlotsEqual(arena, twin, 0, drafted, 0, plain.pos_end);
                // The step at the token cap is no draft round, and a right draft matches.
                if (plain.steps > 1) {
                    try std.testing.expect(drafts.draft.draft_rounds >= 1);
                }
                if (right_pct != null and right_pct.? == 100 and plain.steps > 2) {
                    try std.testing.expect(drafts.draft.matched >= 1);
                }

                matched_total += drafts.draft.matched;
            }
        }
    }

    // The source at a full rate matches, so the cases hold partial and full commits.
    try std.testing.expect(matched_total > 0);
}

/// The trunk bytes of `slot` over `n_rows` positions.
fn slotBytes(arena: std.mem.Allocator, runner: *QwenFused, slot: u32, n_rows: u32) ![]u8 {
    const out = try arena.alloc(u8, runner.snapshotBytes(n_rows));
    try runner.slotStateInto(slot, n_rows, out);
    return out;
}

/// Make the next entry of `runner` fail before it records, as a failed wait of an earlier submit
/// does.
fn injectWaitError(runner: *QwenFused) void {
    runner.commands.wait.err = error.WaitTimeout;
}

/// End the injected wait error with a drain, as a caller does after a failed wait.
fn endWaitError(runner: *QwenFused) !void {
    try std.testing.expect(runner.commands.drain());
    try runner.commands.checkWait();
}

/// What one draft round of `failRound` leaves on a runner.
const RoundOut = struct {
    first: []const f32,
    chained: []const f32,
    verify: []const f32,
    slot: []const u8,
    hidden_index: u32,
    restart: []const f32,
};

/// The draft rows of `failRound`.
const fail_drafts: u32 = 2;

/// Prefill, two draft steps, a verify run of `fail_drafts` drafts, a commit of 1 row, a reset, and
/// a prefill again. With `fail`, an injected wait error first fails a draft step, a draft step
/// inside a profile, the verify step, and the commit. Each failure must leave the state for the
/// commit, the chain of draft steps, and the profile as the last completed entry left them.
fn failRound(arena: std.mem.Allocator, runner: *QwenFused, fail: bool) !RoundOut {
    const head = prompt[0 .. prompt.len - 1];
    const first_pos: u32 = head.len;
    var rows: [1 + fail_drafts]StepRow = undefined;
    for (&rows, 0..) |*r, i| {
        r.* = .{
            .slot = 0,
            .token = @intCast(i + 3),
            .pos = first_pos + @as(u32, @intCast(i)),
            .want_logits = true,
            .draft = i > 0,
        };
    }

    _ = try runner.prefillBatch(head, 0);
    try std.testing.expect(runner.draft_commit == .no_drafts);
    const hidden_before = runner.hidden_index[0];
    if (fail) {
        injectWaitError(runner);
        const failed = runner.draftStep(0, rows[0].token, first_pos, .last_hidden);
        try std.testing.expectError(error.WaitTimeout, failed);
        try std.testing.expect(runner.draft_next == null);
        try endWaitError(runner);

        try runner.profileBegin();
        injectWaitError(runner);
        const profiled = runner.draftStep(0, rows[0].token, first_pos, .last_hidden);
        try std.testing.expectError(error.WaitTimeout, profiled);
        runner.profileCancel();
        try endWaitError(runner);
        try runner.profileBegin();
        runner.profileCancel();
    }

    const first_logits = try runner.draftStep(0, rows[0].token, first_pos, .last_hidden);
    const first = try arena.dupe(f32, first_logits);
    const chained_logits = try runner.draftStep(0, rows[1].token, first_pos + 1, .chained);
    const chained = try arena.dupe(f32, chained_logits);
    if (fail) {
        injectWaitError(runner);
        try std.testing.expectError(error.WaitTimeout, runner.stepBatch(&rows));
        try std.testing.expect(runner.draft_commit == .no_drafts);
        try std.testing.expectEqual(hidden_before, runner.hidden_index[0]);
        try endWaitError(runner);
    }

    try runner.stepBatch(&rows);
    const verify = try arena.dupe(f32, runner.logits[0 .. rows.len * vocab]);
    if (fail) {
        injectWaitError(runner);
        try std.testing.expectError(error.WaitTimeout, runner.commitDrafts(0, 1));
        try std.testing.expect(runner.draft_commit == .verify_run);
        try endWaitError(runner);
    }

    try runner.commitDrafts(0, 1);
    const slot = try slotBytes(arena, runner, 0, first_pos + 2);
    const hidden_index = runner.hidden_index[0];
    try runner.resetSlotState(0);
    const restart = try arena.dupe(f32, try runner.prefillBatch(head, 0));
    return .{
        .first = first,
        .chained = chained,
        .verify = verify,
        .slot = slot,
        .hidden_index = hidden_index,
        .restart = restart,
    };
}

/// Open the context and load the file of `options` for one refusal test.
const Refusal = struct {
    arena_state: std.heap.ArenaAllocator,
    ctxp: *Context,
    tmp: std.testing.TmpDir,
    loaded: loader.Loaded,

    fn open(self: *Refusal, options: test_gguf.Options) !void {
        self.arena_state = .init(std.testing.allocator);
        errdefer self.arena_state.deinit();

        const arena = self.arena_state.allocator();
        self.ctxp = try arena.create(Context);
        self.ctxp.* = try vulkan_device.openContext(arena);
        errdefer self.ctxp.deinit();

        self.tmp = std.testing.tmpDir(.{});
        errdefer self.tmp.cleanup();

        self.loaded = try loadFile(arena, &self.tmp, options);
    }

    fn close(self: *Refusal) void {
        self.loaded.close();
        self.tmp.cleanup();
        self.ctxp.deinit();
        self.arena_state.deinit();
    }
};

// -- tests ------------------------------------------------------------------

const full_grid = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
const short_grid = [_]u32{ 0, 1, 2, 3, 7 };

test "qwen fused drafts, no block: a verify run and its commit equal plain steps" {
    for (kv_dtypes) |kv_dtype| {
        try expectGrid(files[0], kv_dtype, &short_grid);
    }
}

test "qwen fused drafts, Q8_0 block: a verify run and its commit equal plain steps" {
    for (kv_dtypes) |kv_dtype| {
        try expectGrid(files[1], kv_dtype, &short_grid);
    }
}

test "qwen fused drafts, Q4_0 block: a verify run and its commit equal plain steps" {
    for (kv_dtypes) |kv_dtype| {
        try expectGrid(files[2], kv_dtype, &short_grid);
    }
}

test "qwen fused drafts, Q2_0 trunk and Q4_0 block: every k and matched equal plain steps" {
    for (kv_dtypes) |kv_dtype| {
        try expectGrid(ternary_file, kv_dtype, &full_grid);
    }
}

test "qwen fused drafts: two slots in one step, a verify run beside a plain row, in both orders" {
    try expectTwoSlots(files[1], .f16);
    try expectTwoSlots(ternary_file, .f32);
}

test "qwen fused drafts: a source at any match rate and the block give the plain stream" {
    try expectStreams(files[0], .f32, 3);
    try expectStreams(files[2], .f16, limits.draft_rows_default);
    try expectStreams(ternary_file, .f32, limits.draft_rows_default);
    try expectStreams(ternary_file, .f16, k_max);
}

test "qwen fused drafts: a runner refuses the draft rows, the early steps, and the blob entries" {
    const gpa = std.testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const ctxp = try arena.create(Context);
    ctxp.* = try vulkan_device.openContext(arena);
    defer ctxp.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var loaded = try loadFile(arena, &tmp, files[2]);
    defer loaded.close();

    var rows: [4]StepRow = undefined;
    for (&rows, 0..) |*r, i| {
        r.* = .{
            .slot = 0,
            .token = @intCast(i + 1),
            .pos = @intCast(i),
            .want_logits = true,
            .draft = i > 0,
        };
    }

    // Drafting off: a draft row is a typed error, and the runner still steps.
    const plan = try fusedPlan(&loaded, 2, .f32);
    const plain = try QwenFused.init(gpa, ctxp, &loaded, plan, .f32);
    defer plain.deinit();

    try std.testing.expectEqual(@as(u32, 0), plain.n_blocks);
    try std.testing.expectError(error.BadDraftRun, plain.stepBatch(rows[0..2]));
    _ = try plain.step(1, 0);

    // Drafting on: a verify run past the draft rows of the runner is a typed error.
    const drafted = try QwenFused.initDrafts(gpa, ctxp, &loaded, plan, .f32, 2);
    defer drafted.deinit();

    try std.testing.expectError(error.TooManyRows, drafted.stepBatch(&rows));
    try drafted.stepBatch(rows[0..3]);

    // Drafting on: a step, a prefill chunk, or a draft step before the commit is a typed error in
    // every build mode, and it leaves the verify run for its commit.
    try std.testing.expectError(error.UncommittedDrafts, drafted.stepBatch(rows[0..3]));
    try std.testing.expectError(error.UncommittedDrafts, drafted.step(3, 1));
    try std.testing.expectError(error.UncommittedDrafts, drafted.prefillBatch(&.{3}, 1));
    const draft = drafted.draftStep(0, 3, 2, .last_hidden);
    try std.testing.expectError(error.UncommittedDrafts, draft);
    try drafted.commitDrafts(0, 1);
    _ = try drafted.draftStep(0, 3, 2, .last_hidden);
    _ = try drafted.step(3, 2);
    try drafted.commitDrafts(0, 0);

    // Drafting on: the blob entries and the fork refuse.
    const blob = try arena.alloc(u8, drafted.snapshotBytes(2));
    try std.testing.expectError(error.DraftingOn, drafted.evictSlot(0, 2, blob));
    try std.testing.expectError(error.DraftingOn, drafted.restoreSlot(0, 2, blob));
    try std.testing.expectError(error.DraftingOn, drafted.cloneSlotState(0, 1, 2));
    try std.testing.expectError(error.DraftingOn, drafted.snapshotInto(2, blob));
    try std.testing.expectError(error.DraftingOn, drafted.restoreFromBytes(blob, 2));
    try plain.evictSlot(0, 1, blob[0..plain.snapshotBytes(1)]);
}

test "qwen fused drafts: a failed entry keeps the draft state, and the runner goes on" {
    var r: Refusal = undefined;
    try r.open(files[2]);
    defer r.close();

    const gpa = std.testing.allocator;
    const arena = r.arena_state.allocator();
    const plan = try fusedPlan(&r.loaded, 1, .f32);
    const failed = try QwenFused.initDrafts(gpa, r.ctxp, &r.loaded, plan, .f32, fail_drafts);
    defer failed.deinit();
    const twin = try QwenFused.initDrafts(gpa, r.ctxp, &r.loaded, plan, .f32, fail_drafts);
    defer twin.deinit();

    // The runner that failed must give the bytes of the twin that never failed.
    const want = try failRound(arena, twin, false);
    const got = try failRound(arena, failed, true);
    try expectBytesEqual(want.first, got.first);
    try expectBytesEqual(want.chained, got.chained);
    try expectBytesEqual(want.verify, got.verify);
    try std.testing.expectEqualSlices(u8, want.slot, got.slot);
    try std.testing.expectEqual(want.hidden_index, got.hidden_index);
    try std.testing.expectEqual(@as(u32, 1), got.hidden_index);
    try expectBytesEqual(want.restart, got.restart);
}

test "qwen fused drafts: a commit refuses a slot, a count, and a state of no pending step" {
    var r: Refusal = undefined;
    try r.open(files[2]);
    defer r.close();

    const gpa = std.testing.allocator;
    const plan = try fusedPlan(&r.loaded, 2, .f32);
    const plain = try QwenFused.init(gpa, r.ctxp, &r.loaded, plan, .f32);
    defer plain.deinit();
    const draft_rows_max: u32 = 4;
    const drafted = try QwenFused.initDrafts(gpa, r.ctxp, &r.loaded, plan, .f32, draft_rows_max);
    defer drafted.deinit();

    // No step waits for a commit.
    try std.testing.expectError(error.BadCommit, plain.commitDrafts(0, 0));
    try std.testing.expectError(error.BadCommit, drafted.commitDrafts(0, 0));

    // A step with no draft row takes a commit of 0 rows alone.
    _ = try drafted.prefillBatch(&.{1}, 0);
    try std.testing.expectError(error.BadCommit, drafted.commitDrafts(0, 1));
    try drafted.commitDrafts(0, 0);

    // A verify run of 2 drafts on slot 0. Each bad commit leaves the run for its commit.
    var rows: [3]StepRow = undefined;
    for (&rows, 0..) |*row, i| {
        row.* = .{
            .slot = 0,
            .token = @intCast(i + 2),
            .pos = @intCast(i + 1),
            .want_logits = true,
            .draft = i > 0,
        };
    }

    try drafted.stepBatch(&rows);
    const bad = [_]struct { slot: u32, matched: u32 }{
        .{ .slot = 2, .matched = 0 },
        .{ .slot = std.math.maxInt(u32), .matched = 0 },
        .{ .slot = 1, .matched = 0 },
        .{ .slot = 0, .matched = draft_rows_max + 1 },
        .{ .slot = 0, .matched = std.math.maxInt(u32) },
        .{ .slot = 0, .matched = 3 },
    };
    for (bad) |b| {
        errdefer std.debug.print("bad commit: slot {d}, matched {d}\n", .{ b.slot, b.matched });
        try std.testing.expectError(error.BadCommit, drafted.commitDrafts(b.slot, b.matched));
        try std.testing.expect(drafted.draft_commit == .verify_run);
    }

    try drafted.commitDrafts(0, 2);
    try std.testing.expectEqual(@as(u32, 2), drafted.hidden_index[0]);
    try std.testing.expectError(error.BadCommit, drafted.commitDrafts(0, 0));
    _ = try drafted.step(5, 4);
    try drafted.commitDrafts(0, 0);
}

test "qwen fused drafts: a verify run beside a plain row past the row bound changes no slot" {
    var r: Refusal = undefined;
    try r.open(files[2]);
    defer r.close();

    const gpa = std.testing.allocator;
    const arena = r.arena_state.allocator();
    const plan = try fusedPlan(&r.loaded, 2, .f32);
    const drafted = try QwenFused.initDrafts(gpa, r.ctxp, &r.loaded, plan, .f32, k_max);
    defer drafted.deinit();

    // The step of the case fits the scratch, and only the per-row matmul bound refuses it.
    const n_rows = 2 + k_max;
    try std.testing.expect(n_rows <= drafted.maxStepRows());
    try std.testing.expect(n_rows > drafted.row_matvec_max);

    var pos: u32 = 0;
    for (prompt, 0..) |token, i| {
        try drafted.stepBatch(&.{
            .{ .slot = 0, .token = prompt[prompt.len - 1 - i], .pos = pos, .want_logits = true },
            .{ .slot = 1, .token = token, .pos = pos, .want_logits = true },
        });
        pos += 1;
    }

    var rows: [2 + k_max]StepRow = undefined;
    rows[0] = .{ .slot = 0, .token = 1, .pos = pos, .want_logits = true };
    for (rows[1..], 0..) |*row, i| {
        row.* = .{
            .slot = 1,
            .token = @intCast((i + 2) % vocab),
            .pos = pos + @as(u32, @intCast(i)),
            .want_logits = true,
            .draft = i > 0,
        };
    }

    const before = [_][]const u8{
        try slotBytes(arena, drafted, 0, pos),
        try slotBytes(arena, drafted, 1, pos),
    };
    const hidden_before = [_]u32{ drafted.hidden_index[0], drafted.hidden_index[1] };
    try std.testing.expectError(error.TooManyRows, drafted.stepBatch(&rows));
    try std.testing.expect(drafted.draft_commit == .no_drafts);
    for (before, 0..) |want, slot| {
        const got = try slotBytes(arena, drafted, @intCast(slot), pos);
        try std.testing.expectEqualSlices(u8, want, got);
        try std.testing.expectEqual(hidden_before[slot], drafted.hidden_index[slot]);
    }

    // One draft row fewer fits the bound, and the runner steps and commits it.
    try drafted.stepBatch(rows[0 .. n_rows - 1]);
    try drafted.commitDrafts(1, k_max - 1);
}
