//! The runner invariant of a draft round on the CPU runner: a verify run and its commit equal
//! plain steps, byte for byte.
//!
//! Invariant. For every draft count `k` from 0 to `max_draft_rows` and every `matched` from 0 to
//! `k`: the logits of each row of the verify run equal the logits of the per-token step of that
//! row on a twin runner. After `commitDrafts(0, matched)` the regions of the slot equal the regions
//! of the twin after the pending token and the first `matched` drafts. Three more steps then give
//! equal logits. Every compare reads bytes, so no tolerance hides a difference.
//!
//! Twin. The twin is a runner with drafting off and two slots. Slot 0 steps the pending token and
//! the matched drafts, so it holds the state of plain decode. Slot 1 is a fork of slot 0 that steps
//! the draft rows after the matched ones. So each verify row has a per-token step to compare.
//!
//! Witness. On a file with a next-token block, a third runner with drafting on steps the kept rows
//! alone, one for each step, and takes no draft row. After each commit and each tail the first
//! runner must hold its block state in bytes: the block KV rows below the position, the hidden row
//! of the last position, and the draft logits of the next draft step.
//!
//! Drafts. The test supplies the drafts. The grid takes each draft from a seeded generator,
//! because the invariant holds for every draft value. `DraftSource` gives the draft loop of
//! `generate.decode` drafts that equal the plain stream at a set rate, so the loop commits every
//! matched count. The stream and the slot must then equal those of the plain loop on the twin. One
//! case takes the drafts of the block itself.
//!
//! Cases. The grid runs on three small files of `test_gguf` (no block, a block, and the rotated
//! twin with a block) and on Qwen3.5-2B, which holds no block. Each runs at both KV dtypes, at one
//! thread and with the fan-out forced on four threads. The twin always runs the forced policy, so
//! the one-thread cases also compare two thread counts.
//!
//! Two slots. On one slot the slot of every row is 0, so a slab index that ignores the slot
//! passes. A second grid steps a plain row of slot 0 and the verify run of slot 1 in one step,
//! with the plain row first and last. Each slot has its own twin, and a commit on slot 1 must
//! leave slot 0 and its `hidden_index` as they are.

const std = @import("std");
const zigferencer = @import("zigferencer");
const test_policy = @import("test_policy.zig");
const draft_rig = @import("draft_rig.zig");
const loader = zigferencer.loader;
const limits = zigferencer.limits;
const generate = zigferencer.generate;
const sampler = zigferencer.sampler;
const test_gguf = zigferencer.test_gguf;
const KvDtype = zigferencer.dtype.KvDtype;
const StepRow = zigferencer.step_row.StepRow;
const QwenCpu = zigferencer.family.Of(.qwen35).Cpu;
const QwenLayer = zigferencer.family.Of(.qwen35).Layer;
const Tokens = draft_rig.Tokens(64);
const DraftSource = draft_rig.DraftSource(QwenCpu);
const StreamCase = draft_rig.StreamCase;
const expectBytesEqual = draft_rig.expectBytesEqual;

// -- fixtures ---------------------------------------------------------------

const window: u32 = 256;
const prompt = [_]u32{ 2, 5, 3, 7, 4, 6 };
const tail_steps: u32 = 3;
const k_max: u32 = limits.max_draft_rows;
const serial_policy: test_policy.Policy = .{ .n_threads = 1 };
const forced_policy: test_policy.Policy = .{ .n_threads = 4, .min_parallel_flops = 0 };
const kv_dtypes = [_]KvDtype{ .f32, .f16 };
const model_2b = "Qwen3.5-2B-Q8_0";

/// The small files: the trunk alone, the trunk with a next-token block, and the rotated twin of
/// that file, which has the shape of a file with ternary weights.
const small_files = [_]test_gguf.Options{
    .{},
    .{ .nextn_layers = 1 },
    .{ .nextn_layers = 1, .hadamard_block = 16 },
};

/// The positions that the grid commits: `matched + 1` and the tail steps for each case.
const grid_positions: u32 = blk: {
    var total: u32 = 0;
    for (0..k_max + 1) |k| {
        for (0..k + 1) |matched| {
            total += @as(u32, @intCast(matched)) + 1 + tail_steps;
        }
    }

    break :blk total;
};

comptime {
    // The last verify run of the grid keeps its draft rows inside the window.
    std.debug.assert(prompt.len + grid_positions + k_max <= window);
}

/// Write the small Qwen file of `options` into `tmp` and load it as a `run` boot does.
fn loadSmall(
    arena: std.mem.Allocator,
    tmp: *std.testing.TmpDir,
    options: test_gguf.Options,
) !loader.Loaded {
    const io = std.testing.io;
    const built = try test_gguf.build(arena, QwenLayer, options);
    const rotated: u32 = @intFromBool(options.hadamard_block != null);
    const name_args = .{ options.nextn_layers, rotated };
    const name = try std.fmt.allocPrint(arena, "draft-{d}-{d}.gguf", name_args);
    const file = try tmp.dir.createFile(io, name, .{});
    defer file.close(io);

    var buffer: [4096]u8 = undefined;
    var w = file.writer(io, &buffer);
    try w.interface.writeAll(built.bytes);
    try w.interface.flush();

    const path = try std.fmt.allocPrint(arena, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, name });
    return loader.loadWith(io, arena, path, .{ .prefault = false, .quiet = true });
}

/// A runner with `draft_rows_max` draft rows and `n_slots` slots on `pool`.
fn initRunner(
    arena: std.mem.Allocator,
    loaded: *const loader.Loaded,
    pool: *test_policy.Pool,
    policy: test_policy.Policy,
    kv_dtype: KvDtype,
    n_slots: u32,
    draft_rows_max: u32,
) !QwenCpu {
    return QwenCpu.init(arena, loaded, .{
        .plan = zigferencer.kv_budget.pinned(n_slots, window),
        .max_rows = 0,
        .pool = pool,
        .policy = policy,
        .kv_dtype = kv_dtype,
        .draft_rows_max = draft_rows_max,
    });
}

/// The regions of slot 0 of `want` and of slot `slot` of `got` hold the same bytes: the first
/// `n_rows` K and V rows of each KV layer, and the whole slabs of each recurrent layer.
fn expectSlotsEqual(want: *const QwenCpu, got: *const QwenCpu, slot: u32, n_rows: u32) !void {
    try std.testing.expectEqual(want.n_layers, got.n_layers);
    const base = @as(usize, slot) * got.n_layers;
    for (want.kv_index, 0..) |index, layer| {
        if (index) |kv| {
            const a = &want.kv_slots[0];
            const b = &got.kv_slots[slot];
            const k_want = a.kRowsBytes(kv, n_rows);
            const v_want = a.vRowsBytes(kv, n_rows);
            try std.testing.expectEqualSlices(u8, k_want, b.kRowsBytes(kv, n_rows));
            try std.testing.expectEqualSlices(u8, v_want, b.vRowsBytes(kv, n_rows));
        } else {
            try expectBytesEqual(want.gdn_state[layer], got.gdn_state[base + layer]);
            try expectBytesEqual(want.gdn_conv_state[layer], got.gdn_conv_state[base + layer]);
        }
    }
}

/// The block state of slot 0 of two runners with a next-token block holds the same bytes: the
/// first `n_rows` block KV rows, and the hidden row of position `n_rows - 1`.
fn expectBlockEqual(want: *const QwenCpu, got: *const QwenCpu, n_rows: u32) !void {
    const kv = want.block_kv_index[want.n_layers].?;
    const a = &want.kv_slots[0];
    const b = &got.kv_slots[0];
    try std.testing.expectEqualSlices(u8, a.kRowsBytes(kv, n_rows), b.kRowsBytes(kv, n_rows));
    try std.testing.expectEqualSlices(u8, a.vRowsBytes(kv, n_rows), b.vRowsBytes(kv, n_rows));

    const d = want.card.embedding_length;
    const hidden_want = want.last_hidden[want.hidden_index[0] * d ..][0..d];
    try expectBytesEqual(hidden_want, got.last_hidden[got.hidden_index[0] * d ..][0..d]);
}

/// No two recurrent slabs of a runner share memory: the slabs of every slot and the draft slabs.
/// A full-match commit swaps slab slices, and this check finds a swap that aliases two slabs.
fn expectSlabsApart(r: *const QwenCpu) !void {
    const tables = [_][]const []f32{
        r.gdn_state,
        r.gdn_conv_state,
        r.gdn_draft_state,
        r.gdn_draft_conv,
    };
    for (tables, 0..) |a_table, ta| {
        for (a_table, 0..) |a, ia| {
            if (a.len == 0) continue;

            for (tables[ta..], ta..) |b_table, tb| {
                const first = if (tb == ta) ia + 1 else 0;
                for (b_table[first..]) |b| {
                    if (b.len == 0) continue;

                    const a_end = @intFromPtr(a.ptr) + a.len * @sizeOf(f32);
                    const b_end = @intFromPtr(b.ptr) + b.len * @sizeOf(f32);
                    const apart = a_end <= @intFromPtr(b.ptr) or b_end <= @intFromPtr(a.ptr);
                    try std.testing.expect(apart);
                }
            }
        }
    }
}

/// A runner with drafting on and its twin with drafting off, at one position of one sequence on
/// slot `slot` of the runner with drafting on.
const Pair = struct {
    drafted: *QwenCpu,
    twin: *QwenCpu,
    /// The header states the witness. Null: the file holds no next-token block, or the pair
    /// runs on a slot other than 0.
    witness: ?*QwenCpu,
    slot: u32,
    pos: u32,
    /// The token that no step has consumed.
    pending: u32,

    /// Step the prompt on every runner, one token for each step.
    fn start(drafted: *QwenCpu, twin: *QwenCpu, witness: ?*QwenCpu, slot: u32) !Pair {
        std.debug.assert(slot < drafted.n_slots);
        if (witness != null) std.debug.assert(slot == 0);

        var pair: Pair = .{
            .drafted = drafted,
            .twin = twin,
            .witness = witness,
            .slot = slot,
            .pos = 0,
            .pending = prompt[0],
        };
        for (prompt[1..]) |next| {
            _ = try pair.plainStep();
            pair.pending = next;
        }

        return pair;
    }

    /// The step row of the pending token on the slot of the pair.
    fn plainRow(self: *const Pair) StepRow {
        return .{ .slot = self.slot, .token = self.pending, .pos = self.pos, .want_logits = true };
    }

    /// The twin and the witness step the pending token, and the logits row `index` of the runner
    /// with drafting on must equal theirs. It returns the logits of the twin.
    fn expectPlain(self: *Pair, index: usize) ![]const f32 {
        const vocab = self.twin.card.vocab_size;
        const want = try self.twin.step(self.pending, self.pos);
        try expectBytesEqual(want, self.drafted.logits[index * vocab ..][0..vocab]);
        if (self.witness) |w| {
            try expectBytesEqual(want, try w.step(self.pending, self.pos));
        }

        self.pos += 1;
        return want;
    }

    /// One plain step of the pending token on every runner. It returns the logits of the twin.
    fn plainStep(self: *Pair) ![]const f32 {
        try self.drafted.stepBatch(&.{self.plainRow()});
        return self.expectPlain(0);
    }

    /// The block state of the runner with drafting on equals that of the witness, and so does
    /// the first draft step of the next draft round.
    fn expectBlock(self: *Pair) !void {
        const w = self.witness orelse return;
        try expectBlockEqual(w, self.drafted, self.pos);
        const want = try w.draftStep(0, self.pending, self.pos, .last_hidden);
        const got = try self.drafted.draftStep(0, self.pending, self.pos, .last_hidden);
        try expectBytesEqual(want, got);
    }

    /// The verify run of `k` drafts from `random` on the slot of the pair, in `out`.
    fn verifyRows(self: *const Pair, random: std.Random, k: u32, out: []StepRow) []StepRow {
        std.debug.assert(k <= self.drafted.draft_rows_max);
        std.debug.assert(out.len >= 1 + k);

        const vocab = self.twin.card.vocab_size;
        for (out[0 .. 1 + k], 0..) |*r, i| {
            r.* = .{
                .slot = self.slot,
                .token = if (i == 0) self.pending else random.uintLessThan(u32, vocab),
                .pos = self.pos + @as(u32, @intCast(i)),
                .want_logits = true,
                .draft = i > 0,
            };
        }

        return out[0 .. 1 + k];
    }

    /// The twin steps the rows of a verify run one at a time: the kept rows on slot 0, the others
    /// on a fork. The logits of verify row `i` must equal logits row `first + i` of the runner with
    /// drafting on. Then `commitDrafts` of `matched` rows must leave the slot of the twin.
    fn expectVerify(self: *Pair, rows: []const StepRow, matched: u32, first: usize) !void {
        std.debug.assert(matched + 1 <= rows.len);

        const vocab = self.twin.card.vocab_size;
        var kept_pick: u32 = undefined;
        for (rows, 0..) |r, i| {
            if (i == matched + 1) {
                try self.twin.cloneSlotState(0, 1, r.pos);
            }

            var row = r;
            row.slot = if (i <= matched) 0 else 1;
            row.draft = false;
            try self.twin.stepBatch(&.{row});
            const want = self.twin.logits[0..vocab];
            try expectBytesEqual(want, self.drafted.logits[(first + i) * vocab ..][0..vocab]);
            if (i == matched) {
                kept_pick = sampler.greedy(want);
            }

            if (i > matched) continue;

            if (self.witness) |w| {
                try expectBytesEqual(want, try w.step(row.token, row.pos));
            }
        }

        try self.drafted.commitDrafts(self.slot, matched);
        self.pos += matched + 1;
        self.pending = kept_pick;
        try expectSlotsEqual(self.twin, self.drafted, self.slot, self.pos);
        if (self.drafted.block_layers.len > 0) {
            try std.testing.expectEqual(matched, self.drafted.hidden_index[self.slot]);
        }

        try self.expectBlock();
    }

    /// The tail steps after a commit. The header states what each must equal.
    fn tail(self: *Pair) !void {
        for (0..tail_steps) |_| {
            self.pending = sampler.greedy(try self.plainStep());
        }

        try expectSlotsEqual(self.twin, self.drafted, self.slot, self.pos);
        try self.expectBlock();
    }

    /// One verify run of `k` drafts from `random`, its commit of `matched` rows, and the tail
    /// steps. The header states what each part must equal.
    fn draftRound(self: *Pair, random: std.Random, k: u32, matched: u32) !void {
        std.debug.assert(matched <= k);

        var buf: [1 + k_max]StepRow = undefined;
        const rows = self.verifyRows(random, k, &buf);
        try self.drafted.stepBatch(rows);
        try self.expectVerify(rows, matched, 0);
        try self.tail();
    }
};

/// The order of the rows of two slots in one step.
const Order = enum { plain_first, verify_first };

/// One step of a plain row of `plain` and a verify run of `k` drafts of `verify`, in `order`,
/// then the commit of `matched` rows on the slot of `verify`. The commit must leave the slot of
/// `plain` and its `hidden_index` as the step left them.
fn twoSlotRound(
    plain: *Pair,
    verify: *Pair,
    random: std.Random,
    k: u32,
    matched: u32,
    order: Order,
) !void {
    std.debug.assert(plain.drafted == verify.drafted);
    std.debug.assert(plain.slot != verify.slot);
    std.debug.assert(matched <= k);

    var buf: [2 + k_max]StepRow = undefined;
    const run_first: usize = switch (order) {
        .plain_first => 1,
        .verify_first => 0,
    };
    const run = verify.verifyRows(random, k, buf[run_first..]);
    const plain_index: usize = switch (order) {
        .plain_first => 0,
        .verify_first => run.len,
    };
    buf[plain_index] = plain.plainRow();
    const drafted = verify.drafted;
    try drafted.stepBatch(buf[0 .. run.len + 1]);

    const hidden_before: ?u32 = if (drafted.block_layers.len > 0)
        drafted.hidden_index[plain.slot]
    else
        null;
    _ = try plain.expectPlain(plain_index);
    try verify.expectVerify(run, matched, run_first);
    try expectSlotsEqual(plain.twin, drafted, plain.slot, plain.pos);
    if (hidden_before) |index| {
        try std.testing.expectEqual(index, drafted.hidden_index[plain.slot]);
    }
}

/// The tail steps of two pairs on one runner: one row of each slot in each step.
fn twoSlotTail(a: *Pair, b: *Pair) !void {
    std.debug.assert(a.drafted == b.drafted);

    for (0..tail_steps) |_| {
        try a.drafted.stepBatch(&.{ a.plainRow(), b.plainRow() });
        a.pending = sampler.greedy(try a.expectPlain(0));
        b.pending = sampler.greedy(try b.expectPlain(1));
    }

    try expectSlotsEqual(a.twin, a.drafted, a.slot, a.pos);
    try expectSlotsEqual(b.twin, b.drafted, b.slot, b.pos);
}

/// The runners of one case: a runner with drafting on, its twin and witness, and their pools.
/// A two-slot case adds a second twin for slot 1.
const Rig = struct {
    pool: test_policy.Pool,
    twin_pool: test_policy.Pool,
    drafted: QwenCpu,
    twins: [2]QwenCpu,
    witness: QwenCpu,

    fn init(
        self: *Rig,
        arena: std.mem.Allocator,
        loaded: *const loader.Loaded,
        policy: test_policy.Policy,
        kv_dtype: KvDtype,
        n_slots: u32,
    ) !void {
        const io = std.testing.io;
        try test_policy.startPool(&self.pool, io, policy);
        errdefer self.pool.deinit();
        try test_policy.startPool(&self.twin_pool, io, forced_policy);
        errdefer self.twin_pool.deinit();

        const twin_pool = &self.twin_pool;
        self.drafted = try initRunner(arena, loaded, &self.pool, policy, kv_dtype, n_slots, k_max);
        for (&self.twins) |*twin| {
            twin.* = try initRunner(arena, loaded, twin_pool, forced_policy, kv_dtype, 2, 0);
        }
        self.witness = try initRunner(arena, loaded, twin_pool, forced_policy, kv_dtype, 1, k_max);
        const has_block = loaded.card.nextn_layers > 0;
        try std.testing.expectEqual(has_block, self.drafted.block_layers.len > 0);
    }

    fn deinit(self: *Rig) void {
        self.twin_pool.deinit();
        self.pool.deinit();
    }

    /// The witness of slot 0. Null: the file holds no next-token block.
    fn witnessOf(self: *Rig) ?*QwenCpu {
        return if (self.drafted.block_layers.len > 0) &self.witness else null;
    }
};

/// The grid of the header on `loaded`: every draft count and every matched count in one sequence.
fn expectGrid(
    arena: std.mem.Allocator,
    loaded: *const loader.Loaded,
    policy: test_policy.Policy,
    kv_dtype: KvDtype,
) !void {
    var rig: Rig = undefined;
    try rig.init(arena, loaded, policy, kv_dtype, 1);
    defer rig.deinit();

    var pair = try Pair.start(&rig.drafted, &rig.twins[0], rig.witnessOf(), 0);
    var prng = std.Random.DefaultPrng.init(0xD4AF_7);
    for (0..k_max + 1) |k| {
        for (0..k + 1) |matched| {
            try pair.draftRound(prng.random(), @intCast(k), @intCast(matched));
        }
    }

    try std.testing.expectEqual(prompt.len - 1 + grid_positions, pair.pos);
}

/// The grid on a runner with two slots: slot 0 takes plain rows, and slot 1 takes the verify runs,
/// in one step, in `order`. Each slot must equal its own twin.
fn expectGridTwoSlots(
    arena: std.mem.Allocator,
    loaded: *const loader.Loaded,
    policy: test_policy.Policy,
    kv_dtype: KvDtype,
    order: Order,
) !void {
    var rig: Rig = undefined;
    try rig.init(arena, loaded, policy, kv_dtype, 2);
    defer rig.deinit();

    var plain = try Pair.start(&rig.drafted, &rig.twins[0], null, 0);
    var verify = try Pair.start(&rig.drafted, &rig.twins[1], null, 1);
    var prng = std.Random.DefaultPrng.init(0x2_5107);
    for (0..k_max + 1) |k| {
        for (0..k + 1) |matched| {
            try twoSlotRound(&plain, &verify, prng.random(), @intCast(k), @intCast(matched), order);
            try twoSlotTail(&plain, &verify);
        }
    }

    try std.testing.expectEqual(prompt.len - 1 + grid_positions, verify.pos);
}

/// Step the prompt on `runner`, one token for each step, and return the logits of its last row.
fn stepPrompt(runner: *QwenCpu) ![]f32 {
    var last: []f32 = undefined;
    for (prompt, 0..) |id, i| {
        last = try runner.step(id, @intCast(i));
    }

    return last;
}

/// The draft loop gives the stream, the counts, and the slot of the plain loop on a twin, with the
/// drafts of a `DraftSource` or of the next-token block.
fn expectStream(
    arena: std.mem.Allocator,
    loaded: *const loader.Loaded,
    policy: test_policy.Policy,
    kv_dtype: KvDtype,
    case: StreamCase,
) !void {
    std.debug.assert(case.max_tokens <= Tokens.tokens_max);
    std.debug.assert(prompt.len + case.max_tokens <= window);

    const io = std.testing.io;
    var pool: test_policy.Pool = undefined;
    try test_policy.startPool(&pool, io, policy);
    defer pool.deinit();

    const eos = loaded.card.eos_token_id;
    const first_pos: u32 = prompt.len;

    // The plain loop on the twin.
    var twin = try initRunner(arena, loaded, &pool, policy, kv_dtype, 1, 0);
    var want: Tokens = .{};
    const t_plain = std.Io.Clock.Timestamp.now(io, .awake);
    const plain = try generate.decode(
        &twin,
        try stepPrompt(&twin),
        first_pos,
        case.max_tokens,
        window,
        eos,
        case.ignore_eos,
        io,
        t_plain,
        &want,
    );
    try std.testing.expectEqual(@as(u64, 0), plain.draft.draft_rounds);

    // The draft loop on a runner with drafting on.
    var drafted = try initRunner(arena, loaded, &pool, policy, kv_dtype, 1, case.draft_max);
    var source: DraftSource = .{
        .runner = &drafted,
        .draft_rows_max = drafted.draft_rows_max,
        .logits = drafted.logits,
        .plain = want.ids[0..want.len],
        .first_pos = first_pos,
        .right_pct = case.right_pct orelse 0,
        .prng = .init(0x57_4EA4 + @as(u64, case.right_pct orelse 0)),
        .draft_logits = try arena.alloc(f32, loaded.card.vocab_size),
    };
    var got: Tokens = .{};
    const last = try stepPrompt(&drafted);
    const t_drafts = std.Io.Clock.Timestamp.now(io, .awake);
    const drafts = if (case.right_pct == null) try generate.decode(
        &drafted,
        last,
        first_pos,
        case.max_tokens,
        window,
        eos,
        case.ignore_eos,
        io,
        t_drafts,
        &got,
    ) else try generate.decode(
        &source,
        last,
        first_pos,
        case.max_tokens,
        window,
        eos,
        case.ignore_eos,
        io,
        t_drafts,
        &got,
    );

    try std.testing.expectEqualSlices(u32, want.ids[0..want.len], got.ids[0..got.len]);
    try std.testing.expectEqual(plain.tokens_generated, drafts.tokens_generated);
    try std.testing.expectEqual(plain.steps, drafts.steps);
    try std.testing.expectEqual(plain.pos_end, drafts.pos_end);
    try expectSlotsEqual(&twin, &drafted, 0, plain.pos_end);
    // The step at the token cap is no draft round. A stream of three steps holds a first draft
    // round with a draft, and a right draft matches.
    if (plain.steps > 1) {
        try std.testing.expect(drafts.draft.draft_rounds >= 1);
    }
    if (case.right_pct != null and case.right_pct.? == 100 and plain.steps > 2) {
        try std.testing.expect(drafts.draft.matched >= 1);
    }
}

fn expectGrid2b(policy: test_policy.Policy, kv_dtype: KvDtype) !void {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const fixture = try zigferencer.test_fixtures.path(arena, model_2b);
    var loaded = try loader.load(std.testing.io, arena, fixture);
    defer loaded.close();

    try expectGrid(arena, &loaded, policy, kv_dtype);
}

// -- tests ------------------------------------------------------------------

test "test_gguf: a verify run and its commit equal plain steps for every k and matched" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    for (small_files) |options| {
        var loaded = try loadSmall(arena, &tmp, options);
        defer loaded.close();

        for (kv_dtypes) |kv_dtype| {
            try expectGrid(arena, &loaded, serial_policy, kv_dtype);
            try expectGrid(arena, &loaded, forced_policy, kv_dtype);
        }
    }
}

test "test_gguf: two slots in one step, a verify run beside plain rows, in both orders" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    for (small_files) |options| {
        var loaded = try loadSmall(arena, &tmp, options);
        defer loaded.close();

        for ([_]Order{ .plain_first, .verify_first }) |order| {
            try expectGridTwoSlots(arena, &loaded, serial_policy, .f32, order);
            try expectGridTwoSlots(arena, &loaded, forced_policy, .f16, order);
        }
    }
}

test "test_gguf: after a full match, steps, a second draft round, and a reset see valid slabs" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var loaded = try loadSmall(arena, &tmp, .{ .nextn_layers = 1 });
    defer loaded.close();

    var rig: Rig = undefined;
    try rig.init(arena, &loaded, forced_policy, .f32, 2);
    defer rig.deinit();

    // A full match swaps the slabs of slot 1 with the draft slabs. The tail steps and a second
    // full match then step and swap the slabs that the first swap gave.
    var plain = try Pair.start(&rig.drafted, &rig.twins[0], null, 0);
    var verify = try Pair.start(&rig.drafted, &rig.twins[1], null, 1);
    var prng = std.Random.DefaultPrng.init(0xF_0117);
    for (0..2) |_| {
        try twoSlotRound(&plain, &verify, prng.random(), k_max, k_max, .plain_first);
        try expectSlabsApart(&rig.drafted);
        try twoSlotTail(&plain, &verify);
    }

    // A reset of slot 1 zeroes the slabs that it holds now, and slot 0 keeps its own. A fresh
    // sequence on slot 1 then equals a fresh sequence on its twin.
    try rig.drafted.resetSlotState(1);
    try rig.twins[1].resetSlotState(0);
    try expectSlabsApart(&rig.drafted);
    try expectSlotsEqual(plain.twin, plain.drafted, 0, plain.pos);
    verify = try Pair.start(&rig.drafted, &rig.twins[1], null, 1);
    try twoSlotRound(&plain, &verify, prng.random(), k_max, 1, .verify_first);
    try twoSlotTail(&plain, &verify);
}

test "qwen 2B, KV f32, one thread: a verify run and its commit equal plain steps" {
    try expectGrid2b(serial_policy, .f32);
}

test "qwen 2B, KV f32, forced pool: a verify run and its commit equal plain steps" {
    try expectGrid2b(forced_policy, .f32);
}

test "qwen 2B, KV f16, one thread: a verify run and its commit equal plain steps" {
    try expectGrid2b(serial_policy, .f16);
}

test "qwen 2B, KV f16, forced pool: a verify run and its commit equal plain steps" {
    try expectGrid2b(forced_policy, .f16);
}

test "test_gguf: the drafts of a source at any match rate and of the block give the plain stream" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // A rate of 0 is a random draft source. A null rate takes the drafts of the block. The token
    // cap of 1 and of 2 ends in the first draft round.
    for (small_files) |options| {
        var loaded = try loadSmall(arena, &tmp, options);
        defer loaded.close();

        const rates = [_]?u32{ 0, 50, 100, null };
        const n_rates: usize = if (options.nextn_layers > 0) rates.len else rates.len - 1;
        for ([_]u32{ 1, 3, k_max }) |draft_max| {
            for (rates[0..n_rates]) |right_pct| {
                for ([_]u32{ 1, 2, 40 }) |max_tokens| {
                    for ([_]bool{ true, false }) |ignore_eos| {
                        const case: StreamCase = .{
                            .draft_max = draft_max,
                            .right_pct = right_pct,
                            .max_tokens = max_tokens,
                            .ignore_eos = ignore_eos,
                        };
                        try expectStream(arena, &loaded, serial_policy, .f32, case);
                        try expectStream(arena, &loaded, forced_policy, .f16, case);
                    }
                }
            }
        }
    }
}

test "qwen 2B: a random draft source and a mixed one give the plain stream" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    const fixture = try zigferencer.test_fixtures.path(arena, model_2b);
    var loaded = try loader.load(std.testing.io, arena, fixture);
    defer loaded.close();

    for ([_]?u32{ 0, 60 }) |right_pct| {
        try expectStream(arena, &loaded, forced_policy, .f32, .{
            .draft_max = limits.draft_rows_default,
            .right_pct = right_pct,
            .max_tokens = 24,
            .ignore_eos = false,
        });
    }
}

test "test_gguf: a runner refuses the draft rows, the early steps, and the blob entries" {
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var loaded = try loadSmall(arena, &tmp, .{ .nextn_layers = 1 });
    defer loaded.close();

    var pool: test_policy.Pool = undefined;
    try test_policy.startPool(&pool, io, serial_policy);
    defer pool.deinit();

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
    var plain = try initRunner(arena, &loaded, &pool, serial_policy, .f32, 2, 0);
    try std.testing.expectError(error.BadDraftRun, plain.stepBatch(rows[0..2]));
    _ = try plain.step(1, 0);

    // Drafting on: a verify run past the draft rows of the runner is a typed error.
    var drafted = try initRunner(arena, &loaded, &pool, serial_policy, .f32, 2, 2);
    try std.testing.expectError(error.TooManyRows, drafted.stepBatch(&rows));
    try drafted.stepBatch(rows[0..3]);

    // Drafting on: a step or a draft step before the commit is a typed error in every build
    // mode, and it leaves the verify run for its commit.
    try std.testing.expectError(error.UncommittedDrafts, drafted.stepBatch(rows[0..3]));
    try std.testing.expectError(error.UncommittedDrafts, drafted.step(3, 1));
    const draft = drafted.draftStep(0, 3, 2, .last_hidden);
    try std.testing.expectError(error.UncommittedDrafts, draft);
    try drafted.commitDrafts(0, 1);
    _ = try drafted.draftStep(0, 3, 2, .last_hidden);
    _ = try drafted.step(3, 2);
    try drafted.commitDrafts(0, 0);

    // Drafting on: the blob entries and the fork refuse.
    const blob = try arena.alloc(u8, @intCast(drafted.evictSlotBytesFor(2)));
    try std.testing.expectError(error.DraftingOn, drafted.evictSlot(0, 2, blob));
    try std.testing.expectError(error.DraftingOn, drafted.restoreSlot(0, 2, blob));
    try std.testing.expectError(error.DraftingOn, drafted.cloneSlotState(0, 1, 2));
    try plain.evictSlot(0, 1, blob[0..@intCast(plain.evictSlotBytesFor(1))]);
}
