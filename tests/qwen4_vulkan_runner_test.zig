//! The fused GPU runner of the Qwen4 family against the CPU runner on the device-shaped file of
//! `test_gguf`: 6 layers (2 attention, 4 GDN, the engram at layer 1), 4 streams, 8 experts with
//! 3 picks a row, and the three K-quant frame classes.
//!
//! Bound. The CPU runner of this build is the reference. The logits of each position stay inside
//! `logits_bound` of the largest CPU logit of the position. The header of `logits_bound` states
//! how the bound follows from the bounds of the kernels.
//!
//! Picks and routes. The GPU pick of each position equals the CPU pick, and the expert ids of
//! each layer equal the CPU ids in rank order. The file has no near tie: the test states the
//! smallest key gap of the run beside the bound, so a route that differs fails here.
//!
//! Bits. A chunked prefill of at most `test_rows` rows gives the logits of the decode of each
//! token, bit for bit, at f32 and f16 KV. Such a step takes one matvec per row. A clone continues
//! as its source, and a reset slot runs as a fresh one. A probed step keeps the bits of a plain
//! step.
//!
//! Wide steps. A prefill chunk past the per-row matmul bound takes the batch kernel or the GEMM,
//! so it compares against the bound only. A row past one attention split takes the split passes.
//!
//! Tables. A BF16 engram table gives the bits of an f32 table of the same values. A refused
//! prefault of the table pages fails no step and changes no bit.
//!
//! Refusals. A bad row set, a decode step that fails after its submit, a window past the dense
//! bound of a card whose indexer no device kernel takes, and a short frame budget each give a
//! typed error. The first leaves the state as it was. The second leaves the slot refusing until a
//! reset. The last two allocate nothing.
//!
//! Sparse attention. The sparse file of `test_gguf` has a dense bound of 263 positions. In a
//! longer window a row at or under the bound keeps the bits of a dense window. Past the bound the
//! logits stay in `logits_bound`, and the picks, the routes, and the selection list of each
//! attention layer equal the CPU. The file has no near tie at the threshold of a selection, so a
//! list that differs fails here. A chunked prefill across the bound gives the bits of the decode
//! of each token. Two slots at two sequences in one batch give each row the bits of its slot
//! alone, a clone continues as its source with its group keys and its open group, and a reset slot
//! runs as a fresh one. Chunks of 128 rows select each row in passes, and the list and the routes
//! of every row equal the CPU, also at the Qwen4 budget of 2048 positions past 2051 positions.
//!
//! The tests open their context through `vulkan_device.zig`, so the environment can select the
//! software device. They return `error.SkipZigTest` without a Vulkan device.

const std = @import("std");
const zigferencer = @import("zigferencer");
const test_policy = @import("test_policy.zig");
const vulkan_device = @import("vulkan_device.zig");

const loader = zigferencer.loader;
const dtype = zigferencer.dtype;
const kv_budget = zigferencer.kv_budget;
const limits = zigferencer.limits;
const step_row = zigferencer.step_row;
const test_gguf = zigferencer.test_gguf;
const StepRow = step_row.StepRow;
const Runner = zigferencer.family.Of(.qwen4exp).Fused;
const CpuRunner = zigferencer.family.Of(.qwen4exp).Cpu;
const Checkpoint = CpuRunner.Checkpoint;
const Context = zigferencer.vulkan_ctx.Context;

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const testing = std.testing;

// -- fixtures ---------------------------------------------------------------

/// The window of the runners here: the prompt and the fed ids.
const test_window: u32 = 40;

/// The most rows of one step: the per-row matmul bound of every driver.
const test_rows: u32 = 8;

const vocab = test_gguf.tokens.len;

/// The prompt of the parity run. The run then feeds `fed_count` ids: the CPU pick of each step.
const prompt = [_]u32{ 3, 1, 4, 1, 5, 2, 6, 5 };
const fed_count: u32 = 24;
const run_len: u32 = prompt.len + fed_count;

/// The tokens of the bit tests: 32 positions.
const sequence = [run_len]u32{
    3, 1, 4, 1, 5, 2, 6, 5, 3, 5, 0, 7, 2, 4, 6, 7,
    1, 0, 5, 3, 7, 2, 1, 6, 0, 4, 4, 3, 2, 7, 6, 1,
};

/// The chunk sizes of a chunked prefill of `sequence`, at most `test_rows` each.
const chunks = [_]u32{ 3, 1, 8, 5, 8, 2, 1, 4 };

comptime {
    assert(run_len <= test_window);
    var total: u32 = 0;
    for (chunks) |n| {
        assert(n <= test_rows);
        total += n;
    }
    assert(total == sequence.len);
}

const Logits = [sequence.len * vocab]f32;

/// The bound of a GPU logit against the CPU logit, as a share of the largest CPU logit of the
/// position.
///
/// How it follows. A unit of a layer runs a down-inject matmul, the rank mix, the stream mix,
/// its token mixer or its experts, and the epilogue with the next norm. The widest declared bound
/// of these kernels is 2e-4 of the largest output (the Q8_0 matmuls and the stream mix), and the
/// tests of the kernels measure each under 1e-6 on the software device. A row passes 12 units and
/// the output mix, and a recurrent state carries the error of each earlier position. The norms
/// keep the scale of the streams, so the errors add. The worst share of the parity run is 2.1e-5
/// on the software device: 13 units at about 1e-6 each, with the carry of 32 positions. The
/// bound leaves a factor of 10 over that figure and equals the widest kernel bound.
const logits_bound: f64 = 2e-4;

/// The parsed device-shaped file in one shard. The runners read no map, so the loaded value holds
/// none.
fn loadDevice(arena: Allocator) !loader.Loaded {
    return loadDeviceTable(arena, .iq4_nl);
}

/// `loadDevice` with the engram table at `table_dtype`.
fn loadDeviceTable(arena: Allocator, table_dtype: test_gguf.TableDtype) !loader.Loaded {
    const options: test_gguf.Qwen4Options = .{ .shards = 1, .table_dtype = table_dtype };
    const files = try test_gguf.buildQwen4Device(arena, options);
    const name = "qwen4-device.gguf";
    const parsed = try zigferencer.parser.parse(arena, files[0].bytes);
    const card = try loader.cardFromParsed(parsed, name, .debug);
    const refs = try loader.bindTensors(arena, parsed, files[0].bytes, name, .debug);
    return .{ .shards = &.{}, .parsed = parsed, .card = card, .tensors = refs };
}

const Setup = struct {
    kv_dtype: dtype.KvDtype = .f32,
    n_slots: u32 = 1,
    max_rows: u32 = test_rows,
    window: u32 = test_window,
    frames: ?Runner.FramesOption = null,
};

/// The plan of the planner for `setup`, with no device budget.
fn planOf(loaded: *const loader.Loaded, setup: Setup) !kv_budget.KvPlan {
    const ceiling = limits.contextCeiling(loaded.card.context_length, null);
    return kv_budget.kvPlan(
        try Runner.kvCaps(loaded, ceiling, 0, .other, setup.n_slots, setup.kv_dtype),
        Runner.kvCostModel(loaded.card, setup.kv_dtype),
        .{ .window = setup.window, .slots = setup.n_slots, .batch = @min(setup.n_slots, 8) },
    );
}

fn initRunner(ctx: *const Context, loaded: *const loader.Loaded, setup: Setup) !*Runner {
    return Runner.initOptions(testing.allocator, ctx, loaded, .{
        .plan = try planOf(loaded, setup),
        .kv_dtype = setup.kv_dtype,
        .max_rows = setup.max_rows,
        .frames = setup.frames,
    });
}

/// The CPU runner of one slot on one thread.
fn initCpu(
    arena: Allocator,
    loaded: *const loader.Loaded,
    pool: *test_policy.Pool,
    window: u32,
    max_rows: u32,
) !CpuRunner {
    return CpuRunner.init(arena, loaded, .{
        .plan = kv_budget.pinned(1, window),
        .max_rows = max_rows,
        .pool = pool,
        .policy = .{ .n_threads = 1, .min_parallel_flops = 0 },
        .kv_dtype = .f32,
    });
}

/// The logits of each position of `tokens`, one step per token.
fn decodeAll(r: *Runner, tokens: *const [sequence.len]u32, out: *Logits) !void {
    for (tokens, 0..) |token, pos| {
        const logits = try r.step(token, @intCast(pos));
        @memcpy(out[pos * vocab ..][0..vocab], logits);
    }
}

/// The logits of the last position of each chunk of a chunked prefill of `sequence`. Every
/// third chunk runs without a head, and its entry stays NaN.
fn prefillAll(r: *Runner, out: *Logits) !void {
    @memset(out, std.math.nan(f32));
    var pos: u32 = 0;
    for (chunks, 0..) |len, c| {
        const ids = sequence[pos..][0..len];
        const last = pos + len - 1;
        if (c % 3 == 2) {
            try r.prefillBatchNoLogits(ids, pos);
        } else {
            @memcpy(out[last * vocab ..][0..vocab], try r.prefillBatch(ids, pos));
        }

        pos += len;
    }

    assert(pos == sequence.len);
}

/// Every non-NaN entry of `got` equals `want` bit for bit, and at least one row compares.
fn expectSameBits(want: []const f32, got: []const f32) !void {
    assert(want.len == got.len);
    var compared: usize = 0;
    for (want, got) |a, b| {
        if (std.math.isNan(b)) continue;

        compared += 1;
        if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) return error.TestExpectedEqual;
    }

    try testing.expect(compared >= vocab);
}

/// The index of the largest logit and its margin over the second largest.
fn pick(logits: []const f32) struct { id: u32, margin: f32 } {
    var best: usize = 0;
    for (logits, 0..) |x, i| {
        if (x > logits[best]) {
            best = i;
        }
    }

    var second: f32 = -std.math.inf(f32);
    for (logits, 0..) |x, i| {
        if (i != best) {
            second = @max(second, x);
        }
    }

    return .{ .id = @intCast(best), .margin = logits[best] - second };
}

/// The worst error of `got` against `want` as a share of the largest `want`.
fn errorShare(want: []const f32, got: []const f32) f64 {
    assert(want.len == got.len);
    var scale: f64 = 0;
    var worst: f64 = 0;
    for (want, got) |w, g| {
        scale = @max(scale, @abs(@as(f64, w)));
        worst = @max(worst, @abs(@as(f64, w) - g));
    }

    assert(scale > 0);
    return worst / scale;
}

/// A probe that keeps the router logits and the expert ids of every row of one step, by layer,
/// and counts each checkpoint.
const RouteProbe = struct {
    pub const active = true;

    logits: []f32,
    ids_kept: []u32,
    counts: *std.EnumArray(Checkpoint, u32),
    layers: u32,
    experts: u32,
    used: u32,
    /// The position of row 0 of the step.
    first_pos: u32,
    rows: u32,

    fn init(arena: Allocator, card: *const loader.ModelCard, rows: u32) !RouteProbe {
        const m = card.moe.?;
        const keys = @as(usize, rows) * card.n_layers;
        const counts = try arena.create(std.EnumArray(Checkpoint, u32));
        counts.* = .initFill(0);
        return .{
            .logits = try arena.alloc(f32, keys * m.experts),
            .ids_kept = try arena.alloc(u32, keys * m.experts_used),
            .counts = counts,
            .layers = card.n_layers,
            .experts = m.experts,
            .used = m.experts_used,
            .first_pos = 0,
            .rows = rows,
        };
    }

    fn at(self: RouteProbe, layer: u32, r: StepRow) usize {
        const row = r.pos - self.first_pos;
        assert(row < self.rows);
        return @as(usize, row) * self.layers + layer;
    }

    pub fn floats(
        self: RouteProbe,
        cp: Checkpoint,
        layer: ?u32,
        r: StepRow,
        _: u32,
        x: []const f32,
    ) void {
        self.counts.getPtr(cp).* += 1;
        for (x) |value| {
            assert(std.math.isFinite(value));
        }
        if (cp != .ffn_router_logits) return;

        @memcpy(self.logits[self.at(layer.?, r) * self.experts ..][0..self.experts], x);
    }

    pub fn ids(
        self: RouteProbe,
        cp: Checkpoint,
        layer: ?u32,
        r: StepRow,
        _: u32,
        x: []const u32,
    ) void {
        assert(cp == .ffn_expert_ids);
        self.counts.getPtr(cp).* += 1;
        @memcpy(self.ids_kept[self.at(layer.?, r) * self.used ..][0..self.used], x);
    }

    fn idsOf(self: RouteProbe, row: u32, layer: u32) []const u32 {
        return self.ids_kept[(@as(usize, row) * self.layers + layer) * self.used ..][0..self.used];
    }

    fn logitsOf(self: RouteProbe, row: u32, layer: u32) []const f32 {
        const key = @as(usize, row) * self.layers + layer;
        return self.logits[key * self.experts ..][0..self.experts];
    }
};

/// The smallest gap between two adjacent keys of the first `used + 1` ranks of a router row: the
/// margin of its picks and of their order.
fn keyGap(logits: []const f32, used: u32) f32 {
    var sorted: [limits.moe_experts_max]f32 = undefined;
    @memcpy(sorted[0..logits.len], logits);
    std.mem.sort(f32, sorted[0..logits.len], {}, std.sort.desc(f32));
    var gap: f32 = std.math.inf(f32);
    for (0..used) |rank| {
        gap = @min(gap, sorted[rank] - sorted[rank + 1]);
    }

    return gap;
}

/// The route ids of layer `layer` of row `row` of the last step of `r`.
fn routeIds(r: *Runner, layer: u32, row: u32) []const u32 {
    const used: usize = r.layout.used;
    const stride = Runner.prefill_rows_max * used;
    const ids = r.frames.route_stage.sliceTyped(u32, r.layout.layers * stride);
    return ids[layer * stride + row * used ..][0..used];
}

// -- tests ------------------------------------------------------------------

test "Qwen4FusedRunner: the logits stay in the bound, and the picks and routes equal the CPU" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try loadDevice(arena);
    const card = loaded.card;

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const r = try initRunner(&ctx, &loaded, .{});
    defer r.deinit();

    var pool: test_policy.Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();
    var cpu = try initCpu(arena, &loaded, &pool, test_window, 1);
    var probe: RouteProbe = try .init(arena, &card, 1);

    var worst: f64 = 0;
    var smallest_gap: f32 = std.math.inf(f32);
    var smallest_margin: f32 = std.math.inf(f32);
    var token: u32 = prompt[0];
    var pos: u32 = 0;
    while (pos < run_len) : (pos += 1) {
        const row: StepRow = .{ .slot = 0, .token = token, .pos = pos, .want_logits = true };
        probe.first_pos = pos;
        try cpu.stepBatchProbed(&.{row}, probe);
        const want = cpu.logits[0..vocab];
        const got = try r.step(token, pos);

        const share = errorShare(want, got);
        worst = @max(worst, share);
        if (share > logits_bound) {
            std.debug.print("qwen4 gpu: pos {d} error / largest logit {e:.3}\n", .{ pos, share });
            return error.TestUnexpectedResult;
        }

        const cpu_pick = pick(want);
        const gpu_pick = pick(got);
        smallest_margin = @min(smallest_margin, cpu_pick.margin);
        if (cpu_pick.id != gpu_pick.id) {
            const text = "qwen4 gpu: pick pos {d} cpu id {d} gpu id {d} cpu margin {e:.3}\n";
            std.debug.print(text, .{ pos, cpu_pick.id, gpu_pick.id, cpu_pick.margin });
            return error.TestExpectedEqual;
        }

        for (0..card.n_layers) |l| {
            const layer: u32 = @intCast(l);
            const gap = keyGap(probe.logitsOf(0, layer), probe.used);
            smallest_gap = @min(smallest_gap, gap);
            const cpu_ids = probe.idsOf(0, layer);
            const gpu_ids = routeIds(r, layer, 0);
            if (!std.mem.eql(u32, cpu_ids, gpu_ids)) {
                const text = "qwen4 gpu: route pos {d} layer {d} cpu {any} gpu {any} key gap " ++
                    "{e:.3}\n";
                std.debug.print(text, .{ pos, layer, cpu_ids, gpu_ids, gap });
                return error.TestExpectedEqual;
            }
        }

        token = if (pos + 1 < prompt.len) prompt[pos + 1] else cpu_pick.id;
    }

    std.debug.print(
        "qwen4 gpu: worst error / largest logit {e:.3} (bound {e:.1}), smallest pick margin " ++
            "{e:.3}, smallest key gap {e:.3}, {d} positions\n",
        .{ worst, logits_bound, smallest_margin, smallest_gap, run_len },
    );
    // No route of the run is a near tie, so the equal routes are a claim of the file.
    try testing.expect(smallest_gap > 1e-4);
}

test "Qwen4FusedRunner: a chunked prefill gives the logits of the decode of each token" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const loaded = try loadDevice(arena_state.allocator());

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const setups = [_]Setup{ .{}, .{ .kv_dtype = .f16 } };
    for (setups) |setup| {
        var decoded: Logits = undefined;
        var prefilled: Logits = undefined;
        {
            const r = try initRunner(&ctx, &loaded, setup);
            defer r.deinit();
            try decodeAll(r, &sequence, &decoded);
        }
        {
            const r = try initRunner(&ctx, &loaded, setup);
            defer r.deinit();
            try prefillAll(r, &prefilled);
        }

        // The logits differ by position, so the bits carry signal.
        var distinct: usize = 0;
        for (decoded, 0..) |x, i| {
            try testing.expect(std.math.isFinite(x));
            if (i >= vocab and x != decoded[i - vocab]) {
                distinct += 1;
            }
        }

        try testing.expect(distinct >= decoded.len / 2);
        try expectSameBits(&decoded, &prefilled);
    }
}

test "Qwen4FusedRunner: a BF16 engram table gives the bits of an f32 table of the same values" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const tables = [_]test_gguf.TableDtype{ .f32, .bf16, .iq4_nl };
    var logits: [tables.len]Logits = undefined;
    for (tables, &logits) |table_dtype, *out| {
        const loaded = try loadDeviceTable(arena, table_dtype);
        const r = try initRunner(&ctx, &loaded, .{});
        defer r.deinit();
        try decodeAll(r, &sequence, out);
    }

    try expectSameBits(&logits[0], &logits[1]);
    // A table of other values moves the logits, so the run reads the table.
    try testing.expect(!std.mem.eql(f32, &logits[0], &logits[2]));
}

test "Qwen4FusedRunner: a refused prefault fails no step and changes no bit" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const loaded = try loadDevice(arena_state.allocator());

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    var logits: [2][2]Logits = undefined;
    for (&logits, [_]bool{ false, true }) |*out, refuse| {
        for (out, 0..) |*run, prefill| {
            const r = try initRunner(&ctx, &loaded, .{});
            defer r.deinit();
            r.prefault.refuse_all = refuse;
            if (prefill == 0) {
                try decodeAll(r, &sequence, run);
            } else {
                try prefillAll(r, run);
            }

            // The table of this test is heap memory, which a kernel with no swap refuses.
            const steps: u64 = if (prefill == 0) sequence.len else chunks.len;
            if (refuse) {
                try testing.expectEqual(steps, r.prefault.refused);
            }
        }
    }

    try expectSameBits(&logits[0][0], &logits[1][0]);
    try expectSameBits(&logits[0][1], &logits[1][1]);
}

/// The position where the clone test forks.
const fork: u32 = 18;

/// `sequence` up to `fork`, then another tail.
const forked = sequence[0..fork].* ++ [_]u32{ 6, 0, 3, 7, 1, 5, 2, 2, 4, 0, 6, 3, 1, 7 };

/// The tokens that a slot holds before a clone replaces its state.
const stale = [_]u32{ 7, 7, 2, 0, 4, 6, 1, 3, 5, 5, 0, 2 };

test "Qwen4FusedRunner: a clone continues as its source, and a reset slot runs as a fresh one" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const loaded = try loadDevice(arena_state.allocator());

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    var decoded: [2]Logits = undefined;
    for ([_]*const [sequence.len]u32{ &sequence, &forked }, &decoded) |tokens, *out| {
        const r = try initRunner(&ctx, &loaded, .{});
        defer r.deinit();
        try decodeAll(r, tokens, out);
    }

    const r = try initRunner(&ctx, &loaded, .{ .n_slots = 2 });
    defer r.deinit();

    // Slot 1 holds other tokens first, so the clone must replace each of its KV rows, its
    // recurrent and engram states, and its history.
    var rows: [test_rows]StepRow = undefined;
    for (stale, 0..) |token, pos| {
        const at: u32 = @intCast(pos);
        try r.stepBatch(&.{.{ .slot = 1, .token = token, .pos = at, .want_logits = false }});
    }

    var pos: u32 = 0;
    while (pos < fork) : (pos += test_rows) {
        const len = @min(test_rows, fork - pos);
        try r.stepBatch(step_row.chunkRows(&rows, sequence[pos..][0..len], pos, .none));
    }

    try r.cloneSlotState(0, 1, fork);

    // The two slots step two tails in one batch, and each gives the decode logits of its tail.
    pos = fork;
    while (pos < sequence.len) : (pos += 1) {
        const pair = [_]StepRow{
            .{ .slot = 0, .token = sequence[pos], .pos = pos, .want_logits = true },
            .{ .slot = 1, .token = forked[pos], .pos = pos, .want_logits = true },
        };
        try r.stepBatch(&pair);
        try expectSameBits(decoded[0][pos * vocab ..][0..vocab], r.logits[0..vocab]);
        try expectSameBits(decoded[1][pos * vocab ..][0..vocab], r.logits[vocab..][0..vocab]);
    }

    // A reset slot reads none of its old rows and states: slot 1 runs the other sequence from
    // position 0.
    try r.resetSlotState(1);
    pos = 0;
    while (pos < sequence.len) : (pos += 1) {
        const token = sequence[pos];
        const row: StepRow = .{ .slot = 1, .token = token, .pos = pos, .want_logits = true };
        try r.stepBatch(&.{row});
        try expectSameBits(decoded[0][pos * vocab ..][0..vocab], r.logits[0..vocab]);
    }

    // A step at any other position than the next one refuses and changes nothing.
    const level = testing.log_level;
    testing.log_level = .err;
    defer testing.log_level = level;
    try testing.expectError(error.PositionNotNext, r.step(sequence[0], 0));
    try testing.expectError(error.PositionNotNext, r.cloneSlotState(1, 0, 3));
}

test "Qwen4FusedRunner: a bad row set refuses before any record and changes no state" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const loaded = try loadDevice(arena_state.allocator());

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const r = try initRunner(&ctx, &loaded, .{ .n_slots = 2 });
    defer r.deinit();
    try testing.expectEqual(@as(u32, 2), r.logitRowsMax());
    const history = try testing.allocator.dupe(u32, r.history);
    defer testing.allocator.free(history);

    const bad_token: u32 = @intCast(vocab);
    const Case = struct { err: anyerror, rows: []const StepRow };
    const cases = [_]Case{
        .{ .err = error.SlotOutOfRange, .rows = &.{
            .{ .slot = 2, .token = 1, .pos = 0, .want_logits = true },
        } },
        .{ .err = error.TokenOutOfRange, .rows = &.{
            .{ .slot = 0, .token = bad_token, .pos = 0, .want_logits = true },
        } },
        // A gap between the rows of one slot.
        .{ .err = error.RowsOutOfOrder, .rows = &.{
            .{ .slot = 0, .token = 1, .pos = 0, .want_logits = false },
            .{ .slot = 0, .token = 2, .pos = 2, .want_logits = true },
        } },
        // The rows of slot 0 are not adjacent.
        .{ .err = error.RowsOutOfOrder, .rows = &.{
            .{ .slot = 0, .token = 1, .pos = 0, .want_logits = false },
            .{ .slot = 1, .token = 2, .pos = 0, .want_logits = false },
            .{ .slot = 0, .token = 3, .pos = 1, .want_logits = true },
        } },
        // The logits rows are not a suffix.
        .{ .err = error.RowsOutOfOrder, .rows = &.{
            .{ .slot = 0, .token = 1, .pos = 0, .want_logits = true },
            .{ .slot = 1, .token = 2, .pos = 0, .want_logits = false },
        } },
        // Three logits rows, and the runner holds two.
        .{ .err = error.TooManyRows, .rows = &.{
            .{ .slot = 0, .token = 1, .pos = 0, .want_logits = true },
            .{ .slot = 0, .token = 2, .pos = 1, .want_logits = true },
            .{ .slot = 1, .token = 3, .pos = 0, .want_logits = true },
        } },
    };
    for (cases) |case| {
        try testing.expectError(case.err, r.stepBatch(case.rows));
    }

    try testing.expectError(error.TokenOutOfRange, r.step(bad_token, 0));
    {
        // A slot that starts past its next position refuses.
        const level = testing.log_level;
        testing.log_level = .err;
        defer testing.log_level = level;
        const late: StepRow = .{ .slot = 1, .token = 1, .pos = 1, .want_logits = true };
        try testing.expectError(error.PositionNotNext, r.stepBatch(&.{late}));
    }
    try testing.expectEqualSlices(u32, &.{ 0, 0 }, r.next_pos);
    try testing.expectEqualSlices(u32, history, r.history);

    // The refusals left every slot at position 0 with its first history, so a good step runs,
    // and both slots give one row.
    const pair = [_]StepRow{
        .{ .slot = 1, .token = sequence[0], .pos = 0, .want_logits = true },
        .{ .slot = 0, .token = sequence[0], .pos = 0, .want_logits = true },
    };
    try r.stepBatch(&pair);
    try expectSameBits(r.logits[0..vocab], r.logits[vocab..][0..vocab]);
    try testing.expectEqualSlices(u32, &.{ 1, 1 }, r.next_pos);
}

test "Qwen4FusedRunner: a decode step that fails after its submit leaves the slot refusing" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const loaded = try loadDevice(arena_state.allocator());

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const r = try initRunner(&ctx, &loaded, .{});
    defer r.deinit();

    const good = 3;
    var first: [good * vocab]f32 = undefined;
    for (sequence[0..good], 0..) |token, pos| {
        @memcpy(first[pos * vocab ..][0..vocab], try r.step(token, @intCast(pos)));
    }

    // The step of position 3 submits, and then the record of position 4 fails.
    r.fail_record_at = good + 1;
    try testing.expectError(error.InjectedRecordFailure, r.step(sequence[good], good));
    r.fail_record_at = null;

    const level = testing.log_level;
    testing.log_level = .err;
    defer testing.log_level = level;
    try testing.expectError(error.PositionNotNext, r.step(sequence[good], good));
    try testing.expectError(error.PositionNotNext, r.step(sequence[good + 1], good + 1));
    const row: StepRow = .{ .slot = 0, .token = sequence[good], .pos = good, .want_logits = true };
    try testing.expectError(error.PositionNotNext, r.stepBatch(&.{row}));

    // A reset slot runs as a fresh one.
    try r.resetSlotState(0);
    for (sequence[0..good], 0..) |token, pos| {
        const logits = try r.step(token, @intCast(pos));
        try expectSameBits(first[pos * vocab ..][0..vocab], logits);
    }
}

test "Qwen4FusedRunner: a window past the dense bound and a short budget allocate nothing" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const loaded = try loadDevice(arena_state.allocator());
    const card = &loaded.card;

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const before = zigferencer.ops_vulkan.hostBufferCount();

    // The dense bound of the card: the budget of the indexer and its open group.
    const ix = card.qwen4.?.indexer;
    const bound = zigferencer.gated_attention.denseMaxPositions(ix.budget, ix.group);
    try testing.expectError(
        error.ContextPastDenseBound,
        initRunner(&ctx, &loaded, .{ .window = bound + 1 }),
    );

    // One frame of every layer, and the spare frames of each size class.
    const needs = try Runner.frameNeeds(&loaded);
    const row = needs.rowBytes();
    const spare = needs.spareBytes();
    const Case = struct { err: anyerror, budget: Runner.FramesBudget };
    const cases = [_]Case{
        // The device budget does not hold the spare frames.
        .{ .err = error.DeviceFramesShort, .budget = .{ .bytes = .{
            .device = spare - 1,
            .host = 8 * row,
        } } },
        // Four device frames, and host memory for three of the four other experts.
        .{ .err = error.HostFramesShort, .budget = .{ .bytes = .{
            .device = spare + 4 * row,
            .host = 3 * row,
        } } },
        .{ .err = error.FramesPastExperts, .budget = .{ .device_frames = 9 } },
    };
    for (cases) |case| {
        const refused = initRunner(&ctx, &loaded, .{ .frames = .{ .budget = case.budget } });
        try testing.expectError(case.err, refused);
    }

    try testing.expectEqual(before, zigferencer.ops_vulkan.hostBufferCount());

    // The byte budget of exactly four device frames holds.
    const r = try initRunner(&ctx, &loaded, .{ .frames = .{ .budget = .{ .bytes = .{
        .device = spare + 4 * row,
        .host = 4 * row,
    } } } });
    defer r.deinit();
    try testing.expectEqual(@as(u32, 4), r.frames.tables[0].config.dev);
}

/// The tokens of the long runs: a fixed pseudo-random sequence.
fn longTokens(comptime n: usize) [n]u32 {
    var prng: std.Random.DefaultPrng = .init(0x51E4_0004);
    var out: [n]u32 = undefined;
    for (&out) |*t| {
        t.* = prng.random().uintLessThan(u32, vocab);
    }

    return out;
}

test "Qwen4FusedRunner: prefill chunks of 32 and 100 rows stay in the bound" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try loadDevice(arena);

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    // The chunks pass the per-row matmul bound: 32 rows take the batch kernel, 100 the GEMM.
    const wide = [_]u32{ 32, 100 };
    const total = wide[0] + wide[1];
    const tokens = longTokens(total);
    const r = try initRunner(&ctx, &loaded, .{ .max_rows = wide[1], .window = total });
    defer r.deinit();

    var pool: test_policy.Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();
    var cpu = try initCpu(arena, &loaded, &pool, total, 1);

    var pos: u32 = 0;
    var worst: f64 = 0;
    for (wide) |n| {
        var want: [vocab]f32 = undefined;
        for (tokens[pos..][0..n], pos..) |token, at| {
            @memcpy(&want, try cpu.step(token, @intCast(at)));
        }

        const got = try r.prefillBatch(tokens[pos..][0..n], pos);
        const share = errorShare(&want, got);
        worst = @max(worst, share);
        try testing.expectEqual(pick(&want).id, pick(got).id);
        pos += n;
    }

    std.debug.print("qwen4 gpu: wide chunks worst error / largest logit {e:.3}\n", .{worst});
    try testing.expect(worst <= logits_bound);
}

test "Qwen4FusedRunner: a row past one attention split stays in the bound, and keeps its bits" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try loadDevice(arena);

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const total = limits.attn_split_len + 24;
    const tokens = longTokens(total);
    const setup: Setup = .{ .window = total };
    const decoded = try arena.alloc(f32, total * vocab);

    var pool: test_policy.Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();
    var cpu = try initCpu(arena, &loaded, &pool, total, 1);
    var worst: f64 = 0;
    {
        const r = try initRunner(&ctx, &loaded, setup);
        defer r.deinit();
        for (tokens, 0..) |token, pos| {
            const want = try cpu.step(token, @intCast(pos));
            const got = try r.step(token, @intCast(pos));
            @memcpy(decoded[pos * vocab ..][0..vocab], got);
            // The rows from position 256 read their KV rows through the split passes.
            if (pos + 8 >= limits.attn_split_len) {
                worst = @max(worst, errorShare(want, got));
            }
        }
    }

    std.debug.print("qwen4 gpu: split rows worst error / largest logit {e:.3}\n", .{worst});
    try testing.expect(worst <= logits_bound);

    // Chunks of 8 rows cross the split inside a step, and each last row keeps its decode bits.
    const r = try initRunner(&ctx, &loaded, setup);
    defer r.deinit();
    var pos: u32 = 0;
    while (pos < total) : (pos += test_rows) {
        const got = try r.prefillBatch(tokens[pos..][0..test_rows], pos);
        const last = pos + test_rows - 1;
        try expectSameBits(decoded[last * vocab ..][0..vocab], got);
    }
}

/// One checkpoint value of a probed step.
const Capture = struct {
    cp: Checkpoint,
    layer: ?u32,
    pos: u32,
    part: u32,
    floats: []const f32 = &.{},
    ids: []const u32 = &.{},
};

/// A probe that keeps every value that a runner hands to it.
const CaptureProbe = struct {
    pub const active = true;

    arena: Allocator,
    list: *std.ArrayList(Capture),

    pub fn floats(
        self: CaptureProbe,
        cp: Checkpoint,
        layer: ?u32,
        r: StepRow,
        part: u32,
        x: []const f32,
    ) void {
        const kept = self.arena.dupe(f32, x) catch @panic("out of memory");
        self.keep(.{ .cp = cp, .layer = layer, .pos = r.pos, .part = part, .floats = kept });
    }

    pub fn ids(
        self: CaptureProbe,
        cp: Checkpoint,
        layer: ?u32,
        r: StepRow,
        part: u32,
        x: []const u32,
    ) void {
        const kept = self.arena.dupe(u32, x) catch @panic("out of memory");
        self.keep(.{ .cp = cp, .layer = layer, .pos = r.pos, .part = part, .ids = kept });
    }

    fn keep(self: CaptureProbe, entry: Capture) void {
        self.list.append(self.arena, entry) catch @panic("out of memory");
    }

    fn find(list: []const Capture, want: Capture) ?Capture {
        for (list) |c| {
            const same_point = c.cp == want.cp and c.layer == want.layer;
            if (same_point and c.pos == want.pos and c.part == want.part) return c;
        }

        return null;
    }
};

test "Qwen4FusedRunner: a probed step keeps the logits bits and gives the CPU checkpoints" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try loadDevice(arena);
    const card = loaded.card;
    const layers = card.n_layers;
    const used = card.moe.?.experts_used;

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    // Three decode steps, then a chunk of 5 rows whose last row wants logits.
    const lead = 3;
    const n = 5;
    var rows_buf: [test_rows]StepRow = undefined;
    const rows = step_row.chunkRows(&rows_buf, sequence[lead..][0..n], lead, .last_row);
    const last_pos = lead + n - 1;

    var plain: [vocab]f32 = undefined;
    {
        const r = try initRunner(&ctx, &loaded, .{});
        defer r.deinit();
        for (sequence[0..lead], 0..) |token, pos| {
            _ = try r.step(token, @intCast(pos));
        }
        try r.stepBatch(rows);
        @memcpy(&plain, r.logits[0..vocab]);
    }

    var pool: test_policy.Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();
    var cpu = try initCpu(arena, &loaded, &pool, test_window, test_rows);
    var want_list: std.ArrayList(Capture) = .empty;
    var got_list: std.ArrayList(Capture) = .empty;
    for (sequence[0..lead], 0..) |token, pos| {
        _ = try cpu.step(token, @intCast(pos));
    }
    try cpu.stepBatchProbed(rows, CaptureProbe{ .arena = arena, .list = &want_list });

    const r = try initRunner(&ctx, &loaded, .{});
    defer r.deinit();
    for (sequence[0..lead], 0..) |token, pos| {
        _ = try r.step(token, @intCast(pos));
    }
    try r.stepBatchProbed(rows, CaptureProbe{ .arena = arena, .list = &got_list });
    try expectSameBits(&plain, r.logits[0..vocab]);

    // Each value of the GPU probe has its CPU value, inside the bound of its checkpoint.
    var counts: std.EnumArray(Checkpoint, u32) = .initFill(0);
    var worst: std.EnumArray(Checkpoint, f64) = .initFill(0);
    for (got_list.items) |got| {
        const want = CaptureProbe.find(want_list.items, got) orelse {
            std.debug.print("qwen4 gpu: probe value {t} with no CPU value\n", .{got.cp});
            return error.TestUnexpectedResult;
        };
        counts.getPtr(got.cp).* += 1;
        if (got.cp == .ffn_expert_ids) {
            try testing.expectEqualSlices(u32, want.ids, got.ids);
            // The route stage of the frames holds the ids of the same layer and row.
            const stage = routeIds(r, got.layer.?, got.pos - lead);
            try testing.expectEqualSlices(u32, got.ids, stage);
            continue;
        }

        try testing.expectEqual(want.floats.len, got.floats.len);
        if (got.cp == .embed) {
            try expectSameBits(want.floats, got.floats);
            continue;
        }

        const share = errorShare(want.floats, got.floats);
        worst.getPtr(got.cp).* = @max(worst.get(got.cp), share);
    }

    for (std.enums.values(Checkpoint)) |cp| {
        if (worst.get(cp) > logits_bound) {
            std.debug.print("qwen4 gpu: probe {t} error share {e:.3}\n", .{ cp, worst.get(cp) });
            return error.TestUnexpectedResult;
        }
    }
    std.debug.print("qwen4 gpu: probe worst shares: engram {e:.3}, attn_mix {e:.3}, " ++
        "ffn_residual {e:.3}, ffn_expert_sum {e:.3}, final_norm {e:.3}\n", .{
        worst.get(.engram),         worst.get(.attn_mix),   worst.get(.ffn_residual),
        worst.get(.ffn_expert_sum), worst.get(.final_norm),
    });

    // The probe sees the routes of every row, and every other checkpoint of the last row.
    const per_row = [_]Checkpoint{ .embed, .ffn_router_logits, .ffn_expert_ids };
    for (per_row) |cp| {
        const per_step: u32 = if (cp == .embed) n else n * layers;
        try testing.expectEqual(per_step, counts.get(cp));
    }
    const per_layer = [_]Checkpoint{
        .attn_mix,     .attn_output, .ffn_mix, .ffn_route_weights, .ffn_expert_sum, .ffn_shexp,
        .ffn_residual,
    };
    for (per_layer) |cp| {
        try testing.expectEqual(layers, counts.get(cp));
    }
    try testing.expectEqual(layers * used, counts.get(.ffn_down_proj));
    try testing.expectEqual(layers, counts.get(.attn_residual) + counts.get(.mixer_residual));
    try testing.expectEqual(@as(u32, 1), counts.get(.engram));
    try testing.expectEqual(@as(u32, 1), counts.get(.final_norm));
    try testing.expectEqual(@as(u32, 1), counts.get(.logits));
    for (got_list.items) |got| {
        if (got.cp == .embed or got.cp == .ffn_router_logits or got.cp == .ffn_expert_ids) continue;
        try testing.expectEqual(@as(u32, last_pos), got.pos);
    }
}

// -- sparse attention -------------------------------------------------------

/// The window of the sparse runs. The dense bound of the sparse file is 263 positions, so the
/// last rows pick 65 of 80 groups.
const sparse_window: u32 = 320;

/// The positions that a sparse run fills by chunks before its first decode step: one split.
const sparse_lead: u32 = limits.attn_split_len;

comptime {
    assert(sparse_lead % test_rows == 0);
    assert(sparse_window % test_rows == 0);
}

fn loadSparse(arena: Allocator) !loader.Loaded {
    return loadSparseAt(arena, .short);
}

/// The sparse file with the indexer budget `budget`.
fn loadSparseAt(arena: Allocator, budget: test_gguf.SparseBudget) !loader.Loaded {
    const files = try test_gguf.buildQwen4Device(arena, .{ .shards = 1, .sparse = budget });
    const name = "qwen4-sparse.gguf";
    const parsed = try zigferencer.parser.parse(arena, files[0].bytes);
    const card = try loader.cardFromParsed(parsed, name, .debug);
    const refs = try loader.bindTensors(arena, parsed, files[0].bytes, name, .debug);
    return .{ .shards = &.{}, .parsed = parsed, .card = card, .tensors = refs };
}

/// The indexer of the card of `loaded`.
fn indexShape(loaded: *const loader.Loaded) zigferencer.indexer.Shape {
    const ix = loaded.card.qwen4.?.indexer;
    return .{
        .heads = ix.heads,
        .key_width = ix.key_width,
        .budget = ix.budget,
        .group = ix.group,
    };
}

/// Fill `slot` of `r` with `tokens` from position 0 in chunks of `test_rows` rows, with no head.
fn fillSlot(r: *Runner, slot: u32, tokens: []const u32) !void {
    var rows: [test_rows]StepRow = undefined;
    var pos: u32 = 0;
    while (pos < tokens.len) : (pos += test_rows) {
        const len = @min(test_rows, tokens.len - pos);
        for (rows[0..len], tokens[pos..][0..len], pos..) |*row, token, at| {
            row.* = .{ .slot = slot, .token = token, .pos = @intCast(at), .want_logits = false };
        }
        try r.stepBatch(rows[0..len]);
    }
}

test "Qwen4FusedRunner: in a long window, a row at or under the bound keeps its dense bits" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const loaded = try loadSparse(arena_state.allocator());
    const bound = indexShape(&loaded).denseMax();
    const tokens = longTokens(sparse_window);

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const dense = try initRunner(&ctx, &loaded, .{ .window = bound });
    defer dense.deinit();
    const long = try initRunner(&ctx, &loaded, .{ .window = sparse_window });
    defer long.deinit();
    try testing.expect(!dense.index_on);
    try testing.expect(long.index_on);

    // The long window records the index keys and the group keys beside the dense kernels.
    var pos: u32 = 0;
    var want: [vocab]f32 = undefined;
    while (pos < bound) : (pos += test_rows) {
        const len = @min(test_rows, bound - pos);
        @memcpy(&want, try dense.prefillBatch(tokens[pos..][0..len], pos));
        try expectSameBits(&want, try long.prefillBatch(tokens[pos..][0..len], pos));
    }
}

test "Qwen4FusedRunner: past the bound, the logits hold and the selections equal the CPU" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try loadSparse(arena);
    const shape = indexShape(&loaded);
    const tokens = longTokens(sparse_window);

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const r = try initRunner(&ctx, &loaded, .{ .window = sparse_window });
    defer r.deinit();
    var pool: test_policy.Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();
    var cpu = try initCpu(arena, &loaded, &pool, sparse_window, test_rows);

    try fillSlot(r, 0, tokens[0..sparse_lead]);
    var pos: u32 = 0;
    while (pos < sparse_lead) : (pos += test_rows) {
        try cpu.prefillBatchNoLogits(tokens[pos..][0..test_rows], pos);
    }

    var worst: f64 = 0;
    var lists: u32 = 0;
    var dropped: u32 = 0;
    while (pos < sparse_window) : (pos += 1) {
        const token = tokens[pos];
        const row = [1]StepRow{.{ .slot = 0, .token = token, .pos = pos, .want_logits = true }};
        var want_list: std.ArrayList(Capture) = .empty;
        var got_list: std.ArrayList(Capture) = .empty;
        try cpu.stepBatchProbed(&row, CaptureProbe{ .arena = arena, .list = &want_list });
        try r.stepBatchProbed(&row, CaptureProbe{ .arena = arena, .list = &got_list });

        const count = pos + 1;
        for (got_list.items) |got| {
            const want = CaptureProbe.find(want_list.items, got) orelse {
                std.debug.print("qwen4 gpu: probe value {t} with no CPU value\n", .{got.cp});
                return error.TestUnexpectedResult;
            };
            switch (got.cp) {
                .ffn_expert_ids => try testing.expectEqualSlices(u32, want.ids, got.ids),
                .attn_selection => {
                    // The picked groups ascend below the candidates, and the open group follows.
                    const open = count % shape.group != 0;
                    const picked = shape.picked(count);
                    try testing.expectEqual(picked + @intFromBool(open), got.ids.len);
                    for (got.ids[0..picked], 0..) |g, i| {
                        try testing.expect(g < shape.candidates(count));
                        if (i > 0) {
                            try testing.expect(got.ids[i - 1] < g);
                        }
                    }
                    if (open) {
                        try testing.expectEqual(shape.candidates(count), got.ids[picked]);
                    }
                    try testing.expectEqualSlices(u32, want.ids, got.ids);
                    lists += 1;
                    dropped += shape.candidates(count) - picked;
                },
                .logits => {
                    worst = @max(worst, errorShare(want.floats, got.floats));
                    try testing.expectEqual(pick(want.floats).id, pick(got.floats).id);
                },
                else => {},
            }
        }

        // A CPU selection has its GPU list too.
        for (want_list.items) |want| {
            if (want.cp != .attn_selection) continue;
            try testing.expect(CaptureProbe.find(got_list.items, want) != null);
        }
    }

    std.debug.print("qwen4 gpu: sparse rows worst error / largest logit {e:.3}, {d} lists, " ++
        "{d} groups not picked\n", .{ worst, lists, dropped });
    try testing.expect(worst <= logits_bound);
    // Each row past the bound gives one list for each of the 2 attention layers.
    const sparse_rows = sparse_window - shape.denseMax();
    try testing.expectEqual(2 * sparse_rows, lists);
    try testing.expect(dropped > lists);
}

test "Qwen4FusedRunner: past the bound, a chunked prefill gives the logits of each decode step" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try loadSparse(arena);
    const tokens = longTokens(sparse_window);
    const tail = sparse_window - sparse_lead;
    const decoded = try arena.alloc(f32, tail * vocab);

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    for ([_]dtype.KvDtype{ .f32, .f16 }) |kv_dtype| {
        const setup: Setup = .{ .window = sparse_window, .kv_dtype = kv_dtype };
        {
            const r = try initRunner(&ctx, &loaded, setup);
            defer r.deinit();
            try fillSlot(r, 0, tokens[0..sparse_lead]);
            for (tokens[sparse_lead..], sparse_lead..) |token, pos| {
                const got = try r.step(token, @intCast(pos));
                @memcpy(decoded[(pos - sparse_lead) * vocab ..][0..vocab], got);
            }
        }

        // The chunks cross the bound inside a step, and each closes two groups.
        const r = try initRunner(&ctx, &loaded, setup);
        defer r.deinit();
        try fillSlot(r, 0, tokens[0..sparse_lead]);
        var pos: u32 = sparse_lead;
        while (pos < sparse_window) : (pos += test_rows) {
            const got = try r.prefillBatch(tokens[pos..][0..test_rows], pos);
            const last = pos + test_rows - 1 - sparse_lead;
            try expectSameBits(decoded[last * vocab ..][0..vocab], got);
        }
    }
}

test "Qwen4FusedRunner: past the bound, two slots, a clone, and a reset slot keep their bits" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try loadSparse(arena);
    const shape = indexShape(&loaded);
    const tokens = longTokens(sparse_window);
    const other_all = longTokens(sparse_window + 5);
    const other = other_all[5..];
    // Slot 0 holds an open group of two index keys past the bound, and slot 1 one of three.
    const at: u32 = 286;
    const other_at: u32 = at + 5;
    // 16 mixed steps of one row a slot: each slot closes 4 groups, and the later rows score
    // them. Then 2 mixed steps of one run of 4 rows a slot.
    const single = 16;
    const run_rows = 4;
    const mixed = single + 2 * run_rows;
    const tail = 8;
    comptime assert(other_at + mixed <= sparse_window);
    comptime assert(at + mixed + tail <= sparse_window);
    comptime assert(2 * run_rows <= test_rows);
    try testing.expect(!shape.isDense(at));
    try testing.expect(at % shape.group == 2);

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    var alone: [mixed * vocab]f32 = undefined;
    {
        const r = try initRunner(&ctx, &loaded, .{ .window = sparse_window });
        defer r.deinit();
        try fillSlot(r, 0, other[0..other_at]);
        for (other[other_at..][0..mixed], 0..) |token, i| {
            const step: u32 = @intCast(i);
            @memcpy(alone[i * vocab ..][0..vocab], try r.step(token, other_at + step));
        }
    }

    const r = try initRunner(&ctx, &loaded, .{ .window = sparse_window, .n_slots = 2 });
    defer r.deinit();
    try fillSlot(r, 1, other[0..other_at]);
    try fillSlot(r, 0, tokens[0..at]);

    // Two slots at two sequences step in one batch. Slot 1 reads its own group keys and its own
    // open group, so its rows give the bits of the run of its sequence alone. The replay after
    // the reset below checks the rows of slot 0.
    var kept: [mixed * vocab]f32 = undefined;
    @memset(&kept, std.math.nan(f32));
    for (0..single) |i| {
        const step: u32 = @intCast(i);
        const pair = [_]StepRow{
            .{ .slot = 0, .token = tokens[at + i], .pos = at + step, .want_logits = true },
            .{
                .slot = 1,
                .token = other[other_at + i],
                .pos = other_at + step,
                .want_logits = true,
            },
        };
        try r.stepBatch(&pair);
        try expectSameBits(alone[i * vocab ..][0..vocab], r.logits[vocab..][0..vocab]);
        @memcpy(kept[i * vocab ..][0..vocab], r.logits[0..vocab]);
    }

    // A step of one run of 4 rows a slot, slot 0 first and then slot 1 first. Each run closes a
    // group with the entries of the open group of its slot, and the last row of the step gives
    // the bits of its sequence alone.
    var rows: [2 * run_rows]StepRow = undefined;
    for ([2][2]u32{ .{ 0, 1 }, .{ 1, 0 } }, 0..) |order, n| {
        const done: u32 = @intCast(single + n * run_rows);
        for (order, 0..) |slot, k| {
            const ids = if (slot == 0) tokens[at + done ..] else other[other_at + done ..];
            const first = (if (slot == 0) at else other_at) + done;
            for (rows[k * run_rows ..][0..run_rows], ids[0..run_rows], first..) |*row, token, p| {
                row.* = .{ .slot = slot, .token = token, .pos = @intCast(p), .want_logits = false };
            }
        }

        rows[rows.len - 1].want_logits = true;
        try r.stepBatch(&rows);
        const last = (done + run_rows - 1) * vocab;
        if (order[1] == 1) {
            try expectSameBits(alone[last..][0..vocab], r.logits[0..vocab]);
        } else {
            @memcpy(kept[last..][0..vocab], r.logits[0..vocab]);
        }
    }

    // The clone replaces the group keys and the open group of slot 1 with the KV rows and the
    // states. The two slots then step the same tail, and each row gives the same bits.
    const split_at = at + mixed;
    try r.cloneSlotState(0, 1, split_at);
    for (tokens[split_at..][0..tail], split_at..) |token, p| {
        const pos: u32 = @intCast(p);
        const pair = [_]StepRow{
            .{ .slot = 0, .token = token, .pos = pos, .want_logits = true },
            .{ .slot = 1, .token = token, .pos = pos, .want_logits = true },
        };
        try r.stepBatch(&pair);
        try expectSameBits(r.logits[0..vocab], r.logits[vocab..][0..vocab]);
    }

    // A reset slot reads no group key and no open group entry of its old sequence. Its replay of
    // the sequence of slot 0 gives the bits that slot 0 gave in the mixed steps.
    try r.resetSlotState(1);
    try fillSlot(r, 1, tokens[0..at]);
    var replay: [mixed * vocab]f32 = undefined;
    for (tokens[at..][0..mixed], at..) |token, p| {
        const pos: u32 = @intCast(p);
        const row: StepRow = .{ .slot = 1, .token = token, .pos = pos, .want_logits = true };
        try r.stepBatch(&.{row});
        @memcpy(replay[(pos - at) * vocab ..][0..vocab], r.logits[0..vocab]);
    }
    try expectSameBits(&replay, &kept);
}

/// A probe that keeps the selection lists, the expert ids, and the logits alone.
const ListProbe = struct {
    pub const active = true;

    arena: Allocator,
    list: *std.ArrayList(Capture),

    pub fn floats(
        self: ListProbe,
        cp: Checkpoint,
        layer: ?u32,
        r: StepRow,
        part: u32,
        x: []const f32,
    ) void {
        if (cp != .logits) return;

        const inner: CaptureProbe = .{ .arena = self.arena, .list = self.list };
        inner.floats(cp, layer, r, part, x);
    }

    pub fn ids(
        self: ListProbe,
        cp: Checkpoint,
        layer: ?u32,
        r: StepRow,
        part: u32,
        x: []const u32,
    ) void {
        const inner: CaptureProbe = .{ .arena = self.arena, .list = self.list };
        inner.ids(cp, layer, r, part, x);
    }
};

test "Qwen4FusedRunner: wide chunks past the bound select in passes, as the CPU selects" {
    // Nine chunks of 128 rows, then decode steps. The third chunk holds rows on both sides of
    // the bound of 263 positions.
    try expectWideSelections(.short, 9);
}

test "Qwen4FusedRunner: at the Qwen4 budget, rows past 2051 positions select as the CPU selects" {
    // 17 chunks of 128 rows, then decode steps. The last chunk holds rows on both sides of the
    // bound of 2051 positions, and a sparse row picks 512 of its groups and reads 9 splits.
    try expectWideSelections(.model, 17);
}

/// Prefill `n_chunks` chunks of 128 rows of the sparse file at `budget`, then decode a tail, on
/// the GPU and on the CPU. A chunk selects its rows in 16 passes, and a row past 1024 positions
/// has the candidates of two chunks of the selection kernels. The list and the routes of every
/// row equal the CPU, and the pick of the last row of each step equals the CPU pick.
fn expectWideSelections(budget: test_gguf.SparseBudget, comptime n_chunks: u32) !void {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try loadSparseAt(arena, budget);
    const shape = indexShape(&loaded);
    const wide = Runner.prefill_rows_max;
    const tail = 6;
    const total = n_chunks * wide + tail;
    comptime assert(wide / limits.index_select_rows == 16);
    try testing.expect(shape.candidates(total) > zigferencer.ops_vulkan.indexer.chunk);
    try testing.expect(!shape.isDense(total - tail));
    const tokens = longTokens(total);

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const r = try initRunner(&ctx, &loaded, .{ .max_rows = wide, .window = total });
    defer r.deinit();
    var pool: test_policy.Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();
    var cpu = try initCpu(arena, &loaded, &pool, total, 1);

    var worst: f64 = 0;
    var lists: u32 = 0;
    var rows_buf: [wide]StepRow = undefined;
    var pos: u32 = 0;
    while (pos < total) {
        // The CPU steps one row at a time. Both probes keep the list and the routes of every row.
        const len: u32 = if (pos < n_chunks * wide) wide else 1;
        var want_list: std.ArrayList(Capture) = .empty;
        var got_list: std.ArrayList(Capture) = .empty;
        for (tokens[pos..][0..len], pos..) |token, at| {
            const p: u32 = @intCast(at);
            const one = [1]StepRow{.{ .slot = 0, .token = token, .pos = p, .want_logits = true }};
            try cpu.stepBatchProbed(&one, ListProbe{ .arena = arena, .list = &want_list });
        }

        const rows = step_row.chunkRows(&rows_buf, tokens[pos..][0..len], pos, .last_row);
        try r.stepBatchProbed(rows, ListProbe{ .arena = arena, .list = &got_list });

        const last = pos + len - 1;
        for (want_list.items) |want| {
            // The GPU step gives the logits of its last row alone.
            if (want.cp == .logits and want.pos != last) continue;

            const got = CaptureProbe.find(got_list.items, want) orelse {
                std.debug.print("qwen4 gpu: no GPU value of {t} at {d}\n", .{ want.cp, want.pos });
                return error.TestUnexpectedResult;
            };
            if (want.cp == .logits) {
                worst = @max(worst, errorShare(want.floats, got.floats));
                try testing.expectEqual(pick(want.floats).id, pick(got.floats).id);
                continue;
            }

            try testing.expectEqualSlices(u32, want.ids, got.ids);
            lists += @intFromBool(want.cp == .attn_selection);
        }

        pos += len;
    }

    // A wide step takes the GEMM, and its logits bound is the claim of the wide chunk test
    // above. This test states the discrete values: the list and the routes of every row.
    std.debug.print("qwen4 gpu: wide sparse chunks at budget {d}: worst error / largest logit " ++
        "{e:.3}, {d} lists\n", .{ shape.budget, worst, lists });
    // Each row past the bound gives one list for each of the 2 attention layers.
    try testing.expectEqual(2 * (total - shape.denseMax()), lists);
}
