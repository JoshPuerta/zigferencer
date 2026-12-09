//! The Inkling-2 GPU runner on the tiny Inkling file of `test_gguf`.
//!
//! Bound. The logits of each position stay inside the bound of the f64 reference logits: four
//! times the dot lengths of the longest path, in u, of the largest logit. An f64 forward of the
//! model, separate from the runners, gave the reference logits of `sequence` once, on the file of
//! `loadTiny`. The tables keep them rounded to f32, as bits. `reference_test.zig` holds the steps
//! that make them again. The GPU picks equal the CPU picks of this build at every position where
//! the CPU margin between the first and the second logit passes both bounds.
//!
//! Input form. In a `-Dmatmul-input=q8` build the GPU gate-up reads each input a within
//! `q8_input.input_error_max` (delta) of its block max m, and the CPU runner keeps f32. An f32
//! input errs by u |a|, but m has no bound in |a|: m is at most the sum of the 32 |a| of its block.
//! So the path model counts the q8 input of each visit as a dot term of `ceil(32 delta / u)`
//! units. The GPU bound grows by that term, and the CPU bound stays. The pick test lists each pick
//! that differs, with its position, both ids, and the CPU margin. A flip passes only inside both
//! bounds.
//!
//! Bits. A chunked prefill gives the logits of the decode of each token, bit for bit, at f32 and
//! f16 KV. A ring that wraps gives the bits of a ring that never wraps. A clone continues as its
//! source, and a reset slot runs as a fresh one. The chunks stay at 8 rows, inside the per-row
//! matmul bound of the driver, so every matmul takes one matvec per row.
//!
//! Wide steps. A prefill chunk of 40 rows and a step of 12 slots with 9 logits rows pass the
//! per-row matmul bound and take two head chunks, so they compare against the f64 bound only.
//!
//! Probe. A probed step gives the logits bits of a plain step, and hands the routes of every row
//! and visit to the probe. The router logits of the probe stay inside twice the bound of the CPU
//! probe of the same steps, and the expert ids equal the CPU ids where the key gaps pass the bound.
//!
//! Refusals. A bad row set, a decode step that fails after its submit, and a weight that no GPU
//! kernel reads each give a typed error. The first leaves the state as it was. The second leaves
//! the slot refusing until a reset. The third refuses on the GPU path, and the CPU runner runs it.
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
const Runner = zigferencer.family.Of(.inkling2_loop).Fused;
const CpuRunner = zigferencer.family.Of(.inkling2_loop).Cpu;
const Context = zigferencer.vulkan_ctx.Context;
const q8_input = zigferencer.q8_input;

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const testing = std.testing;

// -- fixtures ---------------------------------------------------------------

/// The window of every runner here.
const test_window: u32 = 40;

/// The most rows of one step: the per-row matmul bound of every driver.
const test_rows: u32 = 8;

const vocab = test_gguf.tokens.len;

/// The tokens of the test sequences: 36 positions, past four laps of the smallest ring.
const sequence = [_]u32{
    3, 1, 4, 1, 5, 2, 6, 5, 3, 5, 0, 7, 2, 4, 6, 7, 1, 0,
    5, 3, 7, 2, 1, 6, 0, 4, 4, 3, 2, 7, 6, 1, 5, 0, 2, 3,
};

/// The position where the clone test forks: past one lap of the smallest ring.
const fork: u32 = 18;

/// `sequence` up to `fork`, then another tail.
const forked = sequence[0..fork].* ++ [_]u32{
    6, 0, 3, 7, 1, 5, 2, 2, 4, 0, 6, 3, 1, 7, 5, 4, 0, 6,
};

/// The tokens that a slot holds before a clone replaces its state.
const stale = [_]u32{ 7, 7, 2, 0, 4, 6, 1, 3, 5, 5, 0, 2 };

/// The chunk sizes of a chunked prefill of `sequence`, at most `test_rows` each.
const chunks = [_]u32{ 3, 1, 8, 5, 8, 2, 1, 4, 4 };

const Logits = [sequence.len * vocab]f32;

/// The f32 bits of the reference logits of `sequence`: one line per position, `vocab` logits each.
const sequence_logits = [sequence.len * vocab]u32{
    0x3f2d6349, 0xbed7f88e, 0xc04650c2, 0x3f500061, 0xbeb9a5f4, 0x3f3f1af5, 0x3fcb5ede, 0xc021239e,
    0x402e0191, 0x3f20472a, 0x3f55fd94, 0xbf61e4c4, 0x3fd80cd6, 0x3f6cbd6d, 0x3f88c612, 0xbfcb23ff,
    0xc033e010, 0x3fbe7959, 0xbe819d31, 0x3f3135ee, 0xbe4ac79a, 0xbf75271c, 0xbf7c3834, 0x3e4d5b13,
    0xbd84496e, 0x3fb257ce, 0xbfc7cbf0, 0x3fb05d5e, 0xc0037730, 0xbf0b8538, 0x3fac3629, 0x3f52e268,
    0xbf522ca2, 0xbd60af97, 0x3ea3fdee, 0x3f2b5a91, 0x3eb13a36, 0xbe9251e1, 0x3fce7c3d, 0xc02d1cb7,
    0xbfbde44e, 0xc00648ca, 0xc00dd951, 0x3ea1f83a, 0xbfd56a3e, 0xbcadc1cd, 0xbdfec50c, 0x4044e697,
    0xc01d56eb, 0xbffbee7c, 0x3f7682ce, 0xbf9f5d80, 0xbf810e2f, 0xc011577f, 0xc02fdff7, 0x3ea6e990,
    0xbe64a5f1, 0xbc4aa46d, 0x3f8e8801, 0xbdeb851e, 0xbf25d35c, 0x3f82408d, 0x3d330bb7, 0xc04bf890,
    0xbfba52ba, 0x3ed3fb0f, 0xbf3a2767, 0xbf57bf20, 0xbf3c8ed9, 0xc0257869, 0xbeaae6aa, 0xbe8e3515,
    0xbf6ece65, 0xbf3e0e32, 0x3f778677, 0xbe85330c, 0xbfd75dae, 0xbe87a1d9, 0xbe79f91b, 0xc029f162,
    0x3f3a418f, 0xbe2b4a90, 0xbf8ef5e8, 0xbf97e054, 0xc00f4596, 0xbfbe94f7, 0xbfc2dafb, 0x3f03bd68,
    0x3f1e0323, 0x3fe75542, 0xbfcb9955, 0xc014ec5b, 0xbf007cec, 0xbf88ac48, 0x3f70072b, 0xbe44b59e,
    0xbf4633e9, 0xbfb04f45, 0xbff4e5c6, 0xbffec592, 0xbff3e210, 0x3db8b595, 0xbde333b8, 0xbe1c3375,
    0xc009f2eb, 0xbf10b993, 0x3e6eaf0b, 0xbf40da07, 0xbe7ed75e, 0xc0065a30, 0xbf36c964, 0x3dc83a1f,
    0x3fa63fbd, 0xbf5dfd94, 0x3fc7929c, 0xbf0c2929, 0xbfd01ee9, 0xc08c4a56, 0xbfdba864, 0x3ffe251c,
    0xbe81acfd, 0x3f777f85, 0xbefb130c, 0xbf5cd6d3, 0x3f6a44a3, 0x3f003dfc, 0x3f31f4a7, 0xbf487825,
    0xbe0b8b1b, 0xbf8d6bbb, 0xbfde8ab6, 0x3efcc284, 0xbfa95945, 0xbf312163, 0xbf6b6b1e, 0xc07273c6,
    0x3db0b798, 0xc040d266, 0xbfad1656, 0xbf1bdb5c, 0xbf3bfc9e, 0xbe129022, 0x3f4356af, 0xbfc2dad2,
    0xbe313f5b, 0xbf88d8df, 0x3fda8111, 0xbf75ec77, 0xbfcbe782, 0xbf0f7bfb, 0x3ef8e639, 0xbfdb2f97,
    0xbf088ae2, 0xbea11251, 0xbf3279e5, 0x3f482ace, 0xbfaef0f5, 0xbf19f1a3, 0xbe65604a, 0xbff351bc,
    0xbeedec90, 0x3ed49540, 0xbfd45ae9, 0x3f443214, 0xbe3d9ff7, 0xbda116be, 0x3f3d6d01, 0xbfaa5cc5,
    0xbfa46914, 0xbdd99d11, 0xbf3735d8, 0x3fae0fa5, 0x3f8f46c8, 0x3f368d65, 0x3fdeae90, 0xc0a33a4a,
    0xbfbf151a, 0x3f3a4c5c, 0x3e805fde, 0xbff491bd, 0xbece9453, 0xbeed4559, 0x3ee782a4, 0xbfe180f2,
    0xbefe5f4d, 0x3e4572ff, 0xbf14bd9a, 0xbe81633e, 0xc06bfa61, 0xbfed657c, 0xbf453ec7, 0x4014463a,
    0x3f9f20ac, 0xbf3e3eb9, 0xbeb38e30, 0x3cbacfbf, 0xbe92a970, 0xbec52ad7, 0xbe9020a8, 0xbf4675ec,
    0xbf27cf70, 0x3e99dd31, 0xbedc9891, 0xbf46a9bb, 0xbf142e43, 0xbf96e885, 0x3ff6014f, 0x400006c5,
    0x400593de, 0xbf009c9c, 0x3fe44e30, 0xbcafb562, 0x3f865c57, 0xbf070976, 0xbecb8ff3, 0xbfb31984,
    0xbfc709a9, 0xbd37b9b9, 0xbf8e8916, 0xbeab2522, 0xc042aa75, 0xbeeb25bf, 0xbf87d0c2, 0x3f4abae6,
    0x3f43c319, 0xbfa5f8e6, 0xbf0d68fb, 0xbfe82562, 0xc0074aff, 0xbf80b7b4, 0x3ee57d55, 0xbef38700,
    0xbec20fee, 0x3f85d780, 0xbf66acf6, 0xbfc5763c, 0xbee95442, 0xbfca9685, 0xbe14fcec, 0xc004f333,
    0xc04e1068, 0xbf830bba, 0xbfbaaed7, 0x3d1be1b0, 0x3e17853c, 0xbf579c79, 0xbead8fef, 0xbfbd3872,
    0x401711cb, 0x3faed622, 0x3e3f34f8, 0xbfa7adb9, 0xbf52751b, 0xbf4427e7, 0x40024265, 0xc04aaf03,
    0xbf415616, 0xbfd2bfa2, 0x3febd187, 0xbf862935, 0xc055cb6d, 0xbf70e2b6, 0x3fd96faf, 0xc05dd459,
    0xbb8d552b, 0xbe3bd596, 0xbe2780ce, 0xbf98f8dd, 0xbfbef21e, 0xbfa182e8, 0xbffe2b98, 0xbf81e563,
    0xc005c339, 0x3e086f88, 0xbe200fd7, 0xbfea90c5, 0xbfbd5723, 0xbf6296b7, 0xbf8d1739, 0xbfb67266,
    0xbf574d57, 0xbee9dd6b, 0xbecebf17, 0x3f474091, 0xbecfc70c, 0x40040aed, 0x3f3fa380, 0x3dab63a3,
};

/// The f32 bits of the reference logits of the last position of `sequence ++ sequence[0..4]`.
const prefill_logits = [vocab]u32{
    0xbe35d288, 0x3eee105e, 0xbf8b044e, 0xbeec691e, 0xbe52b02e, 0x3da9f8a6, 0x3fa8d6c1, 0xbf4dff23,
};

/// The parsed tiny file. The runners read no map, so the loaded value holds none.
fn loadTiny(arena: Allocator) !loader.Loaded {
    return loadTinyHead(arena, .q6_k);
}

/// `loadTiny` with the head at `head_dtype`.
fn loadTinyHead(arena: Allocator, head_dtype: test_gguf.InklingHeadDtype) !loader.Loaded {
    const built = try test_gguf.buildInklingHead(arena, head_dtype);
    const name = "inkling.gguf";
    const parsed = try zigferencer.parser.parse(arena, built.bytes);
    const card = try loader.cardFromParsed(parsed, name, .debug);
    const refs = try loader.bindTensors(arena, parsed, built.bytes, name, .debug);
    return .{ .shards = &.{}, .parsed = parsed, .card = card, .tensors = refs };
}

const Setup = struct {
    kv_dtype: dtype.KvDtype = .f32,
    n_slots: u32 = 1,
    ring_rows: ?u32 = null,
    max_rows: u32 = test_rows,
};

/// The plan of the planner for `setup`, with no device budget.
fn planOf(loaded: *const loader.Loaded, setup: Setup) !kv_budget.KvPlan {
    const ceiling = limits.contextCeiling(loaded.card.context_length, null);
    return kv_budget.kvPlan(
        try Runner.kvCaps(loaded, ceiling, 0, .other, setup.n_slots, setup.kv_dtype),
        Runner.kvCostModel(loaded.card, setup.kv_dtype),
        .{ .window = test_window, .slots = setup.n_slots, .batch = @min(setup.n_slots, 8) },
    );
}

fn initRunner(ctx: *const Context, loaded: *const loader.Loaded, setup: Setup) !*Runner {
    return Runner.initOptions(testing.allocator, ctx, loaded, .{
        .plan = try planOf(loaded, setup),
        .kv_dtype = setup.kv_dtype,
        .max_rows = setup.max_rows,
        .ring_rows = setup.ring_rows,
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

/// The units of the q8 input term of the path: one gate-up input of each visit in a q8 build.
fn q8PathLength(n_visits: u32) u64 {
    if (q8_input.build_form != .q8) return 0;

    const block: f64 = @floatFromInt(q8_input.block_values);
    const units: u64 = @intFromFloat(@ceil(block * q8_input.input_error_max / 0x1p-24));
    return n_visits * units;
}

/// The bound of the GPU logits of a position after `positions` positions: four times the dot
/// lengths of the longest path, with the q8 term, in u, of the largest reference logit.
fn boundOf(card: *const loader.ModelCard, positions: u32, want: []const f64) !f64 {
    const n_visits = card.inkling.?.loop.visits(card.n_layers);
    const path = zigferencer.inkling_reference.pathLength(card, n_visits, positions) +
        q8PathLength(n_visits);
    var scale: f64 = 0;
    for (want) |w| {
        scale = @max(scale, @abs(w));
    }

    try testing.expect(scale > 0);
    return 4 * @as(f64, @floatFromInt(path)) * std.math.pow(f64, 2, -24) * scale;
}

/// Every logit of `got` lies inside `bound` of `want`.
fn expectInBound(want: []const f64, got: []const f32, bound: f64) !void {
    assert(want.len == got.len);
    for (want, got) |w, g| {
        try testing.expect(@abs(w - g) <= bound);
    }
}

/// The reference logits that the f32 bits of `bits` hold, widened to f64.
fn widen(bits: *const [vocab]u32) [vocab]f64 {
    var want: [vocab]f64 = undefined;
    for (&want, bits) |*w, b| {
        w.* = @as(f32, @bitCast(b));
    }

    return want;
}

/// The index of the largest logit and its margin over the second largest.
fn pick(logits: []const f32) struct { id: usize, margin: f32 } {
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

    return .{ .id = best, .margin = logits[best] - second };
}

// -- tests ------------------------------------------------------------------

test "InklingFusedRunner: the logits stay in the f64 bound, and the picks equal the CPU picks" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try loadTiny(arena);
    const card = loaded.card;

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const r = try initRunner(&ctx, &loaded, .{});
    defer r.deinit();

    var pool: test_policy.Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();
    var cpu = try CpuRunner.init(arena, &loaded, .{
        .plan = kv_budget.pinned(1, test_window),
        .max_rows = test_rows,
        .pool = &pool,
        .policy = .{ .n_threads = 1, .min_parallel_flops = 0 },
        .kv_dtype = .f32,
    });

    const k = card.inkling.?;
    const n_visits = k.loop.visits(card.n_layers);
    const path = zigferencer.inkling_reference.pathLength(&card, n_visits, sequence.len);
    const gpu_path = path + q8PathLength(n_visits);
    const u: f64 = std.math.pow(f64, 2, -24);
    var worst: f64 = 0;
    var worst_share: f64 = 0;
    var compared_picks: u32 = 0;
    var flips: u32 = 0;
    for (sequence, 0..) |token, pos| {
        const at: u32 = @intCast(pos);
        const got = try r.step(token, at);
        const want = widen(sequence_logits[pos * vocab ..][0..vocab]);
        var scale: f64 = 0;
        for (want) |w| {
            scale = @max(scale, @abs(w));
        }

        try testing.expect(scale > 0);
        const bound = 4 * @as(f64, @floatFromInt(gpu_path)) * u * scale;
        const cpu_bound = 4 * @as(f64, @floatFromInt(path)) * u * scale;
        for (want, got) |w, g| {
            worst = @max(worst, @abs(w - g) / bound);
            worst_share = @max(worst_share, @abs(w - g) / scale);
        }
        if (worst > 1) {
            const text = "inkling gpu: pos {d} error / bound {e:.3}, " ++
                "error / largest logit {e:.3}\n";
            std.debug.print(text, .{ pos, worst, worst_share });
            return error.TestUnexpectedResult;
        }

        // Each pick holds where the CPU margin passes the bound of both runners.
        const cpu_logits = try cpu.step(token, at);
        const cpu_pick = pick(cpu_logits);
        const gpu_pick = pick(got);
        if (cpu_pick.id != gpu_pick.id) {
            flips += 1;
            const text = "inkling gpu: flip pos {d} cpu id {d} gpu id {d} cpu margin {e:.3}\n";
            std.debug.print(text, .{ pos, cpu_pick.id, gpu_pick.id, cpu_pick.margin });
        }
        if (cpu_pick.margin > cpu_bound + bound) {
            try testing.expectEqual(cpu_pick.id, gpu_pick.id);
            compared_picks += 1;
        }
    }

    std.debug.print(
        "inkling gpu: worst error / bound {e:.3}, worst error / largest logit {e:.3}, " ++
            "{d} picks compared, {d} flips\n",
        .{ worst, worst_share, compared_picks, flips },
    );
    // The q8 term of the bound passes every margin of the tiny file, so the count holds in f32.
    if (q8_input.build_form == .f32) {
        try testing.expect(compared_picks >= sequence.len / 2);
    }
}

test "InklingFusedRunner: a chunked prefill gives the logits of the decode of each token" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const loaded = try loadTiny(arena_state.allocator());

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    // A ring of the whole window keeps an f16 region on whole alignment units.
    const setups = [_]Setup{ .{}, .{ .kv_dtype = .f16, .ring_rows = test_window } };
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

        // The logits stay inside the softcap and differ by position, so the bits carry signal.
        const cap = loaded.card.inkling.?.softcap;
        var distinct: usize = 0;
        for (decoded, 0..) |x, i| {
            try testing.expect(@abs(x) < 0.99 * cap);
            if (i >= vocab and x != decoded[i - vocab]) {
                distinct += 1;
            }
        }

        try testing.expect(distinct >= decoded.len / 2);
        try expectSameBits(&decoded, &prefilled);
    }
}

test "InklingFusedRunner: a ring of window - 1 + B rows gives the bits of a ring that never wraps" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const loaded = try loadTiny(arena_state.allocator());

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    // The smallest ring of the header rule. A chunk of 8 rows wraps it inside one step.
    const small: Setup = .{ .ring_rows = loaded.card.inkling.?.sliding_window - 1 + test_rows };
    const whole: Setup = .{ .ring_rows = test_window };
    var got: [2]Logits = undefined;
    for ([_]Setup{ small, whole }, &got) |setup, *out| {
        const r = try initRunner(&ctx, &loaded, setup);
        defer r.deinit();
        try testing.expectEqual(setup.ring_rows.?, r.ring_rows);
        try prefillAll(r, out);
    }

    try expectSameBits(&got[1], &got[0]);
}

test "InklingFusedRunner: a clone continues as its source, and a reset slot runs as a fresh one" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const loaded = try loadTiny(arena_state.allocator());

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    var decoded: [2]Logits = undefined;
    for ([_]*const [sequence.len]u32{ &sequence, &forked }, &decoded) |tokens, *out| {
        const r = try initRunner(&ctx, &loaded, .{});
        defer r.deinit();
        try decodeAll(r, tokens, out);
    }

    const ring = loaded.card.inkling.?.sliding_window - 1 + test_rows;
    assert(fork > ring);
    const r = try initRunner(&ctx, &loaded, .{ .n_slots = 2, .ring_rows = ring });
    defer r.deinit();

    // Slot 1 holds other tokens first, so the clone must replace each of its KV rows and states.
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

    // A reset slot reads none of its old rows: slot 1 runs the other sequence from position 0.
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

test "InklingFusedRunner: a bad row set refuses before any record and changes no state" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const loaded = try loadTiny(arena_state.allocator());

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const r = try initRunner(&ctx, &loaded, .{ .n_slots = 2 });
    defer r.deinit();
    try testing.expectEqual(@as(u32, 2), r.logitRowsMax());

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
    try testing.expectEqualSlices(u32, &.{ 0, 0 }, r.next_pos);

    // The refusals left every slot at position 0, so a good step runs.
    const pair = [_]StepRow{
        .{ .slot = 1, .token = sequence[0], .pos = 0, .want_logits = true },
        .{ .slot = 0, .token = sequence[0], .pos = 0, .want_logits = true },
    };
    try r.stepBatch(&pair);
    try expectSameBits(r.logits[0..vocab], r.logits[vocab..][0..vocab]);
    try testing.expectEqualSlices(u32, &.{ 1, 1 }, r.next_pos);
}

test "InklingFusedRunner: a decode step that fails after its submit leaves the slot refusing" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const loaded = try loadTiny(arena_state.allocator());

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

test "InklingFusedRunner: a prefill chunk of 40 rows stays in the f64 bound" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try loadTiny(arena);

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    // The chunk passes the per-row matmul bound, so the matmuls take the batch or GEMM forms.
    const tokens = sequence ++ sequence[0..4].*;
    comptime assert(tokens.len == test_window);
    const r = try initRunner(&ctx, &loaded, .{ .max_rows = tokens.len });
    defer r.deinit();
    const got = try r.prefillBatch(&tokens, 0);
    const want = widen(&prefill_logits);
    try expectInBound(&want, got, try boundOf(&loaded.card, tokens.len, &want));
}

test "InklingFusedRunner: a step of 12 slots and 9 logits rows stays in the f64 bound" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try loadTiny(arena);

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const n_slots = 12;
    const r = try initRunner(&ctx, &loaded, .{ .n_slots = n_slots, .max_rows = n_slots });
    defer r.deinit();
    // Nine logits rows take two head chunks.
    const n_logits = r.logitRowsMax();
    try testing.expectEqual(@as(u32, 9), n_logits);

    const positions = 12;
    for (sequence[0..positions], 0..) |token, p| {
        const pos: u32 = @intCast(p);
        // Every slot runs the same sequence. The slots past the logits rows lead the step.
        var rows: [n_slots]StepRow = undefined;
        for (&rows, 0..) |*row, i| {
            const slot: u32 = @intCast((i + n_logits) % n_slots);
            row.* = .{ .slot = slot, .token = token, .pos = pos, .want_logits = i >= 3 };
        }
        try r.stepBatch(&rows);

        const want = widen(sequence_logits[p * vocab ..][0..vocab]);
        const bound = try boundOf(&loaded.card, positions, &want);
        for (0..n_logits) |j| {
            try expectInBound(&want, r.logits[j * vocab ..][0..vocab], bound);
        }
    }
}

/// A probe that counts the routes of each (position, visit) and keeps the ids and the
/// `ffn_residual` of the last row.
const CountProbe = struct {
    pub const active = true;

    routes: *[sequence.len][64]u8,
    experts: u32,
    bad_ids: *u32,
    ffn_residuals: *u32,

    const Checkpoint = zigferencer.family.Of(.inkling2_loop).Cpu.Checkpoint;

    pub fn floats(
        self: CountProbe,
        cp: Checkpoint,
        v: ?u32,
        r: StepRow,
        _: u32,
        x: []const f32,
    ) void {
        switch (cp) {
            .ffn_router_logits => self.routes[r.pos][v.?] += 1,
            .ffn_residual => self.ffn_residuals.* += 1,
            else => {},
        }

        for (x) |value| {
            if (!std.math.isFinite(value)) {
                self.bad_ids.* += 1;
            }
        }
    }

    pub fn ids(self: CountProbe, cp: Checkpoint, v: ?u32, r: StepRow, _: u32, x: []const u32) void {
        assert(cp == .ffn_expert_ids);
        self.routes[r.pos][v.?] += 1;
        for (x) |id| {
            if (id >= self.experts) {
                self.bad_ids.* += 1;
            }
        }
    }
};

/// A probe that keeps the router logits and the expert ids of every (position, visit).
const RouteProbe = struct {
    pub const active = true;

    logits: []f32,
    ids_kept: []u32,
    calls: []u8,
    n_visits: u32,
    experts: u32,
    used: u32,

    const Checkpoint = zigferencer.family.Of(.inkling2_loop).Cpu.Checkpoint;

    fn init(arena: Allocator, card: *const loader.ModelCard) !RouteProbe {
        const k = card.inkling.?;
        const n_visits = k.loop.visits(card.n_layers);
        const keys = sequence.len * n_visits;
        const calls = try arena.alloc(u8, keys);
        @memset(calls, 0);
        return .{
            .logits = try arena.alloc(f32, keys * card.moe.?.experts),
            .ids_kept = try arena.alloc(u32, keys * card.moe.?.experts_used),
            .calls = calls,
            .n_visits = n_visits,
            .experts = card.moe.?.experts,
            .used = card.moe.?.experts_used,
        };
    }

    pub fn floats(
        self: RouteProbe,
        cp: Checkpoint,
        v: ?u32,
        r: StepRow,
        _: u32,
        x: []const f32,
    ) void {
        if (cp != .ffn_router_logits) return;
        const at = r.pos * self.n_visits + v.?;
        @memcpy(self.logits[at * self.experts ..][0..self.experts], x);
    }

    pub fn ids(self: RouteProbe, cp: Checkpoint, v: ?u32, r: StepRow, _: u32, x: []const u32) void {
        assert(cp == .ffn_expert_ids);
        const at = r.pos * self.n_visits + v.?;
        @memcpy(self.ids_kept[at * self.used ..][0..self.used], x);
        self.calls[at] += 1;
    }
};

/// The selection keys `sigmoid(z) + bias` of one route, in `keys`.
fn routeKeys(loaded: *const loader.Loaded, layer: u32, logits: []const f32, keys: []f64) !void {
    var buf: [64]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "blk.{d}.exp_probs_b.bias", .{layer});
    const bias = zigferencer.tensor_lookup.find(loaded.tensors, name);
    for (logits, keys, 0..) |z, *key, e| {
        const b: f32 = if (bias) |t| std.mem.bytesAsSlice(f32, t.data)[e] else 0;
        key.* = 1 / (1 + @exp(-@as(f64, z))) + b;
    }
}

test "InklingFusedRunner: the probe routes equal the CPU routes of the same steps" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const loaded = try loadTiny(arena);
    const card = loaded.card;

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const r = try initRunner(&ctx, &loaded, .{});
    defer r.deinit();

    var pool: test_policy.Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();
    var cpu = try CpuRunner.init(arena, &loaded, .{
        .plan = kv_budget.pinned(1, test_window),
        .max_rows = test_rows,
        .pool = &pool,
        .policy = .{ .n_threads = 1, .min_parallel_flops = 0 },
        .kv_dtype = .f32,
    });

    const gpu_probe: RouteProbe = try .init(arena, &card);
    const cpu_probe: RouteProbe = try .init(arena, &card);
    var rows: [test_rows]StepRow = undefined;
    var pos: u32 = 0;
    for (chunks) |len| {
        const chunk = step_row.chunkRows(&rows, sequence[pos..][0..len], pos, .last_row);
        try r.stepBatchProbed(chunk, gpu_probe);
        try cpu.stepBatchProbed(chunk, cpu_probe);
        pos += len;
    }

    // Each runner keeps its router logits within its bound of the exact value, so the two keep
    // the sum of the bounds, and a key moves by a quarter of its logit.
    const n_visits = gpu_probe.n_visits;
    const path = zigferencer.inkling_reference.pathLength(&card, n_visits, sequence.len);
    const gpu_path = path + q8PathLength(n_visits);
    const rel = 4 * @as(f64, @floatFromInt(path + gpu_path)) * std.math.pow(f64, 2, -24);
    const e = gpu_probe.experts;
    const k = gpu_probe.used;
    var keys: [64]f64 = undefined;
    var compared: u32 = 0;
    for (0..sequence.len * n_visits) |at| {
        try testing.expectEqual(@as(u8, 1), gpu_probe.calls[at]);
        const want = cpu_probe.logits[at * e ..][0..e];
        const got = gpu_probe.logits[at * e ..][0..e];
        var scale: f64 = 0;
        for (want) |w| {
            scale = @max(scale, @abs(w));
        }
        const bound = rel * scale;
        for (want, got) |w, g| {
            try testing.expect(@abs(@as(f64, w) - g) <= bound);
        }

        // The ids compare where every gap of the top k + 1 keys passes both key errors.
        const v: u32 = @intCast(at % n_visits);
        try routeKeys(&loaded, r.plan.visits[v].layer, want, keys[0..e]);
        std.mem.sortUnstable(f64, keys[0..e], {}, std.sort.desc(f64));
        var gap: f64 = std.math.inf(f64);
        for (keys[0..k], keys[1 .. k + 1]) |a, b| {
            gap = @min(gap, a - b);
        }
        if (gap <= bound / 2) continue;

        const want_ids = cpu_probe.ids_kept[at * k ..][0..k];
        try testing.expectEqualSlices(u32, want_ids, gpu_probe.ids_kept[at * k ..][0..k]);
        compared += 1;
    }

    std.debug.print("inkling gpu: {d} of {d} routes compared\n", .{
        compared, sequence.len * n_visits,
    });
    // The q8 term of the bound passes most key gaps of the tiny file, so the count holds in f32.
    if (q8_input.build_form == .f32) {
        try testing.expect(compared >= sequence.len * n_visits / 2);
    }
}

test "InklingFusedRunner: a weight past the GPU kernels refuses there and runs on the CPU" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // A Q8_0 head has a CPU kernel and no GPU kernel.
    const loaded = try loadTinyHead(arena, .q8_0);
    const card = loaded.card;

    // The boot measures the file: a device boot refuses, and a zero count reads no device figure.
    const boot = zigferencer.cli.boot_resources;
    try boot.checkLoaded(&loaded);
    try testing.expectError(error.UnsupportedWeightDtype, boot.modelNeeds(&loaded, true));
    const cpu_needs = try boot.modelNeeds(&loaded, false);
    try testing.expectEqual(@as(u64, 0), cpu_needs.weights);
    const ceiling = limits.contextCeiling(card.context_length, null);
    const caps = Runner.kvCaps(&loaded, ceiling, 0, .other, 1, .f32);
    try testing.expectError(error.UnsupportedWeightDtype, caps);

    // The CPU runner runs the file.
    var pool: test_policy.Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();
    var cpu = try CpuRunner.init(arena, &loaded, .{
        .plan = kv_budget.pinned(1, test_window),
        .max_rows = test_rows,
        .pool = &pool,
        .policy = .{ .n_threads = 1, .min_parallel_flops = 0 },
        .kv_dtype = .f32,
    });
    for (sequence[0..4], 0..) |token, pos| {
        for (try cpu.step(token, @intCast(pos))) |x| {
            try testing.expect(std.math.isFinite(x));
        }
    }

    // The GPU runner refuses the file before any device allocation.
    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    const refused = Runner.init(testing.allocator, &ctx, &loaded, kv_budget.pinned(1, 8), .f32);
    try testing.expectError(error.UnsupportedWeightDtype, refused);
}

test "InklingFusedRunner: a probed step keeps the logits bits and sees the routes of every row" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const loaded = try loadTiny(arena_state.allocator());
    const card = loaded.card;

    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();
    var plain: Logits = undefined;
    {
        const r = try initRunner(&ctx, &loaded, .{});
        defer r.deinit();
        try prefillAll(r, &plain);
    }

    const r = try initRunner(&ctx, &loaded, .{});
    defer r.deinit();
    var routes: [sequence.len][64]u8 = @splat(@splat(0));
    var bad: u32 = 0;
    var ffn_residuals: u32 = 0;
    const probe: CountProbe = .{
        .routes = &routes,
        .experts = card.moe.?.experts,
        .bad_ids = &bad,
        .ffn_residuals = &ffn_residuals,
    };
    var probed: Logits = undefined;
    @memset(&probed, std.math.nan(f32));
    var rows: [test_rows]StepRow = undefined;
    var pos: u32 = 0;
    for (chunks) |len| {
        const chunk = step_row.chunkRows(&rows, sequence[pos..][0..len], pos, .last_row);
        try r.stepBatchProbed(chunk, probe);
        const last = pos + len - 1;
        @memcpy(probed[last * vocab ..][0..vocab], r.logits[0..vocab]);
        pos += len;
    }

    // The chunks with a head in the plain run compare.
    var compared: usize = 0;
    for (plain, probed) |a, b| {
        if (std.math.isNan(a)) continue;
        compared += 1;
        try testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    }
    try testing.expect(compared >= vocab);

    const n_visits = card.inkling.?.loop.visits(card.n_layers);
    for (routes) |per_pos| {
        for (per_pos[0..n_visits]) |count| {
            try testing.expectEqual(@as(u8, 2), count);
        }
    }

    try testing.expectEqual(@as(u32, 0), bad);
    try testing.expectEqual(@as(u32, @intCast(chunks.len * n_visits)), ffn_residuals);
}
