//! The kernels of the q8 input form on the device against the scalar definition of
//! `ops/q8_input.zig`. A `-Dmatmul-input=q8` build alone compiles this file.
//!
//! Gate-up. The raw q8 gate-up gives the bits of `linearIq2XxsQ8` at `q8_segments` for every
//! output of every pair, at every row blob, at the shape of Inkling-2-Mini and at edge shapes: a
//! short k, an output tail, and a step past the rows of one chunk. The SiTU form stays within its
//! declared share of the largest act of SiTU over the reference outputs. A step gives each row the
//! bits of a step of that row alone.
//!
//! Epilogues. The q8 blobs of the mix and of the control write the f32 rows of the
//! f32 blobs bit for bit, and the q8 rows of `quantizeRow` over those f32 rows bit for bit. A
//! state with a NaN gives a NaN scale and zero values in every block of its row.
//!
//! Device. `vulkan_device.zig` opens the context, on the software device when the environment
//! asks for it. Each test returns `error.SkipZigTest` when Vulkan cannot start.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");

const inkling = zigferencer.inkling;
const moe = zigferencer.moe;
const q8_input = zigferencer.q8_input;
const kernels = zigferencer.ops_vulkan;
const Context = zigferencer.vulkan_ctx.Context;
const LinearGroup = kernels.LinearGroup;
const Stage = kernels.InklingStage;
const testing = std.testing;

// -- fixtures ---------------------------------------------------------------

/// The IQ2_XXS block of 256 values in 66 bytes.
const block_bytes = 66;

const situ_beta: f32 = 10;
const situ_linear_beta: f32 = 12;

/// The norm epsilon of the mix and control cases.
const norm_eps: f32 = 1e-6;

/// A context at a stable address: the kernels keep a pointer to it.
fn openContext(arena: std.mem.Allocator) !*Context {
    const ctx = try arena.create(Context);
    ctx.* = try vulkan_device.openContext(arena);
    return ctx;
}

fn fill(r: std.Random, x: []f32, amp: f32) void {
    for (x) |*v| {
        v.* = (r.float(f32) * 2 - 1) * amp;
    }
}

fn in(slice: anytype) Stage {
    return .{ .bytes = std.mem.sliceAsBytes(slice), .read_back = false };
}

fn out(slice: anytype) Stage {
    return .{ .bytes = std.mem.sliceAsBytes(slice), .read_back = true };
}

fn expectBits(want: []const u32, got: []const u32, what: []const u8) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        if (w == g) continue;

        const text = "{s}: word {d} differs: want 0x{x:0>8} got 0x{x:0>8}\n";
        std.debug.print(text, .{ what, i, w, g });
        return error.TestExpectedEqual;
    }
}

fn expectFloatBits(want: []const f32, got: []const f32, what: []const u8) !void {
    try expectBits(@ptrCast(want), @ptrCast(got), what);
}

// -- gate-up ----------------------------------------------------------------

const GateUpCase = struct {
    k: u32,
    n: u32,
    experts: u32,
    used: u32,
    /// The step rows of each dispatch. Each count runs as its own step.
    rows: []const u32,
};

/// The data of one case: the file weights, and the f32 and q8 input rows of the widest step.
const GateUpData = struct {
    weight: []u8,
    input: []f32,
    words: []u32,

    fn init(arena: std.mem.Allocator, r: std.Random, case: GateUpCase, rows: u32) !GateUpData {
        const row_bytes = case.k / 256 * block_bytes;
        const data: GateUpData = .{
            .weight = try arena.alloc(u8, @as(usize, case.experts) * case.n * row_bytes),
            .input = try arena.alloc(f32, rows * case.k),
            .words = try arena.alloc(u32, rows * q8_input.rowWords(case.k)),
        };
        // Each block takes an f16 scale in [0.005, 0.025) and random code bytes.
        r.bytes(data.weight);
        for (0..data.weight.len / block_bytes) |b| {
            const d: f16 = @floatCast(0.005 + 0.02 * r.float(f32));
            std.mem.writeInt(u16, data.weight[b * block_bytes ..][0..2], @bitCast(d), .little);
        }

        // A spread of block ranges gives the scales many binades.
        for (0..data.input.len / q8_input.block_values) |g| {
            const amp = std.math.ldexp(@as(f32, 1), r.intRangeAtMost(i32, -6, 6));
            fill(r, data.input[g * q8_input.block_values ..][0..q8_input.block_values], amp);
        }

        const row_words = q8_input.rowWords(case.k);
        for (0..rows) |i| {
            const words = data.words[i * row_words ..][0..row_words];
            q8_input.quantizeRow(data.input[i * case.k ..][0..case.k], words);
        }
        return data;
    }
};

/// Pick `used` distinct experts for each of `ids.len / used` rows.
fn fillIds(r: std.Random, ids: []u32, experts: u32, used: u32) void {
    for (0..ids.len / used) |row| {
        const picks = ids[row * used ..][0..used];
        for (picks, 0..) |*id, i| {
            pick: while (true) {
                id.* = r.uintLessThan(u32, experts);
                for (picks[0..i]) |other| {
                    if (other == id.*) continue :pick;
                }
                break;
            }
        }
    }
}

/// Run one grouped dispatch of `kernel` over the pairs of `ids`.
fn runGateUp(
    gpa: std.mem.Allocator,
    kernel: *const LinearGroup,
    weight: *const kernels.PlaneWeight,
    case: GateUpCase,
    ids: []const u32,
    words: []const u32,
    result: []f32,
) !void {
    const offsets = try gpa.alloc(u32, case.experts + 1);
    defer gpa.free(offsets);
    const order = try gpa.alloc(u32, ids.len);
    defer gpa.free(order);
    const used_list = try gpa.alloc(u32, case.experts + 1);
    defer gpa.free(used_list);
    @memset(used_list, 0);
    const groups: moe.ExpertGroups = .init(ids, offsets, order);
    var count: u32 = 0;
    for (0..case.experts) |e| {
        if (groups.pairs(@intCast(e)).len == 0) continue;

        used_list[1 + count] = @intCast(e);
        count += 1;
    }
    used_list[0] = count;

    const shape: LinearGroup.Shape = .{
        .k = case.k,
        .n = case.n,
        .experts = case.experts,
        .rows = @intCast(ids.len / case.used),
        .used = case.used,
        .pair_div = case.used,
        .beta = situ_beta,
        .linear_beta = situ_linear_beta,
    };
    @memset(result, std.math.nan(f32));
    try kernel.runOneShotQ8(.{ .planes = weight }, words, offsets, order, used_list, shape, result);
}

/// SiTU of one gate and up pair in f64.
fn situExact(gate: f64, up: f64) f64 {
    const beta: f64 = situ_beta;
    const lin: f64 = situ_linear_beta;
    return beta * std.math.tanh(gate / beta) / (1 + @exp(-gate)) * (lin * std.math.tanh(up / lin));
}

/// Run every step of `case`: the raw blob against the reference bits, the SiTU blob against
/// the bound, and each row alone against the step. Returns the largest relative error of SiTU.
fn checkGateUp(ctx: *const Context, case: GateUpCase, seed: u64) !f64 {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();

    var rows_most: u32 = 0;
    for (case.rows) |rows| {
        rows_most = @max(rows_most, rows);
    }
    const data = try GateUpData.init(arena, r, case, rows_most);
    var planes: kernels.PlaneWeight = try .initOwned(
        ctx,
        .iq2_xxs,
        data.weight,
        case.k,
        case.experts * case.n,
    );
    defer planes.deinit();
    var raw = try LinearGroup.init(ctx, .iq2_xxs_q8);
    defer raw.deinit();
    var situ = try LinearGroup.init(ctx, .iq2_xxs_q8_situ);
    defer situ.deinit();

    const row_bytes = case.k / 256 * block_bytes;
    const row_words = q8_input.rowWords(case.k);
    var worst: f64 = 0;
    for (case.rows) |rows| {
        const pairs = rows * case.used;
        const ids = try arena.alloc(u32, pairs);
        fillIds(r, ids, case.experts, case.used);
        const words = data.words[0 .. rows * row_words];

        // The raw outputs against the reference, every word.
        const got = try arena.alloc(f32, pairs * case.n);
        try runGateUp(gpa, &raw, &planes, case, ids, words, got);
        const want = try arena.alloc(f32, pairs * case.n);
        for (0..pairs) |p| {
            const x = words[p / case.used * row_words ..][0..row_words];
            for (0..case.n) |j| {
                const w_row = (@as(usize, ids[p]) * case.n + j) * row_bytes;
                const row = data.weight[w_row..][0..row_bytes];
                want[p * case.n + j] = q8_input.linearIq2XxsQ8(row, x, LinearGroup.q8_segments);
            }
        }
        try expectFloatBits(want, got, "q8 gate-up raw");

        // The SiTU acts against SiTU of the reference outputs.
        const half = case.n / 2;
        const acts = try arena.alloc(f32, pairs * half);
        try runGateUp(gpa, &situ, &planes, case, ids, words, acts);
        for (0..pairs) |p| {
            const ref = want[p * case.n ..][0..case.n];
            var scale: f64 = 0;
            for (0..half) |c| {
                scale = @max(scale, @abs(situExact(ref[c], ref[half + c])));
            }
            if (scale == 0) continue;

            for (0..half) |c| {
                const err = @abs(acts[p * half + c] - situExact(ref[c], ref[half + c])) / scale;
                worst = @max(worst, err);
                try testing.expect(err <= LinearGroup.Quant.iq2_xxs_q8_situ.tolerance.relative);
            }
        }

        // Each row alone gives the bits of its pairs in the step, in both blobs.
        if (rows == 1) continue;
        const alone = try arena.alloc(f32, case.used * case.n);
        const alone_acts = try arena.alloc(f32, case.used * half);
        for (0..rows) |row| {
            const row_ids = ids[row * case.used ..][0..case.used];
            const x = words[row * row_words ..][0..row_words];
            try runGateUp(gpa, &raw, &planes, case, row_ids, x, alone);
            const step = got[row * case.used * case.n ..][0 .. case.used * case.n];
            try expectFloatBits(step, alone, "q8 gate-up row alone");
            try runGateUp(gpa, &situ, &planes, case, row_ids, x, alone_acts);
            const step_acts = acts[row * case.used * half ..][0 .. case.used * half];
            try expectFloatBits(step_acts, alone_acts, "q8 gate-up SiTU row alone");
        }
    }

    return worst;
}

test "q8 gate-up: the bits of linearIq2XxsQ8 at every row blob, and each row alone" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    // Every row blob on a short k, past one chunk at 9 rows.
    const all_rows = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const short: GateUpCase = .{ .k = 256, .n = 8, .experts = 5, .used = 2, .rows = &all_rows };
    var worst = try checkGateUp(ctx, short, 0x9811);
    // An output tail: 4100 outputs leave a part of the last workgroup.
    const tail_rows = [_]u32{ 1, 3 };
    const tail: GateUpCase = .{ .k = 512, .n = 4100, .experts = 3, .used = 2, .rows = &tail_rows };
    worst = @max(worst, try checkGateUp(ctx, tail, 0x9812));
    // The shape of Inkling-2-Mini with 8 picks, at decode and at a step of 8 rows.
    const mini_rows = [_]u32{ 1, 8 };
    const mini: GateUpCase = .{
        .k = 2304,
        .n = 2304,
        .experts = 12,
        .used = 8,
        .rows = &mini_rows,
    };
    worst = @max(worst, try checkGateUp(ctx, mini, 0x9813));
    std.debug.print("q8 gate-up SiTU: worst error / largest act {e:.3}\n", .{worst});
}

// -- epilogues --------------------------------------------------------------

/// The depth buffers of one row of the mix cases.
const depth_count: u32 = 16;

/// The words of `rows` q8 rows that `quantizeRow` makes from the f32 rows of `values`.
fn quantizeRows(arena: std.mem.Allocator, values: []const f32, d: u32, rows: u32) ![]u32 {
    const row_words = q8_input.rowWords(d);
    const words = try arena.alloc(u32, rows * row_words);
    for (0..rows) |i| {
        q8_input.quantizeRow(values[i * d ..][0..d], words[i * row_words ..][0..row_words]);
    }
    return words;
}

fn mixPush(d: u32, n_blocks: u32) kernels.InklingMix.Push {
    var blocks: [kernels.InklingMix.states_max]u32 = undefined;
    for (0..n_blocks) |k| {
        blocks[k] = depth_count - 1 - @as(u32, @intCast(k));
    }

    return .{
        .blocks = kernels.InklingMix.packBlocks(blocks[0..n_blocks]),
        .d = d,
        .n_blocks = n_blocks,
        .n_queries = 1,
        .depth_rstride = depth_count * d,
        .last_off = 0,
        .last_rstride = d,
        .out_rstride = d,
        .out_ostride = d,
        .norm = 1,
        .norm_ostride = d,
        .mix_eps = inkling.depth_eps,
        .norm_eps = norm_eps,
        .score_scale = kernels.InklingMix.scoreScale(d),
    };
}

/// Run the f32 and the q8 blobs on one mix case, and check the f32 rows, the q8 rows,
/// and each row alone. A NaN case puts a NaN in one state of each row.
fn checkMixQ8(
    ctx: *const Context,
    d: u32,
    n_blocks: u32,
    nan: bool,
    seed: u64,
) !void {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    const rows: u32 = 8;

    const depth = try arena.alloc(f32, rows * depth_count * d);
    for (0..rows * depth_count) |i| {
        const amp = std.math.ldexp(@as(f32, 1), r.intRangeAtMost(i32, -4, 4));
        fill(r, depth[i * d ..][0..d], amp);
    }
    const cur = try arena.alloc(f32, rows * d);
    fill(r, cur, 3);
    if (nan) {
        for (0..rows) |i| {
            cur[i * d + i] = std.math.nan(f32);
        }
    }
    const query = try arena.alloc(f32, d);
    fill(r, query, 2);
    const norm_w = try arena.alloc(f32, d);
    fill(r, norm_w, 1.5);

    var plain = try kernels.InklingMix.init(ctx);
    defer plain.deinit();
    var q8 = try kernels.InklingMix.initQ8(ctx);
    defer q8.deinit();

    const push = mixPush(d, n_blocks);
    const want = try arena.alloc(f32, rows * d);
    @memset(want, 0);
    const plain_stages = [_]Stage{ in(depth), in(cur), in(query), in(norm_w), out(want) };
    try plain.run(&plain_stages, push, rows);

    const got = try arena.alloc(f32, rows * d);
    @memset(got, 0);
    const words = try arena.alloc(u32, rows * q8_input.rowWords(d));
    @memset(words, 0xDEAD_BEEF);
    const stages = [_]Stage{ in(depth), in(cur), in(query), in(norm_w), out(got), out(words) };
    try q8.runQ8(&stages, push, rows);

    if (nan) {
        try expectNanRows(got, words, d, rows);
        return;
    }
    try expectFloatBits(want, got, "q8 mix f32 rows");
    try expectBits(try quantizeRows(arena, got, d, rows), words, "q8 mix q8 rows");

    // Each row alone gives the q8 words of the row in the step.
    const row_words = q8_input.rowWords(d);
    const one_out = try arena.alloc(f32, d);
    const one_words = try arena.alloc(u32, row_words);
    for (0..rows) |i| {
        const one_depth = depth[i * depth_count * d ..][0 .. depth_count * d];
        const one_stages = [_]Stage{
            in(one_depth),  in(cur[i * d ..][0..d]), in(query), in(norm_w), out(one_out),
            out(one_words),
        };
        try q8.runQ8(&one_stages, push, 1);
        try expectBits(words[i * row_words ..][0..row_words], one_words, "q8 mix row alone");
    }
}

/// Every f32 output of a NaN row is NaN, and each of its q8 blocks has a NaN scale and zeros.
fn expectNanRows(got: []const f32, words: []const u32, d: u32, rows: u32) !void {
    for (got) |v| {
        try testing.expect(std.math.isNan(v));
    }
    const row_words = q8_input.rowWords(d);
    for (0..rows) |i| {
        const row = words[i * row_words ..][0..row_words];
        for (row[0 .. d / 4]) |w| {
            try testing.expectEqual(@as(u32, 0), w);
        }
        for (0..d / q8_input.block_values) |g| {
            try testing.expect(std.math.isNan(q8_input.scaleAt(row, d, g)));
        }
    }
}

test "q8 mix: the f32 rows of the f32 blob and the q8 rows of quantizeRow" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const ctx = try openContext(arena_state.allocator());
    defer ctx.deinit();

    // The FFN mix of Inkling-2-Mini, a case past the states of the registers, a short row, and a
    // row with a NaN state.
    try checkMixQ8(ctx, 2304, 6, false, 0x9820);
    try checkMixQ8(ctx, 2304, 12, false, 0x9821);
    try checkMixQ8(ctx, 256, 3, false, 0x9822);
    try checkMixQ8(ctx, 2304, 6, true, 0x9823);
}

test "q8 control: the f32 rows of the f32 blob and the q8 rows of quantizeRow" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const ctx = try openContext(arena);
    defer ctx.deinit();

    var prng: std.Random.DefaultPrng = .init(0x9830);
    const r = prng.random();
    const d: u32 = 2304;
    const rows: u32 = 8;
    const x = try arena.alloc(f32, rows * d);
    fill(r, x, 8);
    const msgs = try arena.alloc(f32, rows * 4 * d);
    fill(r, msgs, 0.5);
    const logits = try arena.alloc(f32, rows * 2 * d);
    fill(r, logits, 4);
    const norm_w = try arena.alloc(f32, d);
    fill(r, norm_w, 1.5);
    const push: kernels.InklingControl.Push = .{
        .d = d,
        .x_off = 0,
        .x_rstride = d,
        .x_cstride = rows * d,
        .msg_off = 3 * d,
        .msg_rstride = 4 * d,
        .msg_cstride = d,
        .gf_off = 0,
        .gf_rstride = 2 * d,
        .gf_cstride = rows * 2 * d,
        .forget_off = d,
        .norm_cstride = d,
        .out_rstride = d,
        .out_cstride = rows * d,
        .eps = norm_eps,
    };

    var plain = try kernels.InklingControl.init(ctx);
    defer plain.deinit();
    var q8 = try kernels.InklingControl.initQ8(ctx);
    defer q8.deinit();

    const want = try arena.alloc(f32, rows * d);
    @memset(want, 0);
    const plain_stages = [_]Stage{ in(x), in(msgs), in(logits), in(norm_w), out(want) };
    try plain.run(&plain_stages, push, rows, 1);

    const got = try arena.alloc(f32, rows * d);
    @memset(got, 0);
    const words = try arena.alloc(u32, rows * q8_input.rowWords(d));
    @memset(words, 0xDEAD_BEEF);
    const stages = [_]Stage{ in(x), in(msgs), in(logits), in(norm_w), out(got), out(words) };
    try q8.runQ8(&stages, push, rows);

    try expectFloatBits(want, got, "q8 control f32 rows");
    try expectBits(try quantizeRows(arena, got, d, rows), words, "q8 control q8 rows");
}
