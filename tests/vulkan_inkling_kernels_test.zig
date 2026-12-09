//! The row kernels of Inkling-2 on the device against the naive ops of `ops/inkling.zig` and
//! `ops/moe.zig`, at the shapes of Inkling-2-Mini.
//!
//! Bounds. A test holds each device output within the sum of two bounds against exact math: the
//! bound that the shader header derives, and the bound of the naive op. The measured error must
//! also stay within the tolerance that the wrapper declares.
//!
//! Bits. The conv kernels and the expert sum equal the naive ops bit for bit. The prep keeps the
//! state of the convs bit for bit.
//!
//! Rows. A step gives each row the bits of that row alone: row i of a dispatch of 8 rows equals a
//! dispatch of row i alone, in every output. A run of rows of one slot in one dispatch equals one
//! dispatch per row, in every output and in the state.
//!
//! Device. `vulkan_device.zig` opens the context, on the software device when the environment
//! asks for it. Each test returns `error.SkipZigTest` when Vulkan cannot start.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");

const inkling = zigferencer.inkling;
const moe = zigferencer.moe;
const naive = zigferencer.ops;
const kernels = zigferencer.ops_vulkan;
const Context = zigferencer.vulkan_ctx.Context;
const Stage = kernels.InklingStage;
const Record = kernels.StepRowRecord;
const testing = std.testing;

// -- constants --------------------------------------------------------------

/// The unit roundoff of f32.
const unit_roundoff: f64 = std.math.pow(f64, 2, -24);

/// The widths of Inkling-2-Mini.
const width: u32 = 2304;
const n_heads: u32 = 24;
const n_kv_heads: u32 = 8;
const head_dim: u32 = 128;
const rank: u32 = 16;
const kv_width: u32 = n_kv_heads * head_dim;
const used: u32 = 8;

/// The rows of one step and the slots of the KV regions and conv states.
const rows_max: u32 = 8;
const slots: u32 = 8;
/// The depth buffers of a row: 16 states fill `blocks` words 0 to 3 and the LDS columns 0 to 15.
const depth_count: u32 = 16;
const norm_eps: f32 = 1e-6;

/// The row of one prep input: K, its taps padded to 64, V, its taps padded to 64.
const proj_stride: u32 = 2 * kv_width + 128;
const state_stride: u32 = 6 * kv_width;

// -- mix --------------------------------------------------------------------

const MixCase = struct {
    d: u32,
    n_blocks: u32,
    n_queries: u32,
    norm: bool,
    /// The depth buffer of the last state, or null for `cur`.
    last_depth: ?u32,
    /// The factor on the amplitude of every state. A small one puts the mean square near the
    /// epsilons, so a dropped epsilon moves the output by a large fraction of it.
    scale: f32 = 1,
};

const MixData = struct {
    depth: []f32,
    cur: []f32,
    query: []f32,
    norm_w: []f32,
    out: []f32,

    fn init(arena: std.mem.Allocator, r: std.Random, d: u32, rows: u32, scale: f32) !MixData {
        const data: MixData = .{
            .depth = try arena.alloc(f32, rows * depth_count * d),
            .cur = try arena.alloc(f32, rows * d),
            .query = try arena.alloc(f32, 4 * d),
            .norm_w = try arena.alloc(f32, 4 * d),
            .out = try arena.alloc(f32, rows * 4 * d),
        };
        for (0..rows * depth_count) |i| {
            // A spread of scales shows that the mix reads the normalized states.
            const amp = std.math.ldexp(@as(f32, 1), r.intRangeAtMost(i32, -4, 4));
            fill(r, data.depth[i * d ..][0..d], amp * scale);
        }

        fill(r, data.cur, 3 * scale);
        fill(r, data.query, 2);
        fill(r, data.norm_w, 1.5);
        @memset(data.out, 0);
        return data;
    }

    /// The data of row `i` alone, at row 0.
    fn rowAlone(self: MixData, arena: std.mem.Allocator, d: u32, i: u32) !MixData {
        const one: MixData = .{
            .depth = try arena.dupe(f32, self.depth[i * depth_count * d ..][0 .. depth_count * d]),
            .cur = try arena.dupe(f32, self.cur[i * d ..][0..d]),
            .query = self.query,
            .norm_w = self.norm_w,
            .out = try arena.alloc(f32, 4 * d),
        };
        @memset(one.out, 0);
        return one;
    }
};

fn mixBlock(k: u32) u32 {
    return depth_count - 1 - k;
}

fn mixPush(case: MixCase) kernels.InklingMix.Push {
    var blocks: [kernels.InklingMix.states_max]u32 = undefined;
    for (0..case.n_blocks) |k| {
        blocks[k] = mixBlock(@intCast(k));
    }

    const n_out = @max(case.n_queries, 1);
    return .{
        .blocks = kernels.InklingMix.packBlocks(blocks[0..case.n_blocks]),
        .d = case.d,
        .n_blocks = case.n_blocks,
        .n_queries = case.n_queries,
        .depth_rstride = depth_count * case.d,
        .last_off = if (case.last_depth) |b| b * case.d else 0,
        .last_rstride = if (case.last_depth != null) depth_count * case.d else case.d,
        .out_rstride = n_out * case.d,
        .out_ostride = case.d,
        .norm = @intFromBool(case.norm),
        .norm_ostride = case.d,
        .mix_eps = inkling.depth_eps,
        .norm_eps = norm_eps,
        .score_scale = kernels.InklingMix.scoreScale(case.d),
    };
}

fn runMix(kernel: *kernels.InklingMix, case: MixCase, data: MixData, rows: u32) !void {
    const last = if (case.last_depth != null) data.depth else data.cur;
    const stages = [kernels.InklingMix.bindings]Stage{
        in(data.depth),
        in(last),
        in(data.query),
        in(data.norm_w),
        out(data.out),
    };
    try kernel.run(&stages, mixPush(case), rows);
}

/// The naive mix of row `i` and its bound, checked against the device output.
fn checkMixRow(case: MixCase, data: MixData, i: u32, worst: *f64) !void {
    const d = case.d;
    var states: [kernels.InklingMix.states_max][]const f32 = undefined;
    for (0..case.n_blocks) |k| {
        const b = mixBlock(@intCast(k));
        states[k] = data.depth[(i * depth_count + b) * d ..][0..d];
    }

    states[case.n_blocks] = if (case.last_depth) |b|
        data.depth[(i * depth_count + b) * d ..][0..d]
    else
        data.cur[i * d ..][0..d];
    const list = states[0 .. case.n_blocks + 1];

    var mixed_buf: [4 * width]f32 = undefined;
    const n_out = @max(case.n_queries, 1);
    const mixed = mixed_buf[0 .. n_out * d];
    if (case.n_queries > 0) {
        inkling.depthMix(list, data.query[0 .. n_out * d], mixed);
    } else {
        @memcpy(mixed, list[case.n_blocks]);
    }

    for (0..n_out) |o| {
        const x = mixed[o * d ..][0..d];
        const got = data.out[(i * n_out + o) * d ..][0..d];
        const query = data.query[o * d ..][0..d];
        const e_mix = if (case.n_queries > 0) mixBound(list, query) else 0;
        if (!case.norm) {
            for (got, x) |g, want| {
                try expectNear(g, want, e_mix);
            }

            worst.* = @max(worst.*, relErr(got, x));
            continue;
        }

        var y: [width]f32 = undefined;
        naive.rmsnorm(x, data.norm_w[o * d ..][0..d], norm_eps, y[0..d]);
        const r_out = invRms64(x, norm_eps);
        const rho = (rhoGpu(d, 256) + rhoNaive(d) + 4) * unit_roundoff;
        for (got, y[0..d], x, data.norm_w[o * d ..][0..d]) |g, want, xj, w| {
            const xa: f64 = @abs(xj);
            const bound = 1.05 * @abs(w) * r_out * (e_mix * (1 + xa * r_out) + xa * rho);
            try expectNear(g, want, bound);
        }

        worst.* = @max(worst.*, relErr(got, y[0..d]));
    }
}

/// The bound of a mix output against the naive op: the header bound plus the naive bound.
fn mixBound(states: []const []const f32, query: []const f32) f64 {
    const d = query.len;
    const n: f64 = @floatFromInt(states.len);
    const d_f: f64 = @floatFromInt(d);
    const m: f64 = @floatFromInt(std.math.divCeil(usize, d, 256) catch unreachable);
    var max_s: f64 = 0;
    var a_max: f64 = 0;
    for (states) |s| {
        const r = invRms64(s, inkling.depth_eps);
        var abs_dot: f64 = 0;
        for (s, query) |v, q| {
            max_s = @max(max_s, @abs(v * r));
            abs_dot += @abs(v * r * q);
        }

        a_max = @max(a_max, abs_dot / @sqrt(d_f));
    }

    const delta_gpu = (1.5 * m + 32) * unit_roundoff * a_max;
    const delta_naive = (1.5 * d_f + 8) * unit_roundoff * a_max;
    const gpu = (rhoGpu(@intCast(d), 256) + 2 * n + 18 + 10 * @log(n + 1)) * unit_roundoff;
    const naive_term = (d_f + n + 12) * unit_roundoff;
    return 1.01 * (2 * (delta_gpu + delta_naive) + (gpu + naive_term) * max_s);
}

fn checkMix(ctx: *const Context, case: MixCase, seed: u64) !f64 {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(seed);

    var kernel = try kernels.InklingMix.init(ctx);
    defer kernel.deinit();

    const data = try MixData.init(arena, prng.random(), case.d, rows_max, case.scale);
    try runMix(&kernel, case, data, rows_max);
    var worst: f64 = 0;
    for (0..rows_max) |i| {
        try checkMixRow(case, data, @intCast(i), &worst);
    }

    // The hard rule of a step: each row keeps its bits in a dispatch of the row alone.
    const n_out = @max(case.n_queries, 1);
    for (0..rows_max) |i| {
        const one = try data.rowAlone(arena, case.d, @intCast(i));
        try runMix(&kernel, case, one, 1);
        const len = n_out * case.d;
        try expectBits(data.out[i * len ..][0..len], one.out[0..len]);
    }

    return worst;
}

test "inkling_mix: every mix shape against depthMix and rmsnorm, and each row keeps its bits" {
    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    const cases = [_]MixCase{
        // The messages of a visit: 4 queries, raw outputs, the last state from a depth buffer.
        .{ .d = width, .n_blocks = 4, .n_queries = 4, .norm = false, .last_depth = 1 },
        // The three inputs of a global visit, each with its own norm.
        .{ .d = width, .n_blocks = 3, .n_queries = 3, .norm = true, .last_depth = null },
        // A window visit, and the FFN mix.
        .{ .d = width, .n_blocks = 5, .n_queries = 1, .norm = true, .last_depth = null },
        // Layer 0: the norm of `cur` alone.
        .{ .d = width, .n_blocks = 0, .n_queries = 0, .norm = true, .last_depth = null },
        // A width under the 256 lanes, with every depth buffer.
        .{ .d = 200, .n_blocks = 7, .n_queries = 2, .norm = true, .last_depth = null },
        // 16 states: `blocks` words 0 to 3 and the LDS columns 8 to 15, and 12 states at d = 200.
        .{ .d = width, .n_blocks = 15, .n_queries = 2, .norm = true, .last_depth = null },
        .{ .d = 200, .n_blocks = 11, .n_queries = 1, .norm = false, .last_depth = 4 },
        // Small states, raw output: the mean square of a state is near `mix_eps` (1e-6), so a
        // dropped `mix_eps` moves each r_k by a factor of about 2. The tolerance of 1e-4 and the
        // bound of each element are far under that shift.
        .{
            .d = width,
            .n_blocks = 4,
            .n_queries = 3,
            .norm = false,
            .last_depth = 1,
            .scale = 1e-3,
        },
        // Tiny states: r_k is about 1 / sqrt(mix_eps), so the mix output is under 1e-3 and its
        // mean square is far under `norm_eps` (1e-6). A dropped `norm_eps` raises r' by a factor
        // of 10 or more, against a bound under 1e-3 of the value.
        .{
            .d = width,
            .n_blocks = 3,
            .n_queries = 2,
            .norm = true,
            .last_depth = null,
            .scale = 2e-8,
        },
    };
    // The cases must reach the register path and the memory path of the kernel.
    var held: u32 = 0;
    var worst: f64 = 0;
    for (cases, 0..) |case, i| {
        held += @intFromBool(kernels.InklingMix.holds(mixPush(case)));
        worst = @max(worst, try checkMix(&ctx, case, 0x1A7C_7100 + i));
    }

    try testing.expect(held > 0 and held < cases.len);
    try testing.expect(worst <= kernels.InklingMix.requires.tolerance.relative);
}

// -- gate and control -------------------------------------------------------

const ControlCase = struct {
    ctrls: u32,
    /// The controllers read one input row: the mix of a window visit.
    shared_x: bool,
    /// The message of controller 0.
    msg_first: u32,
    /// The factor on the amplitude of the inputs. A small one puts the mean squares near the
    /// epsilon (1e-6), so a dropped epsilon moves the output by a large fraction of it.
    scale: f32 = 1,
};

const ControlData = struct {
    x: []f32,
    msgs: []f32,
    logits: []f32,
    norm_w: []f32,
    gate: []f32,
    out: []f32,

    fn init(
        arena: std.mem.Allocator,
        r: std.Random,
        rows: u32,
        ctrls: u32,
        scale: f32,
    ) !ControlData {
        const d = width;
        const data: ControlData = .{
            .x = try arena.alloc(f32, ctrls * rows * d),
            .msgs = try arena.alloc(f32, rows * 4 * d),
            .logits = try arena.alloc(f32, ctrls * rows * 2 * d),
            .norm_w = try arena.alloc(f32, ctrls * d),
            .gate = try arena.alloc(f32, ctrls * rows * 2 * d),
            .out = try arena.alloc(f32, ctrls * rows * d),
        };
        fill(r, data.x, 8 * scale);
        fill(r, data.msgs, 0.5 * scale);
        fill(r, data.logits, 4);
        fill(r, data.norm_w, 1.5);
        @memset(data.gate, 0);
        @memset(data.out, 0);
        return data;
    }

    fn rowAlone(
        self: ControlData,
        arena: std.mem.Allocator,
        rows: u32,
        ctrls: u32,
        i: u32,
    ) !ControlData {
        const d = width;
        var prng: std.Random.DefaultPrng = .init(0x1A7C_7FFF);
        const one = try ControlData.init(arena, prng.random(), 1, ctrls, 1);
        for (0..ctrls) |c| {
            @memcpy(one.x[c * d ..][0..d], self.x[(c * rows + i) * d ..][0..d]);
            const gf = self.logits[(c * rows + i) * 2 * d ..][0 .. 2 * d];
            @memcpy(one.logits[c * 2 * d ..][0 .. 2 * d], gf);
        }

        @memcpy(one.msgs, self.msgs[i * 4 * d ..][0 .. 4 * d]);
        @memcpy(one.norm_w, self.norm_w);
        return one;
    }
};

fn gatePush(case: ControlCase, rows: u32) kernels.InklingGate.Push {
    const d = width;
    return .{
        .d = d,
        .x_off = 0,
        .x_rstride = d,
        .x_cstride = if (case.shared_x) 0 else rows * d,
        .msg_off = case.msg_first * d,
        .msg_rstride = 4 * d,
        .msg_cstride = d,
        .out_rstride = 2 * d,
        .out_cstride = rows * 2 * d,
        .eps = inkling.depth_eps,
    };
}

fn controlPush(case: ControlCase, rows: u32) kernels.InklingControl.Push {
    const d = width;
    return .{
        .d = d,
        .x_off = 0,
        .x_rstride = d,
        .x_cstride = if (case.shared_x) 0 else rows * d,
        .msg_off = case.msg_first * d,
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
}

fn runControl(
    gate: *kernels.InklingGate,
    control: *kernels.InklingControl,
    case: ControlCase,
    data: ControlData,
    rows: u32,
) !void {
    const gate_stages = [kernels.InklingGate.bindings]Stage{
        in(data.x),
        in(data.msgs),
        out(data.gate),
    };
    try gate.run(&gate_stages, gatePush(case, rows), rows, case.ctrls);
    const stages = [kernels.InklingControl.bindings]Stage{
        in(data.x),
        in(data.msgs),
        in(data.logits),
        in(data.norm_w),
        out(data.out),
    };
    try control.run(&stages, controlPush(case, rows), rows, case.ctrls);
}

fn checkControlRow(case: ControlCase, data: ControlData, rows: u32, i: u32, worst: *[2]f64) !void {
    const d = width;
    for (0..case.ctrls) |c| {
        const xc = if (case.shared_x) 0 else c;
        const x = data.x[(xc * rows + i) * d ..][0..d];
        const msg = data.msgs[(i * 4 + case.msg_first + c) * d ..][0..d];

        var gate: [2 * width]f32 = undefined;
        inkling.loopGate(x, msg, &gate);
        const got_gate = data.gate[(c * rows + i) * 2 * d ..][0 .. 2 * d];
        const gate_rel = (rhoGpu(d, 256) + 1 + rhoNaive(d) + 1) * unit_roundoff;
        for (got_gate, gate) |g, want| {
            try expectNear(g, want, 1.01 * gate_rel * @abs(want));
        }

        worst[0] = @max(worst[0], relErr(got_gate, &gate));

        const gf = data.logits[(c * rows + i) * 2 * d ..][0 .. 2 * d];
        var z: [width]f32 = undefined;
        @memcpy(&z, x);
        inkling.loopControl(&z, msg, gf[0..d], gf[d..]);
        var y: [width]f32 = undefined;
        const norm_w = data.norm_w[c * d ..][0..d];
        naive.rmsnorm(&z, norm_w, norm_eps, &y);

        var e_z: [width]f64 = undefined;
        var e_max: f64 = 0;
        for (x, msg, gf[0..d], gf[d..], &e_z) |xv, mv, a, f, *e| {
            const xa: f64 = @abs(xv);
            const ma: f64 = @abs(mv);
            const tf = std.math.tanh(@as(f64, f));
            const ta = std.math.tanh(@as(f64, a));
            const s = xa + @abs(tf * xa) + @abs(ta * ma);
            e.* = (23 * (xa + ma) + 8 * s) * unit_roundoff;
            e_max = @max(e_max, e.*);
        }

        const r_out = invRms64(&z, norm_eps);
        const rho = (rhoGpu(d, 256) + rhoNaive(d) + 4) * unit_roundoff;
        const got = data.out[(c * rows + i) * d ..][0..d];
        for (got, y, z, norm_w, e_z) |g, want, zj, w, e| {
            const za: f64 = @abs(zj);
            const bound = 1.05 * @abs(w) * r_out * (e + za * r_out * e_max + za * rho);
            try expectNear(g, want, bound);
        }

        worst[1] = @max(worst[1], relErr(got, &y));
    }
}

fn checkControl(ctx: *const Context, case: ControlCase, seed: u64) ![2]f64 {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(seed);

    var gate = try kernels.InklingGate.init(ctx);
    defer gate.deinit();
    var control = try kernels.InklingControl.init(ctx);
    defer control.deinit();

    const data = try ControlData.init(arena, prng.random(), rows_max, case.ctrls, case.scale);
    try runControl(&gate, &control, case, data, rows_max);
    var worst: [2]f64 = .{ 0, 0 };
    for (0..rows_max) |i| {
        try checkControlRow(case, data, rows_max, @intCast(i), &worst);
    }

    const d = width;
    for (0..rows_max) |i| {
        const one = try data.rowAlone(arena, rows_max, case.ctrls, @intCast(i));
        try runControl(&gate, &control, case, one, 1);
        for (0..case.ctrls) |c| {
            const row_gate = data.gate[(c * rows_max + i) * 2 * d ..][0 .. 2 * d];
            try expectBits(row_gate, one.gate[c * 2 * d ..][0 .. 2 * d]);
            try expectBits(data.out[(c * rows_max + i) * d ..][0..d], one.out[c * d ..][0..d]);
        }
    }

    return worst;
}

test "inkling_gate and inkling_control: loopGate, loopControl, and rmsnorm, and row bits" {
    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    const cases = [_]ControlCase{
        // The Q, K, and V controllers of a window visit read one mix.
        .{ .ctrls = 3, .shared_x = true, .msg_first = 0 },
        // The three inputs of a global visit.
        .{ .ctrls = 3, .shared_x = false, .msg_first = 0 },
        // The FFN controller reads message 3.
        .{ .ctrls = 1, .shared_x = false, .msg_first = 3 },
        // Small inputs, x about 1.6e-3 and messages about 1e-4 in amplitude: the mean squares
        // sit near the epsilon (1e-6) or under it, so a dropped epsilon in the gate or the
        // control moves the output by a factor of about 1.2 or more.
        .{ .ctrls = 3, .shared_x = false, .msg_first = 0, .scale = 2e-4 },
        .{ .ctrls = 3, .shared_x = true, .msg_first = 0, .scale = 2e-4 },
    };
    var worst: [2]f64 = .{ 0, 0 };
    for (cases, 0..) |case, i| {
        const w = try checkControl(&ctx, case, 0x1A7C_7200 + i);
        worst = .{ @max(worst[0], w[0]), @max(worst[1], w[1]) };
    }

    try testing.expect(worst[0] <= kernels.InklingGate.requires.tolerance.relative);
    try testing.expect(worst[1] <= kernels.InklingControl.requires.tolerance.relative);
}

// -- prep -------------------------------------------------------------------

const PrepCase = struct {
    global: bool,
    kv: kernels.InklingPrep.Kv,
    /// The KV rows of one slot: the window of a global region, or the ring.
    slot_rows: u32,
    /// The factor on the K and V inputs and the conv state. A small one puts the mean square of
    /// V near `eps` (1e-6), so a dropped `eps` moves V by a large fraction of it.
    scale: f32 = 1,
};

const qk_clip: f32 = 6;
const rel_clip: f32 = 3;
const log_floor: f32 = 8;
const log_alpha: f32 = 0.3;

const PrepData = struct {
    rows: []Record,
    q: []f32,
    r: []f32,
    proj: []f32,
    q_scale: []f32,
    r_scale: []f32,
    k_conv: []f32,
    v_conv: []f32,
    state: []f32,
    /// The regions hold f32 values, or f16 bits in the low half of each f32 slot pair.
    k_region: []f32,
    v_region: []f32,

    fn init(arena: std.mem.Allocator, r: std.Random, case: PrepCase, n_rows: u32) !PrepData {
        const region_len = regionFloats(case);
        const data: PrepData = .{
            .rows = try arena.alloc(Record, n_rows),
            .q = try arena.alloc(f32, n_rows * n_heads * head_dim),
            .r = try arena.alloc(f32, n_rows * n_heads * rank),
            .proj = try arena.alloc(f32, n_rows * proj_stride),
            .q_scale = try arena.alloc(f32, n_heads * head_dim),
            .r_scale = try arena.alloc(f32, n_heads * rank),
            .k_conv = try arena.alloc(f32, kv_width * 4),
            .v_conv = try arena.alloc(f32, kv_width * 4),
            .state = try arena.alloc(f32, slots * state_stride),
            .k_region = try arena.alloc(f32, region_len),
            .v_region = try arena.alloc(f32, region_len),
        };
        fill(r, data.q, 1);
        fill(r, data.r, 1);
        fill(r, data.proj, 2 * case.scale);
        fill(r, data.q_scale, 2);
        fill(r, data.r_scale, 2);
        fill(r, data.k_conv, 1);
        fill(r, data.v_conv, 1);
        fill(r, data.state, 2 * case.scale);
        fillRegion(r, case, data.k_region);
        fillRegion(r, case, data.v_region);
        return data;
    }

    fn clone(self: PrepData, arena: std.mem.Allocator) !PrepData {
        var copy = self;
        inline for (.{ "rows", "q", "r", "proj", "state", "k_region", "v_region" }) |name| {
            @field(copy, name) = try arena.dupe(@TypeOf(@field(self, name)[0]), @field(self, name));
        }

        return copy;
    }

    /// The data of rows `[lo, hi)` at row 0, over the given state and regions.
    fn rowsOf(self: PrepData, lo: u32, hi: u32, state: PrepData) PrepData {
        var part = state;
        part.rows = self.rows[lo..hi];
        part.q = self.q[lo * n_heads * head_dim .. hi * n_heads * head_dim];
        part.r = self.r[lo * n_heads * rank .. hi * n_heads * rank];
        part.proj = self.proj[lo * proj_stride .. hi * proj_stride];
        return part;
    }
};

fn regionFloats(case: PrepCase) usize {
    const elems = @as(usize, slots) * case.slot_rows * kv_width;
    return if (case.kv == .f16) elems / 2 else elems;
}

fn prepPush(case: PrepCase, n_rows: u32) kernels.InklingPrep.Push {
    return .{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .rank = rank,
        .n_rows = n_rows,
        .q_off = 0,
        .q_rstride = n_heads * head_dim,
        .r_off = 0,
        .r_rstride = n_heads * rank,
        .k_off = 0,
        .k_rstride = proj_stride,
        .v_off = kv_width + 64,
        .v_rstride = proj_stride,
        .kt_off = kv_width,
        .vt_off = 2 * kv_width + 64,
        .taps_rstride = proj_stride,
        .dynamic = @intFromBool(case.global),
        .state_stride = state_stride,
        .k_state_off = 0,
        .v_state_off = 3 * kv_width,
        .slot_rows = case.slot_rows,
        .wrap = @intFromBool(!case.global),
        .global = @intFromBool(case.global),
        .qk_clip = qk_clip,
        .rel_clip = rel_clip,
        .eps = norm_eps,
        .conv_scale = kernels.inklingConvScale(case.global),
    };
}

fn runPrep(kernel: *kernels.InklingPrep, case: PrepCase, data: PrepData) !void {
    const n_rows: u32 = @intCast(data.rows.len);
    const stages = [kernels.InklingPrep.bindings]Stage{
        in(data.rows),
        out(data.q),
        out(data.r),
        in(data.proj),
        in(data.q_scale),
        in(data.r_scale),
        in(data.k_conv),
        in(data.v_conv),
        out(data.state),
        out(data.k_region),
        out(data.v_region),
    };
    try kernel.run(&stages, prepPush(case, n_rows));
}

/// The naive runner over the rows of `data` in order, in place: the convs, the clips, the V
/// norm, the log scale, and the KV store.
fn prepReference(case: PrepCase, data: PrepData) void {
    const hd = head_dim;
    for (data.rows, 0..) |rec, i| {
        const proj = data.proj[i * proj_stride ..][0..proj_stride];
        const state = data.state[rec.slot * state_stride ..][0..state_stride];
        var k: [kv_width]f32 = undefined;
        var v: [kv_width]f32 = undefined;
        var v_out: [kv_width]f32 = undefined;
        const k_taps: ?inkling.ConvTaps = if (case.global) .{
            .taps = proj[kv_width..][0 .. n_kv_heads * 4],
            .head_dim = hd,
        } else null;
        const v_taps: ?inkling.ConvTaps = if (case.global) .{
            .taps = proj[2 * kv_width + 64 ..][0 .. n_kv_heads * 4],
            .head_dim = hd,
        } else null;
        inkling.shortConv(proj[0..kv_width], state[0 .. 3 * kv_width], data.k_conv, k_taps, &k);
        const v_in = proj[kv_width + 64 ..][0..kv_width];
        inkling.shortConv(v_in, state[3 * kv_width ..][0 .. 3 * kv_width], data.v_conv, v_taps, &v);

        const q = data.q[i * n_heads * hd ..][0 .. n_heads * hd];
        const r = data.r[i * n_heads * rank ..][0 .. n_heads * rank];
        for (0..n_heads) |h| {
            inkling.normClip(q[h * hd ..][0..hd], data.q_scale[h * hd ..][0..hd], qk_clip);
            inkling.normClip(r[h * rank ..][0..rank], data.r_scale[h * rank ..][0..rank], rel_clip);
        }

        const ones = [_]f32{1} ** head_dim;
        for (0..n_kv_heads) |g| {
            inkling.normClip(k[g * hd ..][0..hd], null, qk_clip);
            naive.rmsnorm(v[g * hd ..][0..hd], &ones, norm_eps, v_out[g * hd ..][0..hd]);
        }

        if (case.global) {
            for (q) |*x| {
                x.* *= rec.tau;
            }

            for (r) |*x| {
                x.* *= rec.tau;
            }
        }

        const kv_row = if (case.global) rec.pos else rec.pos % case.slot_rows;
        const at = (rec.slot * case.slot_rows + kv_row) * kv_width;
        storeKv(case, data.k_region, at, &k);
        storeKv(case, data.v_region, at, &v_out);
    }
}

fn storeKv(case: PrepCase, region: []f32, at: usize, values: []const f32) void {
    switch (case.kv) {
        .f32 => @memcpy(region[at..][0..values.len], values),
        .f16 => {
            const halves: []f16 = std.mem.bytesAsSlice(f16, std.mem.sliceAsBytes(region));
            for (halves[at..][0..values.len], values) |*h, x| {
                h.* = @floatCast(x);
            }
        },
    }
}

/// Random values of the KV type, so an f16 region holds no NaN bits.
fn fillRegion(r: std.Random, case: PrepCase, region: []f32) void {
    switch (case.kv) {
        .f32 => fill(r, region, 1),
        .f16 => {
            const halves: []f16 = std.mem.bytesAsSlice(f16, std.mem.sliceAsBytes(region));
            for (halves) |*h| {
                h.* = @floatCast((r.float(f32) * 2 - 1));
            }
        },
    }
}

fn kvAt(case: PrepCase, region: []const f32, j: usize) f64 {
    return switch (case.kv) {
        .f32 => region[j],
        .f16 => std.mem.bytesAsSlice(f16, std.mem.sliceAsBytes(region))[j],
    };
}

/// The clip bound of a head of n values: a factor error of 18 u on the device, (n / 2 + 3) u in
/// the naive op, and the product and the scale roundings.
fn clipRel(n: u32) f64 {
    return 1.01 * (@as(f64, @floatFromInt(n)) / 2 + 25) * unit_roundoff;
}

fn checkPrepValues(case: PrepCase, got: PrepData, want: PrepData) !f64 {
    try expectBits(want.state, got.state);
    var worst: f64 = 0;
    for (got.q, want.q) |g, w| {
        try expectNear(g, w, clipRel(head_dim) * @abs(w));
    }

    for (got.r, want.r) |g, w| {
        try expectNear(g, w, clipRel(rank) * @abs(w));
    }

    worst = @max(relErr(got.q, want.q), relErr(got.r, want.r));
    const elems = @as(usize, slots) * case.slot_rows * kv_width;
    const v_rel = 1.01 * (@as(f64, head_dim) / 2 + 26) * unit_roundoff;
    for (0..elems) |j| {
        const kw = kvAt(case, want.k_region, j);
        const vw = kvAt(case, want.v_region, j);
        // An f16 store moves a value by at most one f16 ulp: 2^-10 of it, or 2^-24 if subnormal.
        const narrow: f64 = if (case.kv == .f16) std.math.pow(f64, 2, -10) else 0;
        const floor: f64 = if (case.kv == .f16) unit_roundoff else 0;
        const k_bound = (clipRel(head_dim) + narrow) * @abs(kw) + floor;
        const v_bound = (v_rel + narrow) * @abs(vw) + floor;
        try expectNear64(kvAt(case, got.k_region, j), kw, k_bound);
        try expectNear64(kvAt(case, got.v_region, j), vw, v_bound);
    }

    return worst;
}

fn checkPrep(ctx: *const Context, case: PrepCase, seed: u64) !f64 {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();

    var kernel = try kernels.InklingPrep.init(ctx, case.kv);
    defer kernel.deinit();

    // Eight rows of eight slots, in an order that is not the slot order.
    const start = try PrepData.init(arena, r, case, rows_max);
    for (start.rows, 0..) |*rec, i| {
        const slot: u32 = @intCast((i * 5 + 3) % slots);
        const pos_max: u32 = if (case.global) case.slot_rows - 1 else 4 * case.slot_rows;
        const pos = r.intRangeAtMost(u32, 0, pos_max);
        rec.* = .{ .slot = slot, .pos = pos, .tau = inkling.logScale(pos, log_floor, log_alpha) };
    }

    const got = try start.clone(arena);
    try runPrep(&kernel, case, got);
    const want = try start.clone(arena);
    prepReference(case, want);
    const worst = try checkPrepValues(case, got, want);

    // The hard rule of a step: each row keeps its bits in a dispatch of the row alone.
    for (0..rows_max) |i| {
        const lo: u32 = @intCast(i);
        const alone = start.rowsOf(lo, lo + 1, try start.clone(arena));
        const one = try alone.clone(arena);
        try runPrep(&kernel, case, one);
        try expectBits(got.q[i * n_heads * head_dim ..][0 .. n_heads * head_dim], one.q);
        try expectBits(got.r[i * n_heads * rank ..][0 .. n_heads * rank], one.r);
        const slot = start.rows[i].slot;
        const st = slot * state_stride;
        try expectBits(got.state[st..][0..state_stride], one.state[st..][0..state_stride]);
        const per_slot = regionFloats(case) / slots;
        const at = slot * per_slot;
        try expectBits(got.k_region[at..][0..per_slot], one.k_region[at..][0..per_slot]);
        try expectBits(got.v_region[at..][0..per_slot], one.v_region[at..][0..per_slot]);
    }

    return worst;
}

/// A run of `n` rows of one slot in one dispatch against one dispatch per row.
fn checkPrepRun(ctx: *const Context, case: PrepCase, seed: u64, first_pos: u32, n: u32) !void {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(seed);

    var kernel = try kernels.InklingPrep.init(ctx, case.kv);
    defer kernel.deinit();

    const start = try PrepData.init(arena, prng.random(), case, n);
    for (start.rows, 0..) |*rec, t| {
        const pos = first_pos + @as(u32, @intCast(t));
        rec.* = .{ .slot = 3, .pos = pos, .tau = inkling.logScale(pos, log_floor, log_alpha) };
    }

    const step = try start.clone(arena);
    try runPrep(&kernel, case, step);
    const want = try start.clone(arena);
    prepReference(case, want);
    try expectBits(want.state, step.state);

    var carried = try start.clone(arena);
    for (0..n) |t| {
        const lo: u32 = @intCast(t);
        const one = try start.rowsOf(lo, lo + 1, carried).clone(arena);
        try runPrep(&kernel, case, one);
        try expectBits(step.q[t * n_heads * head_dim ..][0 .. n_heads * head_dim], one.q);
        try expectBits(step.r[t * n_heads * rank ..][0 .. n_heads * rank], one.r);
        carried.state = one.state;
        carried.k_region = one.k_region;
        carried.v_region = one.v_region;
    }

    try expectBits(step.state, carried.state);
    try expectBits(step.k_region, carried.k_region);
    try expectBits(step.v_region, carried.v_region);
}

test "inkling_prep: the naive convs, clips, norm, scale, and KV store, and row bits" {
    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    const cases = [_]PrepCase{
        // A global visit: dynamic taps, the log scale, a KV row per position.
        .{ .global = true, .kv = .f32, .slot_rows = 64 },
        // A window visit on a ring that the positions wrap.
        .{ .global = false, .kv = .f32, .slot_rows = 20 },
        .{ .global = true, .kv = .f16, .slot_rows = 64 },
        .{ .global = false, .kv = .f16, .slot_rows = 20 },
        // Small K and V: the mean square of V is near `eps`, so a dropped `eps` moves V by a
        // factor of about 1.2 or more.
        .{ .global = true, .kv = .f32, .slot_rows = 64, .scale = 1e-3 },
        .{ .global = false, .kv = .f32, .slot_rows = 20, .scale = 1e-3 },
    };
    var worst: f64 = 0;
    for (cases, 0..) |case, i| {
        worst = @max(worst, try checkPrep(&ctx, case, 0x1A7C_7300 + i));
    }

    try testing.expect(worst <= kernels.InklingPrep.requires.tolerance.relative);
}

test "inkling_prep: a run of one slot equals one dispatch per row, across a ring wrap" {
    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    try checkPrepRun(&ctx, .{ .global = false, .kv = .f32, .slot_rows = 20 }, 0x1A7C_7310, 17, 5);
    try checkPrepRun(&ctx, .{ .global = true, .kv = .f16, .slot_rows = 64 }, 0x1A7C_7311, 6, 5);
}

/// Rows of three slots in the order 2, 5, 2, 2, 5, 7: the slots that come back are not adjacent.
fn checkPrepNonAdjacent(ctx: *const Context, case: PrepCase, seed: u64) !void {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(seed);

    var kernel = try kernels.InklingPrep.init(ctx, case.kv);
    defer kernel.deinit();

    const order = [_]u32{ 2, 5, 2, 2, 5, 7 };
    const start = try PrepData.init(arena, prng.random(), case, order.len);
    var next_pos: [slots]u32 = .{ 0, 0, 0, 0, 0, 9, 0, 0 };
    for (start.rows, order) |*rec, slot| {
        const pos = next_pos[slot];
        next_pos[slot] += 1;
        rec.* = .{ .slot = slot, .pos = pos, .tau = inkling.logScale(pos, log_floor, log_alpha) };
    }

    const got = try start.clone(arena);
    try runPrep(&kernel, case, got);
    const want = try start.clone(arena);
    prepReference(case, want);
    _ = try checkPrepValues(case, got, want);
}

test "inkling_prep: a slot that comes back after another slot keeps its history" {
    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    try checkPrepNonAdjacent(&ctx, .{ .global = true, .kv = .f32, .slot_rows = 64 }, 0x1A7C_7320);
    try checkPrepNonAdjacent(&ctx, .{ .global = false, .kv = .f32, .slot_rows = 20 }, 0x1A7C_7321);
}

// -- conv kernels -----------------------------------------------------------

const ConvData = struct {
    rows: []Record,
    /// The attention output projection, or the expert outputs of each pair.
    x: []f32,
    route_w: []f32,
    weight: []f32,
    state: []f32,
    /// `cur` for the block rule, or the FFN input for the expert sum.
    base: []f32,
    post: []f32,
    result: []f32,
    depth: []f32,

    fn init(arena: std.mem.Allocator, r: std.Random, row_slots: []const u32) !ConvData {
        const n: u32 = @intCast(row_slots.len);
        const d = width;
        const data: ConvData = .{
            .rows = try arena.alloc(Record, n),
            .x = try arena.alloc(f32, n * used * d),
            .route_w = try arena.alloc(f32, n * used),
            .weight = try arena.alloc(f32, d * 4),
            .state = try arena.alloc(f32, slots * 3 * d),
            .base = try arena.alloc(f32, n * d),
            .post = try arena.alloc(f32, n * d),
            .result = try arena.alloc(f32, n * d),
            .depth = try arena.alloc(f32, n * depth_count * d),
        };
        var pos: [slots]u32 = @splat(0);
        for (data.rows, row_slots) |*rec, s| {
            rec.* = .{ .slot = s, .pos = pos[s], .tau = 1 };
            pos[s] += 1;
        }

        fill(r, data.x, 2);
        fill(r, data.route_w, 1);
        fill(r, data.weight, 1);
        fill(r, data.state, 2);
        fill(r, data.base, 3);
        fill(r, data.depth, 1);
        @memset(data.post, 0);
        @memset(data.result, 0);
        return data;
    }

    fn clone(self: ConvData, arena: std.mem.Allocator) !ConvData {
        var copy = self;
        inline for (.{ "state", "post", "result", "depth" }) |name| {
            @field(copy, name) = try arena.dupe(f32, @field(self, name));
        }

        return copy;
    }

    /// Row `t` alone at row 0, over the state of `carried`.
    fn rowOf(self: ConvData, arena: std.mem.Allocator, t: usize, carried: ConvData) !ConvData {
        const d = width;
        var one = try carried.clone(arena);
        one.rows = self.rows[t..][0..1];
        one.x = self.x[t * used * d ..][0 .. used * d];
        one.route_w = self.route_w[t * used ..][0..used];
        one.base = self.base[t * d ..][0..d];
        one.post = try arena.dupe(f32, self.post[t * d ..][0..d]);
        one.result = try arena.dupe(f32, self.result[t * d ..][0..d]);
        one.depth = try arena.dupe(f32, self.depth[t * depth_count * d ..][0 .. depth_count * d]);
        return one;
    }
};

const ConvKind = enum { conv_res, moe_sum };

const ConvCase = struct {
    kind: ConvKind,
    flag: bool,
};

const keep_buffer: u32 = 3;

fn runConv(
    conv_res: *kernels.InklingConvRes,
    moe_sum: *kernels.MoeSumConv,
    case: ConvCase,
    data: ConvData,
) !void {
    const n: u32 = @intCast(data.rows.len);
    const d = width;
    switch (case.kind) {
        .conv_res => {
            const stages = [kernels.InklingConvRes.bindings]Stage{
                in(data.rows),
                in(data.x),
                in(data.weight),
                out(data.state),
                in(data.base),
                out(data.post),
                out(data.result),
            };
            try conv_res.run(&stages, .{
                .d = d,
                .n_rows = n,
                .x_rstride = used * d,
                .state_stride = 3 * d,
                .state_off = 0,
                .block_start = @intFromBool(case.flag),
                .scale = kernels.inklingConvScale(false),
            });
        },
        .moe_sum => {
            const stages = [kernels.MoeSumConv.bindings]Stage{
                in(data.rows),
                in(data.x),
                in(data.route_w),
                in(data.weight),
                out(data.state),
                in(data.base),
                out(data.result),
                out(data.depth),
            };
            try moe_sum.run(&stages, .{
                .d = d,
                .n_rows = n,
                .used = used,
                .state_stride = 3 * d,
                .state_off = 0,
                .keep = @intFromBool(case.flag),
                .keep_off = keep_buffer * d,
                .keep_rstride = depth_count * d,
                .scale = kernels.inklingConvScale(false),
            });
        },
    }
}

/// The naive ops over the runs of rows of one slot, in order, in place.
fn convReference(arena: std.mem.Allocator, case: ConvCase, data: ConvData) !void {
    const d = width;
    const n = data.rows.len;
    const input = try arena.alloc(f32, n * d);
    for (0..n) |t| {
        const dst = input[t * d ..][0..d];
        const xs = data.x[t * used * d ..][0 .. used * d];
        switch (case.kind) {
            .conv_res => @memcpy(dst, xs[0..d]),
            .moe_sum => moe.sumExperts(xs, data.route_w[t * used ..][0..used], dst),
        }
    }

    var start: usize = 0;
    while (start < n) {
        var end = start + 1;
        while (end < n and data.rows[end].slot == data.rows[start].slot) {
            end += 1;
        }

        const state = data.state[data.rows[start].slot * 3 * d ..][0 .. 3 * d];
        const xs = input[start * d .. end * d];
        inkling.shortConv(xs, state, data.weight, null, data.post[start * d .. end * d]);
        start = end;
    }

    for (0..n) |t| {
        const y = data.post[t * d ..][0..d];
        const dst = data.result[t * d ..][0..d];
        const base = data.base[t * d ..][0..d];
        for (dst, base, y) |*o, b, v| {
            o.* = if (case.kind == .conv_res and case.flag) v else b + v;
        }

        if (case.kind == .moe_sum and case.flag) {
            @memcpy(data.depth[(t * depth_count + keep_buffer) * d ..][0..d], dst);
        }
    }
}

fn checkConv(ctx: *const Context, case: ConvCase, row_slots: []const u32, seed: u64) !void {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(seed);

    var conv_res = try kernels.InklingConvRes.init(ctx);
    defer conv_res.deinit();
    var moe_sum = try kernels.MoeSumConv.init(ctx);
    defer moe_sum.deinit();

    const start = try ConvData.init(arena, prng.random(), row_slots);
    const got = try start.clone(arena);
    try runConv(&conv_res, &moe_sum, case, got);
    const want = try start.clone(arena);
    try convReference(arena, case, want);
    try expectBits(want.state, got.state);
    try expectBits(want.result, got.result);
    switch (case.kind) {
        .conv_res => try expectBits(want.post, got.post),
        .moe_sum => try expectBits(want.depth, got.depth),
    }

    // One dispatch per row, the state carried, gives the bits of the step.
    const d = width;
    var carried = try start.clone(arena);
    for (0..row_slots.len) |t| {
        const one = try start.rowOf(arena, t, carried);
        try runConv(&conv_res, &moe_sum, case, one);
        try expectBits(got.result[t * d ..][0..d], one.result);
        if (case.kind == .moe_sum) {
            try expectBits(got.depth[t * depth_count * d ..][0 .. depth_count * d], one.depth);
        }

        carried.state = one.state;
    }

    try expectBits(got.state, carried.state);
}

test "inkling_conv_res and moe_sum_conv: the naive ops bit for bit, and row bits" {
    var ctx = try vulkan_device.openContext(testing.allocator);
    defer ctx.deinit();

    // Eight slots, then runs of one slot with a slot that comes back after another.
    const distinct = [_]u32{ 3, 0, 7, 1, 6, 2, 5, 4 };
    const runs = [_]u32{ 2, 2, 2, 5, 5, 2, 6 };
    const cases = [_]ConvCase{
        .{ .kind = .conv_res, .flag = false },
        .{ .kind = .conv_res, .flag = true },
        .{ .kind = .moe_sum, .flag = false },
        .{ .kind = .moe_sum, .flag = true },
    };
    for (cases, 0..) |case, i| {
        try checkConv(&ctx, case, &distinct, 0x1A7C_7400 + i);
        try checkConv(&ctx, case, &runs, 0x1A7C_7410 + i);
    }
}

// -- helpers ----------------------------------------------------------------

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

/// `1 / sqrt(mean(x^2) + eps)` in f64.
fn invRms64(x: []const f32, eps: f32) f64 {
    var sum: f64 = 0;
    for (x) |v| {
        sum += @as(f64, v) * v;
    }

    return 1.0 / @sqrt(sum / @as(f64, @floatFromInt(x.len)) + eps);
}

/// The error of a norm factor on the device in units of u: the lane terms, 8 tree levels, and
/// the Vulkan limits of the division and the root.
fn rhoGpu(d: usize, lanes: usize) f64 {
    const m: f64 = @floatFromInt(std.math.divCeil(usize, d, lanes) catch unreachable);
    return m / 2 + 22;
}

/// The error of a norm factor of the naive op in units of u.
fn rhoNaive(d: usize) f64 {
    return @as(f64, @floatFromInt(d)) / 2 + 3;
}

fn relErr(got: []const f32, want: []const f32) f64 {
    var err: f64 = 0;
    var top: f64 = 0;
    for (got, want) |g, w| {
        err = @max(err, @abs(@as(f64, g) - w));
        top = @max(top, @abs(@as(f64, w)));
    }

    return if (top > 0) err / top else err;
}

fn expectNear(got: f32, want: f32, bound: f64) !void {
    try expectNear64(got, want, bound);
}

fn expectNear64(got: f64, want: f64, bound: f64) !void {
    if (@abs(got - want) <= bound) return;

    std.debug.print("got {e}, want {e}, bound {e}\n", .{ got, want, bound });
    return error.TestOutsideBound;
}

fn expectBits(want: anytype, got: anytype) !void {
    const a = std.mem.sliceAsBytes(want);
    const b = std.mem.sliceAsBytes(got);
    try testing.expectEqual(a.len, b.len);
    if (std.mem.indexOfDiff(u8, a, b)) |at| {
        std.debug.print("bits differ at byte {d} of {d}\n", .{ at, a.len });
        return error.TestBitsDiffer;
    }
}
