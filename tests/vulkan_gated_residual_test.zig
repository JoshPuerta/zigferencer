//! The gated residual kernels, the engram gate, and the Qwen4 GDN step on the device against
//! their CPU references, at the widths of Qwen4-35B-A3B.
//!
//! Bits. Every add and multiply of the gated residual kernels is `precise`. So the write back,
//! the expert sum, and the shared add equal the CPU ops bit for bit when the inject weights and
//! the shared gate are exact: an inject output of 0 gives the weight 1, an inject output of 400
//! gives 2, and a gate logit of 0 gives 0.5. The stream mix equals the CPU op bit for bit when
//! each sigmoid is exact, so the test fixes the add order of the streams.
//!
//! Bounds. A kernel that reorders a sum or takes the device `exp` stays within the tolerance that
//! its wrapper declares, normwise over each output: the largest error over the largest value.
//!
//! Rows. A row alone gets the bits of the same row in a dispatch of 3 rows. An engram run of 3
//! rows of one slot gets the bits of 3 dispatches of one row each.
//!
//! Device. `vulkan_device.zig` opens the context, on the software device when the environment
//! asks for it. Each test returns `error.SkipZigTest` when Vulkan cannot start.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");

const engram = zigferencer.engram;
const gated_residual = zigferencer.gated_residual;
const gdn = zigferencer.gdn;
const moe = zigferencer.moe;
const naive = zigferencer.ops;
const kernels = zigferencer.ops_vulkan;
const Tensor = zigferencer.tensor.Tensor;
const Epilogue = kernels.gated_residual.GatedResidualEpilogue;
const Rank = kernels.gated_residual.GatedResidualRank;
const Mix = kernels.gated_residual.GatedResidualMix;
const EngramGate = kernels.engram.EngramGate;
const Stage = kernels.gated_residual.Stage;
const testing = std.testing;

// -- fixtures ---------------------------------------------------------------

/// The widths of Qwen4-35B-A3B.
const d: u32 = 2048;
const streams: u32 = 4;
const rank: u32 = 256;
const state: u32 = streams * d;
const used: u32 = 8;
const experts: u32 = 256;
/// The router row: the 256 expert logits, then the shared gate logit.
const router_width: u32 = experts + 1;
const shape: kernels.gated_residual.Shape = .{ .d = d, .streams = streams, .rank = rank };
const eps: f32 = 1e-6;
const rows: u32 = 3;
const proj_width: u32 = rank + streams;

/// The inject output of stream s of row i in the bit cases: 0 gives the weight 1, and 400 gives
/// the weight 2 because exp(-100) is below half an ulp of 1.
fn exactInject(i: usize, s: usize) f32 {
    return if ((i + s) % 2 == 0) 0 else 400;
}

/// The inputs of the epilogue cases.
const EpilogueData = struct {
    a: []f32,
    proj: []f32,
    norm_w: []f32,
    h: []f32,
    hn: []f32,
    downs: []f32,
    route_w: []f32,
    shared: []f32,
    router: []f32,

    fn init(arena: std.mem.Allocator, r: std.Random, exact: bool) !EpilogueData {
        const data: EpilogueData = .{
            .a = try arena.alloc(f32, rows * 2 * d),
            .proj = try arena.alloc(f32, rows * proj_width),
            .norm_w = try arena.alloc(f32, state),
            .h = try arena.alloc(f32, rows * state),
            .hn = try arena.alloc(f32, rows * state),
            .downs = try arena.alloc(f32, rows * used * d),
            .route_w = try arena.alloc(f32, rows * used),
            .shared = try arena.alloc(f32, rows * d),
            .router = try arena.alloc(f32, rows * router_width),
        };
        fill(r, data.a, 3);
        fill(r, data.proj, 4);
        fill(r, data.h, 4);
        fill(r, data.hn, 2);
        fill(r, data.downs, 2);
        fill(r, data.shared, 2);
        fill(r, data.router, 3);
        for (data.norm_w) |*v| {
            v.* = 1 + (r.float(f32) * 2 - 1) * 0.5;
        }

        // The route weights of the CPU router on the logits of each row.
        var probs: [experts]f32 = undefined;
        var ids: [used]u32 = undefined;
        for (0..rows) |i| {
            const logits = data.router[i * router_width ..][0..experts];
            moe.routeTopKSoftmax(logits, &probs, &ids);
            moe.routeWeights(&probs, &ids, 1, data.route_w[i * used ..][0..used]);
        }

        if (exact) {
            for (0..rows) |i| {
                for (0..streams) |s| {
                    data.proj[i * proj_width + rank + s] = exactInject(i, s);
                }

                data.router[i * router_width + experts] = 0;
            }
        }

        return data;
    }
};

/// The CPU epilogue of row i into `h` and `hn`: the unit value, the write back, and the norm.
fn cpuEpilogue(
    data: EpilogueData,
    source: Epilogue.Source,
    ffn: bool,
    a_rstride: u32,
    i: usize,
    h: []f32,
    hn: []f32,
) void {
    var a: [d]f32 = undefined;
    if (ffn) {
        const downs = data.downs[i * used * d ..][0 .. used * d];
        moe.sumExperts(downs, data.route_w[i * used ..][0..used], &a);
        const logit = data.router[i * router_width + experts];
        moe.addSharedExpert(logit, data.shared[i * d ..][0..d], &a);
    } else {
        @memcpy(&a, data.a[i * a_rstride ..][0..d]);
    }

    switch (source) {
        .embed => for (0..streams) |s| {
            @memcpy(h[s * d ..][0..d], &a);
        },
        .unit => {
            var w: [streams]f32 = undefined;
            gated_residual.injectWeights(data.proj[i * proj_width + rank ..][0..streams], &w);
            gated_residual.writeBack(&a, &w, h);
        },
        .none => {},
    }

    for (0..streams) |s| {
        naive.rmsnorm(h[s * d ..][0..d], data.norm_w[s * d ..][0..d], eps, hn[s * d ..][0..d]);
    }
}

fn epiloguePush(source: Epilogue.Source, ffn: bool, a_rstride: u32) Epilogue.Push {
    return .{
        .d = d,
        .streams = streams,
        .rank = rank,
        .source = source,
        .norm = 1,
        .a_off = 0,
        .a_rstride = a_rstride,
        .p_rstride = proj_width,
        .used = if (ffn) used else 0,
        .router_rstride = if (ffn) router_width else 0,
        .router_col = if (ffn) experts else 0,
        .eps = eps,
    };
}

/// Run the epilogue on rows `lo .. lo + n` of `data` into `h` and `hn`, which hold those rows.
fn runEpilogue(
    kernel: *Epilogue,
    data: EpilogueData,
    push: Epilogue.Push,
    lo: u32,
    n: u32,
    h: []f32,
    hn: []f32,
) !void {
    const proj = data.proj[lo * proj_width ..][0 .. n * proj_width];
    switch (kernel.form) {
        .plain => {
            const a = data.a[lo * push.a_rstride ..][0 .. n * push.a_rstride];
            const stages = [_]Stage{ in(a), in(proj), in(data.norm_w), out(h), out(hn) };
            try kernel.run(&stages, push, n);
        },
        .ffn_sum => {
            const stages = [_]Stage{
                in(data.downs[lo * used * d ..][0 .. n * used * d]),
                in(data.route_w[lo * used ..][0 .. n * used]),
                in(data.shared[lo * d ..][0 .. n * d]),
                in(data.router[lo * router_width ..][0 .. n * router_width]),
                in(proj),
                in(data.norm_w),
                out(h),
                out(hn),
            };
            try kernel.run(&stages, push, n);
        },
    }
}

/// One epilogue case: the device rows against the CPU rows, and row 1 alone against row 1. With
/// `exact` the state must equal the CPU bit for bit.
fn checkEpilogue(
    arena: std.mem.Allocator,
    kernel: *Epilogue,
    data: EpilogueData,
    source: Epilogue.Source,
    exact: bool,
) !void {
    const ffn = kernel.form == .ffn_sum;
    const a_rstride: u32 = if (source == .embed) 2 * d else d;
    const push = epiloguePush(source, ffn, a_rstride);

    const h = try arena.dupe(f32, data.h);
    const hn = try arena.dupe(f32, data.hn);
    try runEpilogue(kernel, data, push, 0, rows, h, hn);

    const want_h = try arena.dupe(f32, data.h);
    const want_hn = try arena.alloc(f32, rows * state);
    for (0..rows) |i| {
        const at = i * state;
        const row_h = want_h[at..][0..state];
        cpuEpilogue(data, source, ffn, a_rstride, i, row_h, want_hn[at..][0..state]);
    }

    if (exact) {
        try expectBits(want_h, h);
    }

    // Row 1 alone gives the bits of row 1 of the step.
    const h1 = try arena.dupe(f32, data.h[state..][0..state]);
    const hn1 = try arena.dupe(f32, data.hn[state..][0..state]);
    try runEpilogue(kernel, data, push, 1, 1, h1, hn1);
    try expectBits(h[state..][0..state], h1);
    try expectBits(hn[state..][0..state], hn1);

    const tolerance = Epilogue.requires.tolerance.relative;
    const err_h = relErr(h, want_h);
    const err_hn = relErr(hn, want_hn);
    try testing.expect(err_h <= tolerance);
    try testing.expect(err_hn <= tolerance);
}

// -- tests ------------------------------------------------------------------

test "epilogue: the write back gives the CPU bits, and the norm stays in its bound" {
    const gpa = testing.allocator;
    var ctx = try vulkan_device.openContext(gpa);
    defer ctx.deinit();

    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(0x6A7E_B001);
    const r = prng.random();

    var kernel = try Epilogue.init(&ctx, shape, .plain);
    defer kernel.deinit();

    const exact = try EpilogueData.init(arena, r, true);
    for ([_]Epilogue.Source{ .unit, .embed, .none }) |source| {
        try checkEpilogue(arena, &kernel, exact, source, true);
    }

    const any = try EpilogueData.init(arena, r, false);
    try checkEpilogue(arena, &kernel, any, .unit, false);
}

test "epilogue ffn: the expert sum and the shared add give the CPU bits" {
    const gpa = testing.allocator;
    var ctx = try vulkan_device.openContext(gpa);
    defer ctx.deinit();

    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(0x6A7E_B002);
    const r = prng.random();

    var kernel = try Epilogue.init(&ctx, shape, .ffn_sum);
    defer kernel.deinit();

    const exact = try EpilogueData.init(arena, r, true);
    try checkEpilogue(arena, &kernel, exact, .unit, true);
    const any = try EpilogueData.init(arena, r, false);
    try checkEpilogue(arena, &kernel, any, .unit, false);
}

test "rank: mixRank on the device stays in its bound, and a row alone keeps its bits" {
    const gpa = testing.allocator;
    var ctx = try vulkan_device.openContext(gpa);
    defer ctx.deinit();

    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(0x6A7E_B003);
    const r = prng.random();

    var kernel = try Rank.init(&ctx, shape);
    defer kernel.deinit();

    var worst: f64 = 0;
    // The inject form reads R of R + S outputs, and the output mix form reads R of R.
    for ([_]u32{ proj_width, rank }) |p_rstride| {
        const proj = try arena.alloc(f32, rows * p_rstride);
        fill(r, proj, 40);
        const got = try arena.alloc(f32, rows * rank);
        const push: Rank.Push = .{ .rank = rank, .streams = streams, .p_rstride = p_rstride };
        try kernel.run(&.{ in(proj), out(got) }, push, rows);

        const want = try arena.alloc(f32, rows * rank);
        for (0..rows) |i| {
            const down = proj[i * p_rstride ..][0..rank];
            gated_residual.mixRank(down, streams, want[i * rank ..][0..rank]);
        }

        const one = try arena.alloc(f32, rank);
        try kernel.run(&.{ in(proj[p_rstride..][0..p_rstride]), out(one) }, push, 1);
        try expectBits(got[rank..][0..rank], one);

        worst = @max(worst, relErr(got, want));
    }

    try testing.expect(worst <= Rank.requires.tolerance.relative);
}

/// The up weight of the mix: the GGUF Q8_0 bytes and the device split of the same blocks.
const MixWeight = struct {
    gguf: []u8,
    scales: []u16,
    quants: []u8,

    const blocks = rank / 32;
    const outputs = state;

    fn init(arena: std.mem.Allocator, r: std.Random, exact: bool) !MixWeight {
        const self: MixWeight = .{
            .gguf = try arena.alloc(u8, outputs * blocks * 34),
            .scales = try arena.alloc(u16, outputs * blocks),
            .quants = try arena.alloc(u8, outputs * rank),
        };
        for (0..outputs) |o| {
            const s = o / d;
            for (0..blocks) |c| {
                var scale: f16 = @floatCast(0.001 + r.float(f32) * 0.01);
                if (exact) {
                    scale = if (s % 2 == 0) 0 else 1;
                }

                const bits: u16 = @bitCast(scale);
                const at = (o * blocks + c) * 34;
                std.mem.writeInt(u16, self.gguf[at..][0..2], bits, .little);
                self.scales[o * blocks + c] = bits;
                for (0..32) |e| {
                    const q: i8 = if (exact) 100 else r.intRangeAtMost(i8, -127, 127);
                    self.gguf[at + 2 + e] = @bitCast(q);
                    self.quants[o * rank + c * 32 + e] = @bitCast(q);
                }
            }
        }

        return self;
    }

    fn tensor(self: MixWeight) Tensor {
        return .{
            .dtype = .q8_0,
            .n_dims = 2,
            .shape = .{ rank, outputs, 0, 0 },
            .byte_stride = .{ blocks * 34, 0, 0, 0 },
            .data = self.gguf,
        };
    }
};

/// The device mix of `rows` rows against the CPU linear and `mixStreams`. Returns the normwise
/// error. With `exact` each sigmoid is 0.5 or 1, and the rows must equal the CPU bit for bit.
fn checkMix(arena: std.mem.Allocator, kernel: *Mix, r: std.Random, exact: bool) !f64 {
    const weight = try MixWeight.init(arena, r, exact);
    const rv = try arena.alloc(f32, rows * rank);
    for (rv) |*v| {
        v.* = if (exact) 0.5 + r.float(f32) * 0.5 else (r.float(f32) * 2 - 1);
    }

    const hn = try arena.alloc(f32, rows * state);
    fill(r, hn, 2);
    const got = try arena.alloc(f32, rows * d);
    const stages = [_]Stage{ in(rv), in(weight.scales), in(weight.quants), in(hn), out(got) };
    try kernel.run(&stages, rows);

    const want = try arena.alloc(f32, rows * d);
    const g = try arena.alloc(f32, state);
    for (0..rows) |i| {
        naive.linearF32Q80(rv[i * rank ..][0..rank], weight.tensor(), g);
        gated_residual.mixStreams(g, hn[i * state ..][0..state], want[i * d ..][0..d]);
    }

    if (exact) {
        try expectBits(want, got);
    }

    const one = try arena.alloc(f32, d);
    const alone = [_]Stage{
        in(rv[rank..][0..rank]),
        in(weight.scales),
        in(weight.quants),
        in(hn[state..][0..state]),
        out(one),
    };
    try kernel.run(&alone, 1);
    try expectBits(got[d..][0..d], one);

    return relErr(got, want);
}

test "mix: the up linear with the stream mix, the add order of the streams, and its bound" {
    const gpa = testing.allocator;
    var ctx = try vulkan_device.openContext(gpa);
    defer ctx.deinit();

    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(0x6A7E_B004);
    const r = prng.random();

    var kernel = try Mix.init(&ctx, shape);
    defer kernel.deinit();

    _ = try checkMix(arena, &kernel, r, true);
    const err = try checkMix(arena, &kernel, r, false);
    try testing.expect(err <= Mix.requires.tolerance.relative);
}

/// The inputs of an engram run and the conv state of its slot.
const EngramData = struct {
    key: []f32,
    value: []f32,
    norm_key: []f32,
    norm_query: []f32,
    norm_conv: []f32,
    conv_w: []f32,
    h: []f32,
    conv_state: []f32,

    const kernel_taps: u32 = 4;
    const dilation: u32 = 3;

    fn init(arena: std.mem.Allocator, r: std.Random) !EngramData {
        const slots = (kernel_taps - 1) * dilation;
        const data: EngramData = .{
            .key = try arena.alloc(f32, rows * state),
            .value = try arena.alloc(f32, rows * d),
            .norm_key = try arena.alloc(f32, state),
            .norm_query = try arena.alloc(f32, state),
            .norm_conv = try arena.alloc(f32, state),
            .conv_w = try arena.alloc(f32, state * kernel_taps),
            .h = try arena.alloc(f32, rows * state),
            .conv_state = try arena.alloc(f32, slots * state),
        };
        fill(r, data.key, 2);
        fill(r, data.value, 1);
        fill(r, data.conv_w, 0.5);
        fill(r, data.h, 3);
        fill(r, data.conv_state, 1);
        for ([_][]f32{ data.norm_key, data.norm_query, data.norm_conv }) |w| {
            for (w) |*v| {
                v.* = 1 + (r.float(f32) * 2 - 1) * 0.5;
            }
        }

        return data;
    }

    fn push(row0: u32, n_rows: u32) EngramGate.Push {
        return .{
            .d = d,
            .streams = streams,
            .kernel = kernel_taps,
            .dilation = dilation,
            .n_rows = n_rows,
            .row0 = row0,
            .conv_off = 0,
            .eps = eps,
            .root_d = EngramGate.rootOf(d),
        };
    }

    fn run(
        self: EngramData,
        kernel: *EngramGate,
        h: []f32,
        conv: []f32,
        p: EngramGate.Push,
    ) !void {
        const stages = [EngramGate.bindings]Stage{
            in(self.key),
            in(self.value),
            in(self.norm_key),
            in(self.norm_query),
            in(self.norm_conv),
            in(self.conv_w),
            out(h),
            out(conv),
        };
        try kernel.run(&stages, p);
    }
};

/// The norm of each stream of `x` with its slice of `weight`, as the CPU runner runs it.
fn normStreams(x: []const f32, weight: []const f32, dst: []f32) void {
    for (0..streams) |s| {
        naive.rmsnorm(x[s * d ..][0..d], weight[s * d ..][0..d], eps, dst[s * d ..][0..d]);
    }
}

test "engram gate: a run of one slot against the CPU ops, and the bits of one row a dispatch" {
    const gpa = testing.allocator;
    var ctx = try vulkan_device.openContext(gpa);
    defer ctx.deinit();

    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(0x6A7E_B005);
    const r = prng.random();

    var kernel = try EngramGate.init(&ctx, shape);
    defer kernel.deinit();

    const data = try EngramData.init(arena, r);
    const h = try arena.dupe(f32, data.h);
    const conv = try arena.dupe(f32, data.conv_state);
    try data.run(&kernel, h, conv, EngramData.push(0, rows));

    // The CPU ops in the order of the CPU runner, one row after the other.
    const want_h = try arena.dupe(f32, data.h);
    const want_conv = try arena.dupe(f32, data.conv_state);
    const kn = try arena.alloc(f32, state);
    const q = try arena.alloc(f32, state);
    const gated = try arena.alloc(f32, state);
    const normed = try arena.alloc(f32, state);
    for (0..rows) |i| {
        const at = i * state;
        normStreams(data.key[at..][0..state], data.norm_key, kn);
        normStreams(want_h[at..][0..state], data.norm_query, q);
        engram.gatedValues(kn, q, data.value[i * d ..][0..d], gated);
        normStreams(gated, data.norm_conv, normed);
        engram.addShortConv(data.conv_w, EngramData.dilation, want_conv, normed, gated);
        naive.residualAdd(gated, want_h[at..][0..state]);
    }

    // One dispatch a row carries the conv state through memory and gives the same bits.
    const h1 = try arena.dupe(f32, data.h);
    const conv1 = try arena.dupe(f32, data.conv_state);
    for (0..rows) |i| {
        try data.run(&kernel, h1, conv1, EngramData.push(@intCast(i), 1));
    }

    try expectBits(h, h1);
    try expectBits(conv, conv1);

    const err_h = relErr(h, want_h);
    const err_conv = relErr(conv, want_conv);
    try testing.expect(err_h <= EngramGate.requires.tolerance.relative);
    try testing.expect(err_conv <= EngramGate.requires.tolerance.relative);
}

/// One GDN case of the fused sigmoid form against `gdn.step` with the sigmoid gate.
fn checkGdn(
    arena: std.mem.Allocator,
    ctx: *const zigferencer.vulkan_ctx.Context,
    r: std.Random,
    dims: gdn.Dims,
    tokens: u32,
) !f64 {
    const cd = dims.convDim();
    const vd = dims.valueDim();
    const nv = dims.n_v_heads;
    const qkv_gate = try arena.alloc(f32, tokens * (cd + vd));
    const beta_alpha = try arena.alloc(f32, tokens * 2 * nv);
    const conv_w = try arena.alloc(f32, dims.conv_kernel * cd);
    const ssm_a = try arena.alloc(f32, nv);
    const dt_bias = try arena.alloc(f32, nv);
    const ssm_norm = try arena.alloc(f32, dims.head_dim);
    const state0 = try arena.alloc(f32, dims.stateLen());
    const conv0 = try arena.alloc(f32, dims.convStateLen());
    fill(r, qkv_gate, 1);
    fill(r, beta_alpha, 1);
    fill(r, conv_w, 0.25);
    fill(r, dt_bias, 1);
    fill(r, ssm_norm, 1);
    fill(r, state0, 1);
    fill(r, conv0, 1);
    for (ssm_a) |*v| {
        v.* = -(r.float(f32) + 0.5);
    }

    var kernel = try kernels.GdnDecode.initForm(ctx, .fused_sigmoid);
    defer kernel.deinit();

    const st = try arena.dupe(f32, state0);
    const cv = try arena.dupe(f32, conv0);
    const o = try arena.alloc(f32, tokens * vd);
    try kernel.runFused(
        tokens,
        @intCast(dims.n_k_heads),
        @intCast(nv),
        @intCast(dims.head_dim),
        @intCast(dims.conv_kernel),
        qkv_gate,
        beta_alpha,
        conv_w,
        ssm_a,
        dt_bias,
        ssm_norm,
        eps,
        st,
        cv,
        o,
    );

    const want_st = try arena.dupe(f32, state0);
    const want_cv = try arena.dupe(f32, conv0);
    const want_o = try arena.alloc(f32, tokens * vd);
    const row = try arena.alloc(f32, cd + vd);
    for (0..tokens) |t| {
        @memcpy(row, qkv_gate[t * (cd + vd) ..][0 .. cd + vd]);
        const qg = gdn.splitQkvGate(dims, row);
        const ba = gdn.splitBetaAlpha(dims, beta_alpha[t * 2 * nv ..][0 .. 2 * nv]);
        gdn.step(
            dims,
            qg.qkv,
            qg.z,
            ba.a,
            ba.b,
            conv_w,
            ssm_a,
            dt_bias,
            ssm_norm,
            eps,
            want_st,
            want_cv,
            want_o[t * vd ..][0..vd],
        );
    }

    try expectBits(want_cv, cv);
    return @max(relErr(o, want_o), relErr(st, want_st));
}

test "gdn fused sigmoid: the Qwen4 step against gdn.step with the sigmoid gate" {
    const gpa = testing.allocator;
    var ctx = try vulkan_device.openContext(gpa);
    defer ctx.deinit();

    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng: std.Random.DefaultPrng = .init(0x6A7E_B006);
    const r = prng.random();

    const head_dim = zigferencer.limits.gdn_head_dim;
    const qwen4: gdn.Dims = .{
        .n_k_heads = 16,
        .n_v_heads = 32,
        .head_dim = head_dim,
        .conv_kernel = 4,
        .output_gate = .sigmoid,
    };
    const small: gdn.Dims = .{
        .n_k_heads = 2,
        .n_v_heads = 4,
        .head_dim = head_dim,
        .conv_kernel = 4,
        .output_gate = .sigmoid,
    };
    const err_qwen4 = try checkGdn(arena, &ctx, r, qwen4, 1);
    const err_small = try checkGdn(arena, &ctx, r, small, 3);
    const tolerance = kernels.GdnDecode.requires.tolerance.relative;
    try testing.expect(err_qwen4 <= tolerance);
    try testing.expect(err_small <= tolerance);
}

// -- fixtures: checks -------------------------------------------------------

fn fill(r: std.Random, x: []f32, amp: f32) void {
    for (x) |*v| {
        v.* = (r.float(f32) * 2 - 1) * amp;
    }
}

fn in(slice: anytype) Stage {
    return .{ .bytes = @constCast(std.mem.sliceAsBytes(slice)), .read_back = false };
}

fn out(slice: anytype) Stage {
    return .{ .bytes = std.mem.sliceAsBytes(slice), .read_back = true };
}

/// The largest error over the largest value of `want`.
fn relErr(got: []const f32, want: []const f32) f64 {
    var err: f64 = 0;
    var top: f64 = 0;
    for (got, want) |g, w| {
        err = @max(err, @abs(@as(f64, g) - w));
        top = @max(top, @abs(@as(f64, w)));
    }

    return if (top > 0) err / top else err;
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
