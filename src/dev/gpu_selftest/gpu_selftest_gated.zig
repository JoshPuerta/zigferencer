//! The gated residual lines of `gpu-selftest gated`: the plain epilogue blob and the FFN epilogue
//! blob of `gated_residual_epilogue.comp` at the Qwen4-35B-A3B shape (d 2048, 4 streams, 8
//! picks), at a decode row and at a prefill chunk of 128 rows. Two more lines time the mix down
//! matmul of a 128-row chunk (k 8192, n 260): the plain GEMM and the k-split GEMM.
//!
//! Chain. Each line records N dispatches in one submit with a barrier after each, as a step
//! records the epilogue of each layer, and `Rate.timeChain` divides the time by N. Each dispatch
//! adds the unit value of each row into its streams and writes the norm. The line then runs the
//! chain once more from the first state, and it compares the state and the norm with N CPU
//! epilogues of each row: the write back N times, then the norm.
//!
//! Comptime. The `use_vulkan` build option turns the Vulkan imports into `void` on a CPU build, so
//! the file still compiles there.

const std = @import("std");
const Allocator = std.mem.Allocator;
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

const context = zigferencer.cli.context;
const gated_residual = zigferencer.gated_residual;
const moe = zigferencer.moe;
const naive = zigferencer.ops;
const rate_mod = @import("gpu_selftest_rate.zig");
const gpu_selftest_common = @import("gpu_selftest_common.zig");
const gpu_selftest_roof = @import("gpu_selftest_roof.zig");
// These imports resolve to `void` on a CPU build, so the file still compiles there.
const vk = if (build_options.use_vulkan) @import("vulkan") else void;
const vulkan_ctx = if (build_options.use_vulkan) zigferencer.vulkan_ctx else void;
const kernels = if (build_options.use_vulkan) zigferencer.ops_vulkan else void;
const Epilogue = if (build_options.use_vulkan)
    kernels.gated_residual.GatedResidualEpilogue
else
    void;

// -- constants --------------------------------------------------------------

/// The widths of Qwen4-35B-A3B: 4 streams of 2048, a mix rank of 256, and 8 picks of 256 experts.
const d: u32 = 2048;
const streams: u32 = 4;
const rank: u32 = 256;
const state: u32 = streams * d;
const used: u32 = 8;
const experts: u32 = 256;
/// The router row: the 256 expert logits, then the shared gate logit.
const router_width: u32 = experts + 1;
/// The row of the down-inject outputs: the mix rank, then one inject output for each stream.
const proj_width: u32 = rank + streams;
const eps: f32 = 1e-6;

/// The rows of the two lines of each blob: a decode row, and one prefill chunk of the fused runner.
const line_rows = [_]u32{ 1, 128 };
const rows_max: u32 = 128;

/// The host arrays in the order of `Buffers.bufs`.
const arrays = 9;

comptime {
    for (line_rows) |rows| {
        std.debug.assert(rows >= 1 and rows <= rows_max);
    }
}

// -- types ------------------------------------------------------------------

/// The flags of `gpu-selftest gated`.
pub const Options = struct {
    repeat: u32,
    seed: u64,
    /// The dispatches of each chain line, 1 to `rate_mod.chain_max`.
    chain: u32,
};

/// The inputs of the lines on the host, `rows_max` rows.
const Data = struct {
    a: []f32,
    proj: []f32,
    norm_w: []f32,
    h: []f32,
    hn: []f32,
    downs: []f32,
    route_w: []f32,
    shared: []f32,
    router: []f32,

    fn init(arena: Allocator, seed: u64) !Data {
        const data: Data = .{
            .a = try arena.alloc(f32, rows_max * d),
            .proj = try arena.alloc(f32, rows_max * proj_width),
            .norm_w = try arena.alloc(f32, state),
            .h = try arena.alloc(f32, rows_max * state),
            .hn = try arena.alloc(f32, rows_max * state),
            .downs = try arena.alloc(f32, rows_max * used * d),
            .route_w = try arena.alloc(f32, rows_max * used),
            .shared = try arena.alloc(f32, rows_max * d),
            .router = try arena.alloc(f32, rows_max * router_width),
        };
        var prng: std.Random.DefaultPrng = .init(seed);
        const r = prng.random();
        gpu_selftest_common.fillN(r, data.a, 3);
        gpu_selftest_common.fillN(r, data.proj, 4);
        gpu_selftest_common.fillN(r, data.h, 4);
        gpu_selftest_common.fillN(r, data.hn, 2);
        gpu_selftest_common.fillN(r, data.downs, 2);
        gpu_selftest_common.fillN(r, data.shared, 2);
        gpu_selftest_common.fillN(r, data.router, 3);
        for (data.norm_w) |*v| {
            v.* = 1 + (r.float(f32) * 2 - 1) * 0.5;
        }

        // The route weights of the CPU router on the logits of each row.
        var probs: [experts]f32 = undefined;
        var ids: [used]u32 = undefined;
        for (0..rows_max) |i| {
            const logits = data.router[i * router_width ..][0..experts];
            moe.routeTopKSoftmax(logits, &probs, &ids);
            moe.routeWeights(&probs, &ids, 1, data.route_w[i * used ..][0..used]);
        }
        return data;
    }

    /// The host arrays in the order of `Buffers.bufs`.
    fn host(self: Data) [arrays][]const f32 {
        return .{
            self.a,     self.proj,    self.norm_w, self.h,      self.hn,
            self.downs, self.route_w, self.shared, self.router,
        };
    }
};

/// The device copies of the arrays of `Data`, in the order of `Data.host`.
const Buffers = struct {
    bufs: [arrays]kernels.DeviceBuffer,

    const a_at = 0;
    const proj_at = 1;
    const norm_w_at = 2;
    const h_at = 3;
    const hn_at = 4;
    const downs_at = 5;
    const route_w_at = 6;
    const shared_at = 7;
    const router_at = 8;

    fn deinit(self: *Buffers) void {
        for (&self.bufs) |*b| {
            b.deinit();
        }
    }

    fn view(self: *const Buffers, at: usize) vk.DescriptorBufferInfo {
        const b = &self.bufs[at];
        return .{ .buffer = b.buffer, .offset = 0, .range = b.capacity };
    }
};

/// A chain of one epilogue blob over `rows` rows, a barrier after each dispatch.
const EpilogueChain = struct {
    kernel: *const Epilogue,
    push: Epilogue.Push,
    rows: u32,
    dispatches: u32,

    pub fn recordChain(self: EpilogueChain, cb: vk.CommandBuffer) void {
        const core = &self.kernel.core;
        for (0..self.dispatches) |_| {
            self.kernel.record(cb, core.oneshot.desc_set, self.push, self.rows);
            rate_mod.barrierShader(core.ctx, cb);
        }
    }
};

/// A chain of one GEMM form of the mix down matmul, a barrier after each dispatch.
const MixDownChain = struct {
    plain: *kernels.LinearGemm,
    /// Null: the chain records the plain GEMM.
    split: ?*kernels.LinearGemmSplit,
    set: vk.DescriptorSet,
    rows: u32,
    dispatches: u32,

    pub fn recordChain(self: MixDownChain, cb: vk.CommandBuffer) void {
        for (0..self.dispatches) |_| {
            if (self.split) |split| {
                split.recordInto(cb, self.set, self.rows, state, proj_width);
            } else {
                self.plain.recordInto(cb, self.set, self.rows, state, proj_width);
            }
            rate_mod.barrierShader(self.plain.ctx, cb);
        }
    }
};

// -- api --------------------------------------------------------------------

/// Run the chain lines of the two epilogue blobs at each row count of `line_rows`.
pub fn gatedCheck(ctx: context.Context, opts: Options) !void {
    const w = &ctx.stdout.interface;
    const args = zigferencer.cli.args;
    if (opts.chain < 1 or opts.chain > rate_mod.chain_max) {
        return args.fail(ctx.io, "gated needs --chain 1..{d}", .{rate_mod.chain_max});
    }
    if (opts.repeat < 1 or opts.repeat > rate_mod.repeat_max) {
        return args.fail(ctx.io, "--repeat must be 1..{d}", .{rate_mod.repeat_max});
    }

    const ctxp = try ctx.arena.create(vulkan_ctx.Context);
    ctxp.* = try vulkan_ctx.Context.init(ctx.arena, ctx.vk_options);
    defer ctxp.deinit();

    _ = try gpu_selftest_roof.printDevice(ctx, ctxp);
    const rate = try ctx.arena.create(rate_mod.Rate);
    rate.* = try rate_mod.Rate.init(ctxp);
    defer rate.deinit();

    const shape: kernels.gated_residual.Shape = .{ .d = d, .streams = streams, .rank = rank };
    var plain = try Epilogue.init(ctxp, shape, .plain);
    defer plain.deinit();
    var ffn = try Epilogue.init(ctxp, shape, .ffn_sum);
    defer ffn.deinit();

    const data = try Data.init(ctx.arena, opts.seed);
    var b: Buffers = .{ .bufs = @splat(.{ .ctx = ctxp }) };
    defer b.deinit();
    for (&b.bufs, data.host()) |*buf, src| {
        try buf.ensure(@as(u64, src.len) * @sizeOf(f32));
        try rate.upload(buf, @ptrCast(src));
    }
    const plain_infos = [_]vk.DescriptorBufferInfo{
        b.view(Buffers.a_at),
        b.view(Buffers.proj_at),
        b.view(Buffers.norm_w_at),
        b.view(Buffers.h_at),
        b.view(Buffers.hn_at),
    };
    const ffn_infos = [_]vk.DescriptorBufferInfo{
        b.view(Buffers.downs_at),
        b.view(Buffers.route_w_at),
        b.view(Buffers.shared_at),
        b.view(Buffers.router_at),
        b.view(Buffers.proj_at),
        b.view(Buffers.norm_w_at),
        b.view(Buffers.h_at),
        b.view(Buffers.hn_at),
    };
    comptime std.debug.assert(plain_infos.len == Epilogue.bindings);
    comptime std.debug.assert(ffn_infos.len == Epilogue.bindings_ffn);
    kernels.updateStorageBindings(ctxp, plain.core.oneshot.desc_set, &plain_infos);
    kernels.updateStorageBindings(ctxp, ffn.core.oneshot.desc_set, &ffn_infos);

    try w.print("gated seed={d} repeat={d} chain={d} d={d} streams={d} used={d}\n", .{
        opts.seed,
        opts.repeat,
        opts.chain,
        d,
        streams,
        used,
    });
    try w.flush();
    var bad: u32 = 0;
    for ([_]*const Epilogue{ &plain, &ffn }) |kernel| {
        for (line_rows) |rows| {
            const chain: EpilogueChain = .{
                .kernel = kernel,
                .push = pushOf(kernel.form),
                .rows = rows,
                .dispatches = opts.chain,
            };
            bad += @intFromBool(!try chainLine(ctx, rate, &b, data, chain, opts.repeat));
        }
    }
    bad += try mixDownLines(ctx, rate, &b, data, opts);

    try w.print("gated RESULT: {s} (lines that fail the check: {d})\n", .{
        if (bad == 0) "PASS" else "FAIL",
        bad,
    });
    try w.flush();
    if (bad != 0) return error.GatedCheckFailed;
}

// -- helpers ----------------------------------------------------------------

/// The time of the mix down matmul of one chunk in each GEMM form, and its bits against the CPU
/// fold of the split order. The split form must give those bits, and the plain form must stay in
/// its tolerance. Returns the count of lines that fail.
fn mixDownLines(
    ctx: context.Context,
    rate: *rate_mod.Rate,
    b: *const Buffers,
    data: Data,
    opts: Options,
) !u32 {
    const w = &ctx.stdout.interface;
    const ctxp = rate.ctx;
    const Split = kernels.LinearGemmSplit;
    const rows = rows_max;
    const count = @as(usize, rows) * proj_width;
    // The epilogue lines wrote `hn`, so the matmul input starts again from the first values.
    try rate.upload(&b.bufs[Buffers.hn_at], @ptrCast(data.hn));

    var prng: std.Random.DefaultPrng = .init(opts.seed ^ 0x5B11);
    const r = prng.random();
    const blocks = state / 32;
    const weight_bytes = try ctx.arena.alloc(u8, @as(usize, proj_width) * blocks * 34);
    for (0..@as(usize, proj_width) * blocks) |blk| {
        const block = weight_bytes[blk * 34 ..][0..34];
        const scale: f16 = @floatCast(0.005 + 0.02 * r.float(f32));
        std.mem.writeInt(u16, block[0..2], @bitCast(scale), .little);
        for (block[2..]) |*q| {
            q.* = @bitCast(@as(i8, @intFromFloat(@round((r.float(f32) - 0.5) * 250.0))));
        }
    }
    var weight = try kernels.Q80Weight.init(ctxp, weight_bytes, state, proj_width);
    defer weight.deinit();

    var plain = try kernels.LinearGemm.init(ctxp, .q8_0);
    defer plain.deinit();
    var split = try Split.init(ctxp);
    defer split.deinit();
    var out: kernels.DeviceBuffer = .{ .ctx = ctxp };
    defer out.deinit();
    try out.ensure(@as(u64, Split.out_planes) * count * @sizeOf(f32));
    const oneshot = try kernels.OneShot.init(ctxp, plain.pipeline.set_layout, 4);
    defer oneshot.deinit(ctxp);
    const infos = [_]vk.DescriptorBufferInfo{
        b.view(Buffers.hn_at),
        weight.scales,
        weight.quants,
        .{ .buffer = out.buffer, .offset = 0, .range = out.capacity },
    };
    kernels.updateStorageBindings(ctxp, oneshot.desc_set, &infos);

    const want = try ctx.arena.alloc(f32, count);
    for (want, 0..) |*v, i| {
        const row: u32 = @intCast(i / proj_width);
        const col: u32 = @intCast(i % proj_width);
        v.* = Split.orderedOutput(data.hn, weight_bytes, state, row, col);
    }

    var bad: u32 = 0;
    for ([_]bool{ false, true }) |is_split| {
        const chain: MixDownChain = .{
            .plain = &plain,
            .split = if (is_split) &split else null,
            .set = oneshot.desc_set,
            .rows = rows,
            .dispatches = opts.chain,
        };
        const spread = try rate.timeChain(chain, chain.dispatches, opts.repeat);
        const got_words = try rate.checkChain(chain, &out, count);
        const got: []const f32 = @ptrCast(got_words);
        var bits: u32 = 0;
        for (got, want) |g, x| {
            bits += @intFromBool(@as(u32, @bitCast(g)) != @as(u32, @bitCast(x)));
        }

        const err = relErr(got, want);
        const ok = if (is_split) bits == 0 else err <= Split.q8_0.tolerance.relative;
        bad += @intFromBool(!ok);
        try w.print(
            "gated form={s} k={d} n={d} rows={d} segments={d} chain={d} chain_us_min={d:.2} " ++
                "chain_us_med={d:.2} chain_us_max={d:.2} bits_vs_ordered={d} " ++
                "rel_max_vs_cpu={e:.2} check={s}\n",
            .{
                if (is_split) "mix_down_split" else "mix_down_plain",
                state,
                proj_width,
                rows,
                if (is_split) Split.segments else 1,
                chain.dispatches,
                spread.min_ns / 1000.0,
                spread.median_ns / 1000.0,
                spread.max_ns / 1000.0,
                bits,
                err,
                if (ok) "ok" else "BAD",
            },
        );
        try w.flush();
    }

    return bad;
}

/// The push block of the write back of a unit: the unit value of each row from `a`, or from the
/// expert sum and the shared expert in the FFN form.
fn pushOf(form: Epilogue.Form) Epilogue.Push {
    const ffn = form == .ffn_sum;
    return .{
        .d = d,
        .streams = streams,
        .rank = rank,
        .source = .unit,
        .norm = 1,
        .a_off = 0,
        .a_rstride = d,
        .p_rstride = proj_width,
        .used = if (ffn) used else 0,
        .router_rstride = if (ffn) router_width else 0,
        .router_col = if (ffn) experts else 0,
        .eps = eps,
    };
}

/// One chain line: the time of one dispatch, then one more run of the chain from the first state
/// against the CPU epilogues. Returns whether the line passes.
fn chainLine(
    ctx: context.Context,
    rate: *rate_mod.Rate,
    b: *const Buffers,
    data: Data,
    chain: EpilogueChain,
    repeat: u32,
) !bool {
    const w = &ctx.stdout.interface;
    std.debug.assert(chain.rows >= 1 and chain.rows <= rows_max);
    const spread = try rate.timeChain(chain, chain.dispatches, repeat);

    // The timed runs moved the state, so the check starts again from the first state.
    const len = @as(usize, chain.rows) * state;
    try rate.upload(&b.bufs[Buffers.h_at], @ptrCast(data.h));
    const hn_words = try rate.checkChain(chain, &b.bufs[Buffers.hn_at], len);
    const hn = try ctx.arena.dupe(f32, @ptrCast(hn_words));
    const h_words = try rate.read(&b.bufs[Buffers.h_at], len);
    const h = try ctx.arena.dupe(f32, @ptrCast(h_words));

    const ffn = chain.kernel.form == .ffn_sum;
    const want_h = try ctx.arena.dupe(f32, data.h[0..len]);
    const want_hn = try ctx.arena.alloc(f32, len);
    for (0..chain.rows) |i| {
        const at = i * state;
        const row_h = want_h[at..][0..state];
        cpuEpilogue(data, ffn, chain.dispatches, i, row_h, want_hn[at..][0..state]);
    }

    const err = @max(relErr(h, want_h), relErr(hn, want_hn));
    const ok = err <= Epilogue.requires.tolerance.relative;
    try w.print(
        "gated form={s} d={d} streams={d} used={d} rows={d} chain={d} chain_us_min={d:.2} " ++
            "chain_us_med={d:.2} chain_us_max={d:.2} rel_max_vs_cpu={e:.2} check={s}\n",
        .{
            if (ffn) "gated_residual_epilogue_ffn" else "gated_residual_epilogue",
            d,
            streams,
            used,
            chain.rows,
            chain.dispatches,
            spread.min_ns / 1000.0,
            spread.median_ns / 1000.0,
            spread.max_ns / 1000.0,
            err,
            if (ok) "ok" else "BAD",
        },
    );
    try w.flush();
    return ok;
}

/// The CPU epilogues of row i into `h` and `hn`: the unit value, `times` write backs, and the
/// norm.
fn cpuEpilogue(data: Data, ffn: bool, times: u32, i: usize, h: []f32, hn: []f32) void {
    std.debug.assert(times >= 1);
    std.debug.assert(h.len == state and hn.len == state);
    var a: [d]f32 = undefined;
    if (ffn) {
        const downs = data.downs[i * used * d ..][0 .. used * d];
        moe.sumExperts(downs, data.route_w[i * used ..][0..used], &a);
        const logit = data.router[i * router_width + experts];
        moe.addSharedExpert(logit, data.shared[i * d ..][0..d], &a);
    } else {
        @memcpy(&a, data.a[i * d ..][0..d]);
    }

    var inject: [streams]f32 = undefined;
    gated_residual.injectWeights(data.proj[i * proj_width + rank ..][0..streams], &inject);
    for (0..times) |_| {
        gated_residual.writeBack(&a, &inject, h);
    }
    for (0..streams) |s| {
        naive.rmsnorm(h[s * d ..][0..d], data.norm_w[s * d ..][0..d], eps, hn[s * d ..][0..d]);
    }
}

/// The largest error over the largest value of `want`.
fn relErr(got: []const f32, want: []const f32) f64 {
    std.debug.assert(got.len == want.len);
    var err: f64 = 0;
    var top: f64 = 0;
    for (got, want) |g, v| {
        err = @max(err, @abs(@as(f64, g) - v));
        top = @max(top, @abs(@as(f64, v)));
    }
    return if (top > 0) err / top else err;
}
