//! The Gated DeltaNet checks of `gpu-selftest`: the decode step and the chunked prefill scan,
//! against the CPU reference in `ops/gdn.zig`.
//!
//! Chain. `--chain N` then times the fused sigmoid blob of Qwen4 at its GDN shape. The chain line
//! records N dispatches of one token in one submit, a barrier after each, and dispatch i reads
//! token row i. So the chain is the decode of N tokens of one slot. The run line times one
//! dispatch over a prefill chunk of one slot. Each line then runs its dispatches once more from
//! the first state, and it compares the readout, the state, and the conv ring with `gdn.step`.
//!
//! Blobs. Each decode and chunk case runs the blob that a runner binds for its shape, and its
//! header names the schedule. The 27B case writes the grouped order of its runner, so the check
//! regroups the CPU readout.

const std = @import("std");
const Allocator = std.mem.Allocator;
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

const context = zigferencer.cli.context;
const gdn = zigferencer.gdn;
const hadamard = zigferencer.hadamard;
// These imports resolve to `void` on a CPU build, so the file still compiles there.
const vk = if (build_options.use_vulkan) @import("vulkan") else void;
const vulkan_ctx = if (build_options.use_vulkan) zigferencer.vulkan_ctx else void;
const kernels = if (build_options.use_vulkan) zigferencer.ops_vulkan else void;

const gpu_selftest_common = @import("gpu_selftest_common.zig");
const rate_mod = @import("gpu_selftest_rate.zig");
const gpu_selftest_roof = @import("gpu_selftest_roof.zig");

// -- constants --------------------------------------------------------------

/// GDN head counts as `{ n_k, n_v }`: the 2B config, the decoupled 9B config, then the 27B config
/// with ratio 3.
const gdn_decode_heads = [_][2]u32{ .{ 16, 16 }, .{ 16, 32 }, .{ 16, 48 } };

/// The value heads a key head of the 27B config, whose runner writes the grouped order.
const grouped_v_per_k: u32 = 3;

/// GDN chunk cases as `{ n_k, n_v, n_tokens }`.
const gdn_chunk_cases = [_][3]u32{ .{ 16, 16, 7 }, .{ 16, 32, 7 }, .{ 16, 48, 7 } };

/// Chunked-parallel cases as `{ n_k, n_v, n_tokens }`. The token counts span the
/// sub-chunk size of 16. The runner records the 2B chunk at the widths 64 and 128,
/// and the width 100 leaves a tail of four tokens in the last sub-chunk.
const gdn_parallel_cases = [_][3]u32{
    .{ 16, 16, 7 },
    .{ 16, 32, 7 },
    .{ 16, 16, 33 },
    .{ 16, 32, 128 },
    .{ 16, 16, 64 },
    .{ 16, 16, 100 },
    .{ 16, 16, 128 },
    .{ 16, 48, 7 },
    .{ 16, 48, 128 },
};

const gdn_head_dim: u32 = 128;
const gdn_conv_kernel: u32 = 4;
const gdn_eps: f32 = 1e-6;

/// The GDN shape of Qwen4-35B-A3B: 16 key heads and 32 value heads of 128, the shape of the fused
/// sigmoid case of the kernel tests.
const qwen4_dims: gdn.Dims = .{
    .n_k_heads = 16,
    .n_v_heads = 32,
    .head_dim = gdn_head_dim,
    .conv_kernel = gdn_conv_kernel,
    .output_gate = .sigmoid,
};

/// The tokens of the run line: one prefill chunk of the fused runner.
const run_tokens: u32 = 128;

/// The token rows of the chain inputs: enough for the run line and for the longest chain.
const chain_rows: u32 = @max(run_tokens, rate_mod.chain_max);

const fused_bindings = kernels.GdnDecode.n_bindings_fused;

/// The GDN layers of Qwen4-35B-A3B: 10 groups of 3 GDN layers and 1 attention layer. A decode
/// token reads and writes the state of each, so the regions line reads that many state regions.
const qwen4_gdn_layers: u32 = 30;

/// The cap of the state and conv regions of the regions line on the device.
const regions_bytes_max: u64 = 256 * 1024 * 1024;

/// The production blobs of the GDN step: the three memory blobs, then the lanes blobs.
const isa_blobs = [_]IsaBlob{
    .{ .label = "gdn_decode", .form = .split_silu, .order = .tiled, .schedule = .memory },
    .{ .label = "gdn_decode_grouped", .form = .split_silu, .order = .grouped, .schedule = .memory },
    .{
        .label = "gdn_decode_fused_sigmoid",
        .form = .fused_sigmoid,
        .order = .tiled,
        .schedule = .memory,
    },
    .{
        .label = "gdn_decode_heads1",
        .form = .split_silu,
        .order = .tiled,
        .schedule = .{ .lanes = 1 },
    },
    .{
        .label = "gdn_decode_heads2",
        .form = .split_silu,
        .order = .tiled,
        .schedule = .{ .lanes = 2 },
    },
    .{
        .label = "gdn_decode_grouped_heads3",
        .form = .split_silu,
        .order = .grouped,
        .schedule = .{ .lanes = 3 },
    },
    .{
        .label = "gdn_decode_fused_sigmoid_heads2",
        .form = .fused_sigmoid,
        .order = .tiled,
        .schedule = .{ .lanes = 2 },
    },
};

/// The parts of the fused sigmoid lines that the GDN study reads, so that its lines run the same
/// inputs against the same reference.
pub const fused_parts = struct {
    pub const dims = qwen4_dims;
    pub const eps = gdn_eps;
    pub const rows = chain_rows;
    pub const run_rows = run_tokens;
    pub const bindings = fused_bindings;
    pub const Inputs = FusedInputs;
    pub const Outputs = GdnOutputs;
    pub const Chain = FusedChain;
    pub const inputs = fusedInputs;
    pub const cpuReference = fusedCpuReference;
    pub const relError = relErr;
    pub const gdn_layers = qwen4_gdn_layers;
    pub const regionCopies = fusedRegionCopies;
    pub const regionsText = fusedRegionsText;
};

// -- types ------------------------------------------------------------------

/// The flags of `gpu-selftest gdn`.
pub const Options = struct {
    repeat: u32,
    /// The dispatches of the chain line, 1 to `rate_mod.chain_max`. 0 runs the checks alone.
    chain: u32 = 0,
    /// Write the statistics and the ISA of each production blob here, in place of the checks.
    dump_isa: ?[]const u8 = null,
};

/// A production blob of `gdn_decode.comp` and its name.
const IsaBlob = struct {
    label: []const u8,
    form: kernels.GdnDecode.Form,
    order: kernels.GdnHeadOrder,
    schedule: kernels.GdnDecode.Schedule,
};

/// The random inputs of one GDN check. `n_tokens` is 1 for the decode step.
const GdnInputs = struct {
    n_k: u32,
    n_v: u32,
    n_tokens: u32,
    qkv: []f32,
    z: []f32,
    alpha: []f32,
    beta_in: []f32,
    conv_w: []f32,
    ssm_a: []f32,
    dt_bias: []f32,
    ssm_norm: []f32,
    state0: []f32,
    conv0: []f32,
};

/// What one GDN run produces: every readout row, the final state, and the final conv_state.
const GdnOutputs = struct { o: []f32, state: []f32, conv: []f32 };

/// The inputs of the fused sigmoid lines on the host, `chain_rows` token rows.
const FusedInputs = struct {
    qkv_gate: []f32,
    beta_alpha: []f32,
    conv_w: []f32,
    ssm_a: []f32,
    dt_bias: []f32,
    ssm_norm: []f32,
    state0: []f32,
    conv0: []f32,
};

/// A chain of the fused sigmoid blob: `dispatches` dispatches of `tokens` token rows each, a
/// barrier after each. Dispatch i reads the token rows from `i * tokens`, and the state and the
/// conv ring of region `i % regions`.
const FusedChain = struct {
    kernel: *const kernels.GdnDecode,
    set: vk.DescriptorSet,
    tokens: u32,
    dispatches: u32,
    regions: u32 = 1,

    pub fn recordChain(self: FusedChain, cb: vk.CommandBuffer) void {
        const d = qwen4_dims;
        std.debug.assert(self.regions >= 1 and self.regions <= qwen4_gdn_layers);
        for (0..self.dispatches) |i| {
            const region: u32 = @intCast(i % self.regions);
            self.kernel.recordRun(
                cb,
                self.set,
                @intCast(d.n_k_heads),
                @intCast(d.n_v_heads),
                @intCast(d.head_dim),
                @intCast(d.conv_kernel),
                gdn_eps,
                self.tokens,
                @as(u32, @intCast(i)) * self.tokens,
                region * @as(u32, @intCast(d.stateLen())),
                region * @as(u32, @intCast(d.convStateLen())),
            );
            rate_mod.barrierShader(self.kernel.ctx, cb);
        }
    }
};

/// The device buffers of the fused sigmoid lines, in binding order.
const FusedBuffers = struct {
    bufs: [fused_bindings]kernels.DeviceBuffer,

    const state_at = 6;
    const conv_at = 7;
    const out_at = 8;

    fn deinit(self: *FusedBuffers) void {
        for (&self.bufs) |*b| {
            b.deinit();
        }
    }
};

/// The `split_silu` kernel that a Qwen3.5 runner binds for a shape, and its head order.
const BoundKernel = struct {
    kernel: kernels.GdnDecode,
    order: kernels.GdnHeadOrder,

    fn init(ctxp: *const vulkan_ctx.Context, n_k: u32, n_v: u32) !BoundKernel {
        std.debug.assert(n_k >= 1 and n_v % n_k == 0);
        const v_per_k = n_v / n_k;
        const order: kernels.GdnHeadOrder = if (v_per_k == grouped_v_per_k) .grouped else .tiled;
        const heads: kernels.GdnDecode.Heads = .{
            .v_per_k = v_per_k,
            .conv_taps = gdn_conv_kernel,
        };
        return .{ .kernel = try .initWith(ctxp, order, heads), .order = order };
    }

    /// `gdnCpuReference`, with each readout row in the order of the kernel.
    fn cpuReference(self: *const BoundKernel, a: Allocator, in: GdnInputs) !GdnOutputs {
        const out = try gdnCpuReference(a, in);
        if (self.order == .tiled) return out;

        const regroup: hadamard.HeadRegroup = .{
            .head_dim = gdn_head_dim,
            .key_heads = in.n_k,
            .repeat = in.n_v / in.n_k,
        };
        const width = regroup.width();
        const tiled = try a.dupe(f32, out.o);
        for (0..in.n_tokens) |t| {
            const at = t * width;
            hadamard.regroupHeads(tiled[at..][0..width], out.o[at..][0..width], regroup);
        }
        return out;
    }
};

// -- api --------------------------------------------------------------------

/// Check the GDN GPU kernels against the CPU `gdn.step`: the decode step, the
/// sequential chunk path, and the chunked-parallel prefill, on one Context.
pub fn gdnCheck(ctx: context.Context, opts: Options) !void {
    const args = zigferencer.cli.args;
    if (opts.chain > rate_mod.chain_max) {
        return args.fail(ctx.io, "--chain must be 0..{d}", .{rate_mod.chain_max});
    }
    if (opts.chain >= 1 and (opts.repeat < 1 or opts.repeat > rate_mod.repeat_max)) {
        return args.fail(ctx.io, "--repeat must be 1..{d}", .{rate_mod.repeat_max});
    }

    var options = ctx.vk_options;
    if (opts.dump_isa != null) {
        options.pipeline_stats = true;
    }
    var ctxp = try ctx.arena.create(vulkan_ctx.Context);
    ctxp.* = try vulkan_ctx.Context.init(ctx.arena, options);
    defer ctxp.deinit();

    if (opts.dump_isa) |dir_path| return dumpBlobs(ctx, ctxp, dir_path);

    var kp = try kernels.GdnChunkParallel.init(ctxp);
    defer kp.deinit();

    var all_ok = true;
    for (gdn_decode_heads) |h| {
        if (!try gdnCheckDims(ctx, ctxp, h[0], h[1])) {
            all_ok = false;
        }
    }

    // One dispatch loops T tokens, so the compare shows that `recordChunk` carries
    // the state and the conv_state.
    for (gdn_chunk_cases) |c| {
        if (!try gdnChunkCheckDims(ctx, ctxp, c[0], c[1], c[2])) {
            all_ok = false;
        }
    }

    for (gdn_parallel_cases) |c| {
        if (!try gdnChunkParallelCheckDims(ctx, &kp, c[0], c[1], c[2])) {
            all_ok = false;
        }
    }

    if (opts.chain >= 1) {
        if (!try fusedChainLines(ctx, ctxp, opts)) {
            all_ok = false;
        }
    }

    if (!all_ok) return error.BitCheckFailed;
}

// -- helpers ----------------------------------------------------------------

/// Write the statistics and the driver ISA of each production blob to `dir_path` as
/// `gdn-<blob>.txt`. It runs no dispatch.
fn dumpBlobs(ctx: context.Context, ctxp: *const vulkan_ctx.Context, dir_path: []const u8) !void {
    const w = &ctx.stdout.interface;
    const io = ctx.io;
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const flags = kernels.pipeline_stats.captureFlags(ctxp, true);
    for (isa_blobs) |blob| {
        const bindings: u32 = switch (blob.form) {
            .split_silu => kernels.GdnDecode.n_bindings,
            .fused_sigmoid => kernels.GdnDecode.n_bindings_fused,
        };
        const pipeline = try kernels.Pipeline.initFlags(
            ctxp,
            kernels.GdnDecode.blobSpv(blob.form, blob.order, blob.schedule).?,
            bindings,
            @sizeOf(kernels.GdnDecode.Push),
            flags,
        );
        defer pipeline.deinit(ctxp);
        const handle = pipeline.handle;
        try gpu_selftest_roof.dumpKernel(ctx, ctxp, dir, dir_path, "gdn", blob.label, handle);
    }
    try w.print("gdn isa blobs={d} dir={s} stats={s}\n", .{
        isa_blobs.len,
        dir_path,
        if (ctxp.pipeline_stats) "driver" else "none (the driver has no executable properties)",
    });
    try w.flush();
}

/// The chain line and the run line of the fused sigmoid blob, then their RESULT line. Returns
/// whether both lines pass.
fn fusedChainLines(ctx: context.Context, ctxp: *const vulkan_ctx.Context, opts: Options) !bool {
    std.debug.assert(opts.chain >= 1 and opts.chain <= rate_mod.chain_max);
    const w = &ctx.stdout.interface;
    const rate = try ctx.arena.create(rate_mod.Rate);
    rate.* = try rate_mod.Rate.init(ctxp);
    defer rate.deinit();

    const heads: kernels.GdnDecode.Heads = .{
        .v_per_k = qwen4_dims.n_v_heads / qwen4_dims.n_k_heads,
        .conv_taps = qwen4_dims.conv_kernel,
    };
    var kernel = try kernels.GdnDecode.initForm(ctxp, .fused_sigmoid, heads);
    defer kernel.deinit();

    const in = try fusedInputs(ctx.arena, 0x6D_C4A1);
    var b: FusedBuffers = .{ .bufs = @splat(.{ .ctx = ctxp }) };
    defer b.deinit();
    const vd = qwen4_dims.valueDim();
    const regions = @min(opts.chain, qwen4_gdn_layers);
    const states = try fusedRegionCopies(ctx.arena, in.state0, regions);
    const convs = try fusedRegionCopies(ctx.arena, in.conv0, regions);
    std.debug.assert((states.len + convs.len) * @sizeOf(f32) <= regions_bytes_max);
    const host = [fused_bindings][]const f32{
        in.qkv_gate, in.beta_alpha, in.conv_w, in.ssm_a, in.dt_bias,
        in.ssm_norm, states,        convs,     &.{},
    };
    var infos: [fused_bindings]vk.DescriptorBufferInfo = undefined;
    for (&b.bufs, host, &infos, 0..) |*buf, src, *info, i| {
        const len = if (i == FusedBuffers.out_at) chain_rows * vd else src.len;
        try buf.ensure(@as(u64, len) * @sizeOf(f32));
        if (src.len >= 1) {
            try rate.upload(buf, @ptrCast(src));
        }
        info.* = .{ .buffer = buf.buffer, .offset = 0, .range = buf.capacity };
    }
    kernels.updateStorageBindings(ctxp, kernel.oneshot.desc_set, &infos);

    try w.print("gdn chain seed=0x6DC4A1 repeat={d} chain={d} schedule={s} v_per_k={d}\n", .{
        opts.repeat,
        opts.chain,
        @tagName(kernel.schedule),
        lanesOf(kernel.schedule),
    });
    var bad: u32 = 0;
    const set = kernel.oneshot.desc_set;
    const forms = [_]FusedChain{
        .{ .kernel = &kernel, .set = set, .tokens = 1, .dispatches = opts.chain },
        .{ .kernel = &kernel, .set = set, .tokens = run_tokens, .dispatches = 1 },
        .{
            .kernel = &kernel,
            .set = set,
            .tokens = 1,
            .dispatches = opts.chain,
            .regions = regions,
        },
    };
    const lines = if (regions > 1) forms[0..] else forms[0..2];
    for (lines) |chain| {
        bad += @intFromBool(!try fusedLine(ctx, rate, &b, in, chain, opts.repeat));
    }

    try w.print("gdn chain RESULT: {s} (lines that fail the check: {d})\n", .{
        if (bad == 0) "PASS" else "FAIL",
        bad,
    });
    try w.flush();
    return bad == 0;
}

/// One line of the fused sigmoid blob: the time of one dispatch of `chain`, then one more run
/// from the first state against `gdn.step` over the same token rows.
fn fusedLine(
    ctx: context.Context,
    rate: *rate_mod.Rate,
    b: *const FusedBuffers,
    in: FusedInputs,
    chain: FusedChain,
    repeat: u32,
) !bool {
    const w = &ctx.stdout.interface;
    const d = qwen4_dims;
    const tokens = chain.tokens * chain.dispatches;
    std.debug.assert(tokens >= 1 and tokens <= chain_rows);
    const spread = try rate.timeChain(chain, chain.dispatches, repeat);

    // The timed runs moved the state, so the check starts again from the first state.
    const states = try fusedRegionCopies(ctx.arena, in.state0, chain.regions);
    const convs = try fusedRegionCopies(ctx.arena, in.conv0, chain.regions);
    try rate.upload(&b.bufs[FusedBuffers.state_at], @ptrCast(states));
    try rate.upload(&b.bufs[FusedBuffers.conv_at], @ptrCast(convs));
    const o_len = tokens * d.valueDim();
    const o_words = try rate.checkChain(chain, &b.bufs[FusedBuffers.out_at], o_len);
    const o = try ctx.arena.dupe(f32, @ptrCast(o_words));
    const st_words = try rate.read(&b.bufs[FusedBuffers.state_at], states.len);
    const st = try ctx.arena.dupe(f32, @ptrCast(st_words));
    const cv_words = try rate.read(&b.bufs[FusedBuffers.conv_at], convs.len);
    const cv = try ctx.arena.dupe(f32, @ptrCast(cv_words));

    const want = try fusedCpuReference(ctx.arena, in, tokens, chain.regions);
    const err = @max(relErr(o, want.o), relErr(st, want.state));
    const conv_diffs = rate_mod.bitDiff(@ptrCast(want.conv), @ptrCast(cv)).count;
    const ok = err <= kernels.GdnDecode.requires.tolerance.relative and conv_diffs == 0;
    const prefix = if (chain.dispatches == 1) "us" else "chain_us";
    const one = if (chain.dispatches == 1) "run" else "chain";
    const name = if (chain.regions > 1) "regions" else one;
    var text_buf: [64]u8 = undefined;
    try w.print(
        "gdn {s} form=fused_sigmoid n_k={d} n_v={d} head_dim={d} tokens={d} dispatches={d} " ++
            "{s}{s}_min={d:.2} {s}_med={d:.2} {s}_max={d:.2} rel_max_vs_cpu={e:.2} " ++
            "conv_bits_vs_cpu={d} check={s}\n",
        .{
            name,
            d.n_k_heads,
            d.n_v_heads,
            d.head_dim,
            chain.tokens,
            chain.dispatches,
            try fusedRegionsText(&text_buf, chain.regions),
            prefix,
            spread.min_ns / 1000.0,
            prefix,
            spread.median_ns / 1000.0,
            prefix,
            spread.max_ns / 1000.0,
            err,
            conv_diffs,
            if (ok) "ok" else "BAD",
        },
    );
    try w.flush();
    return ok;
}

/// Random inputs of the fused sigmoid lines, with the ranges of the fused sigmoid kernel test.
fn fusedInputs(a: Allocator, seed: u64) !FusedInputs {
    const d = qwen4_dims;
    const rows: usize = chain_rows;
    const in: FusedInputs = .{
        .qkv_gate = try a.alloc(f32, rows * (d.convDim() + d.valueDim())),
        .beta_alpha = try a.alloc(f32, rows * 2 * d.n_v_heads),
        .conv_w = try a.alloc(f32, d.conv_kernel * d.convDim()),
        .ssm_a = try a.alloc(f32, d.n_v_heads),
        .dt_bias = try a.alloc(f32, d.n_v_heads),
        .ssm_norm = try a.alloc(f32, d.head_dim),
        .state0 = try a.alloc(f32, d.stateLen()),
        .conv0 = try a.alloc(f32, d.convStateLen()),
    };
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    gpu_selftest_common.fillN(r, in.qkv_gate, 1.0);
    gpu_selftest_common.fillN(r, in.beta_alpha, 1.0);
    gpu_selftest_common.fillN(r, in.conv_w, 0.25);
    gpu_selftest_common.fillN(r, in.dt_bias, 1.0);
    gpu_selftest_common.fillN(r, in.ssm_norm, 1.0);
    gpu_selftest_common.fillN(r, in.state0, 1.0);
    gpu_selftest_common.fillN(r, in.conv0, 1.0);
    for (in.ssm_a) |*v| {
        v.* = -(r.float(f32) + 0.5);
    }
    return in;
}

/// The first `tokens` token rows of `in` through `gdn.step` with the sigmoid gate. Token t steps
/// the state and the conv ring of region `t % regions`, and each region starts from the inputs.
fn fusedCpuReference(a: Allocator, in: FusedInputs, tokens: u32, regions: u32) !GdnOutputs {
    const d = qwen4_dims;
    const cd = d.convDim();
    const vd = d.valueDim();
    const nv = d.n_v_heads;
    const out: GdnOutputs = .{
        .o = try a.alloc(f32, @as(usize, tokens) * vd),
        .state = try fusedRegionCopies(a, in.state0, regions),
        .conv = try fusedRegionCopies(a, in.conv0, regions),
    };
    const row = try a.alloc(f32, cd + vd);
    for (0..tokens) |t| {
        const region = t % regions;
        @memcpy(row, in.qkv_gate[t * (cd + vd) ..][0 .. cd + vd]);
        const qg = gdn.splitQkvGate(d, row);
        const ba = gdn.splitBetaAlpha(d, in.beta_alpha[t * 2 * nv ..][0 .. 2 * nv]);
        gdn.step(
            d,
            qg.qkv,
            qg.z,
            ba.a,
            ba.b,
            in.conv_w,
            in.ssm_a,
            in.dt_bias,
            in.ssm_norm,
            gdn_eps,
            out.state[region * d.stateLen() ..][0..d.stateLen()],
            out.conv[region * d.convStateLen() ..][0..d.convStateLen()],
            out.o[t * vd ..][0..vd],
        );
    }
    return out;
}

/// `regions` copies of `one`, back to back: the first state of each region.
fn fusedRegionCopies(a: Allocator, one: []const f32, regions: u32) ![]f32 {
    std.debug.assert(regions >= 1 and regions <= qwen4_gdn_layers);
    std.debug.assert(one.len * regions * @sizeOf(f32) <= regions_bytes_max);
    const all = try a.alloc(f32, one.len * regions);
    for (0..regions) |i| {
        @memcpy(all[i * one.len ..][0..one.len], one);
    }
    return all;
}

/// The fields of a line over more than one region: the regions and the MiB of their state and
/// conv rings. A line of one region prints no field.
fn fusedRegionsText(buf: *[64]u8, regions: u32) ![]const u8 {
    if (regions == 1) return "";
    const words = regions * (qwen4_dims.stateLen() + qwen4_dims.convStateLen());
    const mib = @as(f64, @floatFromInt(words * @sizeOf(f32))) / (1024.0 * 1024.0);
    return std.fmt.bufPrint(buf, "regions={d} state_MiB={d:.2} ", .{ regions, mib });
}

/// The largest error over the largest value of `want`.
fn lanesOf(schedule: kernels.GdnDecode.Schedule) u32 {
    return switch (schedule) {
        .memory => 0,
        .lanes => |v_per_k| v_per_k,
    };
}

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

/// Check the chunked-parallel prefill (a conv, a scan, and a norm dispatch) against
/// T CPU `gdn.step` calls that carry the same state and conv_state. This is the
/// parallel counterpart of `gdnChunkCheckDims`.
fn gdnChunkParallelCheckDims(
    ctx: context.Context,
    kp: *kernels.GdnChunkParallel,
    n_k: u32,
    n_v: u32,
    n_tokens: u32,
) !bool {
    // Alpha of +/-3 gives decay near 1e-4, so the product over a sub-chunk underflows. The
    // log-space scan must stay accurate, and the sequential CPU step stays safe.
    const seed = 0x9A5EED + @as(u64, n_v) * 31 + n_tokens;
    const in = try gdnInputs(ctx.arena, n_k, n_v, n_tokens, seed, 3.0);
    const cpu = try gdnCpuReference(ctx.arena, in);
    const gpu = try gdnOutputsFor(ctx.arena, in);

    // Run the GPU kernel and compare.
    try kp.runChunkParallel(
        n_tokens,
        n_k,
        n_v,
        gdn_head_dim,
        gdn_conv_kernel,
        in.qkv,
        in.z,
        in.alpha,
        in.beta_in,
        in.conv_w,
        in.ssm_a,
        in.dt_bias,
        in.ssm_norm,
        gdn_eps,
        gpu.state,
        gpu.conv,
        gpu.o,
    );

    const w = &ctx.stdout.interface;
    try w.print(
        "GDN chunk-PARALLEL GPU vs CPU (n_k={d}, n_v={d}, T={d}):\n",
        .{ n_k, n_v, n_tokens },
    );
    return gdnCompare(w, cpu, gpu, 1e-4, 2e-3);
}

/// Check the sequential chunk path against T CPU `gdn.step` calls that carry the
/// same state and conv_state. The GPU `runChunk` is one dispatch with an internal
/// token loop. This is the prefill counterpart of `gdnCheckDims`.
fn gdnChunkCheckDims(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    n_k: u32,
    n_v: u32,
    n_tokens: u32,
) !bool {
    var bound = try BoundKernel.init(ctxp, n_k, n_v);
    defer bound.kernel.deinit();
    const k = &bound.kernel;
    const in = try gdnInputs(ctx.arena, n_k, n_v, n_tokens, 0x5EED + n_v, 0.5);
    const cpu = try bound.cpuReference(ctx.arena, in);
    const gpu = try gdnOutputsFor(ctx.arena, in);
    try k.runChunk(
        n_tokens,
        n_k,
        n_v,
        gdn_head_dim,
        gdn_conv_kernel,
        in.qkv,
        in.z,
        in.alpha,
        in.beta_in,
        in.conv_w,
        in.ssm_a,
        in.dt_bias,
        in.ssm_norm,
        gdn_eps,
        gpu.state,
        gpu.conv,
        gpu.o,
    );

    const w = &ctx.stdout.interface;
    try w.print("GDN chunk GPU vs CPU (n_k={d}, n_v={d}, T={d}, order={s}, schedule={s}):\n", .{
        n_k,
        n_v,
        n_tokens,
        @tagName(bound.order),
        @tagName(k.schedule),
    });
    return gdnCompare(w, cpu, gpu, 1e-5, 1e-3);
}

fn gdnCheckDims(ctx: context.Context, ctxp: *const vulkan_ctx.Context, n_k: u32, n_v: u32) !bool {
    var bound = try BoundKernel.init(ctxp, n_k, n_v);
    defer bound.kernel.deinit();
    const k = &bound.kernel;
    const in = try gdnInputs(ctx.arena, n_k, n_v, 1, 0xC0FFEE + n_v, 0.5);
    const cpu = try bound.cpuReference(ctx.arena, in);
    const gpu = try gdnOutputsFor(ctx.arena, in);
    try k.run(
        n_k,
        n_v,
        gdn_head_dim,
        gdn_conv_kernel,
        in.qkv,
        in.z,
        in.alpha,
        in.beta_in,
        in.conv_w,
        in.ssm_a,
        in.dt_bias,
        in.ssm_norm,
        gdn_eps,
        gpu.state,
        gpu.conv,
        gpu.o,
    );

    const w = &ctx.stdout.interface;
    try w.print("GDN GPU vs CPU (n_k={d}, n_v={d}, head_dim={d}, order={s}, schedule={s}):\n", .{
        n_k,
        n_v,
        gdn_head_dim,
        @tagName(bound.order),
        @tagName(k.schedule),
    });
    return gdnCompare(w, cpu, gpu, 1e-5, 1e-3);
}

/// Random inputs for `n_tokens` GDN tokens. `alpha_scale` sets the range of the decay input.
fn gdnInputs(
    a: Allocator,
    n_k: u32,
    n_v: u32,
    n_tokens: u32,
    seed: u64,
    alpha_scale: f32,
) !GdnInputs {
    // Allocate every buffer.
    const T: usize = n_tokens;
    const key_dim: usize = @as(usize, n_k) * gdn_head_dim;
    const value_dim: usize = @as(usize, n_v) * gdn_head_dim;
    const conv_dim: usize = 2 * key_dim + value_dim;

    const in: GdnInputs = .{
        .n_k = n_k,
        .n_v = n_v,
        .n_tokens = n_tokens,
        .qkv = try a.alloc(f32, T * conv_dim),
        .z = try a.alloc(f32, T * value_dim),
        .alpha = try a.alloc(f32, T * n_v),
        .beta_in = try a.alloc(f32, T * n_v),
        .conv_w = try a.alloc(f32, @as(usize, gdn_conv_kernel) * conv_dim),
        .ssm_a = try a.alloc(f32, n_v),
        .dt_bias = try a.alloc(f32, n_v),
        .ssm_norm = try a.alloc(f32, gdn_head_dim),
        .state0 = try a.alloc(f32, value_dim * gdn_head_dim),
        .conv0 = try a.alloc(f32, @as(usize, gdn_conv_kernel - 1) * conv_dim),
    };

    // Fill the buffers with seeded values.
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    gpu_selftest_common.fillN(r, in.qkv, 1.0);
    gpu_selftest_common.fillN(r, in.z, 1.0);
    gpu_selftest_common.fillN(r, in.alpha, alpha_scale);
    gpu_selftest_common.fillN(r, in.beta_in, 1.0);
    gpu_selftest_common.fillN(r, in.conv_w, 0.5);
    gpu_selftest_common.fillN(r, in.dt_bias, 0.3);
    gpu_selftest_common.fillN(r, in.ssm_norm, 0.2);
    for (in.ssm_norm) |*v| {
        v.* += 1.0;
    }

    gpu_selftest_common.fillN(r, in.state0, 0.1);
    gpu_selftest_common.fillN(r, in.conv0, 0.3);
    for (in.ssm_a) |*v| {
        v.* = -@exp((r.float(f32) - 0.5) * 2.0); // -exp(A_log)
    }

    return in;
}

/// Output buffers that start from the same state and conv_state as the inputs.
fn gdnOutputsFor(a: Allocator, in: GdnInputs) !GdnOutputs {
    const value_dim: usize = @as(usize, in.n_v) * gdn_head_dim;
    return .{
        .o = try a.alloc(f32, @as(usize, in.n_tokens) * value_dim),
        .state = try a.dupe(f32, in.state0),
        .conv = try a.dupe(f32, in.conv0),
    };
}

/// Run the tokens through `gdn.step` one at a time.
fn gdnCpuReference(a: Allocator, in: GdnInputs) !GdnOutputs {
    const key_dim: usize = @as(usize, in.n_k) * gdn_head_dim;
    const value_dim: usize = @as(usize, in.n_v) * gdn_head_dim;
    const conv_dim: usize = 2 * key_dim + value_dim;
    const n_v: usize = in.n_v;
    const out = try gdnOutputsFor(a, in);
    const dims: gdn.Dims = .{
        .n_k_heads = in.n_k,
        .n_v_heads = in.n_v,
        .head_dim = gdn_head_dim,
        .conv_kernel = gdn_conv_kernel,
    };

    for (0..in.n_tokens) |ti| {
        // `gdn.step` mutates its qkv row, so every token gets a copy.
        const qkv_t = try a.dupe(f32, in.qkv[ti * conv_dim ..][0..conv_dim]);
        gdn.step(
            dims,
            qkv_t,
            in.z[ti * value_dim ..][0..value_dim],
            in.alpha[ti * n_v ..][0..n_v],
            in.beta_in[ti * n_v ..][0..n_v],
            in.conv_w,
            in.ssm_a,
            in.dt_bias,
            in.ssm_norm,
            gdn_eps,
            out.state,
            out.conv,
            out.o[ti * value_dim ..][0..value_dim],
        );
    }

    return out;
}

/// Print the three diffs and the verdict of one GDN check, and return whether it passed.
fn gdnCompare(w: *std.Io.Writer, cpu: GdnOutputs, gpu: GdnOutputs, atol: f32, rtol: f32) !bool {
    try gpu_selftest_common.printDiff(w, "o_out     ", cpu.o, gpu.o);
    try gpu_selftest_common.printDiff(w, "state     ", cpu.state, gpu.state);
    try gpu_selftest_common.printDiff(w, "conv_state", cpu.conv, gpu.conv);

    const fails = gpu_selftest_common.countFail(cpu.o, gpu.o, atol, rtol) +
        gpu_selftest_common.countFail(cpu.state, gpu.state, atol, rtol) +
        gpu_selftest_common.countFail(cpu.conv, gpu.conv, atol, rtol);
    const ok = fails == 0;
    try w.print("  fails={d}  RESULT: {s}\n\n", .{ fails, if (ok) "PASS" else "FAIL" });
    try w.flush();
    return ok;
}
