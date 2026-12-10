//! The study `g1` of `gpu-selftest gdn`: the forms of the GDN step of Qwen4 against the
//! production blob, at the shape and on the inputs of the fused sigmoid lines.
//!
//! Forms. `prod` is `gdn_decode_fused_sigmoid`, the pinned memory form. `prod_precise` is the
//! study copy of the memory form with every float operation pinned. `hold` and `hold_precise`
//! keep the state words of one value head in registers. `lanes_precise` gives each value head
//! its own lanes and keeps its state in registers for the whole run. `halves_precise` and
//! `quarters_precise` split each state column of the lanes form over 2 and 4 lanes.
//! `landed_lanes_precise` is the production lanes blob of this shape,
//! `gdn_decode_fused_sigmoid_heads2`.
//!
//! Lines. Each form has a chain line (N dispatches of one token in one submit) and a run line
//! (one dispatch of a prefill chunk of one slot). Each line then runs its dispatches once more
//! from the first state, and it compares the readout, the state, and the conv ring with
//! `gdn.step` and, word for word, with the lines of `prod` and `prod_precise`.
//!
//! Check. Every form must stay inside the tolerance of `GdnDecode` against `gdn.step`, with the
//! conv ring bit for bit. A pinned form must give the bits of `prod_precise`, because it runs
//! the same operations in the same order. `prod_precise` against `prod` is only a reported
//! value: a driver that fuses a pair of `prod` changes it.

const std = @import("std");
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

const context = zigferencer.cli.context;
// These imports resolve to `void` on a CPU build, so the file still compiles there.
const vk = if (build_options.use_vulkan) @import("vulkan") else void;
const vulkan_ctx = if (build_options.use_vulkan) zigferencer.vulkan_ctx else void;
const kernels = if (build_options.use_vulkan) zigferencer.ops_vulkan else void;

const gpu_selftest_gdn = @import("gpu_selftest_gdn.zig");
const gpu_selftest_roof = @import("gpu_selftest_roof.zig");
const rate_mod = @import("gpu_selftest_rate.zig");

const assert = std.debug.assert;
const parts = gpu_selftest_gdn.fused_parts;

// -- constants --------------------------------------------------------------

/// The one study of this file.
pub const study_name = "g1";

/// The seed of the inputs of the fused sigmoid lines, so both line sets read the same inputs.
const input_seed: u64 = 0x6D_C4A1;

/// The lane groups of `study_gdn_precise_lanes`: its `V_PER_K` in `build.zig`.
const lanes_v_per_k: u32 = 2;

/// The forms in the order of `kernels.study_gdn_spvs`, after `prod`, and the lane groups of 128
/// lanes of each: `V_PER_K` times `PARTS` in `build.zig`.
const study_labels = [_][]const u8{
    "prod_precise",
    "hold",
    "hold_precise",
    "lanes_precise",
    "halves_precise",
    "quarters_precise",
};
const study_groups = [study_labels.len]u32{
    1,
    1,
    1,
    lanes_v_per_k,
    2 * lanes_v_per_k,
    4 * lanes_v_per_k,
};

/// The lanes blob that `GdnDecode` binds for the Qwen4 shape, timed beside the study forms.
const landed_label = "landed_lanes_precise";

const form_count = 2 + study_labels.len;
const prod_at = 0;
const prod_precise_at = 1;

// -- types ------------------------------------------------------------------

/// The flags of `gpu-selftest gdn --study g1`.
pub const Options = struct {
    study: []const u8,
    repeat: u32,
    chain: u32,
    /// Write the ISA of each form to this directory, and run no dispatch.
    dump_isa: ?[]const u8 = null,
};

const Push = kernels.GdnDecode.Push;

/// One form: its label, its SPIR-V, the lane groups of its workgroup, and whether it is pinned.
const Form = struct {
    label: []const u8,
    spv: []align(@alignOf(u32)) const u8,
    groups: u32,
    pinned: bool,
};

/// The launch of one form, from the shape and the lane groups.
const Grid = struct {
    x: u32,
    local: u32,

    fn of(ctxp: *const vulkan_ctx.Context, groups: u32) error{GridOverLimit}!Grid {
        const d = parts.dims;
        assert(groups >= 1);
        assert(groups == 1 or groups % (d.n_v_heads / d.n_k_heads) == 0);
        const grid: Grid = .{ .x = @intCast(d.n_k_heads), .local = @intCast(d.head_dim * groups) };
        const lim = ctxp.physical_device_props.limits;
        if (grid.local > lim.max_compute_work_group_invocations) return error.GridOverLimit;
        if (grid.local > lim.max_compute_work_group_size[0]) return error.GridOverLimit;
        if (grid.x > ctxp.max_workgroup_count[0]) return error.GridOverLimit;
        return grid;
    }
};

/// The pipeline and the descriptor set of one form.
const StudyKernel = struct {
    ctx: *const vulkan_ctx.Context,
    pipeline: kernels.Pipeline,
    oneshot: kernels.OneShot,
    grid: Grid,

    fn init(ctxp: *const vulkan_ctx.Context, form: Form) !StudyKernel {
        const grid = try Grid.of(ctxp, form.groups);
        const pipeline = try kernels.Pipeline.init(ctxp, form.spv, parts.bindings, @sizeOf(Push));
        errdefer pipeline.deinit(ctxp);
        const oneshot = try kernels.OneShot.init(ctxp, pipeline.set_layout, parts.bindings);
        return .{ .ctx = ctxp, .pipeline = pipeline, .oneshot = oneshot, .grid = grid };
    }

    fn deinit(self: *StudyKernel) void {
        self.oneshot.deinit(self.ctx);
        self.pipeline.deinit(self.ctx);
    }

    fn record(
        self: *const StudyKernel,
        cb: vk.CommandBuffer,
        tokens: u32,
        row0: u32,
        region: u32,
    ) void {
        const d = parts.dims;
        assert(tokens >= 1);
        assert(row0 + tokens <= parts.rows);
        assert(region < parts.gdn_layers);
        const vkd = self.ctx.vkd;
        vkd.cmdBindPipeline(cb, .compute, self.pipeline.handle);
        const sets = [_]vk.DescriptorSet{self.oneshot.desc_set};
        vkd.cmdBindDescriptorSets(cb, .compute, self.pipeline.pipeline_layout, 0, &sets, null);
        const push: Push = .{
            .d = @intCast(d.head_dim),
            .k = @intCast(d.conv_kernel),
            .n_k = @intCast(d.n_k_heads),
            .n_v = @intCast(d.n_v_heads),
            .eps = parts.eps,
            .n_tokens = tokens,
            .row0 = row0,
            .state_off = region * @as(u32, @intCast(d.stateLen())),
            .conv_off = region * @as(u32, @intCast(d.convStateLen())),
        };
        const layout = self.pipeline.pipeline_layout;
        const stages: vk.ShaderStageFlags = .{ .compute_bit = true };
        vkd.cmdPushConstants(cb, layout, stages, 0, @sizeOf(Push), @ptrCast(&push));
        vkd.cmdDispatch(cb, self.grid.x, 1, 1);
    }
};

/// A chain of one form: `dispatches` dispatches of `tokens` token rows each, a barrier after each.
/// Dispatch i reads the token rows from `i * tokens`, so the chain is one slot in decode order.
/// It steps the state and the conv ring of region `i % regions`.
const StudyChain = struct {
    kernel: *const StudyKernel,
    tokens: u32,
    dispatches: u32,
    regions: u32,

    pub fn recordChain(self: StudyChain, cb: vk.CommandBuffer) void {
        for (0..self.dispatches) |i| {
            const row0 = @as(u32, @intCast(i)) * self.tokens;
            self.kernel.record(cb, self.tokens, row0, @intCast(i % self.regions));
            rate_mod.barrierShader(self.kernel.ctx, cb);
        }
    }
};

/// The device buffers of the lines, in binding order.
const Buffers = struct {
    bufs: [parts.bindings]kernels.DeviceBuffer,

    const state_at = 6;
    const conv_at = 7;
    const out_at = 8;

    fn deinit(self: *Buffers) void {
        for (&self.bufs) |*b| {
            b.deinit();
        }
    }
};

/// The time and the outputs of one form on one line.
const Result = struct {
    spread: rate_mod.Spread,
    out: parts.Outputs,
};

/// One line kind: the chain of one token, the run of a prefill chunk, or the chain over the
/// state regions of the GDN layers.
const LineKind = struct {
    name: []const u8,
    tokens: u32,
    dispatches: u32,
    regions: u32 = 1,
};

// -- api --------------------------------------------------------------------

/// Run the study lines of `opts.study`, or write the ISA of its forms with `opts.dump_isa`.
pub fn studyCheck(ctx: context.Context, opts: Options) !void {
    const args = zigferencer.cli.args;
    if (!std.mem.eql(u8, opts.study, study_name)) {
        return args.fail(ctx.io, "unknown gdn study '{s}' (expected {s})", .{
            opts.study,
            study_name,
        });
    }
    if (opts.dump_isa == null) {
        if (opts.chain < 1 or opts.chain > rate_mod.chain_max) {
            return args.fail(ctx.io, "--study g1 needs --chain 1..{d}", .{rate_mod.chain_max});
        }
        if (opts.repeat < 1 or opts.repeat > rate_mod.repeat_max) {
            return args.fail(ctx.io, "--repeat must be 1..{d}", .{rate_mod.repeat_max});
        }
    }

    var options = ctx.vk_options;
    if (opts.dump_isa != null) {
        options.pipeline_stats = true;
    }
    const ctxp = try ctx.arena.create(vulkan_ctx.Context);
    ctxp.* = try vulkan_ctx.Context.init(ctx.arena, options);
    defer ctxp.deinit();

    _ = try gpu_selftest_roof.printDevice(ctx, ctxp);
    const forms = formList();
    if (opts.dump_isa) |dir_path| return dumpForms(ctx, ctxp, &forms, dir_path);

    const bad = try runLines(ctx, ctxp, &forms, opts);
    const w = &ctx.stdout.interface;
    try w.print("gdn study={s} RESULT: {s} (lines that fail the check: {d})\n", .{
        study_name,
        if (bad == 0) "PASS" else "FAIL",
        bad,
    });
    try w.flush();
    if (bad != 0) return error.BitCheckFailed;
}

// -- helpers ----------------------------------------------------------------

fn formList() [form_count]Form {
    comptime assert(kernels.study_gdn_spvs.len == study_labels.len);
    var forms: [form_count]Form = undefined;
    forms[prod_at] = .{
        .label = "prod",
        .spv = &kernels.spirv_gated.gdn_decode_fused_sigmoid_spv,
        .groups = 1,
        .pinned = false,
    };
    for (study_labels, study_groups, kernels.study_gdn_spvs, 1..) |label, groups, spv, i| {
        forms[i] = .{
            .label = label,
            .spv = spv,
            .groups = groups,
            .pinned = std.mem.endsWith(u8, label, "_precise"),
        };
    }
    forms[form_count - 1] = .{
        .label = landed_label,
        .spv = &kernels.spirv_gated.gdn_decode_fused_sigmoid_heads2_spv,
        .groups = lanes_v_per_k,
        .pinned = true,
    };
    assert(std.mem.eql(u8, forms[prod_precise_at].label, "prod_precise"));
    return forms;
}

/// The chain lines and the run lines of every form. Returns the count of the bad lines.
fn runLines(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    forms: *const [form_count]Form,
    opts: Options,
) !u32 {
    const w = &ctx.stdout.interface;
    const d = parts.dims;
    comptime assert(parts.dims.n_v_heads / parts.dims.n_k_heads == lanes_v_per_k);
    const rate = try ctx.arena.create(rate_mod.Rate);
    rate.* = try rate_mod.Rate.init(ctxp);
    defer rate.deinit();

    var study_kernels: [form_count]StudyKernel = undefined;
    var made: usize = 0;
    defer for (study_kernels[0..made]) |*k| k.deinit();
    for (forms, &study_kernels) |form, *k| {
        k.* = try StudyKernel.init(ctxp, form);
        made += 1;
    }

    const in = try parts.inputs(ctx.arena, input_seed);
    var b: Buffers = .{ .bufs = @splat(.{ .ctx = ctxp }) };
    defer b.deinit();
    const regions = @min(opts.chain, parts.gdn_layers);
    const host = [parts.bindings][]const f32{
        in.qkv_gate,
        in.beta_alpha,
        in.conv_w,
        in.ssm_a,
        in.dt_bias,
        in.ssm_norm,
        try parts.regionCopies(ctx.arena, in.state0, regions),
        try parts.regionCopies(ctx.arena, in.conv0, regions),
        &.{},
    };
    var infos: [parts.bindings]vk.DescriptorBufferInfo = undefined;
    for (&b.bufs, host, &infos, 0..) |*buf, src, *info, i| {
        const len = if (i == Buffers.out_at) parts.rows * d.valueDim() else src.len;
        try buf.ensure(@as(u64, len) * @sizeOf(f32));
        if (src.len >= 1) {
            try rate.upload(buf, @ptrCast(src));
        }
        info.* = .{ .buffer = buf.buffer, .offset = 0, .range = buf.capacity };
    }
    for (&study_kernels) |*k| {
        kernels.updateStorageBindings(ctxp, k.oneshot.desc_set, &infos);
    }

    try w.print("gdn study={s} seed=0x{X} repeat={d} chain={d} heads={d}/{d} head_dim={d}\n", .{
        study_name,
        input_seed,
        opts.repeat,
        opts.chain,
        d.n_k_heads,
        d.n_v_heads,
        d.head_dim,
    });
    try w.flush();

    const kinds_all = [_]LineKind{
        .{ .name = "chain", .tokens = 1, .dispatches = opts.chain },
        .{ .name = "run", .tokens = parts.run_rows, .dispatches = 1 },
        .{ .name = "regions", .tokens = 1, .dispatches = opts.chain, .regions = regions },
    };
    const kinds = if (regions > 1) kinds_all[0..] else kinds_all[0..2];
    var bad: u32 = 0;
    for (kinds) |kind| {
        var results: [form_count]Result = undefined;
        for (&study_kernels, &results) |*k, *r| {
            const chain: StudyChain = .{
                .kernel = k,
                .tokens = kind.tokens,
                .dispatches = kind.dispatches,
                .regions = kind.regions,
            };
            r.* = try measure(ctx, rate, &b, in, chain, opts.repeat);
        }

        const tokens = kind.tokens * kind.dispatches;
        const want = try parts.cpuReference(ctx.arena, in, tokens, kind.regions);
        for (forms, &study_kernels, results) |form, *k, r| {
            const ok = try printLine(w, kind, form, k.grid, r, results, want);
            bad += @intFromBool(!ok);
        }
        if (kind.dispatches > 1 and kind.regions == 1) {
            bad += @intFromBool(!try wrapperLine(ctx, ctxp, rate, &b, in, kind, results[prod_at]));
        }
    }
    return bad;
}

/// The time of one dispatch of `chain`, then one more run from the first state, and its
/// readout, state, and conv ring.
fn measure(
    ctx: context.Context,
    rate: *rate_mod.Rate,
    b: *const Buffers,
    in: parts.Inputs,
    chain: anytype,
    repeat: u32,
) !Result {
    const d = parts.dims;
    const tokens = chain.tokens * chain.dispatches;
    assert(tokens >= 1 and tokens <= parts.rows);
    const spread = try rate.timeChain(chain, chain.dispatches, repeat);

    // The timed runs moved the state, so the compared run starts again from the first state.
    const states = try parts.regionCopies(ctx.arena, in.state0, chain.regions);
    const convs = try parts.regionCopies(ctx.arena, in.conv0, chain.regions);
    try rate.upload(&b.bufs[Buffers.state_at], @ptrCast(states));
    try rate.upload(&b.bufs[Buffers.conv_at], @ptrCast(convs));
    const o_words = try rate.checkChain(chain, &b.bufs[Buffers.out_at], tokens * d.valueDim());
    const o = try ctx.arena.dupe(f32, @ptrCast(o_words));
    const st_words = try rate.read(&b.bufs[Buffers.state_at], states.len);
    const st = try ctx.arena.dupe(f32, @ptrCast(st_words));
    const cv_words = try rate.read(&b.bufs[Buffers.conv_at], convs.len);
    const cv = try ctx.arena.dupe(f32, @ptrCast(cv_words));
    return .{ .spread = spread, .out = .{ .o = o, .state = st, .conv = cv } };
}

/// The words of the readout, the state, and the conv ring whose bits differ.
fn bitsApart(a: parts.Outputs, b: parts.Outputs) u32 {
    return rate_mod.bitDiff(@ptrCast(a.o), @ptrCast(b.o)).count +
        rate_mod.bitDiff(@ptrCast(a.state), @ptrCast(b.state)).count +
        rate_mod.bitDiff(@ptrCast(a.conv), @ptrCast(b.conv)).count;
}

/// Print one line, and return whether it passes the check.
fn printLine(
    w: *std.Io.Writer,
    kind: LineKind,
    form: Form,
    grid: Grid,
    r: Result,
    results: [form_count]Result,
    want: parts.Outputs,
) !bool {
    const err_o = parts.relError(r.out.o, want.o);
    const err_state = parts.relError(r.out.state, want.state);
    const conv_bits = rate_mod.bitDiff(@ptrCast(want.conv), @ptrCast(r.out.conv)).count;
    const vs_prod = bitsApart(r.out, results[prod_at].out);
    const vs_precise = bitsApart(r.out, results[prod_precise_at].out);
    const tolerance = kernels.GdnDecode.requires.tolerance.relative;
    const near_cpu = err_o <= tolerance and err_state <= tolerance and conv_bits == 0;
    const ok = near_cpu and (!form.pinned or vs_precise == 0);
    const chain = kind.dispatches > 1;
    const prefix = if (chain) "chain_us" else "us";
    var text_buf: [64]u8 = undefined;
    try w.print(
        "gdn study={s} line={s} form={s} grid={d}x1x1 local={d} tokens={d} dispatches={d} " ++
            "{s}{s}_min={d:.2} {s}_med={d:.2} {s}_max={d:.2} us_per_token={d:.3} " ++
            "bits_vs_prod={d} bits_vs_prod_precise={d} err_o_vs_cpu={e:.2} " ++
            "err_state_vs_cpu={e:.2} conv_bits_vs_cpu={d} check={s}\n",
        .{
            study_name,
            kind.name,
            form.label,
            grid.x,
            grid.local,
            kind.tokens,
            kind.dispatches,
            try parts.regionsText(&text_buf, kind.regions),
            prefix,
            r.spread.min_ns / 1000.0,
            prefix,
            r.spread.median_ns / 1000.0,
            prefix,
            r.spread.max_ns / 1000.0,
            r.spread.median_ns / 1000.0 / @as(f64, @floatFromInt(kind.tokens)),
            vs_prod,
            vs_precise,
            err_o,
            err_state,
            conv_bits,
            if (ok) "ok" else "BAD",
        },
    );
    try w.flush();
    return ok;
}

/// The chain of `prod` through the `GdnDecode` wrapper must give the bits of the study chain of
/// `prod`. So this file records each dispatch as the wrapper does.
fn wrapperLine(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    rate: *rate_mod.Rate,
    b: *const Buffers,
    in: parts.Inputs,
    kind: LineKind,
    prod: Result,
) !bool {
    const w = &ctx.stdout.interface;
    var kernel = try kernels.GdnDecode.initBlob(ctxp, .fused_sigmoid, .tiled, .memory);
    defer kernel.deinit();
    var infos: [parts.bindings]vk.DescriptorBufferInfo = undefined;
    for (&b.bufs, &infos) |*buf, *info| {
        info.* = .{ .buffer = buf.buffer, .offset = 0, .range = buf.capacity };
    }
    kernels.updateStorageBindings(ctxp, kernel.oneshot.desc_set, &infos);

    const chain: parts.Chain = .{
        .kernel = &kernel,
        .set = kernel.oneshot.desc_set,
        .tokens = kind.tokens,
        .dispatches = kind.dispatches,
    };
    const got = try measure(ctx, rate, b, in, chain, 1);
    const apart = bitsApart(got.out, prod.out);
    const fmt = "gdn study={s} line=wrapper form=prod dispatches={d} bits_vs_study={d} check={s}\n";
    try w.print(fmt, .{
        study_name,
        kind.dispatches,
        apart,
        if (apart == 0) "ok" else "BAD",
    });
    try w.flush();
    return apart == 0;
}

/// Write the statistics and the driver ISA of each form to `dir_path` as `g1-<form>.txt`. It
/// runs no dispatch.
fn dumpForms(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    forms: *const [form_count]Form,
    dir_path: []const u8,
) !void {
    const w = &ctx.stdout.interface;
    const io = ctx.io;
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const flags = kernels.pipeline_stats.captureFlags(ctxp, true);
    for (forms) |form| {
        const grid = try Grid.of(ctxp, form.groups);
        const pipeline = try kernels.Pipeline.initFlags(
            ctxp,
            form.spv,
            parts.bindings,
            @sizeOf(Push),
            flags,
        );
        defer pipeline.deinit(ctxp);
        const handle = pipeline.handle;
        try gpu_selftest_roof.dumpKernel(ctx, ctxp, dir, dir_path, study_name, form.label, handle);
        try w.print("gdn study={s} isa form={s} grid={d}x1x1 local={d}\n", .{
            study_name,
            form.label,
            grid.x,
            grid.local,
        });
    }
    try w.print("gdn study={s} isa blobs={d} dir={s} stats={s}\n", .{
        study_name,
        forms.len,
        dir_path,
        if (ctxp.pipeline_stats) "driver" else "none (the driver has no executable properties)",
    });
    try w.flush();
}
