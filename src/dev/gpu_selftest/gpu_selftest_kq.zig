//! The kq study of `gpu-selftest moe`: four forms of the Q4_K expert gate-up of Qwen4-35B-A3B at a
//! decode step beside the production blob `linear_q4_k_swiglu_frames_rows1`.
//!
//! Forms. `column` decodes the scale bytes from one byte column. `unit` decodes vec4 L and vec4
//! L + 32 of a block in one step. `walk` gives one wave to an output group and walks its k
//! segments. `walk_unit` is both. Each form runs at 1 and at 2 output sets, as `prod` does.
//!
//! Checks. `bits_vs_prod` counts the outputs whose f32 bits differ from the line of `prod` at 1
//! set: it must be 0 on every line. `rel_max_vs_exact` is the error of `exactError` of the MoE
//! check: it must stay within the tolerance of `q4_k_swiglu_frames`. The weights are the weights
//! of the Q4_K gate-up line of the check, so the two outputs compare.
//!
//! Times. `timeLine` gives the times of one line. `lone_us` is the median of lone dispatches over
//! rotated copies. The chain fields print `-` until the rate harness gives a chain time.
//!
//! Dump. `--dump-isa DIR` writes the statistics and the ISA of `prod` and of each form as
//! `kq-<form>.txt`, and it runs no dispatch.

const std = @import("std");
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

const context = zigferencer.cli.context;
const limits = zigferencer.limits;
const moe_check = @import("gpu_selftest_moe.zig");
const rate_mod = @import("gpu_selftest_rate.zig");
const gpu_selftest_roof = @import("gpu_selftest_roof.zig");
// These imports resolve to `void` on a CPU build, so the file still compiles there.
const vk = if (build_options.use_vulkan) @import("vulkan") else void;
const vulkan_ctx = if (build_options.use_vulkan) zigferencer.vulkan_ctx else void;
const kernels = if (build_options.use_vulkan) zigferencer.ops_vulkan else void;

// -- constants --------------------------------------------------------------

/// The study forms, in the order of `kernels.study_kq_spvs`.
const form_names = [_][]const u8{ "column", "unit", "walk", "walk_unit" };

/// The output sets of each form: the rule count of the decode shape, and 2.
const sets_sweep = [_]u32{ 1, 2 };

/// The k segments of the study shape. At this count a workgroup of the segment waves holds one
/// output group, so the walk grid equals the grid that `LinearGroup` records.
const study_segments: u32 = 4;

/// The waves of a workgroup of the segment waves and of the segment walk.
const waves_segment: u32 = 4;
const waves_walk: u32 = 1;

/// The line of `moe_check.linears` that holds the Q4_K gate-up. Its seed is the check seed plus
/// this index, so the study reads the weights of that line.
const gate_up_line: u32 = 3;

// -- types ------------------------------------------------------------------

/// One form of the study: its label, its quant, and the waves of one of its workgroups.
const Form = struct {
    label: []const u8,
    quant: kernels.LinearGroup.Quant,
    workgroup_waves: u32,
};

/// The times of one line. `chain` is null until the rate harness gives a chain time.
const Timing = struct {
    lone: rate_mod.Rates,
    chain: ?rate_mod.Spread,
};

/// The values of one study line.
const Line = struct {
    label: []const u8,
    shape: kernels.LinearGroup.Shape,
    waves: u32,
    timing: Timing,
    err: f64,
    prod_diffs: u32,
    ok: bool,
};

// -- api --------------------------------------------------------------------

/// The lines of `--study kq`. Returns the count of the lines that fail the check.
pub fn run(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    rate: *rate_mod.Rate,
    opts: moe_check.Options,
) !u32 {
    const linear = moe_check.linears[gate_up_line];
    comptime std.debug.assert(moe_check.linears[gate_up_line].kind == .q4_k_swiglu);
    const prod = kernels.LinearGroup.Quant.q4_k_swiglu_frames;
    var forms: [1 + form_names.len]Form = undefined;
    forms[0] = .{ .label = "prod", .quant = prod, .workgroup_waves = waves_segment };
    for (form_names, kernels.study_kq_spvs, 1..) |name, spv, i| {
        var quant = prod;
        quant.spvs[0] = spv;
        const walks = std.mem.startsWith(u8, name, "walk");
        const waves = if (walks) waves_walk else waves_segment;
        forms[i] = .{ .label = name, .quant = quant, .workgroup_waves = waves };
    }

    const w = &ctx.stdout.interface;
    const used = moe_check.used;
    const pw = linear.pairWidth();
    var setup: moe_check.Setup = try .init(ctx, ctxp, rate, linear, opts.seed +% gate_up_line);
    defer setup.deinit(ctx.gpa);
    const groups: moe_check.Groups = .init(setup.ids[0..used], linear.experts);
    try setup.b.upload(rate, &groups);
    const bytes = groups.readBytes(linear.rowBytes(), linear.n, 1);

    const words_len = used * pw;
    const no_want = try ctx.gpa.alloc(u32, words_len);
    defer ctx.gpa.free(no_want);
    @memset(no_want, 0);
    const reference = try ctx.gpa.alloc(u32, words_len);
    defer ctx.gpa.free(reference);

    var bad: u32 = 0;
    for (forms, 0..) |form, f| {
        var kernel = try kernels.LinearGroup.init(ctxp, form.quant);
        defer kernel.deinit();
        const oneshot = try kernels.OneShot.init(ctxp, kernel.setLayout(), form.quant.bindings());
        defer oneshot.deinit(ctxp);
        const set = oneshot.desc_set;
        var info_store: [moe_check.copies_max][moe_check.bindings_max]vk.DescriptorBufferInfo =
            undefined;
        var info_slices: [moe_check.copies_max][]const vk.DescriptorBufferInfo = undefined;
        const all = setup.copyInfos(&kernel, &info_store, &info_slices);
        var recorder: moe_check.GroupRecorder = .{ .kernel = &kernel };
        const out = &setup.b.output;

        for (sets_sweep, 0..) |sets, t| {
            const shape = moe_check.shapeOf(linear, 1, sets);
            std.debug.assert(shape.segments() == study_segments);
            std.debug.assert(shape.sets() == sets);
            // The reference is the first run of `prod` at 1 set. Its line runs again below.
            if (f == 0 and t == 0) {
                const first = try rate.check(&recorder, .{shape}, set, all[0], out, no_want);
                @memcpy(reference, first.words);
            }

            const timing = try timeLine(rate, &recorder, shape, set, all, bytes, opts.repeat);
            const checked = try rate.check(&recorder, .{shape}, set, all[0], out, reference);
            const err = moe_check.exactError(
                linear,
                setup.host,
                setup.ids,
                setup.input,
                checked.words,
                used,
            );
            const ok = checked.diff.count == 0 and err <= form.quant.tolerance.relative;
            bad += @intFromBool(!ok);
            try printLine(w, .{
                .label = form.label,
                .shape = shape,
                .waves = waveCount(shape, form.workgroup_waves),
                .timing = timing,
                .err = err,
                .prod_diffs = checked.diff.count,
                .ok = ok,
            });
        }
    }
    return bad;
}

/// Write the statistics and the driver ISA of `prod` and of each form to `dir_path` as
/// `kq-<form>.txt`. It runs no dispatch.
pub fn dump(ctx: context.Context, ctxp: *const vulkan_ctx.Context, dir_path: []const u8) !void {
    const w = &ctx.stdout.interface;
    const io = ctx.io;
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const prod = kernels.LinearGroup.Quant.q4_k_swiglu_frames;
    var labels: [1 + form_names.len][]const u8 = undefined;
    var spvs: [1 + form_names.len][]align(@alignOf(u32)) const u8 = undefined;
    labels[0] = "prod";
    spvs[0] = prod.spvs[0];
    for (form_names, kernels.study_kq_spvs, 1..) |name, spv, i| {
        labels[i] = name;
        spvs[i] = spv;
    }

    const flags = kernels.pipeline_stats.captureFlags(ctxp, true);
    for (labels, spvs) |label, spv| {
        const pipeline = try kernels.Pipeline.initFlags(
            ctxp,
            spv,
            prod.bindings(),
            moe_check.group_push_bytes,
            flags,
        );
        defer pipeline.deinit(ctxp);
        try gpu_selftest_roof.dumpKernel(ctx, ctxp, dir, dir_path, "kq", label, pipeline.handle);
    }
    try w.print("kq isa blobs={d} dir={s}\n", .{ labels.len, dir_path });
    try w.flush();
}

// -- helpers ----------------------------------------------------------------

/// The times of one line. A chain time replaces `null` here, and no caller changes.
fn timeLine(
    rate: *rate_mod.Rate,
    recorder: *moe_check.GroupRecorder,
    shape: kernels.LinearGroup.Shape,
    set: vk.DescriptorSet,
    copies: []const []const vk.DescriptorBufferInfo,
    bytes: u64,
    repeat: u32,
) !Timing {
    std.debug.assert(copies.len >= 1);
    std.debug.assert(shape.rows == 1);
    const lone = try rate.time(recorder, .{shape}, set, copies, bytes, repeat);
    return .{ .lone = lone, .chain = null };
}

/// The wave instances of one dispatch: the workgroups of the grid, its slots, and the waves of
/// one workgroup.
fn waveCount(shape: kernels.LinearGroup.Shape, workgroup_waves: u32) u32 {
    std.debug.assert(workgroup_waves == waves_segment or workgroup_waves == waves_walk);
    const groups = limits.spanGroups(shape.n, shape.segments());
    const workgroups = std.math.divCeil(u32, groups, shape.sets()) catch unreachable;
    return workgroups * shape.slots() * workgroup_waves;
}

fn printLine(w: *std.Io.Writer, line: Line) !void {
    var min_buffer: [32]u8 = undefined;
    var med_buffer: [32]u8 = undefined;
    const chain_min = if (line.timing.chain) |c|
        try std.fmt.bufPrint(&min_buffer, "{d:.1}", .{c.min_ns / 1000.0})
    else
        "-";
    const chain_med = if (line.timing.chain) |c|
        try std.fmt.bufPrint(&med_buffer, "{d:.1}", .{c.median_ns / 1000.0})
    else
        "-";
    try w.print(
        "kq form={s} quant=q4_k_swiglu k={d} n={d} rows={d} slots={d} segments={d} sets={d} " ++
            "waves={d} chain_us_min={s} chain_us_med={s} lone_us={d:.1} bits_vs_prod={d} " ++
            "rel_max_vs_exact={e:.2} check={s}\n",
        .{
            line.label,
            line.shape.k,
            line.shape.n,
            line.shape.rows,
            line.shape.slots(),
            line.shape.segments(),
            line.shape.sets(),
            line.waves,
            chain_min,
            chain_med,
            line.timing.lone.median_ns / 1000.0,
            line.prod_diffs,
            line.err,
            if (line.ok) "ok" else "BAD",
        },
    );
    try w.flush();
}
