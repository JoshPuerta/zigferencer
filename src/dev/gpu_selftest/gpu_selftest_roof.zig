//! The roof check of `gpu-selftest`: the copy and read rates of device memory, and the rate of the
//! Q8_0 decode matvec at the shapes of a 4096-wide model. The ratio of the matvec rate to the
//! read rate tells whether the decode kernel or the memory sets the decode time.
//!
//! Timing. `gpu_selftest_rate.zig` times each matvec and reads its output back. This file builds
//! the kernels, the weights, and the reference, and it prints the lines.
//!
//! Comptime. The `use_vulkan` build option turns the Vulkan imports into `void` on a CPU build, so
//! the pure host logic and its tests compile there.
//!
//! Lines. `copy` and `read` each move all the bytes of `--roof-mib`. `matvec` runs each shape on
//! weight copies that together hold at least `rotate_bytes`, one copy after the other. A GPU with a
//! 128 MiB last-level cache keeps one copy of a 53 MB weight in it between runs. A
//! `hot` line runs copy 0 alone and shows the cached rate. Every line reports the median of
//! `--repeat` runs after `warm_runs` untimed runs. Each shape runs one line of `LinearReduce`.
//!
//! Memory. The check prints each memory type and heap, and the type that each buffer kind of the
//! engine takes: the device buffers of the kernels and the weight arenas of the fused runners.
//!
//! Dump. `--dump-isa DIR` writes `roof-read.txt` and `roof-matvec1.txt` into DIR: the
//! statistics and the internal representations of the driver for each pipeline, such as the ISA
//! text. A binary representation goes to its own `.bin` file. It times no run.
//!
//! Check. `--seed` seeds a random fill of the quants, the scales, and the input. `max_rel` is the
//! larger error of the first and the last output against an f64 CPU sum, over the sum of the
//! absolute terms. `bits_vs_ref` counts the outputs whose f32 bits differ from
//! `LinearReduce.laneOrderOutput`, the CPU sum in the order of the shader. A fused multiply and
//! add of the device compiler makes it nonzero, and a nonzero count fails the check. `bits_hash` is
//! a hash of all output bits, so a run on another driver with the same seed can compare them.

const std = @import("std");
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

const context = zigferencer.cli.context;
const rate_mod = @import("gpu_selftest_rate.zig");
// These imports resolve to `void` on a CPU build, so the file still compiles there.
const vk = if (build_options.use_vulkan) @import("vulkan") else void;
const vulkan_ctx = if (build_options.use_vulkan) zigferencer.vulkan_ctx else void;
const kernels = if (build_options.use_vulkan) zigferencer.ops_vulkan else void;

// -- constants --------------------------------------------------------------

/// The default bytes of the copy and the read, and the largest.
pub const roof_mib_default: u32 = 1024;
const roof_mib_max: u32 = 1024;
const bytes_per_mib: u64 = 1 << 20;

/// The default runs of each line.
pub const repeat_default: u32 = 50;

/// The most runs of one line.
const repeat_max = rate_mod.repeat_max;
const gbPerS = rate_mod.gbPerS;
const spreadOf = rate_mod.spreadOf;
const Spread = rate_mod.Spread;

/// The weight copies of one shape hold at least this many bytes, four times a 128 MiB last-level
/// cache. A run of `--roof-mib` under it lowers it to that size.
const rotate_bytes: u64 = 512 << 20;
const copies_max: u32 = 16;

/// The read grid: the wave32 slots of one RDNA2 CU are 2 SIMDs of 16 waves. Twice that many
/// groups keep each slot filled while the first waves finish.
const read_groups_per_cu: u32 = 2 * 2 * 16;
const read_groups_fallback: u32 = 64;

/// The label of the decode matvec in the pipeline lines and the dump file names.
const matvec_label = "matvec1";

/// The bytes of the copy buffers that a dump allocates. The dump times no run.
const dump_buffer_bytes: u64 = 4096;

/// The seed of the random fill when `--seed` is absent.
pub const seed_default: u64 = 42;

/// The f16 scales of the fill lie in [2^-8, 2^-7), so each one is a normal f16.
const fill_scale_min: f32 = 1.0 / 256.0;

/// The values and the bytes of one GGUF Q8_0 block.
const q80_block_values: u32 = zigferencer.dtype.blockSize(.q8_0);
const q80_block_bytes: u32 = zigferencer.dtype.bytesPerBlock(.q8_0);

/// The largest error of an output against the CPU sum, over the sum of the absolute terms.
const check_tolerance: f64 = 1e-3;

const amd_vendor_id: u32 = 0x1002;

/// The matvec shapes of a 4096-wide model: the FFN gate or up, the FFN down, a 4096 by 8192
/// projection, and the 248320-entry lm_head of the Qwen3.5 vocabulary. The `tail` shape checks
/// the edges: k = 576 is 18 blocks and not a multiple of 256, and n is 1 past a multiple of 4.
const shapes = [_]Shape{
    .{ .name = "ffn_gate_up", .k = 4096, .n = 12288 },
    .{ .name = "ffn_down", .k = 12288, .n = 4096 },
    .{ .name = "proj_8192", .k = 4096, .n = 8192 },
    .{ .name = "lm_head", .k = 4096, .n = 248320 },
    .{ .name = "tail", .k = 576, .n = 49153 },
};

// -- types ------------------------------------------------------------------

/// The flags of `gpu-selftest roof`.
pub const Options = struct {
    mib: u32,
    repeat: u32,
    /// The directory of the ISA dump. Null runs the rates.
    dump_isa: ?[]const u8 = null,
    seed: u64 = seed_default,
};

/// The CPU sum of one output and the sum of its absolute terms.
pub const Reference = struct {
    value: f64,
    magnitude: f64,
};

/// One matvec of `k` inputs and `n` outputs.
pub const Shape = struct {
    name: []const u8,
    k: u32,
    n: u32,
};

/// The inputs of the lines of one shape.
const ShapeRun = struct {
    shape: Shape,
    rotate: u64,
    repeat: u32,
    seed: u64,
};

// -- api --------------------------------------------------------------------

/// Print the memory types, then run the copy, the read, and the matvec lines.
pub fn roofCheck(ctx: context.Context, opts: Options) !void {
    const w = &ctx.stdout.interface;
    const args = zigferencer.cli.args;
    if (opts.mib < 1 or opts.mib > roof_mib_max) {
        return args.fail(ctx.io, "--roof-mib must be 1..{d}", .{roof_mib_max});
    }
    if (opts.repeat < 1 or opts.repeat > repeat_max) {
        return args.fail(ctx.io, "--repeat must be 1..{d}", .{repeat_max});
    }
    var options = ctx.vk_options;
    options.pipeline_stats = true;
    const ctxp = try ctx.arena.create(vulkan_ctx.Context);
    ctxp.* = try vulkan_ctx.Context.init(ctx.arena, options);
    defer ctxp.deinit();

    const cus = try printDevice(ctx, ctxp);
    if (opts.dump_isa) |dir_path| {
        return dumpIsa(ctx, ctxp, dir_path);
    }

    try printMemory(w, ctxp);

    // Cap the run at the largest binding of the device, and say so.
    const limits_bytes = @min(ctxp.buffer_limits.storage_range, ctxp.buffer_limits.allocation_size);
    const wanted = @as(u64, opts.mib) * bytes_per_mib;
    const bytes = @min(wanted, limits_bytes / 4 * 4);
    if (bytes < wanted) {
        try w.print("roof bytes capped at {d} by the device limits\n", .{bytes});
    }

    const roof = try ctx.arena.create(kernels.MemoryRoof);
    roof.* = try kernels.MemoryRoof.init(ctxp, bytes, false);
    defer roof.deinit();

    const matvec = try ctx.arena.create(kernels.LinearReduce);
    matvec.* = try buildMatvec(ctxp, false);
    defer matvec.deinit();

    try printPipeline(w, ctxp, "read", roof.read.handle);
    try printPipeline(w, ctxp, matvec_label, matvec.pipeline.handle);

    // The copy and the read move every byte of the buffers.
    var samples: [repeat_max]f64 = undefined;
    const copy = try timeCopy(roof, opts.repeat, &samples);
    try w.print("roof copy bytes={d} median_us={d:.1} GBps={d:.1} traffic_GBps={d:.1}\n", .{
        bytes,
        copy.median_ns / 1000.0,
        gbPerS(bytes, copy.median_ns),
        gbPerS(2 * bytes, copy.median_ns),
    });

    const amd = ctxp.physical_device_props.vendor_id == amd_vendor_id;
    const groups = readGroups(if (amd) cus else null, ctxp.max_workgroup_count[0]);
    var subgroup: u32 = 0;
    const read = try timeRead(roof, groups, opts.repeat, &samples, &subgroup);
    try w.print(
        "roof read bytes={d} groups={d} subgroup={d} median_us={d:.1} GBps={d:.1} " ++
            "best_GBps={d:.1}\n",
        .{
            bytes,
            groups,
            subgroup,
            read.median_ns / 1000.0,
            gbPerS(bytes, read.median_ns),
            gbPerS(bytes, read.min_ns),
        },
    );
    try w.flush();
    roof.releaseCopyBuffers();

    const rate = try ctx.arena.create(rate_mod.Rate);
    rate.* = try rate_mod.Rate.init(ctxp);
    defer rate.deinit();

    // Each shape builds its weight copies, runs them, and frees them.
    try w.print("roof seed={d}\n", .{opts.seed});
    var bad: u32 = 0;
    for (shapes, 0..) |shape, i| {
        const run: ShapeRun = .{
            .shape = shape,
            .rotate = @min(rotate_bytes, bytes),
            .repeat = opts.repeat,
            .seed = opts.seed +% i,
        };
        bad += try runShape(ctx, ctxp, rate, matvec, run);
    }

    if (bad != 0) return error.RoofCheckFailed;
}

/// Print the device lines, and return the active CU count when an AMD extension states it.
pub fn printDevice(ctx: context.Context, ctxp: *const vulkan_ctx.Context) !?u32 {
    const w = &ctx.stdout.interface;
    const props = ctxp.physical_device_props;
    const api: vk.Version = @bitCast(props.api_version);
    try w.print("device {s} vendor=0x{x} api={d}.{d}.{d}\n", .{
        std.mem.sliceTo(&props.device_name, 0),
        props.vendor_id,
        api.major,
        api.minor,
        api.patch,
    });

    // Read the driver and the AMD core properties of the extensions the device states.
    const exts = try ctxp.vki.enumerateDeviceExtensionPropertiesAlloc(
        ctxp.physical_device,
        null,
        ctx.arena,
    );
    const has_core = hasExtension(exts, vk.extensions.amd_shader_core_properties.name);
    const has_core2 = hasExtension(exts, vk.extensions.amd_shader_core_properties_2.name);

    var driver: vk.PhysicalDeviceDriverProperties = .{
        .driver_id = undefined, // written by the query below
        .driver_name = undefined,
        .driver_info = undefined,
        .conformance_version = undefined,
    };
    var core = std.mem.zeroInit(vk.PhysicalDeviceShaderCorePropertiesAMD, .{});
    var core2 = std.mem.zeroInit(vk.PhysicalDeviceShaderCoreProperties2AMD, .{});
    var head: ?*anyopaque = @ptrCast(&driver);
    if (has_core) {
        core.p_next = head;
        head = @ptrCast(&core);
    }

    if (has_core2) {
        core2.p_next = head;
        head = @ptrCast(&core2);
    }

    var props2: vk.PhysicalDeviceProperties2 = .{ .properties = undefined, .p_next = head };

    ctxp.vki.getPhysicalDeviceProperties2(ctxp.physical_device, &props2);
    try w.print("driver {s} version={s} id={d}\n", .{
        std.mem.sliceTo(&driver.driver_name, 0),
        std.mem.sliceTo(&driver.driver_info, 0),
        @intFromEnum(driver.driver_id),
    });

    try w.print("features pipelineExecutableInfo={}\n", .{ctxp.pipeline_stats});
    try w.print("timestamps period_ns={d} valid_bits={d} max_groups_x={d}\n", .{
        props.limits.timestamp_period,
        ctxp.timestamp_valid_bits,
        ctxp.max_workgroup_count[0],
    });

    var cus: ?u32 = null;
    if (has_core) {
        cus = core.shader_engine_count * core.shader_arrays_per_engine_count *
            core.compute_units_per_shader_array;
        try w.print(
            "amd engines={d} arrays_per_engine={d} cus_per_array={d} simds_per_cu={d} " ++
                "waves_per_simd={d} vgprs_per_simd={d}\n",
            .{
                core.shader_engine_count,
                core.shader_arrays_per_engine_count,
                core.compute_units_per_shader_array,
                core.simd_per_compute_unit,
                core.wavefronts_per_simd,
                core.vgprs_per_simd,
            },
        );
    }

    if (has_core2 and core2.active_compute_unit_count > 0) {
        cus = core2.active_compute_unit_count;
    }

    if (cus) |c| {
        try w.print("cus active={d}\n", .{c});
    } else {
        try w.print("cus unknown\n", .{});
    }

    return cus;
}

/// The bytes that one matvec reads: the quants and the f16 scales.
pub fn weightBytes(k: u32, n: u32) u64 {
    std.debug.assert(k % q80_block_values == 0);
    return @as(u64, n) * k + @as(u64, n) * (k / q80_block_values) * 2;
}

/// The weight copies of one shape: enough to hold `rotate` bytes, from 1 to `copies_max`.
pub fn copyCount(weight_bytes: u64, rotate: u64) u32 {
    std.debug.assert(weight_bytes >= 1);
    const wanted = std.math.divCeil(u64, rotate, weight_bytes) catch unreachable;
    return @intCast(std.math.clamp(wanted, 1, copies_max));
}

/// The waves of the read: twice the wave32 slots of each CU, or a fallback without a CU count.
pub fn readGroups(cus: ?u32, max_groups_x: u32) u32 {
    std.debug.assert(max_groups_x >= 1);
    const groups = if (cus) |c| c * read_groups_per_cu else read_groups_fallback;
    return @max(1, @min(groups, max_groups_x));
}

/// The f64 sum of output `j` of a GGUF Q8_0 image over `input`, and the sum of its absolute
/// terms.
pub fn referenceOutput(gguf: []const u8, input: []const f32, j: u32) Reference {
    std.debug.assert(input.len % q80_block_values == 0);
    const blocks = input.len / q80_block_values;
    std.debug.assert(gguf.len >= (@as(usize, j) + 1) * blocks * q80_block_bytes);

    var out: Reference = .{ .value = 0, .magnitude = 0 };
    const weight = gguf[@as(usize, j) * blocks * q80_block_bytes ..][0 .. blocks * q80_block_bytes];
    for (0..blocks) |blk| {
        const block = weight[blk * q80_block_bytes ..][0..q80_block_bytes];
        const scale: f16 = @bitCast(std.mem.readInt(u16, block[0..2], .little));
        for (block[2..], 0..) |b, i| {
            const q: f64 = @floatFromInt(@as(i8, @bitCast(b)));
            const term = @as(f64, input[blk * q80_block_values + i]) * @as(f64, scale) * q;
            out.value += term;
            out.magnitude += @abs(term);
        }
    }

    return out;
}

/// The error of `got` against `ref`, over the sum of the absolute terms.
pub fn relativeError(got: f32, ref: Reference) f64 {
    if (ref.magnitude == 0) return @abs(@as(f64, got));
    return @abs(@as(f64, got) - ref.value) / ref.magnitude;
}

/// Write the dump file `<prefix>-<label>.txt` of one kernel into `dir`, and print where it went.
pub fn dumpKernel(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    dir: std.Io.Dir,
    dir_path: []const u8,
    prefix: []const u8,
    label: []const u8,
    handle: vk.Pipeline,
) !void {
    const w = &ctx.stdout.interface;
    const io = ctx.io;
    var text: std.Io.Writer.Allocating = .init(ctx.arena);
    const tw = &text.writer;
    try printPipeline(tw, ctxp, label, handle);

    const reps = try kernels.pipeline_stats.representations(ctxp, handle, ctx.arena);
    for (reps, 0..) |rep, i| {
        try tw.print("\n== {s}: {s} ==\n", .{ rep.name, rep.description });
        if (rep.is_text) {
            try tw.print("{s}\n", .{rep.data});
            continue;
        }

        const bin = try std.fmt.allocPrint(ctx.arena, "{s}-{s}-{d}.bin", .{ prefix, label, i });
        try dir.writeFile(io, .{ .sub_path = bin, .data = rep.data });
        try tw.print("binary, {d} bytes in {s}\n", .{ rep.data.len, bin });
    }

    if (reps.len == 0) {
        try tw.print("\nrepresentations none\n", .{});
    }

    const name = try std.fmt.allocPrint(ctx.arena, "{s}-{s}.txt", .{ prefix, label });
    try dir.writeFile(io, .{ .sub_path = name, .data = text.written() });
    try w.print("isa kernel={s} file={s}/{s} representations={d}\n", .{
        label,
        dir_path,
        name,
        reps.len,
    });
    try w.flush();
}

// -- helpers ----------------------------------------------------------------

fn hasExtension(exts: []const vk.ExtensionProperties, name: [*:0]const u8) bool {
    const want = std.mem.sliceTo(name, 0);
    for (exts) |*ext| {
        if (std.mem.eql(u8, std.mem.sliceTo(&ext.extension_name, 0), want)) return true;
    }

    return false;
}

/// Write the statistics and the internal representations of the read and of the matvec to
/// `roof-read.txt` and `roof-matvec1.txt` in `dir_path`. A binary representation goes to its own
/// `.bin` file.
fn dumpIsa(ctx: context.Context, ctxp: *const vulkan_ctx.Context, dir_path: []const u8) !void {
    const io = ctx.io;
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const roof = try ctx.arena.create(kernels.MemoryRoof);
    roof.* = try kernels.MemoryRoof.init(ctxp, dump_buffer_bytes, true);
    defer roof.deinit();

    const matvec = try ctx.arena.create(kernels.LinearReduce);
    matvec.* = try buildMatvec(ctxp, true);
    defer matvec.deinit();

    try dumpKernel(ctx, ctxp, dir, dir_path, "roof", "read", roof.read.handle);
    try dumpKernel(ctx, ctxp, dir, dir_path, "roof", matvec_label, matvec.pipeline.handle);
}

/// The decode matvec kernel. The statistics flags make the pipeline report them, and `internal`
/// keeps the internal representations.
fn buildMatvec(
    ctxp: *const vulkan_ctx.Context,
    internal: bool,
) kernels.LinearReduce.InitError!kernels.LinearReduce {
    const flags = kernels.pipeline_stats.captureFlags(ctxp, internal);
    return kernels.LinearReduce.initFlags(ctxp, .q8_0, flags);
}

/// Print each heap and memory type, and the type that each buffer kind of the engine takes.
fn printMemory(w: *std.Io.Writer, ctxp: *const vulkan_ctx.Context) !void {
    const props = ctxp.mem_props;
    for (props.memory_heaps[0..props.memory_heap_count], 0..) |heap, i| {
        try w.print("memory heap={d} MiB={d} flags=", .{ i, heap.size / bytes_per_mib });
        try printFlags(w, heap.flags);
        try w.print("\n", .{});
    }

    for (props.memory_types[0..props.memory_type_count], 0..) |t, i| {
        try w.print("memory type={d} heap={d} flags=", .{ i, t.heap_index });
        try printFlags(w, t.property_flags);
        try w.print("\n", .{});
    }

    // The two usages: `DeviceBuffer` of the kernels, and `WeightMemory` of the fused runners.
    const kinds = [_]struct { name: []const u8, usage: vk.BufferUsageFlags }{
        .{ .name = "kernel_device_buffer", .usage = .{
            .storage_buffer_bit = true,
            .transfer_dst_bit = true,
            .transfer_src_bit = true,
        } },
        .{ .name = "fused_weight_arena", .usage = .{
            .storage_buffer_bit = true,
            .transfer_dst_bit = true,
        } },
    };
    for (kinds) |kind| {
        const chosen = try chosenType(ctxp, kind.usage);
        if (chosen) |c| {
            const t = props.memory_types[c.index];
            try w.print("memory buffer={s} type_bits=0x{x} type={d} heap={d} flags=", .{
                kind.name,
                c.type_bits,
                c.index,
                t.heap_index,
            });
            try printFlags(w, t.property_flags);
            try w.print("\n", .{});
        } else {
            try w.print("memory buffer={s} type=none\n", .{kind.name});
        }
    }

    try w.flush();
}

/// Print the set bits of a Vulkan flag struct by name, joined by `|`, or `none`.
fn printFlags(w: *std.Io.Writer, flags: anytype) !void {
    var any = false;
    inline for (std.meta.fields(@TypeOf(flags))) |field| {
        if (field.type != bool) continue;

        if (@field(flags, field.name)) {
            try w.print("{s}{s}", .{ if (any) "|" else "", field.name });
            any = true;
        }
    }

    if (!any) {
        try w.print("none", .{});
    }
}

/// The memory type that `findMemoryType` gives a buffer of `usage`, as the engine allocates it.
fn chosenType(
    ctxp: *const vulkan_ctx.Context,
    usage: vk.BufferUsageFlags,
) !?struct { index: u32, type_bits: u32 } {
    const info: vk.BufferCreateInfo = .{
        .size = bytes_per_mib,
        .usage = usage,
        .sharing_mode = .exclusive,
    };
    const buffer = try ctxp.vkd.createBuffer(ctxp.device, &info, null);
    defer ctxp.vkd.destroyBuffer(ctxp.device, buffer, null);

    const reqs = ctxp.vkd.getBufferMemoryRequirements(ctxp.device, buffer);
    const device_local: vk.MemoryPropertyFlags = .{ .device_local_bit = true };
    const bits = reqs.memory_type_bits;
    const index = vulkan_ctx.findMemoryType(ctxp.mem_props, bits, device_local) orelse return null;
    return .{ .index = index, .type_bits = reqs.memory_type_bits };
}

/// Print the subgroup size that the pipeline asks for, and each statistic of the driver.
fn printPipeline(
    w: *std.Io.Writer,
    ctxp: *const vulkan_ctx.Context,
    label: []const u8,
    handle: vk.Pipeline,
) !void {
    if (ctxp.software) {
        try w.print("pipeline {s} required_subgroup=driver\n", .{label});
    } else {
        try w.print("pipeline {s} required_subgroup={d}\n", .{
            label,
            zigferencer.limits.required_subgroup_size,
        });
    }

    var stats: kernels.pipeline_stats.Statistics = undefined;
    try kernels.pipeline_stats.statistics(ctxp, handle, &stats);
    for (stats.slice()) |*s| {
        try w.print("stat {s} \"{s}\"=", .{ label, std.mem.sliceTo(&s.name, 0) });
        switch (s.format) {
            .bool32_khr => try w.print("{}\n", .{s.value.b_32 == .true}),
            .int64_khr => try w.print("{d}\n", .{s.value.i_64}),
            .uint64_khr => try w.print("{d}\n", .{s.value.u_64}),
            .float64_khr => try w.print("{d}\n", .{s.value.f_64}),
            _ => try w.print("unknown\n", .{}),
        }
    }

    if (stats.total == 0) {
        try w.print("stat {s} none\n", .{label});
    }

    if (stats.total > stats.len) {
        try w.print("stat {s} dropped={d}\n", .{ label, stats.total - stats.len });
    }
    try w.flush();
}

fn timeCopy(roof: *kernels.MemoryRoof, repeat: u32, samples: *[repeat_max]f64) !Spread {
    for (0..rate_mod.warm_runs) |_| {
        _ = try roof.copy();
    }

    for (samples[0..repeat]) |*s| {
        s.* = try roof.copy();
    }

    return spreadOf(samples[0..repeat]);
}

fn timeRead(
    roof: *kernels.MemoryRoof,
    groups: u32,
    repeat: u32,
    samples: *[repeat_max]f64,
    subgroup: *u32,
) !Spread {
    for (0..rate_mod.warm_runs) |_| {
        _ = try roof.readAll(groups);
    }

    for (samples[0..repeat]) |*s| {
        const r = try roof.readAll(groups);
        s.* = r.ns;
        subgroup.* = r.subgroup;
    }

    return spreadOf(samples[0..repeat]);
}

/// Build the weight copies of a shape, print the rotate and the hot line of the matvec, and free
/// the copies. Returns the count of the lines whose check fails.
fn runShape(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    rate: *rate_mod.Rate,
    matvec: *kernels.LinearReduce,
    run: ShapeRun,
) !u32 {
    const w = &ctx.stdout.interface;
    const shape = run.shape;
    const bytes = weightBytes(shape.k, shape.n);
    const quants = @as(u64, shape.n) * shape.k;
    if (quants > ctxp.buffer_limits.storage_range) {
        try w.print("roof matvec {s} skipped: {d} quant bytes pass the storage range {d}\n", .{
            shape.name,
            quants,
            ctxp.buffer_limits.storage_range,
        });
        try w.flush();
        return 0;
    }

    // One host image in GGUF layout serves every copy.
    var prng: std.Random.DefaultPrng = .init(run.seed);
    const random = prng.random();
    const gguf = try ctx.gpa.alloc(u8, @as(u64, shape.n) * (shape.k / q80_block_values) *
        q80_block_bytes);
    defer ctx.gpa.free(gguf);
    fillWeight(gguf, random);

    const input = try ctx.gpa.alloc(f32, shape.k);
    defer ctx.gpa.free(input);
    fillInput(input, random);

    const copies = copyCount(bytes, run.rotate);
    var weights: [copies_max]kernels.Q80Weight = undefined;
    var built: u32 = 0;
    defer for (weights[0..built]) |*wt| {
        wt.deinit();
    };
    while (built < copies) : (built += 1) {
        weights[built] = try kernels.Q80Weight.init(ctxp, gguf, shape.k, shape.n);
    }

    var input_buffer: kernels.DeviceBuffer = .{ .ctx = ctxp };
    defer input_buffer.deinit();
    try input_buffer.ensure(@as(u64, shape.k) * @sizeOf(f32));
    var output_buffer: kernels.DeviceBuffer = .{ .ctx = ctxp };
    defer output_buffer.deinit();
    try output_buffer.ensure(@as(u64, shape.n) * @sizeOf(f32));
    try rate.upload(&input_buffer, @ptrCast(input));

    // The bindings of each copy: the input, the scales, the quants, and the output.
    var infos: [copies_max][4]vk.DescriptorBufferInfo = undefined;
    var copy_infos: [copies_max][]const vk.DescriptorBufferInfo = undefined;
    for (weights[0..copies], infos[0..copies], copy_infos[0..copies]) |*wt, *info, *slot| {
        info.* = .{
            .{ .buffer = input_buffer.buffer, .offset = 0, .range = @as(u64, shape.k) * 4 },
            wt.scales,
            wt.quants,
            .{ .buffer = output_buffer.buffer, .offset = 0, .range = @as(u64, shape.n) * 4 },
        };
        slot.* = info;
    }

    // The CPU sum in the order of the shader gives the reference bits.
    const ref_bits = try ctx.gpa.alloc(u32, shape.n);
    defer ctx.gpa.free(ref_bits);
    for (ref_bits, 0..) |*bits, j| {
        const ref = kernels.LinearReduce.laneOrderOutput(gguf, input, @intCast(j));
        bits.* = @bitCast(ref);
    }

    const refs = [2]Reference{
        referenceOutput(gguf, input, 0),
        referenceOutput(gguf, input, shape.n - 1),
    };

    const set = matvec.oneshot.desc_set;
    const args = .{ shape.k, shape.n };
    const line = try rate.time(matvec, args, set, copy_infos[0..copies], bytes, run.repeat);
    const checked = try rate.check(matvec, args, set, copy_infos[0], &output_buffer, ref_bits);
    const outputs: []const f32 = @ptrCast(checked.words);
    const diff = checked.diff;
    const max_rel = @max(
        relativeError(outputs[0], refs[0]),
        relativeError(outputs[shape.n - 1], refs[1]),
    );
    const ok = diff.count == 0 and max_rel <= check_tolerance;
    try w.print(
        "roof matvec kernel=reduce outputs={d} shape={s} k={d} n={d} " ++
            "weight_MiB={d:.1} copies={d} median_us={d:.1} GBps={d:.1} best_GBps={d:.1} " ++
            "hot_GBps={d:.1} bits_vs_ref={d} bits_hash=0x{x:0>16} max_rel={e:.2} check={s}\n",
        .{
            kernels.LinearReduce.workgroup_outputs,
            shape.name,
            shape.k,
            shape.n,
            @as(f64, @floatFromInt(bytes)) / @as(f64, @floatFromInt(bytes_per_mib)),
            copies,
            line.median_ns / 1000.0,
            line.median_gbps,
            line.best_gbps,
            line.hot_gbps,
            diff.count,
            std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(outputs)),
            max_rel,
            if (ok) "ok" else if (diff.count > 0) "BAD_BITS" else "BAD_REL",
        },
    );
    if (diff.count > 0) {
        try w.print("roof matvec outputs={d} shape={s} first_diff={d} bits=0x{x:0>8} " ++
            "ref_bits=0x{x:0>8}\n", .{
            kernels.LinearReduce.workgroup_outputs,
            shape.name,
            diff.first,
            @as(u32, @bitCast(outputs[diff.first])),
            ref_bits[diff.first],
        });
    }

    try w.flush();
    return @intFromBool(!ok);
}

/// Fill a GGUF Q8_0 image: random quants, and a random normal f16 scale in each block.
fn fillWeight(gguf: []u8, random: std.Random) void {
    std.debug.assert(gguf.len % q80_block_bytes == 0);
    random.bytes(gguf);
    var off: usize = 0;
    while (off < gguf.len) : (off += q80_block_bytes) {
        const scale: f16 = @floatCast(fill_scale_min * (1.0 + random.float(f32)));
        std.mem.writeInt(u16, gguf[off..][0..2], @bitCast(scale), .little);
    }
}

/// Fill the input with values in [-1, 1).
fn fillInput(input: []f32, random: std.Random) void {
    for (input) |*x| {
        x.* = random.float(f32) * 2.0 - 1.0;
    }
}

// -- tests ------------------------------------------------------------------

test "weightBytes and copyCount: the quants and scales, and copies past the cache" {
    // 4096 x 12288: 50331648 quant bytes and 3145728 scale bytes.
    try std.testing.expectEqual(@as(u64, 53_477_376), weightBytes(4096, 12288));
    try std.testing.expectEqual(@as(u32, 11), copyCount(weightBytes(4096, 12288), rotate_bytes));
    try std.testing.expectEqual(@as(u32, 1), copyCount(weightBytes(4096, 248320), rotate_bytes));
    try std.testing.expectEqual(copies_max, copyCount(1, rotate_bytes));
    try std.testing.expectEqual(@as(u32, 1), copyCount(64 << 20, 64 << 20));
}

test "readGroups: twice the wave32 slots of each CU, the fallback, and the grid limit" {
    try std.testing.expectEqual(@as(u32, 72 * 64), readGroups(72, 65535));
    try std.testing.expectEqual(read_groups_fallback, readGroups(null, 65535));
    try std.testing.expectEqual(@as(u32, 100), readGroups(72, 100));
}

test "referenceOutput and fillWeight: a filled block decodes to its sum" {
    var prng: std.Random.DefaultPrng = .init(seed_default);
    var block: [q80_block_bytes]u8 = undefined;
    fillWeight(&block, prng.random());
    const scale: f16 = @bitCast(std.mem.readInt(u16, block[0..2], .little));
    try std.testing.expect(std.math.isNormal(@as(f32, scale)));
    try std.testing.expect(@as(f32, scale) >= fill_scale_min);
    try std.testing.expect(@as(f32, scale) <= 2 * fill_scale_min);

    var input: [q80_block_values]f32 = undefined;
    fillInput(&input, prng.random());
    var sum: f64 = 0;
    for (block[2..], input) |b, x| {
        sum += @as(f64, x) * @as(f64, scale) * @as(f64, @floatFromInt(@as(i8, @bitCast(b))));
    }

    const ref = referenceOutput(&block, &input, 0);
    try std.testing.expectApproxEqRel(sum, ref.value, 1e-12);
    try std.testing.expect(ref.magnitude >= @abs(ref.value));
    // The f32 rounding of the sum stays under one f32 epsilon of the magnitude.
    try std.testing.expect(relativeError(@floatCast(ref.value), ref) <= std.math.floatEps(f32));
}
