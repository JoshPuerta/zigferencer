//! The MoE check of `gpu-selftest`: the grouped expert linears of Inkling-2-Mini and of
//! Qwen4-35B-A3B at a decode step and at a prefill chunk, the F32 reduce in its two forms, and the
//! margin of the router picks.
//!
//! K-quant lines. The Qwen4 expert linears run the frame form alone, so their lines bind one
//! frame table with every expert in a device frame (D = E) and in boot order. The tier views of
//! the host bind the device views, because no frame names them.
//!
//! Expert lines. A decode step has 1 row of 8 picks, so the dispatch holds 8 group slots of 1
//! pair. Its lines sweep the output sets of a workgroup, and `rule_sets` names the count that
//! `LinearGroup.Shape.sets` takes. `bits_vs_sets1` counts the outputs whose f32 bits differ from
//! the line at 1 set: it must be 0. A prefill chunk has 128 rows of 8 picks. `bits_vs_one_row`
//! counts the outputs of its first rows whose bits differ from a step of that row alone: it must
//! be 0. `rel_max_vs_exact` is the largest error of a checked output against the f64 sum of the
//! file weights, over the largest sum of its pair. It must stay within the declared tolerance.
//!
//! Rates. `gpu_selftest_rate.zig` times each dispatch over rotated weight copies. `weight_MiB`
//! counts the expert matrices that the step reads, once for each chunk of a slot. A line of a real
//! model step decides more than these lines, because a lone dispatch does not run at the clock of
//! a full step.
//!
//! Chain. `--chain N` adds the chain fields to each line of 1 row. `Rate.timeChain` stamps N
//! dispatches in one submit with a barrier after each, as a step records them. Dispatch i takes
//! pick group i % G of copy (i / G) % copies, and the G groups hold disjoint experts. So dispatch
//! i reads no expert matrix that dispatch i - 1 read. `chain_reuse` counts the dispatches that do,
//! and it must be 0. `chain_MiB` counts the distinct expert matrices of the chain. The output of
//! the chain must give the bits of a lone dispatch of its last group (`chain_bits_vs_lone`), and
//! its error against the f64 sum must stay within the tolerance.
//!
//! F32 reduce lines. The plain form and the form with loads ahead must give the bits of
//! `laneOrderOutputF32`, at the Inkling-2 router shape and at the GDN gate shape of Bonsai-27B.
//! Their weights stay in the cache, so only the ratio of the two lines of a shape counts.
//!
//! Pick line. `moe_topk` ranks the keys `sigmoid(z) + b` with the device `exp`. A row whose picks
//! differ from `routeTopK` must have a margin between pick k and pick k + 1 under
//! `pick_margin_bound`. The line prints the smallest margin and the rows under the bound.
//!
//! Study. `--study q2down` runs the grouped Q2_0 down of Inkling-2-Mini in place of the check:
//! the production blob of 8 rows, the four forms of `study_q2_down.comp`, and the production blob
//! of each row count R as the blob of 8 rows (`rows_blob=R`), at a chunk of 128 rows and of 16
//! rows. A line at k = 1024 has no tail unit, and the IQ4_NL down of 8 rows is the anchor.
//! `bits_vs_prod` counts the outputs whose bits differ from the production line of the same step,
//! and `bits_vs_one_row` those of the first rows that differ from a step of that row alone. Both
//! must be 0. `rel_max_vs_exact` reads every pair of the step, so each row of a chunk has a
//! reference outside the blob. `--dump-isa DIR` writes the statistics and the ISA of each blob as
//! `q2down-<form>.txt`, and it runs no dispatch.
//!
//! Production dump. `--dump-isa DIR` with no study writes the statistics and the ISA of the
//! production blobs that the K-quant design reads, as `prod-<blob>.txt`. Each blob takes the
//! bindings and the push range of its kernel, and no specialization, as its kernel creates it.
//! The capture flags are the one difference. It runs no dispatch.
//!
//! Comptime. The `use_vulkan` build option turns the Vulkan imports into `void` on a CPU build, so
//! the pure host logic and its tests compile there.

const std = @import("std");
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

const context = zigferencer.cli.context;
const limits = zigferencer.limits;
const moe = zigferencer.moe;
const quant_decode = zigferencer.quant_decode;
const naive = zigferencer.ops;
const rate_mod = @import("gpu_selftest_rate.zig");
const gpu_selftest_roof = @import("gpu_selftest_roof.zig");
const gpu_selftest_kq = @import("gpu_selftest_kq.zig");
const gpu_selftest_kq_chunk = @import("gpu_selftest_kq_chunk.zig");
// These imports resolve to `void` on a CPU build, so the file still compiles there.
const vk = if (build_options.use_vulkan) @import("vulkan") else void;
const vulkan_ctx = if (build_options.use_vulkan) zigferencer.vulkan_ctx else void;
const kernels = if (build_options.use_vulkan) zigferencer.ops_vulkan else void;

// -- constants --------------------------------------------------------------

/// The expert shape of Inkling-2-Mini: 128 experts, 8 picks, width 2304, expert width 1152.
const experts: u32 = 128;
pub const used: u32 = 8;
const width: u32 = 2304;
const expert_width: u32 = 1152;

/// The expert shape of Qwen4-35B-A3B: 256 experts, 8 picks, width 2048, expert width 512.
const qwen4_experts: u32 = 256;
const qwen4_width: u32 = 2048;
const qwen4_expert_width: u32 = 512;

/// The most experts of a line: the size of the group arrays.
const experts_max: u32 = qwen4_experts;

/// The F32 reduce shapes of one decode row. The router line keeps its name, so a log of an
/// earlier run compares line for line.
const ReduceShape = struct { name: []const u8, k: u32, n: u32 };
const reduce_shapes = [_]ReduceShape{
    .{ .name = "router", .k = width, .n = experts },
    // The `ssm_alpha` and `ssm_beta` matrices of Bonsai-27B, the F32 gates of the Qwen family.
    .{ .name = "gdn_gate", .k = 5120, .n = 48 },
};
const reduce_k_max: u32 = 5120;
const reduce_n_max: u32 = experts;

comptime {
    for (reduce_shapes) |s| {
        std.debug.assert(s.k <= reduce_k_max);
        std.debug.assert(s.n <= reduce_n_max);
    }
}

/// The rows of the prefill line: one chunk of the fused runner.
const prefill_rows: u32 = 128;

/// The first rows of the prefill line that also run as a step of one row.
const alone_rows: u32 = 2;

/// The f64 sum checks every `exact_stride` output of a pair.
const exact_stride: u32 = 7;

/// The weight copies of one linear hold at least this many bytes, four times a 128 MiB last-level
/// cache, so a run finds its weights out of that cache.
const rotate_bytes: u64 = 512 << 20;
pub const copies_max: u32 = 8;

/// The output sets of the decode sweep.
const sets_sweep = [_]u32{ 1, 2, 4, 8 };

/// The SiTU limits of the check, the values of the kernel tests.
const situ_beta: f32 = 10;
const situ_linear_beta: f32 = 12;

/// The router rows of the pick line.
const topk_rows: u32 = 1024;

/// A key of `moe_topk` and a key of `routeTopK` differ by the error of two `exp` results of the
/// device (3 + 2|z| ulp each, |z| <= 6 in the line) and two adds: under 2e-6 at a key of 1.5. So
/// a pick can flip only where the margin of the CPU keys is under twice that error.
const pick_margin_bound: f32 = 4e-6;

pub const bytes_per_mib: f64 = 1 << 20;

/// The bindings of the widest grouped kernel, the Q6_K frame form.
pub const bindings_max = 14;

/// The steps of the study: one prefill chunk, and a chunk of 16 rows, about one pair for each
/// group slot.
const study_steps = [_]u32{ prefill_rows, 16 };

/// The width of the study line with no tail unit: 64 code words, so each lane of the 2 segments
/// of the down shape takes one.
const study_k_even: u32 = 1024;

/// The study forms, in the order of `kernels.study_q2_down_spvs`.
const study_forms = [_][]const u8{ "rows_named", "all_named", "late_levels", "outer_outputs" };

/// The push range of `LinearGroup`: the seven words of its push constants.
pub const group_push_bytes: u32 = 7 * @sizeOf(u32);

/// The push block of `moe_groups.comp`: pairs, experts, and ids_off.
const groups_push_bytes: u32 = 3 * @sizeOf(u32);

/// The pick groups of a chain: disjoint sets of `used` experts.
const chain_groups_max: u32 = experts_max / used;

/// The grouped expert linears of Inkling-2-Mini, then the K-quant expert linears of Qwen4.
pub const linears = [_]Linear{
    .{ .name = "gate_up", .kind = .iq2_xxs_situ, .k = width, .n = 2 * expert_width },
    .{ .name = "down", .kind = .iq4_nl, .k = expert_width, .n = width },
    .{ .name = "down", .kind = .q2_0, .k = expert_width, .n = width },
    qwen4Linear("gate_up", .q4_k_swiglu, qwen4_width, 2 * qwen4_expert_width),
    qwen4Linear("gate_up", .q5_k_swiglu, qwen4_width, 2 * qwen4_expert_width),
    qwen4Linear("down", .q5_k, qwen4_expert_width, qwen4_width),
    qwen4Linear("down", .q6_k, qwen4_expert_width, qwen4_width),
};

comptime {
    for (linears) |linear| {
        std.debug.assert(linear.experts <= experts_max);
        std.debug.assert(linear.k <= width);
    }
}

// -- types ------------------------------------------------------------------

/// The flags of `gpu-selftest moe`.
pub const Options = struct {
    repeat: u32,
    seed: u64,
    /// The study that runs in place of the check: `q2down`, `kq`, or `kqchunk`.
    study: ?[]const u8 = null,
    /// Write the ISA of the study blobs to this directory, and run no dispatch. With no study,
    /// write the ISA of the production blobs.
    dump_isa: ?[]const u8 = null,
    /// The dispatches of a chain line, 1 to `rate_mod.chain_max`. 0 prints no chain fields.
    chain: u32 = 0,
};

const Kind = enum { q2_0, iq4_nl, iq2_xxs_situ, q4_k_swiglu, q5_k_swiglu, q5_k, q6_k };

/// One grouped expert linear: `n` outputs of `k` inputs per expert.
const Linear = struct {
    name: []const u8,
    kind: Kind,
    k: u32,
    n: u32,
    experts: u32 = experts,

    fn gateUp(self: Linear) bool {
        return switch (self.kind) {
            .iq2_xxs_situ, .q4_k_swiglu, .q5_k_swiglu => true,
            .q2_0, .iq4_nl, .q5_k, .q6_k => false,
        };
    }

    /// The outputs of one pair: n raw outputs, or n / 2 acts under SiTU.
    pub fn pairWidth(self: Linear) u32 {
        return if (self.gateUp()) self.n / 2 else self.n;
    }

    /// The file bytes of one expert row.
    pub fn rowBytes(self: Linear) u64 {
        return @as(u64, self.k) / blockValues(self.kind) * blockBytes(self.kind);
    }

    /// The file bytes of every expert matrix.
    fn weightBytes(self: Linear) u64 {
        return @as(u64, self.experts) * self.n * self.rowBytes();
    }
};

/// The groups of one step on the host: the CPU arrays of `ExpertGroups`, and the used list.
pub const Groups = struct {
    offsets_store: [experts_max + 1]u32,
    order: [prefill_rows * used]u32,
    used_store: [experts_max + 1]u32,
    pairs: u32,
    experts: u32,

    pub fn init(ids: []const u32, expert_count: u32) Groups {
        std.debug.assert(ids.len >= 1);
        std.debug.assert(ids.len <= prefill_rows * used);
        std.debug.assert(expert_count >= 1);
        std.debug.assert(expert_count <= experts_max);
        var g: Groups = undefined;
        g.pairs = @intCast(ids.len);
        g.experts = expert_count;
        const offs = g.offsets_store[0 .. expert_count + 1];
        const groups = moe.ExpertGroups.init(ids, offs, g.order[0..ids.len]);
        var count: u32 = 0;
        @memset(&g.used_store, 0);
        for (0..expert_count) |e| {
            if (groups.pairs(@intCast(e)).len == 0) continue;

            g.used_store[1 + count] = @intCast(e);
            count += 1;
        }
        g.used_store[0] = count;
        return g;
    }

    fn offsets(self: *const Groups) []const u32 {
        return self.offsets_store[0 .. self.experts + 1];
    }

    fn usedList(self: *const Groups) []const u32 {
        return self.used_store[0 .. self.experts + 1];
    }

    /// The expert matrix bytes that a step reads: each used expert once for each chunk.
    pub fn readBytes(self: *const Groups, row_bytes: u64, n: u32, chunk_rows: u32) u64 {
        const offs = self.offsets();
        var bytes: u64 = 0;
        for (0..self.experts) |e| {
            const count = offs[e + 1] - offs[e];
            const chunks = std.math.divCeil(u32, count, chunk_rows) catch unreachable;
            bytes += @as(u64, chunks) * n * row_bytes;
        }
        return bytes;
    }
};

/// Gives `recordInto` of the grouped kernel the argument form of the rate harness.
pub const GroupRecorder = struct {
    kernel: *const kernels.LinearGroup,

    pub fn recordInto(
        self: *GroupRecorder,
        cb: vk.CommandBuffer,
        set: vk.DescriptorSet,
        shape: kernels.LinearGroup.Shape,
    ) void {
        self.kernel.recordInto(cb, set, shape);
    }
};

/// Gives `recordRows` of the reduce kernel the name that the rate harness calls.
const ReduceRecorder = struct {
    kernel: *kernels.LinearReduce,

    pub fn recordInto(
        self: *ReduceRecorder,
        cb: vk.CommandBuffer,
        set: vk.DescriptorSet,
        k: u32,
        n: u32,
        rows: u32,
    ) void {
        self.kernel.recordRows(cb, set, k, n, rows);
    }
};

/// The host data and the device weight copies of one linear from one seed, and its buffers. The
/// fill draws the weight, the input, and the picks, in this order.
pub const Setup = struct {
    linear: Linear,
    host: []u8,
    input: []f32,
    ids: []u32,
    /// The first `copies` entries hold a weight.
    weights: [copies_max]Weight,
    copies: u32,
    b: Buffers,

    pub fn init(
        ctx: context.Context,
        ctxp: *const vulkan_ctx.Context,
        rate: *rate_mod.Rate,
        linear: Linear,
        seed: u64,
    ) !Setup {
        const pairs_max = prefill_rows * used;
        var setup: Setup = .{
            .linear = linear,
            .host = &.{},
            .input = &.{},
            .ids = &.{},
            .weights = undefined,
            .copies = 0,
            .b = .{
                .input = .{ .ctx = ctxp },
                .output = .{ .ctx = ctxp },
                .offsets = .{ .ctx = ctxp },
                .order = .{ .ctx = ctxp },
                .used_list = .{ .ctx = ctxp },
            },
        };
        errdefer setup.deinit(ctx.gpa);

        var prng: std.Random.DefaultPrng = .init(seed);
        const random = prng.random();
        setup.host = try ctx.gpa.alloc(u8, linear.weightBytes());
        fillWeight(random, linear.kind, setup.host);
        const input_rows: u32 = if (linear.gateUp()) prefill_rows else pairs_max;
        setup.input = try ctx.gpa.alloc(f32, @as(usize, input_rows) * linear.k);
        for (setup.input) |*x| {
            x.* = random.float(f32) * 2 - 1;
        }
        setup.ids = try ctx.gpa.alloc(u32, pairs_max);
        fillIds(random, setup.ids, linear.experts);

        const copies = copyCount(linear.weightBytes());
        const rows_all = linear.experts * linear.n;
        const host = setup.host;
        while (setup.copies < copies) : (setup.copies += 1) {
            setup.weights[setup.copies] = switch (linear.kind) {
                .q2_0 => .{ .q2_0 = try kernels.Q80Weight.initQ20(ctxp, host, linear.k, rows_all) },
                .iq4_nl => .{ .planes = try .initOwned(ctxp, .iq4_nl, host, linear.k, rows_all) },
                .iq2_xxs_situ => .{
                    .planes = try .initOwned(ctxp, .iq2_xxs, host, linear.k, rows_all),
                },
                .q4_k_swiglu, .q5_k_swiglu, .q5_k, .q6_k => .{
                    .frames = try .init(ctxp, rate, linear, host),
                },
            };
        }

        const b = &setup.b;
        try b.input.ensure(setup.input.len * @sizeOf(f32));
        try b.output.ensure(@as(u64, pairs_max) * linear.pairWidth() * @sizeOf(f32));
        try b.offsets.ensure((linear.experts + 1) * @sizeOf(u32));
        try b.order.ensure(pairs_max * @sizeOf(u32));
        try b.used_list.ensure((linear.experts + 1) * @sizeOf(u32));
        try rate.upload(&b.input, @ptrCast(setup.input));
        return setup;
    }

    pub fn deinit(self: *Setup, gpa: std.mem.Allocator) void {
        self.b.deinit();
        for (self.weights[0..self.copies]) |*wt| {
            wt.deinit();
        }
        gpa.free(self.ids);
        gpa.free(self.input);
        gpa.free(self.host);
    }

    /// The bindings of each weight copy for `kernel`, in `store`.
    pub fn copyInfos(
        self: *const Setup,
        kernel: *const kernels.LinearGroup,
        store: *[copies_max][bindings_max]vk.DescriptorBufferInfo,
        out: *[copies_max][]const vk.DescriptorBufferInfo,
    ) []const []const vk.DescriptorBufferInfo {
        for (self.weights[0..self.copies], 0..) |*wt, i| {
            out[i] = bindingsOf(kernel, wt, self.b.views(), &store[i]);
        }
        return out[0..self.copies];
    }
};

/// One form of the study: its label in the lines, its quant, and the rows of the blob that runs a
/// chunk of 8 or more rows. A form with `short` also runs the steps under `prefill_rows` rows.
const StudyForm = struct {
    label: []const u8,
    quant: kernels.LinearGroup.Quant,
    blob_rows: u32,
    short: bool,
};

/// The values of one study line.
const StudyLine = struct {
    label: []const u8,
    shape: kernels.LinearGroup.Shape,
    blob_rows: u32,
    bytes: u64,
    copies: u32,
    rates: rate_mod.Rates,
    err: f64,
    /// Null on the line of the reference form.
    prod_diffs: ?u32,
    one_diffs: u32,
    ok: bool,
};

/// One blob of the study dump: its label, its SPIR-V, and its bindings.
const IsaBlob = struct {
    label: []const u8,
    spv: []align(@alignOf(u32)) const u8,
    bindings: u32,
};

/// The bit compare of one line: its name and the outputs that differ.
const Bits = struct {
    name: []const u8,
    diffs: u32,
};

/// The device weight of one copy. A frame weight holds every expert in a device frame.
const Weight = union(enum) {
    q2_0: kernels.Q80Weight,
    planes: kernels.PlaneWeight,
    frames: Frames,

    fn deinit(self: *Weight) void {
        switch (self.*) {
            .q2_0 => |*w| w.deinit(),
            .planes => |*w| w.deinit(),
            .frames => |*f| f.deinit(),
        }
    }
};

/// The frames of one copy at D = E: the experts in boot order in one device weight, and the
/// frame table of the layer.
const Frames = struct {
    planes: kernels.PlaneWeight,
    table: kernels.DeviceBuffer,

    fn init(
        ctxp: *const vulkan_ctx.Context,
        rate: *rate_mod.Rate,
        linear: Linear,
        host: []const u8,
    ) !Frames {
        const form = quantOf(linear.kind).planeForm().?;
        const rows_all = linear.experts * linear.n;
        var planes: kernels.PlaneWeight = try .initOwned(ctxp, form, host, linear.k, rows_all);
        errdefer planes.deinit();

        var words: [experts_max + 1]u32 = undefined;
        words[0] = linear.experts;
        for (words[1..][0..linear.experts], 0..) |*word, e| {
            word.* = @intCast(e);
        }
        var table: kernels.DeviceBuffer = .{ .ctx = ctxp };
        errdefer table.deinit();
        try table.ensure((linear.experts + 1) * @sizeOf(u32));
        try rate.upload(&table, words[0 .. linear.experts + 1]);
        return .{ .planes = planes, .table = table };
    }

    fn deinit(self: *Frames) void {
        self.table.deinit();
        self.planes.deinit();
    }
};

/// The device buffers of one linear: the input, the output, and the group arrays.
const Buffers = struct {
    input: kernels.DeviceBuffer,
    output: kernels.DeviceBuffer,
    offsets: kernels.DeviceBuffer,
    order: kernels.DeviceBuffer,
    used_list: kernels.DeviceBuffer,

    fn deinit(self: *Buffers) void {
        self.used_list.deinit();
        self.order.deinit();
        self.offsets.deinit();
        self.output.deinit();
        self.input.deinit();
    }

    pub fn upload(self: *Buffers, rate: *rate_mod.Rate, g: *const Groups) !void {
        try rate.upload(&self.offsets, g.offsets());
        try rate.upload(&self.order, g.order[0..g.pairs]);
        try rate.upload(&self.used_list, g.usedList());
    }

    fn views(self: *const Buffers) GroupViews {
        return .{
            .input = whole(&self.input),
            .output = whole(&self.output),
            .offsets = whole(&self.offsets),
            .order = whole(&self.order),
            .used_list = whole(&self.used_list),
        };
    }
};

/// The buffer views of one dispatch beside its weight: the input, the output, and the group
/// arrays.
const GroupViews = struct {
    input: vk.DescriptorBufferInfo,
    output: vk.DescriptorBufferInfo,
    offsets: vk.DescriptorBufferInfo,
    order: vk.DescriptorBufferInfo,
    used_list: vk.DescriptorBufferInfo,
};

/// The weight copy and the pick group of each dispatch of a chain. Dispatch i takes group
/// i % groups of copy (i / groups) % copies.
const ChainPlan = struct {
    copy: [rate_mod.chain_max]u32,
    group: [rate_mod.chain_max]u32,
    len: u32,

    fn init(len: u32, groups: u32, copies: u32) ChainPlan {
        std.debug.assert(len >= 1 and len <= rate_mod.chain_max);
        std.debug.assert(groups >= 1 and groups <= chain_groups_max);
        std.debug.assert(copies >= 1 and copies <= copies_max);
        if (len >= 2) std.debug.assert(groups >= 2);
        var plan: ChainPlan = .{ .copy = undefined, .group = undefined, .len = len };
        for (plan.copy[0..len], plan.group[0..len], 0..) |*c, *g, i| {
            g.* = @intCast(i % groups);
            c.* = @intCast((i / groups) % copies);
        }
        return plan;
    }
};

/// What a chain reads: the dispatches that read an expert matrix that the dispatch before read,
/// and the distinct expert matrices of the whole chain.
pub const ChainReads = struct {
    reuse: u32,
    distinct: u32,
};

/// The device side of the chain lines of one linear: the picks and the group arrays of each pick
/// group, and one descriptor set for each dispatch of the plan.
pub const ChainBench = struct {
    ctxp: *const vulkan_ctx.Context,
    /// A permutation of the experts. Group g picks the `used` experts at `g * used`.
    picks: [experts_max]u32,
    groups: u32,
    group_buffers: [chain_groups_max]GroupBuffers,
    /// The first `made` entries of `group_buffers` hold buffers.
    made: u32,
    pool: vk.DescriptorPool,
    sets: [rate_mod.chain_max]vk.DescriptorSet,
    plan: ChainPlan,

    const GroupBuffers = struct {
        offsets: kernels.DeviceBuffer,
        order: kernels.DeviceBuffer,
        used_list: kernels.DeviceBuffer,

        fn deinit(self: *GroupBuffers) void {
            self.used_list.deinit();
            self.order.deinit();
            self.offsets.deinit();
        }
    };

    pub fn init(
        ctxp: *const vulkan_ctx.Context,
        rate: *rate_mod.Rate,
        setup: *const Setup,
        kernel: *const kernels.LinearGroup,
        len: u32,
        seed: u64,
    ) !ChainBench {
        std.debug.assert(len >= 1 and len <= rate_mod.chain_max);
        const linear = setup.linear;
        var bench: ChainBench = .{
            .ctxp = ctxp,
            .picks = undefined,
            .groups = @min(linear.experts / used, len),
            .group_buffers = undefined,
            .made = 0,
            .pool = .null_handle,
            .sets = undefined,
            .plan = undefined,
        };
        errdefer bench.deinit();

        var prng: std.Random.DefaultPrng = .init(seed);
        const all = bench.picks[0..linear.experts];
        for (all, 0..) |*e, i| {
            e.* = @intCast(i);
        }
        prng.random().shuffle(u32, all);

        while (bench.made < bench.groups) {
            const g = bench.made;
            const gb = &bench.group_buffers[g];
            gb.* = .{
                .offsets = .{ .ctx = ctxp },
                .order = .{ .ctx = ctxp },
                .used_list = .{ .ctx = ctxp },
            };
            bench.made += 1;
            const groups: Groups = .init(bench.groupPicks(g), linear.experts);
            try gb.offsets.ensure((linear.experts + 1) * @sizeOf(u32));
            try gb.order.ensure(used * @sizeOf(u32));
            try gb.used_list.ensure((linear.experts + 1) * @sizeOf(u32));
            try rate.upload(&gb.offsets, groups.offsets());
            try rate.upload(&gb.order, groups.order[0..groups.pairs]);
            try rate.upload(&gb.used_list, groups.usedList());
        }

        const sizes = [_]vk.DescriptorPoolSize{.{
            .type = .storage_buffer,
            .descriptor_count = rate_mod.chain_max * bindings_max,
        }};
        const pool_info: vk.DescriptorPoolCreateInfo = .{
            .max_sets = rate_mod.chain_max,
            .pool_size_count = sizes.len,
            .p_pool_sizes = &sizes,
        };
        bench.pool = try ctxp.vkd.createDescriptorPool(ctxp.device, &pool_info, null);
        const layouts = [_]vk.DescriptorSetLayout{kernel.setLayout()} ** rate_mod.chain_max;
        const set_info: vk.DescriptorSetAllocateInfo = .{
            .descriptor_pool = bench.pool,
            .descriptor_set_count = len,
            .p_set_layouts = &layouts,
        };
        try ctxp.vkd.allocateDescriptorSets(ctxp.device, &set_info, &bench.sets);

        bench.plan = .init(len, bench.groups, setup.copies);
        for (bench.sets[0..len], 0..) |set, i| {
            var store: [bindings_max]vk.DescriptorBufferInfo = undefined;
            const infos = bench.dispatchInfos(setup, kernel, @intCast(i), &store);
            kernels.updateStorageBindings(ctxp, set, infos);
        }
        return bench;
    }

    pub fn deinit(self: *ChainBench) void {
        if (self.pool != .null_handle) {
            self.ctxp.vkd.destroyDescriptorPool(self.ctxp.device, self.pool, null);
        }
        for (self.group_buffers[0..self.made]) |*gb| {
            gb.deinit();
        }
    }

    fn groupPicks(self: *const ChainBench, g: u32) []const u32 {
        std.debug.assert(g < self.groups);
        return self.picks[g * used ..][0..used];
    }

    /// The bindings of dispatch `i` of the plan.
    fn dispatchInfos(
        self: *const ChainBench,
        setup: *const Setup,
        kernel: *const kernels.LinearGroup,
        i: u32,
        store: *[bindings_max]vk.DescriptorBufferInfo,
    ) []const vk.DescriptorBufferInfo {
        std.debug.assert(i < self.plan.len);
        const gb = &self.group_buffers[self.plan.group[i]];
        const views: GroupViews = .{
            .input = whole(&setup.b.input),
            .output = whole(&setup.b.output),
            .offsets = whole(&gb.offsets),
            .order = whole(&gb.order),
            .used_list = whole(&gb.used_list),
        };
        return bindingsOf(kernel, &setup.weights[self.plan.copy[i]], views, store);
    }

    fn reads(self: *const ChainBench, experts_count: u32) ChainReads {
        return chainReads(&self.plan, self.picks[0 .. self.groups * used], experts_count);
    }
};

/// A chain of one grouped kernel over the sets of a plan, a barrier after each dispatch.
const GroupChain = struct {
    kernel: *const kernels.LinearGroup,
    shape: kernels.LinearGroup.Shape,
    sets: []const vk.DescriptorSet,

    pub fn recordChain(self: GroupChain, cb: vk.CommandBuffer) void {
        for (self.sets) |set| {
            self.kernel.recordInto(cb, set, self.shape);
            rate_mod.barrierShader(self.kernel.ctx, cb);
        }
    }
};

/// The chain fields of one line.
pub const ChainLine = struct {
    len: u32,
    spread: rate_mod.Spread,
    bytes: u64,
    reads: ChainReads,
    bits_vs_lone: u32,
    err: f64,
};

/// One production blob of the dump: the name of its blob, its SPIR-V, and the bindings and the
/// push range of its kernel.
const ProdBlob = struct {
    label: []const u8,
    spv: []align(@alignOf(u32)) const u8,
    bindings: u32,
    push_bytes: u32,
};

// -- api --------------------------------------------------------------------

/// Run the expert lines, the router lines, and the pick line.
pub fn moeCheck(ctx: context.Context, opts: Options) !void {
    const w = &ctx.stdout.interface;
    const args = zigferencer.cli.args;
    if (opts.repeat < 1 or opts.repeat > rate_mod.repeat_max) {
        return args.fail(ctx.io, "--repeat must be 1..{d}", .{rate_mod.repeat_max});
    }

    const kq = if (opts.study) |name| std.mem.eql(u8, name, "kq") else false;
    const kq_chunk = if (opts.study) |name| std.mem.eql(u8, name, "kqchunk") else false;
    if (opts.study) |name| {
        if (!kq and !kq_chunk and !std.mem.eql(u8, name, "q2down")) {
            const text = "unknown study '{s}' (expected q2down, kq, or kqchunk)";
            return args.fail(ctx.io, text, .{name});
        }
    }
    if (opts.chain > rate_mod.chain_max) {
        return args.fail(ctx.io, "--chain must be 0..{d}", .{rate_mod.chain_max});
    }

    var options = ctx.vk_options;
    if (opts.dump_isa != null) {
        options.pipeline_stats = true;
    }
    const ctxp = try ctx.arena.create(vulkan_ctx.Context);
    ctxp.* = try vulkan_ctx.Context.init(ctx.arena, options);
    defer ctxp.deinit();

    _ = try gpu_selftest_roof.printDevice(ctx, ctxp);
    if (opts.dump_isa) |dir_path| {
        if (opts.study == null) return dumpProduction(ctx, ctxp, dir_path);
        if (kq) return gpu_selftest_kq.dump(ctx, ctxp, dir_path);
        if (kq_chunk) return gpu_selftest_kq_chunk.dump(ctx, ctxp, dir_path);
        return dumpQ2Down(ctx, ctxp, dir_path);
    }

    const rate = try ctx.arena.create(rate_mod.Rate);
    rate.* = try rate_mod.Rate.init(ctxp);
    defer rate.deinit();

    try w.print("moe seed={d} repeat={d} chain={d} experts={d} used={d} prefill_rows={d}\n", .{
        opts.seed,
        opts.repeat,
        opts.chain,
        experts,
        used,
        prefill_rows,
    });
    try w.flush();
    var bad: u32 = 0;
    if (kq) {
        bad += try gpu_selftest_kq.run(ctx, ctxp, rate, opts);
    } else if (kq_chunk) {
        bad += try gpu_selftest_kq_chunk.run(ctx, ctxp, rate, opts);
    } else if (opts.study != null) {
        bad += try runQ2Down(ctx, ctxp, rate, opts);
    } else {
        for (linears, 0..) |linear, i| {
            bad += try runLinear(ctx, ctxp, rate, linear, opts.seed +% i, opts);
        }
        for (reduce_shapes, 0..) |shape, i| {
            const seed = opts.seed +% linears.len +% i;
            bad += try runReduce(ctx, ctxp, rate, shape, seed, opts.repeat);
        }
        bad += try runTopK(ctx, ctxp, opts.seed +% linears.len +% reduce_shapes.len);
    }

    try w.print("moe RESULT: {s} (lines that fail the check: {d})\n", .{
        if (bad == 0) "PASS" else "FAIL",
        bad,
    });
    try w.flush();
    if (bad != 0) return error.MoeCheckFailed;
}

/// The values of one weight block of `kind`.
pub fn blockValues(kind: Kind) u32 {
    return switch (kind) {
        .q2_0 => 64,
        .iq4_nl => 32,
        .iq2_xxs_situ, .q4_k_swiglu, .q5_k_swiglu, .q5_k, .q6_k => 256,
    };
}

/// The file bytes of one weight block of `kind`.
pub fn blockBytes(kind: Kind) u32 {
    return switch (kind) {
        .q2_0 => 18,
        .iq4_nl => 18,
        .iq2_xxs_situ => 66,
        .q4_k_swiglu => 144,
        .q5_k_swiglu, .q5_k => 176,
        .q6_k => 210,
    };
}

/// The f64 value of element i of one expert row of file bytes.
pub fn weightValue(kind: Kind, row: []const u8, i: usize) f64 {
    const values = blockValues(kind);
    const block = row[i / values * blockBytes(kind) ..];
    return switch (kind) {
        .q2_0 => blk: {
            const scale: f16 = @bitCast(std.mem.readInt(u16, block[0..2], .little));
            const e = i % values;
            const code: u2 = @truncate(block[2 + e / 4] >> @intCast(2 * (e % 4)));
            break :blk @as(f64, scale) * @as(f64, @floatFromInt(@as(i32, code) - 1));
        },
        .iq4_nl => quant_decode.iq4NlValue(block[0..18], i % values),
        .iq2_xxs_situ => quant_decode.iq2XxsValue(block[0..66], i % values),
        .q4_k_swiglu => quant_decode.q4kValue(block[0..144], i % values),
        .q5_k_swiglu, .q5_k => quant_decode.q5kValue(block[0..176], i % values),
        .q6_k => q6kValue(block[0..210], i % values),
    };
}

/// The value of Q6_K element `i` of one block, at the place of `q6kPlaceOf`.
pub fn q6kValue(block: *const [210]u8, i: usize) f64 {
    std.debug.assert(i < 256);
    const place = naive.q6kPlaceOf(i);
    const low = (block[place.ql_byte] >> (@as(u3, place.ql_nibble) * 4)) & 0x0F;
    const high = (block[128 + @as(usize, place.qh_byte)] >> place.qh_shift) & 3;
    const level: i32 = @as(i32, low | (high << 4)) - 32;
    const scale: i8 = @bitCast(block[192 + @as(usize, place.scale)]);
    const d: f16 = @bitCast(std.mem.readInt(u16, block[208..210], .little));
    return @as(f64, d) * @as(f64, @floatFromInt(scale)) * @as(f64, @floatFromInt(level));
}

/// SwiGLU of one gate and up pair in f64.
pub fn swigluExact(gate: f64, up: f64) f64 {
    return gate / (1 + @exp(-gate)) * up;
}

/// SiTU of one gate and up pair in f64.
pub fn situExact(gate: f64, up: f64) f64 {
    const beta: f64 = situ_beta;
    const lin: f64 = situ_linear_beta;
    return beta * std.math.tanh(gate / beta) / (1 + @exp(-gate)) * (lin * std.math.tanh(up / lin));
}

/// The margin of the picks of one row of keys: the key of pick `k` less the key of pick k + 1.
pub fn pickMargin(keys: []const f32, k: u32, scratch: []f32) f32 {
    std.debug.assert(k >= 1);
    std.debug.assert(k < keys.len);
    std.debug.assert(scratch.len == keys.len);
    @memcpy(scratch, keys);
    std.mem.sort(f32, scratch, {}, std.sort.desc(f32));
    return scratch[k - 1] - scratch[k];
}

/// The largest error of the checked outputs of `pairs` pairs against their f64 sums. Past the
/// first `alone_rows` rows, a SwiGLU output counts only its error past the floor of
/// `swigluPastFloor`.
pub fn exactError(
    linear: Linear,
    host: []const u8,
    ids: []const u32,
    input: []const f32,
    words: []const u32,
    pairs: u32,
) f64 {
    const k = linear.k;
    const pw = linear.pairWidth();
    std.debug.assert(pairs >= 1);
    std.debug.assert(pairs <= ids.len);
    std.debug.assert(words.len >= @as(usize, pairs) * pw);
    const swiglu = linear.kind == .q4_k_swiglu or linear.kind == .q5_k_swiglu;
    // More rows reach more gates far below 0, where the f32 `exp` overflows and the result is 0.
    const floored = swiglu and pairs > alone_rows * used;
    var rel_max: f64 = 0;
    for (0..pairs) |p| {
        const in_row = if (linear.gateUp()) p / used else p;
        const x = input[in_row * k ..][0..k];
        var scale_max: f64 = 0;
        var err_max: f64 = 0;
        var c: u32 = 0;
        while (c < pw) : (c += exact_stride) {
            const sum = rowSum(linear, host, ids[p], c, x);
            const up_at = linear.n / 2 + c;
            const up = if (linear.gateUp()) rowSum(linear, host, ids[p], up_at, x) else 0;
            const want = if (linear.gateUp()) activationExact(linear.kind, sum, up) else sum;
            const got: f32 = @bitCast(words[p * pw + c]);
            scale_max = @max(scale_max, @abs(want));
            const err = if (floored) swigluPastFloor(sum, up, got) else @abs(@as(f64, got) - want);
            err_max = @max(err_max, err);
        }
        if (scale_max > 0) {
            rel_max = @max(rel_max, err_max / scale_max);
        }
    }
    return rel_max;
}

/// The shape of `linear` at `rows` rows. Null `sets` takes the rule count of output sets.
pub fn shapeOf(linear: Linear, rows: u32, sets: ?u32) kernels.LinearGroup.Shape {
    return .{
        .k = linear.k,
        .n = linear.n,
        .experts = linear.experts,
        .rows = rows,
        .used = used,
        .pair_div = if (linear.gateUp()) used else 1,
        .beta = situ_beta,
        .linear_beta = situ_linear_beta,
        .group_sets = sets,
    };
}

/// The chain fields of one decode line: the chain time, and the output of the chain against a
/// lone dispatch of its last group and against the f64 sums. `lone` takes the words of one step,
/// and `blank` holds as many words for the `want` of the lone run.
pub fn chainLine(
    rate: *rate_mod.Rate,
    setup: *const Setup,
    kernel: *const kernels.LinearGroup,
    bench: *const ChainBench,
    shape: kernels.LinearGroup.Shape,
    lone_set: vk.DescriptorSet,
    lone: []u32,
    blank: []const u32,
    repeat: u32,
) !ChainLine {
    const linear = setup.linear;
    const plan = &bench.plan;
    std.debug.assert(shape.rows == 1);
    std.debug.assert(lone.len == used * linear.pairWidth());
    std.debug.assert(blank.len == lone.len);
    const sets = bench.sets[0..plan.len];
    const chain: GroupChain = .{ .kernel = kernel, .shape = shape, .sets = sets };
    const spread = try rate.timeChain(chain, plan.len, repeat);

    const last = plan.len - 1;
    var store: [bindings_max]vk.DescriptorBufferInfo = undefined;
    const infos = bench.dispatchInfos(setup, kernel, last, &store);
    var recorder: GroupRecorder = .{ .kernel = kernel };
    const one = try rate.check(&recorder, .{shape}, lone_set, infos, &setup.b.output, blank);
    @memcpy(lone, one.words);

    const words = try rate.checkChain(chain, &setup.b.output, lone.len);
    const picks = bench.groupPicks(plan.group[last]);
    const reads = bench.reads(linear.experts);
    const row_bytes = @as(u64, linear.n) * linear.rowBytes();
    return .{
        .len = plan.len,
        .spread = spread,
        .bytes = reads.distinct * row_bytes,
        .reads = reads,
        .bits_vs_lone = rate_mod.bitDiff(lone, words).count,
        .err = exactError(linear, setup.host, picks, setup.input, words, used),
    };
}

// -- helpers ----------------------------------------------------------------

/// The reads of `plan`, where group g picks `picks[g * used ..][0..used]` of `experts_count`.
fn chainReads(plan: *const ChainPlan, picks: []const u32, experts_count: u32) ChainReads {
    std.debug.assert(plan.len >= 1 and plan.len <= rate_mod.chain_max);
    std.debug.assert(picks.len % used == 0);
    std.debug.assert(experts_count <= experts_max);
    var seen: std.StaticBitSet(copies_max * experts_max) = .initEmpty();
    var reads: ChainReads = .{ .reuse = 0, .distinct = 0 };
    for (0..plan.len) |i| {
        const group = picks[plan.group[i] * used ..][0..used];
        for (group) |e| {
            std.debug.assert(e < experts_count);
            const at = plan.copy[i] * experts_max + e;
            reads.distinct += @intFromBool(!seen.isSet(at));
            seen.set(at);
        }
        if (i == 0) continue;
        if (plan.copy[i] != plan.copy[i - 1]) continue;

        const before = picks[plan.group[i - 1] * used ..][0..used];
        for (group) |e| {
            if (std.mem.indexOfScalar(u32, before, e) == null) continue;

            reads.reuse += 1;
            break;
        }
    }
    return reads;
}

/// Pick `used` distinct experts of `expert_count` for each row.
fn fillIds(random: std.Random, ids: []u32, expert_count: u32) void {
    std.debug.assert(ids.len % used == 0);
    std.debug.assert(expert_count >= used);
    for (0..ids.len / used) |row| {
        const picks = ids[row * used ..][0..used];
        for (picks, 0..) |*id, i| {
            pick: while (true) {
                id.* = random.uintLessThan(u32, expert_count);
                for (picks[0..i]) |other| {
                    if (other == id.*) continue :pick;
                }
                break;
            }
        }
    }
}

/// Fill a weight: random code bytes, and an f16 scale in [0.005, 0.025) in the d field of each
/// block. A Q4_K or Q5_K block also takes an f16 dmin in [0.001, 0.011).
fn fillWeight(random: std.Random, kind: Kind, bytes: []u8) void {
    const block_bytes = blockBytes(kind);
    std.debug.assert(bytes.len % block_bytes == 0);
    random.bytes(bytes);
    const d_at: usize = if (kind == .q6_k) 208 else 0;
    for (0..bytes.len / block_bytes) |b| {
        const block = bytes[b * block_bytes ..][0..block_bytes];
        const scale: f16 = @floatCast(0.005 + 0.02 * random.float(f32));
        std.mem.writeInt(u16, block[d_at..][0..2], @bitCast(scale), .little);
        switch (kind) {
            .q4_k_swiglu, .q5_k_swiglu, .q5_k => {
                const dmin: f16 = @floatCast(0.001 + 0.01 * random.float(f32));
                std.mem.writeInt(u16, block[2..4], @bitCast(dmin), .little);
            },
            .q2_0, .iq4_nl, .iq2_xxs_situ, .q6_k => {},
        }
    }
}

fn quantOf(kind: Kind) kernels.LinearGroup.Quant {
    return switch (kind) {
        .q2_0 => kernels.LinearGroup.Quant.q2_0,
        .iq4_nl => kernels.LinearGroup.Quant.iq4_nl,
        .iq2_xxs_situ => kernels.LinearGroup.Quant.iq2_xxs_situ,
        .q4_k_swiglu => kernels.LinearGroup.Quant.q4_k_swiglu_frames,
        .q5_k_swiglu => kernels.LinearGroup.Quant.q5_k_swiglu_frames,
        .q5_k => kernels.LinearGroup.Quant.q5_k_frames,
        .q6_k => kernels.LinearGroup.Quant.q6_k_frames,
    };
}

/// The activation of a gate and up pair of `kind` in f64.
fn activationExact(kind: Kind, gate: f64, up: f64) f64 {
    return if (kind == .iq2_xxs_situ) situExact(gate, up) else swigluExact(gate, up);
}

/// The error of `got` against the exact SwiGLU of `gate` and `up`, less the error of the f32
/// SwiGLU of the rounded gate and up. No f32 result can be nearer than that floor. The f32 steps
/// follow the order of `swiglu` of the blobs.
fn swigluPastFloor(gate: f64, up: f64, got: f32) f64 {
    const want = swigluExact(gate, up);
    const g: f32 = @floatCast(gate);
    const u: f32 = @floatCast(up);
    const act = g / (1 + @exp(-g)) * u;
    const floor = @abs(@as(f64, act) - want);
    return @max(0, @abs(@as(f64, got) - want) - floor);
}

/// The f64 sum of output row j of expert e over one input row.
fn rowSum(linear: Linear, host: []const u8, e: u32, j: u32, x: []const f32) f64 {
    const stride = linear.rowBytes();
    const row = host[(@as(u64, e) * linear.n + j) * stride ..][0..stride];
    var sum: f64 = 0;
    for (x, 0..) |v, i| {
        sum += @as(f64, v) * weightValue(linear.kind, row, i);
    }
    return sum;
}

/// The bindings of one copy in the order of the kernel: the input, the weight views, the output,
/// the offsets, the order, the used list, and the table of an IQ quant. A frame weight then
/// binds the host views and the frame table.
fn bindingsOf(
    kernel: *const kernels.LinearGroup,
    weight: *const Weight,
    views: GroupViews,
    out: *[bindings_max]vk.DescriptorBufferInfo,
) []const vk.DescriptorBufferInfo {
    var at: usize = 0;
    out[at] = views.input;
    at += 1;
    switch (weight.*) {
        .q2_0 => |*wt| {
            out[at] = wt.scales;
            out[at + 1] = wt.quants;
            at += 2;
        },
        .planes => |*wt| {
            for (wt.form.planeBytes(), 0..) |_, i| {
                out[at] = wt.plane(i);
                at += 1;
            }
        },
        .frames => |*f| {
            for (f.planes.form.planeBytes(), 0..) |_, i| {
                out[at] = f.planes.plane(i);
                at += 1;
            }
        },
    }
    out[at] = views.output;
    out[at + 1] = views.offsets;
    out[at + 2] = views.order;
    out[at + 3] = views.used_list;
    at += 4;
    if (kernel.tableView()) |view| {
        out[at] = view;
        at += 1;
    }
    switch (weight.*) {
        .q2_0, .planes => {},
        .frames => |*f| {
            for (f.planes.form.planeBytes(), 0..) |_, i| {
                out[at] = f.planes.plane(i);
                at += 1;
            }
            out[at] = whole(&f.table);
            at += 1;
        },
    }
    std.debug.assert(at == kernel.quant.bindings());
    return out[0..at];
}

fn whole(buffer: *const kernels.DeviceBuffer) vk.DescriptorBufferInfo {
    return .{ .buffer = buffer.buffer, .offset = 0, .range = buffer.capacity };
}

/// The lines of one linear: the decode sweep of output sets, then the prefill chunk. Returns the
/// count of the lines that fail the check.
fn runLinear(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    rate: *rate_mod.Rate,
    linear: Linear,
    seed: u64,
    opts: Options,
) !u32 {
    const repeat = opts.repeat;
    const w = &ctx.stdout.interface;
    const quant = quantOf(linear.kind);
    const pw = linear.pairWidth();
    var setup: Setup = try .init(ctx, ctxp, rate, linear, seed);
    defer setup.deinit(ctx.gpa);
    const ids = setup.ids;
    const pairs_max = prefill_rows * used;

    var kernel = try kernels.LinearGroup.init(ctxp, quant);
    defer kernel.deinit();
    const oneshot = try kernels.OneShot.init(ctxp, kernel.setLayout(), quant.bindings());
    defer oneshot.deinit(ctxp);
    const set = oneshot.desc_set;

    var info_store: [copies_max][bindings_max]vk.DescriptorBufferInfo = undefined;
    var info_slices: [copies_max][]const vk.DescriptorBufferInfo = undefined;
    const all = setup.copyInfos(&kernel, &info_store, &info_slices);
    const copies = setup.copies;
    const b = &setup.b;

    const words = try ctx.gpa.alloc(u32, @as(usize, pairs_max) * pw);
    defer ctx.gpa.free(words);
    const no_want = try ctx.gpa.alloc(u32, @as(usize, pairs_max) * pw);
    defer ctx.gpa.free(no_want);
    @memset(no_want, 0);
    var recorder: GroupRecorder = .{ .kernel = &kernel };
    const tolerance = quant.tolerance.relative;
    var bad: u32 = 0;

    var chain_bench: ?ChainBench = null;
    defer if (chain_bench) |*cb| cb.deinit();
    if (opts.chain >= 1) {
        chain_bench = try .init(ctxp, rate, &setup, &kernel, opts.chain, seed);
    }
    const lone_words = try ctx.gpa.alloc(u32, used * pw);
    defer ctx.gpa.free(lone_words);

    // Decode: the picks of row 0, so 8 slots of 1 pair.
    const decode_groups: Groups = .init(ids[0..used], linear.experts);
    try b.upload(rate, &decode_groups);
    const decode_bytes = decode_groups.readBytes(linear.rowBytes(), linear.n, 1);
    for (sets_sweep, 0..) |sets, t| {
        const shape = shapeOf(linear, 1, sets);
        const rates = try rate.time(&recorder, .{shape}, set, all, decode_bytes, repeat);
        const pairs_words = words[0 .. used * pw];
        const want = if (t == 0) no_want[0..pairs_words.len] else pairs_words;
        const run = try rate.check(&recorder, .{shape}, set, all[0], &b.output, want);
        const diffs: u32 = if (t == 0) 0 else run.diff.count;
        if (t == 0) {
            @memcpy(pairs_words, run.words);
        }
        const err = exactError(linear, setup.host, ids, setup.input, run.words, used);
        var ok = diffs == 0 and err <= tolerance;
        var chain: ?ChainLine = null;
        if (chain_bench) |*cb| {
            const blank = no_want[0..lone_words.len];
            const lone = lone_words;
            const line = try chainLine(rate, &setup, &kernel, cb, shape, set, lone, blank, repeat);
            ok = ok and line.reads.reuse == 0 and line.bits_vs_lone == 0 and line.err <= tolerance;
            chain = line;
        }
        bad += @intFromBool(!ok);
        const bits: Bits = .{ .name = "bits_vs_sets1", .diffs = diffs };
        try printLine(w, linear, shape, decode_bytes, copies, rates, err, bits, chain, ok);
    }

    // Prefill: one chunk of 128 rows at the sets of the rule.
    const prefill_groups: Groups = .init(ids, linear.experts);
    try b.upload(rate, &prefill_groups);
    const chunk = limits.span_rows_max;
    const prefill_bytes = prefill_groups.readBytes(linear.rowBytes(), linear.n, chunk);
    const shape = shapeOf(linear, prefill_rows, null);
    const rates = try rate.time(&recorder, .{shape}, set, all, prefill_bytes, repeat);
    const run = try rate.check(&recorder, .{shape}, set, all[0], &b.output, no_want);
    @memcpy(words, run.words);
    const err = exactError(linear, setup.host, ids, setup.input, words, alone_rows * used);

    const alone = try ctx.gpa.alloc(u32, alone_rows * used * pw);
    defer ctx.gpa.free(alone);
    try oneRowWords(rate, &setup, &recorder, set, all[0], alone, no_want);
    const diffs = rate_mod.bitDiff(words[0..alone.len], alone).count;

    const ok = diffs == 0 and err <= tolerance;
    bad += @intFromBool(!ok);
    const bits: Bits = .{ .name = "bits_vs_one_row", .diffs = diffs };
    try printLine(w, linear, shape, prefill_bytes, copies, rates, err, bits, null, ok);
    return bad;
}

/// The outputs of the first `alone_rows` rows, each as a step of its own: its input at row 0 and
/// its picks alone. The full input goes back to the input buffer at the end.
fn oneRowWords(
    rate: *rate_mod.Rate,
    setup: *Setup,
    recorder: *GroupRecorder,
    set: vk.DescriptorSet,
    infos: []const vk.DescriptorBufferInfo,
    alone: []u32,
    no_want: []const u32,
) !void {
    const linear = setup.linear;
    const k = linear.k;
    const pw = linear.pairWidth();
    std.debug.assert(alone.len == alone_rows * used * pw);
    std.debug.assert(no_want.len >= used * pw);
    const b = &setup.b;
    for (0..alone_rows) |row| {
        const row_ids = setup.ids[row * used ..][0..used];
        const in_rows: u32 = if (linear.gateUp()) 1 else used;
        const first_row = if (linear.gateUp()) row else row * used;
        try rate.upload(&b.input, @ptrCast(setup.input[first_row * k ..][0 .. in_rows * k]));
        const groups: Groups = .init(row_ids, linear.experts);
        try b.upload(rate, &groups);
        const one_shape = shapeOf(linear, 1, null);
        const blank = no_want[0 .. used * pw];
        const one = try rate.check(recorder, .{one_shape}, set, infos, &b.output, blank);
        @memcpy(alone[row * used * pw ..][0 .. used * pw], one.words);
    }
    try rate.upload(&b.input, @ptrCast(setup.input));
}

/// The lines of `--study q2down`. Returns the count of the lines that fail the check.
fn runQ2Down(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    rate: *rate_mod.Rate,
    opts: Options,
) !u32 {
    const rows_max = kernels.LinearGroup.rows_max;
    const prod = kernels.LinearGroup.Quant.q2_0;
    var forms: [1 + study_forms.len + rows_max]StudyForm = undefined;
    forms[0] = .{ .label = "form=prod", .quant = prod, .blob_rows = rows_max, .short = true };
    for (study_forms, kernels.study_q2_down_spvs, 1..) |name, spv, i| {
        var quant = prod;
        quant.spvs[rows_max - 1] = spv;
        const label = try std.fmt.allocPrint(ctx.arena, "form={s}", .{name});
        forms[i] = .{ .label = label, .quant = quant, .blob_rows = rows_max, .short = true };
    }
    // The blob of R rows takes the place of the blob of 8, so a chunk of 128 rows runs it.
    for (forms[1 + study_forms.len ..], 1..) |*form, rows| {
        var quant = prod;
        quant.spvs[rows_max - 1] = prod.spvs[rows - 1];
        const label = try std.fmt.allocPrint(ctx.arena, "rows_blob={d}", .{rows});
        form.* = .{ .label = label, .quant = quant, .blob_rows = @intCast(rows), .short = false };
    }

    // The down linears of `linears` keep their seeds, so the prod line reads the weights of the
    // q2_0 line of the check.
    const down = linears[2];
    const anchor = linears[1];
    comptime std.debug.assert(linears[2].kind == .q2_0);
    comptime std.debug.assert(linears[1].kind == .iq4_nl);
    const even: Linear = .{ .name = "down", .kind = .q2_0, .k = study_k_even, .n = width };
    const anchor_form: StudyForm = .{
        .label = "form=iq4_nl_rows8",
        .quant = kernels.LinearGroup.Quant.iq4_nl,
        .blob_rows = rows_max,
        .short = false,
    };
    const one_step = [_]u32{prefill_rows};
    const even_seed = opts.seed +% linears.len +% reduce_shapes.len +% 1;
    const anchor_forms = [_]StudyForm{anchor_form};
    const steps = &study_steps;
    const once = &one_step;
    const repeat = opts.repeat;

    var bad: u32 = 0;
    bad += try studyLinear(ctx, ctxp, rate, down, opts.seed +% 2, &forms, steps, repeat);
    bad += try studyLinear(ctx, ctxp, rate, even, even_seed, forms[0..1], once, repeat);
    bad += try studyLinear(ctx, ctxp, rate, anchor, opts.seed +% 1, &anchor_forms, once, repeat);
    return bad;
}

/// The study lines of one linear: each form at each step that it runs. The first form is the
/// reference of `bits_vs_prod`, and it must run every step. Returns the count of the bad lines.
fn studyLinear(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    rate: *rate_mod.Rate,
    linear: Linear,
    seed: u64,
    forms: []const StudyForm,
    steps: []const u32,
    repeat: u32,
) !u32 {
    std.debug.assert(forms.len >= 1);
    std.debug.assert(forms[0].short or steps.len == 1);
    const w = &ctx.stdout.interface;
    const pw = linear.pairWidth();
    var setup: Setup = try .init(ctx, ctxp, rate, linear, seed);
    defer setup.deinit(ctx.gpa);
    const words_len = @as(usize, prefill_rows) * used * pw;
    const refs = try ctx.gpa.alloc(u32, steps.len * words_len);
    defer ctx.gpa.free(refs);
    const no_want = try ctx.gpa.alloc(u32, words_len);
    defer ctx.gpa.free(no_want);
    @memset(no_want, 0);
    const alone = try ctx.gpa.alloc(u32, alone_rows * used * pw);
    defer ctx.gpa.free(alone);

    var bad: u32 = 0;
    for (forms, 0..) |form, f| {
        var kernel = try kernels.LinearGroup.init(ctxp, form.quant);
        defer kernel.deinit();
        const oneshot = try kernels.OneShot.init(ctxp, kernel.setLayout(), form.quant.bindings());
        defer oneshot.deinit(ctxp);
        const set = oneshot.desc_set;
        var info_store: [copies_max][bindings_max]vk.DescriptorBufferInfo = undefined;
        var info_slices: [copies_max][]const vk.DescriptorBufferInfo = undefined;
        const all = setup.copyInfos(&kernel, &info_store, &info_slices);
        var recorder: GroupRecorder = .{ .kernel = &kernel };
        if (f == 0) {
            try oneRowWords(rate, &setup, &recorder, set, all[0], alone, no_want);
        }

        for (steps, 0..) |rows, t| {
            if (rows != prefill_rows and !form.short) continue;

            const pairs = rows * used;
            const out = refs[t * words_len ..][0 .. pairs * pw];
            const groups: Groups = .init(setup.ids[0..pairs], linear.experts);
            try setup.b.upload(rate, &groups);
            const shape = shapeOf(linear, rows, null);
            const chunk = @min(rows, form.blob_rows);
            const bytes = groups.readBytes(linear.rowBytes(), linear.n, chunk);
            const rates = try rate.time(&recorder, .{shape}, set, all, bytes, repeat);
            const want = if (f == 0) no_want[0..out.len] else out;
            const run = try rate.check(&recorder, .{shape}, set, all[0], &setup.b.output, want);
            if (f == 0) {
                @memcpy(out, run.words);
            }
            const one_diffs = rate_mod.bitDiff(alone, run.words[0..alone.len]).count;
            const err = exactError(linear, setup.host, setup.ids, setup.input, run.words, pairs);
            const prod_diffs: ?u32 = if (f == 0) null else run.diff.count;
            const ok = (prod_diffs orelse 0) == 0 and one_diffs == 0 and
                err <= form.quant.tolerance.relative;
            bad += @intFromBool(!ok);
            try printStudyLine(w, .{
                .label = form.label,
                .shape = shape,
                .blob_rows = form.blob_rows,
                .bytes = bytes,
                .copies = setup.copies,
                .rates = rates,
                .err = err,
                .prod_diffs = prod_diffs,
                .one_diffs = one_diffs,
                .ok = ok,
            });
        }
    }
    return bad;
}

fn printStudyLine(w: *std.Io.Writer, line: StudyLine) !void {
    var prod_buffer: [16]u8 = undefined;
    const prod_text = if (line.prod_diffs) |d|
        try std.fmt.bufPrint(&prod_buffer, "{d}", .{d})
    else
        "-";
    try w.print(
        "q2down {s} k={d} n={d} rows={d} slots={d} segments={d} sets={d} blob_rows={d} " ++
            "weight_MiB={d:.1} copies={d} us={d:.1} GBps={d:.1} hot_GBps={d:.1} " ++
            "rel_max_vs_exact={e:.2} bits_vs_prod={s} bits_vs_one_row={d} check={s}\n",
        .{
            line.label,
            line.shape.k,
            line.shape.n,
            line.shape.rows,
            line.shape.slots(),
            line.shape.segments(),
            line.shape.sets(),
            line.blob_rows,
            @as(f64, @floatFromInt(line.bytes)) / bytes_per_mib,
            line.copies,
            line.rates.median_ns / 1000.0,
            line.rates.median_gbps,
            line.rates.hot_gbps,
            line.err,
            prod_text,
            line.one_diffs,
            if (line.ok) "ok" else "BAD",
        },
    );
    try w.flush();
}

/// Write the statistics and the driver ISA of each study blob to `dir_path` as
/// `q2down-<label>.txt`. It runs no dispatch.
fn dumpQ2Down(ctx: context.Context, ctxp: *const vulkan_ctx.Context, dir_path: []const u8) !void {
    const w = &ctx.stdout.interface;
    const io = ctx.io;
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const last = kernels.LinearGroup.rows_max - 1;
    const q2 = kernels.LinearGroup.Quant.q2_0;
    const iq4 = kernels.LinearGroup.Quant.iq4_nl;
    var blobs: [3 + study_forms.len]IsaBlob = undefined;
    blobs[0] = .{ .label = "prod_rows8", .spv = q2.spvs[last], .bindings = q2.bindings() };
    for (study_forms, kernels.study_q2_down_spvs, 1..) |name, spv, i| {
        blobs[i] = .{ .label = name, .spv = spv, .bindings = q2.bindings() };
    }
    blobs[1 + study_forms.len] = .{
        .label = "prod_rows1",
        .spv = q2.spvs[0],
        .bindings = q2.bindings(),
    };
    blobs[2 + study_forms.len] = .{
        .label = "iq4_nl_rows8",
        .spv = iq4.spvs[last],
        .bindings = iq4.bindings(),
    };

    const flags = kernels.pipeline_stats.captureFlags(ctxp, true);
    for (blobs) |blob| {
        const pipeline = try kernels.Pipeline.initFlags(
            ctxp,
            blob.spv,
            blob.bindings,
            group_push_bytes,
            flags,
        );
        defer pipeline.deinit(ctxp);
        const handle = pipeline.handle;
        try gpu_selftest_roof.dumpKernel(ctx, ctxp, dir, dir_path, "q2down", blob.label, handle);
    }
    try w.print("q2down isa blobs={d} dir={s}\n", .{ blobs.len, dir_path });
    try w.flush();
}

/// Write the statistics and the driver ISA of the production blobs that the K-quant design reads
/// to `dir_path` as `prod-<blob>.txt`. It runs no dispatch.
fn dumpProduction(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    dir_path: []const u8,
) !void {
    const w = &ctx.stdout.interface;
    const io = ctx.io;
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const Quant = kernels.LinearGroup.Quant;
    const Epilogue = kernels.gated_residual.GatedResidualEpilogue;
    const gated = kernels.spirv_gated;
    const Gdn = kernels.GdnDecode;
    const k_quants = [_]Quant{
        Quant.q4_k_swiglu_frames,
        Quant.q5_k_swiglu_frames,
        Quant.q5_k_frames,
        Quant.q6_k_frames,
    };
    const blob_rows = [_]u32{ 1, kernels.LinearGroup.rows_max };
    var blobs: [k_quants.len * blob_rows.len + 6]ProdBlob = undefined;
    for (k_quants, 0..) |quant, i| {
        for (blob_rows, 0..) |rows, j| {
            const label = try std.fmt.allocPrint(ctx.arena, "linear_{t}_frames_rows{d}", .{
                quant.kind,
                rows,
            });
            blobs[i * blob_rows.len + j] = .{
                .label = label,
                .spv = quant.spvs[rows - 1],
                .bindings = quant.bindings(),
                .push_bytes = group_push_bytes,
            };
        }
    }
    const tail = blobs[k_quants.len * blob_rows.len ..];
    tail[0] = .{
        .label = "linear_iq2_xxs_situ_frames_rows1",
        .spv = Quant.iq2_xxs_situ_frames.spvs[0],
        .bindings = Quant.iq2_xxs_situ_frames.bindings(),
        .push_bytes = group_push_bytes,
    };
    tail[1] = .{
        .label = "gdn_decode_fused_sigmoid",
        .spv = &gated.gdn_decode_fused_sigmoid_spv,
        .bindings = Gdn.n_bindings_fused,
        .push_bytes = @sizeOf(Gdn.Push),
    };
    tail[4] = .{
        .label = "gdn_decode",
        .spv = kernels.gdn_decode_spv,
        .bindings = Gdn.n_bindings,
        .push_bytes = @sizeOf(Gdn.Push),
    };
    tail[5] = .{
        .label = "moe_groups",
        .spv = kernels.moe_groups_spv,
        .bindings = kernels.MoeGroups.bindings,
        .push_bytes = groups_push_bytes,
    };
    tail[2] = .{
        .label = "gated_residual_epilogue",
        .spv = &gated.gated_residual_epilogue_spv,
        .bindings = Epilogue.bindings,
        .push_bytes = @sizeOf(Epilogue.Push),
    };
    tail[3] = .{
        .label = "gated_residual_epilogue_ffn",
        .spv = &gated.gated_residual_epilogue_ffn_spv,
        .bindings = Epilogue.bindings_ffn,
        .push_bytes = @sizeOf(Epilogue.Push),
    };

    const flags = kernels.pipeline_stats.captureFlags(ctxp, true);
    for (blobs) |blob| {
        const pipeline = try kernels.Pipeline.initFlags(
            ctxp,
            blob.spv,
            blob.bindings,
            blob.push_bytes,
            flags,
        );
        defer pipeline.deinit(ctxp);
        const handle = pipeline.handle;
        try gpu_selftest_roof.dumpKernel(ctx, ctxp, dir, dir_path, "prod", blob.label, handle);
    }
    try w.print("prod isa blobs={d} dir={s} stats={s}\n", .{
        blobs.len,
        dir_path,
        if (ctxp.pipeline_stats) "driver" else "none (the driver has no executable properties)",
    });
    try w.flush();
}

/// A Qwen4 expert linear.
fn qwen4Linear(name: []const u8, kind: Kind, k: u32, n: u32) Linear {
    return .{ .name = name, .kind = kind, .k = k, .n = n, .experts = qwen4_experts };
}

/// The copies of one weight: enough to hold `rotate_bytes`, from 1 to `copies_max`.
fn copyCount(weight_bytes: u64) u32 {
    std.debug.assert(weight_bytes >= 1);
    const wanted = std.math.divCeil(u64, rotate_bytes, weight_bytes) catch unreachable;
    return @intCast(std.math.clamp(wanted, 1, copies_max));
}

fn printLine(
    w: *std.Io.Writer,
    linear: Linear,
    shape: kernels.LinearGroup.Shape,
    bytes: u64,
    copies: u32,
    rates: rate_mod.Rates,
    err: f64,
    bits: Bits,
    chain: ?ChainLine,
    ok: bool,
) !void {
    var rule = shape;
    rule.group_sets = null;
    try w.print(
        "moe expert linear={s} quant={t} k={d} n={d} rows={d} slots={d} segments={d} sets={d} " ++
            "rule_sets={d} weight_MiB={d:.1} copies={d} us={d:.1} GBps={d:.1} hot_GBps={d:.1} " ++
            "rel_max_vs_exact={e:.2} {s}={d} ",
        .{
            linear.name,
            linear.kind,
            shape.k,
            shape.n,
            shape.rows,
            shape.slots(),
            shape.segments(),
            shape.sets(),
            rule.sets(),
            @as(f64, @floatFromInt(bytes)) / bytes_per_mib,
            copies,
            rates.median_ns / 1000.0,
            rates.median_gbps,
            rates.hot_gbps,
            err,
            bits.name,
            bits.diffs,
        },
    );
    if (chain) |c| {
        try w.print(
            "chain={d} chain_us_min={d:.2} chain_us_med={d:.2} chain_us_max={d:.2} " ++
                "chain_MiB={d:.1} chain_reuse={d} chain_bits_vs_lone={d} " ++
                "chain_rel_max_vs_exact={e:.2} ",
            .{
                c.len,
                c.spread.min_ns / 1000.0,
                c.spread.median_ns / 1000.0,
                c.spread.max_ns / 1000.0,
                @as(f64, @floatFromInt(c.bytes)) / bytes_per_mib,
                c.reads.reuse,
                c.bits_vs_lone,
                c.err,
            },
        );
    }
    try w.print("check={s}\n", .{if (ok) "ok" else "BAD"});
    try w.flush();
}

/// The lines of one F32 reduce shape: the plain form and the form with loads ahead, at one
/// decode row. Returns the count of the lines that fail the check.
fn runReduce(
    ctx: context.Context,
    ctxp: *const vulkan_ctx.Context,
    rate: *rate_mod.Rate,
    shape: ReduceShape,
    seed: u64,
    repeat: u32,
) !u32 {
    std.debug.assert(shape.k >= 1 and shape.k <= reduce_k_max);
    std.debug.assert(shape.n >= 1 and shape.n <= reduce_n_max);
    const w = &ctx.stdout.interface;
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    const weight_values = try ctx.gpa.alloc(f32, @as(usize, shape.n) * shape.k);
    defer ctx.gpa.free(weight_values);
    for (weight_values) |*v| {
        v.* = random.floatNorm(f32) * 0.02;
    }
    var input_storage: [reduce_k_max]f32 = undefined; // the first `shape.k` entries hold the input
    const input = input_storage[0..shape.k];
    for (input) |*v| {
        v.* = random.floatNorm(f32);
    }
    var want_storage: [reduce_n_max]u32 = undefined; // the first `shape.n` entries hold the bits
    const want = want_storage[0..shape.n];
    for (want, 0..) |*v, j| {
        v.* = @bitCast(kernels.LinearReduce.laneOrderOutputF32(weight_values, input, @intCast(j)));
    }

    const bytes = @as(u64, shape.n) * shape.k * @sizeOf(f32);
    const copies = copyCount(bytes);
    var weights: [copies_max]kernels.Q80Weight = undefined; // `built` entries hold a weight
    var built: u32 = 0;
    defer for (weights[0..built]) |*wt| {
        wt.deinit();
    };
    while (built < copies) : (built += 1) {
        weights[built] = try kernels.Q80Weight.initF32(ctxp, weight_values, shape.k, shape.n);
    }

    var input_buffer: kernels.DeviceBuffer = .{ .ctx = ctxp };
    defer input_buffer.deinit();
    try input_buffer.ensure(@as(u64, shape.k) * @sizeOf(f32));
    try rate.upload(&input_buffer, @ptrCast(input));
    var output_buffer: kernels.DeviceBuffer = .{ .ctx = ctxp };
    defer output_buffer.deinit();
    try output_buffer.ensure(@as(u64, shape.n) * @sizeOf(f32));

    var infos: [copies_max][4]vk.DescriptorBufferInfo = undefined;
    var copy_infos: [copies_max][]const vk.DescriptorBufferInfo = undefined;
    for (weights[0..copies], &infos, copy_infos[0..copies]) |*wt, *info, *slot| {
        info.* = .{ whole(&input_buffer), wt.scales, wt.quants, whole(&output_buffer) };
        slot.* = info;
    }

    var kernel = try kernels.LinearReduce.init(ctxp, .f32);
    defer kernel.deinit();
    var recorder: ReduceRecorder = .{ .kernel = &kernel };
    const set = kernel.oneshot.desc_set;
    const args = .{ shape.k, shape.n, @as(u32, 1) };
    const rates = try rate.time(&recorder, args, set, copy_infos[0..copies], bytes, repeat);
    const run = try rate.check(&recorder, args, set, copy_infos[0], &output_buffer, want);
    const ok = run.diff.count == 0;
    try w.print(
        "moe {s} k={d} n={d} rows=1 copies={d} us={d:.1} GBps={d:.1} " ++
            "hot_GBps={d:.1} bits_vs_lane_order={d} check={s}\n",
        .{
            shape.name,
            shape.k,
            shape.n,
            copies,
            rates.median_ns / 1000.0,
            rates.median_gbps,
            rates.hot_gbps,
            run.diff.count,
            if (ok) "ok" else "BAD",
        },
    );
    try w.flush();
    return @intFromBool(!ok);
}

/// The pick line: `moe_topk` over random router rows against `routeTopK`, with the margins.
/// Returns 1 when a row differs at a margin past `pick_margin_bound`.
fn runTopK(ctx: context.Context, ctxp: *const vulkan_ctx.Context, seed: u64) !u32 {
    const w = &ctx.stdout.interface;
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    const logits = try ctx.gpa.alloc(f32, @as(usize, topk_rows) * experts);
    defer ctx.gpa.free(logits);
    for (logits) |*z| {
        z.* = (random.float(f32) * 2 - 1) * 6;
    }
    var bias: [experts]f32 = undefined;
    for (&bias) |*b| {
        b.* = (random.float(f32) * 2 - 1) * 0.5;
    }

    const ids = try ctx.gpa.alloc(u32, @as(usize, topk_rows) * used);
    defer ctx.gpa.free(ids);
    const weights = try ctx.gpa.alloc(f32, ids.len);
    defer ctx.gpa.free(weights);
    var kernel = try kernels.MoeTopK.init(ctxp);
    defer kernel.deinit();
    const shape: kernels.MoeTopK.Shape = .{
        .rows = topk_rows,
        .experts = experts,
        .used = used,
        .scale = 1,
    };
    try kernel.runOneShot(logits, &bias, shape, ids, weights);

    var probs: [experts]f32 = undefined;
    var keys: [experts]f32 = undefined;
    var scratch: [experts]f32 = undefined;
    var cpu_ids: [used]u32 = undefined;
    var differ: u32 = 0;
    var near: u32 = 0;
    var margin_min: f32 = std.math.inf(f32);
    var differ_margin_max: f32 = 0;
    for (0..topk_rows) |row| {
        const z = logits[row * experts ..][0..experts];
        moe.routeTopK(z, &bias, &probs, &cpu_ids);
        for (&keys, probs, bias) |*key, p, b| {
            key.* = p + b;
        }
        const margin = pickMargin(&keys, used, &scratch);
        margin_min = @min(margin_min, margin);
        near += @intFromBool(margin < pick_margin_bound);
        if (!std.mem.eql(u32, &cpu_ids, ids[row * used ..][0..used])) {
            differ += 1;
            differ_margin_max = @max(differ_margin_max, margin);
        }
    }

    const ok = differ == 0 or differ_margin_max < pick_margin_bound;
    try w.print(
        "moe topk rows={d} experts={d} used={d} rows_that_differ={d} margin_min={e:.2} " ++
            "rows_under_bound={d} bound={e:.1} differ_margin_max={e:.2} check={s}\n",
        .{
            topk_rows,
            experts,
            used,
            differ,
            margin_min,
            near,
            pick_margin_bound,
            differ_margin_max,
            if (ok) "ok" else "BAD",
        },
    );
    try w.flush();
    return @intFromBool(!ok);
}

// -- tests ------------------------------------------------------------------

test "swigluPastFloor: an f32 exp overflow counts no error, an error past the rounding counts" {
    // A gate and up of a 128-row Q4_K step: the exact value is near 6e-37, and the f32 SwiGLU is
    // 0 because exp(92.9) overflows f32.
    const deep_gate: f64 = -92.89768;
    const deep_up: f64 = -148.7486;
    const deep_want = swigluExact(deep_gate, deep_up);
    try std.testing.expect(deep_want > 1e-37 and deep_want < 1e-36);
    try std.testing.expectEqual(@as(f64, 0), swigluPastFloor(deep_gate, deep_up, 0));
    try std.testing.expectEqual(@as(f64, 0), swigluPastFloor(deep_gate, deep_up, -0.0));

    // A gate near 1 rounds well in f32, so an error of 4e-3 stays.
    const gate: f64 = 0.9745283;
    const up: f64 = -136.4702;
    const want = swigluExact(gate, up);
    const got: f32 = @floatCast(want + 4e-3);
    const past = swigluPastFloor(gate, up, got);
    try std.testing.expectApproxEqAbs(@as(f64, 4e-3), past, 1e-4);
    try std.testing.expect(past <= @abs(@as(f64, got) - want));
}

test "pickMargin: the gap between pick k and pick k + 1 of the sorted keys" {
    const keys = [_]f32{ 0.5, 0.9, 0.1, 0.7, 0.75 };
    var scratch: [keys.len]f32 = undefined;
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), pickMargin(&keys, 2, &scratch), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), pickMargin(&keys, 4, &scratch), 1e-6);
}

test "blockBytes and weightValue: one Q2_0 block of known codes" {
    var block: [18]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], @bitCast(@as(f16, 0.5)), .little);
    @memset(block[2..], 0b11_10_01_00);
    try std.testing.expectEqual(@as(u32, 18), blockBytes(.q2_0));
    try std.testing.expectEqual(@as(f64, -0.5), weightValue(.q2_0, &block, 0));
    try std.testing.expectEqual(@as(f64, 1.0), weightValue(.q2_0, &block, 3));
}

test "chainReads: a plan over disjoint groups reads no expert of the dispatch before it" {
    var picks: [qwen4_experts]u32 = undefined;
    for (&picks, 0..) |*e, i| {
        e.* = @intCast(i);
    }
    const groups = qwen4_experts / used;
    const plan: ChainPlan = .init(40, groups, 2);
    const reads = chainReads(&plan, &picks, qwen4_experts);
    try std.testing.expectEqual(@as(u32, 0), reads.reuse);
    try std.testing.expectEqual(@as(u32, 40 * used), reads.distinct);

    // The same group on the same copy for each dispatch reads one group of experts again and again.
    var same = plan;
    @memset(&same.group, 0);
    @memset(&same.copy, 0);
    const again = chainReads(&same, &picks, qwen4_experts);
    try std.testing.expectEqual(@as(u32, 39), again.reuse);
    try std.testing.expectEqual(@as(u32, used), again.distinct);
}
