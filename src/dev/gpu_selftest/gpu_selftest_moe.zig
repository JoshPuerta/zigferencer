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
//! F32 reduce lines. The plain form and the form with loads ahead must give the bits of
//! `laneOrderOutputF32`, at the Inkling-2 router shape and at the GDN gate shape of Bonsai-27B.
//! Their weights stay in the cache, so only the ratio of the two lines of a shape counts.
//!
//! Pick line. `moe_topk` ranks the keys `sigmoid(z) + b` with the device `exp`. A row whose picks
//! differ from `routeTopK` must have a margin between pick k and pick k + 1 under
//! `pick_margin_bound`. The line prints the smallest margin and the rows under the bound.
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
// These imports resolve to `void` on a CPU build, so the file still compiles there.
const vk = if (build_options.use_vulkan) @import("vulkan") else void;
const vulkan_ctx = if (build_options.use_vulkan) zigferencer.vulkan_ctx else void;
const kernels = if (build_options.use_vulkan) zigferencer.ops_vulkan else void;

// -- constants --------------------------------------------------------------

/// The expert shape of Inkling-2-Mini: 128 experts, 8 picks, width 2304, expert width 1152.
const experts: u32 = 128;
const used: u32 = 8;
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
const copies_max: u32 = 8;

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

const bytes_per_mib: f64 = 1 << 20;

/// The bindings of the widest grouped kernel, the Q6_K frame form.
const bindings_max = 14;

/// The grouped expert linears of Inkling-2-Mini, then the K-quant expert linears of Qwen4.
const linears = [_]Linear{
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
    fn pairWidth(self: Linear) u32 {
        return if (self.gateUp()) self.n / 2 else self.n;
    }

    /// The file bytes of one expert row.
    fn rowBytes(self: Linear) u64 {
        return @as(u64, self.k) / blockValues(self.kind) * blockBytes(self.kind);
    }

    /// The file bytes of every expert matrix.
    fn weightBytes(self: Linear) u64 {
        return @as(u64, self.experts) * self.n * self.rowBytes();
    }
};

/// The groups of one step on the host: the CPU arrays of `ExpertGroups`, and the used list.
const Groups = struct {
    offsets_store: [experts_max + 1]u32,
    order: [prefill_rows * used]u32,
    used_store: [experts_max + 1]u32,
    pairs: u32,
    experts: u32,

    fn init(ids: []const u32, expert_count: u32) Groups {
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
    fn readBytes(self: *const Groups, row_bytes: u64, n: u32, chunk_rows: u32) u64 {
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
const GroupRecorder = struct {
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

    fn upload(self: *Buffers, rate: *rate_mod.Rate, g: *const Groups) !void {
        try rate.upload(&self.offsets, g.offsets());
        try rate.upload(&self.order, g.order[0..g.pairs]);
        try rate.upload(&self.used_list, g.usedList());
    }
};

// -- api --------------------------------------------------------------------

/// Run the expert lines, the router lines, and the pick line.
pub fn moeCheck(ctx: context.Context, opts: Options) !void {
    const w = &ctx.stdout.interface;
    const args = zigferencer.cli.args;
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

    try w.print("moe seed={d} repeat={d} experts={d} used={d} prefill_rows={d}\n", .{
        opts.seed,
        opts.repeat,
        experts,
        used,
        prefill_rows,
    });
    try w.flush();
    var bad: u32 = 0;
    for (linears, 0..) |linear, i| {
        bad += try runLinear(ctx, ctxp, rate, linear, opts.seed +% i, opts.repeat);
    }
    for (reduce_shapes, 0..) |shape, i| {
        bad += try runReduce(ctx, ctxp, rate, shape, opts.seed +% linears.len +% i, opts.repeat);
    }
    bad += try runTopK(ctx, ctxp, opts.seed +% linears.len +% reduce_shapes.len);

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

// -- helpers ----------------------------------------------------------------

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

/// The largest error of the checked outputs of `pairs` pairs against their f64 sums.
fn exactError(
    linear: Linear,
    host: []const u8,
    ids: []const u32,
    input: []const f32,
    words: []const u32,
    pairs: u32,
) f64 {
    const k = linear.k;
    const pw = linear.pairWidth();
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
            err_max = @max(err_max, @abs(@as(f64, got) - want));
        }
        if (scale_max > 0) {
            rel_max = @max(rel_max, err_max / scale_max);
        }
    }
    return rel_max;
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
    b: *const Buffers,
    out: *[bindings_max]vk.DescriptorBufferInfo,
) []const vk.DescriptorBufferInfo {
    var at: usize = 0;
    out[at] = whole(&b.input);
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
    out[at] = whole(&b.output);
    out[at + 1] = whole(&b.offsets);
    out[at + 2] = whole(&b.order);
    out[at + 3] = whole(&b.used_list);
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
    repeat: u32,
) !u32 {
    const w = &ctx.stdout.interface;
    const quant = quantOf(linear.kind);
    const k = linear.k;
    const pw = linear.pairWidth();
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();

    const host = try ctx.gpa.alloc(u8, linear.weightBytes());
    defer ctx.gpa.free(host);
    fillWeight(random, linear.kind, host);

    const pairs_max = prefill_rows * used;
    const input_rows: u32 = if (linear.gateUp()) prefill_rows else pairs_max;
    const input = try ctx.gpa.alloc(f32, @as(usize, input_rows) * k);
    defer ctx.gpa.free(input);
    for (input) |*x| {
        x.* = random.float(f32) * 2 - 1;
    }
    const ids = try ctx.gpa.alloc(u32, pairs_max);
    defer ctx.gpa.free(ids);
    fillIds(random, ids, linear.experts);

    const copies = copyCount(linear.weightBytes());
    var weights: [copies_max]Weight = undefined; // `built` entries hold a weight
    var built: u32 = 0;
    defer for (weights[0..built]) |*wt| {
        wt.deinit();
    };
    const rows_all = linear.experts * linear.n;
    while (built < copies) : (built += 1) {
        weights[built] = switch (linear.kind) {
            .q2_0 => .{ .q2_0 = try kernels.Q80Weight.initQ20(ctxp, host, k, rows_all) },
            .iq4_nl => .{ .planes = try .initOwned(ctxp, .iq4_nl, host, k, rows_all) },
            .iq2_xxs_situ => .{ .planes = try .initOwned(ctxp, .iq2_xxs, host, k, rows_all) },
            .q4_k_swiglu, .q5_k_swiglu, .q5_k, .q6_k => .{
                .frames = try .init(ctxp, rate, linear, host),
            },
        };
    }

    var kernel = try kernels.LinearGroup.init(ctxp, quant);
    defer kernel.deinit();
    const oneshot = try kernels.OneShot.init(ctxp, kernel.setLayout(), quant.bindings());
    defer oneshot.deinit(ctxp);
    const set = oneshot.desc_set;

    var b: Buffers = .{
        .input = .{ .ctx = ctxp },
        .output = .{ .ctx = ctxp },
        .offsets = .{ .ctx = ctxp },
        .order = .{ .ctx = ctxp },
        .used_list = .{ .ctx = ctxp },
    };
    defer b.deinit();
    try b.input.ensure(input.len * @sizeOf(f32));
    try b.output.ensure(@as(u64, pairs_max) * pw * @sizeOf(f32));
    try b.offsets.ensure((linear.experts + 1) * @sizeOf(u32));
    try b.order.ensure(pairs_max * @sizeOf(u32));
    try b.used_list.ensure((linear.experts + 1) * @sizeOf(u32));
    try rate.upload(&b.input, @ptrCast(input));

    var info_store: [copies_max][bindings_max]vk.DescriptorBufferInfo = undefined;
    var copy_infos: [copies_max][]const vk.DescriptorBufferInfo = undefined;
    for (weights[0..copies], 0..) |*wt, i| {
        copy_infos[i] = bindingsOf(&kernel, wt, &b, &info_store[i]);
    }

    const words = try ctx.gpa.alloc(u32, @as(usize, pairs_max) * pw);
    defer ctx.gpa.free(words);
    const no_want = try ctx.gpa.alloc(u32, @as(usize, pairs_max) * pw);
    defer ctx.gpa.free(no_want);
    @memset(no_want, 0);
    var recorder: GroupRecorder = .{ .kernel = &kernel };
    const tolerance = quant.tolerance.relative;
    var bad: u32 = 0;

    // Decode: the picks of row 0, so 8 slots of 1 pair.
    const decode_groups: Groups = .init(ids[0..used], linear.experts);
    try b.upload(rate, &decode_groups);
    const decode_bytes = decode_groups.readBytes(linear.rowBytes(), linear.n, 1);
    for (sets_sweep, 0..) |sets, t| {
        const shape = shapeOf(linear, 1, sets);
        const all = copy_infos[0..copies];
        const rates = try rate.time(&recorder, .{shape}, set, all, decode_bytes, repeat);
        const pairs_words = words[0 .. used * pw];
        const want = if (t == 0) no_want[0..pairs_words.len] else pairs_words;
        const run = try rate.check(&recorder, .{shape}, set, copy_infos[0], &b.output, want);
        const diffs: u32 = if (t == 0) 0 else run.diff.count;
        if (t == 0) {
            @memcpy(pairs_words, run.words);
        }
        const err = exactError(linear, host, ids, input, run.words, used);
        const ok = diffs == 0 and err <= tolerance;
        bad += @intFromBool(!ok);
        const bits: Bits = .{ .name = "bits_vs_sets1", .diffs = diffs };
        try printLine(w, linear, shape, decode_bytes, copies, rates, err, bits, ok);
    }

    // Prefill: one chunk of 128 rows at the sets of the rule.
    const prefill_groups: Groups = .init(ids, linear.experts);
    try b.upload(rate, &prefill_groups);
    const chunk = limits.span_rows_max;
    const prefill_bytes = prefill_groups.readBytes(linear.rowBytes(), linear.n, chunk);
    const shape = shapeOf(linear, prefill_rows, null);
    const all = copy_infos[0..copies];
    const rates = try rate.time(&recorder, .{shape}, set, all, prefill_bytes, repeat);
    const run = try rate.check(&recorder, .{shape}, set, copy_infos[0], &b.output, no_want);
    @memcpy(words, run.words);
    const err = exactError(linear, host, ids, input, words, alone_rows * used);

    // The first rows again, each as a step of its own: its input at row 0 and its picks alone.
    var diffs: u32 = 0;
    const alone = try ctx.gpa.alloc(u32, used * pw);
    defer ctx.gpa.free(alone);
    for (0..alone_rows) |row| {
        const row_ids = ids[row * used ..][0..used];
        const in_rows: u32 = if (linear.gateUp()) 1 else used;
        const first_row = if (linear.gateUp()) row else row * used;
        try rate.upload(&b.input, @ptrCast(input[first_row * k ..][0 .. in_rows * k]));
        const groups: Groups = .init(row_ids, linear.experts);
        try b.upload(rate, &groups);
        const one_shape = shapeOf(linear, 1, null);
        const blank = no_want[0 .. used * pw];
        const one = try rate.check(&recorder, .{one_shape}, set, copy_infos[0], &b.output, blank);
        @memcpy(alone, one.words);
        const step = words[row * used * pw ..][0 .. used * pw];
        diffs += rate_mod.bitDiff(step, alone).count;
    }
    try rate.upload(&b.input, @ptrCast(input));

    const ok = diffs == 0 and err <= tolerance;
    bad += @intFromBool(!ok);
    const bits: Bits = .{ .name = "bits_vs_one_row", .diffs = diffs };
    try printLine(w, linear, shape, prefill_bytes, copies, rates, err, bits, ok);
    return bad;
}

fn shapeOf(linear: Linear, rows: u32, sets: ?u32) kernels.LinearGroup.Shape {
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
    ok: bool,
) !void {
    var rule = shape;
    rule.group_sets = null;
    try w.print(
        "moe expert linear={s} quant={t} k={d} n={d} rows={d} slots={d} segments={d} sets={d} " ++
            "rule_sets={d} weight_MiB={d:.1} copies={d} us={d:.1} GBps={d:.1} hot_GBps={d:.1} " ++
            "rel_max_vs_exact={e:.2} {s}={d} check={s}\n",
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
            if (ok) "ok" else "BAD",
        },
    );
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
