//! The device weights of `InklingFusedRunner`: the walk over the weights of a file, the dry run
//! that sizes the arenas, and the upload.
//!
//! Walk. `walk` names every weight that the device step reads, in one fixed order, and hands each
//! one to a sink. The byte sum of the planner, the dry run of the arenas, and the upload are three
//! sinks of the same walk. So the three agree on the bytes and the order by construction.
//!
//! Stacked matrices. The Q8_0 projections of one layer upload as one matrix, and the gain and the
//! forget matrix of a controller upload as one matrix. Each part starts at a multiple of
//! `part_rows` outputs, and zero rows pad a part to that multiple. A zero Q8_0 block gives a zero
//! output, so a pad row adds nothing. A part is also a weight view at an aligned offset.
//!
//! Stacked norms. The three input norms of a global layer upload as one vector of three rows, so
//! one binding serves the three outputs of a mix or a control dispatch.
//!
//! Planes. The IQ2_XXS and IQ4_NL expert tensors and the Q6_K head split into planes at upload
//! (`kernels.PlaneWeight`). Every byte keeps its value. Each plane binds one view.
//!
//! Host weights. The Q4_K token table stays on the host. The runner reads one row per token.
//!
//! Expert home. The expert matrices are `resident` by default: they upload whole into the weight
//! arenas. With the home `on_demand` they go to the expert frames instead. The frame of an expert
//! holds its gate-up parts and then its down parts, each part the bytes of that expert in one
//! weight view of the resident form. So a device part with every expert in boot order holds the
//! bytes of the resident view. The sums and the dry run then leave the expert matrices out.

const std = @import("std");
const builtin = @import("builtin");
const vk = @import("vulkan");

const kernels = @import("../../ops_vulkan/kernels.zig");
const vulkan_ctx = @import("../../ops_vulkan/vulkan_ctx.zig");
const dtype = @import("../../core/dtype.zig");
const limits = @import("../../core/limits.zig");
const Tensor = @import("../../core/tensor.zig").Tensor;
const loader = @import("../../io/gguf/loader.zig");
const tensor_lookup = @import("../tensor_lookup.zig");
const linear_dispatch = @import("../linear_dispatch.zig");
const gpu_weights = @import("../gpu/fused_weights.zig");
const frame_store = @import("../gpu/frame_store.zig");
const expert_frames = @import("../../core/expert_frames.zig");
const layer_kernels = @import("../layer_kernels.zig");
const weights_mod = @import("weights.zig");

const Allocator = std.mem.Allocator;
const Role = weights_mod.Role;
const View = vk.DescriptorBufferInfo;
const WeightQuant = layer_kernels.WeightQuant;
const assert = std.debug.assert;

const log = std.log.scoped(.runner);

// -- constants --------------------------------------------------------------

/// The outputs of one aligned part of a stacked matrix. 64 rows of a Q8_0 matrix of `d` inputs
/// hold `4 d` bytes of scales and `64 d` bytes of quants, both multiples of 256 when `d` is a
/// multiple of 64. 256 bytes is the largest storage offset alignment that Vulkan allows.
pub const part_rows: u32 = 64;

/// The quants views of one weight: the planes after the d plane of the widest plane form.
const quants_views_max = 3;

comptime {
    for (std.enums.values(kernels.PlaneForm)) |form| {
        assert(form.planeBytes().len - 1 <= quants_views_max);
    }
}

/// The most parts of one frame: the weight views of the gate-up matrix and of the down matrix.
pub const frame_parts_max = 2 * kernels.planes_max;

/// The test runner fails a test that logs an error, and a refusal test expects these lines.
const refusal_level: std.log.Level = if (builtin.is_test) .debug else .err;

// -- types ------------------------------------------------------------------

/// The parts of the stacked projection matrix of a layer, as output offsets. Part 1 reads the Q
/// input: `[q | rel | sink | gate]`. Part 2 reads the K input: `[k | k_taps]`. Part 3 reads the V
/// input: `[v | v_taps]`. A window layer holds no taps. Each entry is a multiple of `part_rows`.
pub const Stack = struct {
    q: u32,
    rel: u32,
    sink: u32,
    gate: u32,
    k: u32,
    k_taps: u32,
    v: u32,
    v_taps: u32,
    total: u32,

    /// The stack of a layer of `card`.
    pub fn of(card: *const loader.ModelCard, global: bool) Stack {
        const k = card.inkling.?;
        const q = card.n_heads * card.head_dim;
        const kv = card.n_kv_heads * card.head_dim;
        const taps = k.conv_taps * card.n_kv_heads;
        var s: Stack = undefined;
        s.q = 0;
        s.rel = s.q + padRows(q);
        s.sink = s.rel + padRows(k.rel_rank * card.n_heads);
        s.gate = s.sink + padRows(card.n_heads);
        s.k = s.gate + padRows(q);
        s.k_taps = s.k + padRows(kv);
        s.v = if (global) s.k_taps + padRows(taps) else s.k_taps;
        s.v_taps = s.v + padRows(kv);
        s.total = if (global) s.v_taps + padRows(taps) else s.v_taps;
        assert(s.total % part_rows == 0);
        assert(s.k < s.v);
        assert(s.v < s.total);
        return s;
    }

    /// The first output and the outputs of part `p` (0, 1, or 2).
    pub fn part(self: Stack, p: u32) struct { first: u32, rows: u32 } {
        assert(p < 3);
        const bounds = [4]u32{ 0, self.k, self.v, self.total };
        return .{ .first = bounds[p], .rows = bounds[p + 1] - bounds[p] };
    }
};

/// The two controller matrices of one message: the down matrix, and the gain and the forget
/// matrix stacked into `[gain | forget]`.
pub const Controller = struct {
    down: kernels.Q80Weight,
    gain_forget: kernels.Q80Weight,
};

/// The down matrices of the experts of one layer: IQ4_NL planes, or a resident Q2_0 weight.
pub const ExpertDown = union(enum) {
    iq4_nl: kernels.PlaneWeight,
    q2_0: kernels.Q80Weight,
};

/// Where the expert matrices live while the runner steps.
pub const ExpertHome = enum {
    /// A step can read all of them: they upload whole into the weight arenas.
    resident,
    /// A step reads the experts that it picks: they live in the expert frames.
    on_demand,
};

/// The quant of the down matrices of one layer.
pub const DownQuant = enum { iq4_nl, q2_0 };

/// The expert matrices of one layer in the expert frames: the views that the frame form of each
/// grouped linear binds.
pub const LayerFrames = struct {
    gate_up: kernels.LinearGroup.FrameWeight,
    down: kernels.LinearGroup.FrameWeight,
    down_quant: DownQuant,
};

/// The part strides of one frame of a layer, in part order: the gate-up parts, then the down
/// parts.
pub const FrameShape = struct {
    strides: [frame_parts_max]u64 = @splat(0),
    n: u32 = 0,
    /// The parts of the gate-up matrix. The down parts follow them.
    gate_up_parts: u32 = 0,

    pub fn parts(self: *const FrameShape) []const u64 {
        return self.strides[0..self.n];
    }

    /// The bytes of one frame.
    pub fn frameBytes(self: *const FrameShape) u64 {
        var total: u64 = 0;
        for (self.parts()) |stride| {
            total += stride;
        }

        return total;
    }
};

/// The expert frames that take the `on_demand` expert matrices of an upload.
pub const OnDemand = struct {
    store: *frame_store.FrameStore,
    /// The frame table of each layer, in its boot state.
    tables: []const expert_frames.ExpertFrames,
};

/// The device weights of one physical layer. A view of a core layer serves each of its visits.
pub const LayerWeights = struct {
    global: bool,
    stack_parts: Stack,
    stack: kernels.Q80Weight,
    /// The norm of each attention input: `attn_norm` on a window layer, the stacked Q, K, and V
    /// input norms on a global layer.
    attn_norm: View,
    /// Null on layer 0, which mixes no depth state into its attention input.
    attn_query: ?View,
    q_clip: View,
    rel_clip: View,
    k_conv: View,
    v_conv: View,
    rel_bias: View,
    output: kernels.Q80Weight,
    post_conv: View,
    ffn_query: View,
    ffn_norm: View,
    ffn_post_conv: View,
    router: kernels.Q80Weight,
    /// The selection bias, or the shared zero vector of a layer without one.
    bias: View,
    /// The message query and the controllers Q, K, V, FFN of a core layer. Null elsewhere.
    msg_query: ?View,
    controllers: ?[4]Controller,
    /// The resident expert matrices. Not set when `frames` holds the experts.
    gate_up: kernels.PlaneWeight,
    down: ExpertDown,
    /// The expert matrices in the expert frames. Null: the experts are resident.
    frames: ?LayerFrames = null,

    pub const empty: LayerWeights = .{
        .global = false,
        .stack_parts = undefined, // set by `init` before any read
        .stack = undefined, // the upload fills every weight before any read
        .attn_norm = undefined,
        .attn_query = null,
        .q_clip = undefined,
        .rel_clip = undefined,
        .k_conv = undefined,
        .v_conv = undefined,
        .rel_bias = undefined,
        .output = undefined,
        .post_conv = undefined,
        .ffn_query = undefined,
        .ffn_norm = undefined,
        .ffn_post_conv = undefined,
        .router = undefined,
        .bias = undefined,
        .msg_query = null,
        .controllers = null,
        .gate_up = undefined,
        .down = undefined,
    };
};

/// The device weights outside the layers.
pub const HeadWeights = struct {
    embed_norm: View,
    output_norm: View,
    output_query: View,
    /// The zero selection bias of a layer without one. Empty: every layer holds a bias.
    zero_bias: ?View,
    head: kernels.PlaneWeight,
};

/// Where the walk puts one weight.
pub const Site = union(enum) {
    layer: struct { index: u32, field: Field },
    embed_norm,
    output_norm,
    output_query,
    zero_bias,
    head,
};

/// The device fields of a layer.
pub const Field = enum {
    attn_norm,
    attn_query,
    q_clip,
    rel_clip,
    k_conv,
    v_conv,
    rel_bias,
    stack,
    output,
    post_conv,
    ffn_query,
    ffn_norm,
    ffn_post_conv,
    router,
    bias,
    msg_query,
    down_q,
    gain_forget_q,
    down_k,
    gain_forget_k,
    down_v,
    gain_forget_v,
    down_ffn,
    gain_forget_ffn,
    gate_up,
    down,
};

/// The device form of one weight.
pub const Form = union(enum) {
    vector,
    q8_0,
    /// An F32 matrix: the router. The reduce kernel reads it raw.
    f32_matrix,
    q2_0,
    planes: kernels.PlaneForm,
};

/// The bytes of one weight. A stacked matrix and a stacked vector gather their parts at upload.
pub const Source = union(enum) {
    bytes: []const u8,
    /// Q8_0 rows of up to 8 tensors. Part i holds the rows of `parts[i]`, then zero rows up to
    /// `rows[i]`.
    stack: struct { parts: [8][]const u8, rows: [8]u32, n: u32 },
    /// F32 vectors back to back.
    concat: struct { parts: [3][]const u8, n: u32 },
    /// `count` zero floats.
    zeros: u32,
};

/// One weight of the walk. A matrix holds `out` rows of `in` values. A vector holds `in` values.
pub const Item = struct {
    name: []const u8,
    form: Form,
    in: u32,
    out: u32,
    source: Source,

    /// The views of the item in the small arena and in the quants arena, in alloc order. A zero
    /// entry places nothing.
    pub fn arenaBytes(self: Item) struct { small: u64, quants: [quants_views_max]u64 } {
        var quants: [quants_views_max]u64 = @splat(0);
        const in: u64 = self.in;
        const out: u64 = self.out;
        switch (self.form) {
            .vector => return .{ .small = in * @sizeOf(f32), .quants = quants },
            .f32_matrix => return .{ .small = in * out * @sizeOf(f32), .quants = quants },
            .q8_0 => {
                const blocks = out * (in / kernels.q8_0_block_elems);
                quants[0] = blocks * (kernels.q8_0_block_bytes - 2);
                return .{ .small = blocks * 2, .quants = quants };
            },
            .q2_0 => {
                const blocks = out * (in / kernels.q2_0_block_elems);
                quants[0] = blocks * (kernels.q2_0_block_bytes - 2);
                return .{ .small = blocks * 2, .quants = quants };
            },
            .planes => |form| {
                const blocks = out * (in / form.blockValues());
                const sizes = form.planeBytes();
                for (sizes[1..], 0..) |bytes, i| {
                    quants[i] = blocks * bytes;
                }
                return .{ .small = blocks * sizes[0], .quants = quants };
            },
        }
    }

    /// The bytes of the item on the device.
    pub fn deviceBytes(self: Item) u64 {
        const b = self.arenaBytes();
        var total = b.small;
        for (b.quants) |q| {
            total += q;
        }

        return total;
    }
};

pub const Error = weights_mod.Error || error{ModelShapeUnsupported};

/// The largest view of each arena, which sizes the upload stage.
pub const Largest = struct { small: u64, quants: u64 };

/// The sink that uploads each weight and keeps its views in the tables of the runner.
pub const UploadSink = struct {
    ctx: *const vulkan_ctx.Context,
    gpa: Allocator,
    memory: *gpu_weights.WeightMemory,
    stage: *kernels.UploadStage,
    layers: []LayerWeights,
    head: *HeadWeights,
    /// The host bytes of the stacked matrix or vector in flight.
    scratch: std.ArrayList(u8) = .empty,
    /// The count of weight views past the storage range that the device reports.
    past_range: u32 = 0,
    /// The expert frames. Null: the expert matrices are resident.
    on_demand: ?OnDemand = null,

    pub fn deinit(self: *UploadSink) void {
        self.scratch.deinit(self.gpa);
    }

    pub fn put(self: *UploadSink, site: Site, item: Item) !void {
        if (self.on_demand) |frames| {
            if (expertSite(site)) |at| return self.putOnDemand(frames, at.layer, at.gate_up, item);
        }

        const bytes = try self.gather(item);
        switch (item.form) {
            .vector => {
                const t = vectorTensor(bytes);
                const view = try self.memory.vector(self.stage, item.name, &t);
                self.keepView(site, view);
            },
            .q8_0, .f32_matrix, .q2_0 => {
                const quant: WeightQuant = switch (item.form) {
                    .q8_0 => .q8_0,
                    .f32_matrix => .f32,
                    .q2_0 => .q2_0,
                    else => unreachable,
                };
                const t = matrixTensor(quant, bytes, item.in, item.out);
                const weight = try self.memory.matrix(self.stage, quant, item.name, &t);
                self.logView(item.name, weight.quants);
                self.keepMatrix(site, weight);
            },
            .planes => |form| {
                const weight = try kernels.PlaneWeight.initInArenas(
                    self.ctx,
                    self.stage,
                    &self.memory.small,
                    &self.memory.quants,
                    form,
                    bytes,
                    item.in,
                    item.out,
                );
                for (form.planeBytes(), 0..) |_, i| {
                    self.logView(item.name, weight.planes[i]);
                }
                self.keepPlanes(site, weight);
            },
        }
    }

    /// Split each expert of an expert item into its parts and fill its frame. The item holds
    /// the outputs of expert e at `e * out / experts`.
    fn putOnDemand(
        self: *UploadSink,
        frames: OnDemand,
        layer: u32,
        gate_up: bool,
        item: Item,
    ) !void {
        const store = frames.store;
        const experts = store.experts;
        const strides = onDemandParts(item, experts);
        const first: u32 = if (gate_up) 0 else store.partCount(layer) - strides.n;
        const rows = item.out / experts;
        const tensor = item.source.bytes;
        const expert_bytes = tensor.len / experts;
        if (tensor.len % experts != 0 or expert_bytes != expertFileBytes(item, rows)) {
            return error.WeightSizeMismatch;
        }

        var part_bytes: u64 = 0;
        for (strides.parts()) |stride| {
            part_bytes += stride;
        }

        try self.scratch.resize(self.gpa, part_bytes);
        var outs: [kernels.planes_max][]u8 = @splat(&.{});
        var at: usize = 0;
        for (strides.parts(), 0..) |stride, i| {
            outs[i] = self.scratch.items[at..][0..stride];
            at += stride;
        }

        const table = &frames.tables[layer];
        for (0..experts) |e| {
            const src = tensor[e * expert_bytes ..][0..expert_bytes];
            switch (item.form) {
                .planes => |form| kernels.splitPlanes(form, src, outs[0..strides.n]),
                .q2_0 => kernels.splitQ20(src, item.in, rows, outs[0], outs[1]),
                else => unreachable, // `expertSite` names the expert matrices alone.
            }
            for (outs[0..strides.n], 0..) |bytes, i| {
                try store.fill(layer, table, first + @as(u32, @intCast(i)), @intCast(e), bytes);
            }
        }

        // The down matrix is the last expert item of a layer, so both weights exist here.
        if (!gate_up) {
            self.layers[layer].frames = layerFrames(store, layer, item, self.layers[layer].frames);
        } else {
            self.layers[layer].frames = .{
                .gate_up = frameWeight(store, layer, 0, strides.n, item),
                .down = undefined, // set by the down item of the same layer
                .down_quant = undefined,
            };
        }
    }

    /// The bytes of `item`: the tensor bytes, or the gathered stack in `scratch`.
    fn gather(self: *UploadSink, item: Item) Allocator.Error![]const u8 {
        switch (item.source) {
            .bytes => |b| return b,
            .zeros => |count| {
                self.scratch.clearRetainingCapacity();
                try self.scratch.appendNTimes(self.gpa, 0, @as(usize, count) * @sizeOf(f32));
                return self.scratch.items;
            },
            .concat => |c| {
                self.scratch.clearRetainingCapacity();
                for (c.parts[0..c.n]) |p| {
                    try self.scratch.appendSlice(self.gpa, p);
                }

                return self.scratch.items;
            },
            .stack => |s| {
                // Q8_0 rows of `in` values: `in / 32` blocks of 34 bytes.
                const row_bytes = @as(usize, item.in / kernels.q8_0_block_elems) *
                    kernels.q8_0_block_bytes;
                self.scratch.clearRetainingCapacity();
                var rows: u32 = 0;
                for (s.parts[0..s.n], s.rows[0..s.n]) |p, padded| {
                    assert(p.len % row_bytes == 0);
                    assert(p.len / row_bytes <= padded);
                    try self.scratch.appendSlice(self.gpa, p);
                    try self.scratch.appendNTimes(self.gpa, 0, padded * row_bytes - p.len);
                    rows += padded;
                }

                assert(rows == item.out);
                return self.scratch.items;
            },
        }
    }

    /// Log a view that passes the storage range that the device reports. The device run of the
    /// owner checks that such a view reads right.
    fn logView(self: *UploadSink, name: []const u8, view: View) void {
        const range = self.ctx.buffer_limits.storage_range;
        if (view.range <= range) return;

        self.past_range += 1;
        log.info("weight view {s}: {d} MiB, past the reported storage range of {d} MiB", .{
            name, view.range >> 20, range >> 20,
        });
    }

    fn keepView(self: *UploadSink, site: Site, view: View) void {
        switch (site) {
            .embed_norm => self.head.embed_norm = view,
            .output_norm => self.head.output_norm = view,
            .output_query => self.head.output_query = view,
            .zero_bias => self.head.zero_bias = view,
            .head => unreachable, // The head is a plane weight.
            .layer => |at| {
                const l = &self.layers[at.index];
                switch (at.field) {
                    .attn_norm => l.attn_norm = view,
                    .attn_query => l.attn_query = view,
                    .q_clip => l.q_clip = view,
                    .rel_clip => l.rel_clip = view,
                    .k_conv => l.k_conv = view,
                    .v_conv => l.v_conv = view,
                    .rel_bias => l.rel_bias = view,
                    .post_conv => l.post_conv = view,
                    .ffn_query => l.ffn_query = view,
                    .ffn_norm => l.ffn_norm = view,
                    .ffn_post_conv => l.ffn_post_conv = view,
                    .bias => l.bias = view,
                    .msg_query => l.msg_query = view,
                    else => unreachable, // The walk puts a vector only at a vector field.
                }
            },
        }
    }

    fn keepMatrix(self: *UploadSink, site: Site, weight: kernels.Q80Weight) void {
        const at = site.layer;
        const l = &self.layers[at.index];
        const c = &l.controllers;
        switch (at.field) {
            .stack => l.stack = weight,
            .output => l.output = weight,
            .router => l.router = weight,
            .down => l.down = .{ .q2_0 = weight },
            .down_q => c.*.?[0].down = weight,
            .gain_forget_q => c.*.?[0].gain_forget = weight,
            .down_k => c.*.?[1].down = weight,
            .gain_forget_k => c.*.?[1].gain_forget = weight,
            .down_v => c.*.?[2].down = weight,
            .gain_forget_v => c.*.?[2].gain_forget = weight,
            .down_ffn => c.*.?[3].down = weight,
            .gain_forget_ffn => c.*.?[3].gain_forget = weight,
            else => unreachable, // The walk puts a matrix only at a matrix field.
        }
    }

    fn keepPlanes(self: *UploadSink, site: Site, weight: kernels.PlaneWeight) void {
        switch (site) {
            .head => self.head.head = weight,
            .layer => |at| switch (at.field) {
                .gate_up => self.layers[at.index].gate_up = weight,
                .down => self.layers[at.index].down = .{ .iq4_nl = weight },
                else => unreachable, // The walk puts planes only at an expert field.
            },
            else => unreachable, // The walk puts planes only at an expert field or the head.
        }
    }
};

/// The sink of `guard`: each weight must hold the dtype of its device form.
const DtypeSink = struct {
    pub fn put(_: *DtypeSink, _: Site, _: Item) Error!void {}
};

/// The device bytes of the weights of a file by home.
pub const HomeBytes = struct {
    /// The bytes of the weight arenas.
    resident: u64 = 0,
    /// The bytes of every expert matrix in the expert frames: one frame of each layer times the
    /// experts.
    on_demand: u64 = 0,
};

/// The sink of `weightBytes` and `homeBytes`.
const SizeSink = struct {
    experts: ExpertHome = .resident,
    bytes: HomeBytes = .{},

    pub fn put(self: *SizeSink, site: Site, item: Item) Error!void {
        if (self.experts == .on_demand and expertSite(site) != null) {
            self.bytes.on_demand += item.deviceBytes();
        } else {
            self.bytes.resident += item.deviceBytes();
        }
    }
};

/// The sink of `frameShapes`: the parts of each expert item, gate-up first.
const ShapeSink = struct {
    experts: u32,
    shapes: []FrameShape,

    pub fn put(self: *ShapeSink, site: Site, item: Item) Error!void {
        const at = expertSite(site) orelse return;

        const shape = &self.shapes[at.layer];
        const strides = onDemandParts(item, self.experts);
        // The walk puts the gate-up matrix of a layer before its down matrix.
        assert(at.gate_up == (shape.n == 0));
        @memcpy(shape.strides[shape.n..][0..strides.n], strides.parts());
        shape.n += strides.n;
        if (at.gate_up) {
            shape.gate_up_parts = strides.n;
        }
    }
};

/// The sink of `planArenas`: each view lands where the upload puts it.
const PlanSink = struct {
    gpa: Allocator,
    small: kernels.VramArena.Packing,
    quants: kernels.VramArena.Packing,
    largest: Largest = .{ .small = 0, .quants = 0 },
    experts: ExpertHome = .resident,

    pub fn put(self: *PlanSink, site: Site, item: Item) (Error || Allocator.Error)!void {
        if (self.experts == .on_demand and expertSite(site) != null) return;

        const b = item.arenaBytes();
        _ = try self.small.place(self.gpa, b.small);
        self.largest.small = @max(self.largest.small, b.small);
        // A plane weight stages the quants planes of its rows together.
        var quants_row: u64 = 0;
        for (b.quants) |q| {
            if (q == 0) continue;
            _ = try self.quants.place(self.gpa, q);
            quants_row += q;
        }

        self.largest.quants = @max(self.largest.quants, quants_row);
    }
};

// -- api --------------------------------------------------------------------

/// The outputs of `rows` padded up to a multiple of `part_rows`.
pub fn padRows(rows: u32) u32 {
    assert(rows >= 1);
    return std.mem.alignForward(u32, rows, part_rows);
}

/// Refuse a file that a device kernel cannot read: a dtype that no kernel of the device step
/// takes, or a shape past a bound of a kernel. A file value can break each bound, so each one is
/// a typed error here, before any allocation, in every build mode.
pub fn guard(card: *const loader.ModelCard, refs: []const loader.TensorRef) Error!void {
    try weights_mod.requireCard(card);
    const k = card.inkling.?;
    const m = card.moe.?;
    const d = card.embedding_length;

    // Each rule names the kernel bound that it keeps.
    const rules = [_]struct { ok: bool, text: []const u8 }{
        .{ .ok = !k.isGlobal(0), .text = "layer 0 must be a window layer" },
        .{ .ok = d % 256 == 0, .text = "the width must be a multiple of 256" },
        .{
            .ok = card.head_dim <= kernels.InklingPrep.lanes,
            .text = "head_dim must be at most 128",
        },
        .{ .ok = k.rel_rank <= 64, .text = "the relative rank must be at most 64" },
        .{
            .ok = k.conv_taps == limits.inkling_conv_taps,
            .text = std.fmt.comptimePrint(
                "the short conv must hold {d} taps",
                .{limits.inkling_conv_taps},
            ),
        },
        .{ .ok = m.experts <= limits.moe_experts_max, .text = "too many experts" },
        .{ .ok = m.experts_used <= limits.moe_used_max, .text = "too many experts per row" },
        .{ .ok = m.expert_ffn % 64 == 0, .text = "the expert width must be a multiple of 64" },
        .{ .ok = k.loop.gate_rank % 32 == 0, .text = "the gate rank must be a multiple of 32" },
        .{ .ok = card.vocab_size <= limits.max_vocab, .text = "the vocabulary is too large" },
    };
    for (rules) |rule| {
        if (rule.ok) continue;
        refuse("the fused GPU runner cannot run this file: {s}. Use --gpu-layers 0", .{rule.text});
        return error.ModelShapeUnsupported;
    }

    kernels.guardInklingHeads(card.head_dim, card.n_heads, card.n_kv_heads) catch
        return error.ModelShapeUnsupported;

    // The token table stays on the host, so a host kernel must read it.
    const embed = try tensor_lookup.findRequired(refs, loader.embed_tensor);
    if (!linear_dispatch.embedHasKernel(embed.dtype)) {
        gpu_weights.refuseDtype(loader.embed_tensor, embed.dtype);
        return error.UnsupportedWeightDtype;
    }

    // Each device weight must hold the dtype of its device kernel.
    var sink: DtypeSink = .{};
    try walk(card, refs, &sink);
}

/// Hand every device weight of the file to `sink.put(site, item)`, in upload order: each layer,
/// then the weights outside the layers. A missing tensor is `error.MissingTensor`.
pub fn walk(card: *const loader.ModelCard, refs: []const loader.TensorRef, sink: anytype) !void {
    const k = card.inkling.?;
    var zero_bias = false;
    var layer: u32 = 0;
    while (layer < card.n_layers) : (layer += 1) {
        const global = k.isGlobal(layer);
        const core = layer >= k.loop.start and layer < k.loop.stop;

        // The vectors.
        if (global) {
            const norms = [3]Role{ .attn_q_inp_norm, .attn_k_inp_norm, .attn_v_inp_norm };
            var parts: [3][]const u8 = undefined;
            for (norms, &parts) |role, *p| {
                const t = try roleTensor(refs, role, layer);
                try requireDtype(@tagName(role), t.dtype, .f32);
                p.* = t.data;
            }
            try sink.put(layerSite(layer, .attn_norm), .{
                .name = "attn_q_inp_norm",
                .form = .vector,
                .in = 3 * card.embedding_length,
                .out = 1,
                .source = .{ .concat = .{ .parts = parts, .n = 3 } },
            });
        } else {
            try putVector(sink, layerSite(layer, .attn_norm), refs, .attn_norm, layer);
        }

        if (layer > 0) {
            try putVector(sink, layerSite(layer, .attn_query), refs, .attn_res_query, layer);
        }

        const vectors = [_]struct { field: Field, role: Role }{
            .{ .field = .q_clip, .role = .attn_q_clip },
            .{ .field = .rel_clip, .role = .attn_rel_clip },
            .{ .field = .k_conv, .role = .attn_k_conv },
            .{ .field = .v_conv, .role = .attn_v_conv },
            .{ .field = .rel_bias, .role = .attn_rel_bias },
            .{ .field = .post_conv, .role = .attn_post_conv },
            .{ .field = .ffn_query, .role = .ffn_res_query },
            .{ .field = .ffn_norm, .role = .ffn_norm },
            .{ .field = .ffn_post_conv, .role = .ffn_post_conv },
        };
        for (vectors) |v| {
            try putVector(sink, layerSite(layer, v.field), refs, v.role, layer);
        }

        if (optionalTensor(refs, .exp_probs_b, layer) != null) {
            try putVector(sink, layerSite(layer, .bias), refs, .exp_probs_b, layer);
        } else {
            zero_bias = true;
        }

        if (core) {
            try putVector(sink, layerSite(layer, .msg_query), refs, .loop_msg_query, layer);
        }

        // The matrices.
        try sink.put(layerSite(layer, .stack), try stackItem(card, refs, layer, global));
        try putMatrix(sink, layerSite(layer, .output), refs, .attn_output, layer, .q8_0);
        try putMatrix(sink, layerSite(layer, .router), refs, .ffn_gate_inp, layer, .f32_matrix);
        if (core) {
            const fields = [4][2]Field{
                .{ .down_q, .gain_forget_q },
                .{ .down_k, .gain_forget_k },
                .{ .down_v, .gain_forget_v },
                .{ .down_ffn, .gain_forget_ffn },
            };
            for (std.enums.values(weights_mod.Controller), fields) |c, f| {
                const down = controllerRole(c, .down);
                try putMatrix(sink, layerSite(layer, f[0]), refs, down, layer, .q8_0);
                try sink.put(layerSite(layer, f[1]), try gainForgetItem(card, refs, c, layer));
            }
        }

        try putExperts(sink, card, refs, layer);
    }

    // The weights outside the layers.
    try putNamed(sink, .embed_norm, refs, weights_mod.embed_norm_tensor, .vector);
    try putNamed(sink, .output_norm, refs, loader.output_norm_tensor, .vector);
    try putNamed(sink, .output_query, refs, weights_mod.output_res_query_tensor, .vector);
    if (zero_bias) {
        try sink.put(.zero_bias, .{
            .name = "zero bias",
            .form = .vector,
            .in = card.moe.?.experts,
            .out = 1,
            .source = .{ .zeros = card.moe.?.experts },
        });
    }

    const head = try tensor_lookup.findRequired(refs, loader.head_tensor);
    try requireDtype(loader.head_tensor, head.dtype, .q6_k);
    try sink.put(.head, .{
        .name = loader.head_tensor,
        .form = .{ .planes = .q6_k },
        .in = card.embedding_length,
        .out = @intCast(head.shape[1]),
        .source = .{ .bytes = head.data },
    });
}

/// The device bytes of every weight of the walk. A weight past a device kernel is the typed
/// refusal of `guard`, because the boot measures a file before init guards it.
pub fn weightBytes(card: *const loader.ModelCard, refs: []const loader.TensorRef) Error!u64 {
    const bytes = try homeBytes(card, refs, .resident);
    assert(bytes.on_demand == 0);
    return bytes.resident;
}

/// The device bytes of the walk by home, with the expert matrices at `experts`.
pub fn homeBytes(
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
    experts: ExpertHome,
) Error!HomeBytes {
    var sink: SizeSink = .{ .experts = experts };
    try walk(card, refs, &sink);
    return sink.bytes;
}

/// The part strides of one frame of each layer into `shapes`, one entry per layer. The frame
/// store takes `FrameShape.parts`, and `planFrames` takes `FrameShape.frameBytes`.
pub fn frameShapes(
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
    shapes: []FrameShape,
) Error!void {
    assert(shapes.len == card.n_layers);
    @memset(shapes, .{});
    var sink: ShapeSink = .{ .experts = card.moe.?.experts, .shapes = shapes };
    try walk(card, refs, &sink);
    for (shapes) |shape| {
        assert(shape.n > shape.gate_up_parts);
        assert(shape.gate_up_parts >= 1);
    }
}

/// The part strides of an expert item: the bytes of one expert in each of its weight views, the
/// d plane or the scales first. `experts` divides each view, because a view holds whole outputs.
pub fn onDemandParts(item: Item, experts: u32) FrameShape {
    assert(experts >= 1);
    assert(item.out % experts == 0);
    assert(item.form == .planes or item.form == .q2_0);
    const b = item.arenaBytes();
    // A kernel reads the first part as f16 words and each other part as `uint` words.
    assert(b.small % experts == 0);
    assert(b.small / experts % @sizeOf(f16) == 0);
    var shape: FrameShape = .{};
    shape.strides[0] = b.small / experts;
    shape.n = 1;
    for (b.quants) |bytes| {
        if (bytes == 0) continue;

        assert(bytes % experts == 0);
        assert(bytes / experts % @sizeOf(u32) == 0);
        shape.strides[shape.n] = bytes / experts;
        shape.n += 1;
    }

    assert(shape.n >= 2);
    return shape;
}

/// The dry run of the walk over both arenas: each segment holds what the upload puts in it.
pub fn planArenas(
    memory: *gpu_weights.WeightMemory,
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
) !Largest {
    return planResidentArenas(memory, card, refs, .resident);
}

/// The dry run of the resident weights. With the experts `on_demand` the arenas hold no expert
/// matrix.
pub fn planResidentArenas(
    memory: *gpu_weights.WeightMemory,
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
    experts: ExpertHome,
) !Largest {
    const Packing = kernels.VramArena.Packing;
    const gpa = memory.small.gpa;
    var sink: PlanSink = .{
        .gpa = gpa,
        .small = .init(memory.small.packing.seg_capacity, memory.small.packing.align_bytes),
        .quants = .init(memory.quants.packing.seg_capacity, memory.quants.packing.align_bytes),
        .experts = experts,
    };
    defer sink.small.deinit(gpa);
    defer sink.quants.deinit(gpa);
    comptime assert(@TypeOf(sink.small) == Packing);

    try walk(card, refs, &sink);
    try memory.small.setPlan(&sink.small);
    try memory.quants.setPlan(&sink.quants);
    return sink.largest;
}

// -- helpers ----------------------------------------------------------------

fn layerSite(index: u32, field: Field) Site {
    return .{ .layer = .{ .index = index, .field = field } };
}

/// The layer of an expert matrix site, and whether it is the gate-up matrix. Null: another
/// weight.
fn expertSite(site: Site) ?struct { layer: u32, gate_up: bool } {
    return switch (site) {
        .layer => |at| switch (at.field) {
            .gate_up => .{ .layer = at.index, .gate_up = true },
            .down => .{ .layer = at.index, .gate_up = false },
            else => null,
        },
        else => null,
    };
}

/// The file bytes of `rows` outputs of an expert item.
fn expertFileBytes(item: Item, rows: u32) u64 {
    const in: u64 = item.in;
    return switch (item.form) {
        .planes => |form| rows * (in / form.blockValues()) * form.blockBytes(),
        .q2_0 => rows * (in / kernels.q2_0_block_elems) * kernels.q2_0_block_bytes,
        else => unreachable, // An expert matrix holds planes or Q2_0 blocks.
    };
}

/// The views of `n` parts of `layer` from part `first`, with the frame table of the layer.
fn frameWeight(
    store: *const frame_store.FrameStore,
    layer: u32,
    first: u32,
    n: u32,
    item: Item,
) kernels.LinearGroup.FrameWeight {
    const none: View = .{ .buffer = .null_handle, .offset = 0, .range = 0 };
    var weight: kernels.LinearGroup.FrameWeight = .{
        .device = @splat(none),
        .host = @splat(none),
        .table = store.tableView(layer),
        .in_features = item.in,
        .rows = item.out,
    };
    for (0..n) |i| {
        const views = store.partViews(layer, first + @as(u32, @intCast(i)));
        weight.device[i] = views.device;
        weight.host[i] = views.host;
    }

    return weight;
}

/// The frames of a layer after its down item: the gate-up weight of `before` and the down weight.
fn layerFrames(
    store: *const frame_store.FrameStore,
    layer: u32,
    down: Item,
    before: ?LayerFrames,
) LayerFrames {
    const strides = onDemandParts(down, store.experts);
    const first = store.partCount(layer) - strides.n;
    return .{
        .gate_up = before.?.gate_up,
        .down = frameWeight(store, layer, first, strides.n, down),
        .down_quant = switch (down.form) {
            .planes => .iq4_nl,
            .q2_0 => .q2_0,
            else => unreachable, // The walk puts IQ4_NL planes or Q2_0 blocks at the down site.
        },
    };
}

fn putVector(
    sink: anytype,
    site: Site,
    refs: []const loader.TensorRef,
    role: Role,
    layer: u32,
) !void {
    const t = try roleTensor(refs, role, layer);
    try requireDtype(@tagName(role), t.dtype, .f32);
    try sink.put(site, .{
        .name = @tagName(role),
        .form = .vector,
        .in = @intCast(t.data.len / @sizeOf(f32)),
        .out = 1,
        .source = .{ .bytes = t.data },
    });
}

fn putNamed(
    sink: anytype,
    site: Site,
    refs: []const loader.TensorRef,
    name: []const u8,
    form: Form,
) !void {
    const t = try tensor_lookup.findRequired(refs, name);
    try requireDtype(name, t.dtype, .f32);
    try sink.put(site, .{
        .name = name,
        .form = form,
        .in = @intCast(t.data.len / @sizeOf(f32)),
        .out = 1,
        .source = .{ .bytes = t.data },
    });
}

/// One plain matrix of a layer, in the form of its device kernel.
fn putMatrix(
    sink: anytype,
    site: Site,
    refs: []const loader.TensorRef,
    role: Role,
    layer: u32,
    form: Form,
) !void {
    const t = try roleTensor(refs, role, layer);
    const want: dtype.GgmlType = if (form == .f32_matrix) .f32 else .q8_0;
    try requireDtype(@tagName(role), t.dtype, want);
    try sink.put(site, .{
        .name = @tagName(role),
        .form = form,
        .in = @intCast(t.shape[0]),
        .out = @intCast(t.shape[1]),
        .source = .{ .bytes = t.data },
    });
}

/// The expert matrices of a layer: the IQ2_XXS gate-up planes, then the IQ4_NL down planes or the
/// Q2_0 down weight. A 3-D tensor holds expert e at outputs `e * out ..`.
fn putExperts(
    sink: anytype,
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
    layer: u32,
) !void {
    const m = card.moe.?;
    const gate_up = try roleTensor(refs, .ffn_gate_up_exps, layer);
    try requireDtype("ffn_gate_up_exps", gate_up.dtype, .iq2_xxs);
    try sink.put(.{ .layer = .{ .index = layer, .field = .gate_up } }, .{
        .name = "ffn_gate_up_exps",
        .form = .{ .planes = .iq2_xxs },
        .in = card.embedding_length,
        .out = m.experts * 2 * m.expert_ffn,
        .source = .{ .bytes = gate_up.data },
    });

    const down = try roleTensor(refs, .ffn_down_exps, layer);
    const form: Form = switch (down.dtype) {
        .iq4_nl => .{ .planes = .iq4_nl },
        .q2_0 => .q2_0,
        else => {
            refuse("tensor ffn_down_exps: the fused GPU runner reads iq4_nl or q2_0 here, " ++
                "and the file holds {t}. Use --gpu-layers 0", .{down.dtype});
            return error.UnsupportedWeightDtype;
        },
    };
    try sink.put(.{ .layer = .{ .index = layer, .field = .down } }, .{
        .name = "ffn_down_exps",
        .form = form,
        .in = m.expert_ffn,
        .out = m.experts * card.embedding_length,
        .source = .{ .bytes = down.data },
    });
}

/// The stacked projection matrix of a layer, in the order of `Stack`.
fn stackItem(
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
    layer: u32,
    global: bool,
) Error!Item {
    const s: Stack = .of(card, global);
    const roles_window = [_]Role{
        .attn_q, .attn_rel, .attn_sink_proj, .attn_gate, .attn_k, .attn_v,
    };
    const roles_global = [_]Role{
        .attn_q, .attn_rel,         .attn_sink_proj, .attn_gate,
        .attn_k, .attn_k_conv_proj, .attn_v,         .attn_v_conv_proj,
    };
    const roles: []const Role = if (global) &roles_global else &roles_window;
    const offsets_window = [_]u32{ s.q, s.rel, s.sink, s.gate, s.k, s.v, s.total };
    const offsets_global = [_]u32{
        s.q, s.rel, s.sink, s.gate, s.k, s.k_taps, s.v, s.v_taps, s.total,
    };
    const offsets: []const u32 = if (global) &offsets_global else &offsets_window;

    var parts: [8][]const u8 = undefined;
    var rows: [8]u32 = undefined;
    for (roles, 0..) |role, i| {
        const t = try roleTensor(refs, role, layer);
        try requireDtype(@tagName(role), t.dtype, .q8_0);
        parts[i] = t.data;
        rows[i] = offsets[i + 1] - offsets[i];
        assert(t.shape[1] <= rows[i]);
    }

    return .{
        .name = "attn projections",
        .form = .q8_0,
        .in = card.embedding_length,
        .out = s.total,
        .source = .{ .stack = .{ .parts = parts, .rows = rows, .n = @intCast(roles.len) } },
    };
}

/// The stacked `[gain | forget]` matrix of controller `c`. The gate rank is a multiple of 32, and
/// the width a multiple of 64, so each part fills whole rows of `part_rows`.
fn gainForgetItem(
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
    c: weights_mod.Controller,
    layer: u32,
) Error!Item {
    const d = card.embedding_length;
    var parts: [8][]const u8 = undefined;
    var rows: [8]u32 = undefined;
    for ([2]weights_mod.ControllerPart{ .gain, .forget }, 0..) |p, i| {
        const role = controllerRole(c, p);
        const t = try roleTensor(refs, role, layer);
        try requireDtype(@tagName(role), t.dtype, .q8_0);
        parts[i] = t.data;
        rows[i] = d;
    }

    return .{
        .name = "loop gain and forget",
        .form = .q8_0,
        .in = card.inkling.?.loop.gate_rank,
        .out = 2 * d,
        .source = .{ .stack = .{ .parts = parts, .rows = rows, .n = 2 } },
    };
}

fn controllerRole(c: weights_mod.Controller, p: weights_mod.ControllerPart) Role {
    const table = [4][3]Role{
        .{ .loop_q_ctrl_down, .loop_q_ctrl_gain, .loop_q_ctrl_forget },
        .{ .loop_k_ctrl_down, .loop_k_ctrl_gain, .loop_k_ctrl_forget },
        .{ .loop_v_ctrl_down, .loop_v_ctrl_gain, .loop_v_ctrl_forget },
        .{ .loop_ffn_ctrl_down, .loop_ffn_ctrl_gain, .loop_ffn_ctrl_forget },
    };
    return table[@intFromEnum(c)][@intFromEnum(p)];
}

fn roleTensor(refs: []const loader.TensorRef, role: Role, layer: u32) Error!*const Tensor {
    var buf: [tensor_lookup.role_name_bytes_max]u8 = undefined;
    return tensor_lookup.findRequired(refs, weights_mod.roleName(&buf, role, layer));
}

fn optionalTensor(refs: []const loader.TensorRef, role: Role, layer: u32) ?*const Tensor {
    var buf: [tensor_lookup.role_name_bytes_max]u8 = undefined;
    return tensor_lookup.find(refs, weights_mod.roleName(&buf, role, layer));
}

fn requireDtype(name: []const u8, got: dtype.GgmlType, want: dtype.GgmlType) Error!void {
    if (got == want) return;

    refuse("tensor {s}: the fused GPU runner reads {t} here, and the file holds {t}. " ++
        "Use --gpu-layers 0", .{ name, want, got });
    return error.UnsupportedWeightDtype;
}

fn vectorTensor(bytes: []const u8) Tensor {
    return .{
        .dtype = .f32,
        .n_dims = 1,
        .shape = .{ @intCast(bytes.len / @sizeOf(f32)), 1, 1, 1 },
        .byte_stride = .{ 0, 0, 0, 0 },
        .data = bytes,
    };
}

fn matrixTensor(quant: WeightQuant, bytes: []const u8, in: u32, out: u32) Tensor {
    return .{
        .dtype = switch (quant) {
            .q8_0 => .q8_0,
            .f32 => .f32,
            .q2_0 => .q2_0,
            .q4_0 => .q4_0,
        },
        .n_dims = 2,
        .shape = .{ in, out, 1, 1 },
        .byte_stride = .{ @intCast(bytes.len / out), 0, 0, 0 },
        .data = bytes,
    };
}

fn refuse(comptime fmt: []const u8, args: anytype) void {
    switch (refusal_level) {
        .err => log.err(fmt, args),
        else => log.debug(fmt, args),
    }
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const test_gguf = @import("../testing/test_gguf.zig");

test "Stack: each part starts at a multiple of 64 outputs and the parts tile the matrix" {
    const card = test_gguf.inklingCard();
    for ([_]bool{ false, true }) |global| {
        const s: Stack = .of(&card, global);
        const starts = [_]u32{ s.q, s.rel, s.sink, s.gate, s.k, s.k_taps, s.v, s.v_taps };
        for (starts) |start| {
            try testing.expectEqual(@as(u32, 0), start % part_rows);
        }

        var covered: u32 = 0;
        for (0..3) |p| {
            const part = s.part(@intCast(p));
            try testing.expectEqual(covered, part.first);
            covered += part.rows;
        }

        try testing.expectEqual(s.total, covered);
        try testing.expectEqual(global, s.k_taps != s.v);
    }
}
