//! The device weights of a Qwen4 file: the walk over the weights that the device step reads, the
//! byte sums by home, the frame shape of each layer, the dry run that sizes the arenas, and the
//! upload.
//!
//! Walk. `walk` names every device weight of the file, in one fixed order, and hands each one to
//! a sink. The byte sums, the frame shapes, the dry run of the arenas, and the upload are sinks of
//! the same walk. So they agree on the bytes and the order by construction.
//!
//! Homes. A routed expert lives only in an expert frame: its home is `on_demand`. Every other
//! weight is `resident` in the weight arenas. The token table and the engram table stay on the
//! host. The indexer weights are resident at every window, so the weight bytes of a file do not
//! depend on the window of a boot. A window at or under the dense bound never reads them.
//!
//! Forms. A Q8_0 matrix uploads as its scales and its quants. A BF16 or F16 tensor widens to f32
//! at upload, the value of the half widen of the CPU runner. The two indexer projections are F32
//! matrices, as the engram linears are. The shared gate and the shared up
//! stack as one Q8_0 matrix of `2 * shared_ffn` outputs, gate first. The router takes
//! `ffn_gate_inp_shexp` as its output `experts`, after the outputs of the experts.
//!
//! Frames. A frame of layer l holds the bytes of one expert. Part 0 holds its gate bytes, then its
//! up bytes. The parts after it hold its down bytes. A K-quant block whose bytes are a multiple of
//! 4 stays whole as one part. Any other block splits into its planes, one part each. The walk puts
//! the gate, the up, and the down tensor of a layer as three items. Each item names the part and
//! the offset in the part of its bytes, so the gate and the up tensor fill one part in two ranges.

const std = @import("std");
const builtin = @import("builtin");
const vk = @import("vulkan");

const kernels = @import("../../ops_vulkan/kernels.zig");
const vulkan_ctx = @import("../../ops_vulkan/vulkan_ctx.zig");
const dtype = @import("../../core/dtype.zig");
const core_log = @import("../../core/utils/log.zig");
const time = @import("../../core/utils/time.zig");
const limits = @import("../../core/limits.zig");
const Tensor = @import("../../core/tensor.zig").Tensor;
const loader = @import("../../io/gguf/loader.zig");
const widen = @import("../../io/gguf/widen.zig");
const tensor_lookup = @import("../tensor_lookup.zig");
const gpu_weights = @import("../gpu/fused_weights.zig");
const frame_store = @import("../gpu/frame_store.zig");
const expert_frames = @import("../../core/expert_frames.zig");
const layer_kernels = @import("../layer_kernels.zig");
const weights_mod = @import("weights.zig");

const Allocator = std.mem.Allocator;
const Role = weights_mod.Role;
const View = vk.DescriptorBufferInfo;
const WeightQuant = layer_kernels.WeightQuant;
const FrameWeight = kernels.LinearGroup.FrameWeight;
const assert = std.debug.assert;

const log = std.log.scoped(.runner);

// -- constants --------------------------------------------------------------

/// The quants views of one weight: the planes after the d plane of the widest plane form.
const quants_views_max = kernels.planes_max - 1;

/// The most parts of one frame: the gate-up part, then the planes of the down matrix.
pub const frame_parts_max = 1 + kernels.planes_max;

/// The values of one K-quant block.
const kquant_block_values = 256;

/// The residual streams and the lanes of the stream mix kernel: the mix gives one lane to each
/// Q8_0 block of the rank of every stream.
pub const streams_device = 4;
const mix_lanes = 32;

/// The value width of a GDN head of the device step kernel.
pub const gdn_head_width = 128;

/// The test runner fails a test that logs an error, and a refusal test expects these lines.
const refusal_level: std.log.Level = if (builtin.is_test) .debug else .err;

// -- types ------------------------------------------------------------------

/// The device fields of a layer. A field of a GGUF role keeps the role name.
pub const Field = enum {
    hc_attn_norm,
    hc_attn_down_inject,
    hc_attn_up,
    hc_ffn_norm,
    hc_ffn_down_inject,
    hc_ffn_up,
    attn_qkv_gate,
    ssm_beta_alpha,
    ssm_conv1d,
    ssm_a,
    ssm_dt_bias,
    ssm_norm,
    ssm_out,
    attn_q,
    attn_k,
    attn_v,
    attn_output,
    attn_q_norm,
    attn_k_norm,
    indexer_q_proj,
    indexer_k_proj,
    indexer_q_norm,
    indexer_k_norm,
    ple_key,
    ple_value,
    ple_conv1d,
    ple_norm_key,
    ple_norm_query,
    ple_norm_conv,
    /// `ffn_gate_inp`, then `ffn_gate_inp_shexp` as output `experts`.
    ffn_router,
    /// `ffn_gate_shexp`, then `ffn_up_shexp`.
    ffn_gate_up_shexp,
    ffn_down_shexp,
    ffn_gate_exps,
    ffn_up_exps,
    ffn_down_exps,

    /// The field of a role that uploads alone. Null: the role stacks, lives in the frames, or
    /// stays off the device.
    pub fn ofRole(role: Role) ?Field {
        return switch (role) {
            .ffn_gate_inp, .ffn_gate_inp_shexp, .ffn_gate_shexp, .ffn_up_shexp => null,
            .ffn_gate_exps, .ffn_up_exps, .ffn_down_exps => null,
            inline else => |r| @field(Field, @tagName(r)),
        };
    }
};

/// Where the walk puts one weight.
pub const Site = union(enum) {
    layer: struct { index: u32, field: Field },
    output_mix_norm,
    output_mix_down,
    output_mix_up,
    head,
};

/// A K-quant format of the experts. `kernels.PlaneForm` holds the one description of its block:
/// the bytes, the parts, and whether the block stays whole.
pub const KQuant = enum {
    q4_k,
    q5_k,
    q6_k,

    pub fn of(d: dtype.GgmlType) ?KQuant {
        return switch (d) {
            .q4_k => .q4_k,
            .q5_k => .q5_k,
            .q6_k => .q6_k,
            else => null,
        };
    }

    pub fn ggml(self: KQuant) dtype.GgmlType {
        return switch (self) {
            inline else => |q| @field(dtype.GgmlType, @tagName(q)),
        };
    }

    /// The block form that the frame kernels and the plane split read.
    pub fn planeForm(self: KQuant) kernels.PlaneForm {
        return switch (self) {
            inline else => |q| @field(kernels.PlaneForm, @tagName(q)),
        };
    }

    pub fn blockBytes(self: KQuant) u64 {
        return self.planeForm().blockBytes();
    }

    /// A block of whole 32-bit words stays whole in one part. Any other block splits into planes.
    pub fn isWhole(self: KQuant) bool {
        return self.planeForm().isWhole();
    }

    /// The bytes of each part of one block: the block, or its planes.
    pub fn partBytes(self: KQuant) []const usize {
        return self.planeForm().planeBytes();
    }
};

comptime {
    for (std.enums.values(KQuant)) |q| {
        assert(q.blockBytes() == dtype.bytesPerBlock(q.ggml()));
        assert(q.planeForm().blockValues() == kquant_block_values);
        assert(dtype.blockSize(q.ggml()) == kquant_block_values);
    }
}

/// The part strides of one frame of a layer, in part order: the gate-up part, then the down parts.
pub const FrameShape = struct {
    strides: [frame_parts_max]u64 = @splat(0),
    n: u32 = 0,
    gate_up: KQuant = .q4_k,
    down: KQuant = .q5_k,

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

/// One expert tensor of a layer: its K-quant, the frame shape of the layer, and where the bytes of
/// one expert go: the first part, and the offset in that part.
pub const ExpertForm = struct {
    quant: KQuant,
    shape: FrameShape,
    part: u32,
    offset: u64,
};

/// The device form of one weight.
pub const Form = union(enum) {
    vector,
    q8_0,
    /// An F32 matrix: the router, the engram linears, and the indexer projections. The reduce
    /// kernel reads it raw.
    f32_matrix,
    planes: kernels.PlaneForm,
    /// An expert tensor: its bytes go to the expert frames.
    expert: ExpertForm,
};

/// The bytes of one weight. A stacked matrix and a widened tensor gather at upload.
pub const Source = union(enum) {
    bytes: []const u8,
    /// BF16 or F16 values that widen to f32.
    half: struct { bytes: []const u8, dtype: dtype.GgmlType },
    /// Rows of the same form back to back, in part order.
    concat: struct { parts: [2][]const u8, n: u32 },
};

/// One weight of the walk. A matrix holds `out` outputs of `in` values. A vector holds `in` values.
pub const Item = struct {
    name: []const u8,
    form: Form,
    in: u32,
    out: u32,
    source: Source,

    /// The views of the item in the small arena and in the quants arena, in alloc order. A zero
    /// entry places nothing. An expert item places nothing in the arenas.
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
            .planes => |form| {
                const blocks = out * (in / form.blockValues());
                const sizes = form.planeBytes();
                for (sizes[1..], 0..) |bytes, i| {
                    quants[i] = blocks * bytes;
                }
                return .{ .small = blocks * sizes[0], .quants = quants };
            },
            .expert => unreachable, // An expert item lives in the frames.
        }
    }

    /// The bytes of the item on the device: in the arenas, or in the frames of every expert.
    pub fn deviceBytes(self: Item) u64 {
        switch (self.form) {
            .expert => |e| {
                const blocks = @as(u64, self.out) * (self.in / kquant_block_values);
                return blocks * e.quant.blockBytes();
            },
            else => {
                const b = self.arenaBytes();
                var total = b.small;
                for (b.quants) |q| {
                    total += q;
                }

                return total;
            },
        }
    }
};

pub const Error = weights_mod.Error || error{ ModelShapeUnsupported, WeightSizeMismatch };

/// The largest view of each arena, which sizes the upload stage.
pub const Largest = struct { small: u64, quants: u64 };

/// The device bytes of the weights of a file by home.
pub const HomeBytes = struct {
    /// The bytes of the weight arenas.
    resident: u64 = 0,
    /// The bytes of every expert in the expert frames: one frame of each layer times the experts.
    on_demand: u64 = 0,
};

/// One device weight of a layer.
pub const DeviceWeight = union(enum) {
    vector: View,
    matrix: kernels.Q80Weight,
};

/// The quants of the expert matrices of one layer in the expert frames, and the views that the
/// frame form of each grouped linear binds.
pub const LayerFrames = struct {
    gate_up: FrameWeight,
    down: FrameWeight,
    gate_up_quant: KQuant,
    down_quant: KQuant,
};

/// The device weights of one layer.
pub const LayerWeights = struct {
    weights: std.EnumArray(Field, ?DeviceWeight) = .initFill(null),
    /// Set by the down tensor of the layer.
    frames: ?LayerFrames = null,

    pub fn vector(self: *const LayerWeights, field: Field) View {
        return self.weights.get(field).?.vector;
    }

    pub fn matrix(self: *const LayerWeights, field: Field) kernels.Q80Weight {
        return self.weights.get(field).?.matrix;
    }
};

/// The device weights outside the layers.
pub const HeadWeights = struct {
    output_mix_norm: View,
    output_mix_down: kernels.Q80Weight,
    output_mix_up: kernels.Q80Weight,
    head: kernels.PlaneWeight,
};

/// The expert frames that take the `on_demand` expert matrices of an upload.
pub const OnDemand = struct {
    store: *frame_store.FrameStore,
    /// The frame table of each layer, in its boot state.
    tables: []const expert_frames.ExpertFrames,
};

/// The sink that uploads each weight and keeps its views in the tables of the runner.
pub const UploadSink = struct {
    ctx: *const vulkan_ctx.Context,
    gpa: Allocator,
    memory: *gpu_weights.WeightMemory,
    stage: *kernels.UploadStage,
    layers: []LayerWeights,
    head: *HeadWeights,
    frames: OnDemand,
    /// The host bytes of the gathered weight or of the planes of one expert in flight.
    scratch: std.ArrayList(u8) = .empty,
    /// The f32 values of the widened half tensor in flight.
    widened: std.ArrayList(f32) = .empty,
    /// The count of weight views past the storage range that the device reports.
    past_range: u32 = 0,
    /// The file bytes that went into the expert frames, and the time of their fill.
    fill_bytes: u64 = 0,
    fill_ns: u64 = 0,

    pub fn deinit(self: *UploadSink) void {
        self.scratch.deinit(self.gpa);
        self.widened.deinit(self.gpa);
    }

    pub fn put(self: *UploadSink, site: Site, item: Item) !void {
        switch (item.form) {
            .expert => |e| {
                const t0 = core_log.now();
                try self.putExpert(site.layer.index, site.layer.field, e, item);
                self.fill_ns += time.rawElapsedNs(t0, core_log.now());
                self.fill_bytes += item.source.bytes.len;
                return;
            },
            else => {},
        }

        const bytes = try self.gather(item);
        switch (item.form) {
            .vector => {
                const t = vectorTensor(bytes);
                const view = try self.memory.vector(self.stage, item.name, &t);
                self.keep(site, .{ .vector = view });
            },
            .q8_0, .f32_matrix => {
                const quant: WeightQuant = if (item.form == .q8_0) .q8_0 else .f32;
                const t = matrixTensor(quant, bytes, item.in, item.out);
                const weight = try self.memory.matrix(self.stage, quant, item.name, &t);
                self.logView(item.name, weight.quants);
                self.keep(site, .{ .matrix = weight });
            },
            .planes => |form| {
                assert(site == .head);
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
                self.head.head = weight;
            },
            .expert => unreachable, // Handled above.
        }
    }

    /// Fill the bytes of each expert of an expert tensor into its frame. The tensor holds the
    /// outputs of expert e at `e * out / experts`.
    fn putExpert(self: *UploadSink, layer: u32, field: Field, form: ExpertForm, item: Item) !void {
        const store = self.frames.store;
        const table = &self.frames.tables[layer];
        const experts = store.experts;
        const tensor = item.source.bytes;
        const expert_bytes = expertFileBytes(item, experts);
        if (tensor.len != @as(u64, experts) * expert_bytes) return error.WeightSizeMismatch;

        const part_bytes = form.quant.partBytes();
        const blocks = expert_bytes / form.quant.blockBytes();
        var outs: [kernels.planes_max][]u8 = @splat(&.{});
        if (!form.quant.isWhole()) {
            assert(form.offset == 0);
            try self.scratch.resize(self.gpa, expert_bytes);
            var at: usize = 0;
            for (part_bytes, 0..) |b, i| {
                outs[i] = self.scratch.items[at..][0 .. blocks * b];
                at += blocks * b;
            }
        }

        for (0..experts) |e| {
            const src = tensor[e * expert_bytes ..][0..expert_bytes];
            const expert: u32 = @intCast(e);
            if (form.quant.isWhole()) {
                try store.fillAt(layer, table, form.part, expert, form.offset, src);
                continue;
            }

            kernels.splitPlanes(form.quant.planeForm(), src, outs[0..part_bytes.len]);
            for (outs[0..part_bytes.len], 0..) |bytes, i| {
                try store.fill(layer, table, form.part + @as(u32, @intCast(i)), expert, bytes);
            }
        }

        // The down tensor is the last expert tensor of a layer, so every part is filled here.
        if (field != .ffn_down_exps) return;

        // The down tensor holds `d` outputs of `expert_ffn` inputs for each expert.
        const shape = form.shape;
        assert(store.partCount(layer) == shape.n);
        const d = item.out / experts;
        const ffn = item.in;
        self.layers[layer].frames = .{
            .gate_up = frameWeight(store, layer, 0, 1, d, experts * 2 * ffn),
            .down = frameWeight(store, layer, 1, shape.n - 1, ffn, item.out),
            .gate_up_quant = shape.gate_up,
            .down_quant = shape.down,
        };
    }

    /// The bytes of `item`: the tensor bytes, or the gathered or widened bytes in `scratch`.
    fn gather(self: *UploadSink, item: Item) Allocator.Error![]const u8 {
        switch (item.source) {
            .bytes => |b| return b,
            .concat => |c| {
                self.scratch.clearRetainingCapacity();
                for (c.parts[0..c.n]) |p| {
                    try self.scratch.appendSlice(self.gpa, p);
                }

                return self.scratch.items;
            },
            .half => |h| {
                try self.widened.resize(self.gpa, h.bytes.len / 2);
                const out = self.widened.items;
                switch (h.dtype) {
                    .bf16 => widen.widenBf16(h.bytes, out),
                    .f16 => widen.widenF16(h.bytes, out),
                    else => unreachable, // The walk puts a half source for BF16 and F16 alone.
                }

                return std.mem.sliceAsBytes(out);
            },
        }
    }

    /// Log a view that passes the storage range that the device reports.
    fn logView(self: *UploadSink, name: []const u8, view: View) void {
        const range = self.ctx.buffer_limits.storage_range;
        if (view.range <= range) return;

        self.past_range += 1;
        log.info("weight view {s}: {d} MiB, past the reported storage range of {d} MiB", .{
            name, view.range >> 20, range >> 20,
        });
    }

    fn keep(self: *UploadSink, site: Site, weight: DeviceWeight) void {
        switch (site) {
            .layer => |at| {
                const l = &self.layers[at.index];
                assert(l.weights.get(at.field) == null);
                l.weights.set(at.field, weight);
            },
            .output_mix_norm => self.head.output_mix_norm = weight.vector,
            .output_mix_down => self.head.output_mix_down = weight.matrix,
            .output_mix_up => self.head.output_mix_up = weight.matrix,
            .head => unreachable, // The head is a plane weight.
        }
    }
};

/// The sink of `guard`: each weight must hold the dtype of its device form, which the walk checks.
const DtypeSink = struct {
    pub fn put(_: *DtypeSink, _: Site, _: Item) Error!void {}
};

/// The sink of `homeBytes`.
const SizeSink = struct {
    bytes: HomeBytes = .{},

    pub fn put(self: *SizeSink, _: Site, item: Item) Error!void {
        switch (item.form) {
            .expert => self.bytes.on_demand += item.deviceBytes(),
            else => self.bytes.resident += item.deviceBytes(),
        }
    }
};

/// The sink of `frameShapes`: the frame shape of the expert tensors of each layer.
const ShapeSink = struct {
    shapes: []FrameShape,

    pub fn put(self: *ShapeSink, site: Site, item: Item) Error!void {
        const form = switch (item.form) {
            .expert => |e| e,
            else => return,
        };
        const shape = &self.shapes[site.layer.index];
        // The three expert tensors of a layer name one shape.
        if (shape.n == 0) {
            shape.* = form.shape;
        }
        assert(std.meta.eql(shape.*, form.shape));
    }
};

/// The sink of `planArenas`: each view lands where the upload puts it.
const PlanSink = struct {
    gpa: Allocator,
    small: kernels.VramArena.Packing,
    quants: kernels.VramArena.Packing,
    largest: Largest = .{ .small = 0, .quants = 0 },

    pub fn put(self: *PlanSink, _: Site, item: Item) (Error || Allocator.Error)!void {
        if (item.form == .expert) return;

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

/// Refuse a file that a device kernel cannot read: a shape past a rule of a device kernel, or a
/// dtype that no kernel of the device step takes. A file value can break each rule, so each one
/// is a typed error here, before any allocation, in every build mode.
pub fn guard(card: *const loader.ModelCard, refs: []const loader.TensorRef) Error!void {
    try weights_mod.requireCard(card);
    const q = card.qwen4.?;
    const g = card.gdn.?;
    const m = card.moe.?;
    const d = card.embedding_length;

    // Each rule names the kernel bound that it keeps.
    const rules = [_]struct { ok: bool, text: []const u8 }{
        .{ .ok = q.streams == streams_device, .text = "the row must hold 4 residual streams" },
        .{
            .ok = q.mix_rank % 32 == 0 and q.streams * q.mix_rank / 32 == mix_lanes,
            .text = "the stream mix must fill 32 lanes with Q8_0 blocks of the rank",
        },
        .{ .ok = d % 256 == 0, .text = "the width must be a multiple of 256" },
        .{ .ok = g.state_size == gdn_head_width, .text = "a GDN head must be 128 wide" },
        .{
            .ok = m.expert_ffn % kquant_block_values == 0,
            .text = "the expert width must be a multiple of 256",
        },
        .{ .ok = m.experts <= limits.moe_experts_max, .text = "too many experts" },
        .{ .ok = m.experts_used <= limits.moe_used_max, .text = "too many experts per row" },
        .{ .ok = card.vocab_size <= limits.max_vocab, .text = "the vocabulary is too large" },
    };
    for (rules) |rule| {
        if (rule.ok) continue;
        refuse("the fused GPU runner cannot run this file: {s}", .{rule.text});
        return error.ModelShapeUnsupported;
    }

    var sink: DtypeSink = .{};
    try walk(card, refs, &sink);
}

/// Hand every device weight of the file to `sink.put(site, item)`, in upload order: each layer,
/// then the weights outside the layers. A missing tensor is `error.MissingTensor`, and a dtype
/// that no device form takes is `error.UnsupportedWeightDtype`.
pub fn walk(card: *const loader.ModelCard, refs: []const loader.TensorRef, sink: anytype) !void {
    try weights_mod.requireCard(card);
    var layer: u32 = 0;
    while (layer < card.n_layers) : (layer += 1) {
        for (std.enums.values(Role)) |role| {
            if (!weights_mod.holds(card, role, layer)) continue;
            const field = Field.ofRole(role) orelse continue;

            const t = try roleTensor(refs, role, layer);
            try sink.put(layerSite(layer, field), try plainItem(role, t));
        }

        try sink.put(layerSite(layer, .ffn_router), try routerItem(card, refs, layer));
        try sink.put(layerSite(layer, .ffn_gate_up_shexp), try sharedItem(card, refs, layer));
        try putExperts(sink, card, refs, layer);
    }

    // The weights outside the layers.
    const norm = try tensor_lookup.findRequired(refs, weights_mod.output_mix_norm_tensor);
    try sink.put(.output_mix_norm, try vectorItem(weights_mod.output_mix_norm_tensor, norm));
    const down = try tensor_lookup.findRequired(refs, weights_mod.output_mix_down_tensor);
    try sink.put(.output_mix_down, try q80Item(weights_mod.output_mix_down_tensor, down));
    const up = try tensor_lookup.findRequired(refs, weights_mod.output_mix_up_tensor);
    try sink.put(.output_mix_up, try q80Item(weights_mod.output_mix_up_tensor, up));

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

/// The device bytes of the walk by home.
pub fn homeBytes(card: *const loader.ModelCard, refs: []const loader.TensorRef) Error!HomeBytes {
    var sink: SizeSink = .{};
    try walk(card, refs, &sink);
    return sink.bytes;
}

/// The frame shape of each layer into `shapes`, one entry per layer. The frame store takes
/// `FrameShape.parts`, and `planFrames` takes `FrameShape.frameBytes`.
pub fn frameShapes(
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
    shapes: []FrameShape,
) Error!void {
    assert(shapes.len == card.n_layers);
    @memset(shapes, .{});
    var sink: ShapeSink = .{ .shapes = shapes };
    try walk(card, refs, &sink);
    for (shapes) |shape| {
        assert(shape.n >= 2);
        assert(shape.n <= frame_parts_max);
    }
}

/// The frame shape of a layer with `gate_up` gate and up tensors and `down` down tensors: the
/// gate-up part, then the down parts. A block of whole words stays one part.
pub fn frameShapeOf(d: u32, expert_ffn: u32, gate_up: KQuant, down: KQuant) FrameShape {
    assert(d % kquant_block_values == 0);
    assert(expert_ffn % kquant_block_values == 0);
    assert(gate_up.isWhole());
    var shape: FrameShape = .{ .gate_up = gate_up, .down = down };
    // The gate outputs, then the up outputs, of `d` inputs each.
    const gate_up_blocks = 2 * @as(u64, expert_ffn) * (d / kquant_block_values);
    shape.strides[0] = gate_up_blocks * gate_up.blockBytes();
    shape.n = 1;
    const down_blocks = @as(u64, d) * (expert_ffn / kquant_block_values);
    for (down.partBytes()) |bytes| {
        shape.strides[shape.n] = down_blocks * bytes;
        shape.n += 1;
    }

    // A kernel reads every part as `uint` words.
    for (shape.parts()) |stride| {
        assert(stride % @sizeOf(u32) == 0);
    }
    return shape;
}

/// The dry run of the walk over both arenas: each segment holds what the upload puts in it. The
/// arenas hold no expert.
pub fn planArenas(
    memory: *gpu_weights.WeightMemory,
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
) !Largest {
    const gpa = memory.small.gpa;
    var sink: PlanSink = .{
        .gpa = gpa,
        .small = .init(memory.small.packing.seg_capacity, memory.small.packing.align_bytes),
        .quants = .init(memory.quants.packing.seg_capacity, memory.quants.packing.align_bytes),
    };
    defer sink.small.deinit(gpa);
    defer sink.quants.deinit(gpa);

    try walk(card, refs, &sink);
    try memory.small.setPlan(&sink.small);
    try memory.quants.setPlan(&sink.quants);
    return sink.largest;
}

// -- helpers ----------------------------------------------------------------

fn layerSite(index: u32, field: Field) Site {
    return .{ .layer = .{ .index = index, .field = field } };
}

/// The item of a role that uploads alone: a vector, an engram linear or an indexer projection in
/// f32, or a Q8_0 matrix.
fn plainItem(role: Role, t: *const Tensor) Error!Item {
    if (role.kind() == .vector) return vectorItem(@tagName(role), t);
    const float = switch (role) {
        .ple_key, .ple_value, .indexer_q_proj, .indexer_k_proj => true,
        else => false,
    };
    if (!float) return q80Item(@tagName(role), t);

    return .{
        .name = @tagName(role),
        .form = .f32_matrix,
        .in = @intCast(t.shape[0]),
        .out = @intCast(t.shape[1]),
        .source = try floatSource(@tagName(role), t),
    };
}

/// An f32 vector of every value of `t`. A conv weight of two dims is one vector of its taps.
fn vectorItem(name: []const u8, t: *const Tensor) Error!Item {
    const source = try floatSource(name, t);
    const values = switch (source) {
        .bytes => |b| b.len / @sizeOf(f32),
        .half => |h| h.bytes.len / 2,
        .concat => unreachable, // `floatSource` gives no stack.
    };
    return .{ .name = name, .form = .vector, .in = @intCast(values), .out = 1, .source = source };
}

fn q80Item(name: []const u8, t: *const Tensor) Error!Item {
    try requireDtype(name, t.dtype, .q8_0);
    return .{
        .name = name,
        .form = .q8_0,
        .in = @intCast(t.shape[0]),
        .out = @intCast(t.shape[1]),
        .source = .{ .bytes = t.data },
    };
}

/// The f32 bytes of `t`, or its half values that widen at upload.
fn floatSource(name: []const u8, t: *const Tensor) Error!Source {
    return switch (t.dtype) {
        .f32 => .{ .bytes = t.data },
        .bf16, .f16 => .{ .half = .{ .bytes = t.data, .dtype = t.dtype } },
        else => {
            refuse("tensor {s}: the fused GPU runner reads f32, bf16, or f16 here, and the file " ++
                "holds {t}", .{ name, t.dtype });
            return error.UnsupportedWeightDtype;
        },
    };
}

/// The router of a layer: the outputs of the experts, then the shared expert gate as output
/// `experts`.
fn routerItem(
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
    layer: u32,
) Error!Item {
    const m = card.moe.?;
    const router = try roleTensor(refs, .ffn_gate_inp, layer);
    const shared = try roleTensor(refs, .ffn_gate_inp_shexp, layer);
    try requireDtype("ffn_gate_inp", router.dtype, .f32);
    try requireDtype("ffn_gate_inp_shexp", shared.dtype, .f32);
    return .{
        .name = "ffn_gate_inp",
        .form = .f32_matrix,
        .in = card.embedding_length,
        .out = m.experts + 1,
        .source = .{ .concat = .{ .parts = .{ router.data, shared.data }, .n = 2 } },
    };
}

/// The stacked gate and up matrix of the shared expert: the gate outputs, then the up outputs.
fn sharedItem(
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
    layer: u32,
) Error!Item {
    const m = card.moe.?;
    const gate = try roleTensor(refs, .ffn_gate_shexp, layer);
    const up = try roleTensor(refs, .ffn_up_shexp, layer);
    try requireDtype("ffn_gate_shexp", gate.dtype, .q8_0);
    try requireDtype("ffn_up_shexp", up.dtype, .q8_0);
    return .{
        .name = "ffn_gate_up_shexp",
        .form = .q8_0,
        .in = card.embedding_length,
        .out = 2 * m.shared_ffn,
        .source = .{ .concat = .{ .parts = .{ gate.data, up.data }, .n = 2 } },
    };
}

/// The three expert tensors of a layer: the gate bytes and then the up bytes into part 0 of each
/// frame, then the down bytes into the parts after it.
fn putExperts(
    sink: anytype,
    card: *const loader.ModelCard,
    refs: []const loader.TensorRef,
    layer: u32,
) !void {
    const m = card.moe.?;
    const d = card.embedding_length;
    const gate = try roleTensor(refs, .ffn_gate_exps, layer);
    const up = try roleTensor(refs, .ffn_up_exps, layer);
    const down = try roleTensor(refs, .ffn_down_exps, layer);
    const gate_up_quant = try expertQuant("ffn_gate_exps", gate.dtype, &.{ .q4_k, .q5_k });
    _ = try expertQuant("ffn_up_exps", up.dtype, &.{gate_up_quant});
    const down_quant = try expertQuant("ffn_down_exps", down.dtype, &.{ .q5_k, .q6_k });
    const shape = frameShapeOf(d, m.expert_ffn, gate_up_quant, down_quant);

    // The gate bytes of one expert fill the first half of part 0.
    const gate_bytes = shape.strides[0] / 2;
    const parts = [3]struct { t: *const Tensor, field: Field, part: u32, offset: u64 }{
        .{ .t = gate, .field = .ffn_gate_exps, .part = 0, .offset = 0 },
        .{ .t = up, .field = .ffn_up_exps, .part = 0, .offset = gate_bytes },
        .{ .t = down, .field = .ffn_down_exps, .part = 1, .offset = 0 },
    };
    for (parts) |p| {
        const quant = KQuant.of(p.t.dtype).?;
        try sink.put(layerSite(layer, p.field), .{
            .name = @tagName(p.field),
            .form = .{ .expert = .{
                .quant = quant,
                .shape = shape,
                .part = p.part,
                .offset = p.offset,
            } },
            .in = @intCast(p.t.shape[0]),
            .out = @intCast(p.t.shape[1] * m.experts),
            .source = .{ .bytes = p.t.data },
        });
    }
}

/// The K-quant of an expert tensor among `allowed`, or the typed refusal.
fn expertQuant(name: []const u8, got: dtype.GgmlType, allowed: []const KQuant) Error!KQuant {
    if (KQuant.of(got)) |q| {
        if (std.mem.indexOfScalar(KQuant, allowed, q) != null) return q;
    }

    refuse("tensor {s}: the fused GPU runner reads no {t} expert here", .{ name, got });
    return error.UnsupportedWeightDtype;
}

/// The file bytes of one expert of an expert item.
fn expertFileBytes(item: Item, experts: u32) u64 {
    assert(item.out % experts == 0);
    return item.deviceBytes() / experts;
}

/// The views of `n` parts of `layer` from part `first`, with the frame table of the layer.
fn frameWeight(
    store: *const frame_store.FrameStore,
    layer: u32,
    first: u32,
    n: u32,
    in_features: u32,
    rows: u32,
) FrameWeight {
    assert(n >= 1);
    assert(n <= FrameWeight.parts_max);
    const none: View = .{ .buffer = .null_handle, .offset = 0, .range = 0 };
    var weight: FrameWeight = .{
        .device = @splat(none),
        .host = @splat(none),
        .table = store.tableView(layer),
        .in_features = in_features,
        .rows = rows,
    };
    for (0..n) |i| {
        const views = store.partViews(layer, first + @as(u32, @intCast(i)));
        weight.device[i] = views.device;
        weight.host[i] = views.host;
    }

    return weight;
}

fn roleTensor(refs: []const loader.TensorRef, role: Role, layer: u32) Error!*const Tensor {
    var buf: [tensor_lookup.role_name_bytes_max]u8 = undefined;
    return tensor_lookup.findRequired(refs, weights_mod.roleName(&buf, role, layer));
}

fn requireDtype(name: []const u8, got: dtype.GgmlType, want: dtype.GgmlType) Error!void {
    if (got == want) return;

    refuse("tensor {s}: the fused GPU runner reads {t} here, and the file holds {t}", .{
        name, want, got,
    });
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
const test_fixtures = @import("../../core/test_fixtures.zig");
const test_gguf = @import("../testing/test_gguf.zig");
const parser = @import("../../io/gguf/parser.zig");

/// The frame bytes of the three layer classes of the real file: Q4_K and Q5_K, Q4_K and Q6_K, Q5_K
/// and Q6_K, at d = 2048, an expert width of 512, and 256 values a block.
const real_frame_bytes = [3]u64{ 1_900_544, 2_039_808, 2_301_952 };

test "frameShapeOf: the three frame classes of the real file" {
    const classes = [3][2]KQuant{ .{ .q4_k, .q5_k }, .{ .q4_k, .q6_k }, .{ .q5_k, .q6_k } };
    for (classes, real_frame_bytes) |c, want| {
        const shape = frameShapeOf(2048, 512, c[0], c[1]);
        try testing.expectEqual(want, shape.frameBytes());
        try testing.expectEqual(@as(u32, if (c[1] == .q6_k) 5 else 2), shape.n);
    }

    // The Q6_K down planes: d, ql, qh, and the scales of 4096 blocks.
    const q6 = frameShapeOf(2048, 512, .q4_k, .q6_k);
    const parts = [_]u64{ 1_179_648, 8_192, 524_288, 262_144, 65_536 };
    try testing.expectEqualSlices(u64, &parts, q6.parts());
}

test "the walk over the real Qwen4 header gives the byte classes of the plan, headers only" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const path = test_fixtures.path(arena, "Qwen4-35B-A3B-UD-Q4_K_XL") catch |err| switch (err) {
        error.SkipZigTest => return error.SkipZigTest,
        else => return err,
    };

    // The map stays lazy, and no sink below reads a tensor byte.
    const options: loader.LoadOptions = .{ .prefault = false, .quiet = true };
    var loaded = try loader.loadWith(testing.io, arena, path, options);
    defer loaded.close();
    const card = &loaded.card;
    try guard(card, loaded.tensors);

    const shapes = try arena.alloc(FrameShape, card.n_layers);
    try frameShapes(card, loaded.tensors, shapes);
    var row_bytes: u64 = 0;
    for (shapes, 0..) |*shape, layer| {
        const class: usize = if (layer < 16) 0 else if (layer < 24) 1 else 2;
        try testing.expectEqual(real_frame_bytes[class], shape.frameBytes());
        row_bytes += shape.frameBytes();
    }
    try testing.expectEqual(@as(u64, 83_558_400), row_bytes);

    const homes = try homeBytes(card, loaded.tensors);
    try testing.expectEqual(@as(u64, 256) * row_bytes, homes.on_demand);
    // The indexer of the 10 attention layers adds two f32 projections of 512 and 128 outputs of
    // 2048 values, and two norm weights of 128 values.
    const indexer: u64 = 10 * (2048 * (512 + 128) + 2 * 128) * 4;
    try testing.expectEqual(@as(u64, 2_452_982_272) + indexer, homes.resident);
}

test "the walk sizes the device-shaped Qwen4 file by the rule of the plan" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const files = try test_gguf.buildQwen4Device(arena, .{ .shards = 1 });
    const name = "qwen4-device.gguf";
    const parsed = try parser.parse(arena, files[0].bytes);
    const card = try loader.cardFromParsed(parsed, name, .debug);
    const refs = try loader.bindTensors(arena, parsed, files[0].bytes, name, .debug);
    try guard(&card, refs);

    // Q4_K and Q5_K, Q4_K and Q6_K, Q5_K and Q6_K at d = 256 and an expert width of 256.
    const classes = [3]u64{
        2 * 256 * 144 + 256 * 176,
        2 * 256 * 144 + 256 * 210,
        2 * 256 * 176 + 256 * 210,
    };
    const shapes = try arena.alloc(FrameShape, card.n_layers);
    try frameShapes(&card, refs, shapes);
    var row_bytes: u64 = 0;
    for (shapes, 0..) |*shape, layer| {
        try testing.expectEqual(classes[layer / 2], shape.frameBytes());
        row_bytes += shape.frameBytes();
    }

    // The rule of the plan: every tensor but the experts and the two token tables, with each half
    // value at 4 bytes.
    var resident: u64 = 0;
    for (refs) |r| {
        const skip = [_][]const u8{ "_exps.", loader.embed_tensor };
        var skipped = std.mem.eql(u8, r.name, weights_mod.engram_table_tensor);
        for (skip) |part| {
            skipped = skipped or std.mem.indexOf(u8, r.name, part) != null;
        }
        if (skipped) continue;

        const half = r.tensor.dtype == .bf16 or r.tensor.dtype == .f16;
        resident += r.tensor.data.len * @as(u64, if (half) 2 else 1);
    }

    const homes = try homeBytes(&card, refs);
    try testing.expectEqual(@as(u64, card.moe.?.experts) * row_bytes, homes.on_demand);
    try testing.expectEqual(resident, homes.resident);
}

/// A sink that fills the parts of one frame of each layer with the ranges of the expert items, by
/// the rule of `FrameStore.fillAt`.
const CoverSink = struct {
    experts: u32,
    covered: [8][frame_parts_max]u64 = @splat(@splat(0)),
    shapes: [8]FrameShape = @splat(.{}),

    pub fn put(self: *CoverSink, site: Site, item: Item) !void {
        const form = switch (item.form) {
            .expert => |e| e,
            else => return,
        };
        const layer = site.layer.index;
        self.shapes[layer] = form.shape;
        const covered = &self.covered[layer];
        const expert_bytes = expertFileBytes(item, self.experts);
        if (form.quant.isWhole()) {
            const stride = form.shape.strides[form.part];
            const at = covered[form.part];
            covered[form.part] = try frame_store.fillRange(at, stride, form.offset, expert_bytes);
            return;
        }

        const blocks = expert_bytes / form.quant.blockBytes();
        for (form.quant.partBytes(), 0..) |bytes, i| {
            const part = form.part + i;
            const stride = form.shape.strides[part];
            covered[part] = try frame_store.fillRange(covered[part], stride, 0, blocks * bytes);
        }
    }
};

test "walk: the expert tensors of a layer fill each part of its frame once, gate then up" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const files = try test_gguf.buildQwen4Device(arena, .{ .shards = 1 });
    const name = "qwen4-device.gguf";
    const parsed = try parser.parse(arena, files[0].bytes);
    const card = try loader.cardFromParsed(parsed, name, .debug);
    const refs = try loader.bindTensors(arena, parsed, files[0].bytes, name, .debug);

    var sink: CoverSink = .{ .experts = card.moe.?.experts };
    try walk(&card, refs, &sink);
    for (sink.covered[0..card.n_layers], sink.shapes[0..card.n_layers]) |covered, shape| {
        try testing.expectEqualSlices(u64, shape.parts(), covered[0..shape.n]);
    }
}
