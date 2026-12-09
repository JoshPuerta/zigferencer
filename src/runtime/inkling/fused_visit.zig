//! The device program of `InklingFusedRunner`: the scratch of a step, the kernels, the sets of
//! each visit, and the record of one step. The record walks the visit plan in its order, so this
//! file holds the order of the device step and no state of its own.
//!
//! Step. One step records the row table, the embedding norm, each visit of the plan, and the head
//! of the `want_logits` suffix into one command buffer. Each op of a visit runs over all rows
//! before the next op starts, as on the CPU runner. The ops that read a slot or a position (the
//! prep, the attention, and the conv kernels) read the rows of the step through the row table, a
//! buffer of `StepRowRecord` that the record writes with `cmdUpdateBuffer`. The other ops take the
//! row count in a push constant. So a recording holds its own table, and a decode ring recording
//! of the next position leaves the table of the running step alone.
//!
//! Transfers. A copy into a buffer that a dispatch or a copy of the step wrote waits behind
//! `barrierShaderToTransferWrite`, because a barrier with a read-only destination orders no write.
//!
//! Buffers. Every scratch buffer holds `rows_max` rows. A buffer with regions holds each region
//! at a multiple of `rows_max` rows, so each region starts at a multiple of 512 bytes and binds as
//! an aligned view. The record names a region by a push offset where the kernel takes one, and
//! by a view otherwise.
//!
//!   inputs   3 regions: the raw Q, K, V inputs of a visit with messages, and the raw FFN input
//!   normed   3 regions: the normed Q, K, V inputs, then region 0 holds the normed FFN input
//!   msgs     4 regions: the messages Q, K, V, FFN
//!   gate, low, gain_forget   3 regions: one per controller, region 0 also for the FFN one
//!   proj     the outputs of the projections: one stacked row per step row, or 3 regions
//!   route_logits, route_ids  one region per visit, kept for the whole step
//!   ffn_q8   a q8 build: the normed FFN input in the q8 row layout, the input of the gate-up
//!
//! Aliasing. The prep binds `proj` three times: Q and R read-write, and K, V, and the taps read
//! only. The Q and R rows and the K and V rows of one step row are disjoint ranges, and
//! `checkPrepQrShared` holds the Q and R pair apart. The split and the merge read Q, R, the sinks,
//! and the gate from `proj` through four read-only bindings.
//!
//! Matmuls. A Q8_0 matmul takes the kernel of the shared matmul rule. A step of more than
//! `row_matvec_max` rows takes the batch kernel or the GEMM, so such a step gives a row other
//! bits than a step of that row alone. Every other op gives a row the bits of the row alone. The
//! F32 router takes the F32 reduce (`LinearReduce.Quant.f32`): one dispatch for all rows.
//!
//! Input form. A `-Dmatmul-input=q8` build runs the expert gate-up over the q8 form of the FFN
//! input. The kernel that writes `normed` region 0 also writes `ffn_q8` in its epilogue: the FFN
//! mix of a visit without messages, and the FFN control of a visit with messages. The router reads
//! the f32 rows in both builds. An f32 build compiles no q8 branch.

const std = @import("std");
const builtin = @import("builtin");
const vk = @import("vulkan");

const kernels = @import("../../ops_vulkan/kernels.zig");
const vulkan_ctx = @import("../../ops_vulkan/vulkan_ctx.zig");
const gpu_profile = @import("../../ops_vulkan/gpu_profile.zig");
const dtype = @import("../../core/dtype.zig");
const limits = @import("../../core/limits.zig");
const kv_index = @import("../../core/kv_index.zig");
const loader = @import("../../io/gguf/loader.zig");
const inkling = @import("../../ops/inkling.zig");
const q8_input = @import("../../ops/q8_input.zig");
const layer_kernels = @import("../layer_kernels.zig");
const fused_commands = @import("../gpu/fused_commands.zig");
const fused_layer_kernels = @import("../gpu/fused_layer_kernels.zig");
const fused_pipelines = @import("../gpu/fused_pipelines.zig");
const matmul_kernel = @import("../gpu/matmul_kernel.zig");
const visits = @import("visits.zig");
const upload = @import("fused_upload.zig");

const LayerOp = @import("../../core/layer_op.zig").LayerOp;
const MatmulKernels = fused_pipelines.MatmulKernels;
const StepRowRecord = kernels.StepRowRecord;
const Stack = upload.Stack;
const View = vk.DescriptorBufferInfo;
const WeightQuant = layer_kernels.WeightQuant;
const assert = std.debug.assert;

const barrierShader = fused_commands.barrierShader;
const barrierShaderToTransfer = fused_commands.barrierShaderToTransfer;
const barrierShaderToTransferWrite = fused_commands.barrierShaderToTransferWrite;
const barrierTransferToShader = fused_commands.barrierTransferToShader;

const log = std.log.scoped(.runner);

/// The test runner fails a test that logs an error, and a refusal test expects this line.
const refusal_level: std.log.Level = if (builtin.is_test) .debug else .err;

// -- constants --------------------------------------------------------------

/// The rows of one step: the rows of every scratch buffer.
pub const rows_max: u32 = 128;

/// Whether the expert gate-up reads the q8 input form.
const q8 = q8_input.build_form == .q8;

/// The rows of one head dispatch.
pub const head_rows_max: u32 = kernels.LinearHead.rows_max;

/// The head dispatches of one step.
pub const head_chunks_max: u32 = rows_max / head_rows_max;

/// The lags of a conv stream: the inputs before the current token that its state keeps.
const lags: u32 = inkling.conv_taps - 1;

comptime {
    assert(rows_max <= limits.max_prefill_chunk);
    assert(rows_max % head_rows_max == 0);
    assert(rows_max * limits.moe_used_max <= limits.moe_group_pairs_max);
    assert(inkling.conv_taps == 4);
}

// -- types ------------------------------------------------------------------

/// The widths of one step row, from the card and the visit plan.
pub const Layout = struct {
    d: u32,
    q: u32,
    kv: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rank: u32,
    experts: u32,
    used: u32,
    ffn: u32,
    gate_rank: u32,
    depth: u32,
    visits: u32,
    /// The f32 elements of the conv state of one visit.
    conv: u32,
    vocab: u32,
    vocab_rows: u32,
    /// The widest stacked matrix: the stack of a global layer, or of a window layer.
    stack_max: u32,
    /// The rows of the logits buffer of one head dispatch.
    head_rows: u32,

    pub fn of(card: *const loader.ModelCard, depth: u32, logit_rows: u32) Layout {
        const k = card.inkling.?;
        const kv = card.n_kv_heads * card.head_dim;
        const d = card.embedding_length;
        assert(logit_rows >= 1);
        return .{
            .d = d,
            .q = card.n_heads * card.head_dim,
            .kv = kv,
            .heads = card.n_heads,
            .kv_heads = card.n_kv_heads,
            .head_dim = card.head_dim,
            .rank = k.rel_rank,
            .experts = card.moe.?.experts,
            .used = card.moe.?.experts_used,
            .ffn = card.moe.?.expert_ffn,
            .gate_rank = k.loop.gate_rank,
            .depth = depth,
            .visits = k.loop.visits(card.n_layers),
            .conv = lags * (2 * kv + 2 * d),
            .vocab = card.vocab_size,
            .vocab_rows = k.vocab_rows,
            .stack_max = @max(Stack.of(card, true).total, Stack.of(card, false).total),
            .head_rows = @min(logit_rows, head_rows_max),
        };
    }

    /// The first state element of a conv stream of a visit.
    fn streamOffset(self: Layout, s: enum { k, v, attn, ffn }) u32 {
        return switch (s) {
            .k => 0,
            .v => lags * self.kv,
            .attn => lags * 2 * self.kv,
            .ffn => lags * (2 * self.kv + self.d),
        };
    }
};

/// The scratch buffers of a step.
pub const Buf = enum {
    rows,
    cur,
    depth,
    inputs,
    normed,
    msgs,
    gate,
    low,
    gain_forget,
    proj,
    attn,
    out_proj,
    post,
    ffn_in,
    records,
    route_logits,
    route_ids,
    route_weights,
    offsets,
    order,
    used,
    act,
    ffn_q8,
    downs,
    head_normed,
    head_in,
    logits,
};

/// The 4-byte elements of buffer `b`.
pub fn bufElems(l: Layout, b: Buf) u64 {
    const r: u64 = rows_max;
    const d: u64 = l.d;
    const k: u64 = l.used;
    return switch (b) {
        .rows => r * @sizeOf(StepRowRecord) / 4,
        .cur, .out_proj, .post, .ffn_in, .head_normed, .head_in => r * d,
        .depth => r * l.depth * d,
        .inputs, .normed => 3 * r * d,
        .msgs => 4 * r * d,
        .gate, .gain_forget => 3 * r * 2 * d,
        .low => 3 * r * l.gate_rank,
        .proj => r * l.stack_max,
        .attn => r * l.q,
        .records => r * l.heads * limits.attn_rel_splits_max * (@as(u64, l.head_dim) + 2),
        .route_logits => @as(u64, l.visits) * r * l.experts,
        .route_ids => @as(u64, l.visits) * r * k,
        .route_weights, .order => r * k,
        .offsets, .used => @as(u64, l.experts) + 1,
        .act => r * k * l.ffn,
        .ffn_q8 => if (q8) r * q8_input.rowWords(l.d) else 0,
        .downs => r * k * d,
        .logits => @as(u64, l.head_rows) * l.vocab,
    };
}

/// The device bytes of the scratch of a step, the logits buffer excluded.
pub fn scratchBytes(l: Layout) u64 {
    var total: u64 = 0;
    for (std.enums.values(Buf)) |b| {
        if (b == .logits) continue;
        total += 4 * bufElems(l, b);
    }

    return total;
}

/// The scratch buffers of a runner. An empty buffer frees nothing.
pub const Scratch = struct {
    bufs: std.EnumArray(Buf, kernels.DeviceBuffer),
    align_bytes: u64,

    pub fn empty(ctx: *const vulkan_ctx.Context) Scratch {
        return .{
            .bufs = .initFill(.{ .ctx = ctx }),
            .align_bytes = ctx.buffer_limits.offset_alignment,
        };
    }

    pub fn alloc(self: *Scratch, l: Layout) !void {
        for (std.enums.values(Buf)) |b| {
            try self.bufs.getPtr(b).ensure(4 * bufElems(l, b));
        }
    }

    pub fn deinit(self: *Scratch) void {
        for (&self.bufs.values) |*buf| {
            buf.deinit();
        }
    }

    pub fn buffer(self: *const Scratch, b: Buf) vk.Buffer {
        return self.bufs.get(b).buffer;
    }

    /// The whole buffer as a binding.
    pub fn whole(self: *const Scratch, b: Buf) View {
        const buf = self.bufs.get(b);
        assert(buf.capacity >= 4);
        return .{ .buffer = buf.buffer, .offset = 0, .range = buf.capacity };
    }

    /// The `count` elements from element `first` as a binding. The offset must be aligned.
    pub fn view(self: *const Scratch, b: Buf, first: u64, count: u64) View {
        const buf = self.bufs.get(b);
        const offset = 4 * first;
        assert(offset % self.align_bytes == 0);
        assert(offset + 4 * count <= buf.capacity);
        return .{ .buffer = buf.buffer, .offset = offset, .range = 4 * count };
    }
};

/// The kernels of the device step.
pub const Kernels = struct {
    mix: kernels.InklingMix,
    gate: kernels.InklingGate,
    control: kernels.InklingControl,
    /// The FFN mix and control with the q8 epilogue, in a q8 build.
    mix_q8: if (q8) kernels.InklingMix else void,
    control_q8: if (q8) kernels.InklingControl else void,
    prep: kernels.InklingPrep,
    conv_res: kernels.InklingConvRes,
    sum_conv: kernels.MoeSumConv,
    topk: kernels.MoeTopK,
    groups: kernels.MoeGroups,
    gate_up: kernels.LinearGroup,
    down_iq4: ?kernels.LinearGroup,
    down_q2: ?kernels.LinearGroup,
    head: kernels.LinearHead,
    attn: kernels.InklingAttention,
    /// The F32 router. A step runs one router dispatch over all rows.
    router: kernels.LinearReduce,
    /// The Q8_0 matmul kernels of the shared matmul rule.
    linear: std.EnumArray(WeightQuant, ?MatmulKernels),

    pub const Needs = struct { iq4_nl: bool, q2_0: bool };

    pub fn init(
        self: *Kernels,
        ctx: *const vulkan_ctx.Context,
        kv_dtype: dtype.KvDtype,
        row_matvec_max: u32,
        needs: Needs,
    ) !void {
        const kv: kernels.InklingPrep.Kv = if (kv_dtype == .f32) .f32 else .f16;
        self.linear = .initFill(null);
        errdefer self.deinitLinear();
        const forms = matmul_kernel.quantForms(.q8_0, row_matvec_max, true);
        self.linear.set(.q8_0, try MatmulKernels.init(ctx, .q8_0, forms));
        self.router = try .init(ctx, .f32);
        errdefer self.router.deinit();

        self.mix = try .init(ctx);
        errdefer self.mix.deinit();
        self.gate = try .init(ctx);
        errdefer self.gate.deinit();
        self.control = try .init(ctx);
        errdefer self.control.deinit();
        self.mix_q8 = if (q8) try .initQ8(ctx) else {};
        errdefer if (q8) self.mix_q8.deinit();
        self.control_q8 = if (q8) try .initQ8(ctx) else {};
        errdefer if (q8) self.control_q8.deinit();
        self.prep = try .init(ctx, kv);
        errdefer self.prep.deinit();
        self.conv_res = try .init(ctx);
        errdefer self.conv_res.deinit();
        self.sum_conv = try .init(ctx);
        errdefer self.sum_conv.deinit();
        self.topk = try .init(ctx);
        errdefer self.topk.deinit();
        self.groups = try .init(ctx);
        errdefer self.groups.deinit();
        self.gate_up = try .init(ctx, if (q8) .iq2_xxs_q8_situ else .iq2_xxs_situ);
        errdefer self.gate_up.deinit();
        self.down_iq4 = if (needs.iq4_nl) try .init(ctx, .iq4_nl) else null;
        errdefer if (self.down_iq4) |*g| g.deinit();
        self.down_q2 = if (needs.q2_0) try .init(ctx, .q2_0) else null;
        errdefer if (self.down_q2) |*g| g.deinit();
        self.head = try .init(ctx, .softcap);
        errdefer self.head.deinit();
        self.attn = try .init(ctx, if (kv_dtype == .f32) .f32 else .f16);
    }

    pub fn deinit(self: *Kernels) void {
        self.attn.deinit();
        self.head.deinit();
        if (self.down_q2) |*g| {
            g.deinit();
        }
        if (self.down_iq4) |*g| {
            g.deinit();
        }
        self.gate_up.deinit();
        self.groups.deinit();
        self.topk.deinit();
        self.sum_conv.deinit();
        self.conv_res.deinit();
        self.prep.deinit();
        if (q8) {
            self.control_q8.deinit();
            self.mix_q8.deinit();
        }
        self.control.deinit();
        self.gate.deinit();
        self.mix.deinit();
        self.router.deinit();
        self.deinitLinear();
    }

    fn deinitLinear(self: *Kernels) void {
        for (&self.linear.values) |*entry| {
            if (entry.*) |*m| {
                m.deinit();
            }
            entry.* = null;
        }
    }

    fn matmulLayout(self: *const Kernels) vk.DescriptorSetLayout {
        return self.linear.getPtrConst(.q8_0).*.?.setLayout();
    }
};

/// The frame forms of the grouped expert linears. A runner with expert frames builds them.
pub const FrameKernels = struct {
    gate_up: kernels.LinearGroup,
    down_iq4: ?kernels.LinearGroup,
    down_q2: ?kernels.LinearGroup,

    pub fn init(ctx: *const vulkan_ctx.Context, needs: Kernels.Needs) !FrameKernels {
        var gate_up: kernels.LinearGroup = try .init(ctx, .iq2_xxs_situ_frames);
        errdefer gate_up.deinit();
        var down_iq4: ?kernels.LinearGroup = if (needs.iq4_nl)
            try .init(ctx, .iq4_nl_frames)
        else
            null;
        errdefer if (down_iq4) |*g| g.deinit();
        const down_q2: ?kernels.LinearGroup = if (needs.q2_0)
            try .init(ctx, .q2_0_frames)
        else
            null;
        return .{ .gate_up = gate_up, .down_iq4 = down_iq4, .down_q2 = down_q2 };
    }

    pub fn deinit(self: *FrameKernels) void {
        if (self.down_q2) |*g| {
            g.deinit();
        }
        if (self.down_iq4) |*g| {
            g.deinit();
        }
        self.gate_up.deinit();
    }

    fn down(self: *const FrameKernels, quant: upload.DownQuant) *const kernels.LinearGroup {
        return switch (quant) {
            .iq4_nl => &self.down_iq4.?,
            .q2_0 => &self.down_q2.?,
        };
    }
};

/// The sets of one visit. A null handle: the visit records no such dispatch.
pub const VisitSets = struct {
    mix_attn: vk.DescriptorSet = .null_handle,
    mix_msg: vk.DescriptorSet = .null_handle,
    down: [3]vk.DescriptorSet = @splat(.null_handle),
    gain_forget: [3]vk.DescriptorSet = @splat(.null_handle),
    control: vk.DescriptorSet = .null_handle,
    proj: [3]vk.DescriptorSet = @splat(.null_handle),
    prep: vk.DescriptorSet = .null_handle,
    split: vk.DescriptorSet = .null_handle,
    merge: vk.DescriptorSet = .null_handle,
    out_proj: vk.DescriptorSet = .null_handle,
    conv_res: vk.DescriptorSet = .null_handle,
    mix_ffn: vk.DescriptorSet = .null_handle,
    down_ffn: vk.DescriptorSet = .null_handle,
    gain_forget_ffn: vk.DescriptorSet = .null_handle,
    control_ffn: vk.DescriptorSet = .null_handle,
    router: vk.DescriptorSet = .null_handle,
    topk: vk.DescriptorSet = .null_handle,
    gate_up: vk.DescriptorSet = .null_handle,
    down_group: vk.DescriptorSet = .null_handle,
    sum_conv: vk.DescriptorSet = .null_handle,
};

/// The sets that no visit owns.
pub const SharedSets = struct {
    embed_norm: vk.DescriptorSet = .null_handle,
    gate: vk.DescriptorSet = .null_handle,
    groups: vk.DescriptorSet = .null_handle,
    head_mix: vk.DescriptorSet = .null_handle,
    head: [head_chunks_max]vk.DescriptorSet = @splat(.null_handle),
};

/// The descriptor pool and its two passes: a count pass sizes the pool, and a bind pass makes
/// each set from it. One walk serves both, so the count matches the sets by construction.
pub const Binder = struct {
    ctx: *const vulkan_ctx.Context,
    pool: vk.DescriptorPool,
    sets: u32 = 0,
    descriptors: u32 = 0,

    fn counting(self: *const Binder) bool {
        return self.pool == .null_handle;
    }

    pub fn make(
        self: *Binder,
        layout: vk.DescriptorSetLayout,
        infos: []const View,
    ) !vk.DescriptorSet {
        assert(infos.len >= 1);
        self.sets += 1;
        self.descriptors += @intCast(infos.len);
        if (self.counting()) return .null_handle;

        const layouts = [_]vk.DescriptorSetLayout{layout};
        const info: vk.DescriptorSetAllocateInfo = .{
            .descriptor_pool = self.pool,
            .descriptor_set_count = 1,
            .p_set_layouts = &layouts,
        };
        var set: vk.DescriptorSet = .null_handle;
        try self.ctx.vkd.allocateDescriptorSets(self.ctx.device, &info, @ptrCast(&set));
        assert(set != .null_handle);
        kernels.updateStorageBindings(self.ctx, set, infos);
        return set;
    }

    /// The pool of the sets that a count pass counted.
    pub fn createPool(ctx: *const vulkan_ctx.Context, counted: *const Binder) !vk.DescriptorPool {
        assert(counted.counting());
        assert(counted.sets >= 1);
        const sizes = [_]vk.DescriptorPoolSize{
            .{ .type = .storage_buffer, .descriptor_count = counted.descriptors },
        };
        return ctx.vkd.createDescriptorPool(ctx.device, &.{
            .max_sets = counted.sets,
            .pool_size_count = sizes.len,
            .p_pool_sizes = &sizes,
        }, null);
    }
};

/// The rows of one step as the record reads them.
pub const Step = struct {
    /// The row table, in step order.
    records: []const StepRowRecord,
    /// The first row of the `want_logits` suffix. `records.len`: no head.
    first_logit: u32,

    fn n(self: Step) u32 {
        return @intCast(self.records.len);
    }
};

/// What the step program reads beside the scratch: the weights, the state, and the plan. The
/// runner owns each of them.
pub const Program = struct {
    ctx: *const vulkan_ctx.Context,
    layout: Layout,
    params: loader.InklingParams,
    moe: loader.MoeParams,
    eps: f32,
    plan: *const visits.VisitPlan,
    kernels: *Kernels,
    scratch: *const Scratch,
    layers: []const upload.LayerWeights,
    head: *const upload.HeadWeights,
    /// The conv state of every (slot, visit), at `(slot * visits + visit) * conv`.
    conv: View,
    /// The KV regions of the global visits and of the window visits. Null: the plan holds no
    /// visit of the kind.
    global_kv: ?*const kernels.KvStore,
    window_kv: ?*const kernels.KvStore,
    n_slots: u32,
    max_seq: u32,
    ring_rows: u32,
    stage_in: vk.Buffer,
    stage_out: vk.Buffer,
    visit_sets: []VisitSets,
    shared: *SharedSets,
    /// The frame forms of the expert linears. Null: the expert matrices are resident.
    frame_kernels: ?*const FrameKernels = null,

    // -- sets ---------------------------------------------------------------

    /// Make the sets of every visit and the shared sets, or count them.
    pub fn bindAll(self: *const Program, b: *Binder) !void {
        try self.bindShared(b);
        for (self.plan.visits, 0..) |*visit, v| {
            try self.bindVisit(b, @intCast(v), visit);
        }
    }

    fn bindShared(self: *const Program, b: *Binder) !void {
        const s = self.scratch;
        const h = self.head;
        const k = self.kernels;
        const l = self.layout;
        const sh = self.shared;
        sh.embed_norm = try b.make(k.mix.core.pipeline.set_layout, &.{
            s.whole(.depth), s.whole(.cur), h.embed_norm, h.embed_norm, s.whole(.depth),
        });
        sh.gate = try b.make(k.gate.core.pipeline.set_layout, &.{
            s.whole(.inputs), s.whole(.msgs), s.whole(.gate),
        });
        sh.groups = try b.make(k.groups.pipeline.set_layout, &.{
            s.whole(.route_ids), s.whole(.offsets), s.whole(.order), s.whole(.used),
        });
        sh.head_mix = try b.make(k.mix.core.pipeline.set_layout, &.{
            s.whole(.depth), s.whole(.cur), h.output_query, h.output_norm, s.whole(.head_normed),
        });
        for (&sh.head, 0..) |*set, c| {
            const first = @as(u64, c) * head_rows_max * l.d;
            set.* = try b.make(k.head.setLayout(), &.{
                s.view(.head_in, first, @as(u64, head_rows_max) * l.d),
                h.head.plane(0),
                h.head.plane(1),
                h.head.plane(2),
                h.head.plane(3),
                s.whole(.logits),
            });
        }
    }

    fn bindVisit(self: *const Program, b: *Binder, v: u32, visit: *const visits.Visit) !void {
        const s = self.scratch;
        const k = self.kernels;
        const l = self.layout;
        const w = &self.layers[visit.layer];
        const sets = &self.visit_sets[v];
        const r: u64 = rows_max;
        const d: u64 = l.d;
        const msgs = visit.messages.len > 0;
        const mix_layout = k.mix.core.pipeline.set_layout;
        const matmul_layout = k.matmulLayout();

        // The attention inputs, the messages, and the Q, K, V controllers.
        const query = w.attn_query orelse w.attn_norm;
        const attn_out: Buf = if (msgs) .inputs else .normed;
        sets.mix_attn = try b.make(mix_layout, &.{
            s.whole(.depth), s.whole(.cur), query, w.attn_norm, s.whole(attn_out),
        });
        if (msgs) {
            const c = w.controllers.?;
            sets.mix_msg = try b.make(mix_layout, &.{
                s.whole(.depth), s.whole(.depth), w.msg_query.?, w.attn_norm, s.whole(.msgs),
            });
            for (0..3) |i| {
                sets.down[i] = try b.make(matmul_layout, &.{
                    s.view(.gate, i * r * 2 * d, r * 2 * d),
                    c[i].down.scales,
                    c[i].down.quants,
                    s.view(.low, i * r * l.gate_rank, r * l.gate_rank),
                });
                sets.gain_forget[i] = try b.make(matmul_layout, &.{
                    s.view(.low, i * r * l.gate_rank, r * l.gate_rank),
                    c[i].gain_forget.scales,
                    c[i].gain_forget.quants,
                    s.view(.gain_forget, i * r * 2 * d, r * 2 * d),
                });
            }
            sets.control = try b.make(k.control.core.pipeline.set_layout, &.{
                s.whole(.inputs), s.whole(.msgs), s.whole(.gain_forget), w.attn_norm,
                s.whole(.normed),
            });
        }

        // The projections: one stacked dispatch, or one per input over the part views.
        const stack = w.stack_parts;
        if (oneInput(visit)) {
            sets.proj[0] = try b.make(matmul_layout, &.{
                s.view(.normed, 0, r * d), w.stack.scales, w.stack.quants, s.whole(.proj),
            });
        } else {
            var region: u64 = 0;
            for (0..3) |p| {
                const part = partWeight(&w.stack, stack, @intCast(p));
                sets.proj[p] = try b.make(matmul_layout, &.{
                    s.view(.normed, p * r * d, r * d),
                    part.scales,
                    part.quants,
                    s.view(.proj, region, r * part.out_features),
                });
                region += r * part.out_features;
            }
        }

        // The prep and the attention over the KV regions of the visit.
        const kv = self.regions(visit);
        sets.prep = try b.make(k.prep.core.pipeline.set_layout, &.{
            s.whole(.rows), s.whole(.proj), s.whole(.proj), s.whole(.proj), w.q_clip, w.rel_clip,
            w.k_conv,       w.v_conv,       self.conv,      kv.k,           kv.v,
        });
        kernels.AttentionSplit.assertKBinding(kv.k);
        sets.split = try b.make(k.attn.split.set_layout, &.{
            s.whole(.proj), kv.k,       kv.v, s.whole(.records), s.whole(.rows), s.whole(.proj),
            s.whole(.proj), w.rel_bias,
        });
        sets.merge = try b.make(k.attn.merge.set_layout, &.{
            s.whole(.records), s.whole(.attn), s.whole(.rows), s.whole(.proj),
        });
        sets.out_proj = try b.make(matmul_layout, &.{
            s.whole(.attn), w.output.scales, w.output.quants, s.whole(.out_proj),
        });
        sets.conv_res = try b.make(k.conv_res.core.pipeline.set_layout, &.{
            s.whole(.rows), s.whole(.out_proj), w.post_conv, self.conv, s.whole(.cur),
            s.whole(.post), s.whole(.ffn_in),
        });

        // The FFN input and its controller.
        const ffn_out: Buf = if (msgs) .inputs else .normed;
        if (q8 and !msgs) {
            sets.mix_ffn = try b.make(k.mix_q8.core.pipeline.set_layout, &.{
                s.whole(.depth),  s.whole(.ffn_in), w.ffn_query, w.ffn_norm, s.whole(ffn_out),
                s.whole(.ffn_q8),
            });
        } else {
            sets.mix_ffn = try b.make(mix_layout, &.{
                s.whole(.depth), s.whole(.ffn_in), w.ffn_query, w.ffn_norm, s.whole(ffn_out),
            });
        }
        if (msgs) {
            const c = w.controllers.?[3];
            sets.down_ffn = try b.make(matmul_layout, &.{
                s.view(.gate, 0, r * 2 * d),
                c.down.scales,
                c.down.quants,
                s.view(.low, 0, r * l.gate_rank),
            });
            sets.gain_forget_ffn = try b.make(matmul_layout, &.{
                s.view(.low, 0, r * l.gate_rank),
                c.gain_forget.scales,
                c.gain_forget.quants,
                s.view(.gain_forget, 0, r * 2 * d),
            });
            if (q8) {
                sets.control_ffn = try b.make(k.control_q8.core.pipeline.set_layout, &.{
                    s.whole(.inputs), s.whole(.msgs),   s.whole(.gain_forget), w.ffn_norm,
                    s.whole(.normed), s.whole(.ffn_q8),
                });
            } else {
                sets.control_ffn = try b.make(k.control.core.pipeline.set_layout, &.{
                    s.whole(.inputs), s.whole(.msgs), s.whole(.gain_forget), w.ffn_norm,
                    s.whole(.normed),
                });
            }
        }

        // The router, the routes, and the experts.
        const e: u64 = l.experts;
        sets.router = try b.make(matmul_layout, &.{
            s.view(.normed, 0, r * d),
            w.router.scales,
            w.router.quants,
            s.view(.route_logits, v * r * e, r * e),
        });
        sets.topk = try b.make(k.topk.pipeline.set_layout, &.{
            s.whole(.route_logits), w.bias, s.whole(.route_ids), s.whole(.route_weights),
        });
        if (w.frames) |*f| {
            try self.bindFrames(b, sets, f);
        } else {
            try self.bindResident(b, sets, w);
        }
        sets.sum_conv = try b.make(k.sum_conv.core.pipeline.set_layout, &.{
            s.whole(.rows),   s.whole(.downs), s.whole(.route_weights), w.ffn_post_conv, self.conv,
            s.whole(.ffn_in), s.whole(.cur),   s.whole(.depth),
        });
    }

    /// The sets of the resident expert linears of a visit.
    fn bindResident(
        self: *const Program,
        b: *Binder,
        sets: *VisitSets,
        w: *const upload.LayerWeights,
    ) !void {
        const s = self.scratch;
        const k = self.kernels;
        const r: u64 = rows_max;
        const d: u64 = self.layout.d;
        // The gate-up reads region 0 of `normed`, or its q8 form in a q8 build.
        const gate_up_in = if (q8) s.whole(.ffn_q8) else s.view(.normed, 0, r * d);
        sets.gate_up = try b.make(k.gate_up.setLayout(), &.{
            gate_up_in,         w.gate_up.plane(0), w.gate_up.plane(1),
            w.gate_up.plane(2), s.whole(.act),      s.whole(.offsets),
            s.whole(.order),    s.whole(.used),     k.gate_up.tableView().?,
        });
        sets.down_group = switch (w.down) {
            .iq4_nl => |*p| try b.make(k.down_iq4.?.setLayout(), &.{
                s.whole(.act),     p.plane(0),      p.plane(1),     s.whole(.downs),
                s.whole(.offsets), s.whole(.order), s.whole(.used), k.down_iq4.?.tableView().?,
            }),
            .q2_0 => |*q| try b.make(k.down_q2.?.setLayout(), &.{
                s.whole(.act),     q.scales,        q.quants,       s.whole(.downs),
                s.whole(.offsets), s.whole(.order), s.whole(.used),
            }),
        };
    }

    /// The sets of the frame forms of the expert linears of a visit. The binding order of a frame
    /// quant is the order of its resident quant, then the host parts, then the frame table. The
    /// views do not move after the boot, so the sets stay valid over every exchange.
    fn bindFrames(
        self: *const Program,
        b: *Binder,
        sets: *VisitSets,
        f: *const upload.LayerFrames,
    ) !void {
        const s = self.scratch;
        const fk = self.frame_kernels.?;
        const r: u64 = rows_max;
        const d: u64 = self.layout.d;
        const gate_up = &fk.gate_up;
        const gate_up_infos = frameInfos(gate_up, &f.gate_up, .{
            s.view(.normed, 0, r * d), s.whole(.act),  s.whole(.offsets),
            s.whole(.order),           s.whole(.used),
        });
        sets.gate_up = try b.make(gate_up.setLayout(), gate_up_infos.slice());
        const down = fk.down(f.down_quant);
        const down_infos = frameInfos(down, &f.down, .{
            s.whole(.act),   s.whole(.downs), s.whole(.offsets),
            s.whole(.order), s.whole(.used),
        });
        sets.down_group = try b.make(down.setLayout(), down_infos.slice());
    }

    /// The K and V regions of the visit: every slot of its region index.
    fn regions(self: *const Program, visit: *const visits.Visit) struct { k: View, v: View } {
        const store = switch (visit.region.kind) {
            .global => self.global_kv.?,
            .window => self.window_kv.?,
        };
        const index = visit.region.index;
        return .{ .k = store.region(index, .k), .v = store.region(index, .v) };
    }

    // -- record -------------------------------------------------------------

    /// Record the whole step into `cb` after its begin: the row table, the inputs, every visit,
    /// and the head. The caller ends the buffer.
    pub fn recordStep(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        step: Step,
        probe: ?*const ProbeCopies,
    ) !void {
        const n = step.n();
        assert(n >= 1);
        assert(n <= rows_max);
        assert(step.first_logit <= n);

        self.recordInputs(cb, prof, step, probe);
        for (self.plan.visits, 0..) |*visit, v| {
            try self.recordVisit(cb, prof, step, @intCast(v), visit, probe);
        }

        if (step.first_logit < n) {
            self.recordHead(cb, prof, step, probe);
        }

        if (probe) |pc| {
            pc.copyRoutes(self, cb, n);
        }
    }

    /// The row table, the embeddings from `stage_in`, and their norm: depth buffer 0 and `cur`.
    fn recordInputs(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        step: Step,
        probe: ?*const ProbeCopies,
    ) void {
        const vkd = self.ctx.vkd;
        const s = self.scratch;
        const l = self.layout;
        const n = step.n();
        const table = std.mem.sliceAsBytes(step.records);
        vkd.cmdUpdateBuffer(cb, s.buffer(.rows), 0, table.len, table.ptr);
        const row_bytes = 4 * @as(u64, l.d);
        fused_commands.copyHostToDevice(vkd, cb, self.stage_in, s.buffer(.cur), n * row_bytes);
        barrierTransferToShader(vkd, cb);
        prof.mark(cb, .initOne(.stage_in), null);

        // The norm writes depth buffer 0 of each row, and a copy moves it into `cur`.
        self.kernels.mix.record(cb, self.shared.embed_norm, .{
            .blocks = @splat(0),
            .d = l.d,
            .n_blocks = 0,
            .n_queries = 0,
            .depth_rstride = l.depth * l.d,
            .last_off = 0,
            .last_rstride = l.d,
            .out_rstride = l.depth * l.d,
            .out_ostride = l.d,
            .norm = 1,
            .norm_ostride = 0,
            .mix_eps = inkling.depth_eps,
            .norm_eps = self.eps,
            .score_scale = kernels.InklingMix.scoreScale(l.d),
        }, n);
        barrierShaderToTransferWrite(vkd, cb);
        self.copyDepthRows(cb, 0, n);
        if (probe) |pc| {
            pc.copyRow(self, cb, .embed_norm, null, .depth, 0, n - 1, l.d);
        }
        barrierTransferToShader(vkd, cb);
        prof.mark(cb, .initOne(.embed), null);
    }

    /// Copy depth buffer `buffer` of each of the `n` rows into `cur`.
    fn copyDepthRows(self: *const Program, cb: vk.CommandBuffer, buffer: u32, n: u32) void {
        const l = self.layout;
        const row_bytes = 4 * @as(u64, l.d);
        var regions_buf: [rows_max]vk.BufferCopy = undefined;
        const copies = regions_buf[0..n];
        for (copies, 0..) |*c, i| {
            c.* = .{
                .src_offset = (i * l.depth + buffer) * row_bytes,
                .dst_offset = i * row_bytes,
                .size = row_bytes,
            };
        }

        const s = self.scratch;
        self.ctx.vkd.cmdCopyBuffer(cb, s.buffer(.depth), s.buffer(.cur), copies);
    }

    /// One visit over every row of the step, in the order of the CPU runner.
    fn recordVisit(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        step: Step,
        v: u32,
        visit: *const visits.Visit,
        probe: ?*const ProbeCopies,
    ) !void {
        const vkd = self.ctx.vkd;
        const n = step.n();
        const sets = &self.visit_sets[v];
        const msgs = visit.messages.len > 0;

        // A lap start reads the prologue output from its depth buffer.
        if (v > 0 and !visit.input.eql(.{ .out = v - 1 })) {
            barrierShaderToTransferWrite(vkd, cb);
            self.copyDepthRows(cb, self.plan.depthOf(visit.input), n);
            barrierTransferToShader(vkd, cb);
        }

        self.recordInputMix(cb, visit, sets, n);
        prof.mark(cb, .initOne(.attn_norm), null);
        if (msgs) {
            self.recordControllers(cb, visit, sets, n);
            prof.mark(cb, .initOne(.attn_norm), null);
        }

        self.recordProjections(cb, visit, sets, n);
        prof.mark(cb, .initOne(.attn_proj), null);
        try self.recordAttention(cb, prof, step, v, visit, sets, probe);
        self.recordFfn(cb, prof, step, v, visit, sets, probe);
    }

    /// The depth mix of the attention inputs, and the messages of a visit past the first lap.
    fn recordInputMix(
        self: *const Program,
        cb: vk.CommandBuffer,
        visit: *const visits.Visit,
        sets: *const VisitSets,
        n: u32,
    ) void {
        const l = self.layout;
        const global = visit.region.kind == .global;
        const msgs = visit.messages.len > 0;
        const n_queries: u32 = if (!visit.attn_mix) 0 else if (global) 3 else 1;
        const blocks: []const visits.Src = if (visit.attn_mix) visit.attn_blocks else &.{};
        self.kernels.mix.record(cb, sets.mix_attn, self.mixPush(blocks, .{
            .n_queries = n_queries,
            .last_off = 0,
            .last_rstride = l.d,
            .norm = !msgs,
            .norm_ostride = if (global) l.d else 0,
        }), n);
        if (msgs) {
            const previous_blocks = visit.messages[0 .. visit.messages.len - 1];
            const last = self.plan.depthOf(visit.messages[previous_blocks.len]);
            self.kernels.mix.record(cb, sets.mix_msg, self.mixPush(previous_blocks, .{
                .n_queries = 4,
                .last_off = last * l.d,
                .last_rstride = l.depth * l.d,
                .norm = false,
                .norm_ostride = 0,
            }), n);
        }

        barrierShader(self.ctx.vkd, cb);
    }

    const MixOpts = struct {
        n_queries: u32,
        last_off: u32,
        last_rstride: u32,
        norm: bool,
        norm_ostride: u32,
    };

    fn mixPush(
        self: *const Program,
        blocks: []const visits.Src,
        o: MixOpts,
    ) kernels.InklingMix.Push {
        const l = self.layout;
        var indices: [kernels.InklingMix.states_max]u32 = undefined;
        assert(blocks.len < kernels.InklingMix.states_max);
        for (blocks, indices[0..blocks.len]) |src, *index| {
            index.* = self.plan.depthOf(src);
        }

        return .{
            .blocks = kernels.InklingMix.packBlocks(indices[0..blocks.len]),
            .d = l.d,
            .n_blocks = @intCast(blocks.len),
            .n_queries = o.n_queries,
            .depth_rstride = l.depth * l.d,
            .last_off = o.last_off,
            .last_rstride = o.last_rstride,
            .out_rstride = l.d,
            .out_ostride = rows_max * l.d,
            .norm = @intFromBool(o.norm),
            .norm_ostride = o.norm_ostride,
            .mix_eps = inkling.depth_eps,
            .norm_eps = self.eps,
            .score_scale = kernels.InklingMix.scoreScale(l.d),
        };
    }

    /// The Q, K, and V controllers: the gate, the down and the gain-forget matmuls, and the
    /// control with the input norms. A window visit has one raw input for all three.
    fn recordControllers(
        self: *const Program,
        cb: vk.CommandBuffer,
        visit: *const visits.Visit,
        sets: *const VisitSets,
        n: u32,
    ) void {
        const vkd = self.ctx.vkd;
        const l = self.layout;
        const global = visit.region.kind == .global;
        const x_cstride: u32 = if (global) rows_max * l.d else 0;
        self.kernels.gate.record(cb, self.shared.gate, self.gatePush(x_cstride, 0), n, 3);
        barrierShader(vkd, cb);
        for (sets.down) |set| {
            self.matmul(cb, .q8_0, set, "loop ctrl down", n, 2 * l.d, l.gate_rank);
        }

        barrierShader(vkd, cb);
        for (sets.gain_forget) |set| {
            self.matmul(cb, .q8_0, set, "loop ctrl gain forget", n, l.gate_rank, 2 * l.d);
        }

        barrierShader(vkd, cb);
        const norm_cstride: u32 = if (global) l.d else 0;
        const push = self.controlPush(x_cstride, 0, norm_cstride);
        self.kernels.control.record(cb, sets.control, push, n, 3);
        barrierShader(vkd, cb);
    }

    fn gatePush(self: *const Program, x_cstride: u32, msg_off: u32) kernels.InklingGate.Push {
        const l = self.layout;
        return .{
            .d = l.d,
            .x_off = 0,
            .x_rstride = l.d,
            .x_cstride = x_cstride,
            .msg_off = msg_off,
            .msg_rstride = l.d,
            .msg_cstride = rows_max * l.d,
            .out_rstride = 2 * l.d,
            .out_cstride = rows_max * 2 * l.d,
            .eps = inkling.depth_eps,
        };
    }

    fn controlPush(
        self: *const Program,
        x_cstride: u32,
        msg_off: u32,
        norm_cstride: u32,
    ) kernels.InklingControl.Push {
        const l = self.layout;
        return .{
            .d = l.d,
            .x_off = 0,
            .x_rstride = l.d,
            .x_cstride = x_cstride,
            .msg_off = msg_off,
            .msg_rstride = l.d,
            .msg_cstride = rows_max * l.d,
            .gf_off = 0,
            .gf_rstride = 2 * l.d,
            .gf_cstride = rows_max * 2 * l.d,
            .forget_off = l.d,
            .norm_cstride = norm_cstride,
            .out_rstride = l.d,
            .out_cstride = rows_max * l.d,
            .eps = self.eps,
        };
    }

    fn recordProjections(
        self: *const Program,
        cb: vk.CommandBuffer,
        visit: *const visits.Visit,
        sets: *const VisitSets,
        n: u32,
    ) void {
        const l = self.layout;
        const stack = self.layers[visit.layer].stack_parts;
        if (oneInput(visit)) {
            self.matmul(cb, .q8_0, sets.proj[0], "attn projections", n, l.d, stack.total);
        } else {
            for (sets.proj, 0..) |set, p| {
                const rows = stack.part(@intCast(p)).rows;
                self.matmul(cb, .q8_0, set, "attn projections", n, l.d, rows);
            }
        }

        barrierShader(self.ctx.vkd, cb);
    }

    /// The prep, the KV write, the split attention, the output projection, and the post conv.
    fn recordAttention(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        step: Step,
        v: u32,
        visit: *const visits.Visit,
        sets: *const VisitSets,
        probe: ?*const ProbeCopies,
    ) !void {
        const vkd = self.ctx.vkd;
        const l = self.layout;
        const n = step.n();
        const w = &self.layers[visit.layer];
        const global = visit.region.kind == .global;
        const stack = w.stack_parts;
        const r = rows_max;
        const views = projLayout(stack, oneInput(visit));
        const slot_rows = if (global) self.max_seq else self.ring_rows;
        const k = self.params;

        const push: kernels.InklingPrep.Push = .{
            .n_heads = l.heads,
            .n_kv_heads = l.kv_heads,
            .head_dim = l.head_dim,
            .rank = l.rank,
            .n_rows = n,
            .q_off = stack.q,
            .q_rstride = views.stride,
            .r_off = stack.rel,
            .r_rstride = views.stride,
            .k_off = views.k_off,
            .k_rstride = views.k_stride,
            .v_off = views.v_off,
            .v_rstride = views.v_stride,
            .kt_off = if (global) r * stack.part(0).rows + (stack.k_taps - stack.k) else 0,
            .vt_off = if (global) r * (stack.part(0).rows + stack.part(1).rows) +
                (stack.v_taps - stack.v) else 0,
            .taps_rstride = if (global) stack.part(1).rows else 0,
            .dynamic = @intFromBool(global),
            .state_stride = l.visits * l.conv,
            .k_state_off = v * l.conv + l.streamOffset(.k),
            .v_state_off = v * l.conv + l.streamOffset(.v),
            .slot_rows = slot_rows,
            .wrap = @intFromBool(!global),
            .global = @intFromBool(global),
            .qk_clip = k.qk_clip,
            .rel_clip = k.rel_clip,
            .eps = self.eps,
            .conv_scale = kernels.inklingConvScale(global),
        };
        if (global) assert(stack.part(1).rows == stack.part(2).rows);
        kernels.checkInklingPrepQrShared(push);
        kernels.checkInklingPrepRecords(step.records, push, self.n_slots);
        self.kernels.prep.record(cb, sets.prep, push);
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.kv_commit), null);

        // The split pass reads the KV rows that the prep wrote.
        const shape: kernels.InklingAttention.Shape = .{
            .n_heads = l.heads,
            .n_kv_heads = l.kv_heads,
            .head_dim = l.head_dim,
            .rank = l.rank,
            .extent = @intCast(w.rel_bias.range / 4 / l.rank),
            .window = if (global) 0 else k.sliding_window,
            .slot_rows = slot_rows,
        };
        const attn_views: kernels.InklingAttention.Views = .{
            .q_off = stack.q,
            .q_rstride = views.stride,
            .r_off = stack.rel,
            .r_rstride = views.stride,
            .sink_off = stack.sink,
            .sink_rstride = views.stride,
            .gate_off = stack.gate,
            .gate_rstride = views.stride,
            .out_off = 0,
            .out_rstride = l.q,
        };
        const proj_elems = bufElems(l, .proj);
        const region_elems = @as(u64, self.n_slots) * slot_rows * l.kv;
        const lens: kernels.InklingAttention.Lengths = .{
            .q = proj_elems,
            .kv_k = region_elems,
            .kv_v = region_elems,
            .partials = bufElems(l, .records),
            .rows = rows_max,
            .r = proj_elems,
            .sink = proj_elems,
            .rel = w.rel_bias.range / 4,
            .gate = proj_elems,
            .out = bufElems(l, .attn),
        };
        if (probe) |pc| {
            pc.copyAttnInputs(self, cb, v, visit, step, views);
        }

        const attn = &self.kernels.attn;
        attn.recordSplit(cb, sets.split, shape, attn_views, step.records, lens) catch |err| {
            return refuseAttention(err, v, step);
        };
        barrierShader(vkd, cb);
        attn.recordMerge(cb, sets.merge, shape, attn_views, step.records, lens) catch |err| {
            return refuseAttention(err, v, step);
        };
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.attention), null);

        self.matmul(cb, .q8_0, sets.out_proj, "attn_output", n, l.q, l.d);
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.o_proj), null);

        self.kernels.conv_res.record(cb, sets.conv_res, .{
            .d = l.d,
            .n_rows = n,
            .x_rstride = l.d,
            .state_stride = l.visits * l.conv,
            .state_off = v * l.conv + l.streamOffset(.attn),
            .block_start = @intFromBool(visit.block_start),
            .scale = kernels.inklingConvScale(false),
        });
        barrierShader(vkd, cb);
        if (probe) |pc| {
            const last = n - 1;
            barrierShaderToTransfer(vkd, cb);
            pc.copyRow(self, cb, .attn_post, v, .post, 0, last, l.d);
            pc.copyRow(self, cb, .attn_residual, v, .ffn_in, 0, last, l.d);
            barrierTransferToShader(vkd, cb);
        }
        prof.mark(cb, .initOne(.mixer_residual), null);
    }

    /// The FFN mix, the FFN controller, the router, the routes, the experts, and the expert sum
    /// with its post conv and the residual.
    fn recordFfn(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        step: Step,
        v: u32,
        visit: *const visits.Visit,
        sets: *const VisitSets,
        probe: ?*const ProbeCopies,
    ) void {
        const vkd = self.ctx.vkd;
        const l = self.layout;
        const n = step.n();
        const msgs = visit.messages.len > 0;
        const m = self.moe;
        const r = rows_max;

        const mix_push = self.mixPush(visit.ffn_blocks, .{
            .n_queries = 1,
            .last_off = 0,
            .last_rstride = l.d,
            .norm = !msgs,
            .norm_ostride = 0,
        });
        // The writer of `normed` region 0 also writes its q8 form in a q8 build.
        if (q8 and !msgs) {
            self.kernels.mix_q8.recordQ8(cb, sets.mix_ffn, mix_push, n);
        } else {
            self.kernels.mix.record(cb, sets.mix_ffn, mix_push, n);
        }
        barrierShader(vkd, cb);
        if (msgs) {
            // The FFN message is message 3, and every FFN buffer takes region 0.
            const msg_off = 3 * r * l.d;
            self.kernels.gate.record(cb, self.shared.gate, self.gatePush(r * l.d, msg_off), n, 1);
            barrierShader(vkd, cb);
            self.matmul(cb, .q8_0, sets.down_ffn, "loop ctrl down", n, 2 * l.d, l.gate_rank);
            barrierShader(vkd, cb);
            const gf = sets.gain_forget_ffn;
            self.matmul(cb, .q8_0, gf, "loop ctrl gain forget", n, l.gate_rank, 2 * l.d);
            barrierShader(vkd, cb);
            const push = self.controlPush(r * l.d, msg_off, 0);
            if (q8) {
                self.kernels.control_q8.recordQ8(cb, sets.control_ffn, push, n);
            } else {
                self.kernels.control.record(cb, sets.control_ffn, push, n, 1);
            }
            barrierShader(vkd, cb);
        }

        self.kernels.router.recordRows(cb, sets.router, l.d, l.experts, n);
        barrierShader(vkd, cb);
        self.kernels.topk.recordInto(cb, sets.topk, .{
            .rows = n,
            .experts = l.experts,
            .used = l.used,
            .scale = m.weights_scale,
            .logits_off = v * r * l.experts,
            .ids_off = v * r * l.used,
            .weights_off = 0,
        });
        barrierShader(vkd, cb);
        self.kernels.groups.recordInto(cb, self.shared.groups, .{
            .pairs = n * l.used,
            .experts = l.experts,
            .ids_off = v * r * l.used,
        });
        barrierShader(vkd, cb);
        // The router, the picks, and the groups close on `ffn_norm`, so the `gate_up_proj` line
        // times the expert linear alone.
        prof.mark(cb, .initOne(.ffn_norm), null);
        const frames = self.layers[visit.layer].frames;
        const gate_up = if (frames != null)
            &self.frame_kernels.?.gate_up
        else
            &self.kernels.gate_up;
        gate_up.recordInto(cb, sets.gate_up, .{
            .k = l.d,
            .n = 2 * l.ffn,
            .experts = l.experts,
            .rows = n,
            .used = l.used,
            .pair_div = l.used,
            .beta = m.situ_beta,
            .linear_beta = m.situ_linear_beta,
        });
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.gate_up_proj), null);

        const down: kernels.LinearGroup.Shape = .{
            .k = l.ffn,
            .n = l.d,
            .experts = l.experts,
            .rows = n,
            .used = l.used,
            .pair_div = 1,
        };
        if (frames) |f| {
            self.frame_kernels.?.down(f.down_quant).recordInto(cb, sets.down_group, down);
        } else {
            switch (self.layers[visit.layer].down) {
                .iq4_nl => self.kernels.down_iq4.?.recordInto(cb, sets.down_group, down),
                .q2_0 => self.kernels.down_q2.?.recordInto(cb, sets.down_group, down),
            }
        }
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.down_proj), null);
        if (probe) |pc| {
            pc.copyExperts(self, cb, v, n - 1);
        }

        const keep = visit.keep;
        self.kernels.sum_conv.record(cb, sets.sum_conv, .{
            .d = l.d,
            .n_rows = n,
            .used = l.used,
            .state_stride = l.visits * l.conv,
            .state_off = v * l.conv + l.streamOffset(.ffn),
            .keep = @intFromBool(keep != null),
            .keep_off = (keep orelse 0) * l.d,
            .keep_rstride = l.depth * l.d,
            .scale = kernels.inklingConvScale(false),
        });
        barrierShader(vkd, cb);
        if (probe) |pc| {
            barrierShaderToTransfer(vkd, cb);
            pc.copyRow(self, cb, .ffn_residual, v, .cur, 0, n - 1, l.d);
            barrierTransferToShader(vkd, cb);
        }
        prof.mark(cb, .initOne(.ffn_residual), null);
    }

    /// The output mix and norm of every row, then the head and the readback of the
    /// `want_logits` suffix, `head_rows_max` rows per dispatch.
    fn recordHead(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        step: Step,
        probe: ?*const ProbeCopies,
    ) void {
        const vkd = self.ctx.vkd;
        const l = self.layout;
        const n = step.n();
        const first = step.first_logit;
        assert(first < n);

        self.kernels.mix.record(cb, self.shared.head_mix, self.mixPush(self.plan.output_blocks, .{
            .n_queries = 1,
            .last_off = 0,
            .last_rstride = l.d,
            .norm = true,
            .norm_ostride = 0,
        }), n);
        barrierShaderToTransfer(vkd, cb);

        // Compact the suffix to the front of `head_in`, which the head sets bind in chunks.
        const s = self.scratch;
        const row_bytes = 4 * @as(u64, l.d);
        const m = n - first;
        fused_commands.copyDeviceToDevice(
            vkd,
            cb,
            s.buffer(.head_normed),
            first * row_bytes,
            s.buffer(.head_in),
            0,
            m * row_bytes,
        );
        if (probe) |pc| {
            pc.copyRow(self, cb, .final_norm, null, .head_normed, 0, n - 1, l.d);
        }
        barrierTransferToShader(vkd, cb);
        prof.mark(cb, .initOne(.final_norm), null);

        const vocab_bytes = 4 * @as(u64, l.vocab);
        var done: u32 = 0;
        var chunk: u32 = 0;
        while (done < m) : (chunk += 1) {
            assert(chunk < head_chunks_max);
            // The sets bind chunk c at row c * head_rows_max, so a second chunk needs full chunks.
            if (chunk > 0) assert(l.head_rows == head_rows_max);
            const rows = @min(m - done, l.head_rows);
            self.kernels.head.recordInto(cb, self.shared.head[chunk], .{
                .k = l.d,
                .n = l.vocab,
                .weight_rows = l.vocab_rows,
                .rows = rows,
                .cap = self.params.softcap,
            });
            barrierShaderToTransfer(vkd, cb);
            fused_commands.copyDeviceToDevice(
                vkd,
                cb,
                s.buffer(.logits),
                0,
                self.stage_out,
                done * vocab_bytes,
                rows * vocab_bytes,
            );
            done += rows;
            // The next chunk writes the logits buffer that this copy reads.
            if (done < m) {
                barrierTransferToShader(vkd, cb);
            }
        }

        prof.mark(cb, .initOne(.lm_head), null);
    }

    /// Record one matmul of the shared matmul rule.
    fn matmul(
        self: *const Program,
        cb: vk.CommandBuffer,
        quant: WeightQuant,
        set: vk.DescriptorSet,
        name: []const u8,
        rows: u32,
        k: u32,
        n: u32,
    ) void {
        assert(set != .null_handle);
        const shape: fused_layer_kernels.MatmulShape = .{ .rows = rows, .k = k, .n = n };
        fused_layer_kernels.recordMatmul(cb, &self.kernels.linear, quant, set, name, shape);
    }
};

/// The bindings of one set of a frame quant, at most `LinearGroup.bindings_max`.
const FrameInfos = struct {
    infos: [kernels.LinearGroup.bindings_max]View,
    len: u32,

    fn slice(self: *const FrameInfos) []const View {
        return self.infos[0..self.len];
    }
};

/// The bindings of a frame quant: the input, the device parts, the four step buffers (the output,
/// the offsets, the order, the used list), the decode table of an IQ quant, the host parts, and
/// the frame table.
fn frameInfos(
    kernel: *const kernels.LinearGroup,
    w: *const kernels.LinearGroup.FrameWeight,
    step: [5]View,
) FrameInfos {
    assert(kernel.quant.frames);
    const parts = kernel.quant.weightViews();
    var out: FrameInfos = .{ .infos = undefined, .len = 0 };
    const add = struct {
        fn one(o: *FrameInfos, v: View) void {
            o.infos[o.len] = v;
            o.len += 1;
        }
    }.one;
    add(&out, step[0]);
    for (w.device[0..parts]) |v| {
        add(&out, v);
    }
    for (step[1..]) |v| {
        add(&out, v);
    }
    if (kernel.tableView()) |v| {
        add(&out, v);
    }
    for (w.host[0..parts]) |v| {
        add(&out, v);
    }
    add(&out, w.table);
    assert(out.len == kernel.quant.bindings());
    return out;
}

/// Copy the expert ids of the first `n` rows of each visit into `stage`, at the scratch layout:
/// visit v at `v * rows_max * used` ids. One copy call holds a region per visit.
pub fn recordRouteCopy(prog: *const Program, cb: vk.CommandBuffer, stage: vk.Buffer, n: u32) void {
    const l = prog.layout;
    assert(n >= 1);
    assert(n <= rows_max);
    assert(l.visits <= limits.max_layer_visits);
    var regions: [limits.max_layer_visits]vk.BufferCopy = undefined;
    const visit_bytes = 4 * @as(u64, rows_max) * l.used;
    for (regions[0..l.visits], 0..) |*region, v| {
        region.* = .{
            .src_offset = v * visit_bytes,
            .dst_offset = v * visit_bytes,
            .size = 4 * @as(u64, n) * l.used,
        };
    }

    barrierShaderToTransfer(prog.ctx.vkd, cb);
    prog.ctx.vkd.cmdCopyBuffer(cb, prog.scratch.buffer(.route_ids), stage, regions[0..l.visits]);
}

/// The offsets and the row strides of the projection outputs of a visit in `proj`. One input:
/// each row holds the whole stack. Three inputs: part p of every row sits in region p, and the
/// regions follow each other at `rows_max` rows each.
pub const ProjLayout = struct {
    /// The row stride of part 1: Q, R, the sinks, and the gate keep their stack offsets.
    stride: u32,
    k_off: u32,
    k_stride: u32,
    v_off: u32,
    v_stride: u32,
};

pub fn projLayout(stack: Stack, one_input: bool) ProjLayout {
    if (one_input) {
        return .{
            .stride = stack.total,
            .k_off = stack.k,
            .k_stride = stack.total,
            .v_off = stack.v,
            .v_stride = stack.total,
        };
    }

    const p1 = stack.part(0).rows;
    const p2 = stack.part(1).rows;
    return .{
        .stride = p1,
        .k_off = rows_max * p1,
        .k_stride = p2,
        .v_off = rows_max * (p1 + p2),
        .v_stride = stack.part(2).rows,
    };
}

/// True when Q, K, and V of `visit` read one input. A window layer mixes one query and holds one
/// norm weight, and only a message controller makes the three inputs differ.
pub fn oneInput(visit: *const visits.Visit) bool {
    return visit.region.kind == .window and visit.messages.len == 0;
}

/// The view of part `p` of a stacked matrix: its rows of scales and quants.
fn partWeight(stack: *const kernels.Q80Weight, parts: Stack, p: u32) kernels.Q80Weight {
    const part = parts.part(p);
    const in: u64 = stack.in_features;
    const blocks = in / kernels.q8_0_block_elems;
    const scale_row = blocks * 2;
    const quant_row = blocks * (kernels.q8_0_block_bytes - 2);
    var out = stack.*;
    out.scales.offset += part.first * scale_row;
    out.scales.range = part.rows * scale_row;
    out.quants.offset += part.first * quant_row;
    out.quants.range = part.rows * quant_row;
    out.out_features = part.rows;
    assert(out.owned == null);
    return out;
}

/// Log the attention refusal of visit `v`, with the slot and the positions of the step.
fn refuseAttention(err: anytype, v: u32, step: Step) @TypeOf(err) {
    const first = step.records[0];
    const last = step.records[step.records.len - 1];
    const fmt = "visit {d}: the GPU attention refuses the step of {d} rows from slot {d} " ++
        "position {d} to slot {d} position {d} ({s})";
    const name = @errorName(err);
    const args = .{ v, step.records.len, first.slot, first.pos, last.slot, last.pos, name };
    switch (refusal_level) {
        .err => log.err(fmt, args),
        else => log.debug(fmt, args),
    }

    return err;
}

// -- probe ------------------------------------------------------------------

/// The checkpoints that a probed step copies back: those of the last row, and the routes of every
/// row. Each lands at its own offset in the host stage of the probe.
pub const ProbePoint = enum {
    embed_norm,
    attn_q,
    attn_k,
    attn_v,
    attn_rel,
    attn_post,
    attn_residual,
    ffn_route_weights,
    ffn_situ,
    ffn_down_proj,
    ffn_residual,
    final_norm,
};

/// The copies of a probed step into the host stage of the probe, and the layout of that stage.
pub const ProbeCopies = struct {
    stage: vk.Buffer,
    /// The floats of the checkpoints of one visit, and the offset of each in a visit.
    per_visit: u64,
    at: std.EnumArray(ProbePoint, u64),
    /// The floats before the first visit: the norm of the embedding.
    visits_off: u64,
    /// The checkpoints after the visits.
    result_off: u64,
    route_logits_off: u64,
    route_ids_off: u64,
    /// The offsets, the used list, and the order of the expert groups of the last visit.
    groups_off: u64,
    total: u64,
    /// The bytes of a KV element of the regions.
    kv_elem: u64,

    pub fn of(l: Layout, kv_dtype: dtype.KvDtype) ProbeCopies {
        var at: std.EnumArray(ProbePoint, u64) = .initFill(0);
        const widths = [_]struct { p: ProbePoint, w: u64 }{
            .{ .p = .attn_q, .w = l.q },
            .{ .p = .attn_k, .w = l.kv },
            .{ .p = .attn_v, .w = l.kv },
            .{ .p = .attn_rel, .w = @as(u64, l.heads) * l.rank },
            .{ .p = .attn_post, .w = l.d },
            .{ .p = .attn_residual, .w = l.d },
            .{ .p = .ffn_route_weights, .w = l.used },
            .{ .p = .ffn_situ, .w = @as(u64, l.used) * l.ffn },
            .{ .p = .ffn_down_proj, .w = @as(u64, l.used) * l.d },
            .{ .p = .ffn_residual, .w = l.d },
        };
        var off: u64 = 0;
        for (widths) |e| {
            at.set(e.p, off);
            off += e.w;
        }

        const visits_off: u64 = l.d;
        const result_off = visits_off + @as(u64, l.visits) * off;
        const route_logits_off = result_off + l.d;
        const route_ids_off = route_logits_off + @as(u64, l.visits) * rows_max * l.experts;
        const groups_off = route_ids_off + @as(u64, l.visits) * rows_max * l.used;
        return .{
            .stage = .null_handle,
            .per_visit = off,
            .at = at,
            .visits_off = visits_off,
            .result_off = result_off,
            .route_logits_off = route_logits_off,
            .route_ids_off = route_ids_off,
            .groups_off = groups_off,
            .total = groups_off + 2 * (@as(u64, l.experts) + 1) + rows_max * l.used,
            .kv_elem = kv_dtype.rowBytes(1),
        };
    }

    /// The float offset of `p` of visit `v` (null: outside the visits) in the stage.
    pub fn offsetOf(self: *const ProbeCopies, p: ProbePoint, v: ?u32) u64 {
        return switch (p) {
            .embed_norm => 0,
            .final_norm => self.result_off,
            else => self.visits_off + @as(u64, v.?) * self.per_visit + self.at.get(p),
        };
    }

    /// Copy `count` floats of row `row` of scratch buffer `b` from element `first` of the row.
    /// The caller records the barrier from the writer before, and the barrier to the next writer
    /// after.
    fn copyRow(
        self: *const ProbeCopies,
        prog: *const Program,
        cb: vk.CommandBuffer,
        p: ProbePoint,
        v: ?u32,
        b: Buf,
        first: u64,
        row: u32,
        count: u64,
    ) void {
        const row_elems: u64 = switch (b) {
            .depth => @as(u64, prog.layout.depth) * prog.layout.d,
            else => prog.layout.d,
        };
        const src = 4 * (@as(u64, row) * row_elems + first);
        self.copyBytes(prog, cb, prog.scratch.buffer(b), src, self.offsetOf(p, v), 4 * count);
    }

    fn copyBytes(
        self: *const ProbeCopies,
        prog: *const Program,
        cb: vk.CommandBuffer,
        src: vk.Buffer,
        src_off: u64,
        dst_float: u64,
        bytes: u64,
    ) void {
        assert(dst_float * 4 + bytes <= self.total * 4);
        const vkd = prog.ctx.vkd;
        fused_commands.copyDeviceToDevice(vkd, cb, src, src_off, self.stage, 4 * dst_float, bytes);
    }

    /// Q and R of the last row after the prep, and its K and V rows in the region of the visit.
    fn copyAttnInputs(
        self: *const ProbeCopies,
        prog: *const Program,
        cb: vk.CommandBuffer,
        v: u32,
        visit: *const visits.Visit,
        step: Step,
        views: ProjLayout,
    ) void {
        const l = prog.layout;
        const last = step.n() - 1;
        const stack = prog.layers[visit.layer].stack_parts;
        const proj = prog.scratch.buffer(.proj);
        const row: u64 = @as(u64, last) * views.stride;
        barrierShaderToTransfer(prog.ctx.vkd, cb);
        self.copyBytes(prog, cb, proj, 4 * (row + stack.q), self.offsetOf(.attn_q, v), 4 * l.q);
        const r_floats = @as(u64, l.heads) * l.rank;
        const r_at = 4 * (row + stack.rel);
        self.copyBytes(prog, cb, proj, r_at, self.offsetOf(.attn_rel, v), 4 * r_floats);

        const rec = step.records[last];
        const global = visit.region.kind == .global;
        const store = if (global) prog.global_kv.? else prog.window_kv.?;
        const at = if (global) rec.pos else rec.pos % prog.ring_rows;
        const bytes = l.kv * self.kv_elem;
        for ([_]ProbePoint{ .attn_k, .attn_v }, [_]kv_index.KvKind{ .k, .v }) |p, t| {
            const src = store.rowAt(visit.region.index, t, rec.slot, at);
            self.copyBytes(prog, cb, src.buffer, src.offset, self.offsetOf(p, v), bytes);
        }

        barrierTransferToShader(prog.ctx.vkd, cb);
    }

    /// The route weights, the expert activations, and the down rows of the last row, pair-major.
    fn copyExperts(
        self: *const ProbeCopies,
        prog: *const Program,
        cb: vk.CommandBuffer,
        v: u32,
        last: u32,
    ) void {
        const l = prog.layout;
        const s = prog.scratch;
        const k: u64 = l.used;
        barrierShaderToTransfer(prog.ctx.vkd, cb);
        const w_at = self.offsetOf(.ffn_route_weights, v);
        self.copyBytes(prog, cb, s.buffer(.route_weights), 4 * last * k, w_at, 4 * k);
        const act = k * l.ffn;
        const act_at = self.offsetOf(.ffn_situ, v);
        self.copyBytes(prog, cb, s.buffer(.act), 4 * last * act, act_at, 4 * act);
        const downs = k * l.d;
        const downs_at = self.offsetOf(.ffn_down_proj, v);
        self.copyBytes(prog, cb, s.buffer(.downs), 4 * last * downs, downs_at, 4 * downs);
        barrierTransferToShader(prog.ctx.vkd, cb);
    }

    /// The router logits and the ids of every row of every visit.
    fn copyRoutes(
        self: *const ProbeCopies,
        prog: *const Program,
        cb: vk.CommandBuffer,
        n: u32,
    ) void {
        const l = prog.layout;
        const s = prog.scratch;
        barrierShaderToTransfer(prog.ctx.vkd, cb);
        const logits = @as(u64, l.visits) * rows_max * l.experts;
        self.copyBytes(prog, cb, s.buffer(.route_logits), 0, self.route_logits_off, 4 * logits);
        const ids = @as(u64, l.visits) * rows_max * l.used;
        self.copyBytes(prog, cb, s.buffer(.route_ids), 0, self.route_ids_off, 4 * ids);
        const lists = 4 * (@as(u64, l.experts) + 1);
        self.copyBytes(prog, cb, s.buffer(.offsets), 0, self.groups_off, lists);
        self.copyBytes(prog, cb, s.buffer(.used), 0, self.groups_off + l.experts + 1, lists);
        const order_off = self.groups_off + 2 * (@as(u64, l.experts) + 1);
        self.copyBytes(prog, cb, s.buffer(.order), 0, order_off, 4 * @as(u64, n) * l.used);
    }
};
