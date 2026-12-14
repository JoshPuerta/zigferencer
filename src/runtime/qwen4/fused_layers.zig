//! The device program of `Qwen4FusedRunner`: the scratch of a step, the kernels, the sets of each
//! layer, and the record of one step. The record walks the layers in the order of the CPU runner
//! (`runner.zig`, `forward`), so this file holds the order of the device step and no state of its
//! own.
//!
//! Step. One step records the input copy, the embedding into the streams, each layer, the output
//! mix, and the head of the `want_logits` suffix into one command buffer. Each op runs over all
//! rows before the next op starts. An op that reads a slot or a position takes it in a push
//! constant or in a copy region. So a recording holds every row value of its step, and a decode
//! ring recording of the next position leaves the running step alone.
//!
//! Unit. A unit of a layer (the token mixer, then the MoE) reads the normed streams `hn`. Its
//! prologue is three dispatches: the down-inject matmul, the rank mix, and the up matmul with the
//! stream mix into `u`. Its epilogue is one dispatch: the write back into the streams `h`, then
//! the norm of the next prologue into `hn`. The FFN epilogue first sums the experts and adds the
//! gated shared expert. So the epilogue of a unit binds the norm weight of the unit after it.
//!
//! Engram. The engram layer adds its output to `h` before its first prologue. The epilogue before
//! it writes no `hn`, and one norm dispatch after the engram gate writes it. The conv state of the
//! engram and the state of a GDN layer step once a row in row order, so each takes one dispatch
//! for each run of rows of one slot.
//!
//! Buffers. Every scratch buffer holds `rows_max` rows. Row i of a step owns stripe i of each
//! buffer. `route_ids` holds one region of `rows_max` rows for each layer, which the route copy
//! reads at the end of the step. `shared_proj` holds the stacked gate and up outputs of the shared
//! expert of each row: the gate outputs, then the up outputs.
//!
//! Shared expert. `swiglu` reads two flat buffers. The up binding is `shared_proj` from the first
//! up output, so index `i * 2 f + j` pairs gate j with up j of row i for j < f. A step of one row
//! writes `shared_act` at once. A wider step writes the wide rows, and one copy packs them.
//!
//! Matmuls. A Q8_0 matmul takes the kernel of the shared matmul rule. A step of more than
//! `row_matvec_max` rows takes the batch kernel or the GEMM, so such a step gives a row other
//! bits than a step of that row alone. Every other op gives a row the bits of the row alone. The
//! F32 linears take the F32 reduce: one dispatch for all rows. The mix down matmuls of a GEMM
//! step with a small grid take the k-split GEMM, whose segment planes `proj` holds after its rows.
//!
//! Experts. Each routed expert lives in an expert frame, so the grouped expert linears run the
//! frame form of the K-quant of their layer for every frame count.
//!
//! Indexer. A window past the dense bound turns the indexer on, and an attention layer then
//! records the steps of the CPU runner in this order:
//!
//!   1. The projections, with the index key of every row and the index query input of each row.
//!   2. The appends. A run of one slot at count c holds `c % G` index keys in the open group of
//!      its slot. A copy puts them in front of the index keys of the run in `index_group`, so
//!      each group that the run closes is G adjacent keys there. `index_norm` writes the key of
//!      each such group into the group key store, and the RoPE turns it there. The index keys
//!      past the last closed group go to the open group with the KV commit.
//!   3. The KV commit.
//!   4. The selection of each sparse row, in passes of `limits.index_select_rows` rows: the
//!      score words, three digit stages, and the list. Then the attention: a sparse row reads its
//!      KV rows through its list (`AttentionSelect`), and every other row takes the dense kernels.
//!
//! So every group key of a step is in the store before any score of the step reads it, and a
//! group key is written once, when its group closes. The host knows the count of every row, so it
//! records each size and each offset with no value from the device. A row at or under the bound
//! records the index key and the appends alone.
//!
//! Index marks. An index dispatch shares the barrier group of the op before it where it can. Its
//! mark closes the interval after the mark of that op, so its line holds the time that it adds.

const std = @import("std");
const vk = @import("vulkan");

const kernels = @import("../../ops_vulkan/kernels.zig");
const vulkan_ctx = @import("../../ops_vulkan/vulkan_ctx.zig");
const gpu_profile = @import("../../ops_vulkan/gpu_profile.zig");
const attn_split = @import("../../core/attn_split.zig");
const dtype = @import("../../core/dtype.zig");
const limits = @import("../../core/limits.zig");
const kv_index = @import("../../core/kv_index.zig");
const layer_op = @import("../../core/layer_op.zig");
const loader = @import("../../io/gguf/loader.zig");
const gated_attention = @import("../../ops/gated_attention.zig");
const indexer = @import("../../ops/indexer.zig");
const step_row = @import("../step_row.zig");
const layer_kernels = @import("../layer_kernels.zig");
const attn_record = @import("../gpu/attn_record.zig");
const fused_commands = @import("../gpu/fused_commands.zig");
const fused_head = @import("../gpu/fused_head.zig");
const fused_layer_kernels = @import("../gpu/fused_layer_kernels.zig");
const fused_pipelines = @import("../gpu/fused_pipelines.zig");
const matmul_kernel = @import("../gpu/matmul_kernel.zig");
const upload = @import("fused_upload.zig");

const Epilogue = kernels.gated_residual.GatedResidualEpilogue;
const Field = upload.Field;
const KQuant = upload.KQuant;
const LinearGroup = kernels.LinearGroup;
const MatmulKernels = fused_pipelines.MatmulKernels;
const StepRow = step_row.StepRow;
const View = vk.DescriptorBufferInfo;
const WeightQuant = layer_kernels.WeightQuant;
const assert = std.debug.assert;
const log = std.log.scoped(.runner);

const barrierShader = fused_commands.barrierShader;
const barrierShaderToTransfer = fused_commands.barrierShaderToTransfer;
const barrierTransferToShader = fused_commands.barrierTransferToShader;

// -- constants --------------------------------------------------------------

/// The rows of one step: the rows of every scratch buffer.
pub const rows_max: u32 = 128;

/// The rows of one head dispatch.
pub const head_rows_max: u32 = kernels.LinearHead.rows_max;

/// The rows of one selection pass, and the passes of the widest step.
pub const select_rows: u32 = limits.index_select_rows;
pub const select_passes_max: u32 = rows_max / select_rows;

/// The runs of one step: a slot holds one run, and a runner holds at most `limits.max_batch`
/// slots.
const runs_max: u32 = limits.max_batch;

/// The 4-byte elements of the row table of one selection pass. A pass binds its table at a
/// multiple of the widest storage offset alignment of the Vulkan specification, 256 bytes.
const select_table_elems: u32 = 64;

/// The granule of the entries of a selection list, so the list of a pass starts at a multiple
/// of 256 bytes.
const list_granule: u32 = 64;

/// The digits of a score word: the bytes of a u32.
const index_digits: u32 = @sizeOf(u32);

comptime {
    assert(rows_max <= limits.max_prefill_chunk);
    assert(rows_max <= attn_split.max_plan_rows);
    assert(rows_max * limits.moe_used_max <= limits.moe_group_pairs_max);
    // A step holds at most one logits row a slot, so one head dispatch serves every step.
    assert(limits.max_batch <= head_rows_max);
    assert(rows_max % select_rows == 0);
    assert(select_rows * @sizeOf(kernels.indexer.RowInfo) <= select_table_elems * 4);
}

// -- types ------------------------------------------------------------------

/// The two units of a layer, which own one stream mix each.
pub const Unit = enum { attn, ffn };

/// The widths of one step row, from the card.
pub const Layout = struct {
    d: u32,
    streams: u32,
    rank: u32,
    /// The state of a row: `streams * d`.
    state: u32,
    /// The outputs of a down-inject linear: the rank, then one inject output a stream.
    proj: u32,
    /// The GDN projections and readout.
    qkv_gate: u32,
    beta_alpha: u32,
    value: u32,
    /// The attention projections.
    q_gate: u32,
    q: u32,
    kv: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    experts: u32,
    /// The outputs of the router: the experts, then the shared expert gate.
    router: u32,
    used: u32,
    ffn: u32,
    shared_ffn: u32,
    /// The engram entries of a row, zero without an engram layer.
    entries: u32,
    /// The input stage row: the embedding, then the engram entries.
    stage_row: u32,
    layers: u32,
    vocab: u32,
    /// The rows of the logits buffer of one head dispatch.
    head_rows: u32,
    /// The f32 elements of the state and of the conv ring of one slot of a GDN layer.
    gdn_state: u32,
    gdn_conv: u32,
    /// The f32 elements of the engram conv state of one slot.
    engram_conv: u32,
    /// The 4-byte elements of the narrowed K or V row of a step row. Zero at f32.
    kv_narrowed: u32,
    /// The 4-byte elements of the split records of the attention.
    attn_records: u32,
    max_splits: u32,
    /// The indexer of the card.
    index: indexer.Shape,
    /// True when the device kernels take the indexer of the card. False: the scratch holds no
    /// indexer buffer, and the runner refuses a window past the dense bound.
    index_fits: bool,
    /// The entries of the selection list of one row, a multiple of `list_granule`.
    index_list: u32,
    /// The score words of one row of a selection pass: the groups of the longest window.
    index_words: u32,
    /// The chunks of one row and digit in the bins of a selection pass.
    index_chunks: u32,

    pub fn of(card: *const loader.ModelCard, kv_dtype: dtype.KvDtype, logit_rows: u32) Layout {
        const q = card.qwen4.?;
        const g = card.gdn.?;
        const m = card.moe.?;
        const e = q.engram;
        const d = card.embedding_length;
        const state = q.streams * d;
        const kv = card.n_kv_heads * card.head_dim;
        const key_dim = g.group_count * g.state_size;
        const value_dim = g.time_step_rank * g.state_size;
        const conv_dim = 2 * key_dim + value_dim;
        const engram_on = e.layers.count() > 0;
        const entries: u32 = if (engram_on) e.heads() * e.entry_width else 0;
        // The dense bound of the card is the longest row that the split records hold.
        const bound = gated_attention.denseMaxPositions(q.indexer.budget, q.indexer.group);
        const records = attn_split.Scratch.init(card.n_heads, card.head_dim, bound);
        assert(logit_rows >= 1);
        const index: indexer.Shape = .{
            .heads = q.indexer.heads,
            .key_width = q.indexer.key_width,
            .budget = q.indexer.budget,
            .group = q.indexer.group,
        };
        const index_fits = kernels.indexer.shapeFits(index);
        const list = std.mem.alignForward(u32, index.listMax(), list_granule);
        const words = @max(1, @min(card.context_length, limits.max_model_ctx) / index.group);
        const chunks = std.math.divCeil(u32, words, kernels.indexer.chunk) catch unreachable;
        return .{
            .d = d,
            .streams = q.streams,
            .rank = q.mix_rank,
            .state = state,
            .proj = q.mix_rank + q.streams,
            .qkv_gate = conv_dim + value_dim,
            .beta_alpha = 2 * g.time_step_rank,
            .value = value_dim,
            .q_gate = 2 * card.n_heads * card.head_dim,
            .q = card.n_heads * card.head_dim,
            .kv = kv,
            .heads = card.n_heads,
            .kv_heads = card.n_kv_heads,
            .head_dim = card.head_dim,
            .experts = m.experts,
            .router = m.experts + 1,
            .used = m.experts_used,
            .ffn = m.expert_ffn,
            .shared_ffn = m.shared_ffn,
            .entries = entries,
            .stage_row = d + entries,
            .layers = card.n_layers,
            .vocab = card.vocab_size,
            .head_rows = @min(logit_rows, head_rows_max),
            .gdn_state = value_dim * g.state_size,
            .gdn_conv = (g.conv_kernel - 1) * conv_dim,
            .engram_conv = if (engram_on) (e.conv_kernel - 1) * e.convDilation() * state else 0,
            .kv_narrowed = if (kv_dtype == .f32) 0 else @intCast(kv_dtype.rowBytes(kv) / 4),
            .attn_records = @intCast(records.totalBytes() / 4),
            .max_splits = records.max_splits,
            .index = index,
            .index_fits = index_fits,
            .index_list = list,
            .index_words = words,
            .index_chunks = chunks,
        };
    }

    pub fn shape(self: Layout) kernels.gated_residual.Shape {
        return .{ .d = self.d, .streams = self.streams, .rank = self.rank };
    }
};

/// The scratch buffers of a step.
pub const Buf = enum {
    input,
    entries,
    h,
    hn,
    proj,
    rank,
    u,
    unit_out,
    qkv_gate,
    beta_alpha,
    o_value,
    q_gate,
    q,
    gate,
    k,
    v,
    k_narrowed,
    v_narrowed,
    attn,
    records,
    /// The index key of each row: the output of `indexer.k_proj`.
    index_key,
    /// The index keys of each run behind the open group of its slot: run j starts at entry
    /// `first + j * (G - 1)`.
    index_group,
    /// The output of `indexer.q_proj` of each row, and the index query after its norm and RoPE.
    index_raw,
    index_query,
    /// The score words, the bins, and the digit state of one selection pass.
    index_words,
    index_bins,
    index_state,
    /// The row table of each selection pass, `select_table_elems` elements a pass.
    index_rows,
    /// The selection list of each row.
    index_list,
    engram_key,
    engram_value,
    route_logits,
    route_ids,
    route_weights,
    offsets,
    order,
    used,
    act,
    downs,
    shared_proj,
    shared_wide,
    shared_act,
    shared_down,
    head_in,
    logits,
};

/// The 4-byte elements of buffer `b`.
pub fn bufElems(l: Layout, b: Buf) u64 {
    const r: u64 = rows_max;
    const d: u64 = l.d;
    const k: u64 = l.used;
    return switch (b) {
        .input => r * l.stage_row,
        .entries => r * l.entries,
        .h, .hn, .engram_key => r * l.state,
        // The split mix down writes its segment planes after the output plane.
        .proj => r * l.proj * kernels.LinearGemmSplit.out_planes,
        .rank => r * l.rank,
        .u, .unit_out, .engram_value, .shared_down, .head_in => r * d,
        .qkv_gate => r * l.qkv_gate,
        .beta_alpha => r * l.beta_alpha,
        .o_value => r * l.value,
        .q_gate => r * l.q_gate,
        .q, .gate, .attn => r * l.q,
        .k, .v => r * l.kv,
        .k_narrowed, .v_narrowed => r * l.kv_narrowed,
        .records => l.attn_records,
        .index_key => indexElems(l, r * l.index.key_width),
        .index_group => indexElems(l, (r + runs_max * (l.index.group - 1)) * l.index.key_width),
        .index_raw, .index_query => indexElems(l, r * l.index.queryLen()),
        .index_words => indexElems(l, @as(u64, select_rows) * l.index_words),
        .index_bins => indexElems(
            l,
            @as(u64, select_rows) * index_digits * l.index_chunks * indexer.digit_bins,
        ),
        .index_state => indexElems(l, select_rows * index_digits * 2),
        .index_rows => indexElems(l, select_passes_max * select_table_elems),
        .index_list => indexElems(l, r * l.index_list),
        .route_logits => r * l.router,
        .route_ids => @as(u64, l.layers) * r * k,
        .route_weights, .order => r * k,
        .offsets, .used => @as(u64, l.experts) + 1,
        .act => r * k * l.ffn,
        .downs => r * k * d,
        .shared_proj, .shared_wide => r * 2 * l.shared_ffn,
        .shared_act => r * l.shared_ffn,
        .logits => @as(u64, l.head_rows) * l.vocab,
    };
}

/// The elements of an indexer buffer, zero for a card whose indexer no device kernel takes.
fn indexElems(l: Layout, elems: u64) u64 {
    return if (l.index_fits) elems else 0;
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

    /// The elements from element `first` to the end as a binding. The offset must be aligned.
    pub fn from(self: *const Scratch, b: Buf, first: u64) View {
        const buf = self.bufs.get(b);
        const offset = 4 * first;
        assert(offset % self.align_bytes == 0);
        assert(offset + 4 <= buf.capacity);
        return .{ .buffer = buf.buffer, .offset = offset, .range = buf.capacity - offset };
    }
};

/// The K-quants of the expert tensors that a file holds.
pub const Needs = struct {
    gate_up: std.EnumSet(KQuant) = .initEmpty(),
    down: std.EnumSet(KQuant) = .initEmpty(),
};

/// The kernels of the indexer and of the attention of a sparse row.
pub const IndexKernels = struct {
    select: kernels.indexer.IndexSelect,
    norm: kernels.indexer.IndexNorm,
    attn_select: kernels.AttentionSelect,

    fn init(ctx: *const vulkan_ctx.Context, kv_dtype: dtype.KvDtype) !IndexKernels {
        var select: kernels.indexer.IndexSelect = try .init(ctx);
        errdefer select.deinit();
        var norm: kernels.indexer.IndexNorm = try .init(ctx);
        errdefer norm.deinit();
        return .{ .select = select, .norm = norm, .attn_select = try .initKv(ctx, kv_dtype) };
    }

    fn deinit(self: *IndexKernels) void {
        self.attn_select.deinit();
        self.norm.deinit();
        self.select.deinit();
    }
};

/// The kernels of the device step.
pub const Kernels = struct {
    epilogue: Epilogue,
    epilogue_ffn: Epilogue,
    rank: kernels.gated_residual.GatedResidualRank,
    mix: kernels.gated_residual.GatedResidualMix,
    engram_gate: kernels.engram.EngramGate,
    gdn: kernels.GdnDecode,
    qk_norm: kernels.QwenQkNorm,
    rope: kernels.RopeMultiBatch,
    gate: kernels.SigmoidGate,
    swiglu: kernels.Swiglu,
    attn_single: kernels.Attention,
    attn_multi: kernels.AttentionMultiStream,
    attn_split: kernels.AttentionSplit,
    /// The narrowing of the K and V rows. Null at f32.
    kv_commit: ?kernels.KvCommitF16,
    topk: kernels.MoeTopK,
    groups: kernels.MoeGroups,
    /// The frame form of the grouped expert linears of each K-quant of the file.
    gate_up: std.EnumArray(KQuant, ?LinearGroup),
    down: std.EnumArray(KQuant, ?LinearGroup),
    head: kernels.LinearHead,
    /// The F32 reduce of the router and of the engram linears.
    reduce_f32: kernels.LinearReduce,
    /// The Q8_0 matmul kernels of the shared matmul rule.
    linear: std.EnumArray(WeightQuant, ?MatmulKernels),
    /// The k-split GEMM of the mix down matmuls, and the forms that offer it.
    split: kernels.LinearGemmSplit,
    split_forms: matmul_kernel.Forms,
    /// Null: the window is at or under the dense bound, so no step runs the indexer.
    index: ?IndexKernels,

    pub fn init(
        self: *Kernels,
        gpa: std.mem.Allocator,
        ctx: *const vulkan_ctx.Context,
        shape: kernels.gated_residual.Shape,
        kv_dtype: dtype.KvDtype,
        row_matvec_max: u32,
        needs: Needs,
        gdn_heads: kernels.GdnDecode.Heads,
        index_on: bool,
    ) !void {
        self.linear = .initFill(null);
        errdefer self.deinitLinear();
        const forms = matmul_kernel.quantForms(.q8_0, row_matvec_max, true);
        self.linear.set(.q8_0, try MatmulKernels.init(ctx, .q8_0, forms));
        self.split_forms = matmul_kernel.splitForms(row_matvec_max);
        self.split = try .init(ctx);
        errdefer self.split.deinit();
        self.reduce_f32 = try .init(ctx, .f32);
        errdefer self.reduce_f32.deinit();

        self.epilogue = try .init(ctx, shape, .plain);
        errdefer self.epilogue.deinit();
        self.epilogue_ffn = try .init(ctx, shape, .ffn_sum);
        errdefer self.epilogue_ffn.deinit();
        self.rank = try .init(ctx, shape);
        errdefer self.rank.deinit();
        self.mix = try .init(ctx, shape);
        errdefer self.mix.deinit();
        self.engram_gate = try .init(ctx, shape);
        errdefer self.engram_gate.deinit();
        self.gdn = try .initChecked(ctx, gpa, .fused_sigmoid, .tiled, gdn_heads);
        errdefer self.gdn.deinit();
        self.qk_norm = try .init(ctx);
        errdefer self.qk_norm.deinit();
        self.rope = try .init(ctx);
        errdefer self.rope.deinit();
        self.gate = try .init(ctx);
        errdefer self.gate.deinit();
        self.swiglu = try .init(ctx);
        errdefer self.swiglu.deinit();
        self.attn_single = try .initKv(ctx, kv_dtype);
        errdefer self.attn_single.deinit();
        self.attn_multi = try .initKv(ctx, kv_dtype);
        errdefer self.attn_multi.deinit();
        self.attn_split = try .initKv(ctx, kv_dtype);
        errdefer self.attn_split.deinit();
        self.kv_commit = if (kv_dtype != .f32) try .init(ctx) else null;
        errdefer if (self.kv_commit) |*k| k.deinit();
        self.topk = try .initForm(ctx, .softmax);
        errdefer self.topk.deinit();
        self.groups = try .init(ctx);
        errdefer self.groups.deinit();
        self.head = try .init(ctx, .plain);
        errdefer self.head.deinit();
        self.index = if (index_on) try .init(ctx, kv_dtype) else null;
        errdefer if (self.index) |*ix| ix.deinit();

        self.gate_up = .initFill(null);
        self.down = .initFill(null);
        errdefer self.deinitGroups();
        for (std.enums.values(KQuant)) |quant| {
            if (needs.gate_up.contains(quant)) {
                self.gate_up.set(quant, try LinearGroup.init(ctx, gateUpQuant(quant)));
            }
            if (needs.down.contains(quant)) {
                self.down.set(quant, try LinearGroup.init(ctx, downQuant(quant)));
            }
        }
    }

    pub fn deinit(self: *Kernels) void {
        self.deinitGroups();
        if (self.index) |*ix| {
            ix.deinit();
        }
        self.head.deinit();
        self.groups.deinit();
        self.topk.deinit();
        if (self.kv_commit) |*k| {
            k.deinit();
        }
        self.attn_split.deinit();
        self.attn_multi.deinit();
        self.attn_single.deinit();
        self.swiglu.deinit();
        self.gate.deinit();
        self.rope.deinit();
        self.qk_norm.deinit();
        self.gdn.deinit();
        self.engram_gate.deinit();
        self.mix.deinit();
        self.rank.deinit();
        self.epilogue_ffn.deinit();
        self.epilogue.deinit();
        self.reduce_f32.deinit();
        self.split.deinit();
        self.deinitLinear();
    }

    fn deinitGroups(self: *Kernels) void {
        for (&self.down.values, &self.gate_up.values) |*down, *gate_up| {
            if (down.*) |*g| {
                g.deinit();
            }
            if (gate_up.*) |*g| {
                g.deinit();
            }
            down.* = null;
            gate_up.* = null;
        }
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

    fn gateUp(self: *const Kernels, quant: KQuant) *const LinearGroup {
        return &self.gate_up.getPtrConst(quant).*.?;
    }

    fn downOf(self: *const Kernels, quant: KQuant) *const LinearGroup {
        return &self.down.getPtrConst(quant).*.?;
    }
};

/// The sets of one layer. A null handle: the layer records no such dispatch.
pub const LayerSets = struct {
    /// The down-inject matmul and the stream mix of each unit.
    down: std.EnumArray(Unit, vk.DescriptorSet) = .initFill(.null_handle),
    mix: std.EnumArray(Unit, vk.DescriptorSet) = .initFill(.null_handle),
    qkv_gate: vk.DescriptorSet = .null_handle,
    beta_alpha: vk.DescriptorSet = .null_handle,
    gdn: vk.DescriptorSet = .null_handle,
    ssm_out: vk.DescriptorSet = .null_handle,
    attn_q: vk.DescriptorSet = .null_handle,
    attn_k: vk.DescriptorSet = .null_handle,
    attn_v: vk.DescriptorSet = .null_handle,
    qk_q: vk.DescriptorSet = .null_handle,
    qk_k: vk.DescriptorSet = .null_handle,
    attn_resident: vk.DescriptorSet = .null_handle,
    attn_split: vk.DescriptorSet = .null_handle,
    attn_output: vk.DescriptorSet = .null_handle,
    /// The sets of the indexer. They stay null with the indexer off.
    index_k: vk.DescriptorSet = .null_handle,
    index_q: vk.DescriptorSet = .null_handle,
    index_query_norm: vk.DescriptorSet = .null_handle,
    index_group_norm: vk.DescriptorSet = .null_handle,
    index_group_rope: vk.DescriptorSet = .null_handle,
    /// The selection set of each pass: the index queries and the lists of the rows of the pass.
    index_select: [select_passes_max]vk.DescriptorSet = @splat(.null_handle),
    attn_select: vk.DescriptorSet = .null_handle,
    epilogue_attn: vk.DescriptorSet = .null_handle,
    router: vk.DescriptorSet = .null_handle,
    gate_up: vk.DescriptorSet = .null_handle,
    down_group: vk.DescriptorSet = .null_handle,
    shared_gate_up: vk.DescriptorSet = .null_handle,
    shared_down: vk.DescriptorSet = .null_handle,
    epilogue_ffn: vk.DescriptorSet = .null_handle,
};

/// The sets that no layer owns.
pub const SharedSets = struct {
    embed: vk.DescriptorSet = .null_handle,
    rank: vk.DescriptorSet = .null_handle,
    engram_key: vk.DescriptorSet = .null_handle,
    engram_value: vk.DescriptorSet = .null_handle,
    engram_gate: vk.DescriptorSet = .null_handle,
    engram_norm: vk.DescriptorSet = .null_handle,
    rope_q: vk.DescriptorSet = .null_handle,
    rope_k: vk.DescriptorSet = .null_handle,
    index_query_rope: vk.DescriptorSet = .null_handle,
    kv_commit: vk.DescriptorSet = .null_handle,
    attn_merge: vk.DescriptorSet = .null_handle,
    gate: vk.DescriptorSet = .null_handle,
    topk: vk.DescriptorSet = .null_handle,
    groups: vk.DescriptorSet = .null_handle,
    swiglu_one: vk.DescriptorSet = .null_handle,
    swiglu_wide: vk.DescriptorSet = .null_handle,
    out_down: vk.DescriptorSet = .null_handle,
    out_mix: vk.DescriptorSet = .null_handle,
    head: vk.DescriptorSet = .null_handle,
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
    /// The rows in step order. The record reads the slot and the position of each.
    rows: []const StepRow,
    /// The first row of the `want_logits` suffix. `rows.len`: no head.
    first_logit: u32,

    fn n(self: Step) u32 {
        return @intCast(self.rows.len);
    }
};

/// A run of adjacent rows of one slot.
const Run = struct { first: u32, len: u32, slot: u32, pos: u32 };

/// The runs of the rows of a step, in step order.
const RunIterator = struct {
    rows: []const StepRow,
    at: u32 = 0,

    fn next(self: *RunIterator) ?Run {
        const n: u32 = @intCast(self.rows.len);
        if (self.at == n) return null;

        const first = self.at;
        const slot = self.rows[first].slot;
        var end = first + 1;
        while (end < n and self.rows[end].slot == slot) : (end += 1) {
            // The row check of the runner holds the rows of a slot adjacent and ascending.
            assert(self.rows[end].pos == self.rows[end - 1].pos + 1);
        }

        self.at = end;
        return .{ .first = first, .len = end - first, .slot = slot, .pos = self.rows[first].pos };
    }
};

/// The appends of one run to the indexer stores of its slot. A slot at count c holds `c / G` group
/// keys and `c % G` index keys in its open group, so the run sets each field from its positions.
const RunGroups = struct {
    /// The entries of the open group before the run.
    held: u32,
    /// The first group that the run closes, and the count of the groups that it closes.
    first: u32,
    closes: u32,
    /// The entries of the open group after the run.
    tail: u32,

    fn of(run: Run, group: u32) RunGroups {
        assert(group >= 1);
        assert(run.len >= 1);
        const end = run.pos + run.len;
        const out: RunGroups = .{
            .held = run.pos % group,
            .first = run.pos / group,
            .closes = end / group - run.pos / group,
            .tail = end % group,
        };
        // The entries before the run and its rows fill the closed groups, and the tail is left.
        assert(out.held + run.len == out.closes * group + out.tail);
        if (out.closes == 0) assert(out.tail == out.held + run.len);
        return out;
    }

    /// The rows of the run whose index keys join a group that the run closes.
    fn closedRows(self: RunGroups, group: u32) u32 {
        assert(self.closes >= 1);
        return self.closes * group - self.held;
    }
};

/// The indexer values of one step, from the positions of its rows alone.
const IndexStep = struct {
    /// The count of each row that reads a selection, and 0 for every other row.
    positions: [rows_max]u32 = @splat(0),
    /// True when a row of the step reads a selection.
    any_sparse: bool = false,
    /// True when a run of the step closes a group.
    closes: bool = false,

    /// Set the values of `rows`, and return the attention plan of the step: a row past the dense
    /// bound reads a selection of its positions.
    fn plan(
        self: *IndexStep,
        rows: []const StepRow,
        shape: indexer.Shape,
        max_splits: u32,
    ) attn_split.AttnPlan {
        const positions = self.positions[0..rows.len];
        const out = attn_record.planSelect(rows, shape, max_splits, positions);
        for (positions) |c| {
            self.any_sparse = self.any_sparse or c != 0;
        }

        var runs: RunIterator = .{ .rows = rows };
        while (runs.next()) |run| {
            self.closes = self.closes or RunGroups.of(run, shape.group).closes > 0;
        }

        return out;
    }
};

/// What the step program reads beside the scratch: the weights and the state. The runner owns
/// each of them.
pub const Program = struct {
    ctx: *const vulkan_ctx.Context,
    layout: Layout,
    card: *const loader.ModelCard,
    kernels: *Kernels,
    scratch: *const Scratch,
    layers: []const upload.LayerWeights,
    head: *const upload.HeadWeights,
    /// The KV region of each attention layer and the slab of each GDN layer, by layer.
    kv_index: []const ?u32,
    gdn_index: []const ?u32,
    /// The engram layer, or null for a card without one.
    engram_layer: ?u32,
    /// Null: the card holds no attention layer.
    kv: ?*const kernels.KvStore,
    /// The group keys and the open groups of every slot. Null: the card holds no attention layer.
    group_keys: ?*const kernels.GroupKeyStore,
    /// True when the window passes the dense bound, so each attention layer runs the indexer.
    index_on: bool,
    /// The state and the conv ring of every (GDN layer, slot), at `(index * n_slots + slot) * len`.
    gdn_state: vk.Buffer,
    gdn_conv: vk.Buffer,
    /// The engram conv state of every slot, at `slot * layout.engram_conv`.
    engram_conv: View,
    /// The divisor of each rotated pair, binding 1 of the rope shader.
    rope_freqs: View,
    n_slots: u32,
    stage_in: vk.Buffer,
    stage_out: vk.Buffer,
    layer_sets: []LayerSets,
    shared: *SharedSets,
    /// The output sets of the grouped expert linears at a step of one row. Null takes the rule.
    decode_group_sets: ?u32 = null,

    // -- sets ---------------------------------------------------------------

    /// Make the shared sets and the sets of every layer, or count them.
    pub fn bindAll(self: *const Program, b: *Binder) !void {
        try self.bindShared(b);
        for (0..self.layout.layers) |layer| {
            try self.bindLayer(b, @intCast(layer));
        }
    }

    fn bindShared(self: *const Program, b: *Binder) !void {
        const s = self.scratch;
        const k = self.kernels;
        const l = self.layout;
        const sh = self.shared;
        const matmul_layout = k.matmulLayout();
        const epilogue_layout = k.epilogue.core.pipeline.set_layout;
        const first_norm = self.layers[0].vector(.hc_attn_norm);
        sh.embed = try b.make(epilogue_layout, &.{
            s.whole(.input), s.whole(.proj), first_norm, s.whole(.h), s.whole(.hn),
        });
        sh.rank = try b.make(k.rank.core.pipeline.set_layout, &.{ s.whole(.proj), s.whole(.rank) });
        if (self.engram_layer) |layer| {
            const w = &self.layers[layer];
            const key = w.matrix(.ple_key);
            const value = w.matrix(.ple_value);
            sh.engram_key = try b.make(matmul_layout, &.{
                s.whole(.entries), key.scales, key.quants, s.whole(.engram_key),
            });
            sh.engram_value = try b.make(matmul_layout, &.{
                s.whole(.entries), value.scales, value.quants, s.whole(.engram_value),
            });
            sh.engram_gate = try b.make(k.engram_gate.core.pipeline.set_layout, &.{
                s.whole(.engram_key),     s.whole(.engram_value),
                w.vector(.ple_norm_key),  w.vector(.ple_norm_query),
                w.vector(.ple_norm_conv), w.vector(.ple_conv1d),
                s.whole(.h),              self.engram_conv,
            });
            // The norm alone reads no unit output and no inject output.
            sh.engram_norm = try b.make(epilogue_layout, &.{
                s.whole(.unit_out), s.whole(.proj), w.vector(.hc_attn_norm), s.whole(.h),
                s.whole(.hn),
            });
        }

        if (self.kv != null) {
            const rope_layout = k.rope.pipeline.set_layout;
            sh.rope_q = try b.make(rope_layout, &.{ s.whole(.q), self.rope_freqs });
            sh.rope_k = try b.make(rope_layout, &.{ s.whole(.k), self.rope_freqs });
            if (self.index_on) {
                sh.index_query_rope = try b.make(rope_layout, &.{
                    s.whole(.index_query), self.rope_freqs,
                });
            }
            if (k.kv_commit) |*commit| {
                sh.kv_commit = try b.make(commit.pipeline.set_layout, &.{
                    s.whole(.k), s.whole(.v), s.whole(.k_narrowed), s.whole(.v_narrowed),
                });
            }
            sh.attn_merge = try b.make(k.attn_split.merge.set_layout, &.{
                s.whole(.records), s.whole(.attn),
            });
            sh.gate = try b.make(k.gate.pipeline.set_layout, &.{ s.whole(.attn), s.whole(.gate) });
        }

        // The softmax form reads no bias, so the bias binding takes the logits again.
        sh.topk = try b.make(k.topk.pipeline.set_layout, &.{
            s.whole(.route_logits),  s.whole(.route_logits), s.whole(.route_ids),
            s.whole(.route_weights), s.whole(.offsets),      s.whole(.order),
            s.whole(.used),
        });
        sh.groups = try b.make(k.groups.pipeline.set_layout, &.{
            s.whole(.route_ids), s.whole(.offsets), s.whole(.order), s.whole(.used),
        });
        const swiglu_layout = k.swiglu.pipeline.set_layout;
        const up = s.from(.shared_proj, l.shared_ffn);
        sh.swiglu_one = try b.make(swiglu_layout, &.{
            s.whole(.shared_proj), up, s.whole(.shared_act),
        });
        sh.swiglu_wide = try b.make(swiglu_layout, &.{
            s.whole(.shared_proj), up, s.whole(.shared_wide),
        });

        const h = self.head;
        sh.out_down = try b.make(matmul_layout, &.{
            s.whole(.hn), h.output_mix_down.scales, h.output_mix_down.quants, s.whole(.proj),
        });
        sh.out_mix = try b.make(k.mix.core.pipeline.set_layout, &.{
            s.whole(.rank), h.output_mix_up.scales, h.output_mix_up.quants, s.whole(.hn),
            s.whole(.u),
        });
        sh.head = try b.make(k.head.setLayout(), &.{
            s.whole(.head_in), h.head.plane(0), h.head.plane(1),
            h.head.plane(2),   h.head.plane(3), s.whole(.logits),
        });
    }

    fn bindLayer(self: *const Program, b: *Binder, layer: u32) !void {
        const s = self.scratch;
        const k = self.kernels;
        const w = &self.layers[layer];
        const sets = &self.layer_sets[layer];
        const matmul_layout = k.matmulLayout();
        const epilogue_layout = k.epilogue.core.pipeline.set_layout;
        const mix_layout = k.mix.core.pipeline.set_layout;

        // The prologue of each unit.
        const fields = [2]struct { unit: Unit, down: Field, up: Field }{
            .{ .unit = .attn, .down = .hc_attn_down_inject, .up = .hc_attn_up },
            .{ .unit = .ffn, .down = .hc_ffn_down_inject, .up = .hc_ffn_up },
        };
        for (fields) |f| {
            const down = w.matrix(f.down);
            const up = w.matrix(f.up);
            sets.down.set(f.unit, try b.make(matmul_layout, &.{
                s.whole(.hn), down.scales, down.quants, s.whole(.proj),
            }));
            sets.mix.set(f.unit, try b.make(mix_layout, &.{
                s.whole(.rank), up.scales, up.quants, s.whole(.hn), s.whole(.u),
            }));
        }

        // The token mixer.
        if (self.kv_index[layer]) |index| {
            try self.bindAttention(b, sets, w, index);
        } else {
            try self.bindGdn(b, sets, w, self.gdn_index[layer].?);
        }
        sets.epilogue_attn = try b.make(epilogue_layout, &.{
            s.whole(.unit_out), s.whole(.proj), w.vector(.hc_ffn_norm), s.whole(.h), s.whole(.hn),
        });

        // The router, the experts, and the shared expert.
        const router = w.matrix(.ffn_router);
        const shared_gate_up = w.matrix(.ffn_gate_up_shexp);
        const shared_down = w.matrix(.ffn_down_shexp);
        sets.router = try b.make(matmul_layout, &.{
            s.whole(.u), router.scales, router.quants, s.whole(.route_logits),
        });
        sets.shared_gate_up = try b.make(matmul_layout, &.{
            s.whole(.u), shared_gate_up.scales, shared_gate_up.quants, s.whole(.shared_proj),
        });
        sets.shared_down = try b.make(matmul_layout, &.{
            s.whole(.shared_act), shared_down.scales, shared_down.quants, s.whole(.shared_down),
        });
        const f = &w.frames.?;
        const gate_up = k.gateUp(f.gate_up_quant);
        const gate_up_infos = frameInfos(gate_up, &f.gate_up, .{
            s.whole(.u), s.whole(.act), s.whole(.offsets), s.whole(.order), s.whole(.used),
        });
        sets.gate_up = try b.make(gate_up.setLayout(), gate_up_infos.slice());
        const down = k.downOf(f.down_quant);
        const down_infos = frameInfos(down, &f.down, .{
            s.whole(.act), s.whole(.downs), s.whole(.offsets), s.whole(.order), s.whole(.used),
        });
        sets.down_group = try b.make(down.setLayout(), down_infos.slice());
        sets.epilogue_ffn = try b.make(k.epilogue_ffn.core.pipeline.set_layout, &.{
            s.whole(.downs),        s.whole(.route_weights), s.whole(.shared_down),
            s.whole(.route_logits), s.whole(.proj),          self.normAfter(layer),
            s.whole(.h),            s.whole(.hn),
        });
    }

    fn bindGdn(
        self: *const Program,
        b: *Binder,
        sets: *LayerSets,
        w: *const upload.LayerWeights,
        index: u32,
    ) !void {
        const s = self.scratch;
        const k = self.kernels;
        const matmul_layout = k.matmulLayout();
        const qkv_gate = w.matrix(.attn_qkv_gate);
        const beta_alpha = w.matrix(.ssm_beta_alpha);
        const out = w.matrix(.ssm_out);
        sets.qkv_gate = try b.make(matmul_layout, &.{
            s.whole(.u), qkv_gate.scales, qkv_gate.quants, s.whole(.qkv_gate),
        });
        sets.beta_alpha = try b.make(matmul_layout, &.{
            s.whole(.u), beta_alpha.scales, beta_alpha.quants, s.whole(.beta_alpha),
        });
        sets.gdn = try b.make(k.gdn.pipeline.set_layout, &.{
            s.whole(.qkv_gate),       s.whole(.beta_alpha),
            w.vector(.ssm_conv1d),    w.vector(.ssm_a),
            w.vector(.ssm_dt_bias),   w.vector(.ssm_norm),
            self.slab(.state, index), self.slab(.conv, index),
            s.whole(.o_value),
        });
        sets.ssm_out = try b.make(matmul_layout, &.{
            s.whole(.o_value), out.scales, out.quants, s.whole(.unit_out),
        });
    }

    fn bindAttention(
        self: *const Program,
        b: *Binder,
        sets: *LayerSets,
        w: *const upload.LayerWeights,
        index: u32,
    ) !void {
        const s = self.scratch;
        const k = self.kernels;
        const kv = self.kv.?;
        const matmul_layout = k.matmulLayout();
        const q = w.matrix(.attn_q);
        const key = w.matrix(.attn_k);
        const value = w.matrix(.attn_v);
        const out = w.matrix(.attn_output);
        sets.attn_q = try b.make(matmul_layout, &.{
            s.whole(.u), q.scales, q.quants, s.whole(.q_gate),
        });
        sets.attn_k = try b.make(matmul_layout, &.{
            s.whole(.u), key.scales, key.quants, s.whole(.k),
        });
        sets.attn_v = try b.make(matmul_layout, &.{
            s.whole(.u), value.scales, value.quants, s.whole(.v),
        });
        // The k pass writes no gate, but its layout holds the gate binding too.
        const qk_layout = k.qk_norm.pipeline.set_layout;
        sets.qk_q = try b.make(qk_layout, &.{
            s.whole(.q_gate), w.vector(.attn_q_norm), s.whole(.q), s.whole(.gate),
        });
        sets.qk_k = try b.make(qk_layout, &.{
            s.whole(.k), w.vector(.attn_k_norm), s.whole(.k), s.whole(.gate),
        });

        assert(index < kv.layout.n_layers);
        assert(kv.layout.regionBytes() % kv.lim.offset_alignment == 0);
        const k_region = kv.region(index, .k);
        const v_region = kv.region(index, .v);
        kernels.AttentionSplit.assertKBinding(k_region);
        kernels.AttentionSplit.assertVBinding(v_region);
        sets.attn_resident = try b.make(k.attn_multi.pipeline.set_layout, &.{
            s.whole(.q), k_region, v_region, s.whole(.attn),
        });
        sets.attn_split = try b.make(k.attn_split.split.set_layout, &.{
            s.whole(.q), k_region, v_region, s.whole(.records),
        });
        sets.attn_output = try b.make(matmul_layout, &.{
            s.whole(.attn), out.scales, out.quants, s.whole(.unit_out),
        });
        if (self.index_on) {
            try self.bindIndexer(b, sets, w, index, .{ k_region, v_region });
        }
    }

    /// The sets of the indexer of attention layer `index`.
    fn bindIndexer(
        self: *const Program,
        b: *Binder,
        sets: *LayerSets,
        w: *const upload.LayerWeights,
        index: u32,
        kv_regions: [2]View,
    ) !void {
        const s = self.scratch;
        const l = self.layout;
        const ix = &self.kernels.index.?;
        const keys = self.group_keys.?.keysView(index);
        const matmul_layout = self.kernels.matmulLayout();
        const key_proj = w.matrix(.indexer_k_proj);
        const query_proj = w.matrix(.indexer_q_proj);
        sets.index_k = try b.make(matmul_layout, &.{
            s.whole(.u), key_proj.scales, key_proj.quants, s.whole(.index_key),
        });
        sets.index_q = try b.make(matmul_layout, &.{
            s.whole(.u), query_proj.scales, query_proj.quants, s.whole(.index_raw),
        });
        const norm_layout = ix.norm.core.pipeline.set_layout;
        sets.index_query_norm = try b.make(norm_layout, &.{
            s.whole(.index_raw), w.vector(.indexer_q_norm), s.whole(.index_query),
        });
        sets.index_group_norm = try b.make(norm_layout, &.{
            s.whole(.index_group), w.vector(.indexer_k_norm), keys,
        });
        sets.index_group_rope = try b.make(self.kernels.rope.pipeline.set_layout, &.{
            keys, self.rope_freqs,
        });

        // Pass p reads the index queries and writes the lists of the rows from `p * select_rows`.
        for (&sets.index_select, 0..) |*set, pass| {
            const first: u64 = pass * select_rows;
            const lists = s.from(.index_list, first * l.index_list);
            kernels.AttentionSelect.assertListBinding(lists);
            set.* = try b.make(ix.select.setLayout(), &.{
                keys,
                s.from(.index_query, first * l.index.queryLen()),
                s.whole(.index_words),
                s.whole(.index_bins),
                lists,
                s.from(.index_rows, pass * select_table_elems),
                s.whole(.index_state),
            });
        }

        sets.attn_select = try b.make(ix.attn_select.split.set_layout, &.{
            s.whole(.q), kv_regions[0], kv_regions[1], s.whole(.records), s.whole(.index_list),
        });
    }

    /// The state or the conv ring of every slot of GDN layer `index`.
    fn slab(self: *const Program, kind: enum { state, conv }, index: u32) View {
        const elems: u64 = switch (kind) {
            .state => self.layout.gdn_state,
            .conv => self.layout.gdn_conv,
        };
        const bytes = 4 * elems * self.n_slots;
        const offset = index * bytes;
        assert(offset % self.scratch.align_bytes == 0);
        return .{
            .buffer = switch (kind) {
                .state => self.gdn_state,
                .conv => self.gdn_conv,
            },
            .offset = offset,
            .range = bytes,
        };
    }

    /// The norm weight of the unit after the MoE of `layer`: the token mixer of the next layer,
    /// or the output mix.
    fn normAfter(self: *const Program, layer: u32) View {
        if (layer + 1 == self.layout.layers) return self.head.output_mix_norm;

        return self.layers[layer + 1].vector(.hc_attn_norm);
    }

    // -- record -------------------------------------------------------------

    /// Record the whole step into `cb` after its begin: the inputs, every layer, and the head.
    /// The caller ends the buffer.
    pub fn recordStep(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        step: Step,
        probe: ?*const ProbeCopies,
    ) void {
        const n = step.n();
        assert(n >= 1);
        assert(n <= rows_max);
        assert(step.first_logit <= n);

        var index_step: IndexStep = .{};
        const max_splits = self.layout.max_splits;
        const plan = if (self.index_on)
            index_step.plan(step.rows, self.layout.index, max_splits)
        else
            attn_record.planStep(step.rows, max_splits);
        const ix: ?*const IndexStep = if (self.index_on) &index_step else null;
        self.recordInputs(cb, prof, step, ix);
        var layer: u32 = 0;
        while (layer < self.layout.layers) : (layer += 1) {
            if (self.engram_layer == layer) {
                self.recordEngram(cb, prof, step, probe);
            }

            self.recordPrologue(cb, .attn, layer, n);
            prof.mark(cb, .initOne(.attn_norm), null);
            if (probe) |pc| {
                pc.copyRow(self, cb, .attn_mix, layer, .u, n - 1, self.layout.d);
            }
            if (self.kv_index[layer] != null) {
                self.recordAttention(cb, prof, step, &plan, ix, layer);
                if (probe) |pc| {
                    self.copySelections(cb, pc, ix, layer, n);
                }
            } else {
                self.recordGdn(cb, prof, step, layer);
            }

            self.recordEpilogue(cb, layer, n);
            prof.mark(cb, .initOne(.mixer_residual), null);
            if (probe) |pc| {
                pc.copyRow(self, cb, .attn_output, layer, .unit_out, n - 1, self.layout.d);
                pc.copyRow(self, cb, .mixer_residual, layer, .h, n - 1, self.layout.state);
            }

            self.recordPrologue(cb, .ffn, layer, n);
            prof.mark(cb, .initOne(.ffn_norm), null);
            self.recordMoe(cb, prof, layer, n, probe);
        }

        if (step.first_logit < n) {
            self.recordHead(cb, prof, step, probe);
        }
    }

    /// The input rows from `stage_in`, the row table of the selection passes, and the embedding
    /// of each row into every stream.
    fn recordInputs(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        step: Step,
        ix: ?*const IndexStep,
    ) void {
        const vkd = self.ctx.vkd;
        const s = self.scratch;
        const l = self.layout;
        const n = step.n();
        const row_bytes = 4 * @as(u64, l.stage_row);
        fused_commands.copyHostToDevice(vkd, cb, self.stage_in, s.buffer(.input), n * row_bytes);
        if (self.engram_layer != null) {
            // The engram linears read rows of the entries alone.
            var regions_buf: [rows_max]vk.BufferCopy = undefined;
            const regions = regions_buf[0..n];
            const entry_bytes = 4 * @as(u64, l.entries);
            for (regions, 0..) |*region, i| {
                region.* = .{
                    .src_offset = i * row_bytes + 4 * @as(u64, l.d),
                    .dst_offset = i * entry_bytes,
                    .size = entry_bytes,
                };
            }
            vkd.cmdCopyBuffer(cb, self.stage_in, s.buffer(.entries), regions);
        }
        if (ix) |x| {
            if (x.any_sparse) {
                self.recordSelectTable(cb, step, x);
            }
        }
        barrierTransferToShader(vkd, cb);
        prof.mark(cb, .initOne(.stage_in), null);

        self.kernels.epilogue.record(cb, self.shared.embed, .{
            .d = l.d,
            .streams = l.streams,
            .rank = l.rank,
            .source = .embed,
            .norm = @intFromBool(self.engram_layer != @as(u32, 0)),
            .a_off = 0,
            .a_rstride = l.stage_row,
            .p_rstride = l.proj,
            .eps = self.card.rms_norm_eps,
        }, n);
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.embed), null);
    }

    /// The engram of the rows: the key and the value linears over the entries, the gate with the
    /// conv of each slot run, and the norm of the first prologue of the layer.
    fn recordEngram(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        step: Step,
        probe: ?*const ProbeCopies,
    ) void {
        const vkd = self.ctx.vkd;
        const l = self.layout;
        const k = self.kernels;
        const n = step.n();
        const e = self.card.qwen4.?.engram;
        if (probe) |pc| {
            pc.copyRow(self, cb, .engram_before, null, .h, n - 1, l.state);
        }

        k.reduce_f32.recordRows(cb, self.shared.engram_key, l.entries, l.state, n);
        k.reduce_f32.recordRows(cb, self.shared.engram_value, l.entries, l.d, n);
        barrierShader(vkd, cb);
        var runs: RunIterator = .{ .rows = step.rows };
        while (runs.next()) |run| {
            k.engram_gate.record(cb, self.shared.engram_gate, .{
                .d = l.d,
                .streams = l.streams,
                .kernel = e.conv_kernel,
                .dilation = e.convDilation(),
                .n_rows = run.len,
                .row0 = run.first,
                .conv_off = run.slot * l.engram_conv,
                .eps = self.card.rms_norm_eps,
                .root_d = kernels.engram.EngramGate.rootOf(l.d),
            });
        }

        barrierShader(vkd, cb);
        if (probe) |pc| {
            pc.copyRow(self, cb, .engram_after, null, .h, n - 1, l.state);
        }

        k.epilogue.record(cb, self.shared.engram_norm, .{
            .d = l.d,
            .streams = l.streams,
            .rank = l.rank,
            .source = .none,
            .norm = 1,
            .a_off = 0,
            .a_rstride = l.d,
            .p_rstride = l.proj,
            .eps = self.card.rms_norm_eps,
        }, n);
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.embed), null);
    }

    /// The prologue of a unit: the down-inject matmul, the rank mix, and the stream mix into `u`.
    fn recordPrologue(
        self: *const Program,
        cb: vk.CommandBuffer,
        unit: Unit,
        layer: u32,
        n: u32,
    ) void {
        const sets = &self.layer_sets[layer];
        const l = self.layout;
        const name = switch (unit) {
            .attn => "hc_attn_down_inject",
            .ffn => "hc_ffn_down_inject",
        };
        self.mixDown(cb, sets.down.get(unit), name, n, l.proj);
        self.recordMix(cb, sets.mix.get(unit), l.proj, n);
    }

    /// The rank mix of the down outputs at the row stride `p_rstride`, then the stream mix.
    fn recordMix(
        self: *const Program,
        cb: vk.CommandBuffer,
        mix_set: vk.DescriptorSet,
        p_rstride: u32,
        n: u32,
    ) void {
        const vkd = self.ctx.vkd;
        const l = self.layout;
        barrierShader(vkd, cb);
        self.kernels.rank.record(cb, self.shared.rank, .{
            .rank = l.rank,
            .streams = l.streams,
            .p_rstride = p_rstride,
        }, n);
        barrierShader(vkd, cb);
        self.kernels.mix.record(cb, mix_set, n);
        barrierShader(vkd, cb);
    }

    /// The epilogue of the token mixer: the write back of `unit_out`, then the norm of the MoE
    /// prologue.
    fn recordEpilogue(self: *const Program, cb: vk.CommandBuffer, layer: u32, n: u32) void {
        const l = self.layout;
        self.kernels.epilogue.record(cb, self.layer_sets[layer].epilogue_attn, .{
            .d = l.d,
            .streams = l.streams,
            .rank = l.rank,
            .source = .unit,
            .norm = 1,
            .a_off = 0,
            .a_rstride = l.d,
            .p_rstride = l.proj,
            .eps = self.card.rms_norm_eps,
        }, n);
        barrierShader(self.ctx.vkd, cb);
    }

    /// The GDN token mixer: the fused projections, the step of each slot run, and the output
    /// projection into `unit_out`.
    fn recordGdn(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        step: Step,
        layer: u32,
    ) void {
        const vkd = self.ctx.vkd;
        const l = self.layout;
        const sets = &self.layer_sets[layer];
        const g = self.card.gdn.?;
        const n = step.n();
        self.matmul(cb, sets.qkv_gate, "attn_qkv_gate", n, l.d, l.qkv_gate);
        self.matmul(cb, sets.beta_alpha, "ssm_beta_alpha", n, l.d, l.beta_alpha);
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.gdn_proj), null);

        // The runs of two slots touch disjoint states and rows, so no barrier sits between them.
        var runs: RunIterator = .{ .rows = step.rows };
        while (runs.next()) |run| {
            self.kernels.gdn.recordRun(
                cb,
                sets.gdn,
                g.group_count,
                g.time_step_rank,
                g.state_size,
                g.conv_kernel,
                self.card.rms_norm_eps,
                run.len,
                run.first,
                run.slot * l.gdn_state,
                run.slot * l.gdn_conv,
            );
        }

        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.gdn), null);
        self.matmul(cb, sets.ssm_out, "ssm_out", n, l.value, l.d);
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.gdn_out), null);
    }

    /// The gated attention: the projections, the norm of each head of q and k, the RoPE, the KV
    /// commit of every row, the attention, the output gate, and the output projection. With the
    /// indexer on (`ix`), the header states the steps that the layer adds.
    fn recordAttention(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        step: Step,
        plan: *const attn_split.AttnPlan,
        ix: ?*const IndexStep,
        layer: u32,
    ) void {
        const vkd = self.ctx.vkd;
        const l = self.layout;
        const k = self.kernels;
        const c = self.card;
        const sets = &self.layer_sets[layer];
        const kv = self.kv.?;
        const index = self.kv_index[layer].?;
        const n = step.n();
        const sparse = if (ix) |x| x.any_sparse else false;
        const closes = if (ix) |x| x.closes else false;
        self.matmul(cb, sets.attn_q, "attn_q", n, l.d, l.q_gate);
        self.matmul(cb, sets.attn_k, "attn_k", n, l.d, l.kv);
        self.matmul(cb, sets.attn_v, "attn_v", n, l.d, l.kv);
        if (ix != null) {
            // The index key of every row, and the index query input when a row is sparse.
            prof.mark(cb, .initOne(.attn_proj), null);
            k.reduce_f32.recordRows(cb, sets.index_k, l.d, l.index.key_width, n);
            if (sparse) {
                k.reduce_f32.recordRows(cb, sets.index_q, l.d, l.index.queryLen(), n);
            }
            barrierShader(vkd, cb);
            prof.mark(cb, .initOne(.index_proj), null);
        } else {
            barrierShader(vkd, cb);
            prof.mark(cb, .initOne(.attn_proj), null);
        }

        if (closes) {
            barrierShaderToTransfer(vkd, cb);
            self.copyClosingGroups(cb, step, index);
            barrierTransferToShader(vkd, cb);
            prof.mark(cb, .initOne(.index_key), null);
        }

        // The q pass splits the query and the gate of each head. The k pass norms in place.
        var t: u32 = 0;
        while (t < n) : (t += 1) {
            k.qk_norm.recordRow(
                cb,
                sets.qk_q,
                l.heads,
                l.head_dim,
                2 * l.head_dim,
                l.head_dim,
                true,
                c.rms_norm_eps,
                t * l.q_gate,
                t * l.q,
            );
            k.qk_norm.recordRow(
                cb,
                sets.qk_k,
                l.kv_heads,
                l.head_dim,
                l.head_dim,
                0,
                false,
                c.rms_norm_eps,
                t * l.kv,
                t * l.kv,
            );
        }

        self.endOp(cb, prof, .qk_norm, sparse, closes);
        if (sparse) {
            self.recordQueryNorm(cb, sets, n);
        }
        if (sparse and closes) {
            prof.mark(cb, .initOne(.index_score), null);
        }
        if (closes) {
            self.recordGroupNorms(cb, step, sets);
        }
        self.endIndexOps(cb, prof, sparse, closes);

        var runs: RunIterator = .{ .rows = step.rows };
        while (runs.next()) |run| {
            const heads = [2]u32{ l.heads, l.kv_heads };
            const rope_sets = [2]vk.DescriptorSet{ self.shared.rope_q, self.shared.rope_k };
            for (heads, rope_sets) |n_heads, set| {
                k.rope.recordInto(
                    cb,
                    set,
                    run.pos,
                    n_heads,
                    l.head_dim,
                    c.rope_dim_count,
                    c.rope_freq_base,
                    run.len,
                    1,
                    run.first,
                    .neox,
                );
            }
        }

        self.endOp(cb, prof, .rope, sparse, closes);
        if (sparse) {
            self.recordQueryRope(cb, step);
        }
        if (sparse and closes) {
            prof.mark(cb, .initOne(.index_score), null);
        }
        if (closes) {
            self.recordGroupRope(cb, step, sets);
        }
        self.endIndexOps(cb, prof, sparse, closes);

        // Every row writes its K and V rows before any row attends. The index keys past the last
        // closed group join the open group of their slot in the same transfer.
        const src = fused_commands.recordKvCommit(vkd, cb, self.kvCommit(), n);
        self.scatterRows(cb, step, src.k, index, .k);
        self.scatterRows(cb, step, src.v, index, .v);
        if (ix != null) {
            self.copyOpenGroups(cb, step, index);
        }
        barrierTransferToShader(vkd, cb);
        prof.mark(cb, .initOne(.kv_commit), null);

        // Every group key of the step is in the store, so each sparse row selects its list.
        if (sparse) {
            self.recordSelect(cb, prof, step, sets, ix.?);
        }

        const Attn = kernels.AttnKernels;
        const attn: Attn = .{
            .single = &k.attn_single,
            .multi = &k.attn_multi,
            .passes = &k.attn_split,
            .batch = null,
            .prof = prof,
            .select = if (k.index) |*kernel| &kernel.attn_select else null,
        };
        attn_record.record(Attn, attn, cb, plan, .{
            .shape = .{
                .n_heads = l.heads,
                .n_kv_heads = l.kv_heads,
                .head_dim = l.head_dim,
                .stream_stride_elems = kv.layout.streamStrideElems(),
                .max_splits = l.max_splits,
            },
            .resident = .{ .multi = sets.attn_resident },
            .split = sets.attn_split,
            .merge = self.shared.attn_merge,
            .select = if (sparse) .{
                .set = sets.attn_select,
                .group = l.index.group,
                .list_stride = l.index_list,
                .positions = ix.?.positions[0..n],
            } else null,
        });
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.attention), if (plan.group_count > 0) .merge else null);

        k.gate.recordInto(cb, self.shared.gate, n * l.q);
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.attn_gate), null);
        self.matmul(cb, sets.attn_output, "attn_output", n, l.q, l.d);
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.o_proj), null);
    }

    /// End the dispatches of `op`. With no index dispatch after them the barrier comes first,
    /// as in a step with the indexer off. Else the mark comes alone, and the index dispatches
    /// share the barrier group.
    fn endOp(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        op: layer_op.LayerOp,
        sparse: bool,
        closes: bool,
    ) void {
        if (!sparse and !closes) {
            barrierShader(self.ctx.vkd, cb);
        }
        prof.mark(cb, .initOne(op), null);
    }

    /// The barrier after the index dispatches of a barrier group, and their mark: the group keys
    /// when a run closes a group, else the index queries.
    fn endIndexOps(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        sparse: bool,
        closes: bool,
    ) void {
        if (!sparse and !closes) return;

        barrierShader(self.ctx.vkd, cb);
        prof.mark(cb, .initOne(if (closes) .index_key else .index_score), null);
    }

    /// The norm of each head of the index query of every row.
    fn recordQueryNorm(
        self: *const Program,
        cb: vk.CommandBuffer,
        sets: *const LayerSets,
        n: u32,
    ) void {
        const ix = &self.kernels.index.?;
        const push = kernels.indexer.IndexNorm.pushOf(1, self.card.rms_norm_eps, 0, 0);
        ix.norm.record(cb, sets.index_query_norm, push, n * self.layout.index.heads);
    }

    /// The RoPE of the index query of every row at the position of the row.
    fn recordQueryRope(self: *const Program, cb: vk.CommandBuffer, step: Step) void {
        const l = self.layout;
        const c = self.card;
        var runs: RunIterator = .{ .rows = step.rows };
        while (runs.next()) |run| {
            self.kernels.rope.recordInto(
                cb,
                self.shared.index_query_rope,
                run.pos,
                l.index.heads,
                l.index.key_width,
                c.rope_dim_count,
                c.rope_freq_base,
                run.len,
                1,
                run.first,
                .neox,
            );
        }
    }

    /// The first entry of run `ordinal` in `index_group`: the open group, then the index keys.
    fn groupBase(self: *const Program, run: Run, ordinal: u32) u32 {
        assert(ordinal < runs_max);
        return run.first + ordinal * (self.layout.index.group - 1);
    }

    /// Copy the open group of each slot and the index keys of its run into `index_group`, for
    /// each run that closes a group. Each closed group is then G adjacent keys.
    fn copyClosingGroups(self: *const Program, cb: vk.CommandBuffer, step: Step, index: u32) void {
        const vkd = self.ctx.vkd;
        const s = self.scratch;
        const shape = self.layout.index;
        const store = self.group_keys.?;
        const key_bytes = 4 * @as(u64, shape.key_width);
        var held: [runs_max]vk.BufferCopy = undefined;
        var keys: [runs_max]vk.BufferCopy = undefined;
        var n_held: u32 = 0;
        var n_keys: u32 = 0;
        var ordinal: u32 = 0;
        var runs: RunIterator = .{ .rows = step.rows };
        while (runs.next()) |run| : (ordinal += 1) {
            const g: RunGroups = .of(run, shape.group);
            if (g.closes == 0) continue;

            const base = self.groupBase(run, ordinal);
            if (g.held > 0) {
                held[n_held] = .{
                    .src_offset = store.openAt(index, run.slot, 0).offset,
                    .dst_offset = base * key_bytes,
                    .size = g.held * key_bytes,
                };
                n_held += 1;
            }
            keys[n_keys] = .{
                .src_offset = run.first * key_bytes,
                .dst_offset = (base + g.held) * key_bytes,
                .size = g.closedRows(shape.group) * key_bytes,
            };
            n_keys += 1;
        }

        assert(n_keys >= 1);
        if (n_held > 0) {
            vkd.cmdCopyBuffer(cb, store.open.buffer, s.buffer(.index_group), held[0..n_held]);
        }
        vkd.cmdCopyBuffer(cb, s.buffer(.index_key), s.buffer(.index_group), keys[0..n_keys]);
    }

    /// The key of each group that a run closes, from its G index keys in `index_group`: the
    /// mean and the norm, into the store. A group key is written here alone.
    fn recordGroupNorms(
        self: *const Program,
        cb: vk.CommandBuffer,
        step: Step,
        sets: *const LayerSets,
    ) void {
        const shape = self.layout.index;
        const store = self.group_keys.?;
        const ix = &self.kernels.index.?;
        var ordinal: u32 = 0;
        var runs: RunIterator = .{ .rows = step.rows };
        while (runs.next()) |run| : (ordinal += 1) {
            const g: RunGroups = .of(run, shape.group);
            if (g.closes == 0) continue;

            const push = kernels.indexer.IndexNorm.pushOf(
                shape.group,
                self.card.rms_norm_eps,
                self.groupBase(run, ordinal) * shape.key_width,
                store.shape.keyIndex(run.slot, g.first) * shape.key_width,
            );
            ix.norm.record(cb, sets.index_group_norm, push, g.closes);
        }
    }

    /// The RoPE of each group key that a run closes, in the store, at the first position of its
    /// group.
    fn recordGroupRope(
        self: *const Program,
        cb: vk.CommandBuffer,
        step: Step,
        sets: *const LayerSets,
    ) void {
        const shape = self.layout.index;
        const store = self.group_keys.?;
        const c = self.card;
        var runs: RunIterator = .{ .rows = step.rows };
        while (runs.next()) |run| {
            const g: RunGroups = .of(run, shape.group);
            if (g.closes == 0) continue;

            self.kernels.rope.recordInto(
                cb,
                sets.index_group_rope,
                shape.group * g.first,
                1,
                shape.key_width,
                c.rope_dim_count,
                c.rope_freq_base,
                g.closes,
                shape.group,
                store.shape.keyIndex(run.slot, g.first),
                .neox,
            );
        }
    }

    /// Copy the index keys of each run past its last closed group into the open group of its
    /// slot, between the barriers of the KV commit.
    fn copyOpenGroups(self: *const Program, cb: vk.CommandBuffer, step: Step, index: u32) void {
        const shape = self.layout.index;
        const store = self.group_keys.?;
        const key_bytes = 4 * @as(u64, shape.key_width);
        var regions: [runs_max]vk.BufferCopy = undefined;
        var n: u32 = 0;
        var runs: RunIterator = .{ .rows = step.rows };
        while (runs.next()) |run| {
            const g: RunGroups = .of(run, shape.group);
            if (g.tail == 0) continue;

            // With no closed group the run adds to the entries that the slot holds.
            const rows = if (g.closes == 0) run.len else g.tail;
            const entry = g.tail - rows;
            assert(n < runs_max);
            regions[n] = .{
                .src_offset = (run.first + run.len - rows) * key_bytes,
                .dst_offset = store.openAt(index, run.slot, entry).offset,
                .size = rows * key_bytes,
            };
            n += 1;
        }

        if (n == 0) return;

        const src = self.scratch.buffer(.index_key);
        self.ctx.vkd.cmdCopyBuffer(cb, src, store.open.buffer, regions[0..n]);
    }

    /// The row table of every selection pass of the step, between the barriers of the input
    /// copy. Every attention layer reads the same table: a row has one count, and its slot holds
    /// its keys at one place in the store of each layer.
    fn recordSelectTable(
        self: *const Program,
        cb: vk.CommandBuffer,
        step: Step,
        ix: *const IndexStep,
    ) void {
        const shape = self.layout.index;
        const store = self.group_keys.?;
        const Row = kernels.indexer.RowInfo;
        const pass_rows = select_table_elems * 4 / @sizeOf(Row);
        var table: [select_passes_max * pass_rows]Row = @splat(.{
            .n = 0,
            .picked = 0,
            .key_base = 0,
            .open = 0,
        });
        const n = step.n();
        for (step.rows, ix.positions[0..n], 0..) |r, count, i| {
            // A row that reads all of its positions has no candidate, so its lane writes no list.
            if (count == 0) continue;

            assert(count == r.pos + 1);
            assert(shape.candidates(count) <= store.shape.slotKeys());
            assert(shape.candidates(count) <= self.layout.index_words);
            const at = (i / select_rows) * pass_rows + i % select_rows;
            table[at] = .{
                .n = shape.candidates(count),
                .picked = shape.picked(count),
                .key_base = store.shape.keyIndex(r.slot, 0),
                .open = @intFromBool(count % shape.group != 0),
            };
        }

        const passes = std.math.divCeil(u32, n, select_rows) catch unreachable;
        const bytes = std.mem.sliceAsBytes(table[0 .. passes * pass_rows]);
        const dst = self.scratch.buffer(.index_rows);
        self.ctx.vkd.cmdUpdateBuffer(cb, dst, 0, bytes.len, bytes.ptr);
    }

    /// The selection of each sparse row, in passes of `select_rows` rows: the score words, the
    /// three digit stages, and the list, each stage behind a barrier. A pass with no sparse row
    /// records nothing.
    fn recordSelect(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        step: Step,
        sets: *const LayerSets,
        ix: *const IndexStep,
    ) void {
        const l = self.layout;
        const select = &self.kernels.index.?.select;
        const n = step.n();
        var first: u32 = 0;
        var pass: u32 = 0;
        while (first < n) : ({
            first += select_rows;
            pass += 1;
        }) {
            const counts = ix.positions[first..@min(n, first + select_rows)];
            var rows: u32 = 0;
            var n_max: u32 = 0;
            for (counts, 0..) |count, i| {
                if (count == 0) continue;

                rows = @intCast(i + 1);
                n_max = @max(n_max, l.index.candidates(count));
            }
            if (rows == 0) continue;

            const run: kernels.indexer.IndexSelect.Run = .{
                .rows = rows,
                .n_max = n_max,
                .push = .{
                    .word_stride = l.index_words,
                    .chunk_stride = l.index_chunks,
                    .list_stride = l.index_list,
                },
            };
            const set = sets.index_select[pass];
            select.recordStage(cb, set, run, 0);
            select.recordBarrier(cb);
            prof.mark(cb, .initOne(.index_score), null);
            var stage: u32 = 1;
            while (stage < kernels.indexer.stages) : (stage += 1) {
                select.recordStage(cb, set, run, stage);
                select.recordBarrier(cb);
            }
            prof.mark(cb, .initOne(.index_select), null);
        }
    }

    /// Copy the selection lists of the `n` rows of the layer into the stage of a probe, when a
    /// row of the step reads a selection.
    fn copySelections(
        self: *const Program,
        cb: vk.CommandBuffer,
        pc: *const ProbeCopies,
        ix: ?*const IndexStep,
        layer: u32,
        n: u32,
    ) void {
        const x = ix orelse return;
        if (!x.any_sparse) return;

        const vkd = self.ctx.vkd;
        const lists = self.scratch.buffer(.index_list);
        const bytes = 4 * @as(u64, n) * self.layout.index_list;
        barrierShaderToTransfer(vkd, cb);
        pc.copyBytes(self, cb, lists, 0, pc.offsetOf(.attn_selection, layer), bytes);
        barrierTransferToShader(vkd, cb);
    }

    /// The commit kernel, its set, and the two scratch pairs, for `recordKvCommit`.
    fn kvCommit(self: *const Program) fused_commands.KvCommit {
        const s = self.scratch;
        const kv = self.kv.?;
        return .{
            .kernel = if (self.kernels.kv_commit) |*k| k else null,
            .set = self.shared.kv_commit,
            .kv_dtype = kv.layout.kv_dtype,
            .row_elems = self.layout.kv,
            .rows_max = rows_max,
            .scratch = .{ .k = s.buffer(.k), .v = s.buffer(.v) },
            .narrowed = .{ .k = s.buffer(.k_narrowed), .v = s.buffer(.v_narrowed) },
        };
    }

    /// Copy row i of `src` to the row of its slot and position in region `index` of tensor `t`.
    fn scatterRows(
        self: *const Program,
        cb: vk.CommandBuffer,
        step: Step,
        src: vk.Buffer,
        index: u32,
        t: kv_index.KvKind,
    ) void {
        const kv = self.kv.?;
        const row_bytes: u64 = kv.layout.rowBytes();
        const dst = kv.region(index, t).buffer;
        var regions_buf: [rows_max]vk.BufferCopy = undefined;
        const regions = regions_buf[0..step.rows.len];
        for (regions, step.rows, 0..) |*region, r, i| {
            assert(r.slot < kv.layout.n_slots);
            assert(r.pos < kv.layout.window);
            const row = kv.rowAt(index, t, r.slot, r.pos);
            assert(row.buffer == dst);
            region.* = .{
                .src_offset = i * row_bytes,
                .dst_offset = row.offset,
                .size = row_bytes,
            };
        }

        self.ctx.vkd.cmdCopyBuffer(cb, src, dst, regions);
    }

    /// The MoE of the rows and its epilogue: the router, the picks, the expert groups, the
    /// experts, the shared expert, then the expert sum with the write back and the next norm.
    fn recordMoe(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        layer: u32,
        n: u32,
        probe: ?*const ProbeCopies,
    ) void {
        const vkd = self.ctx.vkd;
        const l = self.layout;
        const k = self.kernels;
        const m = self.card.moe.?;
        const sets = &self.layer_sets[layer];
        const s = self.scratch;
        const f = &self.layers[layer].frames.?;
        const ids_off = layer * rows_max * l.used;
        if (probe) |pc| {
            pc.copyRow(self, cb, .ffn_mix, layer, .u, n - 1, l.d);
        }

        k.reduce_f32.recordRows(cb, sets.router, l.d, l.router, n);
        barrierShader(vkd, cb);
        // The picks of one row are distinct, so the top k writes their group arrays itself.
        const one = n == 1;
        k.topk.recordInto(cb, self.shared.topk, .{
            .rows = n,
            .experts = l.experts,
            .used = l.used,
            .scale = m.weights_scale,
            .ids_off = ids_off,
            .logits_stride = l.router,
            .write_groups = one,
        });
        barrierShader(vkd, cb);
        if (!one) {
            k.groups.recordInto(cb, self.shared.groups, .{
                .pairs = n * l.used,
                .experts = l.experts,
                .ids_off = ids_off,
            });
            barrierShader(vkd, cb);
        }
        // The router, the picks, and the groups close on `ffn_norm`, so the `gate_up_proj` line
        // times the expert linears alone.
        prof.mark(cb, .initOne(.ffn_norm), null);

        const group_sets = if (n == 1) self.decode_group_sets else null;
        const gate_up: LinearGroup.Shape = .{
            .k = l.d,
            .n = 2 * l.ffn,
            .experts = l.experts,
            .rows = n,
            .used = l.used,
            .pair_div = l.used,
            .group_sets = group_sets,
        };
        const down: LinearGroup.Shape = .{
            .k = l.ffn,
            .n = l.d,
            .experts = l.experts,
            .rows = n,
            .used = l.used,
            .pair_div = 1,
            .group_sets = group_sets,
        };
        if (group_sets != null and layer == 0) {
            log.debug("grouped linears: 1 row, gate_up sets {d}, down sets {d} (override)", .{
                gate_up.sets(),
                down.sets(),
            });
        }
        k.gateUp(f.gate_up_quant).recordInto(cb, sets.gate_up, gate_up);
        self.matmul(cb, sets.shared_gate_up, "ffn_gate_up_shexp", n, l.d, 2 * l.shared_ffn);
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.gate_up_proj), null);

        // The shared SwiGLU of one row writes `shared_act` at once. A wider step writes the wide
        // rows, and a copy packs the first half of each.
        const wide = n > 1;
        const swiglu_set = if (wide) self.shared.swiglu_wide else self.shared.swiglu_one;
        k.swiglu.recordInto(cb, swiglu_set, (n - 1) * 2 * l.shared_ffn + l.shared_ffn);
        if (wide) {
            // The copy of the layer before wrote `shared_act`, so the barrier orders both writes.
            fused_commands.barrierShaderToTransferWrite(vkd, cb);
            var regions_buf: [rows_max]vk.BufferCopy = undefined;
            const regions = regions_buf[0..n];
            const act_bytes = 4 * @as(u64, l.shared_ffn);
            for (regions, 0..) |*region, i| {
                region.* = .{
                    .src_offset = i * 2 * act_bytes,
                    .dst_offset = i * act_bytes,
                    .size = act_bytes,
                };
            }
            vkd.cmdCopyBuffer(cb, s.buffer(.shared_wide), s.buffer(.shared_act), regions);
            barrierTransferToShader(vkd, cb);
        } else {
            barrierShader(vkd, cb);
        }
        prof.mark(cb, .initOne(.swiglu), null);

        k.downOf(f.down_quant).recordInto(cb, sets.down_group, down);
        self.matmul(cb, sets.shared_down, "ffn_down_shexp", n, l.shared_ffn, l.d);
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.down_proj), null);
        if (probe) |pc| {
            pc.copyMoe(self, cb, layer, n);
        }

        // The epilogue before the engram layer writes no norm: the engram changes the streams.
        const next = layer + 1;
        k.epilogue_ffn.record(cb, sets.epilogue_ffn, .{
            .d = l.d,
            .streams = l.streams,
            .rank = l.rank,
            .source = .unit,
            .norm = @intFromBool(self.engram_layer != next),
            .a_off = 0,
            .a_rstride = l.d,
            .p_rstride = l.proj,
            .used = l.used,
            .router_rstride = l.router,
            .router_col = l.experts,
            .eps = self.card.rms_norm_eps,
        }, n);
        barrierShader(vkd, cb);
        prof.mark(cb, .initOne(.ffn_residual), null);
        if (probe) |pc| {
            pc.copyRow(self, cb, .ffn_residual, layer, .h, n - 1, l.state);
        }
    }

    /// The output mix of every row, then the head and the readback of the `want_logits` suffix
    /// in one dispatch.
    fn recordHead(
        self: *const Program,
        cb: vk.CommandBuffer,
        prof: *gpu_profile.GpuProfile,
        step: Step,
        probe: ?*const ProbeCopies,
    ) void {
        const vkd = self.ctx.vkd;
        const l = self.layout;
        const s = self.scratch;
        const n = step.n();
        const first = step.first_logit;
        assert(first < n);
        assert(n - first <= l.head_rows);

        // The output mix holds no inject output, so its down rows hold the rank alone.
        self.mixDown(cb, self.shared.out_down, "output_hc_down", n, l.rank);
        self.recordMix(cb, self.shared.out_mix, l.rank, n);
        barrierShaderToTransfer(vkd, cb);

        // Compact the suffix to the front of `head_in`, which the head set binds.
        const row_bytes = 4 * @as(u64, l.d);
        const m = n - first;
        fused_commands.copyDeviceToDevice(
            vkd,
            cb,
            s.buffer(.u),
            first * row_bytes,
            s.buffer(.head_in),
            0,
            m * row_bytes,
        );
        if (probe) |pc| {
            pc.copyBytes(self, cb, s.buffer(.u), (n - 1) * row_bytes, pc.final_norm_off, row_bytes);
        }
        barrierTransferToShader(vkd, cb);
        prof.mark(cb, .initOne(.final_norm), null);

        fused_head.recordPlaneHead(vkd, cb, .{
            .head = &self.kernels.head,
            .sets = @as(*const [1]vk.DescriptorSet, &self.shared.head),
            .logits = s.buffer(.logits),
            .stage_out = self.stage_out,
            .k = l.d,
            .vocab = l.vocab,
            .weight_rows = self.head.head.rows,
            .chunk_rows = l.head_rows,
        }, m);
        prof.mark(cb, .initOne(.lm_head), null);
    }

    /// Record one Q8_0 matmul of the shared matmul rule.
    fn matmul(
        self: *const Program,
        cb: vk.CommandBuffer,
        set: vk.DescriptorSet,
        name: []const u8,
        rows: u32,
        k: u32,
        n: u32,
    ) void {
        assert(set != .null_handle);
        const shape: fused_layer_kernels.MatmulShape = .{ .rows = rows, .k = k, .n = n };
        fused_layer_kernels.recordMatmul(cb, &self.kernels.linear, .q8_0, set, name, shape);
    }

    /// A mix down matmul into `proj`: the k-split GEMM where `gemmSegments` takes it, else the
    /// shared rule. Only these matmuls bind a binding 3 that holds the segment planes.
    fn mixDown(
        self: *const Program,
        cb: vk.CommandBuffer,
        set: vk.DescriptorSet,
        name: []const u8,
        rows: u32,
        n: u32,
    ) void {
        const k = self.layout.state;
        const segments = matmul_kernel.gemmSegments(rows, k, n, self.kernels.split_forms);
        assert(segments == 1 or segments == kernels.LinearGemmSplit.segments);
        assert(n <= self.layout.proj);
        if (segments == 1) return self.matmul(cb, set, name, rows, k, n);

        assert(set != .null_handle);
        self.kernels.split.recordInto(cb, set, rows, k, n);
    }
};

/// The bindings of one set of a frame quant, at most `LinearGroup.bindings_max`.
const FrameInfos = struct {
    infos: [LinearGroup.bindings_max]View,
    len: u32,

    fn slice(self: *const FrameInfos) []const View {
        return self.infos[0..self.len];
    }
};

/// The values that a probed step copies back for the last row, and the selection lists of every
/// row. Each lands at its own offset in the host stage of the probe. A selection list is ids, and
/// every other point is floats.
pub const ProbePoint = enum {
    engram_before,
    engram_after,
    attn_mix,
    /// The selection list of every row of an attention layer, `index_list` entries a row, when a
    /// row of the step reads a selection.
    attn_selection,
    attn_output,
    mixer_residual,
    ffn_mix,
    ffn_route_weights,
    ffn_down_proj,
    ffn_shexp,
    ffn_residual,
};

/// The copies of a probed step into the host stage of the probe, and the layout of that stage:
/// the two states around the engram, the points of each layer, the output mix, then the router
/// rows and the ids of every row of each layer.
pub const ProbeCopies = struct {
    stage: vk.Buffer,
    /// The floats of the points of one layer, and the offset of each in a layer.
    per_layer: u64,
    at: std.EnumArray(ProbePoint, u64),
    layers_off: u64,
    final_norm_off: u64,
    route_logits_off: u64,
    route_ids_off: u64,
    total: u64,

    pub fn of(l: Layout) ProbeCopies {
        var at: std.EnumArray(ProbePoint, u64) = .initFill(0);
        at.set(.engram_after, l.state);
        const widths = [_]struct { p: ProbePoint, w: u64 }{
            .{ .p = .attn_mix, .w = l.d },
            .{ .p = .attn_selection, .w = if (l.index_fits) rows_max * l.index_list else 0 },
            .{ .p = .attn_output, .w = l.d },
            .{ .p = .mixer_residual, .w = l.state },
            .{ .p = .ffn_mix, .w = l.d },
            .{ .p = .ffn_route_weights, .w = l.used },
            .{ .p = .ffn_down_proj, .w = @as(u64, l.used) * l.d },
            .{ .p = .ffn_shexp, .w = l.d },
            .{ .p = .ffn_residual, .w = l.state },
        };
        var off: u64 = 0;
        for (widths) |e| {
            at.set(e.p, off);
            off += e.w;
        }

        const layers_off: u64 = 2 * @as(u64, l.state);
        const final_norm_off = layers_off + @as(u64, l.layers) * off;
        const route_logits_off = final_norm_off + l.d;
        const route_ids_off = route_logits_off + @as(u64, l.layers) * rows_max * l.router;
        return .{
            .stage = .null_handle,
            .per_layer = off,
            .at = at,
            .layers_off = layers_off,
            .final_norm_off = final_norm_off,
            .route_logits_off = route_logits_off,
            .route_ids_off = route_ids_off,
            .total = route_ids_off + @as(u64, l.layers) * rows_max * l.used,
        };
    }

    /// The float offset of `p` of `layer` (null: outside the layers) in the stage.
    pub fn offsetOf(self: *const ProbeCopies, p: ProbePoint, layer: ?u32) u64 {
        return switch (p) {
            .engram_before, .engram_after => self.at.get(p),
            else => self.layers_off + @as(u64, layer.?) * self.per_layer + self.at.get(p),
        };
    }

    /// The float offset of the router rows of `layer`: `rows_max` rows of `router` logits.
    pub fn routeLogitsOf(self: *const ProbeCopies, l: Layout, layer: u32) u64 {
        return self.route_logits_off + @as(u64, layer) * rows_max * l.router;
    }

    /// Copy `count` floats of row `row` of scratch buffer `b`, between the barriers of a transfer.
    fn copyRow(
        self: *const ProbeCopies,
        prog: *const Program,
        cb: vk.CommandBuffer,
        p: ProbePoint,
        layer: ?u32,
        b: Buf,
        row: u32,
        count: u64,
    ) void {
        const vkd = prog.ctx.vkd;
        barrierShaderToTransfer(vkd, cb);
        const src = 4 * @as(u64, row) * count;
        self.copyBytes(prog, cb, prog.scratch.buffer(b), src, self.offsetOf(p, layer), 4 * count);
        barrierTransferToShader(vkd, cb);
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

    /// The router rows and the ids of every row, and the route weights, the down rows, and the
    /// shared expert of the last row.
    fn copyMoe(
        self: *const ProbeCopies,
        prog: *const Program,
        cb: vk.CommandBuffer,
        layer: u32,
        n: u32,
    ) void {
        const l = prog.layout;
        const s = prog.scratch;
        const vkd = prog.ctx.vkd;
        const k: u64 = l.used;
        const last: u64 = n - 1;
        barrierShaderToTransfer(vkd, cb);
        const logits = 4 * @as(u64, n) * l.router;
        self.copyBytes(prog, cb, s.buffer(.route_logits), 0, self.routeLogitsOf(l, layer), logits);
        const ids_at = @as(u64, layer) * rows_max * k;
        const ids = s.buffer(.route_ids);
        self.copyBytes(prog, cb, ids, 4 * ids_at, self.route_ids_off + ids_at, 4 * n * k);
        const w_at = self.offsetOf(.ffn_route_weights, layer);
        self.copyBytes(prog, cb, s.buffer(.route_weights), 4 * last * k, w_at, 4 * k);
        const downs = k * l.d;
        const downs_at = self.offsetOf(.ffn_down_proj, layer);
        self.copyBytes(prog, cb, s.buffer(.downs), 4 * last * downs, downs_at, 4 * downs);
        const shexp_at = self.offsetOf(.ffn_shexp, layer);
        const d_bytes = 4 * @as(u64, l.d);
        self.copyBytes(prog, cb, s.buffer(.shared_down), last * d_bytes, shexp_at, d_bytes);
        barrierTransferToShader(vkd, cb);
    }
};

// -- api --------------------------------------------------------------------

/// The GDN shape of `card` that picks the blob of the GDN step. `checkCard` of the runner keeps
/// the value heads a whole multiple of the key heads.
pub fn gdnHeads(card: *const loader.ModelCard) kernels.GdnDecode.Heads {
    const g = card.gdn.?;
    assert(g.group_count >= 1);
    assert(g.time_step_rank % g.group_count == 0);
    return .{ .v_per_k = g.time_step_rank / g.group_count, .conv_taps = g.conv_kernel };
}

/// The frame form of the gate and up linear of an expert tensor at `quant`. The store of the
/// kernel holds the SwiGLU.
pub fn gateUpQuant(quant: KQuant) LinearGroup.Quant {
    return switch (quant) {
        .q4_k => .q4_k_swiglu_frames,
        .q5_k => .q5_k_swiglu_frames,
        .q6_k => unreachable, // The upload guard takes Q4_K and Q5_K gate and up tensors.
    };
}

/// The frame form of the down linear of an expert tensor at `quant`.
pub fn downQuant(quant: KQuant) LinearGroup.Quant {
    return switch (quant) {
        .q5_k => .q5_k_frames,
        .q6_k => .q6_k_frames,
        .q4_k => unreachable, // The upload guard takes Q5_K and Q6_K down tensors.
    };
}

/// Copy the expert ids of the first `n` rows of each layer into `stage`, at the scratch layout:
/// layer l at `l * rows_max * used` ids. One copy call holds a region per layer.
pub fn recordRouteCopy(prog: *const Program, cb: vk.CommandBuffer, stage: vk.Buffer, n: u32) void {
    const l = prog.layout;
    assert(n >= 1);
    assert(n <= rows_max);
    assert(l.layers <= limits.max_layers);
    var regions: [limits.max_layers]vk.BufferCopy = undefined;
    const layer_bytes = 4 * @as(u64, rows_max) * l.used;
    for (regions[0..l.layers], 0..) |*region, layer| {
        region.* = .{
            .src_offset = layer * layer_bytes,
            .dst_offset = layer * layer_bytes,
            .size = 4 * @as(u64, n) * l.used,
        };
    }

    barrierShaderToTransfer(prog.ctx.vkd, cb);
    prog.ctx.vkd.cmdCopyBuffer(cb, prog.scratch.buffer(.route_ids), stage, regions[0..l.layers]);
}

// -- helpers ----------------------------------------------------------------

/// The bindings of a frame quant: the input, the device parts, the four step buffers (the output,
/// the offsets, the order, the used list), the host parts, and the frame table.
fn frameInfos(
    kernel: *const LinearGroup,
    w: *const LinearGroup.FrameWeight,
    step: [5]View,
) FrameInfos {
    assert(kernel.quant.frames);
    assert(kernel.quant.isKQuant());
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
    for (w.host[0..parts]) |v| {
        add(&out, v);
    }
    add(&out, w.table);
    assert(out.len == kernel.quant.bindings());
    return out;
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const test_gguf = @import("../testing/test_gguf.zig");

test "RunIterator: the runs of a step are the adjacent rows of each slot" {
    const rows = [_]StepRow{
        .{ .slot = 1, .token = 0, .pos = 4, .want_logits = false },
        .{ .slot = 1, .token = 0, .pos = 5, .want_logits = false },
        .{ .slot = 0, .token = 0, .pos = 9, .want_logits = true },
        .{ .slot = 2, .token = 0, .pos = 0, .want_logits = true },
        .{ .slot = 2, .token = 0, .pos = 1, .want_logits = true },
    };
    var runs: RunIterator = .{ .rows = &rows };
    const want = [_]Run{
        .{ .first = 0, .len = 2, .slot = 1, .pos = 4 },
        .{ .first = 2, .len = 1, .slot = 0, .pos = 9 },
        .{ .first = 3, .len = 2, .slot = 2, .pos = 0 },
    };
    for (want) |run| {
        try testing.expectEqual(run, runs.next().?);
    }
    try testing.expectEqual(@as(?Run, null), runs.next());
}

test "Layout: the widths of the device-shaped card" {
    const card = test_gguf.qwen4DeviceCard();
    const l: Layout = .of(&card, .f32, 1);
    try testing.expectEqual(@as(u32, 1024), l.state);
    try testing.expectEqual(@as(u32, 260), l.proj);
    // Two key heads and four value heads of 128: q, k, v, then the gate z.
    try testing.expectEqual(@as(u32, 2 * 256 + 512 + 512), l.qkv_gate);
    try testing.expectEqual(@as(u32, 4 * 128 * 128), l.gdn_state);
    try testing.expectEqual(@as(u32, 3 * 1024), l.gdn_conv);
    try testing.expectEqual(@as(u32, 9), l.router);
    try testing.expectEqual(l.d + l.entries, l.stage_row);
    try testing.expectEqual(@as(u32, 0), l.kv_narrowed);
    const half: Layout = .of(&card, .f16, 1);
    try testing.expectEqual(l.kv / 2, half.kv_narrowed);
    try testing.expect(scratchBytes(half) > scratchBytes(l));
}
