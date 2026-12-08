//! The bind pass of the fused layer kernels. It makes the descriptor sets of every layer op of a
//! fused runner and keys them by op in the binding table that the record pass reads.
//!
//! Pairing. Each bind method has the name of the record method in `fused_layer_kernels.zig` that
//! reads its sets. The bind pass writes and the record pass reads the sets of each op through one
//! check, so the two agree on the sets of every op.
//!
//! When. At init, `bindLayers` runs the forward of each layer through a private kernel set. Each of
//! its methods makes the sets of its op for all three step kinds. A count pass over the same
//! methods sizes the descriptor pool first, so the pool holds the sets exactly.
//!
//! Shared sets. The ops that bind no layer buffer share one set across the layers: the rope, the
//! gate, the residual, and the SwiGLU.
//!
//! Rotation. A rotating op holds one more set after its own sets: the source rows and the
//! destination rows of the rotation pass, and the signs. A norm rotates `x_norm` into
//! `x_norm_rotated`, and every other op binds its output as both. The layers share one such set
//! for each rotated buffer. A folded weight that reads `x_norm` binds `x_norm_rotated` as its
//! input, and an unfolded weight of the same call binds `x_norm`.
//!
//! Next-token block. A runner with a next-token block gives the pass one more entry after the
//! trunk layers. The pass then runs the whole block through `forwardNextToken`, so the block
//! holds the sets of a full-attention layer and of its two own ops.
//!
//! Replay. With drafting on, each recurrent layer holds one more recurrence set after its scan
//! set. It binds the kept inputs of the draft rows in place of the step scratch, so a commit steps
//! the matched rows again on the slabs of the slot with the kernel of the step.
//!
//! Holds. A `BindInput` points at what the runner owns, and the pass owns nothing but the sets that
//! it makes from the pool.
//!
//! Comptime. The bind pass takes the decoder layer file, whose `forward` it runs.

const std = @import("std");
const build_options = @import("build_options");
const vk = @import("vulkan");

const vulkan_ctx = @import("../../ops_vulkan/vulkan_ctx.zig");
const loader = @import("../../io/gguf/loader.zig");
const naive = @import("../../ops/naive.zig");
const kernels = @import("../../ops_vulkan/kernels.zig");
const fused_layer_kernels = @import("fused_layer_kernels.zig");
const layer_kernels = @import("../layer_kernels.zig");
const rotation_plan = @import("rotation_plan.zig");
const fused_drafts = @import("fused_drafts.zig");

const Activation = layer_kernels.Activation;
const LayerBinding = layer_kernels.LayerBinding;
const LayerOp = layer_kernels.LayerOp;
const LayerRotations = rotation_plan.LayerRotations;
const Projection = layer_kernels.Projection;
const Weight = layer_kernels.Weight;
const op_sets_max = layer_kernels.op_sets_max;
const OpResources = fused_layer_kernels.OpResources;
const assertSets = fused_layer_kernels.assertSets;
const assert = std.debug.assert;

comptime {
    if (!build_options.use_vulkan) {
        @compileError("runtime/gpu/fused_layer_bind.zig was included in a non-vulkan build.");
    }
}

// -- types ------------------------------------------------------------------

/// The buffers of one weight that a set binds: the scales and the quants of a matrix, or the one
/// f32 buffer of a vector.
pub const WeightBuffers = union(enum) {
    matrix: *const kernels.Q80Weight,
    vector: vk.DescriptorBufferInfo,
};

/// The buffers of one layer of the range that its sets bind.
pub const LayerBuffers = struct {
    /// Null: the layer holds no such weight.
    weights: std.EnumArray(Weight, ?WeightBuffers),
    /// The recurrent state and the conv ring of every slot. Null: the layer holds no such state.
    state: ?vk.DescriptorBufferInfo,
    conv: ?vk.DescriptorBufferInfo,
};

/// The kept GDN inputs of a runner with drafting on, as the replay sets bind them.
pub const KeptInputs = struct {
    buffer: vk.Buffer,
    layout: fused_drafts.KeptLayout,
    /// The index of each layer of the range among the recurrent layers. Null: a KV layer.
    gdn_index: []const ?u32,
};

/// What the bind pass binds: the buffers and the pipelines of one fused runner, which owns them.
pub const BindInput = struct {
    card: *const loader.ModelCard,
    ctx: *const vulkan_ctx.Context,
    /// The model index of `layers[0]`.
    first_layer: u32,
    /// The buffers of each layer of the range, then of the next-token block when the runner
    /// holds one.
    layers: []const LayerBuffers,
    /// The KV region of each entry of `layers`. Null: the layer holds no KV.
    kv_index: []const ?u32,
    /// Null: drafting off, so a recurrent layer binds no replay set.
    kept: ?KeptInputs = null,
    /// The elements of each activation in one step row. Zero: no buffer.
    widths: *const std.EnumArray(Activation, u32),
    /// The buffer of each activation. Null: no buffer.
    acts: std.EnumArray(Activation, ?vk.DescriptorBufferInfo),
    /// The rotations of each entry of `layers`.
    layer_rotations: []const LayerRotations,
    /// The rotated norm rows and the sign vectors. Null: the card has no rotation.
    x_norm_rotated: ?vk.DescriptorBufferInfo,
    signs: ?vk.DescriptorBufferInfo,
    /// The divisor of each rotated pair, binding 1 of the rope shaders.
    rope_freqs: vk.DescriptorBufferInfo,
    /// The part records of the split attention.
    attn_records: vk.DescriptorBufferInfo,
    kv: *const kernels.KvStore,

    /// The set layout that every linear pipeline of every quant shares.
    linear_set_layout: vk.DescriptorSetLayout,
    k_rmsnorm: *const kernels.Rmsnorm,
    k_rope: *const kernels.RopeMulti,
    k_swiglu: *const kernels.Swiglu,
    k_residual: *const kernels.ResidualAdd,
    /// The kernels of the QK norm, the gate, and the GDN, and the GDN chunk rows.
    op_resources: *const OpResources,
    attn: kernels.AttnKernels,
};

/// The descriptor sets and the storage descriptors that a pool must hold.
pub const SetCount = struct {
    sets: u32 = 0,
    descriptors: u32 = 0,
};

const AllocError = vk.DeviceWrapper.AllocateDescriptorSetsError;

/// The kernel set of the bind pass. Each method makes the sets of its op for all three step kinds,
/// then keys them in the binding of the layer. The count pass holds no pool, so it counts the sets
/// and makes none.
const BindKernels = struct {
    card: *const loader.ModelCard,
    input: *const BindInput,
    /// Null on the count pass.
    pool: ?vk.DescriptorPool,
    /// Empty on the count pass.
    bindings: []LayerBinding,
    made: SetCount = .{},
    /// The first failed allocation. The methods return void, so the pass returns it at the end.
    failed: ?AllocError = null,
    /// The sets of the ops that bind no layer buffer, made at their first layer and then shared.
    rope_sets: ?[2]vk.DescriptorSet = null,
    gate_set: ?vk.DescriptorSet = null,
    swiglu_set: ?vk.DescriptorSet = null,
    /// The residual sets, keyed by the activation that the op adds to `x`.
    residual_sets: std.EnumArray(Activation, ?vk.DescriptorSet) = .initFill(null),
    /// The rotation sets, keyed by the activation that an op rotates.
    rotate_sets: std.EnumArray(Activation, ?vk.DescriptorSet) = .initFill(null),

    pub fn norm(self: *BindKernels, layer: u32, op: LayerOp, weight: Weight) void {
        assert(op == .attn_norm or op == .ffn_norm);

        const layout = self.input.k_rmsnorm.pipeline.set_layout;
        const w = self.vector(layer, weight);
        const set = self.make(layout, &.{ self.act(.x), w, self.act(.x_norm) });
        self.putRotating(layer, op, &.{set}, .x_norm);
    }

    pub fn project(
        self: *BindKernels,
        layer: u32,
        op: LayerOp,
        in: Activation,
        outs: []const Projection,
    ) void {
        assert(outs.len >= 1);
        assert(outs.len <= layer_kernels.projections_max);

        // The record pass reads the matmul shape from the widths, so each weight must hold it.
        const layout = self.input.linear_set_layout;
        const folded = &self.input.layer_rotations[self.rangeIndex(layer)].folded;
        var sets: [layer_kernels.projections_max]vk.DescriptorSet = undefined;
        for (outs, sets[0..outs.len]) |p, *set| {
            // A norm keeps its plain rows, so its folded readers take the rotated copy. Every
            // other rotating op rotates in place, so its readers take the buffer of the op.
            const copied = in == .x_norm and folded.contains(p.weight);
            const input = if (copied) self.input.x_norm_rotated.? else self.act(in);
            // No barrier sits between the per-row matvecs of one weight.
            assert(input.buffer != self.act(p.out).buffer);
            const w = self.matrix(layer, p.weight);
            assert(w.in_features == self.input.widths.get(in));
            assert(w.out_features == self.input.widths.get(p.out));
            set.* = self.make(layout, &.{ input, w.scales, w.quants, self.act(p.out) });
        }

        self.put(layer, op, sets[0..outs.len]);
    }

    pub fn qkNorm(self: *BindKernels, layer: u32) void {
        // The k pass writes no gate, but its layout holds the gate binding too.
        const layout = self.input.op_resources.qk_norm.?.pipeline.set_layout;
        const gate_out = self.act(.gate);
        const q_norm = self.vector(layer, .attn_q_norm);
        const k_norm = self.vector(layer, .attn_k_norm);
        self.put(layer, .qk_norm, &.{
            self.make(layout, &.{ self.act(.q_gate), q_norm, self.act(.q), gate_out }),
            self.make(layout, &.{ self.act(.k), k_norm, self.act(.k), gate_out }),
        });
    }

    pub fn rope(self: *BindKernels, layer: u32, style: naive.RopeStyle) void {
        // A push constant picks the style, so the sets serve both styles.
        _ = style;
        if (self.rope_sets == null) {
            const layout = self.input.k_rope.pipeline.set_layout;
            const freqs = self.input.rope_freqs;
            self.rope_sets = .{
                self.make(layout, &.{ self.act(.q), freqs }),
                self.make(layout, &.{ self.act(.k), freqs }),
            };
        }

        self.put(layer, .rope, &self.rope_sets.?);
    }

    pub fn kvCommit(self: *BindKernels, layer: u32) void {
        // The commit narrows through the one commit set of the runner, so a layer binds no set.
        assert(self.kvIndex(layer) < self.input.kv.layout.n_layers);
    }

    pub fn attention(self: *BindKernels, layer: u32) void {
        // A set binds a KV region from its base, and a descriptor offset must be a multiple of
        // the offset alignment. So a region is a whole number of alignment units.
        const index = self.kvIndex(layer);
        const kv = self.input.kv;
        assert(index < kv.layout.n_layers);
        assert(kv.layout.regionBytes() % kv.lim.offset_alignment == 0);

        // Bind the slot 0 view of a decode step or a prefill chunk, the whole regions of the step
        // rows (their shader strides by slot), and the split passes.
        const k = kv.region(index, .k);
        const v = kv.region(index, .v);
        kernels.AttentionSplit.assertKBinding(k);
        kernels.AttentionSplit.assertVBinding(v);
        const q = self.act(.q);
        const out = self.act(.attn_out);
        const attn = self.input.attn;
        const k_slot = kv.slotView(index, .k, 0);
        const v_slot = kv.slotView(index, .v, 0);
        self.put(layer, .attention, &.{
            self.make(attn.single.pipeline.set_layout, &.{ q, k_slot, v_slot, out }),
            self.make(attn.multi.pipeline.set_layout, &.{ q, k, v, out }),
            self.make(attn.passes.split.set_layout, &.{ q, k, v, self.input.attn_records }),
        });
    }

    pub fn gate(self: *BindKernels, layer: u32) void {
        if (self.gate_set == null) {
            const layout = self.input.op_resources.gate.?.pipeline.set_layout;
            self.gate_set = self.make(layout, &.{ self.act(.attn_out), self.act(.gate) });
        }

        self.putRotating(layer, .attn_gate, &.{self.gate_set.?}, .attn_out);
    }

    pub fn residual(self: *BindKernels, layer: u32, op: LayerOp, src: Activation) void {
        assert(op == .mixer_residual or op == .ffn_residual);

        const set = self.residual_sets.getPtr(src);
        if (set.* == null) {
            const layout = self.input.k_residual.pipeline.set_layout;
            set.* = self.make(layout, &.{ self.act(src), self.act(.x) });
        }

        self.put(layer, op, &.{set.*.?});
    }

    pub fn swiglu(self: *BindKernels, layer: u32) void {
        if (self.swiglu_set == null) {
            const layout = self.input.k_swiglu.pipeline.set_layout;
            const ffn_gate = self.act(.ffn_gate);
            self.swiglu_set = self.make(layout, &.{ ffn_gate, self.act(.ffn_up), ffn_gate });
        }

        self.putRotating(layer, .swiglu, &.{self.swiglu_set.?}, .ffn_gate);
    }

    pub fn gdn(self: *BindKernels, layer: u32) void {
        // Read the buffers of a recurrent layer, which holds no KV.
        const r = self.rangeIndex(layer);
        assert(self.input.kv_index[r] == null);
        const buffers = &self.input.layers[r];
        const state = buffers.state.?;
        const conv = buffers.conv.?;
        const resources = self.input.op_resources;
        const chunk = resources.chunkViews();
        const conv1d = self.vector(layer, .ssm_conv1d);
        const a = self.vector(layer, .ssm_a);
        const dt = self.vector(layer, .ssm_dt);
        const norm_w = self.vector(layer, .ssm_norm);
        const qkv = self.act(.qkv);
        const z = self.act(.z);
        const alpha = self.act(.alpha);
        const beta = self.act(.beta);
        const mix_o = self.act(.mix_o);

        // Bind the step recurrence, then the chunk conv and scan. The chunk sets bind the state and
        // the conv ring of the step set, so a chunk leaves both as a step expects.
        const step_layout = resources.gdn.?.pipeline.set_layout;
        const k_chunk = &resources.gdn_chunk.?;
        var sets: [4]vk.DescriptorSet = undefined;
        sets[0] = self.make(step_layout, &.{
            qkv, z, alpha, beta, conv1d, a, dt, norm_w, state, conv, mix_o,
        });
        sets[1] = self.make(k_chunk.pipeline_conv.set_layout, &.{
            qkv, conv1d, conv, chunk[0], chunk[1], chunk[2],
        });
        sets[2] = self.make(k_chunk.pipeline_scan.set_layout, &.{
            chunk[0], chunk[1], chunk[2], alpha, beta, a, dt, norm_w, z, state, mix_o,
        });
        const kept = self.input.kept orelse {
            self.putRotating(layer, .gdn, sets[0..3], .mix_o);
            return;
        };

        // The replay set is the step set over the kept rows of this layer. Its readout rows go to
        // the first rows of `mix_o`, which no op reads after a commit.
        const g = kept.gdn_index[r].?;
        var regions: [fused_drafts.kept_acts.len]vk.DescriptorBufferInfo = undefined;
        for (&regions, 0..) |*region, kept_act| {
            region.* = .{
                .buffer = kept.buffer,
                .offset = kept.layout.regionOffset(g, kept_act),
                .range = kept.layout.regionBytes(kept_act),
            };
            assert(region.offset % self.input.ctx.buffer_limits.offset_alignment == 0);
        }

        sets[3] = self.make(step_layout, &.{
            regions[0], regions[1], regions[2], regions[3],
            conv1d,     a,          dt,         norm_w,
            state,      conv,       mix_o,
        });
        self.putRotating(layer, .gdn, &sets, .mix_o);
    }

    pub fn pair(self: *BindKernels, layer: u32) void {
        // Each set norms one input into `pair`. A push constant picks the half.
        const layout = self.input.op_resources.pair.?.pipeline.set_layout;
        const out = self.act(.pair);
        const enorm = self.vector(layer, .nextn_enorm);
        const hnorm = self.vector(layer, .nextn_hnorm);
        self.put(layer, .nextn_pair, &.{
            self.make(layout, &.{ self.act(.x), enorm, out }),
            self.make(layout, &.{ self.act(.mix_out), hnorm, out }),
        });
    }

    /// Key `sets` as the sets of `op` in `layer`. When a folded weight reads the output `out` of
    /// the op, the rotation set of `out` follows them.
    fn putRotating(
        self: *BindKernels,
        layer: u32,
        op: LayerOp,
        sets: []const vk.DescriptorSet,
        out: Activation,
    ) void {
        assert(sets.len < op_sets_max);

        if (self.input.layer_rotations[self.rangeIndex(layer)].of(op) == .none) {
            self.put(layer, op, sets);
            return;
        }

        // A norm keeps `x_norm` and writes `x_norm_rotated`. Every other op rotates `out` in
        // place, so its set binds `out` as the source and as the destination.
        const shared = self.rotate_sets.getPtr(out);
        if (shared.* == null) {
            const layout = self.input.op_resources.rotate.?.pipeline.set_layout;
            const src = self.act(out);
            const dst = if (out == .x_norm) self.input.x_norm_rotated.? else src;
            shared.* = self.make(layout, &.{ src, dst, self.input.signs.? });
        }

        var all: [op_sets_max]vk.DescriptorSet = undefined;
        @memcpy(all[0..sets.len], sets);
        all[sets.len] = shared.*.?;
        self.put(layer, op, all[0 .. sets.len + 1]);
    }

    /// Make one set of `layout` over `infos`, and count it. The count pass makes none.
    fn make(
        self: *BindKernels,
        layout: vk.DescriptorSetLayout,
        infos: []const vk.DescriptorBufferInfo,
    ) vk.DescriptorSet {
        assert(layout != .null_handle);
        assert(infos.len >= 1);
        for (infos) |info| {
            assert(info.buffer != .null_handle);
            assert(info.range >= 1);
        }

        self.made.sets += 1;
        self.made.descriptors += @intCast(infos.len);
        const pool = self.pool orelse return .null_handle;
        if (self.failed != null) return .null_handle;

        const ctx = self.input.ctx;
        const layouts = [_]vk.DescriptorSetLayout{layout};
        const info: vk.DescriptorSetAllocateInfo = .{
            .descriptor_pool = pool,
            .descriptor_set_count = 1,
            .p_set_layouts = &layouts,
        };
        var set: vk.DescriptorSet = .null_handle;
        ctx.vkd.allocateDescriptorSets(ctx.device, &info, @ptrCast(&set)) catch |err| {
            self.failed = err;
            return .null_handle;
        };

        assert(set != .null_handle);
        kernels.updateStorageBindings(ctx, set, infos);
        return set;
    }

    /// Key `sets` as the sets of `op` in the binding of `layer`. The count pass keys none.
    fn put(self: *BindKernels, layer: u32, op: LayerOp, sets: []const vk.DescriptorSet) void {
        assert(sets.len >= 1);
        assert(sets.len <= op_sets_max);

        const r = self.rangeIndex(layer);
        if (self.pool == null or self.failed != null) return;

        // Forward makes each op call once in a layer, so the entry is still empty.
        const entry = self.bindings[r].getPtr(op);
        assertSets(entry, 0);
        @memcpy(entry[0..sets.len], sets);
        assertSets(entry, sets.len);
    }

    fn rangeIndex(self: *const BindKernels, layer: u32) u32 {
        assert(layer >= self.input.first_layer);

        const r = layer - self.input.first_layer;
        assert(r < self.input.layers.len);
        return r;
    }

    /// The KV region of a layer that holds KV.
    fn kvIndex(self: *const BindKernels, layer: u32) u32 {
        return self.input.kv_index[self.rangeIndex(layer)].?;
    }

    fn act(self: *const BindKernels, a: Activation) vk.DescriptorBufferInfo {
        assert(self.input.widths.get(a) >= 1);
        return self.input.acts.get(a).?;
    }

    fn vector(self: *const BindKernels, layer: u32, weight: Weight) vk.DescriptorBufferInfo {
        return self.input.layers[self.rangeIndex(layer)].weights.get(weight).?.vector;
    }

    fn matrix(self: *const BindKernels, layer: u32, weight: Weight) *const kernels.Q80Weight {
        return self.input.layers[self.rangeIndex(layer)].weights.get(weight).?.matrix;
    }
};

// -- api --------------------------------------------------------------------

/// Count the sets that `bindLayers` makes over the layers of `input`. The runner sizes its pool
/// with this count.
pub fn countLayerSets(comptime DecoderLayer: type, input: *const BindInput) SetCount {
    var binder: BindKernels = .{
        .card = input.card,
        .input = input,
        .pool = null,
        .bindings = &.{},
    };
    walk(DecoderLayer, &binder);

    assert(binder.failed == null);
    assert(binder.made.sets >= input.layers.len);
    return binder.made;
}

/// Make the sets of every layer of `input` from `pool`, and key them by op in `bindings`. The
/// count of the sets it made equals the count of `countLayerSets`.
pub fn bindLayers(
    comptime DecoderLayer: type,
    input: *const BindInput,
    pool: vk.DescriptorPool,
    bindings: []LayerBinding,
) AllocError!SetCount {
    assert(pool != .null_handle);
    assert(bindings.len == input.layers.len);

    // Check the buffers and the KV index of each layer against the rules of the family.
    const n_trunk = trunkLayers(input);
    for (input.layers[0..n_trunk], input.kv_index[0..n_trunk], 0..) |*buffers, index, r| {
        const layer = input.first_layer + @as(u32, @intCast(r));
        const rule = DecoderLayer.kvIndex(input.card, input.first_layer, layer);
        assert(std.meta.eql(index, rule));
        assertWeights(buffers, DecoderLayer.layerWeights(input.card, layer));
    }

    // The block is a full-attention layer with its own roles, in the KV region after the trunk.
    if (input.layers.len > n_trunk) {
        assert(input.kv_index[n_trunk] != null);
        assertWeights(&input.layers[n_trunk], DecoderLayer.next_token_weights);
    }

    for (bindings) |*binding| {
        binding.* = .initFill(@splat(.null_handle));
    }

    var binder: BindKernels = .{
        .card = input.card,
        .input = input,
        .pool = pool,
        .bindings = bindings,
    };
    walk(DecoderLayer, &binder);
    if (binder.failed) |err| return err;

    return binder.made;
}

// -- helpers ----------------------------------------------------------------

/// Run the forward of each layer of the range through `binder`, then the whole next-token block
/// when the input holds one.
fn walk(comptime DecoderLayer: type, binder: *BindKernels) void {
    const input = binder.input;
    assert(input.layers.len == input.kv_index.len);
    assert(input.layers.len == input.layer_rotations.len);

    const n_trunk = trunkLayers(input);
    for (0..n_trunk) |r| {
        DecoderLayer.forward(BindKernels, binder, input.first_layer + @as(u32, @intCast(r)));
    }

    if (input.layers.len == n_trunk) return;

    if (comptime DecoderLayer.next_token_weights.len > 0) {
        DecoderLayer.forwardNextToken(BindKernels, binder, .full);
    } else {
        unreachable; // A runner holds a block only for a family that runs one.
    }
}

/// The trunk layers of the range. The input holds them alone, or one more entry for the block
/// of a whole-model runner.
fn trunkLayers(input: *const BindInput) usize {
    const n_trunk = input.card.n_layers - input.first_layer;
    assert(input.layers.len == n_trunk or input.layers.len == n_trunk + 1);
    if (input.layers.len > n_trunk) assert(input.first_layer == 0);
    return n_trunk;
}

/// Check that a layer holds the buffers of the weight roles of its family rule, and of no other.
fn assertWeights(buffers: *const LayerBuffers, roles: []const Weight) void {
    var held: usize = 0;
    for (buffers.weights.values) |w| {
        if (w != null) {
            held += 1;
        }
    }

    assert(held == roles.len);
    for (roles) |role| {
        assert(buffers.weights.get(role) != null);
    }
}
