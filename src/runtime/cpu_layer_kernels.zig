//! The layer kernel set of a CPU runner. Each method computes one layer op over all step rows of
//! the value, through the op backend that the build selected.
//!
//! Holds. A value points at what its runner owns and owns nothing: the weights of each layer, the
//! rope factors, the scratch of each activation, the KV slots, the recurrent slabs, the pool, and
//! the step rows. The runner builds one value for each step call. The file reads no runner, so both
//! families build it.
//!
//! Rows. Each op runs over all step rows before the next op starts. A row writes only its own
//! stripe of each scratch buffer, and its attention reads only the KV of its slot up to its
//! position. So the order of the ops across the rows changes no bit of a result.
//!
//! Rotation. A folded weight reads its input in the rotated basis of the file. `project` rotates
//! the input rows once into `rotated` for every folded weight of the call, and an unfolded weight
//! of the same call reads the primal rows. No `scratch` buffer ever holds a rotated row.
//! `unrotateEmbeddings` turns the latent embedding rows of a runner into primal rows. Both run the
//! rotation of the op backend, and `rotateRows` spreads its blocks over the pool.
//!
//! Pool. `project` calls the matmul dispatch once per weight. `gdn`, `attention`, and `swiglu` call
//! their pool function once per step. Every other op takes no pool. A step with draft rows calls
//! the pool function of `gdn` twice.
//!
//! Draft rows. The draft rows of a verify run step `gdn_draft_state` and `gdn_draft_conv`, not the
//! slabs of their slot. `gdn` steps the pending row on the slot slabs, copies those slabs to the
//! draft slabs, and steps the draft rows there, in row order. So each row gets the state of the
//! rows before it, as in one run on one set of slabs. `gdn` keeps the `qkv`, `z`, `alpha`, and
//! `beta` rows of each draft row in `gdn_draft_inputs`, because the step writes `qkv` in place and
//! a later op writes the others. `gdnCommit` steps kept rows again on the slot slabs, with the
//! pool function of `gdn`, so the slot gets the bits of a plain step of each kept row.
//!
//! Layer index. A method takes the model index of the layer. A CPU runner runs a prefix of the
//! model, so the model index is also the index of its tables. The next-token block has the
//! index `n_layers`. Only the block kernels of a runner with drafting on hold a table entry there.

const std = @import("std");
const span = @import("../core/span.zig");
const limits = @import("../core/limits.zig");
const Tensor = @import("../core/tensor.zig").Tensor;
const InputRotation = @import("../core/tensor.zig").InputRotation;
const dtype = @import("../core/dtype.zig");
const loader = @import("../io/gguf/loader.zig");
const naive = @import("../ops/naive.zig");
const hadamard = @import("../ops/hadamard.zig");
const GdnDims = @import("../ops/gdn.zig").Dims;
const KvCache = @import("kv_cache.zig").KvCache;
const parallel = @import("parallel.zig");
const thread_policy = @import("thread_policy.zig");
const Pool = @import("pool.zig").Pool;
const StepRow = @import("step_row.zig").StepRow;
const linear_dispatch = @import("linear_dispatch.zig");
const tensor_lookup = @import("tensor_lookup.zig");
const layer_kernels = @import("layer_kernels.zig");

const Activation = layer_kernels.Activation;
const LayerOp = layer_kernels.LayerOp;
const Projection = layer_kernels.Projection;
const Weight = layer_kernels.Weight;
const assert = std.debug.assert;

const ops = @import("cpu_ops.zig").ops;

// The stack row arrays of `attention` and `gdn` stay at or below 64 KiB, the budget of the stack
// score row in `limits.zig`.
comptime {
    assert(@sizeOf([limits.step_rows_max]parallel.GdnRow) <= 64 * 1024);
    assert(@sizeOf([limits.step_rows_max]parallel.AttentionRow(f32)) <= 64 * 1024);
    assert(@sizeOf([limits.step_rows_max]parallel.AttentionRow(f16)) <= 64 * 1024);
}

// -- types ------------------------------------------------------------------

/// The layer kernel set of a CPU runner over the step rows of one call.
pub const CpuLayerKernels = struct {
    card: *const loader.ModelCard,
    pool: *Pool,
    policy: thread_policy.Policy,
    rows: []const StepRow,
    /// The weights of each layer of the prefix, keyed by role. Null: the layer holds no such role.
    layers: []const std.EnumArray(Weight, ?*const Tensor),
    /// The frequency divisor of each rotated pair in every layer. Null: the plain frequencies.
    rope_factors: ?[]const f32,
    /// `rope_dim_count / 2` entries, one base angle per rotated pair.
    rope_thetas: []const f32,
    /// The KV region of each layer of the prefix. Null: the layer holds no KV.
    kv_index: []const ?u32,
    /// The elements of each activation in one step row. Zero: no buffer.
    widths: *const std.EnumArray(Activation, u32),
    /// The scratch of each activation, one stripe per step row at the width of the activation.
    scratch: std.EnumArray(Activation, []f32),
    /// The rotated input rows of one `project` call. Empty: the card has no rotation.
    rotated: []f32,
    /// The part records of the attention rows of a step, `attn_cpu.partialLen` f32s for each row.
    /// The rows of a step attend at the same time, so each row owns its records.
    attn_parts: []f32,
    kv_slots: []KvCache,
    kv_dtype: dtype.KvDtype,
    /// The recurrent state and the conv ring of each (slot, layer), at `slot * layers.len + layer`.
    gdn_state: []const []f32,
    gdn_conv_state: []const []f32,
    /// The recurrent state and the conv ring of the draft rows, one for each layer. Empty: the
    /// runner takes no draft row.
    gdn_draft_state: []const []f32 = &.{},
    gdn_draft_conv: []const []f32 = &.{},
    /// The kept GDN inputs of the draft rows of each layer, `gdnDraftInputElems` for each row.
    gdn_draft_inputs: []const []f32 = &.{},

    // -- layer ops ----------------------------------------------------------

    /// RMS-norm each row of `x` into `x_norm` with the norm weight `weight`.
    pub fn norm(self: *CpuLayerKernels, layer: u32, op: LayerOp, weight: Weight) void {
        assert(op == .attn_norm or op == .ffn_norm);
        assert(weight == .attn_norm or weight == .ffn_norm);

        const w = self.f32Weight(layer, weight);
        const eps = self.card.rms_norm_eps;
        const sp = span.begin(.ofOps(.initOne(op)));
        defer sp.end();

        for (0..self.rows.len) |i| {
            ops.rmsnorm(self.stripe(.x, i), w, eps, self.stripe(.x_norm, i));
        }
    }

    /// Multiply the rows of `in` by each weight of `outs`, one matmul dispatch per weight.
    pub fn project(
        self: *CpuLayerKernels,
        layer: u32,
        op: LayerOp,
        in: Activation,
        outs: []const Projection,
    ) void {
        assert(outs.len >= 1);
        assert(outs.len <= layer_kernels.projections_max);
        assert(op.class() == .matmul);

        const n = self.rows.len;
        const inputs = self.scratch.get(in)[0 .. n * self.width(in)];
        const rotated = self.rotateInputs(layer, op, inputs, self.width(in), outs);
        for (outs) |p| {
            const w = self.tensor(layer, p.weight);
            assert(w.shape[0] == self.width(in));
            assert(w.shape[1] == self.width(p.out));

            const sp = span.begin(.ofOps(.initOne(op)));
            defer sp.end();

            const x = if (w.input_rotation == .none) inputs else rotated;
            const out = self.scratch.get(p.out);
            linear_dispatch.linearBatchDispatch(self.pool, self.policy, x, w.*, out, n);
        }
    }

    /// Split `q_gate` of each row into q and the attention gate, then RMS-norm each head of q and
    /// of k in place.
    pub fn qkNorm(self: *CpuLayerKernels, layer: u32) void {
        // Read the norm weights and the head shape.
        const c = self.card;
        const hd = c.head_dim;
        const q_norm = self.f32Weight(layer, .attn_q_norm);
        const k_norm = self.f32Weight(layer, .attn_k_norm);
        const eps = c.rms_norm_eps;
        assert(self.width(.q_gate) == 2 * self.width(.q));
        assert(self.width(.q) == c.n_heads * hd);
        assert(self.width(.k) == c.n_kv_heads * hd);

        const sp = span.begin(.ofOps(.initOne(.qk_norm)));
        defer sp.end();

        for (0..self.rows.len) |i| {
            // Each head of `q_gate` holds its query, then its gate, `head_dim` elements each.
            const q = self.stripe(.q, i);
            const gate_row = self.stripe(.gate, i);
            const qg = self.stripe(.q_gate, i);
            var h: u32 = 0;
            while (h < c.n_heads) : (h += 1) {
                @memcpy(q[h * hd ..][0..hd], qg[h * 2 * hd ..][0..hd]);
                @memcpy(gate_row[h * hd ..][0..hd], qg[h * 2 * hd + hd ..][0..hd]);
            }

            // Norm each head of q and of k over `head_dim`.
            h = 0;
            while (h < c.n_heads) : (h += 1) {
                const qh = q[h * hd ..][0..hd];
                ops.rmsnorm(qh, q_norm, eps, qh);
            }

            const k = self.stripe(.k, i);
            h = 0;
            while (h < c.n_kv_heads) : (h += 1) {
                const kh = k[h * hd ..][0..hd];
                ops.rmsnorm(kh, k_norm, eps, kh);
            }
        }
    }

    /// Rotate the first `rope_dim` elements of each head of q and k at the position of the row.
    pub fn rope(self: *CpuLayerKernels, layer: u32, style: naive.RopeStyle) void {
        assert(layer < self.layers.len);

        const c = self.card;
        const hd = c.head_dim;
        const sp = span.begin(.ofOps(.initOne(.rope)));
        defer sp.end();

        assert(self.rope_thetas.len * 2 == c.rope_dim_count);

        const table: naive.RopeTable = .{
            .thetas = self.rope_thetas,
            .factors = self.rope_factors,
        };
        for (self.rows, 0..) |r, i| {
            ops.ropeHeads(self.stripe(.q, i), self.stripe(.k, i), hd, r.pos, table, style);
        }
    }

    /// Store k and v of each row at the slot and the position of the row. The narrowing to the KV
    /// dtype happens here, at the one conversion boundary.
    pub fn kvCommit(self: *CpuLayerKernels, layer: u32) void {
        const index = self.kvIndex(layer);
        const kvd = self.width(.k);
        assert(self.width(.v) == kvd);

        const sp = span.begin(.ofOps(.initOne(.kv_commit)));
        defer sp.end();

        for (self.rows, 0..) |r, i| {
            const kv = &self.kv_slots[r.slot];
            const k_src = self.stripe(.k, i);
            const v_src = self.stripe(.v, i);
            switch (self.kv_dtype) {
                .f32 => {
                    @memcpy(kv.kDst(index, r.pos), k_src);
                    @memcpy(kv.vDst(index, r.pos), v_src);
                },
                .f16 => {
                    const k_dst = kv.kDstAs(f16, index, r.pos);
                    const v_dst = kv.vDstAs(f16, index, r.pos);
                    for (0..kvd) |e| {
                        k_dst[e] = @floatCast(k_src[e]);
                        v_dst[e] = @floatCast(v_src[e]);
                    }
                },
            }
        }
    }

    /// Attend q of each row over the positions `0..=pos` of its slot, into `attn_out`.
    pub fn attention(self: *CpuLayerKernels, layer: u32) void {
        const index = self.kvIndex(layer);

        // Attend every row of the step in one fork on the pool, at the KV dtype.
        const sp = span.begin(.ofOps(.initOne(.attention)));
        defer sp.end();

        switch (self.kv_dtype) {
            .f32 => self.attentionRows(f32, index),
            .f16 => self.attentionRows(f16, index),
        }
    }

    /// Multiply `attn_out` of each row by the sigmoid of its attention gate, in place.
    pub fn gate(self: *CpuLayerKernels, layer: u32) void {
        assert(layer < self.layers.len);
        assert(self.width(.gate) == self.width(.attn_out));

        const sp = span.begin(.ofOps(.initOne(.attn_gate)));
        defer sp.end();

        for (0..self.rows.len) |i| {
            ops.sigmoidGate(self.stripe(.gate, i), self.stripe(.attn_out, i));
        }
    }

    /// Add `src` of each row to `x` of the row, in place.
    pub fn residual(self: *CpuLayerKernels, layer: u32, op: LayerOp, src: Activation) void {
        assert(layer < self.layers.len);
        assert(op == .mixer_residual or op == .ffn_residual);
        assert(self.width(src) == self.width(.x));

        const sp = span.begin(.ofOps(.initOne(op)));
        defer sp.end();

        for (0..self.rows.len) |i| {
            ops.residualAdd(self.stripe(src, i), self.stripe(.x, i));
        }
    }

    /// Write `silu(ffn_gate) * ffn_up` of each row into `ffn_gate`.
    pub fn swiglu(self: *CpuLayerKernels, layer: u32) void {
        assert(layer < self.layers.len);
        assert(self.width(.ffn_up) == self.width(.ffn_gate));

        const sp = span.begin(.ofOps(.initOne(.swiglu)));
        defer sp.end();

        // The stripes are contiguous, so one flat range covers every row.
        const n = self.rows.len * self.width(.ffn_gate);
        const gate_all = self.scratch.get(.ffn_gate)[0..n];
        const up_all = self.scratch.get(.ffn_up)[0..n];
        parallel.swiglu(ops, self.pool, self.policy, gate_all, up_all, gate_all);
    }

    /// Run the conv, the delta rule, and the gated norm of each row into `mix_o`, against the
    /// recurrent state of the slot of the row, or the draft state for a draft row. Row order is
    /// time order for the rows of one slot.
    pub fn gdn(self: *CpuLayerKernels, layer: u32) void {
        // Read the shape of a recurrent layer, which holds no KV.
        assert(self.kv_index[layer] == null);
        const d = self.gdnDims();
        assert(self.width(.qkv) == d.convDim());
        assert(self.width(.z) == d.valueDim());
        assert(self.width(.alpha) == d.n_v_heads);
        assert(self.width(.mix_o) == d.valueDim());
        const weights = self.gdnWeights(layer);

        const sp = span.begin(.ofOps(.initOne(.gdn)));
        defer sp.end();

        // Split the rows by the slabs that they step. Each list keeps the step order.
        assert(self.rows.len <= limits.step_rows_max);

        var slot_buf: [limits.step_rows_max]parallel.GdnRow = undefined;
        var draft_buf: [limits.max_draft_rows]parallel.GdnRow = undefined;
        var n_slot: usize = 0;
        var n_draft: usize = 0;
        var run_slab: usize = 0;
        for (self.rows, 0..) |r, i| {
            const slab = @as(usize, r.slot) * self.layers.len + layer;
            if (r.draft) {
                assert(n_draft < self.draftRowsMax(layer));
                // The draft rows of a step follow one pending row, so they share its slot.
                if (n_draft > 0) assert(slab == run_slab);

                run_slab = slab;
                self.keepDraftInputs(layer, n_draft, i);
                const state = self.gdn_draft_state[layer];
                draft_buf[n_draft] = self.gdnRow(i, state, self.gdn_draft_conv[layer]);
                n_draft += 1;
            } else {
                const state = self.gdn_state[slab];
                slot_buf[n_slot] = self.gdnRow(i, state, self.gdn_conv_state[slab]);
                n_slot += 1;
            }
        }

        // Step every row with no draft in one fork on the pool, each against the slabs of its slot.
        assert(n_slot + n_draft == self.rows.len);
        parallel.gdnRows(ops, self.pool, self.policy, d, slot_buf[0..n_slot], weights);
        if (n_draft == 0) return;

        // The pending row of the draft rows is stepped, so the draft slabs start from its state.
        @memcpy(self.gdn_draft_state[layer], self.gdn_state[run_slab]);
        @memcpy(self.gdn_draft_conv[layer], self.gdn_conv_state[run_slab]);
        parallel.gdnRows(ops, self.pool, self.policy, d, draft_buf[0..n_draft], weights);
    }

    /// Move the slabs of a slot in `layer` by the rows of this value: the first draft rows of the
    /// last verify run of that slot, which held `drafts` draft rows. It steps their kept inputs
    /// again, on the slot slabs. A commit of all rows swaps the slabs in the runner instead.
    pub fn gdnCommit(self: *CpuLayerKernels, layer: u32, drafts: u32) void {
        assert(self.kv_index[layer] == null);
        assert(self.rows.len >= 1);
        assert(self.rows.len < drafts);
        assert(drafts <= self.draftRowsMax(layer));
        for (self.rows) |r| {
            assert(r.draft);
            assert(r.slot == self.rows[0].slot);
        }

        const sp = span.begin(.ofOps(.initOne(.gdn)));
        defer sp.end();

        const slab = @as(usize, self.rows[0].slot) * self.layers.len + layer;
        const state = self.gdn_state[slab];
        const conv_state = self.gdn_conv_state[slab];

        // No reader takes the readout of a row that steps again, so it lands in the row scratch.
        var rows_buf: [limits.max_draft_rows]parallel.GdnRow = undefined;
        const rows = rows_buf[0..self.rows.len];
        for (rows, 0..) |*dst, j| {
            const kept = self.draftInputs(layer, j);
            dst.* = .{
                .qkv = kept.qkv,
                .z = kept.z,
                .a = kept.a,
                .b = kept.b,
                .state = state,
                .conv_state = conv_state,
                .o_out = self.stripe(.mix_o, j),
            };
        }

        parallel.gdnRows(ops, self.pool, self.policy, self.gdnDims(), rows, self.gdnWeights(layer));
    }

    /// RMS-norm the embedding row in `x` and the hidden row in `mix_out` of each row of a
    /// next-token block into the two halves of `pair`.
    pub fn pair(self: *CpuLayerKernels, layer: u32) void {
        assert(layer == self.card.n_layers);
        const d = self.width(.x);
        assert(self.width(.mix_out) == d);
        assert(self.width(.pair) == 2 * d);

        const enorm = self.f32Weight(layer, .nextn_enorm);
        const hnorm = self.f32Weight(layer, .nextn_hnorm);
        const eps = self.card.rms_norm_eps;
        const sp = span.begin(.ofOps(.initOne(.nextn_pair)));
        defer sp.end();

        for (0..self.rows.len) |i| {
            const out = self.stripe(.pair, i);
            ops.rmsnorm(self.stripe(.x, i), enorm, eps, out[0..d]);
            ops.rmsnorm(self.stripe(.mix_out, i), hnorm, eps, out[d..]);
        }
    }

    // -- inner steps --------------------------------------------------------

    /// The input rows of a `project` call in the rotated basis, or an empty slice when no weight
    /// of the call is folded. The folded weights of one call share one rotation.
    fn rotateInputs(
        self: *CpuLayerKernels,
        layer: u32,
        op: LayerOp,
        inputs: []const f32,
        in_width: usize,
        outs: []const Projection,
    ) []const f32 {
        var mark: InputRotation = .none;
        for (outs) |p| {
            const r = self.tensor(layer, p.weight).input_rotation;
            if (r == .none) continue;
            if (mark != .none) assert(mark == r);

            mark = r;
        }

        if (mark == .none) return &.{};

        const sp = span.begin(.ofOps(.initOne(op)));
        defer sp.end();

        const rot = self.card.hadamard_rotation.?;
        return rotateRows(self.pool, self.policy, rot, mark, inputs, in_width, self.rotated);
    }

    /// Attend every row at the KV element type `E`, in one call of `parallel.attentionRowsTyped`.
    /// `kvCommit` of the layer stored the K and V of every row before this call.
    fn attentionRows(self: *CpuLayerKernels, comptime E: type, index: u32) void {
        const c = self.card;
        assert(self.rows.len <= limits.step_rows_max);

        var rows_buf: [limits.step_rows_max]parallel.AttentionRow(E) = undefined;
        const rows = rows_buf[0..self.rows.len];
        for (self.rows, rows, 0..) |r, *dst, i| {
            const kv = &self.kv_slots[r.slot];
            dst.* = .{
                .q = self.stripe(.q, i),
                .k_cache = kv.kSliceAs(E, index, r.pos),
                .v_cache = kv.vSliceAs(E, index, r.pos),
                .t_len = r.pos + 1,
                .out = self.stripe(.attn_out, i),
            };
        }

        parallel.attentionRowsTyped(
            E,
            ops,
            self.pool,
            self.policy,
            rows,
            c.n_heads,
            c.head_dim,
            c.n_kv_heads,
            self.attn_parts,
        );
    }

    /// The tensor of `weight` in the model layer `layer`. The tables bound the index, because the
    /// block kernels hold the next-token block at `layers.len - 1`.
    fn tensor(self: *const CpuLayerKernels, layer: u32, weight: Weight) *const Tensor {
        assert(layer < self.layers.len);

        return self.layers[layer].get(weight).?;
    }

    fn f32Weight(self: *const CpuLayerKernels, layer: u32, weight: Weight) []const f32 {
        return tensor_lookup.fp32View(self.tensor(layer, weight).*);
    }

    /// The KV region of a full-attention layer.
    fn kvIndex(self: *const CpuLayerKernels, layer: u32) u32 {
        assert(layer < self.kv_index.len);
        assert(self.kv_slots.len >= 1);

        const index = self.kv_index[layer].?;
        assert(index < self.kv_slots[0].n_layers);
        return index;
    }

    fn width(self: *const CpuLayerKernels, act: Activation) usize {
        const w = self.widths.get(act);
        assert(w >= 1);
        return w;
    }

    /// The stripe of step row `i` in the scratch of `act`.
    fn stripe(self: *const CpuLayerKernels, act: Activation, i: usize) []f32 {
        assert(i < self.rows.len);

        const w = self.width(act);
        return self.scratch.get(act)[i * w ..][0..w];
    }

    /// The GDN shape of the model card, as the runner derives it at init.
    fn gdnDims(self: *const CpuLayerKernels) GdnDims {
        const g = self.card.gdn.?;
        return .{
            .n_k_heads = g.group_count,
            .n_v_heads = g.time_step_rank,
            .head_dim = g.state_size,
            .conv_kernel = g.conv_kernel,
        };
    }

    /// The f32 weights of the GDN layer `layer` and the epsilon of its gated norm.
    fn gdnWeights(self: *const CpuLayerKernels, layer: u32) parallel.GdnWeights {
        return .{
            .conv_w = self.f32Weight(layer, .ssm_conv1d),
            .ssm_a = self.f32Weight(layer, .ssm_a),
            .dt_bias = self.f32Weight(layer, .ssm_dt),
            .ssm_norm = self.f32Weight(layer, .ssm_norm),
            .rms_eps = self.card.rms_norm_eps,
        };
    }

    /// The GDN inputs and the readout of step row `i`, against the slabs `state` and `conv_state`.
    fn gdnRow(
        self: *const CpuLayerKernels,
        i: usize,
        state: []f32,
        conv_state: []f32,
    ) parallel.GdnRow {
        return .{
            .qkv = self.stripe(.qkv, i),
            .z = self.stripe(.z, i),
            .a = self.stripe(.alpha, i),
            .b = self.stripe(.beta, i),
            .state = state,
            .conv_state = conv_state,
            .o_out = self.stripe(.mix_o, i),
        };
    }

    /// The draft rows that the draft state of `layer` holds. Zero: the runner takes no draft row.
    fn draftRowsMax(self: *const CpuLayerKernels, layer: u32) usize {
        if (self.gdn_draft_inputs.len == 0) return 0;

        assert(self.gdn_draft_inputs.len == self.layers.len);
        assert(self.gdn_draft_state.len == self.layers.len);
        assert(self.gdn_draft_conv.len == self.layers.len);
        return self.gdn_draft_inputs[layer].len / gdnDraftInputElems(self.widths);
    }

    /// The kept GDN inputs of draft row `j` of `layer`: the `qkv`, `z`, `alpha`, and `beta` rows,
    /// in that order.
    fn draftInputs(self: *const CpuLayerKernels, layer: u32, j: usize) DraftInputs {
        assert(j < self.draftRowsMax(layer));
        assert(self.width(.beta) == self.width(.alpha));

        const n_qkv = self.width(.qkv);
        const n_z = self.width(.z);
        const n_gate = self.width(.alpha);
        const elems = gdnDraftInputElems(self.widths);
        const kept = self.gdn_draft_inputs[layer][j * elems ..][0..elems];
        assert(n_qkv + n_z + 2 * n_gate == kept.len);
        return .{
            .qkv = kept[0..n_qkv],
            .z = kept[n_qkv..][0..n_z],
            .a = kept[n_qkv + n_z ..][0..n_gate],
            .b = kept[n_qkv + n_z + n_gate ..][0..n_gate],
        };
    }

    /// Keep the GDN inputs of step row `i` as draft row `j` of `layer`, before `gdn` steps the row.
    fn keepDraftInputs(self: *const CpuLayerKernels, layer: u32, j: usize, i: usize) void {
        const kept = self.draftInputs(layer, j);
        @memcpy(kept.qkv, self.stripe(.qkv, i));
        @memcpy(kept.z, self.stripe(.z, i));
        @memcpy(kept.a, self.stripe(.alpha, i));
        @memcpy(kept.b, self.stripe(.beta, i));
    }
};

/// The kept GDN inputs of one draft row of one layer, as views into `gdn_draft_inputs`.
const DraftInputs = struct {
    qkv: []f32,
    z: []f32,
    a: []f32,
    b: []f32,
};

// -- api --------------------------------------------------------------------

/// Rotate each row of `inputs`, `width` elements each, into `scratch`, and return the rotated
/// rows. The loader proved a sign vector of `width` for every marked weight.
pub fn rotateRows(
    pool: *Pool,
    policy: thread_policy.Policy,
    rot: loader.HadamardRotation,
    mark: InputRotation,
    inputs: []const f32,
    width: usize,
    scratch: []f32,
) []const f32 {
    assert(mark != .none);
    assert(width >= 1);
    assert(inputs.len % width == 0);
    assert(scratch.len >= inputs.len);

    const signs = rot.signs(width).?;
    const regroup: ?hadamard.HeadRegroup = switch (mark) {
        .none => unreachable,
        .hadamard => null,
        .hadamard_after_head_regroup => .{
            .head_dim = rot.head_regroup.?.head_dim,
            .key_heads = rot.head_regroup.?.key_heads,
            .repeat = rot.head_regroup.?.repeat,
        },
    };
    const out = scratch[0..inputs.len];
    parallel.rotateInputBatch(ops, pool, policy, inputs, out, signs, rot.block, regroup);
    return out;
}

/// The f32 elements of the kept GDN inputs of one draft row of one layer: the `qkv`, `z`, `alpha`,
/// and `beta` rows. Zero for a family with no GDN layer.
pub fn gdnDraftInputElems(widths: *const std.EnumArray(Activation, u32)) u32 {
    return widths.get(.qkv) + widths.get(.z) + widths.get(.alpha) + widths.get(.beta);
}

/// Turn each latent embedding row of `x`, `width` elements each, into the primal basis, in place.
/// A card without a rotation holds primal rows.
pub fn unrotateEmbeddings(card: *const loader.ModelCard, x: []f32, width: usize) void {
    assert(width >= 1);
    assert(x.len % width == 0);

    const rot = card.hadamard_rotation orelse return;
    const signs = rot.signs(width).?;
    var i: usize = 0;
    while (i < x.len) : (i += width) {
        ops.hadamardUnrotateEmbedding(x[i..][0..width], signs, rot.block);
    }
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const test_fakes = @import("testing/test_fakes.zig");

/// The shape of the `project` test: two step rows, an input of two blocks of 16, and a GDN value
/// vector of 4 key heads tiled 2 times, each head 4 wide.
const test_rows = 2;
const test_in = 32;
const test_block = 16;
const test_out = 8;
const test_regroup: loader.HeadRegroup = .{ .head_dim = 4, .key_heads = 2, .repeat = 4 };

/// The f32 weight of `out` outputs over `in` inputs in `values`, one output after the other.
fn testWeight(values: []const f32, in: u32, out: u32) Tensor {
    assert(values.len == @as(usize, in) * out);

    return .{
        .dtype = .f32,
        .n_dims = 2,
        .shape = .{ in, out, 1, 1 },
        .byte_stride = .{ in * @sizeOf(f32), 0, 0, 0 },
        .data = std.mem.sliceAsBytes(values),
    };
}

/// Fold the primal weight `w` into `W * D * H`, densely in f64, with
/// `H[r][c] = (-1)^popcount(r & c) / sqrt(block)` on each block.
fn foldDense(w: []const f32, signs: []const i32, in: usize, folded: []f32) void {
    const inv_sqrt: f64 = 1.0 / @sqrt(@as(f64, test_block));
    for (0..w.len / in) |j| {
        const output = w[j * in ..][0..in];
        for (0..in) |c| {
            const base = c - c % test_block;
            var acc: f64 = 0;
            for (base..base + test_block) |k| {
                const odd = @popCount((k - base) & (c - base)) % 2 == 1;
                const h: f64 = if (odd) -inv_sqrt else inv_sqrt;
                acc += @as(f64, output[k]) * @as(f64, @floatFromInt(signs[k])) * h;
            }

            folded[j * in + c] = @floatCast(acc);
        }
    }
}

/// Each output of `got` equals the f64 product of the primal `w` and the input row of `x`. The dot
/// adds `in u |w| |x|` of error, the fold and the rotation `(log2(block) + 4) u |w| |x|` each. The
/// bound doubles the sum for the second-order terms.
fn expectDense(w: []const f32, x: []const f32, in: usize, got: []const f32) !void {
    const u: f64 = std.math.pow(f64, 2, -24);
    const terms: f64 = 2 * (std.math.log2(test_block) + 4);
    const out = w.len / in;
    for (0..x.len / in) |i| {
        const xi = x[i * in ..][0..in];
        for (0..out) |j| {
            const wj = w[j * in ..][0..in];
            var want: f64 = 0;
            var w_sq: f64 = 0;
            var x_sq: f64 = 0;
            for (wj, xi) |a, b| {
                want += @as(f64, a) * b;
                w_sq += @as(f64, a) * a;
                x_sq += @as(f64, b) * b;
            }

            const bound = 2 * (@as(f64, @floatFromInt(in)) + terms) * u * @sqrt(w_sq * x_sq);
            try testing.expect(@abs(got[i * out + j] - want) <= bound);
        }
    }
}

test "project: a folded weight on the rotated input equals the primal weight on the primal input" {
    var prng = std.Random.DefaultPrng.init(0x407A_7E);
    const r = prng.random();
    var signs: [test_in]i32 = undefined;
    for (&signs) |*s| {
        s.* = if (r.boolean()) 1 else -1;
    }

    var card = test_fakes.testCard(.qwen35);
    card.hadamard_rotation = .{
        .block = test_block,
        .sign_widths = &.{test_in},
        .sign_values = &signs,
        .weight_names = &.{},
        .head_regroup = test_regroup,
    };

    // The primal weights: `ssm_z` and `ssm_out` fold, and `ssm_alpha` stays primal.
    var w_z: [test_out * test_in]f32 = undefined;
    var w_alpha: [4 * test_in]f32 = undefined;
    var w_out: [test_out * test_in]f32 = undefined;
    for ([_][]f32{ &w_z, &w_alpha, &w_out }) |w| {
        for (w) |*v| {
            v.* = r.float(f32) * 2 - 1;
        }
    }

    var f_z: [w_z.len]f32 = undefined;
    var f_out: [w_out.len]f32 = undefined;
    foldDense(&w_z, &signs, test_in, &f_z);
    foldDense(&w_out, &signs, test_in, &f_out);
    var t_z = testWeight(&f_z, test_in, test_out);
    t_z.input_rotation = .hadamard;
    const t_alpha = testWeight(&w_alpha, test_in, 4);
    var t_out = testWeight(&f_out, test_in, test_out);
    t_out.input_rotation = .hadamard_after_head_regroup;
    var layer: std.EnumArray(Weight, ?*const Tensor) = .initFill(null);
    layer.set(.ssm_z, &t_z);
    layer.set(.ssm_alpha, &t_alpha);
    layer.set(.ssm_out, &t_out);

    // The scratch of two rows.
    var widths: std.EnumArray(Activation, u32) = .initFill(0);
    widths.set(.x_norm, test_in);
    widths.set(.mix_o, test_in);
    widths.set(.z, test_out);
    widths.set(.alpha, 4);
    widths.set(.mix_out, test_out);
    var x_norm: [test_rows * test_in]f32 = undefined;
    var mix_o: [test_rows * test_in]f32 = undefined;
    var z: [test_rows * test_out]f32 = undefined;
    var alpha: [test_rows * 4]f32 = undefined;
    var mix_out: [test_rows * test_out]f32 = undefined;
    var rotated: [test_rows * test_in]f32 = undefined;
    for ([_][]f32{ &x_norm, &mix_o }) |x| {
        for (x) |*v| {
            v.* = r.float(f32) * 2 - 1;
        }
    }

    var scratch: std.EnumArray(Activation, []f32) = .initFill(&.{});
    scratch.set(.x_norm, &x_norm);
    scratch.set(.mix_o, &mix_o);
    scratch.set(.z, &z);
    scratch.set(.alpha, &alpha);
    scratch.set(.mix_out, &mix_out);

    var pool: Pool = undefined;
    try pool.init(testing.io, 1, 0);
    defer pool.deinit();

    const rows = [_]StepRow{
        .{ .slot = 0, .token = 0, .pos = 0, .want_logits = false },
        .{ .slot = 0, .token = 0, .pos = 1, .want_logits = false },
    };
    var kernels: CpuLayerKernels = .{
        .card = &card,
        .pool = &pool,
        .policy = .{ .n_threads = 1 },
        .rows = &rows,
        .layers = &.{layer},
        .rope_factors = null,
        .rope_thetas = &.{},
        .kv_index = &.{null},
        .widths = &widths,
        .scratch = scratch,
        .rotated = &rotated,
        .attn_parts = &.{},
        .kv_slots = &.{},
        .kv_dtype = .f32,
        .gdn_state = &.{},
        .gdn_conv_state = &.{},
    };
    const x_primal = x_norm;
    kernels.project(0, .gdn_proj, .x_norm, &.{
        .{ .weight = .ssm_z, .out = .z },
        .{ .weight = .ssm_alpha, .out = .alpha },
    });
    try testing.expectEqualSlices(f32, &x_primal, &x_norm);
    try expectDense(&w_z, &x_norm, test_in, &z);
    try expectDense(&w_alpha, &x_norm, test_in, &alpha);

    // The folded `ssm_out` reads the grouped head order, so the primal product takes the regroup.
    kernels.project(0, .gdn_out, .mix_o, &.{.{ .weight = .ssm_out, .out = .mix_out }});
    var grouped: [test_rows * test_in]f32 = undefined;
    for (0..test_rows) |i| {
        const hd: usize = test_regroup.head_dim;
        const nk: usize = test_regroup.key_heads;
        const rep: usize = test_regroup.repeat;
        for (0..hd) |d| {
            for (0..nk) |k| {
                for (0..rep) |q| {
                    const tiled = mix_o[i * test_in ..][d + hd * (k + nk * q)];
                    grouped[i * test_in ..][d + hd * (rep * k + q)] = tiled;
                }
            }
        }
    }

    try expectDense(&w_out, &grouped, test_in, &mix_out);
}
