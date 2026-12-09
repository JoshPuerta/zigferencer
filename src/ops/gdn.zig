//! Gated DeltaNet (GDN) linear-attention CPU reference: the per-token recurrent step of one
//! Qwen3.5, Qwen3-Next, or Qwen4 GDN layer. It is a datapath over state that the runner owns (the
//! recurrent state `S` and the conv ring buffer). A fixed d x d state per head replaces the KV
//! cache, so the cost is O(1) in sequence length. This scalar form specifies the GPU kernel.
//!
//! Layer schedule. With full_attention_interval = 4, layer i is full softmax attention when
//! (i+1) % 4 == 0, and GDN otherwise. On the 2B model 18 of the 24 layers are GDN.
//!
//! Recurrence. The math comes from the recurrent path of HF `Qwen3NextGatedDeltaNet`. The tensor
//! names are the GGUF ones. Per token and per head h the state is S[i,j], with i over the key
//! dim and j over the value dim, and key_dim == value_dim == head_dim = 128:
//!
//!   1. project (caller): qkv = attn_qkv.x_n  (q|k|v, each n_heads*head_dim)
//!      z = attn_gate.x_n
//!      a = ssm_alpha.x_n
//!      b = ssm_beta.x_n  (a,b: [n_heads])
//!   2. causal depthwise conv1d (kernel K=4) over the 3*inner qkv channels,
//!      then SiLU. Decode keeps the last K-1 inputs per channel (conv_state).
//!   3. split q,k,v. Then L2-normalize q and k per head (eps 1e-6).
//!   4. decay  g = ssm_a[h] * softplus(a[h] + dt_bias[h])   (GGUF ssm_a is
//!      already -exp(A_log), so multiply directly and do NOT re-exponentiate)
//!      beta   beta = sigmoid(b[h])
//!   5. gated delta rule, decay-then-read:
//!        S        *= exp(g)                          (scalar decay)
//!        kv_mem[j] = sum_i S[i,j] * k[i]             (read memory with key)
//!        delta[j]  = (v[j] - kv_mem[j]) * beta       (delta-rule correction)
//!        S[i,j]   += k[i] * delta[j]                  (rank-1 write)
//!        o[j]      = sum_i S[i,j] * q[i]             (read memory with query)
//!   6. gated RMSNorm (per head over value dim, weight ssm_norm[head_dim]),
//!      then x act(z) POST-norm, with act = `Dims.output_gate`:
//!        o[j] = o[j]*rsqrt(mean_j(o^2)+eps)*ssm_norm[j]*act(z[j])
//!   7. project (caller): out = ssm_out.o  -> hidden
//!
//! Output gate. Qwen3.5 and Qwen3-Next take `act = silu`, the default. Qwen4 takes
//! `act = sigmoid`. The gate touches only the readout, so the state of a step does not depend
//! on it. The four products of step 6 keep one order for both gates.
//!
//! Fused tensors. Qwen4 stores q|k|v and z as one matrix `attn_qkv_gate`, and b and a as one
//! matrix `ssm_beta_alpha`. `splitQkvGate` and `splitBetaAlpha` cut the outputs of the two
//! linears into the slices of step 1. So the step reads the same inputs for each family.
//!
//! Layout. The GGUF `attn_qkv` rows give qkv as `[q(inner) | k(inner) | v(inner)]`, split at
//! offsets key_dim and 2*key_dim. Each block `[head_dim, n_heads]` is contiguous. The readout `o`
//! and the gate `z` are contiguous per head. The conv weight `w(tap,chan)` sits at
//! `conv_w[chan*K + tap]`, with tap 0 the oldest. The entry conv_state[t*conv_dim + c] holds the
//! input t steps in the past, with t=0 the oldest. The full-attention q and gate use a per-head
//! interleaved layout, and the runner handles that one.
//!
//! Head mapping. When n_v_heads > n_k_heads, each VALUE head carries its own d x d state. The
//! GGUF file stores the value heads in the tiled order. So value head j uses key head j mod n_k,
//! not the contiguous j / v_per_k. The 2B is the n_v == n_k case. File head j holds head
//! `(j mod n_k) * v_per_k + j / n_k` of the model definition, which reads key head
//! `j mod n_k` there too (`referenceValueHead`). The v and z outputs, the a and b outputs, `ssm_a`,
//! `ssm_dt.bias`, the v channels of the conv, and the inputs of `ssm_out` take this order.
//!
//! Scale. The model scales q by 1/sqrt(head_dim) before the recurrence. `stepPrologue` and
//! `stepKeyHead` apply it once per key head, so the scale lands exactly once even when
//! v_per_k > 1. The scale feeds only the readout. Dropping it inflates the output about 1.5x,
//! because eps breaks the scale invariance of the gated RMSNorm when the state is small.
//!
//! Chunked form. `chunkScan` matches `recurStep` run over the T tokens in sequence, but the form
//! is matrix ops plus one T x T strictly-lower-triangular solve. The serial t-loop collapses into
//! the solve, and the rest is parallel matmuls. State S[i,j] has i over the key dim and j over
//! the value dim. The per-token scalar decay d_t is in (0,1], and beta_t is in (0,1). S_in is the
//! incoming state:
//!
//!   P[r] = prod_{u=0..r} d_u                       (cumulative decay, <= 1)
//!   delta_r = beta_r (v_r - P[r]*Sin^T k_r) - sum_{s<r} beta_r (P[r]/P[s])(k_s.k_r) delta_s
//!   o_r  = P[r]*Sin^T q_r + sum_{s<=r} (P[r]/P[s])(k_s.q_r) delta_s
//!   S_out = P[T-1]*S_in + sum_s (P[T-1]/P[s]) k_s (x) delta_s
//!
//! Every decay factor is a product of d_u values in (0,1], so every ratio stays at or below 1.
//! The scan is therefore stable across a full 128-token chunk, with no 1/A blow-up. A
//! sub-chunked GPU port is a free choice under bounded shared memory, not a numerical need.
//!
//! Arithmetic. `Kernels(Math)` holds the control flow of one step: the head mapping, the q scale,
//! and the order of the conv, the norms, the recurrence, and the gated norm. `Math` holds the
//! arithmetic of those four parts. `reference` takes the scalar helpers of this file, and
//! `step`, `stepPrologue`, `stepHeads`, and `stepKeyHead` are its members. `gdn_simd.zig` gives
//! the lane arithmetic of the SIMD backends. The sigmoid gate is an optional member of `Math`,
//! `gatedRmsNormSigmoidInplace`. A step with the sigmoid gate over a `Math` without it panics.
//!
//! Comptime. `Kernels` takes its arithmetic at compile time, so each arithmetic gets its own copy
//! of the control flow and no call goes through a pointer. `recurPanel` takes its panel width at
//! comptime, so the wide and narrow panels share one body.

const std = @import("std");
const limits = @import("../core/limits.zig");

const gdn = @This();

// -- constants --------------------------------------------------------------

/// Largest per-head state dimension that the stack scratch accepts. The loader refuses a larger
/// state size.
const max_head_dim: usize = limits.gdn_head_dim;

/// The panel vector width of `recurStep`. One panel vector is one AVX2 register.
const lanes = 8;
const Vec = @Vector(lanes, f32);

// -- types ------------------------------------------------------------------

/// The activation of the gate in the gated RMSNorm of step 6.
pub const OutputGate = enum {
    /// Qwen3.5 and Qwen3-Next.
    silu,
    /// Qwen4.
    sigmoid,
};

pub const Dims = struct {
    /// GDN key/query heads (= ssm.group_count: 16 on both 2B and 9B).
    n_k_heads: usize,
    /// GDN value heads (= ssm.time_step_rank: 16 on the 2B, 32 on the 9B).
    n_v_heads: usize,
    /// Per-head state dim d (= ssm.state_size, 128). Key and value head dims are equal.
    head_dim: usize,
    /// Causal conv kernel width (= ssm.conv_kernel, 4).
    conv_kernel: usize,
    /// The gate activation of the gated RMSNorm. The model family fixes it, no file key.
    output_gate: OutputGate = .silu,

    /// q and k width: n_k_heads x d (= ssm.group_count x state_size).
    pub fn keyDim(self: Dims) usize {
        return self.n_k_heads * self.head_dim;
    }

    /// v / z / readout width: n_v_heads x d (= ssm.inner_size).
    pub fn valueDim(self: Dims) usize {
        return self.n_v_heads * self.head_dim;
    }

    /// Conv channels: [q(key_dim) | k(key_dim) | v(value_dim)].
    pub fn convDim(self: Dims) usize {
        return 2 * self.keyDim() + self.valueDim();
    }

    /// Recurrent state: one dxd matrix per VALUE head.
    pub fn stateLen(self: Dims) usize {
        return self.n_v_heads * self.head_dim * self.head_dim;
    }

    /// Floats of conv ring buffer: (K-1) x convDim.
    pub fn convStateLen(self: Dims) usize {
        return (self.conv_kernel - 1) * self.convDim();
    }
};

/// The q|k|v channels and the gate z of one `attn_qkv_gate` output, in step 1 order.
pub const QkvGate = struct {
    qkv: []f32,
    z: []f32,
};

/// The beta and the decay projections of one `ssm_beta_alpha` output.
pub const BetaAlpha = struct {
    b: []const f32,
    a: []const f32,
};

/// The inputs and outputs of the value-head loop of one GDN step. A value-head range writes only
/// the state and the readout of its own heads. So disjoint ranges can run at the same time, and
/// each head gets the bits of the serial step.
pub const Heads = struct {
    /// [convDim] q|k|v after the conv, the SiLU, and the q and k norms of `stepPrologue` or of
    /// `stepKeyHead`.
    qkv: []const f32,
    /// [inner] gate projection.
    z: []const f32,
    /// [n_v_heads] decay projection (ssm_alpha * x_n).
    a: []const f32,
    /// [n_v_heads] beta projection (ssm_beta * x_n).
    b: []const f32,
    /// [n_v_heads] A_log.
    ssm_a: []const f32,
    /// [n_v_heads] ssm_dt.bias.
    dt_bias: []const f32,
    /// [head_dim] gated-rmsnorm weight.
    ssm_norm: []const f32,
    rms_eps: f32,
    /// [stateLen] recurrent state. Head `vh` owns `[vh*d*d, (vh+1)*d*d)`.
    state: []f32,
    /// [inner] output before ssm_out. Head `vh` owns `[vh*d, (vh+1)*d)`.
    o_out: []f32,
};

/// The control flow of one GDN step over the arithmetic `Math`. `Math` declares
/// `convStepSilu`, `l2normInplace`, `recurStep`, and `gatedRmsNormInplace`, with the signatures
/// of the scalar helpers of this file.
pub fn Kernels(comptime Math: type) type {
    inline for (.{ "convStepSilu", "l2normInplace", "recurStep", "gatedRmsNormInplace" }) |name| {
        if (!@hasDecl(Math, name)) {
            @compileError("gdn.Kernels: Math must declare " ++ name);
        }
    }

    return struct {
        const Self = @This();

        /// Full per-token GDN step: `stepPrologue`, then `stepHeads` over every value head.
        /// It mutates `qkv`, `state`, and `conv_state`, and writes `o_out` (length `inner`).
        /// The caller applies `ssm_out` to `o_out` afterwards.
        pub fn step(
            d: Dims,
            qkv: []f32, // [convDim] projected q|k|v (mutated: conv + silu in place)
            z: []const f32, // [inner] gate projection
            a: []const f32, // [n_heads] decay projection (ssm_alpha * x_n)
            b: []const f32, // [n_heads] beta projection (ssm_beta * x_n)
            conv_w: []const f32, // [K*convDim] ssm_conv1d weights
            ssm_a: []const f32, // [n_heads] A_log
            dt_bias: []const f32, // [n_heads] ssm_dt.bias
            ssm_norm: []const f32, // [head_dim] gated-rmsnorm weight
            rms_eps: f32,
            state: []f32, // [stateLen] recurrent state (mutated)
            conv_state: []f32, // [convStateLen] conv ring buffer (mutated)
            o_out: []f32, // [inner] output before ssm_out
        ) void {
            Self.stepPrologue(d, qkv, conv_w, conv_state, rms_eps);
            const heads: Heads = .{
                .qkv = qkv,
                .z = z,
                .a = a,
                .b = b,
                .ssm_a = ssm_a,
                .dt_bias = dt_bias,
                .ssm_norm = ssm_norm,
                .rms_eps = rms_eps,
                .state = state,
                .o_out = o_out,
            };
            Self.stepHeads(d, heads, 0, d.n_v_heads);
            assertFinite(d, o_out);
        }

        /// The serial prologue of one GDN step: conv and SiLU over every channel, then the L2
        /// norm of q and k per key head and the scale of q. It must end before any value head
        /// starts.
        pub fn stepPrologue(
            d: Dims,
            qkv: []f32, // [convDim] projected q|k|v (mutated: conv + silu in place)
            conv_w: []const f32, // [K*convDim] ssm_conv1d weights
            conv_state: []f32, // [convStateLen] conv ring buffer (mutated)
            rms_eps: f32,
        ) void {
            const dim = d.head_dim;
            const key_dim = d.keyDim();
            std.debug.assert(dim <= max_head_dim);
            std.debug.assert(qkv.len == d.convDim());
            std.debug.assert(conv_state.len == d.convStateLen());

            // Run the conv and SiLU over the concatenated channels.
            Math.convStepSilu(d, conv_w, conv_state, qkv, 0, d.convDim());

            // L2-normalize q and k per KEY head, then scale q.
            var kh: usize = 0;
            while (kh < d.n_k_heads) : (kh += 1) {
                normKeyHead(d, qkv, rms_eps, kh);
            }

            if (std.debug.runtime_safety) {
                for (qkv[0 .. 2 * key_dim]) |x| {
                    std.debug.assert(std.math.isFinite(x));
                }
            }
        }

        /// The recurrence and the gated norm of the value heads `[h_lo, h_hi)`, after
        /// `stepPrologue`. It writes only the state and the readout of those heads.
        pub fn stepHeads(d: Dims, heads: Heads, h_lo: usize, h_hi: usize) void {
            const dim = d.head_dim;
            const key_dim = d.keyDim();
            const value_dim = d.valueDim();
            std.debug.assert(h_lo < h_hi);
            std.debug.assert(h_hi <= d.n_v_heads);
            std.debug.assert(dim <= max_head_dim);
            std.debug.assert(heads.qkv.len == d.convDim());
            std.debug.assert(heads.z.len == value_dim);
            std.debug.assert(heads.o_out.len == value_dim);
            std.debug.assert(heads.a.len == d.n_v_heads);
            std.debug.assert(heads.b.len == d.n_v_heads);
            std.debug.assert(heads.ssm_a.len == d.n_v_heads);
            std.debug.assert(heads.dt_bias.len == d.n_v_heads);
            std.debug.assert(heads.ssm_norm.len == dim);
            std.debug.assert(heads.state.len == d.stateLen());

            const q = heads.qkv[0..key_dim];
            const k = heads.qkv[key_dim .. 2 * key_dim];
            const v = heads.qkv[2 * key_dim .. 2 * key_dim + value_dim];

            // Run the recurrence and the gated norm per VALUE head.
            var vh: usize = h_lo;
            while (vh < h_hi) : (vh += 1) {
                const ki = vh % d.n_k_heads;
                const qh = q[ki * dim ..][0..dim];
                const kk = k[ki * dim ..][0..dim];
                const vv = v[vh * dim ..][0..dim];
                const oh = heads.o_out[vh * dim ..][0..dim];
                // The step 4 line of the header gives the decay.
                const g = heads.ssm_a[vh] * softplus(heads.a[vh] + heads.dt_bias[vh]);
                const beta = sigmoid(heads.b[vh]);
                const s = heads.state[vh * dim * dim ..][0 .. dim * dim];
                Math.recurStep(s, qh, kk, vv, @exp(g), beta, oh);
                const gate = heads.z[vh * dim ..][0..dim];
                switch (d.output_gate) {
                    .silu => Math.gatedRmsNormInplace(oh, heads.ssm_norm, gate, heads.rms_eps),
                    .sigmoid => gatedRmsNormSigmoid(oh, heads.ssm_norm, gate, heads.rms_eps),
                }
            }
        }

        /// The sigmoid form of the gated norm of `Math`. A backend without the form stops here,
        /// so a Qwen4 layer never runs the silu gate in its place.
        fn gatedRmsNormSigmoid(o: []f32, weight: []const f32, gate: []const f32, eps: f32) void {
            if (comptime @hasDecl(Math, "gatedRmsNormSigmoidInplace")) {
                Math.gatedRmsNormSigmoidInplace(o, weight, gate, eps);
            } else {
                @panic("gdn: this backend has no sigmoid output gate");
            }
        }

        /// The conv, the norms, and the recurrence of key head `kh` and its value heads.
        /// It reads and writes only the channels, the ring entries, the states, and the readouts
        /// of those heads. So disjoint key heads can run at the same time.
        pub fn stepKeyHead(
            d: Dims,
            qkv: []f32,
            conv_w: []const f32,
            conv_state: []f32,
            heads: Heads,
            kh: usize,
        ) void {
            const dim = d.head_dim;
            const key_dim = d.keyDim();
            std.debug.assert(kh < d.n_k_heads);
            std.debug.assert(dim <= max_head_dim);
            std.debug.assert(heads.qkv.ptr == qkv.ptr);
            std.debug.assert(heads.qkv.len == qkv.len);
            std.debug.assert(qkv.len == d.convDim());
            std.debug.assert(conv_state.len == d.convStateLen());

            // The q and k channels of this key head, with the norms and the q scale of the
            // prologue.
            const q_lo = kh * dim;
            const k_lo = key_dim + kh * dim;
            Math.convStepSilu(d, conv_w, conv_state, qkv, q_lo, q_lo + dim);
            Math.convStepSilu(d, conv_w, conv_state, qkv, k_lo, k_lo + dim);
            normKeyHead(d, qkv, heads.rms_eps, kh);

            if (std.debug.runtime_safety) {
                for (qkv[q_lo..][0..dim]) |x| {
                    std.debug.assert(std.math.isFinite(x));
                }

                for (qkv[k_lo..][0..dim]) |x| {
                    std.debug.assert(std.math.isFinite(x));
                }
            }

            // Value head vh reads key head vh % n_k_heads, so these value heads read only this
            // head.
            var vh: usize = kh;
            while (vh < d.n_v_heads) : (vh += d.n_k_heads) {
                const v_lo = 2 * key_dim + vh * dim;
                Math.convStepSilu(d, conv_w, conv_state, qkv, v_lo, v_lo + dim);
                Self.stepHeads(d, heads, vh, vh + 1);
            }
        }

        /// The L2 norms of the q and k channels of key head `kh`, then the scale of q.
        fn normKeyHead(d: Dims, qkv: []f32, eps: f32, kh: usize) void {
            const dim = d.head_dim;
            const key_dim = d.keyDim();
            std.debug.assert(kh < d.n_k_heads);
            std.debug.assert(qkv.len == d.convDim());

            const qh = qkv[kh * dim ..][0..dim];
            const kk = qkv[key_dim + kh * dim ..][0..dim];
            const q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
            Math.l2normInplace(qh, eps);
            Math.l2normInplace(kk, eps);
            for (qh) |*x| {
                x.* *= q_scale;
            }
        }
    };
}

/// The scalar arithmetic of this file, the bits of the reference step.
const ReferenceMath = struct {
    pub const convStepSilu = gdn.convStepSilu;
    pub const l2normInplace = gdn.l2normInplace;
    pub const recurStep = gdn.recurStep;
    pub const gatedRmsNormInplace = gdn.gatedRmsNormInplace;
    pub const gatedRmsNormSigmoidInplace = gdn.gatedRmsNormSigmoidInplace;
};

// -- api --------------------------------------------------------------------

/// Chunk-parallel gated delta-rule scan for ONE value head.
/// `s` is [d*d] in and out. `q`, `k` and `v` are [T*d], with q normed and scaled and k normed.
/// `decay` and `beta` are [T]. `o` is [T*d]. The scratch is O(T*d), so keep it off the hot loop.
pub fn chunkScan(
    gpa: std.mem.Allocator,
    d: usize,
    n_tokens: usize,
    s: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    decay: []const f32,
    beta: []const f32,
    o: []f32,
) std.mem.Allocator.Error!void {
    const T = n_tokens;
    std.debug.assert(s.len == d * d);
    std.debug.assert(q.len == T * d);
    std.debug.assert(k.len == T * d);
    std.debug.assert(v.len == T * d);
    std.debug.assert(decay.len == T);
    std.debug.assert(beta.len == T);
    std.debug.assert(o.len == T * d);
    if (T == 0) return;

    // Compute the cumulative decay P.
    const P = try gpa.alloc(f32, T);
    defer gpa.free(P);

    {
        var acc: f32 = 1;
        for (0..T) |r| {
            acc *= decay[r];
            P[r] = acc;
        }
    }

    // Read the incoming state with every key and query. `s` still holds S_in here.
    const sin_k = try gpa.alloc(f32, T * d);
    defer gpa.free(sin_k);

    const sin_q = try gpa.alloc(f32, T * d);
    defer gpa.free(sin_q);

    for (0..T) |r| {
        const kr = k[r * d ..][0..d];
        const qr = q[r * d ..][0..d];
        for (0..d) |j| {
            var sk: f32 = 0;
            var sq: f32 = 0;
            for (0..d) |i| {
                const sij = s[i * d + j];
                sk += sij * kr[i];
                sq += sij * qr[i];
            }

            sin_k[r * d + j] = sk;
            sin_q[r * d + j] = sq;
        }
    }

    // Solve for delta by forward substitution.
    const delta = try gpa.alloc(f32, T * d);
    defer gpa.free(delta);

    for (0..T) |r| {
        const kr = k[r * d ..][0..d];
        const vr = v[r * d ..][0..d];
        for (0..d) |j| {
            delta[r * d + j] = beta[r] * (vr[j] - P[r] * sin_k[r * d + j]);
        }

        var sidx: usize = 0;
        while (sidx < r) : (sidx += 1) {
            const ks = k[sidx * d ..][0..d];
            var kk: f32 = 0;
            for (0..d) |i| {
                kk += ks[i] * kr[i];
            }

            const coef = beta[r] * (P[r] / P[sidx]) * kk;
            for (0..d) |j| {
                delta[r * d + j] -= coef * delta[sidx * d + j];
            }
        }
    }

    // Compute the per-token readout.
    for (0..T) |r| {
        const qr = q[r * d ..][0..d];
        for (0..d) |j| {
            o[r * d + j] = P[r] * sin_q[r * d + j];
        }

        var sidx: usize = 0;
        while (sidx <= r) : (sidx += 1) {
            const ks = k[sidx * d ..][0..d];
            var kq: f32 = 0;
            for (0..d) |i| {
                kq += ks[i] * qr[i];
            }

            const coef = (P[r] / P[sidx]) * kq;
            for (0..d) |j| {
                o[r * d + j] += coef * delta[sidx * d + j];
            }
        }
    }

    // Write the outgoing state S_out.
    const plast = P[T - 1];
    for (s) |*x| {
        x.* *= plast;
    }

    var sidx: usize = 0;
    while (sidx < T) : (sidx += 1) {
        const ks = k[sidx * d ..][0..d];
        const ds = delta[sidx * d ..][0..d];
        const coef = plast / P[sidx];
        for (0..d) |i| {
            const ci = coef * ks[i];
            const cols = s[i * d ..][0..d];
            for (0..d) |j| {
                cols[j] += ci * ds[j];
            }
        }
    }

    // Check that the results are finite.
    if (std.debug.runtime_safety) {
        for (o[0 .. T * d]) |x| {
            std.debug.assert(std.math.isFinite(x));
        }

        for (s) |x| {
            std.debug.assert(std.math.isFinite(x));
        }
    }
}

/// The control flow of this file over its scalar arithmetic, the reference of every backend.
pub const reference = Kernels(ReferenceMath);

/// The members of `reference`, so a caller of the reference step names no `Kernels` type.
pub const step = reference.step;
pub const stepPrologue = reference.stepPrologue;
pub const stepHeads = reference.stepHeads;
pub const stepKeyHead = reference.stepKeyHead;

/// Causal depthwise conv1d over the channels `[c_lo, c_hi)` of `qkv`, in place, without the
/// SiLU. It writes the pre-activation and advances the ring entries of those channels by one
/// step. Each channel is independent.
pub fn convStep(
    d: Dims,
    conv_w: []const f32,
    conv_state: []f32,
    qkv: []f32,
    c_lo: usize,
    c_hi: usize,
) void {
    const k = d.conv_kernel;
    const cdim = d.convDim();
    std.debug.assert(k >= 2);
    std.debug.assert(conv_w.len == k * cdim);
    std.debug.assert(conv_state.len == (k - 1) * cdim);
    std.debug.assert(qkv.len == cdim);
    std.debug.assert(c_lo < c_hi);
    std.debug.assert(c_hi <= cdim);

    var c: usize = c_lo;
    while (c < c_hi) : (c += 1) {
        var acc: f32 = 0;
        var t: usize = 0;
        while (t < k - 1) : (t += 1) {
            acc += conv_w[c * k + t] * conv_state[t * cdim + c];
        }

        acc += conv_w[c * k + (k - 1)] * qkv[c];

        // Advance the ring: drop the oldest entry, append the current input.
        t = 0;
        while (t < k - 2) : (t += 1) {
            conv_state[t * cdim + c] = conv_state[(t + 1) * cdim + c];
        }

        conv_state[(k - 2) * cdim + c] = qkv[c];
        qkv[c] = acc;
    }
}

/// Cut the output of the fused `attn_qkv_gate` linear: outputs `[0, convDim)` are q|k|v, and the
/// next `valueDim` outputs are z.
pub fn splitQkvGate(d: Dims, proj: []f32) QkvGate {
    const conv_dim = d.convDim();
    std.debug.assert(proj.len == conv_dim + d.valueDim());
    const out: QkvGate = .{ .qkv = proj[0..conv_dim], .z = proj[conv_dim..] };
    std.debug.assert(out.qkv.len + out.z.len == proj.len);
    std.debug.assert(out.z.len == d.valueDim());
    return out;
}

/// Cut the output of the fused `ssm_beta_alpha` linear: outputs `[0, n_v_heads)` are b, and the
/// next `n_v_heads` outputs are a.
pub fn splitBetaAlpha(d: Dims, proj: []const f32) BetaAlpha {
    std.debug.assert(d.n_v_heads >= 1);
    std.debug.assert(proj.len == 2 * d.n_v_heads);
    const out: BetaAlpha = .{ .b = proj[0..d.n_v_heads], .a = proj[d.n_v_heads..] };
    std.debug.assert(out.a.len == d.n_v_heads);
    return out;
}

/// The head of the model definition that file value head `j` holds. The definition reads key
/// head `h / v_per_k` for its head `h`, and that is `j mod n_k`, the key head of `stepHeads`.
pub fn referenceValueHead(d: Dims, j: usize) usize {
    std.debug.assert(d.n_k_heads >= 1);
    std.debug.assert(d.n_v_heads % d.n_k_heads == 0);
    std.debug.assert(j < d.n_v_heads);
    const v_per_k = d.n_v_heads / d.n_k_heads;
    const h = (j % d.n_k_heads) * v_per_k + j / d.n_k_heads;
    std.debug.assert(h < d.n_v_heads);
    std.debug.assert(h / v_per_k == j % d.n_k_heads);
    return h;
}

/// Assert in safe builds that every readout of a finished step is finite. A
/// caller that splits the heads into ranges runs it after every range ends.
pub fn assertFinite(d: Dims, o_out: []const f32) void {
    std.debug.assert(o_out.len == d.valueDim());

    if (std.debug.runtime_safety) {
        for (o_out) |x| {
            std.debug.assert(std.math.isFinite(x));
        }
    }
}

// -- helpers ----------------------------------------------------------------

fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

fn softplus(x: f32) f32 {
    // log(1+exp(x)). For large x it is close to x, and the branch avoids an
    // exp overflow.
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

/// L2-normalize `x` in place: x /= sqrt(sum(x^2) + eps).
fn l2normInplace(x: []f32, eps: f32) void {
    var ss: f32 = 0;
    for (x) |v| {
        ss += v * v;
    }

    const inv = 1.0 / @sqrt(ss + eps);
    for (x) |*v| {
        v.* *= inv;
    }
}

/// Causal depthwise conv1d over the channels `[c_lo, c_hi)` of `qkv`, then SiLU, in place.
/// It advances the ring entries of those channels by one step. Each channel is independent.
fn convStepSilu(
    d: Dims,
    conv_w: []const f32,
    conv_state: []f32,
    qkv: []f32,
    c_lo: usize,
    c_hi: usize,
) void {
    convStep(d, conv_w, conv_state, qkv, c_lo, c_hi);
    for (qkv[c_lo..c_hi]) |*x| {
        x.* = silu(x.*);
    }
}

/// One head's gated delta-rule step: decay, read, delta, write, readout.
/// `s` is the head's d x d state (`s[i*D + j]`), mutated. `q` and `k` arrive L2-normed.
/// It walks column panels, and each element keeps the multiplies and adds of the scalar form.
fn recurStep(
    s: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    decay: f32,
    beta: f32,
    o: []f32,
) void {
    const dim = q.len;
    std.debug.assert(s.len == dim * dim);
    std.debug.assert(k.len == dim);
    std.debug.assert(v.len == dim);
    std.debug.assert(o.len == dim);
    std.debug.assert(dim <= max_head_dim);

    const decay_v: Vec = @splat(decay);
    const beta_v: Vec = @splat(beta);

    // Every element of `o` gets one store, from a panel or from the tail, so no clear is needed.
    var j0: usize = 0;

    // Wide panels: four vectors per panel keep four independent add chains in flight.
    const wide = 4;
    while (j0 + wide * lanes <= dim) : (j0 += wide * lanes) {
        recurPanel(wide, s, q, k, v, decay_v, beta_v, o, j0);
    }

    // Narrow panels for the columns the wide panels leave.
    while (j0 + lanes <= dim) : (j0 += lanes) {
        recurPanel(1, s, q, k, v, decay_v, beta_v, o, j0);
    }

    // Scalar columns for the tail of dim % lanes.
    std.debug.assert(dim - j0 < lanes);
    while (j0 < dim) : (j0 += 1) {
        var mem: f32 = 0;
        var i: usize = 0;
        while (i < dim) : (i += 1) {
            mem += (s[i * dim + j0] * decay) * k[i];
        }

        const delta = (v[j0] - mem) * beta;
        var acc: f32 = 0;
        i = 0;
        while (i < dim) : (i += 1) {
            const updated = (s[i * dim + j0] * decay) + k[i] * delta;
            s[i * dim + j0] = updated;
            acc += updated * q[i];
        }

        o[j0] = acc;
    }
}

/// One panel of `n` vectors from column `j0`. Pass 1 must not store, or pass 2 decays twice.
/// Pass 2 recomputes `s * decay`, which gives the same bits. `recurStep` checks the slice
/// lengths and the head dim.
fn recurPanel(
    comptime n: usize,
    s: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    decay_v: Vec,
    beta_v: Vec,
    o: []f32,
    j0: usize,
) void {
    const dim = q.len;
    std.debug.assert(s.len == dim * dim);
    std.debug.assert(k.len == dim);
    std.debug.assert(v.len == dim);
    std.debug.assert(o.len == dim);
    std.debug.assert(j0 + n * lanes <= dim);

    var mem: [n]Vec = @splat(@as(Vec, @splat(0)));
    var i: usize = 0;
    while (i < dim) : (i += 1) {
        const kv: Vec = @splat(k[i]);
        const cols = s[i * dim + j0 ..][0 .. n * lanes];
        inline for (0..n) |c| {
            const sd = @as(Vec, cols[c * lanes ..][0..lanes].*) * decay_v;
            mem[c] = mem[c] + sd * kv;
        }
    }

    var delta: [n]Vec = undefined;
    inline for (0..n) |c| {
        const vv: Vec = v[j0 + c * lanes ..][0..lanes].*;
        delta[c] = (vv - mem[c]) * beta_v;
    }

    var ov: [n]Vec = @splat(@as(Vec, @splat(0)));
    i = 0;
    while (i < dim) : (i += 1) {
        const kv: Vec = @splat(k[i]);
        const qv: Vec = @splat(q[i]);
        const cols = s[i * dim + j0 ..][0 .. n * lanes];
        inline for (0..n) |c| {
            const sd = @as(Vec, cols[c * lanes ..][0..lanes].*) * decay_v;
            const nv = sd + kv * delta[c];
            cols[c * lanes ..][0..lanes].* = nv;
            ov[c] = ov[c] + nv * qv;
        }
    }

    inline for (0..n) |c| {
        o[j0 + c * lanes ..][0..lanes].* = ov[c];
    }
}

/// Gated RMSNorm over a head's value dim, then x silu(gate), in place.
/// `o[j] = o[j]*rsqrt(mean(o^2)+eps)*weight[j]*silu(gate[j])`.
fn gatedRmsNormInplace(o: []f32, weight: []const f32, gate: []const f32, eps: f32) void {
    const dim = o.len;
    std.debug.assert(weight.len == dim);
    std.debug.assert(gate.len == dim);
    var ss: f32 = 0;
    for (o) |v| {
        ss += v * v;
    }

    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(dim)) + eps);
    var j: usize = 0;
    while (j < dim) : (j += 1) {
        o[j] = o[j] * inv * weight[j] * silu(gate[j]);
    }
}

/// The gated RMSNorm with the sigmoid gate, in the order of `gatedRmsNormInplace`.
/// `o[j] = o[j]*rsqrt(mean(o^2)+eps)*weight[j]*sigmoid(gate[j])`.
fn gatedRmsNormSigmoidInplace(o: []f32, weight: []const f32, gate: []const f32, eps: f32) void {
    const dim = o.len;
    std.debug.assert(weight.len == dim);
    std.debug.assert(gate.len == dim);
    var ss: f32 = 0;
    for (o) |v| {
        ss += v * v;
    }

    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(dim)) + eps);
    var j: usize = 0;
    while (j < dim) : (j += 1) {
        o[j] = o[j] * inv * weight[j] * sigmoid(gate[j]);
    }
}

// -- tests ------------------------------------------------------------------

test "convStepSilu tap order: only-current vs only-oldest" {
    const d: Dims = .{ .n_k_heads = 1, .n_v_heads = 1, .head_dim = 1, .conv_kernel = 4 };
    // convDim = 3 (q,k,v are 1 channel each). Test channel 0 only, others 0.
    // conv_state laid out [t*cdim + c], t=0 oldest. Set channel 0 history 1,2,3.
    var conv_state = [_]f32{0} ** 9; // (K-1=3) * cdim(3)
    conv_state[0 * 3 + 0] = 1; // t=0 (oldest)
    conv_state[1 * 3 + 0] = 2; // t=1
    conv_state[2 * 3 + 0] = 3; // t=2 (newest in state)
    // weight w(tap,chan)=conv_w[chan*K+tap]. Channel 0 taps:
    var conv_w = [_]f32{0} ** 12; // K(4)*cdim(3)
    conv_w[0 * 4 + 3] = 1; // only the current tap (tap K-1)
    var qkv = [_]f32{ 4, 0, 0 }; // current input for channel 0 is 4
    convStepSilu(d, &conv_w, &conv_state, &qkv, 0, d.convDim());
    try std.testing.expectApproxEqAbs(silu(4.0), qkv[0], 1e-5); // picks current

    // Reset. Weight only the oldest tap (tap 0).
    conv_state = [_]f32{0} ** 9;
    conv_state[0 * 3 + 0] = 1;
    conv_state[1 * 3 + 0] = 2;
    conv_state[2 * 3 + 0] = 3;
    conv_w = [_]f32{0} ** 12;
    conv_w[0 * 4 + 0] = 1; // only the oldest tap
    qkv = .{ 4, 0, 0 };
    convStepSilu(d, &conv_w, &conv_state, &qkv, 0, d.convDim());
    try std.testing.expectApproxEqAbs(silu(1.0), qkv[0], 1e-5); // picks oldest (=1)
}

test "recurStep first token: o = (k·q)·beta·v when state starts at zero" {
    // S_0 = 0, decay arbitrary (S stays 0 after decay). Then:
    //   kv_mem = 0
    //   delta = v*beta
    //   S = k(x)delta
    //   o[j] = sum_i k[i]*(v[j]*beta)*q[i] = (k.q)*beta*v[j]
    const dim = 4;
    var s = [_]f32{0} ** (dim * dim);
    const q = [_]f32{ 0.5, -0.5, 1.0, 0.25 };
    const k = [_]f32{ 1.0, 2.0, -1.0, 0.5 };
    const v = [_]f32{ 3.0, -1.0, 0.0, 2.0 };
    const beta: f32 = 0.7;
    var o = [_]f32{0} ** dim;
    recurStep(&s, &q, &k, &v, 1.0, beta, &o);

    var kq: f32 = 0;
    for (q, k) |qi, ki| {
        kq += qi * ki;
    }

    for (v, o) |vj, oj| {
        try std.testing.expectApproxEqAbs(kq * beta * vj, oj, 1e-5);
    }
}

/// The scalar form of `recurStep`. It is the bit-exact reference of the panel form.
fn recurStepScalar(
    s: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    decay: f32,
    beta: f32,
    o: []f32,
) void {
    const dim = q.len;
    for (s) |*x| {
        x.* *= decay;
    }

    var delta: [max_head_dim]f32 = undefined;
    var j: usize = 0;
    while (j < dim) : (j += 1) {
        var mem: f32 = 0;
        var i: usize = 0;
        while (i < dim) : (i += 1) {
            mem += s[i * dim + j] * k[i];
        }

        delta[j] = (v[j] - mem) * beta;
    }

    @memset(o, 0);
    var i: usize = 0;
    while (i < dim) : (i += 1) {
        const ki = k[i];
        const qi = q[i];
        const cols = s[i * dim ..][0..dim];
        j = 0;
        while (j < dim) : (j += 1) {
            cols[j] += ki * delta[j];
            o[j] += cols[j] * qi;
        }
    }
}

test "recurStep matches the scalar step bit for bit at every panel shape" {
    const gpa = std.testing.allocator;
    // The dims cover scalar only (1) and one narrow panel (8). They also cover a panel with a
    // tail (9, 41, 47), three narrow panels (24), a wide and a narrow panel (40), and 128.
    for ([_]usize{ 1, 8, 9, 24, 40, 41, 47, 128 }) |d| {
        var prng = std.Random.DefaultPrng.init(0x6D17_0100 + d);
        const r = prng.random();

        const s_new = try gpa.alloc(f32, d * d);
        defer gpa.free(s_new);

        const s_ref = try gpa.alloc(f32, d * d);
        defer gpa.free(s_ref);

        for (s_new, s_ref) |*a, *b| {
            a.* = r.float(f32) * 2 - 1;
            b.* = a.*;
        }

        const q = try gpa.alloc(f32, d);
        defer gpa.free(q);

        const k = try gpa.alloc(f32, d);
        defer gpa.free(k);

        const v = try gpa.alloc(f32, d);
        defer gpa.free(v);

        const o_new = try gpa.alloc(f32, d);
        defer gpa.free(o_new);

        const o_ref = try gpa.alloc(f32, d);
        defer gpa.free(o_ref);

        var iter: usize = 0;
        while (iter < 6) : (iter += 1) {
            for (q, k, v) |*qi, *ki, *vi| {
                qi.* = r.float(f32) * 2 - 1;
                ki.* = r.float(f32) * 2 - 1;
                vi.* = r.float(f32) * 2 - 1;
            }

            l2normInplace(q, 1e-6);
            l2normInplace(k, 1e-6);
            const decay = 1.0 - r.float(f32) * 0.99;
            const beta = r.float(f32) * 0.98 + 0.01;

            recurStep(s_new, q, k, v, decay, beta, o_new);
            recurStepScalar(s_ref, q, k, v, decay, beta, o_ref);

            for (s_new, s_ref) |a, b| {
                try std.testing.expectEqual(@as(u32, @bitCast(b)), @as(u32, @bitCast(a)));
            }

            for (o_new, o_ref) |a, b| {
                try std.testing.expectEqual(@as(u32, @bitCast(b)), @as(u32, @bitCast(a)));
            }
        }
    }
}

test "chunkScan matches sequential recurStep (state + per-token readout)" {
    const gpa = std.testing.allocator;
    // Small d and several T, with T=1 and a multi-token chunk, cover the solve and the carry.
    const d: usize = 24;
    for ([_]usize{ 1, 2, 7, 33 }) |T| {
        var prng = std.Random.DefaultPrng.init(0xC0DE + T);
        const r = prng.random();

        const q = try gpa.alloc(f32, T * d);
        defer gpa.free(q);

        const k = try gpa.alloc(f32, T * d);
        defer gpa.free(k);

        const v = try gpa.alloc(f32, T * d);
        defer gpa.free(v);

        const decay = try gpa.alloc(f32, T);
        defer gpa.free(decay);

        const beta = try gpa.alloc(f32, T);
        defer gpa.free(beta);

        for (q) |*x| {
            x.* = (r.float(f32) - 0.5);
        }

        for (k) |*x| {
            x.* = (r.float(f32) - 0.5);
        }

        for (v) |*x| {
            x.* = (r.float(f32) - 0.5) * 2.0;
        }

        // decay in (0,1) via exp(g) with g<0. beta in (0,1) via sigmoid.
        for (decay) |*x| {
            x.* = @exp(-(r.float(f32) * 0.5)); // ~[0.6, 1.0]
        }

        for (beta) |*x| {
            x.* = sigmoid((r.float(f32) - 0.5) * 4.0);
        }

        const s0 = try gpa.alloc(f32, d * d);
        defer gpa.free(s0);

        for (s0) |*x| {
            x.* = (r.float(f32) - 0.5) * 0.2;
        }

        // Sequential reference: recurStep over the T tokens.
        const s_seq = try gpa.dupe(f32, s0);
        defer gpa.free(s_seq);

        const o_seq = try gpa.alloc(f32, T * d);
        defer gpa.free(o_seq);

        for (0..T) |t| {
            recurStep(
                s_seq,
                q[t * d ..][0..d],
                k[t * d ..][0..d],
                v[t * d ..][0..d],
                decay[t],
                beta[t],
                o_seq[t * d ..][0..d],
            );
        }

        // Chunked.
        const s_chunk = try gpa.dupe(f32, s0);
        defer gpa.free(s_chunk);

        const o_chunk = try gpa.alloc(f32, T * d);
        defer gpa.free(o_chunk);

        try chunkScan(gpa, d, T, s_chunk, q, k, v, decay, beta, o_chunk);

        for (o_seq, o_chunk) |a, b| {
            try std.testing.expectApproxEqAbs(a, b, 1e-4);
        }

        for (s_seq, s_chunk) |a, b| {
            try std.testing.expectApproxEqAbs(a, b, 1e-4);
        }
    }
}

test "l2normInplace yields unit norm" {
    var x = [_]f32{ 3, 4, 0, 0 };
    l2normInplace(&x, 0);
    var ss: f32 = 0;
    for (x) |v| {
        ss += v * v;
    }

    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ss, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), x[1], 1e-5);
}

test "step: the prologue, then every value head alone in reverse order, gives the bits of step" {
    const gpa = std.testing.allocator;
    // The registry shapes: the 2B (16 key and 16 value heads) and the 9B
    // (16 key and 32 value heads), head dim 128, conv kernel 4.
    const shapes = [_]Dims{
        .{ .n_k_heads = 16, .n_v_heads = 16, .head_dim = 128, .conv_kernel = 4 },
        .{ .n_k_heads = 16, .n_v_heads = 32, .head_dim = 128, .conv_kernel = 4 },
    };
    const tokens = 3;
    for (shapes) |d| {
        for ([_]u64{ 0x6D17_0001, 0x6D17_0002, 0x6D17_0003 }) |seed| {
            var prng = std.Random.DefaultPrng.init(seed);
            const r = prng.random();
            const cd = d.convDim();
            const vd = d.valueDim();
            const nv = d.n_v_heads;
            const buf = try gpa.alloc(
                f32,
                2 * cd + vd + 2 * nv + d.conv_kernel * cd + 2 * nv + d.head_dim,
            );
            defer gpa.free(buf);

            for (buf) |*x| {
                x.* = r.float(f32) * 2.0 - 1.0;
            }

            var at: usize = 0;
            const qkv_in = buf[at..][0..cd];
            at += cd;
            const z = buf[at..][0..vd];
            at += vd;
            const a = buf[at..][0..nv];
            at += nv;
            const b = buf[at..][0..nv];
            at += nv;
            const conv_w = buf[at..][0 .. d.conv_kernel * cd];
            at += d.conv_kernel * cd;
            const ssm_a = buf[at..][0..nv];
            at += nv;
            const dt_bias = buf[at..][0..nv];
            at += nv;
            const ssm_norm = buf[at..][0..d.head_dim];
            // GGUF ssm_a is -exp(A_log), so it is negative.
            for (ssm_a) |*x| {
                x.* = -@abs(x.*) - 0.1;
            }

            const state_ref = try gpa.alloc(f32, d.stateLen());
            defer gpa.free(state_ref);

            for (state_ref) |*x| {
                x.* = (r.float(f32) - 0.5) * 0.2;
            }

            const state_split = try gpa.dupe(f32, state_ref);
            defer gpa.free(state_split);

            const conv_ref = try gpa.alloc(f32, d.convStateLen());
            defer gpa.free(conv_ref);

            for (conv_ref) |*x| {
                x.* = r.float(f32) - 0.5;
            }

            const conv_split = try gpa.dupe(f32, conv_ref);
            defer gpa.free(conv_split);

            const qkv_ref = try gpa.alloc(f32, cd);
            defer gpa.free(qkv_ref);

            const qkv_split = try gpa.alloc(f32, cd);
            defer gpa.free(qkv_split);

            const o_ref = try gpa.alloc(f32, vd);
            defer gpa.free(o_ref);

            const o_split = try gpa.alloc(f32, vd);
            defer gpa.free(o_split);

            // Several tokens carry the state, so a head that reads a stale key
            // or writes a neighbor moves the later tokens.
            for (0..tokens) |t| {
                for (qkv_ref, qkv_in) |*x, y| {
                    x.* = y + @as(f32, @floatFromInt(t)) * 0.25;
                }

                @memcpy(qkv_split, qkv_ref);
                step(
                    d,
                    qkv_ref,
                    z,
                    a,
                    b,
                    conv_w,
                    ssm_a,
                    dt_bias,
                    ssm_norm,
                    1e-6,
                    state_ref,
                    conv_ref,
                    o_ref,
                );

                @memset(o_split, std.math.nan(f32));
                stepPrologue(d, qkv_split, conv_w, conv_split, 1e-6);
                const heads: Heads = .{
                    .qkv = qkv_split,
                    .z = z,
                    .a = a,
                    .b = b,
                    .ssm_a = ssm_a,
                    .dt_bias = dt_bias,
                    .ssm_norm = ssm_norm,
                    .rms_eps = 1e-6,
                    .state = state_split,
                    .o_out = o_split,
                };
                var vh: usize = nv;
                while (vh > 0) : (vh -= 1) {
                    stepHeads(d, heads, vh - 1, vh);
                }

                assertFinite(d, o_split);

                try std.testing.expectEqualSlices(
                    u8,
                    std.mem.sliceAsBytes(qkv_ref),
                    std.mem.sliceAsBytes(qkv_split),
                );
                try std.testing.expectEqualSlices(
                    u8,
                    std.mem.sliceAsBytes(o_ref),
                    std.mem.sliceAsBytes(o_split),
                );
                try std.testing.expectEqualSlices(
                    u8,
                    std.mem.sliceAsBytes(state_ref),
                    std.mem.sliceAsBytes(state_split),
                );
                try std.testing.expectEqualSlices(
                    u8,
                    std.mem.sliceAsBytes(conv_ref),
                    std.mem.sliceAsBytes(conv_split),
                );
            }
        }
    }
}

test "stepKeyHead over the key heads in reverse order gives the bits of step" {
    const gpa = std.testing.allocator;
    // The 2B has 16 key and 16 value heads. The 9B has 16 key and 32 value heads. A small shape
    // has three value heads for each key head.
    const shapes = [_]Dims{
        .{ .n_k_heads = 16, .n_v_heads = 16, .head_dim = 128, .conv_kernel = 4 },
        .{ .n_k_heads = 16, .n_v_heads = 32, .head_dim = 128, .conv_kernel = 4 },
        // Head dim 40 meets the wide panel, the narrow panel, and the tail of `recurStep`.
        .{ .n_k_heads = 2, .n_v_heads = 6, .head_dim = 40, .conv_kernel = 4 },
    };
    const tokens = 3;
    for (shapes) |d| {
        for ([_]u64{ 0x6D17_0001, 0x6D17_0002, 0x6D17_0003 }) |seed| {
            var prng = std.Random.DefaultPrng.init(seed);
            const r = prng.random();
            const cd = d.convDim();
            const vd = d.valueDim();
            const nv = d.n_v_heads;
            const buf = try gpa.alloc(
                f32,
                2 * cd + vd + 2 * nv + d.conv_kernel * cd + 2 * nv + d.head_dim,
            );
            defer gpa.free(buf);

            for (buf) |*x| {
                x.* = r.float(f32) * 2.0 - 1.0;
            }

            var at: usize = 0;
            const qkv_in = buf[at..][0..cd];
            at += cd;
            const z = buf[at..][0..vd];
            at += vd;
            const a = buf[at..][0..nv];
            at += nv;
            const b = buf[at..][0..nv];
            at += nv;
            const conv_w = buf[at..][0 .. d.conv_kernel * cd];
            at += d.conv_kernel * cd;
            const ssm_a = buf[at..][0..nv];
            at += nv;
            const dt_bias = buf[at..][0..nv];
            at += nv;
            const ssm_norm = buf[at..][0..d.head_dim];
            // GGUF ssm_a is -exp(A_log), so it is negative.
            for (ssm_a) |*x| {
                x.* = -@abs(x.*) - 0.1;
            }

            const state_ref = try gpa.alloc(f32, d.stateLen());
            defer gpa.free(state_ref);

            for (state_ref) |*x| {
                x.* = (r.float(f32) - 0.5) * 0.2;
            }

            const state_split = try gpa.dupe(f32, state_ref);
            defer gpa.free(state_split);

            const conv_ref = try gpa.alloc(f32, d.convStateLen());
            defer gpa.free(conv_ref);

            for (conv_ref) |*x| {
                x.* = r.float(f32) - 0.5;
            }

            const conv_split = try gpa.dupe(f32, conv_ref);
            defer gpa.free(conv_split);

            const qkv_ref = try gpa.alloc(f32, cd);
            defer gpa.free(qkv_ref);

            const qkv_split = try gpa.alloc(f32, cd);
            defer gpa.free(qkv_split);

            const o_ref = try gpa.alloc(f32, vd);
            defer gpa.free(o_ref);

            const o_split = try gpa.alloc(f32, vd);
            defer gpa.free(o_split);

            // Several tokens carry the state, so a head that reads a stale key
            // or writes a neighbor moves the later tokens.
            for (0..tokens) |t| {
                for (qkv_ref, qkv_in) |*x, y| {
                    x.* = y + @as(f32, @floatFromInt(t)) * 0.25;
                }

                @memcpy(qkv_split, qkv_ref);
                step(
                    d,
                    qkv_ref,
                    z,
                    a,
                    b,
                    conv_w,
                    ssm_a,
                    dt_bias,
                    ssm_norm,
                    1e-6,
                    state_ref,
                    conv_ref,
                    o_ref,
                );

                @memset(o_split, std.math.nan(f32));
                const heads: Heads = .{
                    .qkv = qkv_split,
                    .z = z,
                    .a = a,
                    .b = b,
                    .ssm_a = ssm_a,
                    .dt_bias = dt_bias,
                    .ssm_norm = ssm_norm,
                    .rms_eps = 1e-6,
                    .state = state_split,
                    .o_out = o_split,
                };
                var kh: usize = d.n_k_heads;
                while (kh > 0) : (kh -= 1) {
                    stepKeyHead(d, qkv_split, conv_w, conv_split, heads, kh - 1);
                }

                assertFinite(d, o_split);

                try std.testing.expectEqualSlices(
                    u8,
                    std.mem.sliceAsBytes(qkv_ref),
                    std.mem.sliceAsBytes(qkv_split),
                );
                try std.testing.expectEqualSlices(
                    u8,
                    std.mem.sliceAsBytes(o_ref),
                    std.mem.sliceAsBytes(o_split),
                );
                try std.testing.expectEqualSlices(
                    u8,
                    std.mem.sliceAsBytes(state_ref),
                    std.mem.sliceAsBytes(state_split),
                );
                try std.testing.expectEqualSlices(
                    u8,
                    std.mem.sliceAsBytes(conv_ref),
                    std.mem.sliceAsBytes(conv_split),
                );
            }
        }
    }
}

/// The Qwen4-35B-A3B layer shape: 16 key heads, 32 value heads of 128, conv 4, sigmoid gate.
const qwen4_dims: Dims = .{
    .n_k_heads = 16,
    .n_v_heads = 32,
    .head_dim = 128,
    .conv_kernel = 4,
    .output_gate = .sigmoid,
};

test "splitQkvGate and splitBetaAlpha cut the fused outputs at the file boundaries" {
    // attn_qkv_gate has 12288 outputs: 8192 conv channels, then 4096 gate values.
    // ssm_beta_alpha has 64 outputs: 32 b values, then 32 a values.
    var proj: [12288]f32 = undefined;
    for (&proj, 0..) |*x, i| {
        x.* = @floatFromInt(i);
    }

    const qg = splitQkvGate(qwen4_dims, &proj);
    try std.testing.expectEqual(@as(usize, 8192), qg.qkv.len);
    try std.testing.expectEqual(@as(usize, 4096), qg.z.len);
    try std.testing.expectEqual(@as(f32, 8191), qg.qkv[8191]);
    try std.testing.expectEqual(@as(f32, 8192), qg.z[0]);

    const ba = splitBetaAlpha(qwen4_dims, proj[0..64]);
    try std.testing.expectEqual(@as(f32, 31), ba.b[31]);
    try std.testing.expectEqual(@as(f32, 32), ba.a[0]);
    try std.testing.expectEqual(@as(usize, 32), ba.a.len);
}

test "referenceValueHead is a bijection that keeps the key head of each value head" {
    const shapes = [_]Dims{
        qwen4_dims,
        .{ .n_k_heads = 16, .n_v_heads = 16, .head_dim = 128, .conv_kernel = 4 },
        .{ .n_k_heads = 2, .n_v_heads = 6, .head_dim = 40, .conv_kernel = 4 },
    };
    for (shapes) |d| {
        var seen = [_]bool{false} ** 64;
        const v_per_k = d.n_v_heads / d.n_k_heads;
        for (0..d.n_v_heads) |j| {
            const h = referenceValueHead(d, j);
            try std.testing.expect(!seen[h]);
            seen[h] = true;
            try std.testing.expectEqual(j % d.n_k_heads, h / v_per_k);
        }
    }

    // The Qwen4 file holds definition heads 0, 2, 4, ... in file heads 0..15.
    try std.testing.expectEqual(@as(usize, 2), referenceValueHead(qwen4_dims, 1));
    try std.testing.expectEqual(@as(usize, 1), referenceValueHead(qwen4_dims, 16));
    try std.testing.expectEqual(@as(usize, 31), referenceValueHead(qwen4_dims, 31));
}

/// `blk.0.ssm_a` and `blk.0.ssm_dt.bias` (F32) of the Qwen4-35B-A3B UD-Q4_K_XL file, file head
/// order. The file gives the Apache-2.0 license in its `general.license` key.
const qwen4_file_ssm_a = [32]u32{
    0xc2687a4b, 0xbc69b489, 0xc196f2ed, 0xbe406766, 0xbb9c9019, 0xc2fde396,
    0xbf167ea1, 0xc043998b, 0xbfe34b89, 0xc1c4dfe0, 0xbf49eb95, 0xbfd3dcbf,
    0xbdcdf908, 0xc117cdc4, 0xc15972e9, 0xc1811d0c, 0xc302f962, 0xbd39adac,
    0xbf730718, 0xbe9888b0, 0xc36d29df, 0xbd8d9019, 0xbc9d3e0c, 0xbe950020,
    0xc2c5ba9d, 0xc16b1e48, 0xc17666df, 0xc10c6542, 0xbd8fcacc, 0xc246d946,
    0xc13fe5e0, 0xbeae3301,
};
const qwen4_file_dt_bias = [32]u32{
    0xc0980000, 0xc0b90000, 0xc0360000, 0x3fee0000, 0xc1220000, 0xbef50000,
    0xc0ca0000, 0xc0280000, 0xc0e20000, 0xc0440000, 0xbf5d0000, 0xbf9d0000,
    0xc0b40000, 0xc0390000, 0xc0310000, 0xc0750000, 0xbe590000, 0xc0310000,
    0xbfdd0000, 0x402f0000, 0xbf7d0000, 0xc0cf0000, 0xc0f80000, 0xbf190000,
    0xbfa10000, 0xc0af0000, 0xc04e0000, 0xc0150000, 0xc09a0000, 0xc04b0000,
    0xc0020000, 0x40180000,
};

/// `A_log` and `dt_bias` (BF16) of layer 0 of the BF16 checkpoint `Qwen/Qwen4-35B-A3B`, head order
/// of the model definition. The checkpoint gives the Apache-2.0 license.
const qwen4_reference_a_log = [32]u16{
    0x4082, 0x409c, 0xc088, 0xc046, 0x403c, 0xbd55, 0xbfd6, 0xbf9b,
    0xc0ab, 0x40af, 0x409b, 0xc02b, 0xbf08, 0xc07d, 0x3f8f, 0xbf9e,
    0x3f13, 0x4093, 0x404d, 0x402c, 0xbe73, 0x402f, 0x3f01, 0x400b,
    0xc013, 0xc02a, 0x4010, 0x407a, 0x4027, 0x401f, 0x4032, 0xbf8a,
};
const qwen4_reference_dt_bias = [32]u16{
    0xc098, 0xbe59, 0xc0b9, 0xc031, 0xc036, 0xbfdd, 0x3fee, 0x402f,
    0xc122, 0xbf7d, 0xbef5, 0xc0cf, 0xc0ca, 0xc0f8, 0xc028, 0xbf19,
    0xc0e2, 0xbfa1, 0xc044, 0xc0af, 0xbf5d, 0xc04e, 0xbf9d, 0xc015,
    0xc0b4, 0xc09a, 0xc039, 0xc04b, 0xc031, 0xc002, 0xc075, 0x4018,
};

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

test "the Qwen4 file stores the value heads in the tiled order of referenceValueHead" {
    for (0..32) |j| {
        const h = referenceValueHead(qwen4_dims, j);
        const file_a: f32 = @bitCast(qwen4_file_ssm_a[j]);
        const want_a = -@exp(@as(f64, bf16ToF32(qwen4_reference_a_log[h])));
        // The file computed -exp(A_log) once and rounded it to f32, so one f32 rounding remains.
        try std.testing.expect(@abs(file_a - want_a) <= 0x1p-23 * @abs(want_a));
        const file_dt: f32 = @bitCast(qwen4_file_dt_bias[j]);
        try std.testing.expectEqual(bf16ToF32(qwen4_reference_dt_bias[h]), file_dt);
    }

    // Negative space: the contiguous order does not hold these bytes.
    const file_dt_1: f32 = @bitCast(qwen4_file_dt_bias[1]);
    try std.testing.expect(file_dt_1 != bf16ToF32(qwen4_reference_dt_bias[1]));
}

/// The inputs of one GDN layer in the head order of the model definition, for the f64 oracle.
const DefinitionCase = struct {
    d: Dims,
    conv_w: []f32,
    qkv: []f32,
    z: []f32,
    a: []f32,
    b: []f32,
    ssm_a: []f32,
    dt_bias: []f32,
    ssm_norm: []f32,
    buf: []f32,

    fn init(gpa: std.mem.Allocator, d: Dims, r: std.Random) !DefinitionCase {
        const cd = d.convDim();
        const vd = d.valueDim();
        const nv = d.n_v_heads;
        const buf = try gpa.alloc(f32, d.conv_kernel * cd + cd + vd + 4 * nv + d.head_dim);
        for (buf) |*x| {
            x.* = r.float(f32) * 2.0 - 1.0;
        }

        var at: usize = 0;
        var c: DefinitionCase = undefined;
        c.d = d;
        c.buf = buf;
        c.conv_w = buf[at..][0 .. d.conv_kernel * cd];
        at += d.conv_kernel * cd;
        c.qkv = buf[at..][0..cd];
        at += cd;
        c.z = buf[at..][0..vd];
        at += vd;
        c.a = buf[at..][0..nv];
        at += nv;
        c.b = buf[at..][0..nv];
        at += nv;
        c.ssm_a = buf[at..][0..nv];
        at += nv;
        c.dt_bias = buf[at..][0..nv];
        at += nv;
        c.ssm_norm = buf[at..][0..d.head_dim];
        for (c.ssm_a) |*x| {
            x.* = -@abs(x.*) - 0.1;
        }

        return c;
    }

    /// One `step` over these inputs as they stand, with the gate of `d`.
    fn run(self: DefinitionCase, d: Dims, qkv: []f32, state: []f32, conv: []f32, o: []f32) void {
        step(
            d,
            qkv,
            self.z,
            self.a,
            self.b,
            self.conv_w,
            self.ssm_a,
            self.dt_bias,
            self.ssm_norm,
            1e-6,
            state,
            conv,
            o,
        );
    }

    /// The definition channel of the conv that file channel `file_c` holds.
    fn fileChannel(self: DefinitionCase, file_c: usize) usize {
        const lo = 2 * self.d.keyDim();
        if (file_c < lo) return file_c;
        const dim = self.d.head_dim;
        const j = (file_c - lo) / dim;
        return lo + referenceValueHead(self.d, j) * dim + (file_c - lo) % dim;
    }
};

/// One token of the definition (reference head order) in f64: conv and SiLU, the L2 norms, the
/// delta rule with key head `h / v_per_k`, and the gated norm with the sigmoid gate.
fn definitionToken(
    c: DefinitionCase,
    x_in: []const f32,
    hist: []f64,
    state: []f64,
    o: []f64,
) void {
    const d = c.d;
    const cd = d.convDim();
    const dim = d.head_dim;
    const kdim = d.keyDim();
    var y: [512]f64 = undefined;
    std.debug.assert(cd <= y.len);
    for (0..cd) |ch| {
        var acc: f64 = 0;
        for (0..3) |t| {
            acc += @as(f64, c.conv_w[ch * 4 + t]) * hist[t * cd + ch];
        }

        acc += @as(f64, c.conv_w[ch * 4 + 3]) * x_in[ch];
        hist[0 * cd + ch] = hist[1 * cd + ch];
        hist[1 * cd + ch] = hist[2 * cd + ch];
        hist[2 * cd + ch] = x_in[ch];
        y[ch] = acc / (1 + @exp(-acc));
    }

    for (0..2 * d.n_k_heads) |part| {
        const v = y[part * dim ..][0..dim];
        var ss: f64 = 0;
        for (v) |e| {
            ss += e * e;
        }

        const inv = 1 / @sqrt(ss + 1e-6);
        const q_scale: f64 = if (part < d.n_k_heads) 1 / @sqrt(@as(f64, @floatFromInt(dim))) else 1;
        for (v) |*e| {
            e.* *= inv * q_scale;
        }
    }

    const v_per_k = d.n_v_heads / d.n_k_heads;
    for (0..d.n_v_heads) |h| {
        const kh = h / v_per_k;
        const q = y[kh * dim ..][0..dim];
        const k = y[kdim + kh * dim ..][0..dim];
        const v = y[2 * kdim + h * dim ..][0..dim];
        const sp_in: f64 = @as(f64, c.a[h]) + c.dt_bias[h];
        const softplus_x = if (sp_in > 20) sp_in else @log(1 + @exp(sp_in));
        const decay = @exp(@as(f64, c.ssm_a[h]) * softplus_x);
        const beta = 1 / (1 + @exp(-@as(f64, c.b[h])));
        const s = state[h * dim * dim ..][0 .. dim * dim];
        for (s) |*e| {
            e.* *= decay;
        }

        const oh = o[h * dim ..][0..dim];
        for (0..dim) |col| {
            var kv: f64 = 0;
            for (0..dim) |i| {
                kv += s[i * dim + col] * k[i];
            }

            const delta = (v[col] - kv) * beta;
            var acc: f64 = 0;
            for (0..dim) |i| {
                s[i * dim + col] += k[i] * delta;
                acc += s[i * dim + col] * q[i];
            }

            oh[col] = acc;
        }

        var ss: f64 = 0;
        for (oh) |e| {
            ss += e * e;
        }

        const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(dim)) + 1e-6);
        for (oh, 0..) |*e, col| {
            const gate = 1 / (1 + @exp(-@as(f64, c.z[h * dim + col])));
            e.* = e.* * inv * c.ssm_norm[col] * gate;
        }
    }
}

test "step with the sigmoid gate, file head order, equals the definition in f64" {
    const gpa = std.testing.allocator;
    // Two value heads over one key head, the hand-sized case. Four over two and six over two
    // make the tiled order differ from the contiguous one, and head dim 8 runs one panel.
    const gate: OutputGate = .sigmoid;
    const shapes = [_]Dims{
        .{ .n_k_heads = 1, .n_v_heads = 2, .head_dim = 4, .conv_kernel = 4, .output_gate = gate },
        .{ .n_k_heads = 2, .n_v_heads = 4, .head_dim = 8, .conv_kernel = 4, .output_gate = gate },
        .{ .n_k_heads = 2, .n_v_heads = 6, .head_dim = 9, .conv_kernel = 4, .output_gate = gate },
    };
    const tokens = 3;
    for (shapes, 0..) |d, si| {
        var prng = std.Random.DefaultPrng.init(0x6D17_0400 + si);
        const r = prng.random();
        const c = try DefinitionCase.init(gpa, d, r);
        defer gpa.free(c.buf);

        const cd = d.convDim();
        const vd = d.valueDim();
        const dim = d.head_dim;
        const nv = d.n_v_heads;

        // The file order of every per-value-head input.
        const file = try gpa.alloc(f32, d.conv_kernel * cd + cd + vd + 4 * nv);
        defer gpa.free(file);

        const f_conv = file[0 .. d.conv_kernel * cd];
        const f_qkv = file[d.conv_kernel * cd ..][0..cd];
        const f_z = file[d.conv_kernel * cd + cd ..][0..vd];
        const f_heads = file[d.conv_kernel * cd + cd + vd ..][0 .. 4 * nv];
        for (0..cd) |fc| {
            for (0..4) |t| {
                f_conv[fc * 4 + t] = c.conv_w[c.fileChannel(fc) * 4 + t];
            }
        }

        for (0..nv) |j| {
            const h = referenceValueHead(d, j);
            @memcpy(f_z[j * dim ..][0..dim], c.z[h * dim ..][0..dim]);
            f_heads[0 * nv + j] = c.a[h];
            f_heads[1 * nv + j] = c.b[h];
            f_heads[2 * nv + j] = c.ssm_a[h];
            f_heads[3 * nv + j] = c.dt_bias[h];
        }

        const state = try gpa.alloc(f32, d.stateLen());
        defer gpa.free(state);
        @memset(state, 0);
        const conv_state = try gpa.alloc(f32, d.convStateLen());
        defer gpa.free(conv_state);
        @memset(conv_state, 0);
        const o = try gpa.alloc(f32, vd);
        defer gpa.free(o);

        const ref_hist = try gpa.alloc(f64, 3 * cd);
        defer gpa.free(ref_hist);
        @memset(ref_hist, 0);
        const ref_state = try gpa.alloc(f64, d.stateLen());
        defer gpa.free(ref_state);
        @memset(ref_state, 0);
        const ref_o = try gpa.alloc(f64, vd);
        defer gpa.free(ref_o);
        const ref_x = try gpa.alloc(f32, cd);
        defer gpa.free(ref_x);

        for (0..tokens) |t| {
            const shift = @as(f32, @floatFromInt(t)) * 0.25;
            for (ref_x, c.qkv) |*x, v| {
                x.* = v + shift;
            }

            for (0..cd) |fc| {
                f_qkv[fc] = ref_x[c.fileChannel(fc)];
            }

            definitionToken(c, ref_x, ref_hist, ref_state, ref_o);
            step(
                d,
                f_qkv,
                f_z,
                f_heads[0..nv],
                f_heads[nv .. 2 * nv],
                f_conv,
                f_heads[2 * nv .. 3 * nv],
                f_heads[3 * nv .. 4 * nv],
                c.ssm_norm,
                1e-6,
                state,
                conv_state,
                o,
            );

            for (0..nv) |j| {
                const h = referenceValueHead(d, j);
                for (0..dim) |col| {
                    const want = ref_o[h * dim + col];
                    const got = o[j * dim + col];
                    try std.testing.expectApproxEqAbs(want, @as(f64, got), 2e-5);
                }
            }
        }
    }
}

test "the sigmoid gate keeps the state of the silu gate, and o_silu = o_sigmoid * z" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x6D17_0401);
    const r = prng.random();
    const sig = qwen4_dims;
    var slu = qwen4_dims;
    slu.output_gate = .silu;

    const c = try DefinitionCase.init(gpa, sig, r);
    defer gpa.free(c.buf);

    const cd = sig.convDim();
    const vd = sig.valueDim();
    const state_sig = try gpa.alloc(f32, sig.stateLen());
    defer gpa.free(state_sig);
    for (state_sig) |*x| {
        x.* = (r.float(f32) - 0.5) * 0.2;
    }

    const state_slu = try gpa.dupe(f32, state_sig);
    defer gpa.free(state_slu);
    const conv_sig = try gpa.alloc(f32, sig.convStateLen());
    defer gpa.free(conv_sig);
    for (conv_sig) |*x| {
        x.* = r.float(f32) - 0.5;
    }

    const conv_slu = try gpa.dupe(f32, conv_sig);
    defer gpa.free(conv_slu);
    const qkv_sig = try gpa.alloc(f32, cd);
    defer gpa.free(qkv_sig);
    const qkv_slu = try gpa.alloc(f32, cd);
    defer gpa.free(qkv_slu);
    const o_sig = try gpa.alloc(f32, vd);
    defer gpa.free(o_sig);
    const o_slu = try gpa.alloc(f32, vd);
    defer gpa.free(o_slu);

    for (0..2) |_| {
        @memcpy(qkv_sig, c.qkv);
        @memcpy(qkv_slu, c.qkv);
        c.run(sig, qkv_sig, state_sig, conv_sig, o_sig);
        c.run(slu, qkv_slu, state_slu, conv_slu, o_slu);

        try std.testing.expectEqualSlices(
            u8,
            std.mem.sliceAsBytes(state_slu),
            std.mem.sliceAsBytes(state_sig),
        );
        try std.testing.expectEqualSlices(
            u8,
            std.mem.sliceAsBytes(conv_slu),
            std.mem.sliceAsBytes(conv_sig),
        );

        // silu(z) = z * sigmoid(z). Each side rounds the gate and three products, so a few ulp
        // of the larger value separate them.
        for (o_slu, o_sig, c.z) |a, b, z| {
            const want = @as(f64, b) * z;
            try std.testing.expect(@abs(a - want) <= 8 * 0x1p-24 * (@abs(a) + 1e-30));
        }
    }
}

test "an explicit silu gate gives the bits of the default Qwen3.5 step" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x6D17_0402);
    const r = prng.random();
    const base: Dims = .{ .n_k_heads = 16, .n_v_heads = 16, .head_dim = 128, .conv_kernel = 4 };
    var explicit = base;
    explicit.output_gate = .silu;
    try std.testing.expectEqual(OutputGate.silu, base.output_gate);

    const c = try DefinitionCase.init(gpa, base, r);
    defer gpa.free(c.buf);

    const state_a = try gpa.alloc(f32, base.stateLen());
    defer gpa.free(state_a);
    @memset(state_a, 0);
    const state_b = try gpa.dupe(f32, state_a);
    defer gpa.free(state_b);
    const conv_a = try gpa.alloc(f32, base.convStateLen());
    defer gpa.free(conv_a);
    @memset(conv_a, 0);
    const conv_b = try gpa.dupe(f32, conv_a);
    defer gpa.free(conv_b);
    const qkv_a = try gpa.dupe(f32, c.qkv);
    defer gpa.free(qkv_a);
    const qkv_b = try gpa.dupe(f32, c.qkv);
    defer gpa.free(qkv_b);
    const o_a = try gpa.alloc(f32, base.valueDim());
    defer gpa.free(o_a);
    const o_b = try gpa.alloc(f32, base.valueDim());
    defer gpa.free(o_b);

    c.run(base, qkv_a, state_a, conv_a, o_a);
    c.run(explicit, qkv_b, state_b, conv_b, o_b);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(o_a), std.mem.sliceAsBytes(o_b));
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(state_a),
        std.mem.sliceAsBytes(state_b),
    );
}
