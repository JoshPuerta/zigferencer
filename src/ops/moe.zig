//! The mixture-of-experts math of the Inkling-2 and Qwen4 families: the router top-k, the route
//! weights, the expert groups of a step, the SiTU activation, the weighted expert sum, and the
//! gated shared expert. The functions keep no state and allocate nothing. The runner owns the
//! buffers and calls the expert linears.
//!
//! Sigmoid router (Inkling-2, `routeTopK`). `p_e = sigmoid(z_e)` and the selection key
//! `u_e = p_e + bias_e`. The bias picks the experts and never enters a weight. The weights come
//! from the unbiased p: `w_i = scale * p_i / (sum_k p_k + 1e-20)` over the selected experts.
//!
//! Softmax router (Qwen4, `routeTopKSoftmax`). `p_e = exp(z_e - m) / s` with `m = max_e z_e` and
//! `s = sum_e exp(z_e - m)`, the sum in ascending e. The key is `u_e = p_e`, with no bias. The
//! weights are `routeWeights` with `scale = 1`, so `w_i = p_i / sum_k p_k`. The term 1e-20 does
//! not move that sum: the top p is at least about `1 / n`, and for n = 256 half an ulp of `2^-8`
//! is `2^-32`.
//!
//! Rank order. Expert a comes before expert b when `u_a > u_b`, or when `u_a == u_b` and
//! `a < b`. The order is total, so the top k is a function of the keys alone, whatever the sort.
//! Both routers share it and the selection loop.
//! `routeTopK` is straight insertion with a cut at k (TAOCP 5.2.1). It visits the ids in
//! ascending order, and each id goes into the sorted buffer after every key that is not lower.
//! So an equal key keeps the lower id first, and the buffer holds the first k ids of the order.
//!
//! Expert groups. A step of B rows selects k experts per row. Pair `p = row * k + rank` names one
//! selection. `ExpertGroups.init` is distribution counting (TAOCP 5.2, Algorithm D): it counts the
//! pairs of each expert, takes the exclusive prefix sums, and places each pair in input order. So
//! the pairs of one expert keep their (row, rank) order. The runner runs each used expert once
//! over its rows, and gathers and scatters by copy. A batch linear gives each row the bits of
//! the row alone, so each row keeps the bits of a step of one row.
//!
//! Expert sum. `sumExperts` adds `w_i * d_i` in rank order from zero.
//!
//! Shared expert (Qwen4). `addSharedExpert` adds `sigmoid(g) * y_s[j]` to the routed sum, with
//! `g` the one output of the gate linear `ffn_gate_inp_shexp`.

const std = @import("std");

const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The term that keeps the weight division finite when every selected probability is zero.
const weight_eps: f32 = 1e-20;

// -- types ------------------------------------------------------------------

/// The pairs of a step sorted by expert. The pairs of expert e are
/// `order[offsets[e]..offsets[e + 1]]`, in ascending pair order.
pub const ExpertGroups = struct {
    offsets: []const u32,
    order: []const u32,

    /// Sort the pairs of `ids` (the expert of pair p at `ids[p]`) by expert. `offsets` holds
    /// `n_experts + 1` entries and `order` holds `ids.len` entries.
    pub fn init(ids: []const u32, offsets: []u32, order: []u32) ExpertGroups {
        assert(offsets.len >= 2);
        assert(order.len == ids.len);
        assert(ids.len < std.math.maxInt(u32));
        const n_experts = offsets.len - 1;

        // Count the pairs of each expert into the entry after its own.
        @memset(offsets, 0);
        for (ids) |e| {
            assert(e < n_experts);
            offsets[e + 1] += 1;
        }

        for (1..offsets.len) |e| {
            offsets[e] += offsets[e - 1];
        }

        // Each placement moves the start of its expert up by one. After the last placement the
        // start of expert e holds the start of expert e + 1, so one shift restores the starts.
        for (ids, 0..) |e, p| {
            order[offsets[e]] = @intCast(p);
            offsets[e] += 1;
        }

        std.mem.copyBackwards(u32, offsets[1..], offsets[0..n_experts]);
        offsets[0] = 0;

        assert(offsets[n_experts] == ids.len);
        const groups: ExpertGroups = .{ .offsets = offsets, .order = order };
        groups.assertValid(ids);
        return groups;
    }

    /// The pairs of expert `e`, in ascending pair order.
    pub fn pairs(self: ExpertGroups, e: u32) []const u32 {
        assert(e + 1 < self.offsets.len);
        return self.order[self.offsets[e]..self.offsets[e + 1]];
    }

    fn assertValid(self: ExpertGroups, ids: []const u32) void {
        if (!std.debug.runtime_safety) return;
        for (0..self.offsets.len - 1) |e| {
            const group = self.order[self.offsets[e]..self.offsets[e + 1]];
            for (group, 0..) |p, i| {
                assert(ids[p] == e);
                if (i > 0) assert(group[i - 1] < p);
            }
        }
    }
};

// -- api --------------------------------------------------------------------

/// Write `sigmoid(logits)` into `probs`, and the first `ids.len` experts of the rank order of the
/// keys `probs + bias` into `ids`, best first. Without a bias tensor the runner passes zeros.
pub fn routeTopK(logits: []const f32, bias: []const f32, probs: []f32, ids: []u32) void {
    const n = logits.len;
    const k = ids.len;
    assert(n >= 1);
    assert(n < std.math.maxInt(u32));
    assert(bias.len == n);
    assert(probs.len == n);
    assert(k >= 1);
    assert(k <= n);

    for (logits, probs) |z, *p| {
        assert(std.math.isFinite(z));
        p.* = 1.0 / (1.0 + @exp(-z));
    }

    selectTopK(probs, bias, ids);
}

/// Write `softmax(logits)` into `probs`, and the first `ids.len` experts of the rank order of the
/// keys `probs` into `ids`, best first. The weights are `routeWeights(probs, ids, 1, weights)`.
pub fn routeTopKSoftmax(logits: []const f32, probs: []f32, ids: []u32) void {
    const n = logits.len;
    assert(n >= 1);
    assert(n < std.math.maxInt(u32));
    assert(probs.len == n);
    assert(ids.len >= 1);
    assert(ids.len <= n);

    var max: f32 = -std.math.inf(f32);
    for (logits) |z| {
        assert(std.math.isFinite(z));
        max = @max(max, z);
    }

    var sum: f32 = 0;
    for (logits, probs) |z, *p| {
        p.* = @exp(z - max);
        sum += p.*;
    }

    // The term of the largest logit is exp(0) = 1 exactly.
    assert(sum >= 1);
    assert(sum <= @as(f32, @floatFromInt(n)));
    for (probs) |*p| {
        p.* = p.* / sum;
    }

    selectTopK(probs, null, ids);
}

/// Write the weight of each selected expert in `ids` (rank order): `scale * p / (sum p + eps)`.
pub fn routeWeights(probs: []const f32, ids: []const u32, scale: f32, weights: []f32) void {
    assert(ids.len >= 1);
    assert(weights.len == ids.len);
    assert(std.math.isFinite(scale));

    var sum: f32 = 0;
    for (ids) |e| {
        assert(probs[e] >= 0);
        sum += probs[e];
    }

    const denom = sum + weight_eps;
    assert(denom > 0);
    for (ids, weights) |e, *w| {
        w.* = probs[e] / denom * scale;
    }

    assertFinite(weights);
}

/// SiTU of one expert: `(beta * tanh(g / beta)) * sigmoid(g) * (lin * tanh(u / lin))`. The gate
/// g is the first half of `gate_up` and the up u is the second half.
pub fn situ(gate_up: []const f32, beta: f32, linear_beta: f32, out: []f32) void {
    assert(out.len >= 1);
    assert(gate_up.len == 2 * out.len);
    assert(beta > 0);
    assert(linear_beta > 0);

    const gates = gate_up[0..out.len];
    const ups = gate_up[out.len..];
    for (out, gates, ups) |*o, g, u| {
        const soft_gate = beta * std.math.tanh(g / beta);
        const sig = 1.0 / (1.0 + @exp(-g));
        o.* = soft_gate * sig * (linear_beta * std.math.tanh(u / linear_beta));
    }

    assertFinite(out);
}

/// Add the gated shared expert to the routed sum: `out[j] += sigmoid(gate_logit) * shared[j]`.
pub fn addSharedExpert(gate_logit: f32, shared: []const f32, out: []f32) void {
    assert(out.len >= 1);
    assert(shared.len == out.len);
    assert(std.math.isFinite(gate_logit));

    const gate = 1.0 / (1.0 + @exp(-gate_logit));
    assert(gate >= 0);
    assert(gate <= 1);
    for (out, shared) |*o, y| {
        o.* = o.* + gate * y;
    }

    assertFinite(out);
}

/// Write `sum_i weights[i] * downs[i * dim ..]` into `out`, in rank order from zero.
pub fn sumExperts(downs: []const f32, weights: []const f32, out: []f32) void {
    const dim = out.len;
    assert(dim >= 1);
    assert(weights.len >= 1);
    assert(downs.len == weights.len * dim);

    @memset(out, 0);
    for (weights, 0..) |w, i| {
        for (out, downs[i * dim ..][0..dim]) |*o, d| {
            o.* += w * d;
        }
    }

    assertFinite(out);
}

// -- helpers ----------------------------------------------------------------

fn assertFinite(x: []const f32) void {
    if (!std.debug.runtime_safety) return;
    for (x) |v| {
        assert(std.math.isFinite(v));
    }
}

/// The selection key of expert `e`: `probs[e] + bias[e]`, or `probs[e]` without a bias.
fn key(probs: []const f32, bias: ?[]const f32, e: u32) f32 {
    const b = bias orelse return probs[e];
    return probs[e] + b[e];
}

/// The rank order: a higher key first, then a lower id.
fn before(probs: []const f32, bias: ?[]const f32, a: u32, b: u32) bool {
    const key_a = key(probs, bias, a);
    const key_b = key(probs, bias, b);
    return key_a > key_b or (key_a == key_b and a < b);
}

/// Write the first `ids.len` experts of the rank order of the keys into `ids`, best first.
fn selectTopK(probs: []const f32, bias: ?[]const f32, ids: []u32) void {
    const n = probs.len;
    const k = ids.len;
    assert(k >= 1);
    assert(k <= n);
    if (bias) |b| assert(b.len == n);

    // The loops run n ids, and each insertion shifts at most k - 1 entries.
    var filled: usize = 0;
    for (0..n) |e_usize| {
        const e: u32 = @intCast(e_usize);
        const key_e = key(probs, bias, e);
        assert(std.math.isFinite(key_e));

        // The new id is the highest so far, so it goes below every equal key.
        var slot = filled;
        while (slot > 0 and key(probs, bias, ids[slot - 1]) < key_e) {
            slot -= 1;
        }

        if (slot == k) continue;
        const last = @min(filled, k - 1);
        std.mem.copyBackwards(u32, ids[slot + 1 .. last + 1], ids[slot..last]);
        ids[slot] = e;
        filled = @min(filled + 1, k);
    }

    assert(filled == k);
    for (ids[1..], ids[0 .. k - 1]) |b, a| {
        assert(before(probs, bias, a, b));
    }
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const prop = @import("../core/utils/prop.zig");
const naive = @import("naive.zig");
const Tensor = @import("../core/tensor.zig").Tensor;

/// The unit roundoff of f32.
const unit_roundoff: f64 = std.math.pow(f64, 2, -24);

const test_experts_max = 64;
const test_rows_max = 8;
const test_used_max = 8;

/// Fill the logits and the bias. A tied case draws both from a few values, so many keys tie.
fn fillRouter(r: std.Random, logits: []f32, bias: []f32, tied: bool) void {
    for (logits, bias) |*z, *b| {
        if (tied) {
            z.* = @as(f32, @floatFromInt(r.intRangeAtMost(i32, -2, 2))) * 0.5;
            b.* = @as(f32, @floatFromInt(r.intRangeAtMost(i32, 0, 1))) * 0.25;
        } else {
            z.* = (r.float(f32) * 2 - 1) * 6;
            b.* = (r.float(f32) * 2 - 1) * 0.5;
        }
    }
}

const SortContext = struct {
    probs: []const f32,
    bias: ?[]const f32,

    fn lessThan(self: SortContext, a: u32, b: u32) bool {
        return before(self.probs, self.bias, a, b);
    }
};

/// `routeTopK` equals a full sort under the rank order, cut to k, on random and on tied keys.
/// Each probability equals the f64 sigmoid within `4 u`.
fn checkTopK(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const n = r.intRangeAtMost(usize, 1, test_experts_max);
    const k = r.intRangeAtMost(usize, 1, @min(n, test_used_max));

    var logits: [test_experts_max]f32 = undefined;
    var bias: [test_experts_max]f32 = undefined;
    var probs: [test_experts_max]f32 = undefined;
    var ids: [test_used_max]u32 = undefined;
    fillRouter(r, logits[0..n], bias[0..n], r.boolean());
    routeTopK(logits[0..n], bias[0..n], probs[0..n], ids[0..k]);

    for (logits[0..n], probs[0..n]) |z, p| {
        const want = 1 / (1 + @exp(-@as(f64, z)));
        try testing.expect(@abs(p - want) <= 4 * unit_roundoff * want);
    }

    var sorted: [test_experts_max]u32 = undefined;
    for (sorted[0..n], 0..) |*s, i| {
        s.* = @intCast(i);
    }

    const ctx: SortContext = .{ .probs = probs[0..n], .bias = bias[0..n] };
    std.mem.sort(u32, sorted[0..n], ctx, SortContext.lessThan);
    try testing.expectEqualSlices(u32, sorted[0..k], ids[0..k]);
}

test "property: routeTopK equals sort-then-take on random and tied keys" {
    try prop.forAll(.{ .site = 0x40E0_0001, .cases = 256 }, {}, u64, prop.genSeed(void), checkTopK);
}

test "routeTopK: equal keys rank the lower id first" {
    const logits = [_]f32{ 0, 1, 0, 1, 0, 1 };
    const bias = [_]f32{0} ** 6;
    var probs: [6]f32 = undefined;
    var ids: [4]u32 = undefined;
    routeTopK(&logits, &bias, &probs, &ids);
    try testing.expectEqualSlices(u32, &.{ 1, 3, 5, 0 }, &ids);

    // The bias moves the selection, and the weights still read the unbiased probabilities.
    const shifted = [_]f32{ 0, 0, 0, 0, 0, 0.5 };
    routeTopK(&logits, &shifted, &probs, ids[0..1]);
    try testing.expectEqual(@as(u32, 5), ids[0]);
    var weights: [1]f32 = undefined;
    routeWeights(&probs, ids[0..1], 8, &weights);
    try testing.expectEqual(@as(f32, 8), weights[0]);
}

test "sumExperts: the terms add in rank order" {
    // The terms in rank order are 1e8, 1, -1e8, 1. The f32 ulp at 1e8 is 8, so 1e8 + 1 stays
    // 1e8, minus 1e8 gives 0, and plus 1 gives 1 (0x3F800000). The reversed order gives 0.
    const downs = [_]f32{ 1e8, 1, -1e8, 1 };
    const weights = [_]f32{ 1, 1, 1, 1 };
    var out: [1]f32 = undefined;
    sumExperts(&downs, &weights, &out);
    try testing.expectEqual(@as(u32, 0x3F800000), @as(u32, @bitCast(out[0])));
}

test "routeWeights: the eps keeps the weights finite when every probability is 0" {
    // exp(100) overflows f32, so sigmoid(-100) is 0 and the sum of the probabilities is 0.
    const bias = [_]f32{0} ** 8;
    const logits = [_]f32{-100} ** 8;
    var probs: [8]f32 = undefined;
    var ids: [4]u32 = undefined;
    var weights: [4]f32 = undefined;
    routeTopK(&logits, &bias, &probs, &ids);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3 }, &ids);
    try testing.expectEqual(@as(f32, 0), probs[0]);
    routeWeights(&probs, &ids, 8, &weights);
    try testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0 }, &weights);
}

/// The weights and the expert sum against f64. A weight has a relative error of at most
/// `(k + 3) u`. An output entry has an error of at most `(k + 2) u sum_i |w_i d_i|`.
fn checkWeightsAndSum(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const n = r.intRangeAtMost(usize, 1, test_experts_max);
    const k = r.intRangeAtMost(usize, 1, @min(n, test_used_max));
    const dim = r.intRangeAtMost(usize, 1, 48);

    var logits: [test_experts_max]f32 = undefined;
    var bias: [test_experts_max]f32 = undefined;
    var probs: [test_experts_max]f32 = undefined;
    var ids: [test_used_max]u32 = undefined;
    var weights: [test_used_max]f32 = undefined;
    fillRouter(r, logits[0..n], bias[0..n], false);
    routeTopK(logits[0..n], bias[0..n], probs[0..n], ids[0..k]);
    routeWeights(probs[0..n], ids[0..k], 8, weights[0..k]);

    var sum: f64 = 0;
    for (ids[0..k]) |e| {
        sum += probs[e];
    }

    const k_f: f64 = @floatFromInt(k);
    for (ids[0..k], weights[0..k]) |e, w| {
        const want = 8 * probs[e] / (sum + 1e-20);
        try testing.expect(@abs(w - want) <= (k_f + 3) * unit_roundoff * want);
    }

    var downs: [test_used_max * 48]f32 = undefined;
    var out: [48]f32 = undefined;
    for (downs[0 .. k * dim]) |*d| {
        d.* = (r.float(f32) * 2 - 1) * 4;
    }

    sumExperts(downs[0 .. k * dim], weights[0..k], out[0..dim]);
    for (out[0..dim], 0..) |got, j| {
        var want: f64 = 0;
        var abs_sum: f64 = 0;
        for (weights[0..k], 0..) |w, i| {
            const term = @as(f64, w) * downs[i * dim + j];
            want += term;
            abs_sum += @abs(term);
        }

        try testing.expect(@abs(got - want) <= (k_f + 2) * unit_roundoff * abs_sum);
    }
}

test "property: routeWeights and sumExperts equal the f64 sums" {
    try prop.forAll(
        .{ .site = 0x40E0_0002, .cases = 128 },
        {},
        u64,
        prop.genSeed(void),
        checkWeightsAndSum,
    );
}

test "situ: the f64 formula within 24 u of each output" {
    var prng = std.Random.DefaultPrng.init(0x40E0_0003);
    const r = prng.random();
    const ff = 96;
    var gate_up: [2 * ff]f32 = undefined;
    var out: [ff]f32 = undefined;
    for (&gate_up) |*v| {
        v.* = (r.float(f32) * 2 - 1) * 40;
    }

    situ(&gate_up, 4, 25, &out);
    for (out, gate_up[0..ff], gate_up[ff..]) |got, g, u| {
        const g64: f64 = g;
        const up: f64 = u;
        const soft_gate = 4 * std.math.tanh(g64 / 4) / (1 + @exp(-g64));
        const want = soft_gate * (25 * std.math.tanh(up / 25));
        try testing.expect(@abs(got - want) <= 24 * unit_roundoff * @abs(want));
    }
}

/// `ExpertGroups` is a permutation of the pairs. The pairs of each expert come in ascending
/// pair order, and the start of expert e counts the pairs of the experts below e.
fn checkGroups(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const n_experts = r.intRangeAtMost(usize, 1, test_experts_max);
    const n_pairs = r.intRangeAtMost(usize, 0, test_rows_max * test_used_max);

    var ids: [test_rows_max * test_used_max]u32 = undefined;
    for (ids[0..n_pairs]) |*e| {
        // A few hot experts make large groups, as a real router does.
        const hot = r.boolean();
        const range = if (hot) @min(n_experts, 3) else n_experts;
        e.* = @intCast(r.uintLessThan(usize, range));
    }

    var offsets: [test_experts_max + 1]u32 = undefined;
    var order: [test_rows_max * test_used_max]u32 = undefined;
    const groups = ExpertGroups.init(
        ids[0..n_pairs],
        offsets[0 .. n_experts + 1],
        order[0..n_pairs],
    );

    var seen = [_]bool{false} ** (test_rows_max * test_used_max);
    for (order[0..n_pairs]) |p| {
        try testing.expect(!seen[p]);
        seen[p] = true;
    }

    var placed: usize = 0;
    for (0..n_experts) |e| {
        var below: usize = 0;
        for (ids[0..n_pairs]) |x| {
            below += @intFromBool(x < e);
        }

        try testing.expectEqual(below, groups.offsets[e]);
        // The reference group: the pairs of expert e, filtered in input order.
        var want: [test_rows_max * test_used_max]u32 = undefined;
        var n_want: usize = 0;
        for (ids[0..n_pairs], 0..) |x, p| {
            if (x != e) continue;
            want[n_want] = @intCast(p);
            n_want += 1;
        }

        try testing.expectEqualSlices(u32, want[0..n_want], groups.pairs(@intCast(e)));
        placed += n_want;
    }

    try testing.expectEqual(n_pairs, placed);
}

test "property: ExpertGroups is a permutation with stable groups" {
    try prop.forAll(
        .{ .site = 0x40E0_0004, .cases = 256 },
        {},
        u64,
        prop.genSeed(void),
        checkGroups,
    );
}

/// One MoE layer of the test: router, IQ2_XXS gate-up experts, IQ4_NL down experts.
const TestMoe = struct {
    const dim = 256;
    const ff = 32;
    const n_experts = 8;
    const k = 3;
    const gate_up_bytes = 66;
    const down_bytes = 18;
    const gate_up_expert = 2 * ff * (dim / 256) * gate_up_bytes;
    const down_expert = dim * (ff / 32) * down_bytes;

    router: [dim * n_experts]f32,
    exp_bias: [n_experts]f32,
    gate_up: [n_experts * gate_up_expert]u8,
    down: [n_experts * down_expert]u8,

    fn fill(self: *TestMoe, r: std.Random) void {
        for (&self.router) |*w| {
            w.* = (r.float(f32) * 2 - 1) * 0.2;
        }

        for (&self.exp_bias) |*b| {
            b.* = (r.float(f32) * 2 - 1) * 0.1;
        }

        fillBlocks(r, &self.gate_up, gate_up_bytes);
        fillBlocks(r, &self.down, down_bytes);
    }

    fn fillBlocks(r: std.Random, data: []u8, block_bytes: usize) void {
        r.bytes(data);
        var off: usize = 0;
        while (off < data.len) : (off += block_bytes) {
            const d: f16 = @floatCast((r.float(f32) * 2 - 1) * 0.01);
            std.mem.writeInt(u16, data[off..][0..2], @bitCast(d), .little);
        }
    }

    /// The 2-D view of one expert inside a 3-D expert tensor.
    fn view(data: []const u8, dtype: anytype, in: u32, out: u32, e: usize, row_bytes: u32) Tensor {
        return .{
            .dtype = dtype,
            .n_dims = 2,
            .shape = .{ in, out, 0, 0 },
            .byte_stride = .{ row_bytes, 0, 0, 0 },
            .data = data[e * out * row_bytes ..][0 .. out * row_bytes],
        };
    }

    /// Run `rows` rows of `xs` through the layer with expert groups, as the runner does.
    fn forward(self: *const TestMoe, xs: []const f32, ys: []f32) void {
        const rows = xs.len / dim;
        assert(rows <= test_rows_max);
        var ids: [test_rows_max * k]u32 = undefined;
        var weights: [test_rows_max * k]f32 = undefined;
        for (0..rows) |row| {
            var logits: [n_experts]f32 = undefined;
            var probs: [n_experts]f32 = undefined;
            const router: Tensor = .{
                .dtype = .f32,
                .n_dims = 2,
                .shape = .{ dim, n_experts, 0, 0 },
                .byte_stride = .{ dim * 4, 4, 0, 0 },
                .data = std.mem.sliceAsBytes(&self.router),
            };
            naive.linearF32(xs[row * dim ..][0..dim], router, &logits);
            routeTopK(&logits, &self.exp_bias, &probs, ids[row * k ..][0..k]);
            routeWeights(&probs, ids[row * k ..][0..k], 8, weights[row * k ..][0..k]);
        }

        var offsets: [n_experts + 1]u32 = undefined;
        var order: [test_rows_max * k]u32 = undefined;
        const groups = ExpertGroups.init(ids[0 .. rows * k], &offsets, order[0 .. rows * k]);
        var gathered: [test_rows_max * k * dim]f32 = undefined;
        var gu: [test_rows_max * k * 2 * ff]f32 = undefined;
        var act: [test_rows_max * k * ff]f32 = undefined;
        var down_out: [test_rows_max * k * dim]f32 = undefined;
        var downs: [test_rows_max * k * dim]f32 = undefined;
        for (0..n_experts) |e| {
            const group = groups.pairs(@intCast(e));
            if (group.len == 0) continue;
            for (group, 0..) |p, i| {
                @memcpy(gathered[i * dim ..][0..dim], xs[(p / k) * dim ..][0..dim]);
            }

            const n = group.len;
            const w_gu = view(&self.gate_up, .iq2_xxs, dim, 2 * ff, e, gate_up_bytes);
            const w_down = view(&self.down, .iq4_nl, ff, dim, e, (ff / 32) * down_bytes);
            naive.linearF32Iq2XxsBatch(
                gathered[0 .. n * dim],
                w_gu,
                gu[0 .. n * 2 * ff],
                n,
                2 * ff,
            );
            for (0..n) |i| {
                situ(gu[i * 2 * ff ..][0 .. 2 * ff], 4, 25, act[i * ff ..][0..ff]);
            }

            naive.linearF32Iq4NlBatch(act[0 .. n * ff], w_down, down_out[0 .. n * dim], n, dim);
            for (group, 0..) |p, i| {
                @memcpy(downs[p * dim ..][0..dim], down_out[i * dim ..][0..dim]);
            }
        }

        for (0..rows) |row| {
            const row_downs = downs[row * k * dim ..][0 .. k * dim];
            sumExperts(row_downs, weights[row * k ..][0..k], ys[row * dim ..][0..dim]);
        }
    }
};

test "property: a batch through the expert groups keeps the bits of each row alone" {
    const Check = struct {
        fn check(moe: *TestMoe, seed: u64) anyerror!void {
            var prng = std.Random.DefaultPrng.init(seed);
            const r = prng.random();
            const rows = r.intRangeAtMost(usize, 1, test_rows_max);
            var xs: [test_rows_max * TestMoe.dim]f32 = undefined;
            var batch: [test_rows_max * TestMoe.dim]f32 = undefined;
            var alone: [TestMoe.dim]f32 = undefined;
            for (xs[0 .. rows * TestMoe.dim]) |*x| {
                x.* = (r.float(f32) * 2 - 1) * 2;
            }

            moe.forward(xs[0 .. rows * TestMoe.dim], batch[0 .. rows * TestMoe.dim]);
            for (0..rows) |row| {
                moe.forward(xs[row * TestMoe.dim ..][0..TestMoe.dim], &alone);
                const got = batch[row * TestMoe.dim ..][0..TestMoe.dim];
                for (alone, got) |a, b| {
                    try testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
                }
            }
        }
    };

    const moe = try testing.allocator.create(TestMoe);
    defer testing.allocator.destroy(moe);
    var prng = std.Random.DefaultPrng.init(0x40E0_0005);
    moe.fill(prng.random());
    try prop.forAll(
        .{ .site = 0x40E0_0006, .cases = 24 },
        moe,
        u64,
        prop.genSeed(*TestMoe),
        Check.check,
    );
}

test "routeTopKSoftmax: 6 experts, top 2 and top 3, by hand" {
    // m = 3, so the terms are e^-2, 1, e^-1, 1, e^-3, e^-4. Experts 1 and 3 tie at the top, and
    // the lower id ranks first. Their weights are p / (p + p) = 0.5 exactly.
    const logits = [_]f32{ 1, 3, 2, 3, 0, -1 };
    var probs: [6]f32 = undefined;
    var ids: [3]u32 = undefined;
    var weights: [3]f32 = undefined;
    routeTopKSoftmax(&logits, &probs, ids[0..2]);
    try testing.expectEqualSlices(u32, &.{ 1, 3 }, ids[0..2]);
    routeWeights(&probs, ids[0..2], 1, weights[0..2]);
    try testing.expectEqualSlices(f32, &.{ 0.5, 0.5 }, weights[0..2]);

    var s: f64 = 2;
    for ([_]f64{ -1, -2, -3, -4 }) |t| {
        s += @exp(t);
    }

    for (logits, probs) |z, p| {
        const want = @exp(@as(f64, z) - 3) / s;
        try testing.expect(@abs(p - want) <= 8 * unit_roundoff * want);
    }

    routeTopKSoftmax(&logits, &probs, &ids);
    try testing.expectEqualSlices(u32, &.{ 1, 3, 2 }, &ids);
    routeWeights(&probs, &ids, 1, &weights);
    const top: f64 = 1 / (2 + @exp(@as(f64, -1.0)));
    try testing.expect(@abs(weights[0] - top) <= 8 * unit_roundoff);
    try testing.expect(@abs(weights[2] - @exp(@as(f64, -1.0)) * top) <= 8 * unit_roundoff);
}

/// `routeTopKSoftmax` is a sort cut to k. A probability is within `(n + 4 + |z - max|) u` of
/// f64, because exp scales the rounding of `z - max`. The weights are `p / sum` with one rounding
/// and sum to 1 within `(k + 1) u`.
fn checkSoftmaxRoute(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const n = r.intRangeAtMost(usize, 1, test_experts_max);
    const k = r.intRangeAtMost(usize, 1, @min(n, test_used_max));

    var logits: [test_experts_max]f32 = undefined;
    var unused: [test_experts_max]f32 = undefined;
    var probs: [test_experts_max]f32 = undefined;
    var ids: [test_used_max]u32 = undefined;
    var weights: [test_used_max]f32 = undefined;
    fillRouter(r, logits[0..n], unused[0..n], r.boolean());
    routeTopKSoftmax(logits[0..n], probs[0..n], ids[0..k]);
    routeWeights(probs[0..n], ids[0..k], 1, weights[0..k]);

    var max: f64 = -std.math.inf(f64);
    for (logits[0..n]) |z| {
        max = @max(max, z);
    }

    var s: f64 = 0;
    for (logits[0..n]) |z| {
        s += @exp(@as(f64, z) - max);
    }

    const n_f: f64 = @floatFromInt(n);
    for (logits[0..n], probs[0..n]) |z, p| {
        const want = @exp(@as(f64, z) - max) / s;
        const spread = @abs(@as(f64, z) - max);
        try testing.expect(@abs(p - want) <= (n_f + 4 + spread) * unit_roundoff * want);
    }

    var sorted: [test_experts_max]u32 = undefined;
    for (sorted[0..n], 0..) |*e, i| {
        e.* = @intCast(i);
    }

    const ctx: SortContext = .{ .probs = probs[0..n], .bias = null };
    std.mem.sort(u32, sorted[0..n], ctx, SortContext.lessThan);
    try testing.expectEqualSlices(u32, sorted[0..k], ids[0..k]);

    // The f32 sum in rank order, then one division: the bits of the definition p / sum.
    var sum: f32 = 0;
    for (ids[0..k]) |e| {
        sum += probs[e];
    }

    var total: f64 = 0;
    for (ids[0..k], weights[0..k]) |e, w| {
        try testing.expectEqual(probs[e] / sum, w);
        total += w;
    }

    const k_f: f64 = @floatFromInt(k);
    try testing.expect(@abs(total - 1) <= (k_f + 1) * unit_roundoff);
}

test "property: routeTopKSoftmax equals sort-then-take, and the weights sum to 1" {
    try prop.forAll(
        .{ .site = 0x40E0_0007, .cases = 256 },
        {},
        u64,
        prop.genSeed(void),
        checkSoftmaxRoute,
    );
}

test "addSharedExpert: a gate of 0 adds half, a closed gate adds nothing" {
    // sigmoid(0) = 0.5 exactly, so 1 + 0.5 * 4 = 3 and 2 + 0.5 * -2 = 1.
    var out = [_]f32{ 1, 2 };
    addSharedExpert(0, &.{ 4, -2 }, &out);
    try testing.expectEqualSlices(f32, &.{ 3, 1 }, &out);

    // exp(200) overflows f32 to infinity, so the gate is 1 / inf = 0 and the sum keeps its bits.
    const routed = [_]f32{ 0.375, -1.5e-3, 7 };
    var closed = routed;
    addSharedExpert(-200, &.{ 1e30, -3, 0.5 }, &closed);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&routed), std.mem.sliceAsBytes(&closed));
}

/// One Qwen4 MoE layer with F32 matrices: 6 experts, top 2, dim 4, expert FF 3, shared FF 2.
const TestQwenMoe = struct {
    const dim = 4;
    const ff = 3;
    const ff_shared = 2;
    const n_experts = 6;
    const k = 2;

    router: [n_experts * dim]f32,
    gate: [n_experts * ff * dim]f32,
    up: [n_experts * ff * dim]f32,
    down: [n_experts * dim * ff]f32,
    shared_gate_in: [dim]f32,
    shared_gate: [ff_shared * dim]f32,
    shared_up: [ff_shared * dim]f32,
    shared_down: [dim * ff_shared]f32,

    fn matrix(data: []const f32, in: u32, out: u32) Tensor {
        return .{
            .dtype = .f32,
            .n_dims = 2,
            .shape = .{ in, out, 0, 0 },
            .byte_stride = .{ in * 4, 4, 0, 0 },
            .data = std.mem.sliceAsBytes(data),
        };
    }

    /// The layer through the ops of this file and the naive linears, as a runner calls them.
    fn forward(self: *const TestQwenMoe, x: []const f32, out: []f32) void {
        var logits: [n_experts]f32 = undefined;
        var probs: [n_experts]f32 = undefined;
        var ids: [k]u32 = undefined;
        var weights: [k]f32 = undefined;
        naive.linearF32(x, matrix(&self.router, dim, n_experts), &logits);
        routeTopKSoftmax(&logits, &probs, &ids);
        routeWeights(&probs, &ids, 1, &weights);

        var downs: [k * dim]f32 = undefined;
        for (ids, 0..) |e, i| {
            var g: [ff]f32 = undefined;
            var u: [ff]f32 = undefined;
            var act: [ff]f32 = undefined;
            naive.linearF32(x, matrix(self.gate[e * ff * dim ..][0 .. ff * dim], dim, ff), &g);
            naive.linearF32(x, matrix(self.up[e * ff * dim ..][0 .. ff * dim], dim, ff), &u);
            naive.swiglu(&g, &u, &act);
            const w_down = matrix(self.down[e * dim * ff ..][0 .. dim * ff], ff, dim);
            naive.linearF32(&act, w_down, downs[i * dim ..][0..dim]);
        }

        sumExperts(&downs, &weights, out);

        var g: [ff_shared]f32 = undefined;
        var u: [ff_shared]f32 = undefined;
        var act: [ff_shared]f32 = undefined;
        var y: [dim]f32 = undefined;
        var gate_logit: [1]f32 = undefined;
        naive.linearF32(x, matrix(&self.shared_gate, dim, ff_shared), &g);
        naive.linearF32(x, matrix(&self.shared_up, dim, ff_shared), &u);
        naive.swiglu(&g, &u, &act);
        naive.linearF32(&act, matrix(&self.shared_down, ff_shared, dim), &y);
        naive.linearF32(x, matrix(&self.shared_gate_in, dim, 1), &gate_logit);
        addSharedExpert(gate_logit[0], &y, out);
    }

    /// The definition in f64: softmax, top 2, renormalize, the experts in ascending id, then the
    /// gated shared expert.
    fn definition(self: *const TestQwenMoe, x: []const f32, out: []f64) void {
        var p: [n_experts]f64 = undefined;
        var max: f64 = -std.math.inf(f64);
        for (0..n_experts) |e| {
            p[e] = dot64(self.router[e * dim ..][0..dim], x);
            max = @max(max, p[e]);
        }

        var s: f64 = 0;
        for (&p) |*v| {
            v.* = @exp(v.* - max);
            s += v.*;
        }

        for (&p) |*v| {
            v.* /= s;
        }

        // Top 2 by value, then the lower id.
        var a: usize = 0;
        for (1..n_experts) |e| {
            if (p[e] > p[a]) {
                a = e;
            }
        }

        var b: usize = if (a == 0) 1 else 0;
        for (0..n_experts) |e| {
            if (e != a and p[e] > p[b]) {
                b = e;
            }
        }

        @memset(out, 0);
        const lo = @min(a, b);
        const hi = @max(a, b);
        for ([_]usize{ lo, hi }) |e| {
            const w = p[e] / (p[a] + p[b]);
            var act: [ff]f64 = undefined;
            for (0..ff) |f| {
                const g = dot64(self.gate[(e * ff + f) * dim ..][0..dim], x);
                const u = dot64(self.up[(e * ff + f) * dim ..][0..dim], x);
                act[f] = g / (1 + @exp(-g)) * u;
            }

            for (0..dim) |j| {
                var y: f64 = 0;
                for (0..ff) |f| {
                    y += @as(f64, self.down[(e * dim + j) * ff + f]) * act[f];
                }

                out[j] += w * y;
            }
        }

        var act: [ff_shared]f64 = undefined;
        for (0..ff_shared) |f| {
            const g = dot64(self.shared_gate[f * dim ..][0..dim], x);
            const u = dot64(self.shared_up[f * dim ..][0..dim], x);
            act[f] = g / (1 + @exp(-g)) * u;
        }

        const gate = 1 / (1 + @exp(-dot64(&self.shared_gate_in, x)));
        for (0..dim) |j| {
            var y: f64 = 0;
            for (0..ff_shared) |f| {
                y += @as(f64, self.shared_down[j * ff_shared + f]) * act[f];
            }

            out[j] += gate * y;
        }
    }

    fn dot64(w: []const f32, x: []const f32) f64 {
        var acc: f64 = 0;
        for (w, x) |a, b| {
            acc += @as(f64, a) * b;
        }

        return acc;
    }
};

test "a Qwen4 MoE layer of the ops equals the definition in f64" {
    var prng = std.Random.DefaultPrng.init(0x40E0_0008);
    const r = prng.random();
    var moe: TestQwenMoe = undefined;
    inline for (std.meta.fields(TestQwenMoe)) |field| {
        for (&@field(moe, field.name)) |*w| {
            w.* = (r.float(f32) * 2 - 1) * 0.8;
        }
    }

    for (0..32) |_| {
        var x: [TestQwenMoe.dim]f32 = undefined;
        for (&x) |*v| {
            v.* = (r.float(f32) * 2 - 1) * 2;
        }

        var got: [TestQwenMoe.dim]f32 = undefined;
        var want: [TestQwenMoe.dim]f64 = undefined;
        moe.forward(&x, &got);
        moe.definition(&x, &want);
        for (got, want) |g, w| {
            try testing.expectApproxEqAbs(w, @as(f64, g), 1e-5);
        }
    }
}
