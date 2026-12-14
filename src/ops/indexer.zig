//! The indexer of the Qwen4 sparse attention: the index query, the group key, the score of a
//! group, and the selection of the positions that one row attends to. The functions keep no state
//! and allocate nothing. The runner owns the stores of the group keys and of the open group, the
//! order of the appends and the queries, and the choice of the dense or the sparse path.
//!
//! One attention layer, with G = `group`, B = `budget`, H = `heads`, `rms` the formula of
//! `naive.rmsnorm`, and `rope_p` the half-split RoPE of the first lanes at position p:
//!
//!   iq_t[h]    = rope_t(rms(index_q(u_t)[h], q_norm)), h < H                `indexQuery`
//!   key_g      = rope_{G*g}(rms(mean(ik_{G*g} .. ik_{G*g+G-1}), k_norm))     `groupKey`
//!   score_t[g] = sum_h relu(iq_t[h] . key_g)                                 `score`
//!
//! The norm weights of the file hold the whole factor, so `rms` multiplies by them as they are.
//!
//! Selection. A row that counts c positions, its own position included, has the candidates
//! `g < c / G`: the complete groups. It picks `min(c / G, B / G)` of them. The open group follows:
//! the positions `G * (c / G) .. c - 1`. A row with `c % G = 0` has no open group, so it reads its
//! own position only when it picks its own group. Up to `B + G - 1` positions the selection holds
//! every causal position, and the runner takes the dense path.
//!
//! Bit rules. From equal inputs every backend gives the same words and the same list:
//!
//!   - Group key: the G index keys add in ascending position, and the sum takes one multiply by
//!     the f32 nearest to `1 / G`. The norm and the RoPE are the ops of `naive`.
//!   - Dot: partial j adds `iq[d] * key[d]` for d = j, j + 8, ... in ascending d. Each multiply
//!     and each add rounds, so no step is a fused multiply-add. The 8 partials then add in the
//!     lane tree order of `lane_tree_simd`.
//!   - ReLU: `d > 0 ? d : +0`, so a NaN or a -0 dot gives +0. The heads add in ascending h. So a
//!     score is +0, positive, or plus infinity, never NaN and never -0.
//!   - No scale. A division by `sqrt(key_width)` is monotone, so it cannot change the order of two
//!     scores. A device division is not correctly rounded, so the score has no division.
//!   - Word: the bits of a score as a u32. For a float that is not negative and not NaN, the order
//!     of the bits as integers is the order of the values.
//!
//! Rank order. Group a comes before group b when `word_a > word_b`, or when the words are equal
//! and `a < b`. It is the order of the router of `moe.zig`. The order is total, so the picked set
//! is a function of the words alone, whatever the algorithm. The selection list holds the picked
//! groups in ascending order, then the open group. With every group picked, the list reads the
//! positions of the dense form in the dense order.
//!
//! Radix selection (TAOCP 5.2.5, distribution counting used to select and not to sort).
//! `selectGroups` walks the words 4 times, from the high byte down. A walk counts the 256 values
//! of its byte among the words that match the bytes found so far. It takes the highest byte at
//! which the count from the top reaches the picks that are still open. Invariant after each walk:
//! fewer than `picked` words are above the prefix found so far, and at least `picked` words are at
//! or above it. After 4 walks the prefix is the threshold word T. A fifth walk in ascending group
//! order writes each group above T and the first groups at T, up to the picks that are open.

const std = @import("std");
const limits = @import("../core/limits.zig");
const gated_attention = @import("gated_attention.zig");
const lane_tree_simd = @import("lane_tree_simd.zig");
const naive = @import("naive.zig");

const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The partials of one dot product. The count is part of the bit rule, so a change moves bits.
pub const dot_lanes = 8;

/// The values of one byte of a score word: the bins of one radix walk.
pub const digit_bins = 256;

/// The bytes of a score word, one radix walk each.
const digits = @sizeOf(u32);

/// The word of plus infinity, the largest word that a score can give.
const word_max: u32 = 0x7f80_0000;

// -- types ------------------------------------------------------------------

const Vec = @Vector(dot_lanes, f32);

/// A bin of one radix walk and the count of the words in the bins above it.
const Bin = struct { value: u32, above: u32 };

/// The sizes of the indexer of one attention layer. The runner copies them from the card and
/// checks them against the limits at init.
pub const Shape = struct {
    /// Query heads of the index query.
    heads: u32,
    /// The width of each query head and of the key head, a multiple of `dot_lanes`.
    key_width: u32,
    /// The most positions of the picked groups, a whole count of groups.
    budget: u32,
    /// The positions of one group.
    group: u32,

    pub fn assertValid(self: Shape) void {
        assert(self.heads >= 1);
        assert(self.heads <= limits.indexer_heads_max);
        assert(self.key_width >= dot_lanes);
        assert(self.key_width <= limits.indexer_key_width_max);
        assert(self.key_width % dot_lanes == 0);
        assert(self.group >= 1);
        assert(self.budget >= self.group);
        assert(self.budget <= limits.max_model_ctx);
        assert(self.budget % self.group == 0);
    }

    /// The values of one index query: H heads of `key_width`.
    pub fn queryLen(self: Shape) u32 {
        return self.heads * self.key_width;
    }

    /// The candidates of a row at count c: the complete groups.
    pub fn candidates(self: Shape, c: u32) u32 {
        assert(self.group >= 1);
        return c / self.group;
    }

    /// The groups that a row at count c picks.
    pub fn picked(self: Shape, c: u32) u32 {
        return @min(self.candidates(c), self.budget / self.group);
    }

    /// The positions of the selection of a row at count c.
    pub fn selLen(self: Shape, c: u32) u32 {
        const n = self.group * self.picked(c) + c % self.group;
        assert(n <= c);
        assert(n <= self.denseMax());
        return n;
    }

    /// The largest count at which the selection holds every causal position.
    pub fn denseMax(self: Shape) u32 {
        return gated_attention.denseMaxPositions(self.budget, self.group);
    }

    pub fn isDense(self: Shape, c: u32) bool {
        return c <= self.denseMax();
    }

    /// The most entries of a selection list: the picked groups and the open group.
    pub fn listMax(self: Shape) u32 {
        return self.budget / self.group + 1;
    }
};

// -- api --------------------------------------------------------------------

/// The index query of one row at `pos` from the output `raw` of `indexer.q_proj`: the norm of
/// each head, then the RoPE. `thetas` holds the base angles of the rotated pairs.
pub fn indexQuery(
    shape: Shape,
    raw: []const f32,
    q_norm: []const f32,
    eps: f32,
    thetas: []const f32,
    pos: u32,
    out: []f32,
) void {
    shape.assertValid();
    const kw = shape.key_width;
    assert(raw.len == shape.queryLen());
    assert(out.len == raw.len);
    assert(q_norm.len == kw);
    assert(thetas.len >= 1);
    assert(thetas.len * 2 <= kw);
    assert(pos < limits.max_model_ctx);

    for (0..shape.heads) |h| {
        naive.rmsnorm(raw[h * kw ..][0..kw], q_norm, eps, out[h * kw ..][0..kw]);
    }

    var no_keys: [0]f32 = .{};
    naive.ropeHeads(out, &no_keys, kw, pos, .{ .thetas = thetas, .factors = null }, .neox);
}

/// The key of the complete group g from its G index keys in position order: the mean, the norm,
/// then the RoPE at the first position of the group, `G * g`.
pub fn groupKey(
    shape: Shape,
    index_keys: []const f32,
    k_norm: []const f32,
    eps: f32,
    thetas: []const f32,
    g: u32,
    out: []f32,
) void {
    shape.assertValid();
    const kw = shape.key_width;
    const group = shape.group;
    assert(index_keys.len == group * kw);
    assert(out.len == kw);
    assert(k_norm.len == kw);
    assert(thetas.len >= 1);
    assert(thetas.len * 2 <= kw);
    assert(g < limits.max_model_ctx / group);

    @memcpy(out, index_keys[0..kw]);
    for (1..group) |i| {
        for (out, index_keys[i * kw ..][0..kw]) |*o, x| {
            o.* += x;
        }
    }

    const inv_group: f32 = 1.0 / @as(f32, @floatFromInt(group));
    for (out) |*o| {
        o.* *= inv_group;
    }

    naive.rmsnorm(out, k_norm, eps, out);
    var no_keys: [0]f32 = .{};
    const table: naive.RopeTable = .{ .thetas = thetas, .factors = null };
    naive.ropeHeads(out, &no_keys, kw, group * g, table, .neox);
}

/// The score of one group key for one index query.
pub fn score(shape: Shape, index_query: []const f32, key: []const f32) f32 {
    shape.assertValid();
    const kw = shape.key_width;
    assert(index_query.len == shape.queryLen());
    assert(key.len == kw);

    var sum: f32 = 0;
    for (0..shape.heads) |h| {
        const d = dot(index_query[h * kw ..][0..kw], key);
        sum += if (d > 0) d else 0;
    }

    assert(!std.math.isNan(sum));
    assert(!std.math.signbit(sum));
    return sum;
}

/// The score word of each group key of `keys` for one index query, in group order.
pub fn scoreWords(shape: Shape, index_query: []const f32, keys: []const f32, words: []u32) void {
    shape.assertValid();
    const kw = shape.key_width;
    assert(words.len <= limits.max_model_ctx / shape.group);
    assert(keys.len == words.len * kw);

    for (words, 0..) |*w, g| {
        w.* = @bitCast(score(shape, index_query, keys[g * kw ..][0..kw]));
        assert(w.* <= word_max);
    }
}

/// Write the first `picked` groups of the rank order to `list` in ascending order, and return
/// their count. `hist` is scratch.
pub fn selectGroups(words: []const u32, picked: u32, hist: *[digit_bins]u32, list: []u32) u32 {
    assert(words.len <= limits.max_model_ctx);
    assert(picked <= words.len);
    assert(list.len >= picked);
    if (picked == 0) return 0;

    var prefix: u32 = 0;
    var mask: u32 = 0;
    var open: u32 = picked;
    for (0..digits) |p| {
        const shift: u5 = @intCast(8 * (digits - 1 - p));
        @memset(hist, 0);
        for (words) |w| {
            if (w & mask == prefix) {
                hist[(w >> shift) & 0xff] += 1;
            }
        }

        const bin = topBin(hist, open);
        open -= bin.above;
        assert(open >= 1);
        assert(open <= hist[bin.value]);
        prefix |= bin.value << shift;
        mask |= @as(u32, 0xff) << shift;
    }

    assert(mask == std.math.maxInt(u32));
    const threshold = prefix;
    var ties = open;
    var n: u32 = 0;
    for (words, 0..) |w, g| {
        const tie = w == threshold and ties > 0;
        if (tie) {
            ties -= 1;
        }
        if (w > threshold or tie) {
            list[n] = @intCast(g);
            n += 1;
        }
    }

    assert(ties == 0);
    assert(n == picked);
    return n;
}

/// The selection list of a row at count c from the words of its candidates: the picked groups in
/// ascending order, then the open group. `words` holds at least the candidates. Returns the length.
pub fn selectList(
    shape: Shape,
    c: u32,
    words: []const u32,
    hist: *[digit_bins]u32,
    list: []u32,
) u32 {
    shape.assertValid();
    assert(c >= 1);
    assert(c <= limits.max_model_ctx);
    assert(list.len >= shape.listMax());
    const n = shape.candidates(c);
    assert(words.len >= n);

    var len = selectGroups(words[0..n], shape.picked(c), hist, list);
    if (c % shape.group != 0) {
        list[len] = n;
        len += 1;
    }

    assert(len <= shape.listMax());
    assert(len == shape.picked(c) + @intFromBool(c % shape.group != 0));
    return len;
}

/// The selection list of a row at count c: `scoreWords` over its candidates in `keys`, then
/// `selectList`. `keys` holds at least the group keys of the candidates. Returns the length.
pub fn selectRow(
    shape: Shape,
    c: u32,
    index_query: []const f32,
    keys: []const f32,
    words: []u32,
    hist: *[digit_bins]u32,
    list: []u32,
) u32 {
    shape.assertValid();
    assert(c >= 1);
    const n = shape.candidates(c);
    const kw = shape.key_width;
    assert(keys.len >= n * kw);
    assert(words.len >= n);

    scoreWords(shape, index_query, keys[0 .. n * kw], words[0..n]);
    return selectList(shape, c, words[0..n], hist, list);
}

/// The position of entry i of a selection: the group of list entry `i / G`, offset `i % G`.
pub fn position(shape: Shape, list: []const u32, i: u32) u32 {
    const group = shape.group;
    assert(group >= 1);
    assert(i / group < list.len);
    const p = group * list[i / group] + i % group;
    assert(p < limits.max_model_ctx);
    return p;
}

// -- helpers ----------------------------------------------------------------

/// The dot product of the bit rule: 8 partials over strided lanes, then the lane tree.
fn dot(a: []const f32, b: []const f32) f32 {
    assert(a.len == b.len);
    assert(a.len % dot_lanes == 0);

    var acc: Vec = @splat(0);
    var i: usize = 0;
    while (i < a.len) : (i += dot_lanes) {
        const x: Vec = a[i..][0..dot_lanes].*;
        const y: Vec = b[i..][0..dot_lanes].*;
        acc += x * y;
    }

    return lane_tree_simd.laneSum(acc);
}

/// The highest bin at which the count from the top reaches `open`, and the count above it.
fn topBin(hist: *const [digit_bins]u32, open: u32) Bin {
    assert(open >= 1);
    var above: u32 = 0;
    for (0..digit_bins) |j| {
        const b: u32 = @intCast(digit_bins - 1 - j);
        if (above + hist[b] >= open) return .{ .value = b, .above = above };
        above += hist[b];
    }

    unreachable;
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

/// The Qwen4 sizes: 4 heads of 128, a budget of 2048 positions, groups of 4.
const qwen4_shape: Shape = .{ .heads = 4, .key_width = 128, .budget = 2048, .group = 4 };

fn fillRandom(r: std.Random, xs: []f32) void {
    for (xs) |*x| {
        x.* = (r.float(f32) * 2 - 1) * 2;
    }
}

/// The f64 RMS norm of the definition.
fn normF64(x: []const f64, w: []const f32, eps: f64, out: []f64) void {
    var ss: f64 = 0;
    for (x) |v| {
        ss += v * v;
    }

    const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(x.len)) + eps);
    for (out, x, w) |*o, v, wv| {
        o.* = v * inv * wv;
    }
}

/// The f64 half-split RoPE of the first `2 * half` lanes at `pos`.
fn ropeF64(x: []f64, half: usize, pos: f64, base: f64) void {
    for (0..half) |i| {
        const exponent = -2 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(2 * half));
        const angle = pos * std.math.pow(f64, base, exponent);
        const a = x[i];
        const b = x[i + half];
        x[i] = a * @cos(angle) - b * @sin(angle);
        x[i + half] = b * @cos(angle) + a * @sin(angle);
    }
}

/// The score of the bit rule as scalar code: 8 strided partials, the lane tree, ReLU, head sum.
fn scoreScalar(shape: Shape, iq: []const f32, key: []const f32) f32 {
    const kw = shape.key_width;
    var sum: f32 = 0;
    for (0..shape.heads) |h| {
        var p = [_]f32{0} ** 8;
        for (0..8) |j| {
            var d = j;
            while (d < kw) : (d += 8) {
                const prod = iq[h * kw + d] * key[d];
                p[j] = p[j] + prod;
            }
        }

        const dt = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        sum += if (dt > 0) dt else 0;
    }

    return sum;
}

/// The direct definition of the picked groups: a full sort by the rank order, cut to `picked`,
/// then sorted by group.
fn directSelect(words: []const u32, picked: u32, out: []u32) void {
    for (out[0..words.len], 0..) |*o, g| {
        o.* = @intCast(g);
    }

    const Rank = struct {
        fn before(w: []const u32, a: u32, b: u32) bool {
            return w[a] > w[b] or (w[a] == w[b] and a < b);
        }
    };
    std.mem.sort(u32, out[0..words.len], words, Rank.before);
    std.mem.sort(u32, out[0..picked], {}, std.sort.asc(u32));
}

test "score equals the scalar fold of the bit rule, bit for bit, and the f64 definition" {
    var prng = std.Random.DefaultPrng.init(0x1DE7_0001);
    const r = prng.random();
    const shape: Shape = .{ .heads = 3, .key_width = 32, .budget = 8, .group = 4 };
    var iq: [3 * 32]f32 = undefined;
    var key: [32]f32 = undefined;
    for (0..500) |_| {
        fillRandom(r, &iq);
        fillRandom(r, &key);
        const got = score(shape, &iq, &key);
        const scalar = scoreScalar(shape, &iq, &key);
        try testing.expectEqual(@as(u32, @bitCast(scalar)), @as(u32, @bitCast(got)));

        var want: f64 = 0;
        for (0..3) |h| {
            var d: f64 = 0;
            for (0..32) |i| {
                d += @as(f64, iq[h * 32 + i]) * key[i];
            }

            want += @max(d, 0);
        }

        try testing.expectApproxEqAbs(want, @as(f64, got), 1e-4);
    }
}

test "score: dots at or below zero give the word 0, and words order as the scores" {
    const shape: Shape = .{ .heads = 2, .key_width = 8, .budget = 8, .group = 4 };
    const key = [_]f32{ 1, -2, 3, 0.5, -1, 2, 0.25, 1 };
    var iq: [16]f32 = undefined;
    for (0..8) |i| {
        iq[i] = -key[i];
        iq[8 + i] = 0;
    }

    // Head 0 gives a negative dot, head 1 gives +0 or -0: the score is +0 exactly.
    var words: [1]u32 = undefined;
    scoreWords(shape, &iq, &key, &words);
    try testing.expectEqual(@as(u32, 0), words[0]);

    var prng = std.Random.DefaultPrng.init(0x1DE7_0002);
    const r = prng.random();
    var keys: [64 * 8]f32 = undefined;
    var many: [64]u32 = undefined;
    fillRandom(r, &iq);
    fillRandom(r, &keys);
    scoreWords(shape, &iq, &keys, &many);
    for (many, 0..) |a, i| {
        for (many, 0..) |b, j| {
            const sa = score(shape, &iq, keys[i * 8 ..][0..8]);
            const sb = score(shape, &iq, keys[j * 8 ..][0..8]);
            try testing.expectEqual(sa < sb, a < b);
        }
    }
}

test "groupKey equals the f64 definition: the mean of G keys, the norm, RoPE at G * g" {
    var prng = std.Random.DefaultPrng.init(0x1DE7_0003);
    const r = prng.random();
    const shape: Shape = .{ .heads = 1, .key_width = 16, .budget = 8, .group = 4 };
    var thetas: [4]f32 = undefined;
    naive.fillRopeThetas(&thetas, 10000);
    var norm: [16]f32 = undefined;
    for (&norm) |*w| {
        w.* = 1 + (r.float(f32) * 2 - 1) * 0.5;
    }

    for ([_]u32{ 0, 1, 5, 37 }) |g| {
        var ik: [4 * 16]f32 = undefined;
        fillRandom(r, &ik);
        var got: [16]f32 = undefined;
        groupKey(shape, &ik, &norm, 1e-6, &thetas, g, &got);

        var mean = [_]f64{0} ** 16;
        for (0..4) |t| {
            for (&mean, ik[t * 16 ..][0..16]) |*m, x| {
                m.* += x;
            }
        }

        for (&mean) |*m| {
            m.* /= 4;
        }

        var want: [16]f64 = undefined;
        normF64(&mean, &norm, 1e-6, &want);
        ropeF64(&want, 4, @floatFromInt(4 * g), 10000);
        for (got, want) |a, b| {
            try testing.expectApproxEqAbs(b, @as(f64, a), 1e-4);
        }
    }
}

test "indexQuery equals the f64 definition: the norm of each head, then RoPE at the row" {
    var prng = std.Random.DefaultPrng.init(0x1DE7_0004);
    const r = prng.random();
    const shape: Shape = .{ .heads = 2, .key_width = 16, .budget = 8, .group = 4 };
    var thetas: [4]f32 = undefined;
    naive.fillRopeThetas(&thetas, 10000);
    var norm: [16]f32 = undefined;
    for (&norm) |*w| {
        w.* = 1 + (r.float(f32) * 2 - 1) * 0.5;
    }

    var raw: [32]f32 = undefined;
    fillRandom(r, &raw);
    var got: [32]f32 = undefined;
    indexQuery(shape, &raw, &norm, 1e-6, &thetas, 9, &got);
    for (0..2) |h| {
        var x: [16]f64 = undefined;
        for (&x, raw[h * 16 ..][0..16]) |*o, v| {
            o.* = v;
        }

        var want: [16]f64 = undefined;
        normF64(&x, &norm, 1e-6, &want);
        ropeF64(&want, 4, 9, 10000);
        for (got[h * 16 ..][0..16], want) |a, b| {
            try testing.expectApproxEqAbs(b, @as(f64, a), 1e-4);
        }
    }
}

fn expectSelectEqualsDirect(words: []const u32, picked: u32) !void {
    var hist: [digit_bins]u32 = undefined;
    var got: [256]u32 = undefined;
    var want: [256]u32 = undefined;
    const n = selectGroups(words, picked, &hist, &got);
    try testing.expectEqual(picked, n);
    directSelect(words, picked, &want);
    try testing.expectEqualSlices(u32, want[0..picked], got[0..n]);
}

test "property: selectGroups equals the rank order definition on random and tied words" {
    var prng = std.Random.DefaultPrng.init(0x1DE7_0005);
    const r = prng.random();
    var words: [256]u32 = undefined;
    for (0..2000) |round| {
        const n = r.uintAtMost(u32, 256);
        const ws = words[0..n];
        for (ws) |*w| {
            w.* = switch (round % 4) {
                0 => r.uintAtMost(u32, word_max),
                1 => r.uintAtMost(u32, 3),
                2 => 0x4000_0000 | r.uintAtMost(u32, 0xff),
                else => @as(u32, r.uintAtMost(u32, 2)) << 24,
            };
        }

        try expectSelectEqualsDirect(ws, r.uintAtMost(u32, n));
    }
}

test "selectGroups: the fixed shapes of ties, zeros, and a threshold that splits a tie" {
    var words: [16]u32 = undefined;
    for ([_]u32{ 0, 1, 7, 15, 16 }) |picked| {
        @memset(&words, 0);
        try expectSelectEqualsDirect(&words, picked);
        @memset(&words, 0x3f80_0000);
        try expectSelectEqualsDirect(&words, picked);
    }

    // Two words above a tie of five: a pick of 4 takes the two and the lowest two of the tie.
    words = .{ 5, 9, 5, 1, 5, 9, 5, 0, 5, 1, 1, 1, 1, 1, 1, 1 };
    var hist: [digit_bins]u32 = undefined;
    var list: [16]u32 = undefined;
    const n = selectGroups(&words, 4, &hist, &list);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 5 }, list[0..n]);

    // Words that differ in the low byte alone.
    for (&words, 0..) |*w, g| {
        w.* = 0x3f00_0000 | @as(u32, @intCast((g * 7) % 16));
    }

    for (0..17) |picked| {
        try expectSelectEqualsDirect(&words, @intCast(picked));
    }
}

test "the selection of a count: ascending, causal, selLen long, dense up to B + G - 1" {
    var prng = std.Random.DefaultPrng.init(0x1DE7_0006);
    const r = prng.random();
    const shape: Shape = .{ .heads = 1, .key_width = 8, .budget = 8, .group = 4 };
    const g_size = shape.group;
    var words: [16]u32 = undefined;
    var hist: [digit_bins]u32 = undefined;
    var list: [3]u32 = undefined;
    var c: u32 = 1;
    while (c <= 3 * (shape.budget + g_size)) : (c += 1) {
        for (0..3) |mode| {
            const n = c / g_size;
            for (words[0..n]) |*w| {
                w.* = switch (mode) {
                    0 => r.uintAtMost(u32, word_max),
                    1 => r.uintAtMost(u32, 1),
                    else => 0,
                };
            }

            const len = selectList(shape, c, words[0..n], &hist, &list);
            const picked = @min(n, shape.budget / g_size);
            const open = c % g_size;
            try testing.expectEqual(picked + @intFromBool(open != 0), len);

            var want: [16]u32 = undefined;
            directSelect(words[0..n], picked, &want);
            try testing.expectEqualSlices(u32, want[0..picked], list[0..picked]);
            if (open != 0) {
                try testing.expectEqual(n, list[picked]);
            }

            const sel = shape.selLen(c);
            try testing.expectEqual(g_size * picked + open, sel);
            var own = false;
            for (0..sel) |i| {
                const p = position(shape, list[0..len], @intCast(i));
                try testing.expect(p < c);
                if (i > 0) {
                    const prev = position(shape, list[0..len], @intCast(i - 1));
                    try testing.expect(prev < p);
                }
                if (shape.isDense(c)) {
                    try testing.expectEqual(@as(u32, @intCast(i)), p);
                }
                if (i >= g_size * picked) {
                    try testing.expectEqual(g_size * n + (i % g_size), p);
                }
                own = own or p == c - 1;
            }

            try testing.expectEqual(c <= shape.budget + g_size - 1, sel == c);
            const own_picked = std.mem.indexOfScalar(u32, list[0..picked], n -| 1) != null;
            if (open == 0) {
                try testing.expectEqual(own_picked, own);
            }
        }
    }
}

test "selectRow picks the groups of the highest scores and the lower group of a tie" {
    const shape: Shape = .{ .heads = 1, .key_width = 8, .budget = 8, .group = 4 };
    const iq = [_]f32{ 1, 0.5, 0.25, 1, 2, 1, 0.5, 1 };
    // Group g holds the query times a factor, so its score is a whole multiple of one score.
    const factors = [_]f32{ 1, 3, 2, 3, 0, 1, 2, 3, -1 };
    var keys: [9 * 8]f32 = undefined;
    for (factors, 0..) |f, g| {
        for (keys[g * 8 ..][0..8], iq) |*k, q| {
            k.* = f * q;
        }
    }

    var words: [9]u32 = undefined;
    var hist: [digit_bins]u32 = undefined;
    var list: [3]u32 = undefined;
    // c = 38: 9 candidates, 2 picks, the open group 9 with 2 positions.
    const len = selectRow(shape, 38, &iq, &keys, &words, &hist, &list);
    try testing.expectEqualSlices(u32, &.{ 1, 3, 9 }, list[0..len]);
    try testing.expectEqual(@as(u32, 2 * 4 + 2), shape.selLen(38));
    try testing.expectEqual(@as(u32, 37), position(shape, list[0..len], 9));
}

test "the Qwen4 sizes: at most 512 groups and 2051 positions, dense exactly up to 2051" {
    qwen4_shape.assertValid();
    try testing.expectEqual(@as(u32, 2051), qwen4_shape.denseMax());
    try testing.expectEqual(@as(u32, 513), qwen4_shape.listMax());
    var c: u32 = 1;
    while (c <= limits.max_model_ctx) : (c += 1) {
        const sel = qwen4_shape.selLen(c);
        try testing.expect(qwen4_shape.picked(c) <= 512);
        try testing.expect(sel <= 2051);
        try testing.expect(sel <= c);
        try testing.expectEqual(qwen4_shape.isDense(c), sel == c);
    }
}
