//! The exact top_p cut over the full-vocab weights. `sampler.zig` writes the weights and draws
//! from them. This file finds the cut and zeroes the weights that it drops.
//!
//! Comptime. Asserts pin the weight block to the lane count and the radix key to 32 bits.
//!
//! Exact top_p cut. A weight in [0, 1] has f32 bits that order as the values do, so a histogram of
//! a bit field ranks whole buckets by mass. Each radix level adds the mass of a field value from
//! the top down, until the mass reaches the target. That value is the boundary bucket, and every
//! higher bucket survives whole. A boundary bucket of at most `cut_candidates_max` ids is sorted,
//! and the walk inside it finds the cut. A larger bucket takes the next 10 bits. After three
//! levels the bucket holds one weight value, and only its tie count is left to find. The masses sum
//! in f64, so the cut matches a sorted f64 walk to f64 rounding. The scans skip every weight at or
//! below `skip = (1 - top_p) floor_mass / (2 V)`, where `floor_mass` is a lower bound on the mass
//! of the floor set, at least 1. Those weights hold at most half of `(1 - top_p)` of the floor set
//! mass. The mass above `skip` therefore passes the target with room, so the cut lies above
//! `skip`, and a skipped weight never survives.
//!
//! Invariant. Rank the weights at or above the floor by weight, then the lower id first.
//! `selectCut` returns the last weight of the smallest ranked prefix whose mass reaches `top_p` of
//! their mass, and the count of its ties inside that prefix. `applyCut` then keeps every weight
//! above the cut weight and the first `ties` weights equal to it, in id order. It zeroes every
//! other weight.

const std = @import("std");
const exp_simd = @import("../ops/exp_simd.zig");

const assert = std.debug.assert;
const lanes = exp_simd.lanes;
const Vec = exp_simd.Vec;

// -- constants --------------------------------------------------------------

/// Weights per block sum of the full-vocab draw.
pub const weight_block = 64;

/// The weight bits of one radix level. A weight in [0, 1] has bits below 2^30, so three levels
/// read every bit.
const radix_bits = 10;

const radix_buckets = 1 << radix_bits;
const radix_levels = 3;

/// The histogram copies of one radix level. Four copies break the add chains of a shared bucket.
const radix_ways = 4;

/// The most ids the cut sorts. A larger boundary bucket takes the next radix level.
const cut_candidates_max = 1024;

comptime {
    assert(weight_block % lanes == 0);
    assert(@as(u32, @bitCast(@as(f32, 1))) < 1 << (radix_bits * radix_levels));
}

// -- types ------------------------------------------------------------------

pub const Candidate = struct {
    v: f32,
    i: u32,

    /// Descending by value. Ties resolve to the lower index.
    pub fn moreLikely(_: void, a: Candidate, b: Candidate) bool {
        if (a.v != b.v) return a.v > b.v;
        return a.i < b.i;
    }
};

/// The full-vocab cut. Every weight above `weight` survives, and so do the
/// first `ties` weights equal to it, in id order.
pub const Cut = struct {
    weight: f32,
    ties: u32,
};

const Keys = @Vector(lanes, u32);
const Wide = @Vector(lanes / 2, f64);

// -- api --------------------------------------------------------------------

pub fn blockCount(vocab: usize) usize {
    return std.math.divCeil(usize, vocab, weight_block) catch unreachable;
}

/// The exact top_p cut among the weights at or above `floor`: the smallest ranked prefix whose
/// mass reaches `top_p` of their mass. `floor_mass` is at least 1.
pub fn selectCut(weights: []const f32, floor: f32, floor_mass: f32, top_p: f32) Cut {
    assert(floor > 0);
    assert(floor_mass >= 1);
    assert(top_p > 0);
    assert(top_p < 1);

    const n: f64 = @floatFromInt(weights.len);
    const skip: f32 = @floatCast((1 - @as(f64, top_p)) * floor_mass / (2 * n));
    const scan_key = @max(@as(u32, @bitCast(floor)), @as(u32, @bitCast(skip)) + 1);

    // Narrow the boundary bucket one radix level at a time.
    var mass: [radix_buckets]f64 = undefined;
    var count: [radix_buckets]u32 = undefined;
    var prefix: u32 = 0;
    var above: f64 = 0;
    var target: f64 = 0;
    for (0..radix_levels) |level| {
        const shift: u5 = @intCast(radix_bits * (radix_levels - 1 - level));
        const total = radixLevel(
            weights,
            floor,
            scan_key,
            shift,
            prefix,
            &mass,
            &count,
            level == 0,
        );
        if (level == 0) {
            // The largest weight is 1, and the floor is at most 1.
            assert(total >= 1);

            target = top_p * total;
        }

        const bucket = boundaryBucket(&mass, &count, &above, target);
        prefix = prefix << radix_bits | bucket;
        if (level + 1 == radix_levels) {
            return tieCut(@bitCast(prefix), count[bucket], above, target);
        }
        if (count[bucket] <= cut_candidates_max) {
            return sortedCut(weights, scan_key, prefix, shift, above, target);
        }
    }

    unreachable;
}

/// Zero every weight that `cut` drops and rewrite the block sums. Returns the sum of the block
/// sums, in block order. A second pass zeroes the excess ties in id order.
pub fn applyCut(weights: []f32, sums: []f32, cut: Cut) f32 {
    assert(sums.len == blockCount(weights.len));
    assert(cut.weight > 0);
    assert(cut.ties >= 1);

    // Keep every weight at or above the cut, and count the ties.
    const t_v: Vec = @splat(cut.weight);
    const zero: Vec = @splat(0);
    var tied: usize = 0;
    for (sums, 0..) |*sum, b| {
        const start = b * weight_block;
        const end = @min(start + weight_block, weights.len);
        var acc: Vec = @splat(0);
        var i = start;
        while (i + lanes <= end) : (i += lanes) {
            const w: Vec = weights[i..][0..lanes].*;
            const kept = @select(f32, w >= t_v, w, zero);
            weights[i..][0..lanes].* = kept;
            acc += kept;
            tied += std.simd.countTrues(w == t_v);
        }

        var s = @reduce(.Add, acc);
        while (i < end) : (i += 1) {
            if (weights[i] == cut.weight) {
                tied += 1;
            }

            if (weights[i] < cut.weight) {
                weights[i] = 0;
            }

            s += weights[i];
        }

        sum.* = s;
    }

    if (tied > cut.ties) {
        trimTies(weights, sums, cut);
    }

    // Sum the blocks in block order.
    var total: f32 = 0;
    for (sums) |s| {
        total += s;
    }

    assert(std.math.isFinite(total));
    return total;
}

// -- helpers ----------------------------------------------------------------

/// One radix level: the mass and count of each field value at `shift`, over the weights at or
/// above `scan_key` whose higher bits equal `prefix`. With `with_total` it also returns the f64
/// mass of every weight at or above `floor`. A vector compare skips a lane group with no hit.
fn radixLevel(
    weights: []const f32,
    floor: f32,
    scan_key: u32,
    shift: u5,
    prefix: u32,
    mass: *[radix_buckets]f64,
    count: *[radix_buckets]u32,
    with_total: bool,
) f64 {
    // Each lane adds into the copy of its index modulo `radix_ways`, so adds do not chain.
    var mass_ways: [radix_ways][radix_buckets]f64 = @splat(@splat(0));
    var count_ways: [radix_ways][radix_buckets]u32 = @splat(@splat(0));
    const floor_v: Vec = @splat(floor);
    const scan_v: Vec = @splat(@as(f32, @bitCast(scan_key)));
    const up: @Vector(lanes, u5) = @splat(shift + radix_bits);
    const sh: @Vector(lanes, u5) = @splat(shift);
    const prefix_v: Keys = @splat(prefix);
    const field_v: Keys = @splat(radix_buckets - 1);
    const zero: Vec = @splat(0);
    const none: @Vector(lanes, bool) = @splat(false);
    var lo: Wide = @splat(0);
    var hi: Wide = @splat(0);

    // Accumulate the lane groups into the histogram copies.
    var i: usize = 0;
    while (i + lanes <= weights.len) : (i += lanes) {
        const w: Vec = weights[i..][0..lanes].*;
        if (with_total) {
            const e = @select(f32, w >= floor_v, w, zero);
            lo += @as(Wide, @floatCast(@shuffle(f32, e, undefined, [4]i32{ 0, 1, 2, 3 })));
            hi += @as(Wide, @floatCast(@shuffle(f32, e, undefined, [4]i32{ 4, 5, 6, 7 })));
        }

        const keys: Keys = @bitCast(w);
        const hot = @select(bool, w >= scan_v, keys >> up == prefix_v, none);
        if (!@reduce(.Or, hot)) continue;

        // A lane outside the level adds 0 to a valid bucket, so the adds need
        // no branch per lane.
        const add = @select(f32, hot, w, zero);
        const one: Keys = @intFromBool(hot);
        const d = (keys >> sh) & field_v;
        inline for (0..lanes) |l| {
            mass_ways[l % radix_ways][d[l]] += add[l];
            count_ways[l % radix_ways][d[l]] += one[l];
        }
    }

    // Accumulate the scalar tail.
    var total: f64 = @reduce(.Add, lo) + @reduce(.Add, hi);
    while (i < weights.len) : (i += 1) {
        const w = weights[i];
        if (with_total and w >= floor) {
            total += w;
        }

        const key: u32 = @bitCast(w);
        if (key < scan_key or key >> shift >> radix_bits != prefix) continue;

        const d = (key >> shift) & (radix_buckets - 1);
        mass_ways[0][d] += w;
        count_ways[0][d] += 1;
    }

    mergeWays(&mass_ways, &count_ways, mass, count);
    return total;
}

/// Sum the histogram copies of one radix level into `mass` and `count`, way 0 first.
fn mergeWays(
    mass_ways: *const [radix_ways][radix_buckets]f64,
    count_ways: *const [radix_ways][radix_buckets]u32,
    mass: *[radix_buckets]f64,
    count: *[radix_buckets]u32,
) void {
    for (mass, count, 0..) |*m, *c, d| {
        m.* = 0;
        c.* = 0;
        for (0..radix_ways) |way| {
            m.* += mass_ways[way][d];
            c.* += count_ways[way][d];
        }
    }
}

/// The highest bucket whose mass, added to `above.*`, reaches `target`. Higher buckets add their
/// mass to `above.*`. If f64 rounding leaves the walk short, the lowest nonempty bucket wins.
fn boundaryBucket(
    mass: *const [radix_buckets]f64,
    count: *const [radix_buckets]u32,
    above: *f64,
    target: f64,
) u32 {
    var lowest: ?u32 = null;
    var d: u32 = radix_buckets;
    while (d > 0) {
        d -= 1;
        if (count[d] == 0) continue;
        if (above.* + mass[d] >= target) return d;

        above.* += mass[d];
        lowest = d;
    }

    const last = lowest.?;
    above.* -= mass[last];
    return last;
}

/// The cut inside a boundary bucket of at most `cut_candidates_max` ids: sort it, then walk it.
fn sortedCut(
    weights: []const f32,
    scan_key: u32,
    prefix: u32,
    shift: u5,
    above: f64,
    target: f64,
) Cut {
    // Collect the bucket ids.
    var cand: [cut_candidates_max]Candidate = undefined;
    var n: usize = 0;
    const scan_v: Vec = @splat(@as(f32, @bitCast(scan_key)));
    const sh: @Vector(lanes, u5) = @splat(shift);
    const prefix_v: Keys = @splat(prefix);
    const none: @Vector(lanes, bool) = @splat(false);
    var i: usize = 0;
    while (i + lanes <= weights.len) : (i += lanes) {
        const w: Vec = weights[i..][0..lanes].*;
        const keys: Keys = @bitCast(w);
        const hot = @select(bool, w >= scan_v, keys >> sh == prefix_v, none);
        if (!@reduce(.Or, hot)) continue;

        inline for (0..lanes) |l| {
            if (hot[l]) {
                assert(n < cand.len);

                cand[n] = .{ .v = w[l], .i = @intCast(i + l) };
                n += 1;
            }
        }
    }

    while (i < weights.len) : (i += 1) {
        const key: u32 = @bitCast(weights[i]);
        if (key < scan_key or key >> shift != prefix) continue;

        assert(n < cand.len);
        cand[n] = .{ .v = weights[i], .i = @intCast(i) };
        n += 1;
    }

    // Sort the bucket and walk its mass up to the target.
    assert(n >= 1);
    std.mem.sort(Candidate, cand[0..n], {}, Candidate.moreLikely);
    var j: usize = 0;
    var acc = above + cand[0].v;
    while (acc < target and j + 1 < n) {
        j += 1;
        acc += cand[j].v;
    }

    // Count the ties that the cut keeps.
    const weight = cand[j].v;
    var ties: u32 = 0;
    for (cand[0 .. j + 1]) |c| {
        if (c.v == weight) {
            ties += 1;
        }
    }

    assert(ties >= 1);
    return .{ .weight = weight, .ties = ties };
}

/// The cut inside a bucket of `n` equal weights: the ties, in id order, that reach the target.
fn tieCut(weight: f32, n: u32, above: f64, target: f64) Cut {
    assert(n >= 1);
    assert(weight > 0);

    var ties: u32 = 1;
    var acc = above + weight;
    while (acc < target and ties < n) {
        ties += 1;
        acc += weight;
    }

    return .{ .weight = weight, .ties = ties };
}

/// Zero the ties past the first `cut.ties` in id order, and sum the blocks again.
fn trimTies(weights: []f32, sums: []f32, cut: Cut) void {
    var kept_ties: u32 = 0;
    for (weights) |*w| {
        if (w.* != cut.weight) continue;
        if (kept_ties < cut.ties) {
            kept_ties += 1;
        } else {
            w.* = 0;
        }
    }

    assert(kept_ties == cut.ties);
    for (sums, 0..) |*sum, b| {
        const start = b * weight_block;
        var s: f32 = 0;
        for (weights[start..@min(start + weight_block, weights.len)]) |w| {
            s += w;
        }

        sum.* = s;
    }
}
