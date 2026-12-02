//! The reference attention of the `naive` backend: the part kernel of CPU decode attention, the
//! ordered merge of the parts, and the serial row over both. The SIMD backends override the part
//! kernel and the row, and they keep this merge. `naive.zig` re-exports every public name.
//!
//! Attention part. One part covers the query heads `[h_lo, h_hi)` over the positions
//! `[t_lo, t_hi)`. The kernel folds the part with the online softmax, one tile of
//! `limits.attn_cpu_tile` positions at a time. The record of head `h` starts at
//! `recs[(h - h_lo) * rec_stride]`: the value sums `a` without the division by `l`, the maximum
//! score `m`, then the sum `l` of the exponentials shifted by `m`. This is the record layout of
//! the GPU split pass. The fold state belongs to one head, so a head split gives the same records.
//!
//! Attention merge. Per head: `M = max_p m_p`, `w_p = exp(m_p - M)`, `L = sum_p l_p * w_p`, and
//! `out = (sum_p a_p * w_p) * (1 / L)`. Every sum runs in ascending part order from zero, as the
//! GPU merge pass runs it. So one row length gives one result bit for bit at any thread count.
//! The parts are the geometry of `attn_cpu`, a function of `t_len` alone.
//!
//! Comptime. `Block(E)` holds the inputs of one head block for the storage type `E`. The score,
//! fold, and value passes of a tile read it, so each pass takes a short parameter list.
//!
//! Widen. `widenRow` expands an f16 row into f32 in 8-lane blocks. It is not inlined, because an
//! inlined copy lets the optimizer scalarize the converts again.

const std = @import("std");
const attn_cpu = @import("../core/attn_cpu.zig");
const limits = @import("../core/limits.zig");

// -- constants --------------------------------------------------------------

const max_head_dim: usize = limits.attn_max_head_dim;
const max_group: usize = limits.attn_max_group;
const tile: usize = limits.attn_cpu_tile;

// -- types ------------------------------------------------------------------

/// The inputs of `n` heads of one KV head over `[t_lo, t_hi)`. `q` and `recs` cover the block
/// heads alone, head g at `g * head_dim` and `g * rec_stride`. The caches hold every position
/// below `t_hi`, and the KV head spans `[kv_off, kv_off + head_dim)` of each KV row.
fn Block(comptime E: type) type {
    return struct {
        /// The queries of the block heads, head after head.
        q: []const f32,
        /// The head count of the block, 1 to `max_group`.
        n: usize,
        head_dim: usize,
        k_cache: []const E,
        v_cache: []const E,
        kv_stride: usize,
        /// The first element of the KV head inside a KV row.
        kv_off: usize,
        t_lo: usize,
        t_hi: usize,
        /// The record of the first block head.
        recs: []f32,
        rec_stride: usize,
        /// The score factor `1 / sqrt(head_dim)`.
        scale: f32,
    };
}

// -- api --------------------------------------------------------------------

/// One part of a decode attention row: heads `[h_lo, h_hi)` over positions `[t_lo, t_hi)`, one
/// record per head. It walks the heads of a KV head in blocks of `max_group`, so each K and V row
/// widens once per block, and the bits of a head never depend on its block.
pub fn attentionPartTyped(
    comptime E: type,
    q: []const f32,
    h_lo: usize,
    h_hi: usize,
    n_heads: usize,
    head_dim: usize,
    k_cache: []const E,
    v_cache: []const E,
    n_kv_heads: usize,
    t_lo: usize,
    t_hi: usize,
    recs: []f32,
    rec_stride: usize,
) void {
    // Check the arguments.
    comptime std.debug.assert(E == f32 or E == f16);
    std.debug.assert(h_lo < h_hi);
    std.debug.assert(h_hi <= n_heads);
    std.debug.assert(n_kv_heads >= 1);
    std.debug.assert(n_heads % n_kv_heads == 0);
    std.debug.assert(head_dim >= 1);
    std.debug.assert(q.len >= n_heads * head_dim);
    std.debug.assert(t_lo < t_hi);
    std.debug.assert(t_hi <= limits.max_model_ctx);
    const kv_stride = n_kv_heads * head_dim;
    std.debug.assert(k_cache.len >= t_hi * kv_stride);
    std.debug.assert(v_cache.len >= t_hi * kv_stride);
    const rec_len: usize = attn_cpu.recordElems(@intCast(head_dim));
    std.debug.assert(rec_stride >= rec_len);
    std.debug.assert(recs.len >= (h_hi - h_lo - 1) * rec_stride + rec_len);
    // The tile loop of `foldBlock` runs at most this many times.
    std.debug.assert((t_hi - t_lo + tile - 1) / tile <= limits.max_model_ctx / tile);

    // Cut each KV group of heads into blocks of at most `max_group`.
    const group_size = n_heads / n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    var kv_h = h_lo / group_size;
    const kv_h_end = (h_hi - 1) / group_size + 1;
    while (kv_h < kv_h_end) : (kv_h += 1) {
        const g_lo = @max(h_lo, kv_h * group_size);
        const g_hi = @min(h_hi, (kv_h + 1) * group_size);
        var blk_lo = g_lo;
        while (blk_lo < g_hi) : (blk_lo += max_group) {
            const blk_hi = @min(g_hi, blk_lo + max_group);
            const blk: Block(E) = .{
                .q = q[blk_lo * head_dim .. blk_hi * head_dim],
                .n = blk_hi - blk_lo,
                .head_dim = head_dim,
                .k_cache = k_cache,
                .v_cache = v_cache,
                .kv_stride = kv_stride,
                .kv_off = kv_h * head_dim,
                .t_lo = t_lo,
                .t_hi = t_hi,
                .recs = recs[(blk_lo - h_lo) * rec_stride ..],
                .rec_stride = rec_stride,
                .scale = scale,
            };
            std.debug.assert(blk.n >= 1);
            std.debug.assert(blk.n <= max_group);
            std.debug.assert(blk.kv_off + head_dim <= kv_stride);
            std.debug.assert(blk.recs.len >= (blk.n - 1) * rec_stride + rec_len);
            foldBlock(E, blk);
        }
    }
}

/// Combine the first `n_parts` part records of every query head into the attention output.
/// The order of the sums fixes the bits.
pub fn attentionMerge(
    parts_buf: []const f32,
    n_parts: usize,
    n_heads: usize,
    head_dim: usize,
    out: []f32,
) void {
    std.debug.assert(n_parts >= 1);
    std.debug.assert(n_parts <= limits.attn_cpu_parts);

    const n_heads32: u32 = @intCast(n_heads);
    const head_dim32: u32 = @intCast(head_dim);
    std.debug.assert(parts_buf.len >= attn_cpu.partialLen(n_heads32, head_dim32));
    std.debug.assert(out.len >= n_heads * head_dim);

    var offs: [limits.attn_cpu_parts]usize = undefined;
    var w: [limits.attn_cpu_parts]f32 = undefined;
    var h: u32 = 0;
    while (h < n_heads32) : (h += 1) {
        for (offs[0..n_parts], 0..) |*off, p| {
            off.* = attn_cpu.recordOffset(n_heads32, head_dim32, h, @intCast(p));
        }

        // Find the maximum score over the parts.
        var big_m = parts_buf[offs[0] + head_dim];
        for (offs[1..n_parts]) |off| {
            if (parts_buf[off + head_dim] > big_m) {
                big_m = parts_buf[off + head_dim];
            }
        }

        // Weight the sums of the parts.
        var big_l: f32 = 0;
        for (offs[0..n_parts], w[0..n_parts]) |off, *w_p| {
            w_p.* = std.math.exp(parts_buf[off + head_dim] - big_m);
            big_l += parts_buf[off + head_dim + 1] * w_p.*;
        }

        // The part at the maximum adds its own sum, at least 1, at weight 1.
        std.debug.assert(big_l >= 1);
        // Weight the value sums and divide by the total.
        const inv_l = 1.0 / big_l;
        const out_h = out[@as(usize, h) * head_dim ..][0..head_dim];
        for (out_h, 0..) |*o, d| {
            var acc: f32 = 0;
            for (offs[0..n_parts], w[0..n_parts]) |off, w_p| {
                acc += parts_buf[off + d] * w_p;
            }

            o.* = acc * inv_l;
        }
    }

    if (std.debug.runtime_safety) {
        for (out[0 .. n_heads * head_dim]) |x| {
            std.debug.assert(std.math.isFinite(x));
        }
    }
}

/// The attention row of every query head, serial: each part in order, then `attentionMerge`.
/// `parts_buf` holds at least `attn_cpu.partialLen(n_heads, head_dim)` f32s. The row writes
/// every record it reads.
pub fn attentionRowTyped(
    comptime E: type,
    q: []const f32,
    n_heads: usize,
    head_dim: usize,
    k_cache: []const E,
    v_cache: []const E,
    n_kv_heads: usize,
    t_len: usize,
    parts_buf: []f32,
    out: []f32,
) void {
    attentionRowWith(
        @This(),
        E,
        q,
        n_heads,
        head_dim,
        k_cache,
        v_cache,
        n_kv_heads,
        t_len,
        parts_buf,
        out,
    );
}

/// The serial attention row over the part kernel of `Kernels`, a namespace that declares
/// `attentionPartTyped`. Every CPU backend runs this one row, so the part order stays one.
pub fn attentionRowWith(
    comptime Kernels: type,
    comptime E: type,
    q: []const f32,
    n_heads: usize,
    head_dim: usize,
    k_cache: []const E,
    v_cache: []const E,
    n_kv_heads: usize,
    t_len: usize,
    parts_buf: []f32,
    out: []f32,
) void {
    std.debug.assert(t_len >= 1);
    std.debug.assert(t_len <= limits.max_model_ctx);

    const n_heads32: u32 = @intCast(n_heads);
    const head_dim32: u32 = @intCast(head_dim);
    const t_len32: u32 = @intCast(t_len);
    std.debug.assert(parts_buf.len >= attn_cpu.partialLen(n_heads32, head_dim32));
    std.debug.assert(out.len >= n_heads * head_dim);

    const n_parts = attn_cpu.partCount(t_len32);
    const rec_stride = attn_cpu.recordStride(head_dim32);
    var p: u32 = 0;
    while (p < n_parts) : (p += 1) {
        const part = attn_cpu.partRange(t_len32, p);
        const rec_lo = attn_cpu.recordOffset(n_heads32, head_dim32, 0, p);
        // The part kernel finds head h at `h * rec_stride` past head 0, where the merge reads it.
        std.debug.assert(attn_cpu.recordOffset(n_heads32, head_dim32, n_heads32 - 1, p) ==
            rec_lo + (n_heads - 1) * rec_stride);
        Kernels.attentionPartTyped(
            E,
            q,
            0,
            n_heads,
            n_heads,
            head_dim,
            k_cache,
            v_cache,
            n_kv_heads,
            part.t_lo,
            part.t_hi,
            parts_buf[rec_lo..],
            rec_stride,
        );
    }

    attentionMerge(parts_buf, n_parts, n_heads, head_dim, out);
}

// -- helpers ----------------------------------------------------------------

/// The online fold of the block heads over the part, tile by tile. The fold state belongs to one
/// head and never to the block.
inline fn foldBlock(comptime E: type, blk: Block(E)) void {
    const rec_len: usize = attn_cpu.recordElems(@intCast(blk.head_dim));
    // Row g of `scores` holds block head g over one tile, then its shifted exponentials.
    var scores: [max_group][tile]f32 = undefined;
    var m_run: [max_group]f32 = undefined;
    var l_run: [max_group]f32 = undefined;

    // Fold the tiles in order.
    var tile_lo = blk.t_lo;
    while (tile_lo < blk.t_hi) : (tile_lo += tile) {
        const tile_n = @min(blk.t_hi - tile_lo, tile);
        const first = tile_lo == blk.t_lo;
        scoreTile(E, blk, tile_lo, tile_n, &scores);
        for (0..blk.n) |g| {
            const acc = blk.recs[g * blk.rec_stride ..][0..blk.head_dim];
            foldScores(scores[g][0..tile_n], first, &m_run[g], &l_run[g], acc);
        }

        valueTile(E, blk, tile_lo, tile_n, &scores);
    }

    // Store the running maximum and sum of each head, then check that the record is finite.
    for (0..blk.n) |g| {
        const rec = blk.recs[g * blk.rec_stride ..][0..rec_len];
        rec[blk.head_dim] = m_run[g];
        rec[blk.head_dim + 1] = l_run[g];
        if (std.debug.runtime_safety) {
            for (rec) |x| {
                std.debug.assert(std.math.isFinite(x));
            }
        }
    }
}

/// The scaled scores of the block heads over the positions `[tile_lo, tile_lo + tile_n)`. Each
/// K row widens once for every head of the block.
inline fn scoreTile(
    comptime E: type,
    blk: Block(E),
    tile_lo: usize,
    tile_n: usize,
    scores: *[max_group][tile]f32,
) void {
    std.debug.assert(tile_n >= 1);
    std.debug.assert(tile_n <= tile);
    var row: [if (E == f32) 0 else max_head_dim]f32 = undefined;
    var s_acc: [max_group]f32 = undefined;
    var t = tile_lo;
    while (t < tile_lo + tile_n) : (t += 1) {
        const k_off = t * blk.kv_stride + blk.kv_off;
        @memset(s_acc[0..blk.n], 0);
        var d0: usize = 0;
        while (d0 < blk.head_dim) : (d0 += max_head_dim) {
            const dn = @min(blk.head_dim - d0, max_head_dim);
            const k_row: []const f32 = if (E == f32)
                blk.k_cache[k_off + d0 ..][0..dn]
            else wide: {
                widenRow(E, blk.k_cache[k_off + d0 ..][0..dn], row[0..dn]);
                break :wide row[0..dn];
            };

            for (0..blk.n) |g| {
                const q_off = g * blk.head_dim + d0;
                // The chunk continues the accumulator, so the sums match the whole row.
                var s: f32 = s_acc[g];
                var d: usize = 0;
                while (d < dn) : (d += 1) {
                    s += blk.q[q_off + d] * k_row[d];
                }

                s_acc[g] = s;
            }
        }

        for (0..blk.n) |g| {
            scores[g][t - tile_lo] = s_acc[g] * blk.scale;
        }
    }
}

/// Fold one tile of scores into the running state of one head. A rise of the maximum rescales the
/// value sums `acc`. The scores in `e_row` turn into the shifted exponentials.
inline fn foldScores(e_row: []f32, first: bool, m_run: *f32, l_run: *f32, acc: []f32) void {
    std.debug.assert(e_row.len >= 1);
    std.debug.assert(e_row.len <= tile);
    if (std.debug.runtime_safety) {
        for (e_row) |s| {
            std.debug.assert(std.math.isFinite(s));
        }
    }

    var m_tile = e_row[0];
    for (e_row[1..]) |s| {
        if (s > m_tile) {
            m_tile = s;
        }
    }

    if (first) {
        m_run.* = m_tile;
        l_run.* = 0;
        @memset(acc, 0);
    } else if (m_tile > m_run.*) {
        const c = std.math.exp(m_run.* - m_tile);
        for (acc) |*x| {
            x.* *= c;
        }

        l_run.* *= c;
        m_run.* = m_tile;
    }

    var l = l_run.*;
    for (e_row) |*s| {
        s.* = std.math.exp(s.* - m_run.*);
        l += s.*;
    }

    // The term at the maximum adds exp(0) = 1, and no term is negative. A
    // non-finite score breaks it, so only a safety build checks it.
    if (std.debug.runtime_safety) std.debug.assert(l >= 1);
    l_run.* = l;
}

/// Add the weighted V rows of one tile to the value sums of the block heads. Each V row widens
/// once for every head of the block.
inline fn valueTile(
    comptime E: type,
    blk: Block(E),
    tile_lo: usize,
    tile_n: usize,
    scores: *const [max_group][tile]f32,
) void {
    std.debug.assert(tile_n >= 1);
    std.debug.assert(tile_n <= tile);
    var row: [if (E == f32) 0 else max_head_dim]f32 = undefined;
    var t = tile_lo;
    while (t < tile_lo + tile_n) : (t += 1) {
        const v_off = t * blk.kv_stride + blk.kv_off;
        var d0: usize = 0;
        while (d0 < blk.head_dim) : (d0 += max_head_dim) {
            const dn = @min(blk.head_dim - d0, max_head_dim);
            const v_row: []const f32 = if (E == f32)
                blk.v_cache[v_off + d0 ..][0..dn]
            else wide: {
                widenRow(E, blk.v_cache[v_off + d0 ..][0..dn], row[0..dn]);
                break :wide row[0..dn];
            };

            for (0..blk.n) |g| {
                const w = scores[g][t - tile_lo];
                const acc_off = g * blk.rec_stride + d0;
                var d: usize = 0;
                while (d < dn) : (d += 1) {
                    blk.recs[acc_off + d] += w * v_row[d];
                }
            }
        }
    }
}

/// Expand one storage row into f32 with packed 8-lane converts, because a scalar widen in an
/// arithmetic loop costs a `vpinsrw` and a single-lane `vcvtph2ps` per element. `noinline` is
/// load-bearing: inlined, the optimizer forwards the stores and scalarizes the converts again.
noinline fn widenRow(comptime E: type, noalias src: []const E, noalias dst: []f32) void {
    comptime std.debug.assert(E == f16);
    std.debug.assert(src.len == dst.len);
    const W = 8;
    var i: usize = 0;
    while (i + W <= src.len) : (i += W) {
        const v: @Vector(W, E) = src[i..][0..W].*;
        const w: @Vector(W, f32) = @floatCast(v);
        dst[i..][0..W].* = w;
    }

    while (i < src.len) : (i += 1) {
        dst[i] = @floatCast(src[i]);
    }
}

// -- tests ------------------------------------------------------------------

test "attention at f16 tracks the f32 reference and repeats bitwise" {
    const n_heads: usize = 2;
    const n_kv_heads: usize = 1; // group_size 2 exercises the GQA share
    const head_dim: usize = 4;
    const t_len: usize = 4;
    const kv_len = t_len * n_kv_heads * head_dim;

    var prng = std.Random.DefaultPrng.init(0x5EEDA77);
    const r = prng.random();
    var q: [n_heads * head_dim]f32 = undefined;
    var k32: [kv_len]f32 = undefined;
    var v32: [kv_len]f32 = undefined;
    for (&q) |*x| {
        x.* = r.float(f32) * 2.0 - 1.0;
    }

    for (&k32) |*x| {
        x.* = r.float(f32) * 2.0 - 1.0;
    }

    for (&v32) |*x| {
        x.* = r.float(f32) * 2.0 - 1.0;
    }

    // The f16 run reads the same values at storage precision, so the measured
    // gap is the element type alone.
    var k16: [kv_len]f16 = undefined;
    var v16: [kv_len]f16 = undefined;
    for (k32, 0..) |x, i| {
        k16[i] = @floatCast(x);
    }

    for (v32, 0..) |x, i| {
        v16[i] = @floatCast(x);
    }

    var parts: [attn_cpu.partialLen(n_heads, head_dim)]f32 = undefined;
    var out32: [n_heads * head_dim]f32 = undefined;
    var out16: [n_heads * head_dim]f32 = undefined;
    var out16_repeat: [n_heads * head_dim]f32 = undefined;
    attentionRowTyped(f32, &q, n_heads, head_dim, &k32, &v32, n_kv_heads, t_len, &parts, &out32);
    attentionRowTyped(f16, &q, n_heads, head_dim, &k16, &v16, n_kv_heads, t_len, &parts, &out16);
    attentionRowTyped(
        f16,
        &q,
        n_heads,
        head_dim,
        &k16,
        &v16,
        n_kv_heads,
        t_len,
        &parts,
        &out16_repeat,
    );

    var rel_max: f32 = 0;
    for (out32, out16) |a, b| {
        const denom = @max(@abs(a), 1.0e-2); // the outputs are averages of unit-scale values
        rel_max = @max(rel_max, @abs(a - b) / denom);
    }

    // This fixture measures 7.4e-4, so a regression must grow the error tenfold to trip.
    try std.testing.expect(rel_max < 1.0e-2);

    // Same inputs, same order, same bits: the narrower store does not cost
    // determinism.
    try std.testing.expectEqualSlices(f32, &out16, &out16_repeat);
}

const attention_ref = @import("attention_ref.zig");
const AttnShape = attention_ref.AttnShape;
const Lead = attention_ref.Lead;
const cpu_tile = attention_ref.cpu_tile;
const fillAttention = attention_ref.fillAttention;

fn expectRowNearF64(
    comptime E: type,
    r: std.Random,
    shape: AttnShape,
    t_len: usize,
    leads: []const Lead,
    with_oracle: bool,
) !void {
    try attention_ref.expectRowNearF64(@This(), E, r, shape, t_len, leads, with_oracle);
}

fn expectPartMatchesSingleHeads(
    comptime E: type,
    r: std.Random,
    shape: AttnShape,
    leads: []const Lead,
    sink_t: usize,
    t_lo: usize,
    t_hi: usize,
    h_lo: usize,
    h_hi: usize,
) !void {
    try attention_ref.expectPartMatchesSingleHeads(
        @This(),
        E,
        r,
        shape,
        leads,
        sink_t,
        t_lo,
        t_hi,
        h_lo,
        h_hi,
    );
}

test "attention row: the part row tracks the f64 reference across tile and part edges" {
    const T = cpu_tile;
    const depths = [_]usize{ 1, 7, T - 1, T, T + 1, 2 * T, 16 * T, 16 * T + 1, 4 * T + 3 };
    var prng = std.Random.DefaultPrng.init(0xA770_0001);
    const r = prng.random();
    // The deep rows take few and narrow heads, so the test stays short in Debug.
    // The widest head spans 3 tiles in 3 parts, so it crosses two tile and two part edges.
    inline for (.{ f32, f16 }) |E| {
        for (depths) |t_len| {
            try expectRowNearF64(
                E,
                r,
                .{ .n_heads = 2, .n_kv_heads = 1, .head_dim = 8 },
                t_len,
                &.{},
                true,
            );
        }

        // The widest registered head, and a group of 3 with an odd head count.
        try expectRowNearF64(
            E,
            r,
            .{ .n_heads = 8, .n_kv_heads = 2, .head_dim = 256 },
            2 * T + 1,
            &.{},
            true,
        );
        try expectRowNearF64(
            E,
            r,
            .{ .n_heads = 3, .n_kv_heads = 1, .head_dim = 8 },
            16 * T + 1,
            &.{},
            true,
        );
    }
}

test "attention row: a tail head width and a head over the stack row track the f64 reference" {
    // At width 20 the f16 widening runs two 8-lane chunks and a tail of 4. At
    // width 300 the dot walks the stack row in two chunks, and the second
    // chunk continues the accumulator.
    var prng = std.Random.DefaultPrng.init(0xA770_0008);
    const r = prng.random();
    inline for (.{ f32, f16 }) |E| {
        try expectRowNearF64(
            E,
            r,
            .{ .n_heads = 3, .n_kv_heads = 1, .head_dim = 20 },
            cpu_tile + 5,
            &.{},
            true,
        );
        try expectRowNearF64(
            E,
            r,
            .{ .n_heads = 1, .n_kv_heads = 1, .head_dim = 300 },
            cpu_tile + 5,
            &.{},
            true,
        );
    }
}

test "attention row: eight seeded depths up to 8 tiles track the f64 reference" {
    const shapes = [_]AttnShape{
        .{ .n_heads = 8, .n_kv_heads = 2, .head_dim = 64 },
        .{ .n_heads = 8, .n_kv_heads = 2, .head_dim = 256 },
        .{ .n_heads = 9, .n_kv_heads = 3, .head_dim = 64 },
    };
    var prng = std.Random.DefaultPrng.init(0xA770_0002);
    const r = prng.random();
    // The shape cycles by 3 and the dtype by 2, so the 8 cases reach all 6 pairs.
    for (0..8) |i| {
        const t_len = 1 + r.uintLessThan(usize, 8 * cpu_tile);
        if (i % 2 == 0) {
            try expectRowNearF64(f32, r, shapes[i % 3], t_len, &.{}, false);
        } else {
            try expectRowNearF64(f16, r, shapes[i % 3], t_len, &.{}, false);
        }
    }
}

test "attention row: a sink, a ramp, and scores near 100 track the f64 reference" {
    // 34 tiles over 16 parts, so every part folds two or three tiles. The last
    // tile is short, and it still holds enough of the ramp to raise the maximum.
    const t_len = 34 * cpu_tile - 5;
    const shape: AttnShape = .{ .n_heads = 2, .n_kv_heads = 1, .head_dim = 8 };
    var prng = std.Random.DefaultPrng.init(0xA770_0003);
    const r = prng.random();
    inline for (.{ f32, f16 }) |E| {
        for ([_]Lead{ .sink, .ramp, .large }) |lead| {
            const leads = [_]Lead{lead} ** shape.n_heads;
            try expectRowNearF64(E, r, shape, t_len, &leads, true);
        }
    }
}

test "attention part: a head range gives each head the records of a single-head call" {
    const T = cpu_tile;
    const shape: AttnShape = .{ .n_heads = 8, .n_kv_heads = 2, .head_dim = 8 };
    // The ramp heads peak in the last tile, and the sink heads peak in the
    // first tile of the part.
    const leads = [_]Lead{ .ramp, .sink, .none, .large, .sink, .none, .ramp, .large };
    var prng = std.Random.DefaultPrng.init(0xA770_0004);
    const r = prng.random();
    inline for (.{ f32, f16 }) |E| {
        try expectPartMatchesSingleHeads(E, r, shape, &leads, T + 3, T, 5 * T + 17, 0, 8);
        // The range cuts both groups.
        try expectPartMatchesSingleHeads(E, r, shape, &leads, T + 3, T, 5 * T + 17, 1, 7);
    }
}

test "attention part: 10 heads in blocks of 8 and 2 give the records of single-head calls" {
    const shape: AttnShape = .{ .n_heads = 20, .n_kv_heads = 2, .head_dim = 8 };
    var leads = [_]Lead{.none} ** 20;
    leads[0] = .ramp;
    leads[7] = .sink;
    leads[8] = .ramp;
    leads[9] = .large;
    leads[12] = .sink;
    var prng = std.Random.DefaultPrng.init(0xA770_0005);
    const r = prng.random();
    inline for (.{ f32, f16 }) |E| {
        try expectPartMatchesSingleHeads(E, r, shape, &leads, 0, 0, 3 * cpu_tile + 5, 0, 20);
    }
}

test "attention part: the naive records of a fixed case match the hash on record" {
    // The single-function part kernel minted this hash. A new hash means the reference bits moved.
    const hash_on_record: u64 = 0xa24327fa963fdaab;
    const T = cpu_tile;
    // Width 300 runs two chunks and an f16 tail. The ramp raises the maximum in the second tile.
    const shape: AttnShape = .{ .n_heads = 3, .n_kv_heads = 1, .head_dim = 300 };
    const leads = [_]Lead{ .ramp, .sink, .none };
    const t_lo = 5;
    const t_hi = T + 9;
    const hd = shape.head_dim;
    const rec_len = attn_cpu.recordElems(hd);
    const rec_stride = attn_cpu.recordStride(hd);
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xA770_0009);
    const r = prng.random();
    var hasher = std.hash.Wyhash.init(0);
    inline for (.{ f32, f16 }) |E| {
        const q = try gpa.alloc(f32, shape.n_heads * hd);
        defer gpa.free(q);

        const k = try gpa.alloc(E, t_hi * hd);
        defer gpa.free(k);

        const v = try gpa.alloc(E, t_hi * hd);
        defer gpa.free(v);

        const recs = try gpa.alloc(f32, shape.n_heads * rec_stride);
        defer gpa.free(recs);

        fillAttention(E, r, shape, t_hi, &leads, t_lo + 2, q, k, v);
        attentionPartTyped(E, q, 0, 3, 3, hd, k, v, 1, t_lo, t_hi, recs, rec_stride);
        for (0..shape.n_heads) |h| {
            hasher.update(std.mem.sliceAsBytes(recs[h * rec_stride ..][0..rec_len]));
        }
    }

    try std.testing.expectEqual(hash_on_record, hasher.final());
}

test "attention row: a repeated row and a row over a garbage partial buffer give the same bits" {
    const gpa = std.testing.allocator;
    const T = cpu_tile;
    const shape: AttnShape = .{ .n_heads = 8, .n_kv_heads = 2, .head_dim = 8 };
    const nh = shape.n_heads;
    const hd = shape.head_dim;
    var prng = std.Random.DefaultPrng.init(0xA770_0006);
    const r = prng.random();
    // Four parts leave 12 records per head unwritten. Seventeen tiles fill
    // every part, and the last part folds two tiles.
    inline for (.{ f32, f16 }) |E| {
        for ([_]usize{ 3 * T + 1, 16 * T + 1 }) |t_len| {
            const q = try gpa.alloc(f32, nh * hd);
            defer gpa.free(q);

            const k = try gpa.alloc(E, t_len * shape.n_kv_heads * hd);
            defer gpa.free(k);

            const v = try gpa.alloc(E, t_len * shape.n_kv_heads * hd);
            defer gpa.free(v);

            const parts_len = attn_cpu.partialLen(@intCast(nh), @intCast(hd));
            const parts = try gpa.alloc(f32, parts_len);
            defer gpa.free(parts);

            const out_first = try gpa.alloc(f32, nh * hd);
            defer gpa.free(out_first);

            const out_again = try gpa.alloc(f32, nh * hd);
            defer gpa.free(out_again);

            fillAttention(E, r, shape, t_len, &.{}, 0, q, k, v);

            @memset(parts, 0);
            attentionRowTyped(E, q, nh, hd, k, v, shape.n_kv_heads, t_len, parts, out_first);
            attentionRowTyped(E, q, nh, hd, k, v, shape.n_kv_heads, t_len, parts, out_again);
            try std.testing.expectEqualSlices(
                u8,
                std.mem.sliceAsBytes(out_first),
                std.mem.sliceAsBytes(out_again),
            );

            for (parts) |*x| {
                x.* = r.float(f32) * 200.0 - 100.0;
            }

            attentionRowTyped(E, q, nh, hd, k, v, shape.n_kv_heads, t_len, parts, out_again);
            try std.testing.expectEqualSlices(
                u8,
                std.mem.sliceAsBytes(out_first),
                std.mem.sliceAsBytes(out_again),
            );
        }
    }
}

test "attention merge: one part divides the value sums by the exponential sum" {
    const shape: AttnShape = .{ .n_heads = 8, .n_kv_heads = 2, .head_dim = 16 };
    const nh = shape.n_heads;
    const hd = shape.head_dim;
    const t_len = cpu_tile - 1;
    var q: [nh * hd]f32 = undefined;
    var k: [t_len * 2 * hd]f16 = undefined;
    var v: [t_len * 2 * hd]f16 = undefined;
    var parts: [attn_cpu.partialLen(nh, hd)]f32 = undefined;
    var out: [nh * hd]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0xA770_0007);
    fillAttention(f16, prng.random(), shape, t_len, &.{}, 0, &q, &k, &v);
    attentionRowTyped(f16, &q, nh, hd, &k, &v, shape.n_kv_heads, t_len, &parts, &out);
    try std.testing.expectEqual(@as(u32, 1), attn_cpu.partCount(t_len));
    for (0..nh) |h| {
        const rec = parts[attn_cpu.recordOffset(
            nh,
            hd,
            @intCast(h),
            0,
        )..][0..attn_cpu.recordElems(hd)];
        const inv_l = 1.0 / rec[hd + 1];
        for (rec[0..hd], out[h * hd ..][0..hd]) |a, o| {
            try std.testing.expectEqual(@as(u32, @bitCast(a * inv_l)), @as(u32, @bitCast(o)));
        }
    }
}
