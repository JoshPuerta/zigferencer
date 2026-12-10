//! The engram of the Qwen4 family: a hashed n-gram table that one layer adds to its state. The
//! functions keep no state and allocate nothing. The runner owns the token history and the conv
//! state, runs the linears and the norms, and reads the table entries. The table stays on the
//! host behind a mapped file, so these ops take the entries as decoded values.
//!
//! The n-gram ids of position t. The history holds the raw ids of the last `n - 1` positions,
//! oldest first, and starts as `n - 1` copies of `eos_id`:
//!
//!   s_0 = id_t,  s_1 = id_{t-1},  s_j = eos_id when s_{j-1} = eos_id, else id_{t-j}  (j >= 2)
//!
//! An `eos_id` ends a segment, so a position never reads an id across it. The current id can be
//! `eos_id`. A position before the sequence start reads `eos_id` from the start fill.
//!
//! The hash. For the order g in 2..n and the head h of that order, with k = (g - 2) * H_g + h:
//!
//!   mixed_g = (s_0 *% m_0) ^ (s_1 *% m_1) ^ ... ^ (s_{g-1} *% m_{g-1})     signed 64 bits
//!   index_k = offset_k + (mixed_g @mod size_k)
//!
//! The products wrap on purpose, as signed 64-bit integer products of the definition do. The
//! remainder takes the floor rule, so it is in [0, size_k) for a negative `mixed_g` too. For ids
//! below `vocab_size` and multipliers at most `maxInt(i64) / vocab_size`, no product wraps and
//! `mixed_g` is not negative. `Hash.validate` checks that bound on the header values.
//!
//! The gate and the conv of one row, with `rms` the formula of `naive.rmsnorm` per residual stream
//! of `d` values, `e` the 16 decoded entries in head order, and `H` the state of `S` streams:
//!
//!   1. Kn = rms(key . e, norm_key), V = value . e, Q = rms(H, norm_query)    (caller)
//!   2. g_s = (sum_j Kn[s*d + j] * Q[s*d + j]) / sqrt(d)                      `gatedValues`
//!   3. g_s = sign(g_s) * sqrt(max(|g_s|, 1e-6))
//!   4. G[s*d + j] = sigmoid(g_s) * V[j]
//!   5. Gn = rms(G, norm_conv)                                                (caller)
//!   6. c[i] = sum_k w[i*K + k] * Gn_{t - dil * (K - 1 - k)}[i]               `addShortConv`
//!   7. P[i] = G[i] + silu(c[i]), then H[i] = H[i] + P[i]                     (caller adds)
//!
//! Order. Step 2 adds in ascending j from zero. Step 6 adds the taps in ascending k from zero,
//! the order of `gdn.convStep`. The conv state holds the last `dil * (K - 1)` inputs of each
//! channel: slot r of channel i is `conv_state[r * channels + i]`, slot 0 the oldest, and it starts
//! at zero. Tap k reads slot `k * dil`, and tap `K - 1` the current input, so the conv is causal.
//! `silu(x) = x * sigmoid(x)` and `sigmoid(x) = 1 / (1 + exp(-x))`, the forms of `gdn.zig`.
//!
//! Entry bytes. Entry i of the table starts at byte `i * entryBytes(dtype, width)` of the table
//! data. An entry holds whole quant blocks, so an entry boundary is a block boundary.

const std = @import("std");
const dtype = @import("../core/dtype.zig");

const assert = std.debug.assert;

// -- types ------------------------------------------------------------------

/// The hash values of one engram layer, from the file header. Head k of the result reads
/// `head_offsets[k]` and `head_sizes[k]`, the heads of order 2 first.
pub const Hash = struct {
    /// One odd multiplier per n-gram position, so `multipliers.len` is the n-gram size.
    multipliers: []const i64,
    head_offsets: []const i64,
    head_sizes: []const i64,
    heads_per_ngram: u32,
    /// The id of the start fill and of the segment end.
    eos_id: u32,
    vocab_size: u32,
    /// The entries of the table: the sum of the head sizes, padded.
    table_entries: u64,

    pub const Error = error{EngramHashInvalid};

    pub fn ngramSize(self: Hash) usize {
        return self.multipliers.len;
    }

    pub fn headCount(self: Hash) usize {
        return (self.multipliers.len - 1) * self.heads_per_ngram;
    }

    /// Check the header values: the lengths, the heads packed in order inside the table, and the
    /// multiplier bound that keeps every product of an id below `vocab_size` from a wrap.
    pub fn validate(self: Hash) Error!void {
        if (self.multipliers.len < 2) return error.EngramHashInvalid;
        if (self.heads_per_ngram < 1) return error.EngramHashInvalid;
        if (self.vocab_size < 1 or self.eos_id >= self.vocab_size) return error.EngramHashInvalid;
        const heads = self.headCount();
        if (self.head_offsets.len != heads) return error.EngramHashInvalid;
        if (self.head_sizes.len != heads) return error.EngramHashInvalid;

        const product_max = @divTrunc(std.math.maxInt(i64), @as(i64, self.vocab_size));
        for (self.multipliers) |m| {
            if (m < 1 or m > product_max) return error.EngramHashInvalid;
        }

        var end: i64 = 0;
        for (self.head_offsets, self.head_sizes) |offset, size| {
            if (size < 1 or offset != end) return error.EngramHashInvalid;
            end = std.math.add(i64, offset, size) catch return error.EngramHashInvalid;
        }

        if (@as(u64, @intCast(end)) > self.table_entries) return error.EngramHashInvalid;
    }
};

// -- api --------------------------------------------------------------------

/// The n-gram ids of the position of `token`: `ids[j]` is `s_j` of the header.
pub fn ngramIds(hash: Hash, history: []const u32, token: u32, ids: []u32) void {
    const n = hash.ngramSize();
    assert(n >= 2);
    assert(history.len == n - 1);
    assert(ids.len == n);
    assert(token < hash.vocab_size);

    ids[0] = token;
    ids[1] = history[n - 2];
    for (2..n) |j| {
        ids[j] = if (ids[j - 1] == hash.eos_id) hash.eos_id else history[n - 1 - j];
    }

    for (ids) |id| {
        assert(id < hash.vocab_size);
    }
}

/// Drop the oldest id of `history` and append `token`, after the step of `token`.
pub fn advanceHistory(history: []u32, token: u32) void {
    assert(history.len >= 1);

    for (0..history.len - 1) |r| {
        history[r] = history[r + 1];
    }

    history[history.len - 1] = token;
}

/// The table index of each head for the n-gram ids `ids`, in head order.
pub fn entryIndexes(hash: Hash, ids: []const u32, out: []u64) void {
    const n = hash.ngramSize();
    assert(n >= 2);
    assert(ids.len == n);
    assert(out.len == hash.headCount());
    assert(hash.head_offsets.len == out.len);
    assert(hash.head_sizes.len == out.len);
    for (ids) |id| {
        assert(id < hash.vocab_size);
    }

    for (2..n + 1) |g| {
        var mixed: i64 = @as(i64, ids[0]) *% hash.multipliers[0];
        for (1..g) |j| {
            mixed ^= @as(i64, ids[j]) *% hash.multipliers[j];
        }

        for (0..hash.heads_per_ngram) |h| {
            const k = (g - 2) * hash.heads_per_ngram + h;
            const size = hash.head_sizes[k];
            assert(size >= 1);
            const rem = @mod(mixed, size);
            assert(rem >= 0);
            assert(rem < size);
            const index = hash.head_offsets[k] + rem;
            assert(index >= 0);
            out[k] = @intCast(index);
            assert(out[k] < hash.table_entries);
        }
    }
}

/// The bytes of one table entry of `width` values stored as `t`. The width must hold whole
/// blocks, so every entry starts at a block boundary.
pub fn entryBytes(t: dtype.GgmlType, width: u64) u64 {
    const block = dtype.blockSize(t);
    assert(block >= 1);
    assert(width >= block);
    assert(width % block == 0);

    return width / block * dtype.bytesPerBlock(t);
}

/// The byte offset of entry `index` inside the table data.
pub fn entryByteOffset(index: u64, entry_bytes: u64, table_entries: u64) u64 {
    assert(index < table_entries);
    assert(entry_bytes >= 1);

    return index * entry_bytes;
}

/// The bytes of entry `index` of a table of `t` entries of `width` values: every byte that a
/// lookup of the entry reads, and no other byte. An embedding row is an entry of the token table.
pub fn entryRange(data: []const u8, t: dtype.GgmlType, width: u64, index: u64) []const u8 {
    const entry_bytes = entryBytes(t, width);
    const table_entries = data.len / entry_bytes;
    const start = entryByteOffset(index, entry_bytes, table_entries);
    assert(start + entry_bytes <= data.len);

    return data[@intCast(start)..][0..@intCast(entry_bytes)];
}

/// Steps 2 to 4 of the header: `out[s*d + j] = sigmoid(g_s) * value[j]`, with `d = value.len`.
/// `key` and `query` are the normed key and query of every stream.
pub fn gatedValues(key: []const f32, query: []const f32, value: []const f32, out: []f32) void {
    const d = value.len;
    assert(d >= 1);
    assert(key.len % d == 0);
    assert(key.len >= d);
    assert(query.len == key.len);
    assert(out.len == key.len);

    const root_d = @sqrt(@as(f32, @floatFromInt(d)));
    for (0..key.len / d) |s| {
        var dot: f32 = 0;
        for (key[s * d ..][0..d], query[s * d ..][0..d]) |k, q| {
            dot += k * q;
        }

        const g = dot / root_d;
        assert(std.math.isFinite(g));
        const root = @sqrt(@max(@abs(g), 1e-6)) * std.math.sign(g);
        const gate = sigmoid(root);
        for (out[s * d ..][0..d], value) |*o, v| {
            o.* = gate * v;
        }
    }

    assertFinite(out);
}

/// Steps 6 and 7 of the header for one position: `out[i] += silu(c[i])`. `normed` is `Gn` of
/// the position, and the conv state advances by one position.
pub fn addShortConv(
    conv_w: []const f32,
    dilation: usize,
    conv_state: []f32,
    normed: []const f32,
    out: []f32,
) void {
    const channels = normed.len;
    assert(channels >= 1);
    assert(conv_w.len % channels == 0);
    const kernel = conv_w.len / channels;
    assert(kernel >= 2);
    assert(dilation >= 1);
    const slots = (kernel - 1) * dilation;
    assert(conv_state.len == slots * channels);
    assert(out.len == channels);

    for (0..channels) |i| {
        var acc: f32 = 0;
        for (0..kernel - 1) |k| {
            acc += conv_w[i * kernel + k] * conv_state[k * dilation * channels + i];
        }

        acc += conv_w[i * kernel + kernel - 1] * normed[i];

        for (0..slots - 1) |r| {
            conv_state[r * channels + i] = conv_state[(r + 1) * channels + i];
        }

        conv_state[(slots - 1) * channels + i] = normed[i];
        out[i] = out[i] + acc * sigmoid(acc);
    }

    assertFinite(out);
}

// -- helpers ----------------------------------------------------------------

fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn assertFinite(x: []const f32) void {
    if (!std.debug.runtime_safety) return;
    for (x) |v| {
        assert(std.math.isFinite(v));
    }
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const gdn = @import("gdn.zig");
const naive = @import("naive.zig");
const prop = @import("../core/utils/prop.zig");
const Tensor = @import("../core/tensor.zig").Tensor;

/// The hash of the Qwen4-35B-A3B file: the header keys `qwen4exp.ple.layer_multipliers`,
/// `.head_offsets`, `.head_vocab_sizes`, `.eos_token_id`, the vocabulary, and the entry count of
/// `per_layer_token_embd.weight`. The reference formula gives the same values.
const qwen4_multipliers = [3]i64{ 23703573157769, 20109073645365, 8052911324071 };
const qwen4_head_offsets = [16]i64{
    0,        10000019, 20000098,  30000201,  40000322,  50000461,  60000602,  70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
};
const qwen4_head_sizes = [16]i64{
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
};
const qwen4_hash: Hash = .{
    .multipliers = &qwen4_multipliers,
    .head_offsets = &qwen4_head_offsets,
    .head_sizes = &qwen4_head_sizes,
    .heads_per_ngram = 8,
    .eos_id = 248044,
    .vocab_size = 248320,
    .table_entries = 160003584,
};

/// One token sequence and the indexes of each of its positions, from the reference formula
/// (`Qwen4MoeTextNGramEmbedding` of the reference model code) with a start history of `eos_id`.
const Golden = struct { tokens: []const u32, indexes: []const [16]u64 };

const golden_start: Golden = .{ .tokens = &.{ 9707, 11, 1879 }, .indexes = &.{
    .{
        3759915,  10772454, 21318655,  34880915,  41145073,  52748765,  67589494,  72350923,
        87531061, 97761344, 107615620, 117288475, 127746522, 135470464, 146917604, 150053842,
    },
    .{
        320016,   19666582, 25340825,  33572389,  43068975,  59758013,  65041150,  74974686,
        85778204, 92765055, 101523920, 113709963, 125313089, 138066346, 149137929, 154534283,
    },
    .{
        1493539,  13961334, 29850523,  39605645,  49650693,  51895832,  63703312,  76852533,
        89714991, 98277137, 104443735, 113326305, 121960922, 130454388, 147128418, 156109795,
    },
} };

const golden_eos: Golden = .{ .tokens = &.{ 100, 200, 248044, 300, 400, 500 }, .indexes = &.{
    .{
        5545709,  16755459, 21749681,  38186478,  46929569,  58784278,  66626256,  72945455,
        84194063, 90471018, 108727164, 114620943, 120107982, 131727335, 144452681, 158008348,
    },
    .{
        9161226,  10874921, 21696390,  37363563,  43074319,  54822811,  69356256,  76944837,
        86708186, 94898697, 108087614, 112023112, 126171526, 132447402, 147340122, 152926290,
    },
    .{
        4505496,  13717337, 29918204,  39011895,  46199384,  51571741,  66164352,  71593516,
        80128175, 99600651, 103410485, 119811995, 128263841, 134409127, 141075037, 159968759,
    },
    .{
        5482973,  16544280, 29394636,  36691663,  46267907,  57102384,  60626003,  76677760,
        85435936, 96918038, 100809404, 111921992, 124372763, 134705060, 145375593, 150485434,
    },
    .{
        1573542,  12684371, 23428150,  34098294,  44864684,  54955904,  66355919,  77498558,
        88369940, 94019979, 109545391, 110912199, 121624717, 133588354, 144549665, 154223467,
    },
    .{
        8769410,  11267780, 22576663,  33674415,  44871653,  55010945,  67088168,  78719327,
        87753331, 97749853, 107814507, 117861405, 121276600, 138077400, 142073613, 153247546,
    },
} };

fn expectGolden(golden: Golden) !void {
    var history = [2]u32{ qwen4_hash.eos_id, qwen4_hash.eos_id };
    for (golden.tokens, golden.indexes) |token, want| {
        var ids: [3]u32 = undefined;
        ngramIds(qwen4_hash, &history, token, &ids);
        var got: [16]u64 = undefined;
        entryIndexes(qwen4_hash, &ids, &got);
        try testing.expectEqualSlices(u64, &want, &got);
        advanceHistory(&history, token);
    }
}

test "the indexes of two sequences equal the reference formula" {
    try qwen4_hash.validate();
    try expectGolden(golden_start);
    try expectGolden(golden_eos);
}

test "a sequence shorter than the n-gram reads eos_id before its start" {
    const eos = qwen4_hash.eos_id;
    var history = [2]u32{ eos, eos };
    var ids: [3]u32 = undefined;
    ngramIds(qwen4_hash, &history, 5, &ids);
    try testing.expectEqualSlices(u32, &.{ 5, eos, eos }, &ids);

    advanceHistory(&history, 5);
    ngramIds(qwen4_hash, &history, 6, &ids);
    try testing.expectEqualSlices(u32, &.{ 6, 5, eos }, &ids);

    advanceHistory(&history, 6);
    ngramIds(qwen4_hash, &history, 7, &ids);
    try testing.expectEqualSlices(u32, &.{ 7, 6, 5 }, &ids);

    // An eos_id at t - 1 hides t - 2, and an eos_id at t is a token like any other.
    history = .{ 9, eos };
    ngramIds(qwen4_hash, &history, eos, &ids);
    try testing.expectEqualSlices(u32, &.{ eos, eos, eos }, &ids);
}

test "the remainder takes the floor rule for a negative mixed value" {
    // Out of the model domain: 3 * (2^62 + 1) wraps to a negative product. The indexes come from
    // the reference formula with the floor remainder. The truncated rule gives other values.
    const multipliers = [3]i64{ (1 << 62) + 1, 7, 3 };
    var hash = qwen4_hash;
    hash.multipliers = &multipliers;
    try testing.expectError(error.EngramHashInvalid, hash.validate());

    var got: [16]u64 = undefined;
    entryIndexes(hash, &.{ 3, 5, 1 }, &got);
    try testing.expectEqualSlices(u64, &.{
        9399003,  14344707, 29353394,  38246620,  47257221,  58636167,  69202924,  71051968,
        87529990, 94076510, 103794763, 117060759, 126250520, 136937327, 145158549, 159023840,
    }, &got);
}

test "validate refuses a broken header" {
    var hash = qwen4_hash;
    hash.table_entries = 160003085;
    try testing.expectError(error.EngramHashInvalid, hash.validate());

    var offsets = qwen4_head_offsets;
    offsets[3] -= 1;
    hash = qwen4_hash;
    hash.head_offsets = &offsets;
    try testing.expectError(error.EngramHashInvalid, hash.validate());

    hash = qwen4_hash;
    hash.eos_id = hash.vocab_size;
    try testing.expectError(error.EngramHashInvalid, hash.validate());
}

fn checkIndexBound(_: void, seed: u64) anyerror!void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const eos = qwen4_hash.eos_id;
    var history = [2]u32{ eos, eos };
    for (0..32) |_| {
        // Every eighth token is eos_id, so the segment rule runs too.
        const token = if (r.uintLessThan(u32, 8) == 0) eos else r.uintLessThan(u32, 248320);
        var ids: [3]u32 = undefined;
        ngramIds(qwen4_hash, &history, token, &ids);
        var got: [16]u64 = undefined;
        entryIndexes(qwen4_hash, &ids, &got);
        for (got, qwen4_head_offsets, qwen4_head_sizes) |index, offset, size| {
            try testing.expect(index >= @as(u64, @intCast(offset)));
            try testing.expect(index < @as(u64, @intCast(offset + size)));
            try testing.expect(index < qwen4_hash.table_entries);
        }

        advanceHistory(&history, token);
    }
}

test "property: every index is inside its head and below the entry count" {
    const opts: prop.Options = .{ .site = 0xE6_0001, .cases = 256 };
    try prop.forAll(opts, {}, u64, prop.genSeed(void), checkIndexBound);
}

test "gatedValues: 3 streams of 4 by hand" {
    // d = 4, so the divisor is 2. Stream 0: dot 8, g = 4, root 2. Stream 1: dot 0, the gate is
    // sigmoid(0) = 0.5 exactly. Stream 2: dot -2, g = -1, root -1.
    const key = [_]f32{ 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0 };
    const query = [_]f32{ 2, 2, 2, 2, 0, 3, 3, 3, -1, -1, 5, 5 };
    const value = [_]f32{ 1, -2, 0.5, 4 };
    var out: [12]f32 = undefined;
    gatedValues(&key, &query, &value, &out);

    const gates = [3]f64{ 1 / (1 + @exp(@as(f64, -2))), 0.5, 1 / (1 + @exp(@as(f64, 1))) };
    for (0..3) |s| {
        for (0..4) |j| {
            const want = gates[s] * value[j];
            try testing.expectApproxEqAbs(want, @as(f64, out[s * 4 + j]), 2e-7 * @abs(want));
        }
    }

    try testing.expectEqualSlices(f32, &.{ 0.5, -1, 0.25, 2 }, out[4..8]);
}

test "gatedValues: a dot below 1e-6 keeps its sign through the root" {
    // g = 1e-8 / 2 lifts to sqrt(1e-6) = 1e-3, and the negative dot to -1e-3.
    const value = [_]f32{ 1, 1 };
    var out: [4]f32 = undefined;
    gatedValues(&.{ 1e-8, 0, -1e-8, 0 }, &.{ 1, 0, 1, 0 }, &value, &out);
    const lift: f32 = @sqrt(@as(f32, 1e-6));
    try testing.expectEqual(sigmoid(lift), out[0]);
    try testing.expectEqual(sigmoid(-lift), out[2]);
}

test "addShortConv: dilation 3 by hand, zero before the start" {
    // One channel, taps (1, 2, 3, 4) on the positions t - 9, t - 6, t - 3, t.
    const w = [_]f32{ 1, 2, 3, 4 };
    var state = [_]f32{0} ** 9;
    var conv: [12]f64 = undefined;
    for (0..12) |t| {
        const x: f32 = @floatFromInt(t + 1);
        var out = [_]f32{0};
        addShortConv(&w, 3, &state, &.{x}, &out);
        var c: f64 = 4 * @as(f64, x);
        if (t >= 3) {
            c += 3 * @as(f64, @floatFromInt(t - 2));
        }

        if (t >= 6) {
            c += 2 * @as(f64, @floatFromInt(t - 5));
        }

        if (t >= 9) {
            c += 1 * @as(f64, @floatFromInt(t - 8));
        }

        conv[t] = c;
        const want = c / (1 + @exp(-c));
        try testing.expectApproxEqAbs(want, @as(f64, out[0]), 4e-7 * want);
    }

    try testing.expectEqual(@as(f64, 4 * 12 + 3 * 9 + 2 * 6 + 1 * 3), conv[11]);
    // The state holds the last 9 inputs, oldest first.
    try testing.expectEqualSlices(f32, &.{ 4, 5, 6, 7, 8, 9, 10, 11, 12 }, &state);
}

test "addShortConv is causal: a change at one position moves no earlier output" {
    var prng = std.Random.DefaultPrng.init(0xE6_0002);
    const r = prng.random();
    const channels = 5;
    const steps = 24;
    var w: [4 * channels]f32 = undefined;
    var xs: [steps][channels]f32 = undefined;
    for (&w) |*v| {
        v.* = r.float(f32) * 2 - 1;
    }

    for (&xs) |*row| {
        for (row) |*v| {
            v.* = r.float(f32) * 2 - 1;
        }
    }

    var outs: [2][steps][channels]f32 = undefined;
    for (0..2) |run| {
        var state = [_]f32{0} ** (9 * channels);
        for (0..steps) |t| {
            var x = xs[t];
            if (run == 1 and t == 13) {
                x[2] += 0.5;
            }

            outs[run][t] = .{0} ** channels;
            addShortConv(&w, 3, &state, &x, &outs[run][t]);
        }
    }

    for (0..steps) |t| {
        const same = std.mem.eql(f32, &outs[0][t], &outs[1][t]);
        // Channel 2 of position 13 reaches the positions 13, 16, 19, 22 alone.
        const reached = t >= 13 and (t - 13) % 3 == 0 and (t - 13) / 3 < 4;
        try testing.expectEqual(!reached, same);
    }
}

test "the conv is gdn.convStep on each residue class of positions mod 3" {
    var prng = std.Random.DefaultPrng.init(0xE6_0003);
    const r = prng.random();
    // A GDN geometry of 6 conv channels: 1 key head and 1 value head of 2.
    const d: gdn.Dims = .{ .n_k_heads = 1, .n_v_heads = 1, .head_dim = 2, .conv_kernel = 4 };
    const channels = d.convDim();
    var w: [4 * 6]f32 = undefined;
    for (&w) |*v| {
        v.* = r.float(f32) * 2 - 1;
    }

    var state = [_]f32{0} ** (9 * 6);
    var class_states = [_][3 * 6]f32{.{0} ** (3 * 6)} ** 3;
    for (0..20) |t| {
        var x: [6]f32 = undefined;
        for (&x) |*v| {
            v.* = r.float(f32) * 4 - 2;
        }

        var out = [_]f32{0} ** 6;
        addShortConv(&w, 3, &state, &x, &out);

        var pre = x;
        gdn.convStep(d, &w, &class_states[t % 3], &pre, 0, channels);
        for (pre, out) |c, got| {
            try testing.expectEqual(0 + c * sigmoid(c), got);
        }
    }
}

/// Entries 3759915 and 150053842 of `per_layer_token_embd.weight` (IQ4_NL) of the Qwen4-35B-A3B
/// UD-Q4_K_XL file, shard 2, and the same entries of `ngram_embedding` (BF16) of the checkpoint
/// `Qwen/Qwen4-35B-A3B` (shard 3 row 9831, shard 120 row 50482). Both give the Apache-2.0 license.
const file_entries = [2][72]u8{ .{
    0x07, 0x1f, 0xa7, 0xb7, 0x55, 0xcc, 0x88, 0x98, 0xc4, 0x57, 0xbb, 0x79,
    0x09, 0xa8, 0x95, 0x65, 0x87, 0xa4, 0xe6, 0x9c, 0xef, 0x36, 0xe6, 0xd6,
    0x0e, 0x88, 0xc6, 0x9e, 0x4d, 0x92, 0xdc, 0xb6, 0xcd, 0x94, 0x0e, 0xc2,
    0x80, 0x9c, 0x29, 0x26, 0x8b, 0xca, 0xb4, 0x7a, 0xb7, 0x58, 0xb2, 0x1c,
    0x81, 0x35, 0xbb, 0x68, 0x08, 0x35, 0x59, 0x1f, 0xc7, 0x6b, 0x76, 0x78,
    0x68, 0xd8, 0x5c, 0x48, 0xa5, 0x78, 0xb9, 0x3c, 0x0c, 0x66, 0x86, 0x58,
}, .{
    0x59, 0x1c, 0x5b, 0x17, 0xa7, 0x84, 0x7b, 0x03, 0xea, 0x8d, 0x9b, 0x52,
    0x4c, 0xa4, 0x89, 0xbc, 0x2b, 0x5e, 0xed, 0x1a, 0x56, 0x3b, 0x2a, 0xb9,
    0x06, 0x2e, 0x95, 0x8e, 0x52, 0x55, 0xec, 0xad, 0x88, 0xfd, 0x3e, 0xd9,
    0x2f, 0x9d, 0x88, 0xae, 0x67, 0xa1, 0x70, 0x3b, 0xd5, 0xe6, 0xba, 0xd7,
    0xf7, 0xab, 0x96, 0x97, 0x6b, 0xa5, 0x08, 0x9b, 0x96, 0xed, 0x5c, 0x8f,
    0xd2, 0x21, 0xc0, 0x35, 0x94, 0x8c, 0xe3, 0x02, 0x79, 0xd3, 0xa7, 0xcb,
} };
const reference_entries = [2][128]u16{ .{
    0xbd66, 0xbd77, 0xbe89, 0x3ead, 0xbb47, 0xbcb7, 0xbea2, 0xbd78, 0x3e94, 0x3dbb, 0x3dad, 0x3d09,
    0xbe8c, 0xbe66, 0xbd7c, 0xbeb6, 0x3e2a, 0x3e93, 0xbe83, 0x3ec1, 0xbc44, 0x3dfb, 0x3ec0, 0xbe5a,
    0x3e90, 0xbdb6, 0xbf5e, 0x3e18, 0x3d78, 0xbdef, 0x3cec, 0x3e53, 0xbefe, 0x3e03, 0x3db7, 0x3e03,
    0xbecf, 0x3aa1, 0x3df3, 0xbed0, 0xbe99, 0x3edb, 0xbe93, 0x3df8, 0xbea3, 0x3e84, 0xbee4, 0x3ed7,
    0xbec5, 0x3eab, 0xbec4, 0xbeae, 0x3f1d, 0xbcfc, 0xbe70, 0xbd99, 0x3e5d, 0xbd1e, 0xbea9, 0xbe35,
    0xbe73, 0xbd21, 0x3f23, 0xbe7b, 0xbd60, 0x3da3, 0xbe31, 0xbdec, 0x3e50, 0xbe01, 0x3cfc, 0xbca9,
    0x3eae, 0xbe7a, 0x3ee2, 0x3e04, 0xbe1e, 0x3b6d, 0xbc36, 0x3e16, 0x3ec4, 0x3eb3, 0x3c27, 0xbe66,
    0xbe3d, 0x3cd3, 0xbe21, 0x3e39, 0xbe40, 0x3edc, 0x3c6a, 0x3e9a, 0xbe13, 0x3da2, 0x3f15, 0x3e85,
    0xbdae, 0x3e8b, 0xbe22, 0x3d0e, 0x3d40, 0xbce8, 0x3ea9, 0x3cfa, 0xbe77, 0x3bdc, 0x3df9, 0x3eb5,
    0x3eb0, 0xbe42, 0xbe35, 0x3d0e, 0x3ed5, 0xbe06, 0xbdb4, 0xbd9a, 0xbe14, 0x3ee7, 0xbe64, 0xbec3,
    0x3e18, 0xbd9b, 0x3ea4, 0xbf03, 0xbf69, 0xbe37, 0x3d45, 0xbe75,
}, .{
    0x3e24, 0xbd3e, 0xbd7f, 0xbe6a, 0x3e2f, 0xbe8f, 0x3dcb, 0x3e90, 0x3e24, 0xbea4, 0x3e83, 0xbe4c,
    0x3d32, 0x3e47, 0x3e1d, 0x3ecc, 0xbe25, 0xbed6, 0x3dd7, 0x3cef, 0xbcd8, 0xbf0c, 0x3eb3, 0x3c19,
    0x3d05, 0xbdf8, 0xbe60, 0x3dab, 0x3c79, 0x3e41, 0xbec3, 0xbe18, 0xbd87, 0x3e11, 0x3dca, 0x3d02,
    0xbd8c, 0x3ea3, 0xbdfc, 0x3ea7, 0xbe84, 0xbdc7, 0x3e23, 0x3e5e, 0x3bc5, 0x3e67, 0x3e90, 0x3d81,
    0xbe03, 0xbe4f, 0xbe8c, 0x3df5, 0xbeda, 0xbe85, 0x3d42, 0x3c7b, 0xbe11, 0xbdcc, 0x3e8e, 0x3da8,
    0x3ba0, 0x3ed1, 0xbe56, 0x3e5e, 0xbc0f, 0xbee0, 0x3d71, 0x3ef9, 0x3f27, 0xbe36, 0x3e18, 0x3de9,
    0xbe1e, 0x3d5f, 0x3cc2, 0xbe39, 0x3daf, 0x3d45, 0xbe28, 0x3e15, 0xbcf5, 0xbe11, 0x3df9, 0xbe01,
    0x3d98, 0x3e98, 0xbeb4, 0xbedb, 0xbe26, 0xbec4, 0xbf19, 0xbdfd, 0xbd32, 0xbd2d, 0x3df0, 0xbddd,
    0x3d8c, 0xbe6f, 0xbe2c, 0xbec3, 0x3e90, 0x3eae, 0x3ee9, 0x3e0b, 0x3e34, 0xbe46, 0x3e74, 0x3e99,
    0xbd33, 0x3e74, 0x3d21, 0xbe13, 0xbd74, 0xbea2, 0x3df8, 0xbc05, 0xbe84, 0x3e95, 0xbe30, 0x3e58,
    0xbd5b, 0xbc84, 0xbe8f, 0x3ed7, 0x3d0d, 0xbe69, 0xbdd5, 0xbe3b,
} };

/// The root mean square of `a - reference` over the root mean square of `reference`.
fn relativeError(a: []const f32, reference: []const u16) f64 {
    var err: f64 = 0;
    var norm: f64 = 0;
    for (a, reference) |x, bits| {
        const y: f64 = @as(f32, @bitCast(@as(u32, bits) << 16));
        err += (x - y) * (x - y);
        norm += y * y;
    }

    return @sqrt(err / norm);
}

test "real bytes: the hash selects entries whose IQ4_NL decode matches the checkpoint rows" {
    // The first position of `golden_start` selects both entries, as head 0 and head 15.
    var ids: [3]u32 = undefined;
    ngramIds(qwen4_hash, &.{ qwen4_hash.eos_id, qwen4_hash.eos_id }, 9707, &ids);
    var indexes: [16]u64 = undefined;
    entryIndexes(qwen4_hash, &ids, &indexes);
    try testing.expectEqual(@as(u64, 3759915), indexes[0]);
    try testing.expectEqual(@as(u64, 150053842), indexes[15]);

    // 128 values are 4 blocks of 18 bytes, so entry i starts at byte 72 i of the table data.
    const entry_bytes = entryBytes(.iq4_nl, 128);
    try testing.expectEqual(@as(u64, 72), entry_bytes);
    const offset = entryByteOffset(indexes[0], entry_bytes, qwen4_hash.table_entries);
    try testing.expectEqual(@as(u64, 3759915 * 72), offset);
    try testing.expectEqual(@as(u64, 0), offset % 18);

    // The IQ4_NL error of the table is about 0.08 of the row. A wrong row gives about 1.4.
    var decoded: [2][128]f32 = undefined;
    for (&decoded, &file_entries) |*dst, *src| {
        naive.dequantIq4Nl(src, dst);
    }

    try testing.expect(relativeError(&decoded[0], &reference_entries[0]) < 0.12);
    try testing.expect(relativeError(&decoded[1], &reference_entries[1]) < 0.12);
    try testing.expect(relativeError(&decoded[0], &reference_entries[1]) > 0.8);
    try testing.expect(relativeError(&decoded[1], &reference_entries[0]) > 0.8);

    // The table lookup of the token embedding gives the same values for an IQ4_NL table.
    const table: Tensor = .{
        .dtype = .iq4_nl,
        .n_dims = 2,
        .shape = .{ 128, 2, 0, 0 },
        .byte_stride = .{ 0, 72, 0, 0 },
        .data = std.mem.sliceAsBytes(&file_entries),
    };
    var row: [128]f32 = undefined;
    naive.embedLookup(table, 1, 128, &row);
    const want = std.mem.sliceAsBytes(&decoded[1]);
    try testing.expectEqualSlices(u8, want, std.mem.sliceAsBytes(&row));
}

test "real bytes: a BF16 table gives the checkpoint rows bit for bit at 256 bytes an entry" {
    // 128 values of 2 bytes, so entry i starts at byte 256 i of the table data.
    const entry_bytes = entryBytes(.bf16, 128);
    try testing.expectEqual(@as(u64, 256), entry_bytes);
    const offset = entryByteOffset(150053842, entry_bytes, qwen4_hash.table_entries);
    try testing.expectEqual(@as(u64, 150053842 * 256), offset);
    try testing.expect(qwen4_hash.table_entries * entry_bytes == 40960917504);

    // The file stores each value little-endian. The f32 value has the 16 bits as its high half.
    var bytes: [2 * 256]u8 = undefined;
    var values: [2 * 128]f32 = undefined;
    for (reference_entries, 0..) |entry, row| {
        for (entry, 0..) |bits, v| {
            std.mem.writeInt(u16, bytes[row * 256 + 2 * v ..][0..2], bits, .little);
            values[row * 128 + v] = @bitCast(@as(u32, bits) << 16);
        }
    }

    const table: Tensor = .{
        .dtype = .bf16,
        .n_dims = 2,
        .shape = .{ 128, 2, 0, 0 },
        .byte_stride = .{ 256, 0, 0, 0 },
        .data = &bytes,
    };
    for (0..2) |row| {
        var got: [128]f32 = undefined;
        naive.embedLookup(table, @intCast(row), 128, &got);
        const want = std.mem.sliceAsBytes(values[row * 128 ..][0..128]);
        try testing.expectEqualSlices(u8, want, std.mem.sliceAsBytes(&got));
    }
}

test "entry_ranges_disjoint, entry_of_byte: the entry ranges of IQ4_NL and BF16 tile the table" {
    var bf16_bytes: [2 * 256]u8 = undefined;
    for (reference_entries, 0..) |entry, row| {
        for (entry, 0..) |bits, v| {
            std.mem.writeInt(u16, bf16_bytes[row * 256 + 2 * v ..][0..2], bits, .little);
        }
    }

    const tables = [_]struct { t: dtype.GgmlType, entry_bytes: usize, data: []const u8 }{
        .{ .t = .iq4_nl, .entry_bytes = 72, .data = std.mem.sliceAsBytes(&file_entries) },
        .{ .t = .bf16, .entry_bytes = 256, .data = &bf16_bytes },
    };
    for (tables) |table| {
        const n = table.data.len / table.entry_bytes;
        const whole: Tensor = .{
            .dtype = table.t,
            .n_dims = 2,
            .shape = .{ 128, @intCast(n), 0, 0 },
            .byte_stride = .{ @intCast(table.entry_bytes), 0, 0, 0 },
            .data = table.data,
        };
        var end: usize = @intFromPtr(table.data.ptr);
        for (0..n) |i| {
            const range = entryRange(table.data, table.t, 128, i);
            try testing.expectEqual(table.entry_bytes, range.len);
            try testing.expectEqual(end, @intFromPtr(range.ptr));
            end += range.len;

            // The range alone holds every byte of the lookup of its entry.
            var one = whole;
            one.shape[1] = 1;
            one.data = range;
            var want: [128]f32 = undefined;
            var got: [128]f32 = undefined;
            naive.embedLookup(whole, @intCast(i), 128, &want);
            naive.embedLookup(one, 0, 128, &got);
            const want_bytes = std.mem.sliceAsBytes(&want);
            try testing.expectEqualSlices(u8, want_bytes, std.mem.sliceAsBytes(&got));
        }
        try testing.expectEqual(@intFromPtr(table.data.ptr) + table.data.len, end);
    }
}

test "qwen4_table_bytes: the last entry range of the Qwen4 table ends at the end of the table" {
    // The ranges are pointer sums, so a table address with no memory behind it is enough.
    const tables = [_]struct { t: dtype.GgmlType, bytes: usize, entry_bytes: usize }{
        .{ .t = .iq4_nl, .bytes = 11520258048, .entry_bytes = 72 },
        .{ .t = .bf16, .bytes = 40960917504, .entry_bytes = 256 },
    };
    for (tables) |table| {
        const base: [*]const u8 = @ptrFromInt(1 << 32);
        const data = base[0..table.bytes];
        const last = entryRange(data, table.t, 128, qwen4_hash.table_entries - 1);
        try testing.expectEqual(table.entry_bytes, last.len);
        try testing.expectEqual(@intFromPtr(base) + table.bytes, @intFromPtr(last.ptr) + last.len);
    }
}
