//! The decodes of the Q4_K, Q5_K, IQ2_XXS, and IQ4_NL blocks, and their scalar linears. The
//! functions are pure: they keep no state and allocate nothing.
//!
//! Index maps. Each format maps an element index `i` to the bits that the element reads.
//! `q4kValue`, `q5kValue`, `iq2XxsLevel`, and `iq4NlValue` decode one element through that map. A
//! dequant walks the same map in runs: the elements of a run read consecutive bytes at one shift,
//! with one scale. The tests prove that a run gives the bits of the per-element form.
//!
//!   Q4_K     256 values in 144 bytes: f16 d | f16 dmin | scales[12] | qs[128]
//!            sub-block s = i / 32, its 6-bit scale sc and min m from `q4kScaleMin`
//!            q = nibble (i / 32) % 2 of qs[32 * (i / 64) + i % 32]
//!            value = d * sc * q - dmin * m
//!   Q5_K     256 values in 176 bytes: f16 d | f16 dmin | scales[12] | qh[32] | qs[128]
//!            sub-block, scale, min, and the low 4 bits of q at the places of Q4_K
//!            bit 4 of q = bit i / 32 of qh[i % 32], so q is in 0..31
//!            value = d * sc * q - dmin * m
//!   IQ2_XXS  256 values in 66 bytes: f16 d | 8 groups of 8 bytes
//!            group i / 32: 4 grid indices, then the u32 word w (4 sign fields of 7 bits, scale s)
//!            grid index byte (i % 32) / 8 of the group, magnitude i % 8 of its grid entry
//!            sign: bit i % 8 of ksign(field (i % 32) / 8 of w), a set bit is minus
//!            level = (2 * s + 1) * magnitude * sign, value = d * level / 8
//!   IQ4_NL   32 values in 18 bytes: f16 d | qs[16]
//!            value = d * iq4nl_levels[nibble i / 16 of qs[i % 16]]
//!
//! Exactness. `d` is an f16, so it has at most 11 significant bits. An IQ2_XXS level is at most
//! 31 * 43 = 1333 < 2^11 in magnitude, so `d * level` is exact in f32, and the division by 8 is
//! exact. An IQ4_NL level is at most 127 in magnitude, so `d * level` is exact. In Q4_K the
//! products `d * sc * q` (21 bits) and `dmin * m` (17 bits) are exact, and the subtraction rounds
//! once. Q5_K adds one bit to q, so `d * sc * q` holds 22 bits and stays exact. So each value has
//! one result in f32, whatever the order of the products.
//!
//! Linear. `out = input @ W.T`, as every linear of `naive.zig`. A linear decodes one block of one
//! output with the dequant, then adds `input[k] * value[k]` for k ascending into one sum per row.
//! So a linear equals the dequant then the dot, bit for bit. A batch decodes each block once for a
//! tile of rows, and each row keeps its own sum in the same order, so each row has the bits of a
//! one-row call.

const std = @import("std");
const dtype = @import("../core/dtype.zig");
const Tensor = @import("../core/tensor.zig").Tensor;

const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The 256 codes of the IQ2_XXS grid, ascending. They are format data: no rule of the format
/// generates them. Digit `j` of a code (2 bits at shift 2j) picks magnitude `j` of the entry.
/// The values come from `kgrid_2bit_256` in `ggml/src/ggml-quants.c` of llama.cpp (MIT license).
pub const iq2xxs_codes = [256]u16{
    0,     2,     5,     8,     10,    17,    20,    32,    34,    40,    42,    65,
    68,    80,    88,    97,    100,   128,   130,   138,   162,   257,   260,   272,
    277,   320,   388,   408,   512,   514,   546,   642,   1025,  1028,  1040,  1057,
    1060,  1088,  1090,  1096,  1120,  1153,  1156,  1168,  1188,  1280,  1282,  1288,
    1312,  1350,  1385,  1408,  1425,  1545,  1552,  1600,  1668,  1700,  2048,  2053,
    2056,  2068,  2088,  2113,  2116,  2128,  2130,  2184,  2308,  2368,  2562,  2580,
    4097,  4100,  4112,  4129,  4160,  4192,  4228,  4240,  4245,  4352,  4360,  4384,
    4432,  4442,  4480,  4644,  4677,  5120,  5128,  5152,  5157,  5193,  5248,  5400,
    5474,  5632,  5654,  6145,  6148,  6160,  6208,  6273,  6400,  6405,  6560,  6737,
    8192,  8194,  8202,  8260,  8289,  8320,  8322,  8489,  8520,  8704,  8706,  9217,
    9220,  9232,  9280,  9302,  9472,  9537,  9572,  9872,  10248, 10272, 10388, 10820,
    16385, 16388, 16400, 16408, 16417, 16420, 16448, 16456, 16470, 16480, 16513, 16516,
    16528, 16640, 16672, 16737, 16768, 16773, 16897, 16912, 16968, 16982, 17000, 17408,
    17416, 17440, 17536, 17561, 17682, 17700, 17920, 18433, 18436, 18448, 18496, 18501,
    18688, 18776, 18785, 18818, 19013, 19088, 20480, 20488, 20497, 20505, 20512, 20608,
    20616, 20740, 20802, 20900, 21137, 21648, 21650, 21770, 22017, 22100, 22528, 22545,
    22553, 22628, 22848, 23048, 24580, 24592, 24640, 24680, 24832, 24917, 25112, 25184,
    25600, 25605, 25872, 25874, 25988, 26690, 32768, 32770, 32778, 32833, 32898, 33028,
    33048, 33088, 33297, 33793, 33796, 33808, 33813, 33856, 33888, 34048, 34118, 34196,
    34313, 34368, 34400, 34818, 35076, 35345, 36868, 36880, 36900, 36928, 37025, 37142,
    37248, 37445, 37888, 37922, 37956, 38225, 39041, 39200, 40962, 41040, 41093, 41225,
    41472, 42008, 43088, 43268,
};

/// The magnitude of each code digit. Digit 3 does not occur. The values come from the IQ2_XXS
/// `grid_map` in `gguf-py/gguf/quants.py` of llama.cpp (MIT license).
const iq2xxs_magnitudes = [3]u8{ 8, 25, 43 };

/// The 256 grid entries of IQ2_XXS, made from the codes. Entry `k` holds the 8 magnitudes of the
/// 8 elements of a run.
pub const iq2xxs_grid: [256][8]u8 = blk: {
    // The codes are format data, so these properties catch a typo in one of them.
    @setEvalBranchQuota(256 * 8 * 8);
    var grid: [256][8]u8 = undefined;
    for (iq2xxs_codes, 0..) |code, k| {
        if (k > 0) assert(iq2xxs_codes[k - 1] < code);
        var ones: u32 = 0;
        for (0..8) |j| {
            const digit = (code >> (2 * j)) & 3;
            assert(digit < 3);
            if (digit == 1) {
                ones += 1;
            }

            grid[k][j] = iq2xxs_magnitudes[digit];
        }

        assert(ones % 2 == 0);
    }

    break :blk grid;
};

/// The 16 levels of IQ4_NL, ascending. They are format data, as the IQ2_XXS codes are. The values
/// come from `kvalues_iq4nl` in `ggml/src/ggml-common.h` of llama.cpp (MIT license).
pub const iq4nl_levels = [16]i8{
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

comptime {
    for (iq4nl_levels[1..], iq4nl_levels[0..15]) |high, low| {
        assert(low < high);
    }

    assert(iq4nl_levels[0] == -127);
    // The sign rule gives each field one sign byte of even parity, and the low 7 bits are the
    // field.
    for (0..128) |k| {
        const signs = ksign(@intCast(k));
        assert(signs % 128 == k);
        assert(@popCount(signs) % 2 == 0);
    }
}

/// A tile of batch rows shares one decode of each block. The tile bounds the sums on the stack.
const batch_tile: usize = 8;

/// The byte offsets of the fields of a Q4_K and a Q5_K superblock after the f16 pair `d`, `dmin`.
pub const kquant_scales_at = 4;
pub const q4k_qs_at = 16;
pub const q5k_qh_at = 16;
pub const q5k_qs_at = 48;

comptime {
    assert(q4k_qs_at + 128 == 144);
    assert(q5k_qh_at + 32 == q5k_qs_at);
    assert(q5k_qs_at + 128 == 176);
}

// -- types ------------------------------------------------------------------

/// The bytes of one block and the dequant of a run of blocks. The linears take it at comptime.
const BlockFormat = struct {
    values: usize,
    bytes: usize,
    dequant: fn ([]const u8, []f32) void,
};

const q4k_format: BlockFormat = .{ .values = 256, .bytes = 144, .dequant = dequantQ4K };
const q5k_format: BlockFormat = .{ .values = 256, .bytes = 176, .dequant = dequantQ5K };
const iq2xxs_format: BlockFormat = .{ .values = 256, .bytes = 66, .dequant = dequantIq2Xxs };
const iq4nl_format: BlockFormat = .{ .values = 32, .bytes = 18, .dequant = dequantIq4Nl };

/// The place of Q4_K element `i`: the qs byte, its nibble, and the sub-block of its scale pair.
pub const Q4KPlace = struct {
    qs_byte: u7,
    nibble: u1,
    sub_block: u3,
};

/// The place of Q5_K element `i`: the place of its low 4 bits and its scale pair, as in Q4_K,
/// and the qh byte and bit of its fifth bit.
pub const Q5KPlace = struct {
    low: Q4KPlace,
    qh_byte: u5,
    qh_bit: u3,
};

/// The 6-bit scale and min of one Q4_K sub-block.
pub const Q4KScaleMin = struct {
    scale: u6,
    min: u6,
};

/// The place of IQ2_XXS element `i`: its group, the grid index byte of the group, and the
/// position in the grid entry, which is also the sign bit.
const Iq2XxsPlace = struct {
    group: u3,
    grid_byte: u2,
    position: u3,
};

/// The place of IQ4_NL element `i`: the qs byte and its nibble.
const Iq4NlPlace = struct {
    byte: u4,
    nibble: u1,
};

// -- api: index maps ----------------------------------------------------------

/// The scale and min of Q4_K sub-block `s`. Sub-blocks 0..3 hold 6 bits in the low bits of
/// bytes `s` and `s + 4`. Sub-blocks 4..7 hold 4 low bits in a nibble of byte `s + 4` and 2 high
/// bits in the top bits of bytes `s - 4` and `s`.
pub fn q4kScaleMin(scales: *const [12]u8, s: u3) Q4KScaleMin {
    if (s < 4) {
        return .{ .scale = @truncate(scales[s]), .min = @truncate(scales[s + 4]) };
    }

    const low: u8 = scales[@as(usize, s) + 4];
    const low_scale: u6 = @truncate(low & 0x0F);
    const low_min: u6 = @truncate(low >> 4);
    const high_scale: u6 = @truncate(scales[s - 4] >> 6);
    const high_min: u6 = @truncate(scales[s] >> 6);
    return .{ .scale = low_scale | (high_scale << 4), .min = low_min | (high_min << 4) };
}

/// The place of Q4_K element `i`: nibble `(i / 32) % 2` of `qs[32 * (i / 64) + i % 32]`, and the
/// scale pair of sub-block `i / 32`.
pub fn q4kPlace(i: usize) Q4KPlace {
    assert(i < 256);

    return .{
        .qs_byte = @intCast(32 * (i / 64) + i % 32),
        .nibble = @intCast(i / 32 % 2),
        .sub_block = @intCast(i / 32),
    };
}

/// The place of Q5_K element `i`. The low 4 bits and the scale pair sit at the Q4_K place. The
/// fifth bit is bit `i / 32` of `qh[i % 32]`, so the 32 elements of a sub-block read one bit
/// position of all 32 qh bytes.
pub fn q5kPlace(i: usize) Q5KPlace {
    assert(i < 256);

    const place: Q5KPlace = .{
        .low = q4kPlace(i),
        .qh_byte = @intCast(i % 32),
        .qh_bit = @intCast(i / 32),
    };
    assert(place.qh_bit == place.low.sub_block);
    return place;
}

/// The value of Q4_K element `i` of one superblock.
pub fn q4kValue(block: *const [144]u8, i: usize) f32 {
    assert(i < 256);

    const place = q4kPlace(i);
    const pair = q4kScaleMin(block[kquant_scales_at..][0..12], place.sub_block);
    const qs = block[q4k_qs_at + @as(usize, place.qs_byte)];
    const q: u4 = @truncate(qs >> (@as(u3, place.nibble) * 4));
    return kquantCombine(block[0..4], pair, q);
}

/// The value of Q5_K element `i` of one superblock.
pub fn q5kValue(block: *const [176]u8, i: usize) f32 {
    assert(i < 256);

    const place = q5kPlace(i);
    const pair = q4kScaleMin(block[kquant_scales_at..][0..12], place.low.sub_block);
    const qs = block[q5k_qs_at + @as(usize, place.low.qs_byte)];
    const low: u4 = @truncate(qs >> (@as(u3, place.low.nibble) * 4));
    const high: u1 = @truncate(block[q5k_qh_at + @as(usize, place.qh_byte)] >> place.qh_bit);
    return kquantCombine(block[0..4], pair, @as(u5, low) | (@as(u5, high) << 4));
}

/// The integer level of IQ2_XXS element `i` of one block, `(2 * s + 1) * magnitude * sign`.
pub fn iq2XxsLevel(block: *const [66]u8, i: usize) i16 {
    assert(i < 256);

    const place = iq2XxsPlace(i);
    const group = block[2 + 8 * @as(usize, place.group) ..][0..8];
    const word = std.mem.readInt(u32, group[4..8], .little);
    const grid_index = group[place.grid_byte];
    const field: u7 = @truncate(word >> (@as(u5, place.grid_byte) * 7));
    const minus = (ksign(field) >> place.position) & 1 == 1;
    const level = iq2XxsLevelOf(word, iq2xxs_grid[grid_index][place.position], minus);
    assert(@abs(level) <= 1333);
    return level;
}

/// The value of IQ2_XXS element `i` of one block, `d * level / 8`, exact in f32.
pub fn iq2XxsValue(block: *const [66]u8, i: usize) f32 {
    return iq2XxsScaled(f16Scale(block[0..2]), iq2XxsLevel(block, i));
}

/// The value of IQ4_NL element `i` of one block, `d * level`, exact in f32.
pub fn iq4NlValue(block: *const [18]u8, i: usize) f32 {
    assert(i < 32);

    const place = iq4NlPlace(i);
    const code: u4 = @truncate(block[2 + @as(usize, place.byte)] >> (@as(u3, place.nibble) * 4));
    return f16Scale(block[0..2]) * @as(f32, @floatFromInt(iq4nl_levels[code]));
}

/// The sign byte of an IQ2_XXS sign field: the 7 stored signs and an 8th sign that makes the
/// count of minus signs even.
pub fn ksign(field: u7) u8 {
    const parity: u8 = @popCount(field) % 2;
    return @as(u8, field) + 128 * parity;
}

// -- api: dequant ---------------------------------------------------------------

/// Dequantize Q4_K superblocks (`src.len % 144 == 0`, `dst.len == (src.len / 144) * 256`). A run
/// is one sub-block: 32 consecutive qs bytes at one nibble.
pub fn dequantQ4K(src: []const u8, dst: []f32) void {
    assert(src.len % 144 == 0);
    assert(dst.len == src.len / 144 * 256);

    for (0..src.len / 144) |sb| {
        const block = src[sb * 144 ..][0..144];
        for (0..8) |s| {
            const first = q4kPlace(32 * s);
            const pair = q4kScaleMin(block[kquant_scales_at..][0..12], first.sub_block);
            const shift = @as(u3, first.nibble) * 4;
            const qs = block[q4k_qs_at + @as(usize, first.qs_byte) ..][0..32];
            for (dst[sb * 256 + 32 * s ..][0..32], qs) |*y, byte| {
                const q: u4 = @truncate(byte >> shift);
                y.* = kquantCombine(block[0..4], pair, q);
            }
        }
    }

    assertFinite(dst);
}

/// Dequantize Q5_K superblocks (`src.len % 176 == 0`, `dst.len == (src.len / 176) * 256`). A run
/// is one sub-block: 32 consecutive qs bytes at one nibble, and the 32 qh bytes at one bit.
pub fn dequantQ5K(src: []const u8, dst: []f32) void {
    assert(src.len % 176 == 0);
    assert(dst.len == src.len / 176 * 256);

    for (0..src.len / 176) |sb| {
        const block = src[sb * 176 ..][0..176];
        for (0..8) |s| {
            const first = q5kPlace(32 * s);
            assert(first.qh_byte == 0);
            const pair = q4kScaleMin(block[kquant_scales_at..][0..12], first.low.sub_block);
            const shift = @as(u3, first.low.nibble) * 4;
            const qs = block[q5k_qs_at + @as(usize, first.low.qs_byte) ..][0..32];
            const qh = block[q5k_qh_at..][0..32];
            for (dst[sb * 256 + 32 * s ..][0..32], qs, qh) |*y, low_byte, high_byte| {
                const low: u4 = @truncate(low_byte >> shift);
                const high: u1 = @truncate(high_byte >> first.qh_bit);
                y.* = kquantCombine(block[0..4], pair, @as(u5, low) | (@as(u5, high) << 4));
            }
        }
    }

    assertFinite(dst);
}

/// Dequantize IQ2_XXS blocks (`src.len % 66 == 0`, `dst.len == (src.len / 66) * 256`). A run is
/// the 8 elements of one grid index byte, with one grid entry and one sign byte.
pub fn dequantIq2Xxs(src: []const u8, dst: []f32) void {
    assert(src.len % 66 == 0);
    assert(dst.len == src.len / 66 * 256);

    for (0..src.len / 66) |blk| {
        const block = src[blk * 66 ..][0..66];
        const d = f16Scale(block[0..2]);
        for (0..32) |run| {
            const first = iq2XxsPlace(8 * run);
            assert(first.position == 0);
            const group = block[2 + 8 * @as(usize, first.group) ..][0..8];
            const word = std.mem.readInt(u32, group[4..8], .little);
            const field: u7 = @truncate(word >> (@as(u5, first.grid_byte) * 7));
            const signs = ksign(field);
            const entry = iq2xxs_grid[group[first.grid_byte]];
            for (dst[blk * 256 + 8 * run ..][0..8], entry, 0..) |*y, magnitude, j| {
                const minus = (signs >> @intCast(j)) & 1 == 1;
                y.* = iq2XxsScaled(d, iq2XxsLevelOf(word, magnitude, minus));
            }
        }
    }

    assertFinite(dst);
}

/// Dequantize IQ4_NL blocks (`src.len % 18 == 0`, `dst.len == (src.len / 18) * 32`). The two
/// runs are the 16 low nibbles, then the 16 high nibbles.
pub fn dequantIq4Nl(src: []const u8, dst: []f32) void {
    assert(src.len % 18 == 0);
    assert(dst.len == src.len / 18 * 32);

    for (0..src.len / 18) |blk| {
        const block = src[blk * 18 ..][0..18];
        const d = f16Scale(block[0..2]);
        for (0..2) |half| {
            const shift: u3 = @intCast(4 * half);
            for (dst[blk * 32 + 16 * half ..][0..16], block[2..18]) |*y, byte| {
                const code: u4 = @truncate(byte >> shift);
                y.* = d * @as(f32, @floatFromInt(iq4nl_levels[code]));
            }
        }
    }

    assertFinite(dst);
}

// -- api: linear ----------------------------------------------------------------

/// Linear layer with Q4_K weights, with `in / 256` superblocks per output.
pub fn linearF32Q4K(input: []const f32, weight: Tensor, out: []f32) void {
    assert(weight.dtype == .q4_k);
    assert(out.len >= weight.shape[1]);

    linearRows(q4k_format, input, weight, out, 1, out.len);
}

/// Batched linear with Q4_K weights. Each row has the bits of a `linearF32Q4K` call.
pub fn linearF32Q4KBatch(
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    assert(weight.dtype == .q4_k);

    linearRows(q4k_format, inputs, weight, outs, batch, out_stride);
}

/// Linear layer with Q5_K weights, with `in / 256` superblocks per output.
pub fn linearF32Q5K(input: []const f32, weight: Tensor, out: []f32) void {
    assert(weight.dtype == .q5_k);
    assert(out.len >= weight.shape[1]);

    linearRows(q5k_format, input, weight, out, 1, out.len);
}

/// Batched linear with Q5_K weights. Each row has the bits of a `linearF32Q5K` call.
pub fn linearF32Q5KBatch(
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    assert(weight.dtype == .q5_k);

    linearRows(q5k_format, inputs, weight, outs, batch, out_stride);
}

/// Linear layer with IQ2_XXS weights, with `in / 256` blocks per output.
pub fn linearF32Iq2Xxs(input: []const f32, weight: Tensor, out: []f32) void {
    assert(weight.dtype == .iq2_xxs);
    assert(out.len >= weight.shape[1]);

    linearRows(iq2xxs_format, input, weight, out, 1, out.len);
}

/// Batched linear with IQ2_XXS weights. Each row has the bits of a `linearF32Iq2Xxs` call.
pub fn linearF32Iq2XxsBatch(
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    assert(weight.dtype == .iq2_xxs);

    linearRows(iq2xxs_format, inputs, weight, outs, batch, out_stride);
}

/// Linear layer with IQ4_NL weights, with `in / 32` blocks per output.
pub fn linearF32Iq4Nl(input: []const f32, weight: Tensor, out: []f32) void {
    assert(weight.dtype == .iq4_nl);
    assert(out.len >= weight.shape[1]);

    linearRows(iq4nl_format, input, weight, out, 1, out.len);
}

/// Batched linear with IQ4_NL weights. Each row has the bits of a `linearF32Iq4Nl` call.
pub fn linearF32Iq4NlBatch(
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    assert(weight.dtype == .iq4_nl);

    linearRows(iq4nl_format, inputs, weight, outs, batch, out_stride);
}

// -- helpers --------------------------------------------------------------------

fn iq2XxsPlace(i: usize) Iq2XxsPlace {
    assert(i < 256);

    return .{
        .group = @intCast(i / 32),
        .grid_byte = @intCast(i % 32 / 8),
        .position = @intCast(i % 8),
    };
}

fn iq4NlPlace(i: usize) Iq4NlPlace {
    assert(i < 32);

    return .{ .byte = @intCast(i % 16), .nibble = @intCast(i / 16) };
}

/// The one expression of a Q4_K or Q5_K value from the f16 pair `d`, `dmin` at the head of the
/// block, so the per-element form and the runs give the same bits.
fn kquantCombine(head: *const [4]u8, pair: Q4KScaleMin, q: u5) f32 {
    const d = f16Scale(head[0..2]);
    const dmin = f16Scale(head[2..4]);
    const scale: f32 = @floatFromInt(pair.scale);
    const min: f32 = @floatFromInt(pair.min);
    return d * scale * @as(f32, @floatFromInt(q)) - dmin * min;
}

fn iq2XxsLevelOf(word: u32, magnitude: u8, minus: bool) i16 {
    assert(magnitude == 8 or magnitude == 25 or magnitude == 43);

    const odd: i16 = 2 * @as(i16, @intCast(word >> 28)) + 1;
    const level = odd * magnitude;
    return if (minus) -level else level;
}

fn iq2XxsScaled(d: f32, level: i16) f32 {
    return d * @as(f32, @floatFromInt(level)) * 0.125;
}

fn f16Scale(bytes: *const [2]u8) f32 {
    const half: f16 = @bitCast(std.mem.readInt(u16, bytes, .little));
    return half;
}

fn assertFinite(values: []const f32) void {
    if (!std.debug.runtime_safety) return;

    for (values) |v| {
        assert(std.math.isFinite(v));
    }
}

/// The rows of a batch against the outputs of one weight. Row b keeps one sum, and the sum adds
/// `input[k] * value[k]` for k ascending over every block of the output.
fn linearRows(
    comptime format: BlockFormat,
    inputs: []const f32,
    weight: Tensor,
    outs: []f32,
    batch: usize,
    out_stride: usize,
) void {
    assert(weight.n_dims == 2);
    assert(batch > 0);

    const in_features: usize = @intCast(weight.shape[0]);
    const out_features: usize = @intCast(weight.shape[1]);
    assert(in_features % format.values == 0);
    assert(inputs.len == batch * in_features);
    assert(out_stride >= out_features);
    assert(outs.len >= (batch - 1) * out_stride + out_features);

    const blocks = in_features / format.values;
    const output_bytes = blocks * format.bytes;
    assert(weight.data.len >= out_features * output_bytes);
    for (0..out_features) |j| {
        const output = weight.data[j * output_bytes ..][0..output_bytes];
        var tile_start: usize = 0;
        while (tile_start < batch) : (tile_start += batch_tile) {
            const rows = @min(batch_tile, batch - tile_start);
            var sums: [batch_tile]f32 = @splat(0);
            for (0..blocks) |blk| {
                var values: [format.values]f32 = undefined;
                format.dequant(output[blk * format.bytes ..][0..format.bytes], &values);
                for (sums[0..rows], 0..) |*sum, r| {
                    const row = tile_start + r;
                    const input = inputs[row * in_features + blk * format.values ..];
                    for (input[0..format.values], values) |x, v| {
                        sum.* += x * v;
                    }
                }
            }

            for (sums[0..rows], 0..) |sum, r| {
                outs[(tile_start + r) * out_stride + j] = sum;
            }
        }
    }

    for (0..batch) |b| {
        assertFinite(outs[b * out_stride ..][0..out_features]);
    }
}

// -- tests ------------------------------------------------------------------

/// Blocks 0 and 123457 of `blk.0.ffn_gate_up_exps.weight` (IQ2_XXS) of the Inkling-2-Mini
/// IQ2_M file. The scale nibbles of the 16 groups take the values 9 and 11 to 15. The file gives
/// the Apache-2.0 license in its `general.license` key, for these bytes and the next fixtures.
const iq2xxs_fixture = [132]u8{
    0x68, 0x0d, 0xaf, 0x0d, 0x9b, 0x03, 0x1a, 0xa8, 0x06, 0xe1, 0x0e, 0x02,
    0x1b, 0x91, 0x4c, 0xf7, 0x79, 0xc4, 0x49, 0x6d, 0xdc, 0x5b, 0x42, 0xed,
    0x61, 0xd8, 0x91, 0xa7, 0x35, 0x49, 0x58, 0xf3, 0xf6, 0xf6, 0xaa, 0xd3,
    0xf5, 0x4c, 0xec, 0xaf, 0x1f, 0xb2, 0xeb, 0x1e, 0x0e, 0xdd, 0xa0, 0xbf,
    0xa8, 0xd7, 0xaf, 0x2f, 0xcc, 0x17, 0xc7, 0x24, 0xf5, 0xb5, 0x97, 0x0b,
    0x55, 0x95, 0x8f, 0x89, 0xa7, 0x99, 0xec, 0x0c, 0x6b, 0x6c, 0x6e, 0x92,
    0xa6, 0x08, 0xf9, 0xc5, 0xae, 0x8f, 0xe2, 0x60, 0xa6, 0x2a, 0x62, 0xc5,
    0xd4, 0x9c, 0x15, 0x58, 0x72, 0xf8, 0x86, 0xde, 0x16, 0x7b, 0x59, 0x68,
    0xd0, 0xad, 0x24, 0xd9, 0x50, 0xf8, 0x7b, 0x22, 0xeb, 0x8b, 0x68, 0xb1,
    0x62, 0x87, 0xe1, 0x8a, 0x06, 0xfe, 0x08, 0xf3, 0x2f, 0x68, 0xf4, 0xfb,
    0x95, 0x78, 0x8c, 0x9b, 0x24, 0xf2, 0x4b, 0x0f, 0x78, 0xd7, 0x2f, 0xdc,
};

/// The integer levels of `iq2xxs_fixture`, value * 8 / d from the gguf-py `dequantize` of the
/// llama.cpp v1.1.0 tree, outside this file.
const iq2xxs_fixture_levels = [512]i16{
    232,   -1247, 232,   -232,  -232,  232,   725,   -725,  232,   232,   725,  725,
    -232,  232,   -232,  232,   232,   -232,  232,   -232,  -232,  725,   232,  -725,
    232,   1247,  232,   -232,  232,   232,   232,   -232,  200,   1075,  -625, -625,
    200,   200,   -200,  -200,  625,   -625,  -200,  -200,  200,   -200,  -200, -200,
    -200,  -1075, -625,  1075,  625,   -200,  -200,  -200,  -200,  -200,  200,  200,
    625,   -200,  200,   -625,  216,   -675,  216,   216,   216,   216,   -675, 216,
    1161,  -216,  216,   -216,  -216,  216,   -1161, 216,   -216,  -675,  -216, 216,
    216,   675,   216,   -1161, -216,  -216,  1161,  216,   216,   675,   -675, -216,
    248,   248,   248,   -248,  -775,  248,   -248,  -775,  775,   -775,  -248, 775,
    248,   -1333, -248,  775,   -775,  -1333, 248,   -248,  -1333, 775,   -248, -248,
    -248,  -775,  -248,  248,   -248,  -248,  775,   -248,  575,   184,   -989, -575,
    575,   -989,  -184,  575,   -989,  -184,  -184,  -184,  -184,  184,   -184, 989,
    575,   -184,  -575,  -575,  -575,  -575,  -575,  989,   184,   184,   184,  575,
    -184,  184,   575,   -184,  216,   216,   675,   216,   216,   -216,  675,  -1161,
    -1161, -216,  -1161, -216,  -1161, -216,  -216,  -216,  216,   -1161, 675,  675,
    216,   -216,  216,   216,   -216,  216,   -675,  -216,  -216,  -675,  216,  -1161,
    -184,  -989,  -184,  184,   184,   184,   -575,  575,   -184,  989,   184,  -184,
    575,   575,   -184,  -184,  184,   184,   -184,  184,   -184,  575,   -989, -575,
    -184,  -184,  -575,  -184,  575,   -184,  184,   -184,  -152,  -152,  -475, -152,
    817,   152,   152,   475,   -475,  -152,  152,   475,   -152,  152,   152,  -152,
    817,   -817,  -475,  -475,  -475,  152,   475,   152,   -475,  475,   -152, -817,
    475,   152,   -152,  475,   625,   -200,  -625,  625,   1075,  -1075, 625,  -200,
    -200,  200,   200,   200,   -200,  200,   1075,  200,   1075,  1075,  -200, 200,
    200,   -200,  -1075, -200,  -200,  -200,  -1075, -200,  625,   -200,  200,  -625,
    200,   -200,  -200,  200,   200,   -200,  625,   -625,  -200,  625,   -200, 1075,
    -200,  200,   -200,  625,   1075,  625,   200,   -625,  625,   625,   200,  -1075,
    -1075, -200,  1075,  -625,  625,   -625,  625,   200,   1161,  -1161, 216,  216,
    -216,  -216,  -216,  1161,  216,   1161,  216,   216,   -216,  -675,  -216, -675,
    -675,  -216,  216,   -216,  -675,  216,   216,   216,   675,   675,   -216, 675,
    -1161, -216,  -675,  216,   216,   675,   216,   216,   -675,  216,   -216, 216,
    -1161, -675,  675,   -675,  -216,  675,   -1161, -216,  216,   -216,  216,  216,
    -216,  675,   675,   216,   -216,  216,   216,   -216,  675,   1161,  -675, -216,
    -575,  -575,  575,   -989,  184,   -184,  -575,  -184,  -989,  -184,  -184, 184,
    -184,  184,   989,   989,   989,   -575,  575,   575,   184,   -575,  989,  184,
    -184,  -184,  575,   -184,  184,   575,   184,   -184,  1333,  -775,  -775, 248,
    1333,  775,   775,   248,   248,   1333,  -775,  -248,  -248,  -248,  -248, -775,
    -248,  -248,  248,   248,   775,   -775,  248,   -1333, 248,   248,   248,  -775,
    -248,  248,   248,   775,   -152,  817,   -152,  152,   -475,  475,   152,  -152,
    -152,  152,   152,   152,   -475,  -817,  -475,  152,   -152,  475,   152,  475,
    -152,  -475,  475,   -817,  475,   817,   -152,  -152,  -475,  152,   -817, 817,
    216,   675,   1161,  -216,  -216,  -675,  -216,  216,   216,   -216,  -216, -216,
    216,   -675,  675,   1161,  -675,  -216,  -1161, -216,  -216,  -216,  675,  216,
    -675,  216,   1161,  675,   216,   -216,  -216,  -216,
};

/// Blocks 0 and 765433 of `blk.3.ffn_down_exps.weight` (IQ4_NL) of the same file.
const iq4nl_fixture = [36]u8{
    0x8a, 0x91, 0x7b, 0x52, 0xa7, 0x8a, 0x50, 0x43, 0xab, 0xbc, 0x74, 0x5b,
    0xe7, 0xe5, 0xaa, 0x6b, 0x3b, 0xe5, 0x51, 0x90, 0x7d, 0x78, 0x98, 0x0d,
    0x8a, 0x7c, 0x8d, 0xb4, 0x9d, 0xd8, 0xb6, 0xd7, 0xb4, 0x7e, 0xd8, 0x8a,
};

/// The integer levels of `iq4nl_fixture`, value / d from the same gguf-py `dequantize`.
const iq4nl_fixture_levels = [64]i8{
    38,  -83, -10, 25,   -127, -65, 38, 53,  -49, 38,  -10, -35, 25,  38,  38,  -35,
    -10, -35, 25,  1,    -35,  -49, 25, 38,  -10, -35, 89,  89,  25,  -22, -65, 89,
    69,  1,   1,   69,   25,   53,  69, -49, 69,  1,   -22, -10, -49, 89,  1,   25,
    -10, -10, 13,  -127, 1,    -10, 1,  38,  13,  69,  38,  69,  38,  -10, 69,  1,
};

/// Superblocks 0 and 5 of token 1000 of `token_embd.weight` (Q4_K) of the same file. The high
/// bits of the scales of sub-blocks 4 to 7 are not zero in both blocks.
/// The tests of `linear_simd` read these bytes too.
pub const q4k_fixture = [288]u8{
    0x8c, 0x1d, 0x92, 0x2a, 0xeb, 0xff, 0xba, 0xe6, 0x9f, 0xff, 0xb5, 0x5e,
    0xcb, 0x0a, 0xaf, 0xaa, 0x86, 0x57, 0xb8, 0x7d, 0xc3, 0x77, 0xaa, 0x8c,
    0x63, 0xb7, 0x3c, 0x5b, 0x64, 0xdc, 0xaa, 0xbe, 0xb2, 0xda, 0x6b, 0xcc,
    0xb8, 0x01, 0xe0, 0xea, 0x29, 0xe2, 0x51, 0x4e, 0x9a, 0xa6, 0xb5, 0xe6,
    0x68, 0x77, 0x67, 0x47, 0xda, 0x18, 0x17, 0x57, 0x4e, 0x3a, 0xc0, 0xa9,
    0x8e, 0xab, 0xaa, 0xbd, 0x4b, 0x3d, 0xd8, 0x67, 0xa6, 0x56, 0x58, 0x57,
    0x85, 0xb6, 0xb7, 0x6e, 0xa7, 0xf3, 0x49, 0x02, 0x6b, 0xa5, 0x79, 0x97,
    0x4a, 0x67, 0x7a, 0x40, 0x25, 0xba, 0x7d, 0x8b, 0x9c, 0xbb, 0xa5, 0xfa,
    0x65, 0x9f, 0x78, 0x36, 0xb2, 0x97, 0x6d, 0xb5, 0x09, 0x7a, 0x96, 0x95,
    0x5a, 0x59, 0x95, 0x68, 0x64, 0x54, 0x32, 0x26, 0x17, 0xe4, 0x69, 0x55,
    0x35, 0x6e, 0x09, 0x1c, 0x11, 0x11, 0x41, 0x1a, 0x45, 0x24, 0x59, 0x6a,
    0x1b, 0x4f, 0x44, 0x4d, 0x2c, 0x07, 0x63, 0x5a, 0x30, 0x54, 0x59, 0x2b,
    0x40, 0x1e, 0x21, 0x29, 0xa6, 0xb7, 0xff, 0xaf, 0xb1, 0xba, 0xff, 0xf9,
    0x64, 0x28, 0xe0, 0x2c, 0x6e, 0x74, 0x6e, 0x90, 0x0b, 0xa8, 0x77, 0x25,
    0x36, 0x6a, 0x38, 0x6d, 0x79, 0xe3, 0x69, 0x37, 0x7b, 0x98, 0x76, 0x6a,
    0x84, 0xc6, 0xa6, 0x6a, 0x46, 0x9b, 0x76, 0x49, 0x83, 0x89, 0x34, 0x59,
    0x67, 0xe5, 0x97, 0x92, 0xa6, 0x94, 0x87, 0xe6, 0x4f, 0x90, 0x05, 0xb5,
    0x65, 0x8a, 0xa5, 0xba, 0x8c, 0x84, 0x56, 0x98, 0x25, 0x47, 0x85, 0x72,
    0xb7, 0x77, 0x69, 0x09, 0xac, 0x47, 0xf6, 0x54, 0x15, 0x08, 0x86, 0x57,
    0x34, 0x19, 0x0d, 0xa6, 0xaa, 0x00, 0x54, 0x7b, 0x24, 0x6c, 0x4a, 0x64,
    0x1d, 0x37, 0xd2, 0x5b, 0x8b, 0xf2, 0x27, 0xcf, 0x1a, 0x5a, 0x5b, 0x6b,
    0x3c, 0x8a, 0xa8, 0x71, 0x47, 0x76, 0xac, 0x9a, 0x25, 0xfc, 0x8d, 0xd7,
    0x6b, 0x35, 0xec, 0x3a, 0xa9, 0x74, 0xc9, 0x60, 0x54, 0xa8, 0xe9, 0x78,
    0x6a, 0x55, 0x0c, 0xbc, 0x2a, 0x16, 0x99, 0x4f, 0xcc, 0x7b, 0x04, 0x27,
};

/// The f32 bits of `q4k_fixture` from the same gguf-py `dequantize`.
const q4k_fixture_bits = [512]u32{
    0xbe465800, 0x3d20b000, 0x3e8b5800, 0x3fb7e880, 0xbf647900, 0x3d20b000, 0x3f3cee00,
    0x3f9a1800, 0xbf647900, 0x3d20b000, 0x3f9a1800, 0x3f788f00, 0xbf28d800, 0x3f9a1800,
    0x3f3cee00, 0x3fd5b900, 0xbf900d00, 0x3f3cee00, 0x3f788f00, 0x3f9a1800, 0x3e8b5800,
    0xbfaddd80, 0xbfcbae00, 0x3f3cee00, 0x3f014d00, 0xbf900d00, 0xbfaddd80, 0x3fd5b900,
    0x3f3cee00, 0xbe465800, 0xbeda6e00, 0xbe465800, 0xbf00f400, 0xbfc38580, 0x3f052300,
    0xbf585100, 0x3f5c8000, 0xbf585100, 0x3e371800, 0xbf00f400, 0xbf97d700, 0x3f052300,
    0xc00d7140, 0xbfc38580, 0xbf97d700, 0x3f99ee80, 0x3e371800, 0x3f052300, 0x3f052300,
    0x3f99ee80, 0xbf97d700, 0x3f5c8000, 0x3f052300, 0xc04ef700, 0x3fc59d00, 0x3fc59d00,
    0xc0234880, 0x3fc59d00, 0xbfc38580, 0xbfef3400, 0xbe265c00, 0x3e371800, 0x3f052300,
    0x3fc59d00, 0xbe541000, 0xbf057200, 0xbf057200, 0xbf057200, 0x3ed7b000, 0xbe541000,
    0xbf057200, 0xbf057200, 0x3fd6c800, 0x3ed7b000, 0xc02e1d00, 0x3ddb5000, 0x3fd6c800,
    0x3f3c4600, 0x3ed7b000, 0x3fae9100, 0x3f3c4600, 0x3fae9100, 0xbe541000, 0xbf057200,
    0xbf55e000, 0xbf55e000, 0xbe541000, 0xbf057200, 0xbf932700, 0xbf55e000, 0xbf057200,
    0x3fd6c800, 0xbf057200, 0xbfe39500, 0x3ddb5000, 0xc005e600, 0xbe9c1800, 0xbdcad000,
    0xbe9c1800, 0xbf377000, 0x3f916900, 0xbfaac300, 0xbfaac300, 0xbf02be00, 0xbf377000,
    0xbf6c2200, 0x3f6e2000, 0x3f04bc00, 0x3ddac000, 0x3f04bc00, 0x3f04bc00, 0x3f396e00,
    0xbf377000, 0xbf6c2200, 0x3f916900, 0xbe9c1800, 0x3f04bc00, 0xbf02be00, 0xbf02be00,
    0xbf02be00, 0x3ddac000, 0x3f396e00, 0x3f396e00, 0xbe9c1800, 0x3f04bc00, 0x3fc61b00,
    0xbf377000, 0xbfc51c00, 0x3fa0e580, 0xbf291b00, 0x3f1e2900, 0xbcaf2000, 0x3f6ffa00,
    0xbcaf2000, 0x3f6ffa00, 0xc0108c00, 0xbf291b00, 0x3f6ffa00, 0x3ff2b680, 0x3fa0e580,
    0x3fc9ce00, 0x3fa0e580, 0xbf291b00, 0x3f6ffa00, 0xbf291b00, 0x402243c0, 0x3e98b000,
    0xbeae9400, 0xbfcf4700, 0xbcaf2000, 0x3ff2b680, 0xbf291b00, 0x3f1e2900, 0x3f6ffa00,
    0xbeae9400, 0xbf291b00, 0x3f6ffa00, 0x3f1e2900, 0xbf291b00, 0x3e98b000, 0xbf142c00,
    0x3f2d8c00, 0xbe877c00, 0x3eba3c00, 0xbf9a8400, 0xbf142c00, 0xbe877c00, 0xbf9a8400,
    0xbfeaf200, 0x3f7dfa00, 0xbe877c00, 0x3d4b0000, 0x3eba3c00, 0x3f7dfa00, 0x3f2d8c00,
    0x400fec80, 0xbf142c00, 0x3eba3c00, 0xbe877c00, 0xbfc2bb00, 0x3f7dfa00, 0x3eba3c00,
    0xbf142c00, 0x3f7dfa00, 0xc01db000, 0xbe877c00, 0x3eba3c00, 0x3eba3c00, 0xbf649a00,
    0xbf649a00, 0x3eba3c00, 0xbf142c00, 0xbf919a00, 0xbf919a00, 0xbfd2c700, 0xbf20da00,
    0xbebf5a00, 0xbf919a00, 0x3e0ab400, 0xbf620700, 0xbf620700, 0x3fb44700, 0x3e0ab400,
    0x3f663400, 0xbff35d80, 0xbff35d80, 0xbff35d80, 0x3ec7b400, 0xbf620700, 0xbf919a00,
    0x3e0ab400, 0x3ec7b400, 0x3f250700, 0x3fd4dd80, 0xbf919a00, 0x3f93b080, 0x3f663400,
    0xbebf5a00, 0xbfb23080, 0x3ec7b400, 0xc009fa00, 0xbf919a00, 0x3e0ab400, 0x3f250700,
    0x3f0cec00, 0x3e71f800, 0xbec8bc00, 0xbf34cc00, 0xbf829d00, 0x40441700, 0x3f0cec00,
    0x3e71f800, 0xbec8bc00, 0x3f0cec00, 0xbfaad400, 0xbf829d00, 0xbf829d00, 0xbf829d00,
    0xbd9f8000, 0xbf829d00, 0xbd9f8000, 0xbf34cc00, 0x3e71f800, 0x3f0cec00, 0xbf829d00,
    0xbd9f8000, 0xbd9f8000, 0xbd9f8000, 0xbf34cc00, 0xbfaad400, 0x3f0cec00, 0x3e71f800,
    0xbec8bc00, 0x3e71f800, 0x3e71f800, 0xbf34cc00, 0x3fa44f00, 0xbf849100, 0x3fa44f00,
    0xbffb5100, 0x3f167e00, 0xbddd1000, 0xbeae0400, 0xbf4dc200, 0xbf126200, 0x3eb63c00,
    0xbddd1000, 0x3f869f00, 0x3dfdf000, 0xbfa24100, 0x3dfdf000, 0xbeae0400, 0x3f167e00,
    0xbddd1000, 0xbf126200, 0x3eb63c00, 0xbf849100, 0xbf126200, 0xbf126200, 0x3eb63c00,
    0xbf126200, 0x3f167e00, 0xbf126200, 0x3dfdf000, 0xbfa24100, 0x3dfdf000, 0xbf849100,
    0x3dfdf000, 0xbe9ea800, 0x3cd38000, 0xbe9ea800, 0x3f327c00, 0xc014bd00, 0x3f843600,
    0x3cd38000, 0xbfd38a00, 0xbfa89200, 0xbe9ea800, 0xbfa89200, 0xbe9ea800, 0x3cd38000,
    0x40180b00, 0xbe9ea800, 0xbfa89200, 0x3cd38000, 0x3f327c00, 0x3cd38000, 0xbe9ea800,
    0x3eb91800, 0x3fda2600, 0x3f843600, 0xbe9ea800, 0xbf7b3400, 0x3f327c00, 0x3cd38000,
    0xbf7b3400, 0x3eb91800, 0x3eb91800, 0xbfa89200, 0xbf254400, 0x3e2b4800, 0xbf1a0e00,
    0x3e2b4800, 0xbfe0af00, 0xbe5e7800, 0xbf7c7e00, 0x3e2b4800, 0xbe5e7800, 0x404f9480,
    0xc0218f80, 0xbf1a0e00, 0xbf1a0e00, 0xbf1a0e00, 0x3fa91100, 0xbf1a0e00, 0x3fa91100,
    0x4005c080, 0xbf7c7e00, 0xbe5e7800, 0x3f0d4200, 0xbf1a0e00, 0x3e2b4800, 0xbf1a0e00,
    0xbfe0af00, 0x3e2b4800, 0x3e2b4800, 0x3f6fb200, 0x3f6fb200, 0x4005c080, 0x3e2b4800,
    0xbe5e7800, 0xbf7c7e00, 0xbf101200, 0x3fddb700, 0x3e987c00, 0x3e987c00, 0x3f15ae00,
    0x3e987c00, 0x3c338000, 0x3fddb700, 0xbf917900, 0x3e987c00, 0xc0122c80, 0x3f5f1e00,
    0xbf101200, 0x3c338000, 0x3f15ae00, 0x3f5f1e00, 0x3c338000, 0x3c338000, 0xbf598200,
    0x3e987c00, 0xbfdae900, 0xbf917900, 0x3c338000, 0xbe8d4400, 0x3f5f1e00, 0xbe8d4400,
    0xbf101200, 0xc0122c80, 0x3f15ae00, 0xbf917900, 0x40013780, 0xbf598200, 0xbed91800,
    0x3e70d000, 0xbe513000, 0x3c7d0000, 0xbf24cc00, 0x3ee8e800, 0x3faaba00, 0xbe513000,
    0x3f2cb400, 0xbfc2e600, 0xbf24cc00, 0x3f64f400, 0xbf24cc00, 0x3f8e9a00, 0x3f2cb400,
    0xbf24cc00, 0x3faaba00, 0x3c7d0000, 0xbf8aa600, 0x3f64f400, 0x3f64f400, 0xbf8aa600,
    0x3c7d0000, 0x3fe2fa00, 0x3f2cb400, 0x3f2cb400, 0x3f64f400, 0x3f64f400, 0x3f8e9a00,
    0x3f2cb400, 0x3e70d000, 0xbfa6c600, 0xbf8f2200, 0xbfae6200, 0x3f173c00, 0xbe111000,
    0xbf214400, 0xbf8f2200, 0xbfae6200, 0x3f8a1e00, 0x3f8a1e00, 0xbfae6200, 0xbe111000,
    0x3eb17800, 0xbf5fc400, 0x3dd1e000, 0xbec58800, 0x3dd1e000, 0xbf8f2200, 0xbf214400,
    0x3fe7de00, 0xbe111000, 0x3f173c00, 0x40132f00, 0xbf5fc400, 0x3fc89e00, 0xbf8f2200,
    0xbe111000, 0xbe111000, 0x3dd1e000, 0xbf214400, 0x3f173c00, 0x3f8a1e00, 0x3eb17800,
    0xbeddf800, 0xbf39fc00, 0x3f840200, 0x3ee40800, 0xbf827e00, 0x3f840200, 0x3fa98200,
    0xbeddf800, 0x3f3d0400, 0xbf827e00, 0x3f840200, 0x3ee40800, 0x3e1c1000, 0xbfa7fe00,
    0x3e1c1000, 0xc01eff00, 0xbfa7fe00, 0xbe0ff000, 0x3e1c1000, 0xbe0ff000, 0x3ee40800,
    0xbf827e00, 0x3f840200, 0x3f840200, 0x3ee40800, 0xbf39fc00, 0x3e1c1000, 0x3ff48200,
    0x3f840200, 0x3f3d0400, 0xbfa7fe00, 0xbeddf800, 0xbf6de400, 0xbdfd2000, 0x3f2e9c00,
    0x3ed3b800, 0xbfbbb200, 0x40019700, 0x3e147000, 0x3fbe6e00, 0xbec8c800, 0xbf995200,
    0x3fe0ce00, 0xbf995200, 0x3f2e9c00, 0xbdfd2000, 0x3f9c0e00, 0xbec8c800, 0xbf292400,
    0x3f2e9c00, 0x3fe0ce00, 0xbdfd2000, 0xbec8c800, 0xbf292400, 0xc0003900, 0x3f735c00,
    0xbfbbb200, 0xbfde1200, 0x3ed3b800, 0xbf6de400, 0x3f9c0e00, 0xbdfd2000, 0xc0003900,
    0xbfbbb200,
};

test "real blocks decode to the values of the gguf-py decode, bit for bit" {
    for (0..2) |b| {
        const block = iq2xxs_fixture[b * 66 ..][0..66];
        var got: [256]f32 = undefined;
        dequantIq2Xxs(block, &got);
        const d = f16Scale(block[0..2]);
        for (0..256) |i| {
            const want = iq2xxs_fixture_levels[b * 256 + i];
            try std.testing.expectEqual(want, iq2XxsLevel(block, i));
            const value = d * @as(f32, @floatFromInt(want)) / 8;
            try std.testing.expectEqual(@as(u32, @bitCast(value)), @as(u32, @bitCast(got[i])));
        }
    }

    for (0..2) |b| {
        const block = iq4nl_fixture[b * 18 ..][0..18];
        var got: [32]f32 = undefined;
        dequantIq4Nl(block, &got);
        const d = f16Scale(block[0..2]);
        for (0..32) |i| {
            const want = iq4nl_fixture_levels[b * 32 + i];
            const value = d * @as(f32, @floatFromInt(want));
            try std.testing.expectEqual(@as(u32, @bitCast(value)), @as(u32, @bitCast(got[i])));
        }
    }

    var got: [512]f32 = undefined;
    dequantQ4K(&q4k_fixture, &got);
    for (q4k_fixture_bits, got) |want, g| {
        try std.testing.expectEqual(want, @as(u32, @bitCast(g)));
    }

    // The embedding lookup of a 256-wide table of two tokens reads the same values.
    const naive = @import("naive.zig");
    const table: Tensor = .{
        .dtype = .q4_k,
        .n_dims = 2,
        .shape = .{ 256, 2, 0, 0 },
        .byte_stride = .{ 144, 0, 0, 0 },
        .data = &q4k_fixture,
    };
    var embedding: [256]f32 = undefined;
    naive.embedLookup(table, 1, 256, &embedding);
    try std.testing.expectEqualSlices(f32, got[256..512], &embedding);

    // A negative scale: the sign bit of d (and of dmin) of block 0 flips. The gguf-py decode of
    // the flipped blocks gives the negated values, because each product is exact.
    var iq2_negative = iq2xxs_fixture[0..66].*;
    iq2_negative[1] ^= 0x80;
    var q4k_negative = q4k_fixture[0..144].*;
    q4k_negative[1] ^= 0x80;
    q4k_negative[3] ^= 0x80;
    var negated: [256]f32 = undefined;
    dequantIq2Xxs(&iq2_negative, &negated);
    const d = f16Scale(iq2xxs_fixture[0..2]);
    for (negated, iq2xxs_fixture_levels[0..256]) |g, level| {
        try expectBits(-(d * @as(f32, @floatFromInt(level)) / 8), g);
    }

    dequantQ4K(&q4k_negative, &negated);
    for (negated, q4k_fixture_bits[0..256]) |g, want| {
        try expectBits(-@as(f32, @bitCast(want)), g);
    }
}

/// Superblocks 0 and 4095 of expert 0 of `blk.24.ffn_gate_exps.weight` (Q5_K) of the
/// Qwen4-35B-A3B UD-Q4_K_XL file. The high bits of the scales of sub-blocks 4 to 7 are not zero in
/// both blocks. The tests of `linear_simd` read these bytes too.
pub const q5k_fixture = [352]u8{
    0x21, 0x05, 0x9a, 0x14, 0xf1, 0xe7, 0xa7, 0xee, 0xf2, 0xe7, 0xec, 0xea,
    0x6f, 0xfc, 0x1f, 0x53, 0x29, 0x53, 0x7f, 0x42, 0x96, 0x89, 0x90, 0x29,
    0x2a, 0x3d, 0x2e, 0x2e, 0x02, 0xbe, 0x8f, 0x62, 0x02, 0x11, 0xca, 0x87,
    0x3e, 0x51, 0x60, 0xf4, 0xd0, 0x46, 0xe7, 0x48, 0x40, 0x85, 0xe3, 0xe1,
    0xda, 0x00, 0x37, 0x08, 0x0e, 0xb9, 0xee, 0x0e, 0x7a, 0xc5, 0x9d, 0x19,
    0x2b, 0x16, 0x8f, 0x0a, 0x1f, 0x84, 0x15, 0xe7, 0xad, 0xfa, 0xbc, 0xbd,
    0xdb, 0x10, 0xa0, 0x53, 0xfe, 0xda, 0x90, 0xd7, 0xb8, 0x7c, 0x06, 0xe7,
    0xe2, 0x41, 0xfe, 0x1a, 0x10, 0x4c, 0x40, 0xfc, 0x0b, 0x23, 0x00, 0x6a,
    0xfa, 0x0b, 0x5e, 0x72, 0x0f, 0xcb, 0xeb, 0x68, 0x66, 0x93, 0x0d, 0xbe,
    0xca, 0xec, 0x4e, 0x99, 0x7c, 0x4b, 0x62, 0x9d, 0xe4, 0x0e, 0x91, 0x06,
    0x60, 0x04, 0xce, 0x3b, 0xa9, 0x52, 0x7a, 0xee, 0xeb, 0x31, 0x6d, 0xdd,
    0x00, 0xd0, 0x3b, 0x3f, 0x82, 0x26, 0x3d, 0xa7, 0xe5, 0x59, 0x72, 0x68,
    0x9a, 0x62, 0xe0, 0xd6, 0x7a, 0x3d, 0x70, 0xec, 0x27, 0xf5, 0x7d, 0xb5,
    0x6e, 0x8a, 0x39, 0x04, 0xe8, 0xae, 0x3a, 0x2b, 0x98, 0x09, 0xe3, 0x02,
    0xc3, 0xdf, 0x02, 0xf3, 0xda, 0x34, 0xfb, 0x1e, 0xa6, 0x04, 0xd1, 0x15,
    0xff, 0xf9, 0xfe, 0xec, 0xff, 0x99, 0xb3, 0xa2, 0x6b, 0xa3, 0xb7, 0x47,
    0x10, 0x60, 0x6c, 0x11, 0xbe, 0xb5, 0xd5, 0x09, 0x7e, 0x43, 0x1f, 0x6d,
    0x29, 0x95, 0xc1, 0x01, 0x35, 0xad, 0x06, 0xf1, 0x57, 0xd8, 0x15, 0x91,
    0xe9, 0x38, 0x75, 0xd5, 0xb9, 0x3d, 0x75, 0x5d, 0x89, 0xb9, 0xae, 0xf2,
    0xf0, 0x4a, 0x9a, 0x81, 0x37, 0x33, 0x64, 0x08, 0x80, 0xd5, 0xa6, 0x04,
    0x15, 0x4b, 0x3e, 0xb4, 0x1e, 0xee, 0xa8, 0x59, 0x93, 0x5e, 0xb8, 0xb0,
    0xbe, 0x48, 0xe6, 0x88, 0xa0, 0x6b, 0x10, 0x7c, 0x41, 0x02, 0xf3, 0xfa,
    0x35, 0x5d, 0x1f, 0x80, 0x6a, 0xa6, 0x75, 0xd6, 0xaa, 0x44, 0x51, 0xe9,
    0xb0, 0x0d, 0x88, 0xaf, 0x2e, 0x7f, 0xb6, 0x63, 0xb7, 0x86, 0x92, 0x72,
    0xbe, 0x40, 0xe6, 0xb4, 0x43, 0x65, 0x74, 0x3e, 0x47, 0x5f, 0xc7, 0x2f,
    0x1e, 0xb8, 0xbe, 0x9e, 0x69, 0x2e, 0xee, 0x9b, 0x00, 0xd4, 0xb4, 0xc8,
    0x4f, 0xb4, 0x07, 0x82, 0x9c, 0x71, 0x2a, 0xe0, 0xf6, 0xce, 0x81, 0xeb,
    0x71, 0x75, 0xbb, 0xf3, 0x80, 0xbd, 0xf7, 0xd0, 0xf0, 0x9f, 0x96, 0x02,
    0x2c, 0x37, 0xaf, 0x65, 0x5c, 0x42, 0xc6, 0xf9, 0x84, 0xba, 0x92, 0x64,
    0x0e, 0xa1, 0xf4, 0x78,
};

/// The f32 bits of `q5k_fixture`. A second decode, written apart from this file from the layout
/// of the format, gave them once, outside this test. Each value rounds once, so the bits are the
/// one f32 result of `d * sc * q - dmin * m`.
const q5k_fixture_bits = [512]u32{
    0x3d324fa0, 0x3ba9e800, 0x3d033070, 0xbcd0d700, 0xbb22d200, 0x3d229a90, 0xbb22d200,
    0x3d7123e0, 0xbc9202c0, 0x3cc78ca0, 0xbbcf1180, 0xbcb16ce0, 0xbc653140, 0xbd07d5a0,
    0x3d806c78, 0xbc9202c0, 0x3ab0fe00, 0x3ca82280, 0xbd178ab0, 0x3d033070, 0xbbcf1180,
    0x3d324fa0, 0xbc265d00, 0xbbcf1180, 0xbc653140, 0xbd661400, 0x3ba9e800, 0xbd36f4d0,
    0xbb22d200, 0x3d324fa0, 0x3ba9e800, 0x3d033070, 0xbb878280, 0x3ba48800, 0x3c684940,
    0x3ba48800, 0x3ba48800, 0xbc27c4c0, 0xba8dfc00, 0xbd337600, 0x3cd82820, 0xbbeb8600,
    0x3d0514f0, 0x3c0445c0, 0x3c364780, 0x3c0445c0, 0x3cf12900, 0x3ba48800, 0x3c0445c0,
    0xbc9ee500, 0x3c0445c0, 0x3d439720, 0x3d119560, 0x3b010900, 0xbc27c4c0, 0xbc27c4c0,
    0xbb878280, 0x3c0445c0, 0x3d119560, 0xbce9e7a0, 0x3b010900, 0xbb878280, 0x3d0514f0,
    0xbb878280, 0xbccce900, 0xbc51cb00, 0x3c912340, 0xbce5e9e0, 0x3bb47f00, 0xbd3df790,
    0xbbdb8f00, 0xbc9ae740, 0xbd4a7800, 0x3d139440, 0xba1c4000, 0x3d139440, 0xbc81e660,
    0x3c0c4140, 0xba1c4000, 0xbc9ae740, 0xbc9ae740, 0xbc81e660, 0xbbdb8f00, 0x3bb47f00,
    0x3d391590, 0xbc81e660, 0xbc81e660, 0x3cc32500, 0xbcfeeac0, 0x3c0c4140, 0x3d2014b0,
    0xbbdb8f00, 0xbc9ae740, 0x3d139440, 0xbbdb8f00, 0xbcb3e820, 0x3d4cdda0, 0xbcb417c0,
    0x3c2aa800, 0x3b52c400, 0x3b52c400, 0x3ccb4b00, 0x3bdf5900, 0x3c65a380, 0x3c65a380,
    0x3ccb4b00, 0x3ccb4b00, 0x3d83ec90, 0xbd414400, 0x3c904f80, 0x3c2aa800, 0xbcd19580,
    0x3bdf5900, 0xbd414400, 0x3ce8c8c0, 0xbcb417c0, 0x3c2aa800, 0xbb828c00, 0x3b52c400,
    0xbcd19580, 0xbcd19580, 0xbc723880, 0xbd414400, 0x3d4cdda0, 0xbb828c00, 0x3b52c400,
    0xbd064880, 0xbc723880, 0xbac49800, 0x3d946428, 0x3ce60dc0, 0x3b60d300, 0x3d1b6ac0,
    0x3c08fc80, 0x3cbda9e0, 0xbcfea0c0, 0xbd787c00, 0x3d1b6ac0, 0x3c08fc80, 0xbbd2b580,
    0xbc857520, 0x3ce60dc0, 0xbc3a2280, 0x3c08fc80, 0xbbd2b580, 0x3cbda9e0, 0x3b60d300,
    0x3b60d300, 0x3c954600, 0x3c954600, 0xbbd2b580, 0x3dbcc808, 0x3ce60dc0, 0xbcfea0c0,
    0x3b60d300, 0xbcd63ce0, 0xbd138250, 0xbc857520, 0xbd501820, 0xbcadd900, 0x3d187840,
    0xbd54f700, 0x3d053c80, 0xbce99880, 0xbba50c00, 0xbd90f300, 0xbce99880, 0x3b8eb000,
    0x3d053c80, 0x3b8eb000, 0x3d78a300, 0x3c971280, 0xbcc32100, 0x3ce40180, 0xbd1b43c0,
    0x3d8f8d40, 0xbba50c00, 0xbd6832c0, 0xbd2e7f80, 0xbc1f7500, 0x3b8eb000, 0xbc1f7500,
    0x3c971280, 0x3c971280, 0xbd080800, 0xbd7b6e80, 0x3c971280, 0xbcc32100, 0xbba50c00,
    0xbd41bb40, 0x3d187840, 0x3d053c80, 0xbc95a140, 0x3c36db80, 0x3b795000, 0x3cd3f540,
    0xbc95a140, 0xbbecee80, 0xbd617a00, 0xbc32bb00, 0xbcf006e0, 0xbd162550, 0xbbecee80,
    0xbd162550, 0xbb68ce00, 0xbc95a140, 0xbcb3c320, 0x3c97b180, 0xbcd1e500, 0xbb68ce00,
    0x3d263e60, 0xbc6efec0, 0xbcd1e500, 0x3d172d70, 0x3c731f40, 0x3c36db80, 0x3c731f40,
    0x3d719310, 0x3c36db80, 0x3c731f40, 0x3d263e60, 0xbd253640, 0x3d354f50, 0x3d628220,
    0xbcc17ea0, 0xbd11cae0, 0xbb701600, 0xbbfad480, 0x3d042150, 0x3c857920, 0x3d042150,
    0xbb701600, 0xbd532fa0, 0x39abe800, 0xbd0171b0, 0xbc8019e0, 0xbd11cae0, 0x3d147a80,
    0x3c857920, 0xbd73e200, 0xbb701600, 0xbca0cc40, 0x3c857920, 0x3c498d80, 0xbcc17ea0,
    0xbd73e200, 0xbb701600, 0x3b8d8800, 0x3d55df40, 0xbbfad480, 0x3b8d8800, 0x39abe800,
    0xbbfad480, 0x3c857920, 0x3d837568, 0x3c0828c0, 0xbd49b460, 0xbd49b460, 0xbcdc6080,
    0xbc13e700, 0xbdb73780, 0x3cdae680, 0x3cdae680, 0xbc5d1d80, 0xbd6e4fa0, 0xbb956100,
    0xb8bd0000, 0x3c91b000, 0xbc932a00, 0x3b8f7900, 0x3c10f300, 0xb8bd0000, 0x3b8f7900,
    0x3cff81c0, 0xbcdc6080, 0xb8bd0000, 0x3d36a9c0, 0xbcdc6080, 0x3c91b000, 0x3cb64b40,
    0xbb956100, 0xbcdc6080, 0x3c91b000, 0xbc932a00, 0x3d36a9c0, 0x3c91b000, 0x3c10f300,
    0x3c91b000, 0xbb4ee000, 0x3c130080, 0x3ba18600, 0x3ccdfb40, 0x3db7f9d0, 0xbc9e5700,
    0x3a685800, 0xbb4ee000, 0x3d293b20, 0x3d293b20, 0x3d5ae940, 0xbd116900, 0xbb4ee000,
    0x3c8bbdc0, 0x3ba18600, 0xbd116900, 0xbd00d9a0, 0xbc9e5700, 0x3d293b20, 0x3c130080,
    0x3d081c60, 0x3cacdc80, 0x3ba18600, 0xbc7a7080, 0x3a685800, 0xbc7a7080, 0x3c130080,
    0x3c130080, 0x3c130080, 0xbc9e5700, 0x3cacdc80, 0xbb4ee000, 0xbd945180, 0xbcc4fe80,
    0xbb06f000, 0xbca0f800, 0x3b194400, 0x3bdcbc00, 0x3c366b00, 0xbce90500, 0x3ca34280,
    0xbc79e300, 0x3d82e0e0, 0xbb06f000, 0xbce90500, 0x3cc74900, 0xbd4e92c0, 0xbd3c8f80,
    0x3d2bb180, 0x3c7e7800, 0x3b194400, 0xbd0685c0, 0xbb06f000, 0xbc79e300, 0x3d07ab00,
    0xbbd39200, 0xbc31d600, 0xbbd39200, 0x3cc74900, 0x3c366b00, 0xbd2a8c40, 0x3cc74900,
    0x3bdcbc00, 0x3bdcbc00, 0xbc8bda00, 0xbcf21e00, 0x3b9c7400, 0xbcd88d00, 0x3c67a000,
    0xbd45c200, 0xbac05000, 0x3d468580, 0x3c347e00, 0xbd05d780, 0x3b9c7400, 0x3cda1400,
    0x3ca6f200, 0xbc8bda00, 0xbcd88d00, 0xbbfc9c00, 0xbc8bda00, 0x3c67a000, 0xbd05d780,
    0xbb965800, 0xbc649200, 0x3ad8c000, 0xbcbefc00, 0xbc8bda00, 0x3c015c00, 0x3cc08300,
    0xbc649200, 0xbcf21e00, 0x3d136380, 0x3cda1400, 0xbca56b00, 0x3cc08300, 0x3d4825c0,
    0xbd9d0b00, 0xbd533d40, 0x3be5e400, 0x3b398600, 0x3c378280, 0x3be5e400, 0xbc943880,
    0x3ca051c0, 0xbc63e080, 0x3ca051c0, 0xbc63e080, 0xbc943880, 0x3cc29a00, 0xbc943880,
    0xbc943880, 0x3ce4e240, 0xbc943880, 0xbc943880, 0x3d14b960, 0xbc1f5000, 0x3be5e400,
    0x3be5e400, 0x3cc29a00, 0xbc63e080, 0x3be5e400, 0x3ca051c0, 0xbab17800, 0x3d25dd80,
    0xbbb57f00, 0x3d039540, 0xbc1f5000, 0xbca29b40, 0x3c503200, 0x3d4837c0, 0xbca29b40,
    0x3c503200, 0x3ca35d80, 0xbd0c9220, 0xbd47d6a0, 0x3c503200, 0xbd2a3460, 0xbc84f900,
    0x3bb35200, 0x3af32400, 0xbca29b40, 0xbca29b40, 0xbcdddfc0, 0x3ca35d80, 0x3bb35200,
    0xbc136900, 0x3cfc4440, 0xbd744a00, 0xbc4ead80, 0xbca29b40, 0xbc84f900, 0x3c503200,
    0x3d1bc460, 0xbae70000, 0xbcfb8200, 0x3cfc4440, 0x3cc0ffc0, 0x3bb35200, 0xbc136900,
    0xbd1a3b40, 0x3d6543c0, 0x3bac4d00, 0xbc94ac40, 0xbd6a2060, 0xbd2a35e0, 0x3d3553e0,
    0xbd4a2b20, 0x3ab1e000, 0x3d554920, 0xbd0a40a0, 0x3ab1e000, 0xbd7a1b00, 0xbb26ba00,
    0x3ccadd80, 0xbd5a25c0, 0xbc696e00, 0xbd0a40a0, 0xbb26ba00, 0x3caae840, 0x3d454e80,
    0x3c161100, 0xbd1a3b40, 0xbcd496c0, 0x3c8af300, 0xbcb4a180, 0x3c161100, 0x3c8af300,
    0xbbd33200, 0xbd6a2060, 0x3c8af300, 0x3d056400, 0x3bf25b00, 0xbb8d2400, 0xbca31e00,
    0x3b650c00, 0x3d1e2060, 0x3d1e2060, 0x3d5e0ae0, 0x3bf25b00, 0xbca31e00, 0xbc067c80,
    0x3bf25b00, 0xb9d4f000, 0x3bf25b00, 0x3d3e15a0, 0x3d3e15a0, 0xbd516400, 0xbd316ec0,
    0x3cbc6bc0, 0xbc466700, 0x3d0e25c0, 0xbd017ee0, 0x3cdc6100, 0xbb8d2400, 0x3d8efab0,
    0x3d2e1b00, 0xbc067c80, 0xbc8328c0, 0x3d0e25c0, 0x3c391800, 0xbc466700, 0x3bf25b00,
    0xbcc31340,
};

test "Q5_K real blocks decode to the stored bits, by the runs and by each element" {
    var got: [512]f32 = undefined;
    dequantQ5K(&q5k_fixture, &got);
    for (q5k_fixture_bits, got, 0..) |want, g, k| {
        try std.testing.expectEqual(want, @as(u32, @bitCast(g)));
        const block = q5k_fixture[k / 256 * 176 ..][0..176];
        try std.testing.expectEqual(want, @as(u32, @bitCast(q5kValue(block, k % 256))));
    }

    // Both blocks use all 32 codes, so every fifth bit and every low nibble reach the check.
    var codes_seen = [_]bool{false} ** 32;
    for (0..512) |k| {
        const block = q5k_fixture[k / 256 * 176 ..][0..176];
        const place = q5kPlace(k % 256);
        const qs = block[q5k_qs_at + @as(usize, place.low.qs_byte)];
        const low = qs >> (@as(u3, place.low.nibble) * 4) & 0x0f;
        const high = block[q5k_qh_at + @as(usize, place.qh_byte)] >> place.qh_bit & 1;
        codes_seen[low | high << 4] = true;
    }
    for (codes_seen) |seen| {
        try std.testing.expect(seen);
    }

    // A negative scale: the sign bits of d and dmin of block 0 flip. Each product is exact, so
    // the values are the negated stored values.
    var negative = q5k_fixture[0..176].*;
    negative[1] ^= 0x80;
    negative[3] ^= 0x80;
    var negated: [256]f32 = undefined;
    dequantQ5K(&negative, &negated);
    for (negated, q5k_fixture_bits[0..256]) |g, want| {
        try expectBits(-@as(f32, @bitCast(want)), g);
    }
}

test "Q5_K hand block: each element reads its nibble, its fifth bit, and its sub-block pair" {
    // The block is written byte by byte, the inverse of the index map. qs byte b holds element
    // 64 * (b / 32) + b % 32 in its low nibble and that element + 32 in its high nibble. Bit t of
    // qh byte l holds the fifth bit of element 32 * t + l.
    var block = [_]u8{0} ** 176;
    std.mem.writeInt(u16, block[0..2], 0x3c00, .little);
    std.mem.writeInt(u16, block[2..4], 0x3800, .little);
    block[4..16].* = .{ 0x05, 0x4a, 0x8f, 0xd4, 0xd9, 0x9e, 0x63, 0x28, 0x21, 0x43, 0x65, 0x87 };
    const pairs = [8][2]f32{
        .{ 5, 25 }, .{ 10, 30 }, .{ 15, 35 }, .{ 20, 40 },
        .{ 1, 50 }, .{ 19, 36 }, .{ 37, 22 }, .{ 55, 8 },
    };
    var codes: [256]u8 = undefined;
    for (&codes, 0..) |*q, i| {
        q.* = @intCast((7 * i + 3) % 32);
    }
    for (0..128) |b| {
        const element = 64 * (b / 32) + b % 32;
        block[q5k_qs_at + b] = (codes[element] & 0x0f) | (codes[element + 32] & 0x0f) << 4;
    }
    for (0..32) |l| {
        for (0..8) |t| {
            block[q5k_qh_at + l] |= (codes[32 * t + l] >> 4) << @intCast(t);
        }
    }

    var got: [256]f32 = undefined;
    dequantQ5K(&block, &got);
    for (0..256) |i| {
        const pair = pairs[i / 32];
        const want = pair[0] * @as(f32, @floatFromInt(codes[i])) - 0.5 * pair[1];
        try expectBits(want, got[i]);
        try expectBits(want, q5kValue(&block, i));
    }
}

test "the tables and the scale fields equal the format definition" {
    // Eight grid entries spread over the table, copied as u64 from `iq2xxs_grid` of
    // `ggml/src/ggml-common.h` of llama.cpp v1.1.0. Byte j is the magnitude of element j.
    const Entry = struct { k: u8, bytes: u64 };
    const entries = [_]Entry{
        .{ .k = 0, .bytes = 0x0808080808080808 },
        .{ .k = 37, .bytes = 0x0808190819080808 },
        .{ .k = 74, .bytes = 0x0819080808190808 },
        .{ .k = 111, .bytes = 0x082b080819081908 },
        .{ .k = 148, .bytes = 0x190808192b080808 },
        .{ .k = 185, .bytes = 0x191919082b190808 },
        .{ .k = 222, .bytes = 0x2b08190808191919 },
        .{ .k = 255, .bytes = 0x2b2b2b1908081908 },
    };
    for (entries) |entry| {
        const got = std.mem.readInt(u64, &iq2xxs_grid[entry.k], .little);
        try std.testing.expectEqual(entry.bytes, got);
    }

    // One IQ4_NL block that holds all 16 codes, d = 1. Byte j holds code j low and code 15 - j
    // high. The levels are `kvalues_iq4nl` of the same file.
    const kvalues = [16]f32{
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    };
    var iq4 = [_]u8{0} ** 18;
    std.mem.writeInt(u16, iq4[0..2], 0x3c00, .little);
    for (iq4[2..18], 0..) |*byte, j| {
        byte.* = @intCast(j | ((15 - j) << 4));
    }

    var values: [32]f32 = undefined;
    dequantIq4Nl(&iq4, &values);
    for (0..16) |j| {
        try expectBits(kvalues[j], values[j]);
        try expectBits(kvalues[15 - j], values[16 + j]);
    }

    // A hand-made `scales`: sub-blocks 0..3 read 6 low bits, and sub-blocks 4..7 read the low
    // nibble (scale) and the high nibble (min) of bytes 8..11, with the top 2 bits of bytes 0..7.
    const scales = [12]u8{
        0x05, 0x4a, 0x8f, 0xd4, 0xd9, 0x9e, 0x63, 0x28, 0x21, 0x43, 0x65, 0x87,
    };
    const want = [8]Q4KScaleMin{
        .{ .scale = 5, .min = 25 },  .{ .scale = 10, .min = 30 },
        .{ .scale = 15, .min = 35 }, .{ .scale = 20, .min = 40 },
        .{ .scale = 1, .min = 50 },  .{ .scale = 19, .min = 36 },
        .{ .scale = 37, .min = 22 }, .{ .scale = 55, .min = 8 },
    };
    for (want, 0..) |pair, s| {
        try std.testing.expectEqual(pair, q4kScaleMin(&scales, @intCast(s)));
    }
}

test "the dequant runs give the bits of the per-element decode" {
    var prng: std.Random.DefaultPrng = .init(0x5eed_0b10c);
    const rng = prng.random();
    for (0..64) |_| {
        var q4k: [144]u8 = undefined;
        var q5k: [176]u8 = undefined;
        var iq2: [66]u8 = undefined;
        var iq4: [18]u8 = undefined;
        rng.bytes(&q4k);
        rng.bytes(&q5k);
        rng.bytes(&iq2);
        rng.bytes(&iq4);
        // Finite scales keep the finiteness asserts of the dequants true.
        const scales = [_]*[2]u8{
            q4k[0..2], q4k[2..4], q5k[0..2], q5k[2..4], iq2[0..2], iq4[0..2],
        };
        for (scales) |scale| {
            const d: f16 = @floatCast((rng.float(f32) * 2 - 1) * 2);
            std.mem.writeInt(u16, scale, @bitCast(d), .little);
        }

        var values: [256]f32 = undefined;
        dequantQ4K(&q4k, &values);
        for (values, 0..) |v, i| {
            try expectBits(q4kValue(&q4k, i), v);
        }

        dequantQ5K(&q5k, &values);
        for (values, 0..) |v, i| {
            try expectBits(q5kValue(&q5k, i), v);
        }

        dequantIq2Xxs(&iq2, &values);
        for (values, 0..) |v, i| {
            try expectBits(iq2XxsValue(&iq2, i), v);
        }

        dequantIq4Nl(&iq4, values[0..32]);
        for (values[0..32], 0..) |v, i| {
            try expectBits(iq4NlValue(&iq4, i), v);
        }
    }
}

test "index maps: each place has one element, and each source bit reaches only its elements" {
    // The place maps are bijections onto the qs nibbles, the (group, grid byte, position) triples,
    // and the IQ4_NL nibbles.
    var q4k_seen = [_]u8{0} ** 256;
    var q5k_high_seen = [_]u8{0} ** 256;
    var iq2_seen = [_]u8{0} ** 256;
    var iq4_seen = [_]u8{0} ** 32;
    for (0..256) |i| {
        const q4 = q4kPlace(i);
        q4k_seen[2 * @as(usize, q4.qs_byte) + q4.nibble] += 1;
        try std.testing.expectEqual(i / 64, q4.qs_byte / 32);
        // The Q5_K place keeps the Q4_K place, and its fifth bits fill the 256 bits of qh.
        const q5 = q5kPlace(i);
        try std.testing.expectEqual(q4, q5.low);
        q5k_high_seen[8 * @as(usize, q5.qh_byte) + q5.qh_bit] += 1;
        const iq2 = iq2XxsPlace(i);
        iq2_seen[32 * @as(usize, iq2.group) + 8 * @as(usize, iq2.grid_byte) + iq2.position] += 1;
    }
    for (0..32) |i| {
        const iq4 = iq4NlPlace(i);
        iq4_seen[2 * @as(usize, iq4.byte) + iq4.nibble] += 1;
    }
    for ([_][]const u8{ &q4k_seen, &q5k_high_seen, &iq2_seen, &iq4_seen }) |seen| {
        for (seen) |n| {
            try std.testing.expectEqual(1, n);
        }
    }

    // The scale fields: each of the 96 bits of `scales` is one bit of one 6-bit field.
    const zero = [_]u8{0} ** 12;
    var field_seen = [_]u8{0} ** 96;
    for (0..96) |bit| {
        var scales = zero;
        scales[bit / 8] = @as(u8, 1) << @intCast(bit % 8);
        var set: usize = 0;
        for (0..8) |s| {
            const pair = q4kScaleMin(&scales, @intCast(s));
            for ([2]u6{ pair.scale, pair.min }, 0..) |field, f| {
                if (field == 0) continue;
                try std.testing.expect(std.math.isPowerOfTwo(field));
                field_seen[12 * s + 6 * f + @ctz(field)] += 1;
                set += 1;
            }
        }
        try std.testing.expectEqual(1, set);
    }
    for (field_seen) |n| {
        try std.testing.expectEqual(1, n);
    }

    // A flipped qs bit moves exactly the one element that reads it. The scales are not zero, and
    // the IQ4_NL levels are distinct, so each flip moves a value.
    var q4k = [_]u8{0} ** 144;
    std.mem.writeInt(u16, q4k[0..2], 0x3c00, .little);
    @memset(q4k[4..16], 0x41);
    for (0..128 * 8) |bit| {
        var flipped = q4k;
        flipped[16 + bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        const owner = 32 * (bit / 8 / 32 * 2 + bit % 8 / 4) + bit / 8 % 32;
        for (0..256) |i| {
            const moved = q4kValue(&q4k, i) != q4kValue(&flipped, i);
            try std.testing.expectEqual(i == owner, moved);
        }
    }

    // In Q5_K a flipped qs or qh bit moves exactly the one element that reads it.
    var q5k = [_]u8{0} ** 176;
    std.mem.writeInt(u16, q5k[0..2], 0x3c00, .little);
    @memset(q5k[kquant_scales_at..][0..12], 0x41);
    for (0..160 * 8) |bit| {
        var flipped = q5k;
        flipped[q5k_qh_at + bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        const qs_bit = bit -| 32 * 8;
        const owner = if (bit < 32 * 8)
            32 * (bit % 8) + bit / 8
        else
            32 * (qs_bit / 8 / 32 * 2 + qs_bit % 8 / 4) + qs_bit / 8 % 32;
        for (0..256) |i| {
            const moved = q5kValue(&q5k, i) != q5kValue(&flipped, i);
            try std.testing.expectEqual(i == owner, moved);
        }
    }

    var iq4 = [_]u8{0} ** 18;
    std.mem.writeInt(u16, iq4[0..2], 0x3c00, .little);
    for (0..16 * 8) |bit| {
        var flipped = iq4;
        flipped[2 + bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        const owner = bit / 8 + 16 * (bit % 8 / 4);
        for (0..32) |i| {
            const moved = iq4NlValue(&iq4, i) != iq4NlValue(&flipped, i);
            try std.testing.expectEqual(i == owner, moved);
        }
    }

    // IQ2_XXS: a grid index bit moves only the 8 elements of its run, a sign bit only its element
    // and the parity element of its run, and a scale bit only the 32 elements of its group.
    var prng: std.Random.DefaultPrng = .init(0x5eed_1a2);
    const rng = prng.random();
    var iq2: [66]u8 = undefined;
    rng.bytes(&iq2);
    std.mem.writeInt(u16, iq2[0..2], 0x3c00, .little);
    for (0..64 * 8) |bit| {
        var flipped = iq2;
        flipped[2 + bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        const group = bit / 64;
        const in_group = bit % 64;
        var moved_count: usize = 0;
        for (0..256) |i| {
            const moved = iq2XxsLevel(&iq2, i) != iq2XxsLevel(&flipped, i);
            if (!moved) continue;
            moved_count += 1;
            try std.testing.expectEqual(group, i / 32);
            const run = i % 32 / 8;
            if (in_group < 32) {
                try std.testing.expectEqual(in_group / 8, run);
            } else if (in_group < 60) {
                const field_bit = in_group - 32;
                try std.testing.expectEqual(field_bit / 7, run);
                try std.testing.expect(i % 8 == field_bit % 7 or i % 8 == 7);
            }
        }
        try std.testing.expect(moved_count > 0);
        if (in_group >= 32 and in_group < 60) {
            try std.testing.expectEqual(2, moved_count);
        }

        if (in_group >= 60) {
            try std.testing.expectEqual(32, moved_count);
        }
    }
}

test "the linears equal the dequant then the dot, and a batch equals per-row calls, bit for bit" {
    const gpa = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(0x5eed_1b2c);
    const rng = prng.random();
    const Linear = fn ([]const f32, Tensor, []f32) void;
    const Batch = fn ([]const f32, Tensor, []f32, usize, usize) void;
    const Case = struct { format: BlockFormat, t: dtype.GgmlType, one: Linear, batch: Batch };
    const cases = [_]Case{
        .{
            .format = iq2xxs_format,
            .t = .iq2_xxs,
            .one = linearF32Iq2Xxs,
            .batch = linearF32Iq2XxsBatch,
        },
        .{
            .format = iq4nl_format,
            .t = .iq4_nl,
            .one = linearF32Iq4Nl,
            .batch = linearF32Iq4NlBatch,
        },
        .{
            .format = q4k_format,
            .t = .q4_k,
            .one = linearF32Q4K,
            .batch = linearF32Q4KBatch,
        },
        .{
            .format = q5k_format,
            .t = .q5_k,
            .one = linearF32Q5K,
            .batch = linearF32Q5KBatch,
        },
    };
    inline for (cases) |case| {
        const format = case.format;
        // The K-quant blocks hold a second f16 scale, `dmin`, after `d`.
        const scale_count = if (case.t == .q4_k or case.t == .q5_k) 2 else 1;
        for (0..12) |_| {
            const in_features = format.values * rng.intRangeAtMost(usize, 1, 4);
            const out_features = rng.intRangeAtMost(usize, 1, 7);
            // Batches past the tile of 8 rows cross a tile edge.
            const batch = rng.intRangeAtMost(usize, 1, 19);
            const out_stride = out_features + rng.intRangeAtMost(usize, 0, 3);
            const output_bytes = in_features / format.values * format.bytes;

            const w_data = try gpa.alloc(u8, out_features * output_bytes);
            defer gpa.free(w_data);

            const inputs = try gpa.alloc(f32, batch * in_features);
            defer gpa.free(inputs);

            const outs = try gpa.alloc(f32, (batch - 1) * out_stride + out_features);
            defer gpa.free(outs);

            const single = try gpa.alloc(f32, out_features);
            defer gpa.free(single);

            const values = try gpa.alloc(f32, in_features);
            defer gpa.free(values);

            rng.bytes(w_data);
            for (0..out_features * in_features / format.values) |blk| {
                for (0..scale_count) |k| {
                    const d: f16 = @floatCast((rng.float(f32) * 2 - 1) * 4);
                    const at = blk * format.bytes + 2 * k;
                    std.mem.writeInt(u16, w_data[at..][0..2], @bitCast(d), .little);
                }
            }

            for (inputs) |*x| {
                x.* = rng.float(f32) * 2 - 1;
            }

            const w: Tensor = .{
                .dtype = case.t,
                .n_dims = 2,
                .shape = .{ @intCast(in_features), @intCast(out_features), 0, 0 },
                .byte_stride = .{ @intCast(output_bytes), 0, 0, 0 },
                .data = w_data,
            };

            case.batch(inputs, w, outs, batch, out_stride);
            for (0..batch) |b| {
                const input = inputs[b * in_features ..][0..in_features];
                case.one(input, w, single);
                for (0..out_features) |j| {
                    format.dequant(w_data[j * output_bytes ..][0..output_bytes], values);
                    var sum: f32 = 0;
                    for (input, values) |x, v| {
                        sum += x * v;
                    }

                    try expectBits(sum, single[j]);
                    try expectBits(single[j], outs[b * out_stride + j]);
                }
            }
        }
    }
}

fn expectBits(want: f32, got: f32) !void {
    try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
}
