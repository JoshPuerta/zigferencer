//! The q8 input form of a matmul: the quantize of an input row to 8-bit values in blocks of 32,
//! and the IQ2_XXS linear over that form. These scalar functions are the definition of the form.
//! A device kernel of the form must equal them bit for bit. The functions are pure.
//!
//! Build. `-Dmatmul-input=q8` selects the form for each matmul that has a q8 kernel in the build,
//! and every other matmul keeps f32. Today the q8 kernel is the IQ2_XXS expert gate-up of the
//! Inkling runner on `vulkan_fused`. The CPU runners keep f32 in both builds.
//!
//! Quantize. Block g of a row holds the values a_i, i in [32 g, 32 g + 32). The tests of the
//! block read the f32 bits, so the result is the same on every device:
//!
//!   M = max_i (bits(a_i) & 0x7FFFFFFF)
//!   M >= bits(2^64), which takes Inf and NaN:  q_i = 0, e_g = NaN
//!   M <  bits(2^-64), which takes the zero block:  q_i = 0, e_g = 0
//!   else  m = f32(M),  inv = 127 * reciprocal(M)
//!         q_i = clamp(roundEven(a_i * inv), -127, 127),  e_g = m * f32(1 / 127)
//!
//! Each multiply and subtract rounds once to f32. The step is a reciprocal by three Newton steps
//! and not a divide, because a Vulkan divide can err by 2.5 ulp and has no bit definition. The
//! cuts keep m, inv, and e normal. A value under 2^-126 in a live block gives q = 0, so a device
//! that flushes it gives the same q.
//!
//! Row layout. One row of k values takes `rowWords(k)` u32 words: word w < k / 4 holds q[4w + b]
//! in byte b as two's complement, then word k / 4 + g holds the f32 bits of e_g. A device with no
//! 8-bit storage reads the same words.
//!
//! IQ2_XXS linear. A unit u < k / 8 is one grid entry of 8 weights. Its sub-block g = u / 4 holds
//! 32 values with one sign word and one input scale, and its block B = u / 32 holds d:
//!
//!   D(u)  = sum_i w(u, i) * q[8u + i], i < 8        an exact i32, |D| <= 8 * 43 * 127
//!   s(u)  = (f32(d_B) * f32(2 s_g + 1)) * 0.125     exact: 11 bits times 5 bits, then a power of 2
//!   t(u)  = (s(u) * e_g) * f32(D(u))                two roundings, in this order
//!
//! Segment s of S owns the units [s U / S, (s + 1) U / S) with U = k / 8, and lane L of it adds
//! the terms of its units L, L + 32, ... ascending from zero into partial 32 s + L. A tree folds
//! the 32 S partials: at half width h = 16 S, 8 S, ..., 1, partial i < h takes partial i + h.

const std = @import("std");
const build_options = @import("build_options");
const quant_decode = @import("quant_decode.zig");

const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The values of one input block. Each block has one scale.
pub const block_values: usize = 32;

/// The values of one IQ2_XXS unit: one grid entry.
pub const unit_values: usize = 8;

/// The lanes of one segment, as a wave of the span kernels.
pub const lanes: usize = 32;

/// The largest magnitude of q.
pub const q_max: i32 = 127;

/// The f32 of 1 / 127. The scale of a block is its largest magnitude times this step.
pub const scale_step: f32 = 1.0 / 127.0;

/// A block with M at or past the bits of 2^64 has no q8 form. Its scale is NaN, so each output
/// that reads it is NaN, as an f32 matmul gives for an Inf or a NaN input.
pub const top_bits: u32 = 0x5F80_0000;

/// A block with M under the bits of 2^-64 is a zero block.
pub const floor_bits: u32 = 0x1F80_0000;

/// The scale of a block past `top_bits`: a quiet NaN.
pub const nan_bits: u32 = 0x7FC0_0000;

/// The seed of the reciprocal: a linear guess of 1 / m on the f32 bits. The guess is within
/// about 1 / 8 of 1 / m, and three Newton steps square that error three times.
pub const reciprocal_seed: u32 = 0x7EF3_11C7;

/// The bound of the input error of the form, relative to the largest magnitude m of a block:
/// |q_i e_g - a_i| <= input_error_max * m. The step `127 / m` errs by at most 6 u after the
/// reciprocal and the two products, so |q - 127 a / m| <= 1 / 2 + 762 u. The scale errs by at most
/// 2 u, and |q| <= 127. With u = 2^-24 the sum is (1 / 254) (1 + 2^-13 + 2^-15).
pub const input_error_max: f64 = (1.0 + 0x1p-12) / 254.0;

// -- types ------------------------------------------------------------------

/// The input form of the quantized matmuls of a build.
pub const Form = enum { f32, q8 };

/// The form of `-Dmatmul-input`.
pub const build_form: Form = switch (build_options.matmul_input) {
    .f32 => .f32,
    .q8 => .q8,
};

/// The suffix that names the input form of the build in the tag of a fused cache blob.
pub const fused_tag_suffix: []const u8 = fusedTagSuffix(build_form);

// -- api --------------------------------------------------------------------

/// The suffix that names `form` in the tag of a fused cache blob, because the forms differ in
/// their bits. The f32 form adds nothing, so its tag keeps the shipped literal.
pub fn fusedTagSuffix(comptime form: Form) []const u8 {
    return switch (form) {
        .f32 => "",
        .q8 => ":in=q8",
    };
}

/// The text of the boot line: the input form of each quantized matmul of the build.
pub fn bootText(fused: bool) []const u8 {
    return switch (build_form) {
        .f32 => "f32",
        .q8 => if (fused)
            "q8 for the IQ2_XXS expert gate-up, f32 for every other matmul"
        else
            "f32 for every matmul (a CPU build has no q8 kernel)",
    };
}

/// The u32 words of one quantized row of `k` values.
pub fn rowWords(k: usize) usize {
    assert(k % block_values == 0);
    return k / 4 + k / block_values;
}

/// The reciprocal of the f32 of bits `m_bits`, for `floor_bits <= m_bits < top_bits`.
pub fn reciprocal(m_bits: u32) f32 {
    assert(m_bits >= floor_bits);
    assert(m_bits < top_bits);

    const m: f32 = @bitCast(m_bits);
    var y: f32 = @bitCast(reciprocal_seed - m_bits);
    // Three steps, each `y * (2 - m * y)` with three roundings.
    for (0..3) |_| {
        const my = m * y;
        const gap = 2 - my;
        y = y * gap;
    }

    assert(std.math.isNormal(y));
    return y;
}

/// Quantize one block of 32 values into `q`, and return its scale.
pub fn quantizeBlock(a: *const [block_values]f32, q: *[block_values]i8) f32 {
    var m_bits: u32 = 0;
    for (a) |v| {
        m_bits = @max(m_bits, @as(u32, @bitCast(v)) & 0x7FFF_FFFF);
    }

    if (m_bits >= top_bits or m_bits < floor_bits) {
        @memset(q, 0);
        return if (m_bits >= top_bits) @bitCast(nan_bits) else 0;
    }

    const inv = 127 * reciprocal(m_bits);
    for (a, q) |v, *out| {
        const r = roundEven(v * inv);
        out.* = @intCast(std.math.clamp(@as(i32, @intFromFloat(r)), -q_max, q_max));
    }

    const m: f32 = @bitCast(m_bits);
    return m * scale_step;
}

/// Quantize a row of `a.len` values into `words`, in the row layout of the header.
pub fn quantizeRow(a: []const f32, words: []u32) void {
    assert(a.len % block_values == 0);
    assert(words.len == rowWords(a.len));

    const blocks = a.len / block_values;
    for (0..blocks) |g| {
        var q: [block_values]i8 = undefined; // written by quantizeBlock
        const e = quantizeBlock(a[g * block_values ..][0..block_values], &q);
        for (0..block_values / 4) |w| {
            words[g * 8 + w] = std.mem.readInt(u32, @ptrCast(q[4 * w ..][0..4]), .little);
        }

        words[a.len / 4 + g] = @bitCast(e);
    }
}

/// Value `i` of a quantized row.
pub fn qAt(words: []const u32, i: usize) i8 {
    const byte: u8 = @truncate(words[i / 4] >> @intCast(8 * (i % 4)));
    return @bitCast(byte);
}

/// The scale of block `g` of a quantized row of `k` values.
pub fn scaleAt(words: []const u32, k: usize, g: usize) f32 {
    assert(g < k / block_values);
    return @bitCast(words[k / 4 + g]);
}

/// The 8 magnitudes of grid entry `index` as the bytes of 2 words: the table of the device.
pub fn gridWords(index: u8) [2]u32 {
    const entry = quant_decode.iq2xxs_grid[index];
    return .{
        std.mem.readInt(u32, entry[0..4], .little),
        std.mem.readInt(u32, entry[4..8], .little),
    };
}

/// The 4 magnitude bytes of `mag` as signed bytes: byte i turns negative when bit i of `four` is
/// set. The form of the device: no byte carries, because each grid magnitude is in 1..255.
pub fn signedBytes(mag: u32, four: u4) u32 {
    const spread = (@as(u32, four) *% 0x0020_4081) & 0x0101_0101;
    return (mag ^ (spread *% 0xFF)) +% spread;
}

/// The exact integer dot of unit `unit` (0..31) of one IQ2_XXS block and its 8 input values.
pub fn unitDot(block: *const [66]u8, unit: usize, q: *const [unit_values]i8) i32 {
    assert(unit < 32);

    const group = block[2 + 8 * (unit / 4) ..][0..8];
    const word = std.mem.readInt(u32, group[4..8], .little);
    const field: u7 = @truncate(word >> @intCast(7 * (unit % 4)));
    const signs = quant_decode.ksign(field);
    const entry = quant_decode.iq2xxs_grid[group[unit % 4]];
    var dot: i32 = 0;
    for (entry, q, 0..) |mag, x, i| {
        const w: i32 = if ((signs >> @intCast(i)) & 1 == 1) -@as(i32, mag) else mag;
        dot += w * x;
    }

    assert(@abs(dot) <= 8 * 43 * q_max);
    return dot;
}

/// The f32 term of unit `u` of an output row: `(s(u) * e) * f32(D(u))`.
pub fn unitTerm(row: []const u8, words: []const u32, u: usize) f32 {
    const k = row.len / 66 * 256;
    assert(u < k / unit_values);

    const block = row[u / 32 * 66 ..][0..66];
    var q: [unit_values]i8 = undefined; // each entry written below
    for (&q, 0..) |*x, i| {
        x.* = qAt(words, unit_values * u + i);
    }

    const dot = unitDot(block, u % 32, &q);
    const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, block[0..2], .little))));
    const word = std.mem.readInt(u32, block[2 + 8 * (u % 32 / 4) ..][4..8], .little);
    const odd: f32 = @floatFromInt(2 * (word >> 28) + 1);
    const d_odd = d * odd;
    const s = d_odd * 0.125;
    const se = s * scaleAt(words, k, u / 4);
    return se * @as(f32, @floatFromInt(dot));
}

/// One output of the IQ2_XXS linear over a quantized row: `row` holds the file blocks of one
/// output row, and `words` one quantized input row of the same k. The order is the order of the
/// header at `segments` segments.
pub fn linearIq2XxsQ8(row: []const u8, words: []const u32, segments: usize) f32 {
    assert(row.len % 66 == 0);
    const k = row.len / 66 * 256;
    assert(words.len == rowWords(k));
    assert(segments == 1 or segments == 2 or segments == 4);
    const units = k / unit_values;
    assert(units % segments == 0);

    var partials: [4 * lanes]f32 = undefined; // entries 0..32 * segments written below
    const seg_units = units / segments;
    for (0..segments) |seg| {
        for (0..lanes) |lane| {
            var partial: f32 = 0;
            var u = seg * seg_units + lane;
            // The loop takes one step for each unit of the lane: at most seg_units / 32 + 1.
            while (u < (seg + 1) * seg_units) : (u += lanes) {
                partial = partial + unitTerm(row, words, u);
            }

            partials[seg * lanes + lane] = partial;
        }
    }

    var half = lanes * segments / 2;
    // The tree takes one level for each halving: 5 + log2(segments) levels.
    while (half >= 1) : (half /= 2) {
        for (0..half) |i| {
            partials[i] = partials[i] + partials[i + half];
        }
    }

    return partials[0];
}

// -- helpers ----------------------------------------------------------------

/// Round to the nearest integer, a tie to the even one, as GLSL `roundEven`.
fn roundEven(x: f32) f32 {
    const r = @round(x);
    if (@abs(x - @trunc(x)) != 0.5) return r;

    // x / 2 is exact, and its fraction is 1/4 or 3/4, so its round has no tie.
    return 2 * @round(x / 2);
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

fn blockOf(values: []const f32) [block_values]f32 {
    var a: [block_values]f32 = @splat(0);
    @memcpy(a[0..values.len], values);
    return a;
}

test "quantizeBlock: the zero block, the edges of the domain, and the largest value at 127" {
    var q: [block_values]i8 = undefined;
    try testing.expectEqual(@as(f32, 0), quantizeBlock(&blockOf(&.{}), &q));
    try testing.expect(std.mem.allEqual(i8, &q, 0));

    // A block under 2^-64 is zero, a block at 2^-64 is live.
    const tiny: f32 = @bitCast(floor_bits - 1);
    try testing.expectEqual(@as(f32, 0), quantizeBlock(&blockOf(&.{ tiny, -tiny }), &q));
    try testing.expect(std.mem.allEqual(i8, &q, 0));
    const low: f32 = @bitCast(floor_bits);
    try testing.expect(quantizeBlock(&blockOf(&.{ 0, -low }), &q) > 0);
    try testing.expectEqual(@as(i8, -127), q[1]);

    // Inf, NaN, and 2^64 give a NaN scale and zero values.
    const edges = [_]f32{ std.math.inf(f32), std.math.nan(f32), @bitCast(top_bits) };
    for (edges) |edge| {
        try testing.expect(std.math.isNan(quantizeBlock(&blockOf(&.{ 1, edge }), &q)));
        try testing.expect(std.mem.allEqual(i8, &q, 0));
    }

    // The largest magnitude maps to 127, and 0 stays 0.
    const e = quantizeBlock(&blockOf(&.{ 2.5, -1, 0, 0.3 }), &q);
    try testing.expectEqual(@as(f32, 2.5) * scale_step, e);
    try testing.expectEqual(@as(i8, 127), q[0]);
    try testing.expectEqual(@as(i8, -51), q[1]);
    try testing.expectEqual(@as(i8, 0), q[2]);
    try testing.expectEqual(@as(i8, 15), q[3]);
    // At m = 127 the step is 1, so each integer value maps to itself.
    try testing.expectEqual(@as(f32, 1), quantizeBlock(&blockOf(&.{ -127, 50, -3, 1 }), &q));
    try testing.expectEqualSlices(i8, &.{ -127, 50, -3, 1, 0 }, q[0..5]);
}

test "roundEven: ties go to the even neighbor" {
    try testing.expectEqual(@as(f32, 2), roundEven(2.5));
    try testing.expectEqual(@as(f32, 4), roundEven(3.5));
    try testing.expectEqual(@as(f32, -2), roundEven(-2.5));
    try testing.expectEqual(@as(f32, 0), roundEven(0.5));
    try testing.expectEqual(@as(f32, 3), roundEven(2.75));
    try testing.expectEqual(@as(f32, -126), roundEven(-126.5));
    try testing.expectEqual(@as(f32, -128), roundEven(-127.5));
}

test "reciprocal: within 4 u of 1 / m over the mantissas of three binades" {
    const exponents = [_]u32{ floor_bits, 0x3F80_0000, top_bits - 0x0080_0000 };
    var worst: f64 = 0;
    for (exponents) |base| {
        var mant: u32 = 0;
        while (mant < 0x0080_0000) : (mant += 97) {
            const m_bits = base | mant;
            const m: f64 = @as(f32, @bitCast(m_bits));
            const err = @abs(m * @as(f64, reciprocal(m_bits)) - 1);
            worst = @max(worst, err);
        }
    }

    try testing.expect(worst <= 0x1p-22);
}

test "quantizeRow: each value lies within input_error_max of the block max of its input" {
    var prng: std.Random.DefaultPrng = .init(0x9801);
    const r = prng.random();
    const k = 2304;
    var a: [k]f32 = undefined;
    var words: [rowWords(k)]u32 = undefined;
    for (0..64) |round| {
        // Each block draws its own range, so the blocks span many binades.
        for (0..k / block_values) |g| {
            const span = std.math.pow(f32, 2, @floatFromInt(r.intRangeAtMost(i32, -30, 30)));
            for (a[g * block_values ..][0..block_values]) |*v| {
                v.* = (r.float(f32) * 2 - 1) * span;
            }
        }
        if (round % 8 == 0) {
            a[r.uintLessThan(usize, k)] = 0;
        }

        quantizeRow(&a, &words);
        for (0..k / block_values) |g| {
            const block = a[g * block_values ..][0..block_values];
            var m: f64 = 0;
            for (block) |v| {
                m = @max(m, @abs(@as(f64, v)));
            }
            const e: f64 = scaleAt(&words, k, g);
            for (block, 0..) |v, i| {
                const got = @as(f64, @floatFromInt(qAt(&words, g * block_values + i))) * e;
                try testing.expect(@abs(got - v) <= input_error_max * m);
            }
        }
    }
}

test "signedBytes negates the flagged magnitude bytes of every grid entry and sign pattern" {
    for (0..256) |index| {
        const words = gridWords(@intCast(index));
        const entry = quant_decode.iq2xxs_grid[index];
        for (0..16) |pattern| {
            for (words, 0..) |mag, half| {
                const got = signedBytes(mag, @intCast(pattern));
                for (0..4) |b| {
                    const m: i16 = entry[4 * half + b];
                    const want: i16 = if ((pattern >> @intCast(b)) & 1 == 1) -m else m;
                    const byte: u8 = @truncate(got >> @intCast(8 * b));
                    try testing.expectEqual(want, @as(i8, @bitCast(byte)));
                }
            }
        }
    }
}

test "unitDot: the sum of the IQ2_XXS levels times q, over the odd scale of the group" {
    var prng: std.Random.DefaultPrng = .init(0x9802);
    const r = prng.random();
    var block: [66]u8 = undefined;
    for (0..200) |_| {
        r.bytes(&block);
        var q: [unit_values]i8 = undefined;
        for (0..32) |unit| {
            for (&q) |*x| {
                x.* = r.intRangeAtMost(i8, -127, 127);
            }
            const word = std.mem.readInt(u32, block[2 + 8 * (unit / 4) ..][4..8], .little);
            const odd: i32 = @intCast(2 * (word >> 28) + 1);
            var sum: i32 = 0;
            for (q, 0..) |x, i| {
                sum += @as(i32, quant_decode.iq2XxsLevel(&block, 8 * unit + i)) * x;
            }
            try testing.expectEqual(sum, odd * unitDot(&block, unit, &q));
        }
    }
}

/// An IQ2_XXS row of `blocks` blocks with d = 2^-10 and random codes.
fn exactRow(r: std.Random, row: []u8) void {
    r.bytes(row);
    for (0..row.len / 66) |b| {
        const d: f16 = 0x1p-10;
        std.mem.writeInt(u16, row[b * 66 ..][0..2], @bitCast(d), .little);
    }
}

test "linearIq2XxsQ8: the exact sum when every term and partial is exact, at 1, 2, 4 segments" {
    var prng: std.Random.DefaultPrng = .init(0x9803);
    const r = prng.random();
    const k = 1024;
    var row: [k / 256 * 66]u8 = undefined;
    var a: [k]f32 = undefined;
    var words: [rowWords(k)]u32 = undefined;
    for (0..20) |_| {
        exactRow(r, &row);
        // Each block holds 127 at its first value, so its scale is f32(127 * f32(1 / 127)) = 1.
        for (&a, 0..) |*v, i| {
            v.* = if (i % block_values == 0) 127 else @floatFromInt(r.intRangeAtMost(i32, -3, 3));
        }
        quantizeRow(&a, &words);
        for (0..k / block_values) |g| {
            try testing.expectEqual(@as(f32, 1), scaleAt(&words, k, g));
        }

        // Every term is 2^-13 times an integer, and the integers of any partial sum stay under
        // 32 * 31 * 6400 + 96 * 31 * 1032 < 2^24, so every sum is exact in f32.
        var exact: f64 = 0;
        for (0..k) |i| {
            const value: f64 = quant_decode.iq2XxsValue(row[i / 256 * 66 ..][0..66], i % 256);
            exact += value * @as(f64, @floatFromInt(qAt(&words, i)));
        }
        for ([_]usize{ 1, 2, 4 }) |segments| {
            try testing.expectEqual(exact, @as(f64, linearIq2XxsQ8(&row, &words, segments)));
        }
    }
}

test "linearIq2XxsQ8: lane partials, then the tree of 32 lanes, not the sum in unit order" {
    var prng: std.Random.DefaultPrng = .init(0x9804);
    const r = prng.random();
    const k = 512;
    var row: [k / 256 * 66]u8 = undefined;
    var a: [k]f32 = undefined;
    var words: [rowWords(k)]u32 = undefined;
    var discriminated: u32 = 0;
    for (0..50) |_| {
        r.bytes(&row);
        for (0..k / 256) |b| {
            const d: f16 = @floatCast(0.005 + 0.02 * r.float(f32));
            std.mem.writeInt(u16, row[b * 66 ..][0..2], @bitCast(d), .little);
        }
        for (&a) |*v| {
            v.* = r.float(f32) * 2 - 1;
        }
        quantizeRow(&a, &words);

        // 64 units: lane L owns units L and L + 32, then the tree folds lanes 16, 8, 4, 2, 1 apart.
        var lane: [lanes]f32 = undefined;
        for (&lane, 0..) |*p, l| {
            p.* = (0 + unitTerm(&row, &words, l)) + unitTerm(&row, &words, l + 32);
        }
        var half: usize = 16;
        while (half >= 1) : (half /= 2) {
            for (0..half) |i| {
                lane[i] = lane[i] + lane[i + half];
            }
        }
        const got = linearIq2XxsQ8(&row, &words, 1);
        try testing.expectEqual(@as(u32, @bitCast(lane[0])), @as(u32, @bitCast(got)));

        var serial: f32 = 0;
        for (0..k / unit_values) |u| {
            serial += unitTerm(&row, &words, u);
        }
        discriminated += @intFromBool(@as(u32, @bitCast(serial)) != @as(u32, @bitCast(got)));
    }

    // The cases tell the two orders apart, so a test of the order can fail.
    try testing.expect(discriminated > 0);
}
