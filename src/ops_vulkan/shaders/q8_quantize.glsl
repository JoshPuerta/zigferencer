// q8_quantize: the q8 input form of one row, from a copy of the row in shared memory.
//
// What
//   The epilogue of a kernel that writes the input of a q8 matmul. The kernel copies its f32 row
//   to shared memory, passes a barrier, and calls `q8QuantizeRow`. The words go to `q8_buf`, which
//   the kernel declares, in the row layout of `src/ops/q8_input.zig`.
//
// Math
//   Block g of the row holds a_i, i in [32 g, 32 g + 32), and M = max_i (bits(a_i) & 0x7FFFFFFF):
//
//     M >= Q8_TOP     q_i = 0, e_g = NaN               Inf, NaN, and |a| >= 2^64
//     M <  Q8_FLOOR   q_i = 0, e_g = 0                 the zero block and |a| < 2^-64
//     else            m = float(M), y = bits(Q8_SEED - M), then three times y = y * (2 - m * y)
//                     q_i = clamp(roundEven(a_i * (127 * y)), -127, 127), e_g = m * Q8_STEP
//
//   Word w < d / 4 of the row holds q[4 w + b] in byte b, and word d / 4 + g holds e_g.
//
// Schedule
//   lane       Lane l of the caller owns the blocks l, l + lane_count, ... of the row.
//
// Hardware
//   A lane reads the 32 adjacent floats of its block from shared memory and writes 9 words. The
//   pass runs once per row, after the row is complete.
//
// Numerics
//   Bit-exact against `quantizeRow` of `src/ops/q8_input.zig`. The tests of M read the bits, and
//   every multiply and subtract is `precise`, so each rounds once. The cuts keep m, y, and the
//   step normal. A value under 2^-126 in a live block gives q = 0 with or without a flush.
//
// Defines
//   Q8_ROW(j)  the kernel defines it: the f32 value j of the row in its shared memory

// -- configuration ----------------------------------------------------------
#ifndef Q8_ROW
#error "the kernel must define Q8_ROW(j) before it includes q8_quantize.glsl"
#endif

// `src/ops/q8_input.zig` holds the same constants.
#define Q8_TOP 0x5F800000u
#define Q8_FLOOR 0x1F800000u
#define Q8_NAN 0x7FC00000u
#define Q8_SEED 0x7EF311C7u
#define Q8_STEP uintBitsToFloat(0x3C010204u)

// -- helpers ----------------------------------------------------------------

// The 4 values of `a` as the int8 bytes of one word, at the step `inv`.
uint q8Pack(vec4 a, float inv) {
    precise float tx = a.x * inv;
    precise float ty = a.y * inv;
    precise float tz = a.z * inv;
    precise float tw = a.w * inv;
    ivec4 q = clamp(ivec4(roundEven(vec4(tx, ty, tz, tw))), ivec4(-127), ivec4(127));
    uvec4 b = uvec4(q) & 0xFFu;
    return b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
}

// Block g of the row: 8 words of values from `dst`, and the scale word at `scale_at`.
void q8QuantizeBlock(uint g, uint dst, uint scale_at) {
    uint m_bits = 0u;
    for (uint i = 0u; i < 32u; ++i) {
        m_bits = max(m_bits, floatBitsToUint(Q8_ROW(32u * g + i)) & 0x7FFFFFFFu);
    }

    bool live = m_bits >= Q8_FLOOR && m_bits < Q8_TOP;
    precise float inv = 0.0;
    precise float e = m_bits >= Q8_TOP ? uintBitsToFloat(Q8_NAN) : 0.0;
    if (live) {
        // The reciprocal of m takes three Newton steps from the seed of the bits. The source
        // writes each step out, because the loop unroller drops NoContraction from its copies.
        precise float m = uintBitsToFloat(m_bits);
        precise float y = uintBitsToFloat(Q8_SEED - m_bits);
        precise float my = m * y;
        precise float gap = 2.0 - my;
        y = y * gap;
        my = m * y;
        gap = 2.0 - my;
        y = y * gap;
        my = m * y;
        gap = 2.0 - my;
        y = y * gap;
        inv = 127.0 * y;
        e = m * Q8_STEP;
    }

    for (uint w = 0u; w < 8u; ++w) {
        uint at = 32u * g + 4u * w;
        vec4 a = vec4(Q8_ROW(at), Q8_ROW(at + 1u), Q8_ROW(at + 2u), Q8_ROW(at + 3u));
        q8_buf.data[dst + w] = live ? q8Pack(a, inv) : 0u;
    }

    q8_buf.data[scale_at] = floatBitsToUint(e);
}

// The row `row` of d values: the lane owns the blocks lane, lane + lane_count, ...
void q8QuantizeRow(uint row, uint lane, uint lane_count, uint d) {
    uint words = d / 4u + d / 32u;
    for (uint g = lane; g < d / 32u; g += lane_count) {
        q8QuantizeBlock(g, row * words + 8u * g, row * words + d / 4u + g);
    }
}
