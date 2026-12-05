// hadamard_block: y = H * (D * x) on one block of 1024 values, the body the rotating kernels share.
//
// What
//   A folded weight reads its input rotated: the signs D first, then the normalized Sylvester
//   Hadamard matrix H of order 1024. A kernel includes this file, and each of its 256 lanes calls
//   `hadamardBlock` once per block. The file declares no binding: the caller loads x and the signs.
//
// Math
//   The body runs the operations of the CPU rotation in the CPU order:
//
//     v[j]                = x[j] * sign[j] * 2^-5                 for j < 1024
//     (v[j], v[j + len])  = (v[j] + v[j + len], v[j] - v[j + len])
//                           for len = 1, 2, 4, .. 512 ascending, each j with bit `len` clear
//
//   2^-5 is 1 / sqrt(1024). Stage s = 0 .. 4 runs the two passes len = 4^s and len = 2 * 4^s.
//   In stage s, slot i < 4 of lane t < 256 holds the value of this index:
//
//     stageIndex(s, t, i) = t % 4^s + 4^s * i + 4^(s + 1) * (t / 4^s)
//
//   The index is the 10-bit number with i in the bits 2s and 2s + 1 and with the 8 bits of t, in
//   order, in the other bits. So every stage is a bijection of (lane, slot) onto the block. The
//   slots of a lane sit 4^s apart, so the pairs of both passes of the stage stay inside one lane:
//
//     a = v0 + v1, b = v0 - v1, c = v2 + v3, d = v2 - v3
//     v0 = a + c,  v1 = b + d,  v2 = a - c,  v3 = b - d
//
// Schedule
//   workgroup  256 lanes. One workgroup owns one block, and the caller sets the grid.
//   lane       Lane t holds 4 values in registers, and their indices change with the stage.
//
//     pass 1  stage 0  the signs, the scale, len 1 and 2 on x[4t .. 4t + 3]
//     pass 2  stage 1  an exchange, then len 4 and 8
//     pass 3  stage 2  an exchange, then len 16 and 32
//     pass 4  stage 3  an exchange, then len 64 and 128
//     pass 5  stage 4  an exchange, then len 256 and 512: slot i holds y[t + 256 i]
//
//   An exchange stores the 4 slots at their indices of the stage that ends, passes one barrier,
//   and loads the 4 slots of the next stage. Between two barriers a lane touches only its own 4
//   indices, so one barrier per exchange is enough.
//
// Memory
//   The array holds the block between two stages. The driver limit is 32 KiB.
//
//     hadamard_lds  [1024] f32  4 KiB  the values of the block at the indices of a stage
//
// Hardware
//   Waves: 256 lanes are 8 wave32 waves.
//   Registers: the 4 values of a lane are named scalars. An array with an index that changes at
//   run time goes to scratch memory.
//   Barriers: 4 per block. Every lane of the workgroup must reach each one, so a caller keeps
//   every lane alive up to the call and masks only its own stores.
//
// Numerics
//   Bit-exact against `rotateInput` of `src/ops/hadamard.zig` with no regroup, while every value
//   from the scale on is zero or normal: a device can flush a subnormal value. A nonzero input
//   below 2^-121 has a subnormal scaled value, and nonzero inputs of at least 2^-97 keep every
//   sum normal. A device can also choose the sign of a zero. The sign and the scale are exact
//   products, and a pass does one add or one subtract per value. Every value is `precise` from
//   the sign multiply on, so the device compiler cannot fuse the scale into the first add.
//
// Defines
//   HADAMARD_BLOCK  limits.hadamard_block, the values of one block. The 5 stages cover 10 index
//                   bits, so the only legal value is 1024.

// -- configuration ----------------------------------------------------------
#ifndef HADAMARD_BLOCK
#error "HADAMARD_BLOCK must come from the build (limits.hadamard_block)"
#endif

#if HADAMARD_BLOCK != 1024
#error "HADAMARD_BLOCK must be 1024: the 5 stages cover 10 index bits"
#endif

// 1 / sqrt(HADAMARD_BLOCK). It is a power of two, so the product is exact.
#define HADAMARD_SCALE 0.03125

// -- bindings ---------------------------------------------------------------
shared float hadamard_lds[HADAMARD_BLOCK];

// -- helpers ----------------------------------------------------------------
// The index of slot `i` of lane `t` in stage `s`. `q` is 4^s.
uint hadamardStageIndex(uint s, uint t, uint i) {
    uint q = 1u << (2u * s);
    return t % q + q * i + 4u * q * (t / q);
}

// The two passes of one stage on the 4 slots of one lane: the slot pairs (0, 1) and (2, 3), then
// the slot pairs (0, 2) and (1, 3).
void hadamardLaneStage(inout precise float v0, inout precise float v1,
                       inout precise float v2, inout precise float v3) {
    precise float a = v0 + v1;
    precise float b = v0 - v1;
    precise float c = v2 + v3;
    precise float d = v2 - v3;
    v0 = a + c;
    v1 = b + d;
    v2 = a - c;
    v3 = b - d;
}

// Store the slots of stage `s - 1`, then load the slots of stage `s`.
void hadamardExchange(uint s, uint lane, inout precise float v0, inout precise float v1,
                      inout precise float v2, inout precise float v3) {
    hadamard_lds[hadamardStageIndex(s - 1u, lane, 0u)] = v0;
    hadamard_lds[hadamardStageIndex(s - 1u, lane, 1u)] = v1;
    hadamard_lds[hadamardStageIndex(s - 1u, lane, 2u)] = v2;
    hadamard_lds[hadamardStageIndex(s - 1u, lane, 3u)] = v3;
    barrier();

    v0 = hadamard_lds[hadamardStageIndex(s, lane, 0u)];
    v1 = hadamard_lds[hadamardStageIndex(s, lane, 1u)];
    v2 = hadamard_lds[hadamardStageIndex(s, lane, 2u)];
    v3 = hadamard_lds[hadamardStageIndex(s, lane, 3u)];
}

// Rotate one block. Lane `lane` passes x[4 * lane + i] and its sign in component i, and it gets
// y[lane + 256 * i] in component i. All 256 lanes of the workgroup call it together.
void hadamardBlock(uint lane, vec4 x, vec4 signs, out vec4 y) {
    // Pass 1: the signs, the scale, and the passes len = 1 and 2.
    precise float v0 = x.x * signs.x;
    precise float v1 = x.y * signs.y;
    precise float v2 = x.z * signs.z;
    precise float v3 = x.w * signs.w;
    v0 = v0 * HADAMARD_SCALE;
    v1 = v1 * HADAMARD_SCALE;
    v2 = v2 * HADAMARD_SCALE;
    v3 = v3 * HADAMARD_SCALE;
    hadamardLaneStage(v0, v1, v2, v3);

    // Pass 2: the passes len = 4 and 8.
    hadamardExchange(1u, lane, v0, v1, v2, v3);
    hadamardLaneStage(v0, v1, v2, v3);

    // Pass 3: the passes len = 16 and 32.
    hadamardExchange(2u, lane, v0, v1, v2, v3);
    hadamardLaneStage(v0, v1, v2, v3);

    // Pass 4: the passes len = 64 and 128.
    hadamardExchange(3u, lane, v0, v1, v2, v3);
    hadamardLaneStage(v0, v1, v2, v3);

    // Pass 5: the passes len = 256 and 512. Slot i then holds y[lane + 256 * i].
    hadamardExchange(4u, lane, v0, v1, v2, v3);
    hadamardLaneStage(v0, v1, v2, v3);
    y = vec4(v0, v1, v2, v3);
}
