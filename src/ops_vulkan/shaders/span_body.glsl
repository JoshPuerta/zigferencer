// span_body: the shared main of the span matvecs: the lane map, the k segments, the rows, and the
// tree of pass 2. Each quant gives the decode of one lane step through four hooks.
//
// What
//   A span kernel declares its bindings, its push constants (`k`, `n`, `segments` first), and
//   its decode, then includes this file. The file holds the shared memory and `main`. The decode
//   of a quant reads one unit of a row per lane step: a code word, or an input vec4.
//
// Math
//   An output row of k elements has U units. The segment `seg` of a wave owns the units
//   [seg * U / segments, (seg + 1) * U / segments), and lane L owns the units L, L + 32, ... of
//   it. For output j and row r:
//
//     partial(r, j, L) = the terms of the units of lane L, units ascending, as SPAN_UNIT adds
//     out[r][j]        = the fixed tree sum of pass 2 over the partials of the 32 * segments
//                        lanes of j
//
//   Under GROUPED the grid row y is a group slot: one used expert and its pairs. The pairs
//   run in chunks of ROWS, and chunk row r takes pair `order[offsets[e] + ROWS * c + r]`. Each
//   chunk row runs the sum of one row, so a pair gets the bits of the row alone.
//
// Schedule
//   grid       (min(G, GRID_X), ceil(G / GRID_X), 1), with G = ceil(n / (4 / segments * OUTPUTS)).
//              Under GROUPED: (G, slots, 1), and G must fit GRID_X.
//   workgroup  128 lanes as 4 waves of 32. Wave v owns output group v / segments and k segment
//              v % segments. A workgroup owns 4 / segments groups of OUTPUTS outputs.
//
//     pass 1  sum     each lane adds its terms for each row and output, then stores the partials
//     pass 2  reduce  a tree over each line of 32 * segments partials: at level h, entry i < h
//                     takes entry i + h, for h = 16 * segments down to 1, one barrier per level.
//                     The 128 threads share the pairs of all lines of a level.
//
//   The tree depends on segments alone, so every ROWS blob adds a line in the same order.
//   Dependent LDS steps of pass 2: a serial chain of 32 * segments, a tree of 5 + log2(segments)
//   levels. A level gives a thread at most OUTPUTS * ROWS / 2 pairs, and they do not wait on
//   each other.
//
// Memory
//   LDS: one line of 32 * segments + 1 floats for each group, row, and output. The lines of a
//   workgroup take OUTPUTS * ROWS * (128 + 4 / segments) floats, at most OUTPUTS * ROWS * 132.
//   At OUTPUTS = 4 and ROWS = 8 that is 16.5 KiB. The driver limit is 32 KiB.
//
//     lds_partials  [OUTPUTS * ROWS * 132] f32  one line per group, row, and output
//     lds_pairs     [ROWS] u32                  GROUPED: the pairs of the chunk
//
// Hardware
//   Pass 2: a level reads adjacent floats of a line, so adjacent threads read different banks.
//   Waves: the map takes groups of 32 lanes, and the only sync is the workgroup barrier. A driver
//   that runs 64-lane waves gives the same bits.
//   Under GROUPED a slot past the used count exits before the first barrier. The exit
//   depends on the workgroup alone, so every lane of the workgroup takes it.
//
// Numerics
//   Every add of pass 2 is `precise`. With the segments from the shape alone, no blob reorders an
//   add, and row r gets the one-row bits. The include declares no tolerance: each kernel states
//   its own bound.
//
// Defines
//   SPAN_SETUP       the declarations that the decode reads, after the lane map
//   SPAN_UNITS       the units of one output row
//   SPAN_UNIT(u)     the terms of unit u for each row and output, into partial[r][o]
//   SPAN_STORE(g, r, o)  the write of line `local`: group g, chunk row r, output o
//   GROUPED     the grouped form: the grid y axis walks the group slots of a step

// -- configuration ----------------------------------------------------------
#if !defined(GRID_X) || !defined(OUTPUTS) || !defined(ROWS)
#error "GRID_X, OUTPUTS, and ROWS must come from the build (the vulkan_shaders table)"
#endif

#ifndef INPUT_F32
#error "INPUT_F32 must come from the build: it is the only input form"
#endif

#if !defined(SPAN_SETUP) || !defined(SPAN_UNITS) || !defined(SPAN_UNIT) || !defined(SPAN_STORE)
#error "the kernel must define the four span hooks before it includes span_body.glsl"
#endif

// Pass 2 gives one thread to each output of each row of each group, and the widest case has 4
// groups at one segment.
#if 4 * OUTPUTS * ROWS > 128
#error "4 * OUTPUTS * ROWS must fit the 128 lanes of pass 2"
#endif

#define WAVES 4u
#define LANES 32u
#define LINE_MAX (WAVES * LANES + WAVES)

shared float lds_partials[OUTPUTS * ROWS * LINE_MAX];
#ifdef GROUPED
shared uint lds_pairs[ROWS];
#endif

// -- main -------------------------------------------------------------------
void main() {
    uint local = gl_LocalInvocationID.x;
    uint wave = local / LANES;
    uint lane = local % LANES;
    uint segments = params.segments;
    uint groups = WAVES / segments;
    uint group = wave / segments;
    uint seg = wave % segments;
#ifdef GROUPED
    uint wg = gl_WorkGroupID.x;
    uint slot = gl_WorkGroupID.y;
    if (slot >= used_buf.data[0]) {
        return;
    }

    uint expert = used_buf.data[1u + slot];
    uint pair_first = offsets_buf.data[expert];
    uint pair_count = offsets_buf.data[expert + 1u] - pair_first;
#else
    uint wg = gl_WorkGroupID.y * GRID_X + gl_WorkGroupID.x;
#endif
    uint j0 = (wg * groups + group) * OUTPUTS;

    // The host passes a k of whole blocks, so the segments split the units evenly.
    SPAN_SETUP
    uint seg_units = SPAN_UNITS / segments;
    uint unit_begin = seg * seg_units;
    uint unit_end = unit_begin + seg_units;

#ifdef GROUPED
    // A chunk row past the pairs of the slot reads the last pair and writes nothing.
    for (uint chunk = 0u; chunk < pair_count; chunk += ROWS) {
        uint chunk_rows = min(ROWS, pair_count - chunk);
        if (local < ROWS) {
            lds_pairs[local] = order_buf.data[pair_first + chunk + min(local, chunk_rows - 1u)];
        }
        barrier();

#endif
    float partial[ROWS][OUTPUTS];
    for (uint r = 0u; r < ROWS; ++r) {
        for (uint o = 0u; o < OUTPUTS; ++o) {
            partial[r][o] = 0.0;
        }
    }

    // Pass 1: add the terms of the units of this lane.
    for (uint u = unit_begin + lane; u < unit_end; u += LANES) {
        SPAN_UNIT(u)
    }

    uint line_len = segments * LANES + 1u;
    for (uint r = 0u; r < ROWS; ++r) {
        for (uint o = 0u; o < OUTPUTS; ++o) {
            uint line = (group * ROWS + r) * OUTPUTS + o;
            lds_partials[line * line_len + seg * LANES + lane] = partial[r][o];
        }
    }
    barrier();

    // Pass 2: a tree over each line. Level h adds entry i + h into entry i for i < h, and h
    // halves down to 1. The shape depends on segments alone, so every blob adds in one order.
    uint lines = groups * ROWS * OUTPUTS;
    uint level_shift = uint(findLSB(segments * LANES));
    while (level_shift > 0u) {
        level_shift -= 1u;
        uint half_len = 1u << level_shift;
        uint pairs = lines << level_shift;
        for (uint t = local; t < pairs; t += WAVES * LANES) {
            uint at = (t >> level_shift) * line_len + (t & (half_len - 1u));
            precise float sum = lds_partials[at];
            sum += lds_partials[at + half_len];
            lds_partials[at] = sum;
        }
        barrier();
    }

    if (local < lines) {
        uint g = local / (ROWS * OUTPUTS);
        uint r = (local / OUTPUTS) % ROWS;
        uint o = local % OUTPUTS;
        SPAN_STORE(g, r, o)
    }

#ifdef GROUPED
        // The next chunk writes the lines that this store reads.
        barrier();
    }
#endif
}
