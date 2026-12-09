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
//   Under FRAMES the weights of expert e sit in frame f = frames[1 + e] of its layer, and
//   frames[0] = D is the count of device frames. Frame f < D is index f of the device part, and
//   frame f >= D is index f - D of the host part. SPAN_FRAME is that index, and the expert else.
//   Each part holds the bytes of one expert at index * stride, so a unit reads the same bytes
//   from either part and adds them in the same order.
//
// Schedule
//   grid       (min(G, GRID_X), ceil(G / GRID_X), 1), with G = ceil(n / (4 / segments * OUTPUTS)).
//              Under GROUPED: (ceil(G / sets), slots, 1), and G must fit GRID_X.
//   workgroup  128 lanes as 4 waves of 32. Wave v owns output group v / segments and k segment
//              v % segments. A workgroup owns 4 / segments groups of OUTPUTS outputs: one output
//              set. Under GROUPED it walks `sets` adjacent output sets of its slot, so the setup
//              and the pairs of a chunk serve each set. Pass 1 then decodes UNITS_AHEAD units for
//              each step and issues their loads before the adds.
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
//   Under GROUPED a slot past the used count exits after the setup. The exit depends on the
//   workgroup alone, so every lane of the workgroup takes it. The slot, the offsets, and the
//   setup tables load in one step, so a workgroup waits for two loads before the pairs.
//   Under FRAMES the two table words load with the offsets. Pass 1 has one loop for each tier
//   behind one branch, and a workgroup has one expert, so every lane takes the same loop. Each
//   loop issues the loads of the default form in the same order.
//
// Numerics
//   Every add of pass 2 is `precise`. With the segments from the shape alone, no blob reorders an
//   add, and row r gets the one-row bits. Neither `sets` nor UNITS_AHEAD changes the order of an
//   add. The include declares no tolerance: each kernel states its own bound.
//
// Defines
//   SPAN_SETUP       the declarations that the decode reads, after the lane map
//   SPAN_UNITS       the units of one output row
//   SPAN_UNIT(u, TIER)  the terms of unit u for each row and output, into partial[r][o]
//   SPAN_STORE(g, r, o)  the write of line `local`: group g, chunk row r, output o
//   GROUPED     the grouped form: the grid y axis walks the group slots of a step, and the push
//               constants hold `sets` after `pair_div`
//   FRAMES      the frame form of GROUPED: TIER names the weight bindings, `<part>_buf` for the
//               device part and `<part>_host` for the host part, and `frames_buf` holds the table

// -- configuration ----------------------------------------------------------
#if !defined(GRID_X) || !defined(OUTPUTS) || !defined(ROWS)
#error "GRID_X, OUTPUTS, and ROWS must come from the build (the vulkan_shaders table)"
#endif

#if defined(INPUT_F32) == defined(INPUT_Q8)
#error "exactly one input form must come from the build: INPUT_F32 or INPUT_Q8"
#endif

#if !defined(SPAN_SETUP) || !defined(SPAN_UNITS) || !defined(SPAN_UNIT) || !defined(SPAN_STORE)
#error "the kernel must define the four span hooks before it includes span_body.glsl"
#endif

#if defined(FRAMES) && !defined(GROUPED)
#error "FRAMES needs GROUPED: a frame holds the weights of one expert"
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
// The reduce of both forms: the tree of the header, then the store of the first `lines` threads.
// The shape depends on segments alone, so every blob adds in one order.
#define SPAN_REDUCE \
    uint line_len = segments * LANES + 1u; \
    for (uint r = 0u; r < ROWS; ++r) { \
        for (uint o = 0u; o < OUTPUTS; ++o) { \
            uint line = (group * ROWS + r) * OUTPUTS + o; \
            lds_partials[line * line_len + seg * LANES + lane] = partial[r][o]; \
        } \
    } \
    barrier(); \
    uint lines = groups * ROWS * OUTPUTS; \
    uint level_shift = uint(findLSB(segments * LANES)); \
    while (level_shift > 0u) { \
        level_shift -= 1u; \
        uint half_len = 1u << level_shift; \
        uint pairs = lines << level_shift; \
        for (uint t = local; t < pairs; t += WAVES * LANES) { \
            uint at = (t >> level_shift) * line_len + (t & (half_len - 1u)); \
            precise float sum = lds_partials[at]; \
            sum += lds_partials[at + half_len]; \
            lds_partials[at] = sum; \
        } \
        barrier(); \
    } \
    if (local < lines) { \
        uint g = local / (ROWS * OUTPUTS); \
        uint r = (local / OUTPUTS) % ROWS; \
        uint o = local % OUTPUTS; \
        SPAN_STORE(g, r, o) \
    }

#ifdef GROUPED
// A step of pass 1 issues the loads of UNITS_AHEAD units before their adds, in unit order. A
// blob with more rows holds more registers for each unit, so it takes fewer units.
#if ROWS == 1
#define UNITS_AHEAD 4
#elif ROWS <= 3
#define UNITS_AHEAD 2
#else
#define UNITS_AHEAD 1
#endif

#if UNITS_AHEAD == 4
#define SPAN_AHEAD(u, TIER) \
    { uint u_0 = u; SPAN_UNIT(u_0, TIER) } \
    { uint u_1 = u + LANES; SPAN_UNIT(u_1, TIER) } \
    { uint u_2 = u + 2u * LANES; SPAN_UNIT(u_2, TIER) } \
    { uint u_3 = u + 3u * LANES; SPAN_UNIT(u_3, TIER) }
#elif UNITS_AHEAD == 2
#define SPAN_AHEAD(u, TIER) \
    { uint u_0 = u; SPAN_UNIT(u_0, TIER) } \
    { uint u_1 = u + LANES; SPAN_UNIT(u_1, TIER) }
#else
#define SPAN_AHEAD(u, TIER) \
    { uint u_0 = u; SPAN_UNIT(u_0, TIER) }
#endif

// Pass 1 over the weights of one tier: the terms of the units of this lane, UNITS_AHEAD units for
// each step of the loop.
#define SPAN_PASS1(TIER) \
    uint u = unit_begin + lane; \
    for (; u + uint(UNITS_AHEAD - 1) * LANES < unit_end; u += uint(UNITS_AHEAD) * LANES) { \
        SPAN_AHEAD(u, TIER) \
    } \
    for (; u < unit_end; u += LANES) { \
        SPAN_UNIT(u, TIER) \
    }

// The index of the weights of the slot in their part.
#ifdef FRAMES
#define SPAN_FRAME frame_at
#else
#define SPAN_FRAME expert
#endif

void main() {
    uint local = gl_LocalInvocationID.x;
    uint wave = local / LANES;
    uint lane = local % LANES;
    uint segments = params.segments;
    uint groups = WAVES / segments;
    uint group = wave / segments;
    uint seg = wave % segments;
    uint slot = gl_WorkGroupID.y;

    // The slot and its pair range load before the setup, so their latency overlaps the setup
    // loads. A slot past the used count reads the range of expert 0 and exits below.
    uint used_count = used_buf.data[0];
    uint slot_expert = used_buf.data[1u + slot];
    uint expert = slot < used_count ? slot_expert : 0u;
    uint pair_first = offsets_buf.data[expert];
    uint pair_count = offsets_buf.data[expert + 1u] - pair_first;
#ifdef FRAMES
    // The frame of the expert, and its tier and its index in the part of that tier.
    uint frames_dev = frames_buf.data[0];
    uint frame = frames_buf.data[1u + expert];
    bool host_tier = frame >= frames_dev;
    uint frame_at = host_tier ? frame - frames_dev : frame;
#endif

    // The host passes a k of whole blocks, so the segments split the units evenly.
    SPAN_SETUP
    if (slot >= used_count) {
        return;
    }

    uint seg_units = SPAN_UNITS / segments;
    uint unit_begin = seg * seg_units;
    uint unit_end = unit_begin + seg_units;
    uint set_outputs = groups * OUTPUTS;
    uint wg_total = (params.n + set_outputs - 1u) / set_outputs;
    uint wg_first = gl_WorkGroupID.x * params.sets;
    uint wg_end = min(wg_first + params.sets, wg_total);

    // A chunk row past the pairs of the slot reads the last pair and writes nothing.
    for (uint chunk = 0u; chunk < pair_count; chunk += ROWS) {
        uint chunk_rows = min(ROWS, pair_count - chunk);
        if (local < ROWS) {
            lds_pairs[local] = order_buf.data[pair_first + chunk + min(local, chunk_rows - 1u)];
        }
        barrier();

        // The workgroup walks `sets` output sets, so the setup and the pairs serve each of them.
        for (uint wg = wg_first; wg < wg_end; ++wg) {
            uint j0 = (wg * groups + group) * OUTPUTS;
            float partial[ROWS][OUTPUTS];
            for (uint r = 0u; r < ROWS; ++r) {
                for (uint o = 0u; o < OUTPUTS; ++o) {
                    partial[r][o] = 0.0;
                }
            }

#ifdef FRAMES
            if (host_tier) {
                SPAN_PASS1(host)
            } else {
                SPAN_PASS1(buf)
            }
#else
            SPAN_PASS1(buf)
#endif

            SPAN_REDUCE

            // The next set or chunk writes the lines and the pairs that this store reads.
            barrier();
        }
    }
}
#else
void main() {
    uint local = gl_LocalInvocationID.x;
    uint wave = local / LANES;
    uint lane = local % LANES;
    uint segments = params.segments;
    uint groups = WAVES / segments;
    uint group = wave / segments;
    uint seg = wave % segments;
    uint wg = gl_WorkGroupID.y * GRID_X + gl_WorkGroupID.x;
    uint j0 = (wg * groups + group) * OUTPUTS;

    // The host passes a k of whole blocks, so the segments split the units evenly.
    SPAN_SETUP
    uint seg_units = SPAN_UNITS / segments;
    uint unit_begin = seg * seg_units;
    uint unit_end = unit_begin + seg_units;

    float partial[ROWS][OUTPUTS];
    for (uint r = 0u; r < ROWS; ++r) {
        for (uint o = 0u; o < OUTPUTS; ++o) {
            partial[r][o] = 0.0;
        }
    }

    // Pass 1: add the terms of the units of this lane.
    for (uint u = unit_begin + lane; u < unit_end; u += LANES) {
        SPAN_UNIT(u, buf)
    }

    SPAN_REDUCE
}
#endif
