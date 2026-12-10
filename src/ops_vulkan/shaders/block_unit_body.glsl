// block_unit_body: the main of the one-row blob of the Q4_K and Q5_K span kernels, whose decode
// steps one block unit a lane.
//
// What
//   A K-quant kernel declares its bindings, its push constants, and the four hooks of
//   `span_body.glsl`, then includes this file in its one-row blob. SPAN_UNIT decodes one block
//   unit: the input vec4s L and L + 32 of one block, L < 32. The chunk blobs of 2 to 8 rows
//   include `span_body.glsl` and step one vec4 a lane.
//
// Math
//   An output of k values holds U = k / 8 block units. Unit u holds the vec4s
//   64 (u / 32) + u % 32 and 64 (u / 32) + u % 32 + 32. Segment seg owns the units
//   [seg * U / segments, (seg + 1) * U / segments), and lane L owns the units L, L + 32, ... of it.
//   The host runs this blob only when each segment holds whole blocks (`blobRowsOf`). So lane L
//   adds vec4 L, then vec4 L + 32, of each block of its segment, blocks ascending. That is the
//   order of the vec4 loop of `span_body.glsl`. Pass 2 is the tree of `span_body.glsl`, so each
//   output keeps the bits of the chunk blobs.
//
// Schedule
//   The grid, the workgroup, the lane map, and the tree of `span_body.glsl` at ROWS = 1.
//
//     pass 1  sum     each lane adds the terms of its block units, 2 units a step, so the loads
//                     of 4 vec4s issue before their adds
//     pass 2  reduce  the tree over each line of 32 * segments partials, one barrier a level
//
// Memory
//   LDS: one line for each group and output, and the pair of the chunk.
//
//     lds_partials  [OUTPUTS * 132] f32  lines of 32 * segments + 1 floats
//     lds_pairs     [ROWS] u32           the pair of the chunk
//
// Hardware
//   The macros write out the one row and each output, so every index of a local is a constant.
//   The blob then holds no local array and no scratch memory. The hooks take the input row of
//   chunk row r as SPAN_ROW(r), which the chunk loads once, so a unit holds no divide. A slot past
//   the used count exits after the setup, for every lane of the workgroup.
//
// Numerics
//   Every add of pass 2 is `precise`. The include declares no tolerance: each kernel states its
//   own bound.
//
// Defines
//   SPAN_SETUP, SPAN_UNITS, SPAN_UNIT, SPAN_STORE  the hooks of `span_body.glsl`. SPAN_UNIT adds
//                  into partial[0][0..3] with constant indices.
//   SPAN_ROW(r)    the first input word of chunk row r, from this file

// -- configuration ----------------------------------------------------------
#if ROWS != 1 || OUTPUTS != 4 || !defined(GROUPED) || !defined(FRAMES)
#error "the block unit body is the grouped frame form at one row of 4 outputs"
#endif

#if !defined(SPAN_SETUP) || !defined(SPAN_UNITS) || !defined(SPAN_UNIT) || !defined(SPAN_STORE)
#error "the kernel must define the four span hooks before it includes block_unit_body.glsl"
#endif

#define WAVES 4u
#define LANES 32u
#define LINE_LEN (WAVES * LANES + WAVES)

// A step takes 2 block units, which hold the 4 vec4s that the one-row span blob loads ahead.
#define UNITS_AHEAD 2

shared float lds_partials[OUTPUTS * LINE_LEN];
shared uint lds_pairs[ROWS];

// -- main -------------------------------------------------------------------
#define SPAN_AHEAD(u, TIER) \
    { uint u_0 = u; SPAN_UNIT(u_0, TIER) } \
    { uint u_1 = u + LANES; SPAN_UNIT(u_1, TIER) }

// Pass 1 over the weights of one tier: the terms of the units of this lane in its segment.
#define SPAN_PASS1(TIER) \
    uint u = unit_begin + lane; \
    for (; u + uint(UNITS_AHEAD - 1) * LANES < unit_end; u += uint(UNITS_AHEAD) * LANES) { \
        SPAN_AHEAD(u, TIER) \
    } \
    for (; u < unit_end; u += LANES) { \
        SPAN_UNIT(u, TIER) \
    }

#define SPAN_FRAME frame_at
#define SPAN_ROW(r) row_base

#define ZERO_PARTIALS \
    partial[0][0] = 0.0; \
    partial[0][1] = 0.0; \
    partial[0][2] = 0.0; \
    partial[0][3] = 0.0;

// The line entry of this lane for output o of its group.
#define WAVE_LINE(o) \
    lds_partials[(group * OUTPUTS + o) * line_len + seg * LANES + lane] = partial[0][o];

void main() {
    uint local = gl_LocalInvocationID.x;
    uint wave = local / LANES;
    uint lane = local % LANES;
    uint segments = params.segments;
    uint groups = WAVES / segments;
    uint group = wave / segments;
    uint seg = wave % segments;
    uint line_len = segments * LANES + 1u;

    // The slot and its pair range load before the setup, as in `span_body.glsl`.
    uint slot = gl_WorkGroupID.y;
    uint used_count = used_buf.data[0];
    uint slot_expert = used_buf.data[1u + slot];
    uint expert = slot < used_count ? slot_expert : 0u;
    uint pair_first = offsets_buf.data[expert];
    uint pair_count = offsets_buf.data[expert + 1u] - pair_first;
    uint frames_dev = frames_buf.data[0];
    uint frame = frames_buf.data[1u + expert];
    bool host_tier = frame >= frames_dev;
    uint frame_at = host_tier ? frame - frames_dev : frame;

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

    for (uint chunk = 0u; chunk < pair_count; chunk += ROWS) {
        uint chunk_rows = min(ROWS, pair_count - chunk);
        if (local < ROWS) {
            lds_pairs[local] = order_buf.data[pair_first + chunk + min(local, chunk_rows - 1u)];
        }
        barrier();

        uint row_base = (lds_pairs[0] / params.pair_div) * vecs;
        for (uint wg = wg_first; wg < wg_end; ++wg) {
            uint j0 = (wg * groups + group) * OUTPUTS;
            float partial[ROWS][OUTPUTS];
            ZERO_PARTIALS
            // A workgroup has one expert, so every lane takes one branch.
            if (host_tier) {
                SPAN_PASS1(host)
            } else {
                SPAN_PASS1(buf)
            }

            WAVE_LINE(0)
            WAVE_LINE(1)
            WAVE_LINE(2)
            WAVE_LINE(3)
            barrier();

            // The reduce: the tree of `span_body.glsl` over each line of 32 * segments entries.
            uint lines = groups * OUTPUTS;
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
                uint g = local / OUTPUTS;
                uint r = 0u;
                uint o = local % OUTPUTS;
                SPAN_STORE(g, r, o)
            }

            // The next set or chunk writes the lines and the pairs that this store reads.
            barrier();
        }
    }
}
