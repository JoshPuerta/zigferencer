// block_unit_chunk_body: the main of the 8-row chunk blob of the Q4_K and Q5_K span kernels,
// whose decode steps one block unit a lane.
//
// What
//   A K-quant kernel declares its bindings, its push constants, and the four hooks of
//   `span_body.glsl`, then includes this file in its blob of 8 rows. SPAN_UNIT decodes one block
//   unit: the input vec4s L and L + 32 of one block, L < 32. After the pairs of a chunk load, the
//   workgroup computes the first input word of each chunk row once. The hooks read it as
//   SPAN_ROW(r), so a unit holds no LDS read of a pair and no divide by `pair_div`.
//
// Math
//   The units, the segments, and the lane order of `block_unit_body.glsl`. The host runs this blob
//   only when each segment holds whole blocks (`blobRowsOf`). So lane L adds vec4 L, then vec4
//   L + 32, of each block of its segment, blocks ascending, for each chunk row. That is the order
//   of the vec4 loop of `span_body.glsl`. Pass 2 is the tree of `span_body.glsl`. A chunk row past
//   the pairs of the slot reads the last pair. The hooks skip its terms, and the store writes
//   nothing for it. So each pair keeps the bits of its row alone.
//
// Schedule
//   The grid, the workgroup, the lane map, and the tree of `span_body.glsl` under GROUPED at
//   ROWS = 8. A step of pass 1 takes one block unit.
//
// Memory
//   LDS: the lines and the pairs of `span_body.glsl`.
//
//     lds_partials  [OUTPUTS * ROWS * 132] f32  16.5 KiB
//     lds_pairs     [ROWS] u32                  the pairs of the chunk
//
// Hardware
//   The 8 row words are uniform for the workgroup. A slot past the used count exits after the
//   setup, for every lane of the workgroup.
//
// Numerics
//   Every add of pass 2 is `precise`. The include declares no tolerance: each kernel states its
//   own bound.
//
// Defines
//   SPAN_SETUP, SPAN_UNITS, SPAN_UNIT, SPAN_STORE  the hooks of `span_body.glsl`. SPAN_UNIT reads
//                  `chunk_rows` for the row guard.
//   SPAN_ROW(r)    the first input vec4 of chunk row r, from this file, for a constant r < 8

// -- configuration ----------------------------------------------------------
#if ROWS != 8 || OUTPUTS != 4 || !defined(GROUPED) || !defined(FRAMES)
#error "the block unit chunk body is the grouped frame form at 8 rows of 4 outputs"
#endif

#if !defined(SPAN_SETUP) || !defined(SPAN_UNITS) || !defined(SPAN_UNIT) || !defined(SPAN_STORE)
#error "the kernel must define the four span hooks before it includes block_unit_chunk_body.glsl"
#endif

#define WAVES 4u
#define LANES 32u
#define LINE_MAX (WAVES * LANES + WAVES)

shared float lds_partials[OUTPUTS * ROWS * LINE_MAX];
shared uint lds_pairs[ROWS];

// -- main -------------------------------------------------------------------
#define SPAN_FRAME frame_at
#define SPAN_ROW(r) row_##r

// The first input vec4 of chunk row r.
#define ROW_WORD(r) uint row_##r = (lds_pairs[r] / params.pair_div) * vecs;

// Pass 1 over the weights of one tier: the units of this lane in its segment.
#define SPAN_PASS1(TIER) \
    for (uint u = unit_begin + lane; u < unit_end; u += LANES) { \
        SPAN_UNIT(u, TIER) \
    }

void main() {
    uint local = gl_LocalInvocationID.x;
    uint wave = local / LANES;
    uint lane = local % LANES;
    uint segments = params.segments;
    uint groups = WAVES / segments;
    uint group = wave / segments;
    uint seg = wave % segments;
    uint slot = gl_WorkGroupID.y;

    // The slot and its pair range load before the setup, as in `span_body.glsl`.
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

        ROW_WORD(0)
        ROW_WORD(1)
        ROW_WORD(2)
        ROW_WORD(3)
        ROW_WORD(4)
        ROW_WORD(5)
        ROW_WORD(6)
        ROW_WORD(7)
        for (uint wg = wg_first; wg < wg_end; ++wg) {
            uint j0 = (wg * groups + group) * OUTPUTS;
            float partial[ROWS][OUTPUTS];
            for (uint r = 0u; r < ROWS; ++r) {
                for (uint o = 0u; o < OUTPUTS; ++o) {
                    partial[r][o] = 0.0;
                }
            }

            // A workgroup has one expert, so every lane takes one branch.
            if (host_tier) {
                SPAN_PASS1(host)
            } else {
                SPAN_PASS1(buf)
            }

            // The reduce: the tree of `span_body.glsl`.
            uint line_len = segments * LANES + 1u;
            for (uint r = 0u; r < ROWS; ++r) {
                for (uint o = 0u; o < OUTPUTS; ++o) {
                    uint line = (group * ROWS + r) * OUTPUTS + o;
                    lds_partials[line * line_len + seg * LANES + lane] = partial[r][o];
                }
            }
            barrier();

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

            // The next set or chunk writes the lines and the pairs that this store reads.
            barrier();
        }
    }
}
