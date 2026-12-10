// study_kq_body: the two schedules of the kq study forms at one row: the segment waves with the
// unit step of the kernel, and the segment walk.
//
// What
//   A study form of `study_kq.comp` declares its bindings, its decode hooks, and UNITS_AHEAD,
//   then includes this file. Without SEGMENT_WALK the file holds the grouped main of
//   `span_body.glsl` at one row. With SEGMENT_WALK it holds the segment walk.
//
// Math
//   The segment waves: line entry seg * 32 + L holds the partial p(seg, L) of segment seg and
//   lane L, and pass 2 runs the tree of `span_body.glsl` over the 32 * segments entries. Its
//   first log2(segments) levels add entries of one lane:
//
//     4 segments:  (p(0, L) + p(2, L)) + (p(1, L) + p(3, L))
//     2 segments:  p(0, L) + p(1, L)
//
//   The segment walk: one lane makes p(seg, L) for each segment in turn and folds them in that
//   tree order in two registers. Segment seg < S / 2 sets register seg, and segment seg >= S / 2
//   adds to register seg - S / 2. The line of 32 lanes then takes the last 5 levels of the same
//   tree. So both schedules add the same expression for each output.
//
// Schedule
//   The segment waves: the grid, the workgroup, and the lane map of `span_body.glsl`.
//   The segment walk:
//     grid       (ceil(ceil(n / 4) / sets), slots, 1), the grid of the segment waves at 4
//                segments
//     workgroup  one wave of 32 lanes. It owns `sets` adjacent output groups of its slot, one
//                group of OUTPUTS outputs at a time.
//     lane       Lane L owns the units L, L + 32, ... of each k segment.
//
//     pass 1  sum     for each segment: the terms of the units of the lane, then the fold
//     pass 2  reduce  the last 5 levels of the tree over the line of 32 lanes of each output
//
// Memory
//   LDS: one line for each output, and the pair of the chunk.
//
//     lds_partials  [OUTPUTS * 132] f32  segment waves: lines of 32 * segments + 1 floats
//                   [OUTPUTS * 33] f32   segment walk: lines of 33 floats
//     lds_pairs     [ROWS] u32           the pair of the chunk
//
// Hardware
//   The segment walk has one wave in a workgroup, so its barriers wait for no other wave. Its
//   segment loop and its fold depend on the push constants alone, so every lane takes the same
//   branch. A slot past the used count exits after the setup, for every lane of the workgroup.
//   The hooks take the input row of chunk row r as SPAN_ROW(r), so a unit holds no divide.
//
// Numerics
//   Every add of the fold and of pass 2 is `precise`. The include declares no tolerance: each
//   kernel states its own bound.
//
// Defines
//   SPAN_SETUP, SPAN_UNITS, SPAN_UNIT, SPAN_STORE  the hooks of `span_body.glsl`
//   UNITS_AHEAD    the units of one step of pass 1: 1, 2, or 4
//   SEGMENT_WALK   the segment walk in place of the segment waves

// -- configuration ----------------------------------------------------------
#if ROWS != 1 || OUTPUTS != 4 || !defined(GROUPED) || !defined(FRAMES)
#error "the study body is the grouped frame form at one row of 4 outputs"
#endif

#if !defined(UNITS_AHEAD) || (UNITS_AHEAD != 1 && UNITS_AHEAD != 2 && UNITS_AHEAD != 4)
#error "the kernel must define UNITS_AHEAD as 1, 2, or 4"
#endif

#define WAVES 4u
#define LANES 32u

#ifdef SEGMENT_WALK
#define LINE_LEN (LANES + 1u)
#else
#define LINE_LEN (WAVES * LANES + WAVES)
#endif

// The segment waves hold 4 / segments groups of OUTPUTS lines of 32 * segments + 1 floats.
shared float lds_partials[OUTPUTS * LINE_LEN];
shared uint lds_pairs[ROWS];

// -- main -------------------------------------------------------------------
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

// Pass 1 over the weights of one tier: the terms of the units of this lane in one segment.
#define SPAN_PASS1(TIER) \
    uint u = unit_begin + lane; \
    for (; u + uint(UNITS_AHEAD - 1) * LANES < unit_end; u += uint(UNITS_AHEAD) * LANES) { \
        SPAN_AHEAD(u, TIER) \
    } \
    for (; u < unit_end; u += LANES) { \
        SPAN_UNIT(u, TIER) \
    }

// Pass 1 in the tier of the slot. A workgroup has one expert, so every lane takes one branch.
#define SPAN_PASS1_TIER \
    if (host_tier) { \
        SPAN_PASS1(host) \
    } else { \
        SPAN_PASS1(buf) \
    }

#define SPAN_FRAME frame_at
#define SPAN_ROW(r) row_base

#define ZERO_PARTIALS \
    partial[0][0] = 0.0; \
    partial[0][1] = 0.0; \
    partial[0][2] = 0.0; \
    partial[0][3] = 0.0;

// The slot, its pair range, and its frame, as `span_body.glsl` loads them.
#define SLOT_SETUP \
    uint slot = gl_WorkGroupID.y; \
    uint used_count = used_buf.data[0]; \
    uint slot_expert = used_buf.data[1u + slot]; \
    uint expert = slot < used_count ? slot_expert : 0u; \
    uint pair_first = offsets_buf.data[expert]; \
    uint pair_count = offsets_buf.data[expert + 1u] - pair_first; \
    uint frames_dev = frames_buf.data[0]; \
    uint frame = frames_buf.data[1u + expert]; \
    bool host_tier = frame >= frames_dev; \
    uint frame_at = host_tier ? frame - frames_dev : frame;

#ifdef SEGMENT_WALK
// The fold of output o after segment seg, in the tree order of the header.
#define FOLD(o) \
    if (seg == 0u) { \
        fold_a##o = partial[0][o]; \
    } else if (seg < half_segments) { \
        fold_b##o = partial[0][o]; \
    } else if (seg == half_segments) { \
        fold_a##o = fold_a##o + partial[0][o]; \
    } else { \
        fold_b##o = fold_b##o + partial[0][o]; \
    }

// The line entry of this lane for output o: the two registers added at 4 segments.
#define WALK_LINE(o) \
    { \
        precise float total = fold_a##o; \
        if (segments == 4u) { \
            total = fold_a##o + fold_b##o; \
        } \
        lds_partials[o * LINE_LEN + lane] = total; \
    }

void main() {
    uint local = gl_LocalInvocationID.x;
    uint lane = local;
    uint segments = params.segments;
    uint groups = 1u;
    uint line_len = LINE_LEN;
    SLOT_SETUP

    SPAN_SETUP
    if (slot >= used_count) {
        return;
    }

    uint seg_units = SPAN_UNITS / segments;
    uint half_segments = segments / 2u;
    uint wg_total = (params.n + OUTPUTS - 1u) / OUTPUTS;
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
            uint j0 = wg * OUTPUTS;
            float partial[ROWS][OUTPUTS];
            precise float fold_a0 = 0.0;
            precise float fold_a1 = 0.0;
            precise float fold_a2 = 0.0;
            precise float fold_a3 = 0.0;
            precise float fold_b0 = 0.0;
            precise float fold_b1 = 0.0;
            precise float fold_b2 = 0.0;
            precise float fold_b3 = 0.0;
            // Pass 1: the partial of each segment of this lane, folded in tree order.
            for (uint seg = 0u; seg < segments; ++seg) {
                uint unit_begin = seg * seg_units;
                uint unit_end = unit_begin + seg_units;
                ZERO_PARTIALS
                SPAN_PASS1_TIER
                FOLD(0)
                FOLD(1)
                FOLD(2)
                FOLD(3)
            }

            WALK_LINE(0)
            WALK_LINE(1)
            WALK_LINE(2)
            WALK_LINE(3)
            barrier();

            // Pass 2: the last 5 levels of the tree, 4 lines of 32 entries.
            uint level_shift = 5u;
            while (level_shift > 0u) {
                level_shift -= 1u;
                uint half_len = 1u << level_shift;
                uint pairs = uint(OUTPUTS) << level_shift;
                for (uint t = local; t < pairs; t += LANES) {
                    uint at = (t >> level_shift) * LINE_LEN + (t & (half_len - 1u));
                    precise float sum = lds_partials[at];
                    sum += lds_partials[at + half_len];
                    lds_partials[at] = sum;
                }
                barrier();
            }

            if (local < OUTPUTS) {
                uint g = 0u;
                uint r = 0u;
                uint o = local;
                SPAN_STORE(g, r, o)
            }

            // The next set or chunk writes the lines and the pairs that this store reads.
            barrier();
        }
    }
}
#else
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
    SLOT_SETUP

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
            SPAN_PASS1_TIER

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
#endif
