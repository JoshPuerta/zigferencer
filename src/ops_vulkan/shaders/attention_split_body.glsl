// attention_split_body: the main of the split pass, in its plain form and its REL_BIAS form.
//
// What
//   `attention_split.comp` declares the bindings, the push constants, the shared memory, and the
//   helpers, then includes this file. Under REL_BIAS the pass serves the attention of an Inkling
//   visit: a window or a global span, a KV ring, and a relative bias with a sink.
//
// Math
//   REL_BIAS. Row z of the step reads (slot, pos) from rows[z]. It attends to the span
//   [first, pos], with span = min(pos + 1, window), or pos + 1 at window 0, and first =
//   pos + 1 - span. Position t reads KV row t mod slot_rows of its slot.
//
//     n_splits  = min(REL_SPLITS_MAX, ceil(span / REL_SPLIT_MIN))
//     split_len = ceil(span / n_splits)       split j owns [first + j * split_len, ..) in the span
//     s_t       = (q[h] . k[t, h_kv]) * score_scale + b_h(pos - t)
//     b_h(d)    = sum_k rel[d * rank + k] * r[h][k] - sink[h]  for d < extent, else -sink[h]
//
//   A split walks its positions in tiles of ATTN_SPLIT, ascending. Tile 1 sets the running
//   maximum m. A later tile with maximum m_t > m rescales l and a by c = exp(m - m_t), and m
//   becomes m_t. Each position then adds e_t = exp(s_t - m) to l and e_t * v_t to a. The record
//   holds the final m, l, and a. This is the fold of `inkling.relBiasAttention` inside one split.
//   Every count depends on the span alone, so a row gets the same splits in any step.
//
// Schedule
//   Pass table, per tile under REL_BIAS:
//
//     pass 1  stage q   lane l copies elements l + 64 i of the q rows into LDS, and the r rows
//     pass 2  scores    lane l takes positions tt and tt + 64, with tt = l + 128 i
//     pass 3  m and l   lane l folds positions l + 64 i, then one LDS tree per query
//     pass 4  V sums    lane l owns elements [l * w, l * w + w) and walks every position
//
//   REL_BIAS: grid (n_kv_heads * qgroups, max n_splits of the step, n_rows). A workgroup with
//   j >= n_splits of its row leaves at once. A split of more than ATTN_SPLIT positions repeats
//   passes 2 to 4 per tile, and pass 4 starts its chains from acc_lds times c.
//
// Memory
//   REL_BIAS adds, at ATTN_QUERIES = 4, ATTN_D_MAX = 256, and REL_RANK_MAX = 64:
//
//     acc_lds  [ATTN_QUERIES * ATTN_D_MAX] f32    4 KiB   value sums across the tiles
//     r_lds    [ATTN_QUERIES * REL_RANK_MAX] f32  1 KiB   rank rows of the queries
//     run_m, run_l  [ATTN_QUERIES] f32                    running m and l
//     t_lds, c_lds  [8] f32                               sink, rescale (8 for constant indexes)
//
//   A lane reads and writes only its own elements of acc_lds in pass 4.
//
// Hardware
//   Pass 2: for each 128-byte line of its two K rows, a lane issues 8 wide loads per row before
//   any arithmetic, so 16 loads are in flight at once, 8 on each line. Each element then feeds the
//   score chains of every query. A head that is not whole lines ends in single wide loads.
//   Pass 3: LDS only. Each tree step folds every query column before its barrier.
//   Pass 4: w is 4 past head_dim 128, 2 past 64, and 1 otherwise, so 64 lanes cover each head up
//   to 256 and the lanes of a wave read one contiguous run of a V row. A lane loads its w
//   elements of a row once and feeds the w chains of every query.
//   Registers: 16 wide K loads, 16 score chains, and up to 32 V chains stay in named registers,
//   chosen by uniform guards on n_q. A dynamic index into a per-lane array spills to scratch.
//   REL_BIAS: the bias adds rank multiply-adds per score, reads of `rel` that stay in cache.
//
// Numerics
//   Tolerance: `AttentionSplit` declares `.relative = 1e-3`, and `InklingAttention` the same.
//   REL_BIAS: each score and each bias is one `precise` chain in the order of the CPU op, and the
//   host passes score_scale in the f32 of that op, so each score equals the score of the scalar
//   CPU fold (`relBiasAttention`) bit for bit. The vector CPU fold fuses its dot and differs.
//   The bound against the CPU fold, in units of u max|v| with K exponentials on a weight path:
//   1.01 (12 ln(n + 1) + 4 n + 14 K + 17 + 9 R), with R the rescales of the CPU fold. The test
//   file derives it from the Vulkan limit of exp, 3 + 2|x| ulp.

// -- main -------------------------------------------------------------------
void main() {
    uint x = gl_WorkGroupID.x;
    uint split = gl_WorkGroupID.y;
    uint local = gl_LocalInvocationID.x;
#ifdef REL_BIAS
    uint zrow = gl_WorkGroupID.z;
    uint row_slot = rows_buf.data[zrow].x;
    uint row_pos = rows_buf.data[zrow].y;
    uint seen = row_pos + 1u;
    uint span = relSpan(seen);
    uint n_splits = relSplitCount(span);
    uint split_len = (span + n_splits - 1u) / n_splits;
#else
    uint t0 = split * uint(ATTN_SPLIT);
#endif
    uint group_size = params.n_heads / params.n_kv_heads;
    uint qgroups = (group_size + uint(ATTN_QUERIES) - 1u) / uint(ATTN_QUERIES);

    // Both exits are uniform over the workgroup, so every barrier below sits in uniform control
    // flow. The second exit keeps the kernel total for any grid.
    if (x >= params.n_kv_heads * qgroups) return;
    if (SPLIT_PAST_ROW) return;

    uint head_dim = params.head_dim;
#ifdef REL_BIAS
    uint s_lo = seen - span + split * split_len;
    uint s_end = min(s_lo + split_len, seen);
#else
    uint tn = min(uint(ATTN_SPLIT), params.t_len - t0);
#endif
    uint kv_h = x / qgroups;
    uint sub = x - kv_h * qgroups;
    uint h0 = kv_h * group_size + sub * uint(ATTN_QUERIES);
    uint n_q = min(uint(ATTN_QUERIES), group_size - sub * uint(ATTN_QUERIES));
#ifdef REL_BIAS
    uint q_off = params.q_off + zrow * params.q_rstride + h0 * head_dim;
    uint kv_base = row_slot * params.slot_rows * params.n_kv_heads * head_dim;
    float scale = params.score_scale;
    uint rec_stride = params.max_splits * (head_dim + 2u);
    uint rec0 = ((zrow * params.n_heads + h0) * params.max_splits + split) * (head_dim + 2u);
#else
    uint q_off = (params.q_row_base * params.n_heads + h0) * head_dim;
    uint kv_base = params.kv_stream_base * params.stream_stride_elems;
    float scale = 1.0 / sqrt(float(head_dim));
#endif

    // Pass 1: copy the q rows of the n_q heads, which lie next to each other in q, into LDS.
#ifdef REL_BIAS
    for (uint e = local; e < n_q * params.rank; e += 64u) {
        uint qi = e / params.rank;
        uint r_at = params.r_off + zrow * params.r_rstride + h0 * params.rank + e;
        r_lds[qi * uint(REL_RANK_MAX) + (e - qi * params.rank)] = r_buf.data[r_at];
    }

    for (uint e = local; e < uint(ATTN_QUERIES * ATTN_D_MAX); e += 64u) {
        acc_lds[e] = 0.0;
    }

    if (local < n_q) {
        t_lds[local] = sink_buf.data[params.sink_off + zrow * params.sink_rstride + h0 + local];
        run_m[local] = 0.0;
        run_l[local] = 0.0;
    }

#endif
    for (uint e = local; e < n_q * head_dim; e += 64u) {
        uint qi = e / head_dim;
        q_lds[qi * uint(ATTN_D_MAX) + (e - qi * head_dim)] = q_buf.data[q_off + e];
    }
    barrier();

#ifdef REL_BIAS
    // The split walks its positions in tiles of ATTN_SPLIT, ascending, and folds each tile in.
    for (uint t0 = s_lo; t0 < s_end; t0 += uint(ATTN_SPLIT)) {
    uint tn = min(uint(ATTN_SPLIT), s_end - t0);

#endif
    // Pass 2: scores[qi][tt] = dot(q_{h0 + qi}, k_cache[t0 + tt, kv_h]) * scale.
    for (uint tt = local; tt < tn; tt += 128u) {
        uint tb = tt + 64u;
        uint ka = (kv_base + KV_ROW(tt) * params.n_kv_heads * head_dim + kv_h * head_dim) /
            VEC_ELEMS;
        uint kb = (kv_base + KV_ROW(min(tb, tn - 1u)) * params.n_kv_heads * head_dim +
            kv_h * head_dim) / VEC_ELEMS;

        precise float s0a = 0.0, s0b = 0.0, s1a = 0.0, s1b = 0.0;
        precise float s2a = 0.0, s2b = 0.0, s3a = 0.0, s3b = 0.0;
        precise float s4a = 0.0, s4b = 0.0, s5a = 0.0, s5b = 0.0;
        precise float s6a = 0.0, s6b = 0.0, s7a = 0.0, s7b = 0.0;

        uint d = 0u;
        for (; d + LINE_ELEMS <= head_dim; d += LINE_ELEMS) {
            uint va = ka + d / VEC_ELEMS;
            uint vb = kb + d / VEC_ELEMS;

            KV_VEC a0 = k_buf.data[va];
            KV_VEC a1 = k_buf.data[va + 1u];
            KV_VEC a2 = k_buf.data[va + 2u];
            KV_VEC a3 = k_buf.data[va + 3u];
            KV_VEC a4 = k_buf.data[va + 4u];
            KV_VEC a5 = k_buf.data[va + 5u];
            KV_VEC a6 = k_buf.data[va + 6u];
            KV_VEC a7 = k_buf.data[va + 7u];
            KV_VEC b0 = k_buf.data[vb];
            KV_VEC b1 = k_buf.data[vb + 1u];
            KV_VEC b2 = k_buf.data[vb + 2u];
            KV_VEC b3 = k_buf.data[vb + 3u];
            KV_VEC b4 = k_buf.data[vb + 4u];
            KV_VEC b5 = k_buf.data[vb + 5u];
            KV_VEC b6 = k_buf.data[vb + 6u];
            KV_VEC b7 = k_buf.data[vb + 7u];

            FEED_VEC(d, a0, b0)
            FEED_VEC(d + VEC_ELEMS, a1, b1)
            FEED_VEC(d + 2u * VEC_ELEMS, a2, b2)
            FEED_VEC(d + 3u * VEC_ELEMS, a3, b3)
            FEED_VEC(d + 4u * VEC_ELEMS, a4, b4)
            FEED_VEC(d + 5u * VEC_ELEMS, a5, b5)
            FEED_VEC(d + 6u * VEC_ELEMS, a6, b6)
            FEED_VEC(d + 7u * VEC_ELEMS, a7, b7)
        }

        // The tail of a head takes single wide loads, and the chains continue in ascending d.
        for (; d < head_dim; d += VEC_ELEMS) {
            KV_VEC a = k_buf.data[ka + d / VEC_ELEMS];
            KV_VEC b = k_buf.data[kb + d / VEC_ELEMS];
            FEED_VEC(d, a, b)
        }

        STORE_Q(0u, s0a, s0b)
        STORE_Q(1u, s1a, s1b)
        STORE_Q(2u, s2a, s2b)
        STORE_Q(3u, s3a, s3b)
        STORE_Q(4u, s4a, s4b)
        STORE_Q(5u, s5a, s5b)
        STORE_Q(6u, s6a, s6b)
        STORE_Q(7u, s7a, s7b)
    }
    barrier();

    // Pass 3: per query, the maximum m and the shifted sum l, each a lane partial and an LDS tree.
    for (uint qi = 0u; qi < n_q; ++qi) {
        uint row = qi * uint(ATTN_SPLIT);
        float my_max = -3.402823466e+38;
        for (uint tt = local; tt < tn; tt += 64u) {
            if (scores[row + tt] > my_max) {
                my_max = scores[row + tt];
            }
        }

        reduce_lds[qi * 64u + local] = my_max;
    }
    barrier();

    for (uint k = 32u; k > 0u; k >>= 1u) {
        for (uint qi = 0u; qi < n_q; ++qi) {
            uint col = qi * 64u;
            if (local < k && reduce_lds[col + local + k] > reduce_lds[col + local]) {
                reduce_lds[col + local] = reduce_lds[col + local + k];
            }
        }
        barrier();
    }

#ifdef REL_BIAS
    // A tile maximum above the running maximum rescales the earlier tiles by c.
    if (local < n_q) {
        float m_t = reduce_lds[local * 64u];
        float c = 1.0;
        if (t0 == s_lo) {
            run_m[local] = m_t;
        } else if (m_t > run_m[local]) {
            c = exp(run_m[local] - m_t);
            run_m[local] = m_t;
        }

        c_lds[local] = c;
        reduce_lds[local * 64u] = run_m[local];
    }

#endif
    if (local < n_q) m_lds[local] = reduce_lds[local * 64u];
    barrier();

    for (uint qi = 0u; qi < n_q; ++qi) {
        uint row = qi * uint(ATTN_SPLIT);
        float m = m_lds[qi];
        float my_sum = 0.0;
        for (uint tt = local; tt < tn; tt += 64u) {
            float e = exp(scores[row + tt] - m);
            scores[row + tt] = e;
            my_sum += e;
        }

        reduce_lds[qi * 64u + local] = my_sum;
    }
    barrier();

    for (uint k = 32u; k > 0u; k >>= 1u) {
        for (uint qi = 0u; qi < n_q; ++qi) {
            uint col = qi * 64u;
            if (local < k) {
                reduce_lds[col + local] += reduce_lds[col + local + k];
            }
        }
        barrier();
    }

#ifdef REL_BIAS
    if (local < n_q) {
        precise float l = run_l[local] * c_lds[local] + reduce_lds[local * 64u];
        run_l[local] = l;
    }

#endif
    // Pass 4: acc[qi][d] = sum_tt scores[qi][tt] * v_cache[t0 + tt, kv_h, d], then each record.
#ifndef REL_BIAS
    uint rec_stride = params.max_splits * (head_dim + 2u);
    uint rec0 = ((params.scratch_row * params.n_heads + h0) * params.max_splits + split) *
        (head_dim + 2u);
#endif

    if (head_dim > 128u) {
        uint d0 = local * 4u;
        if (d0 < head_dim) {
            precise float acc00 = 0.0, acc01 = 0.0, acc02 = 0.0, acc03 = 0.0;
            precise float acc10 = 0.0, acc11 = 0.0, acc12 = 0.0, acc13 = 0.0;
            precise float acc20 = 0.0, acc21 = 0.0, acc22 = 0.0, acc23 = 0.0;
            precise float acc30 = 0.0, acc31 = 0.0, acc32 = 0.0, acc33 = 0.0;
            precise float acc40 = 0.0, acc41 = 0.0, acc42 = 0.0, acc43 = 0.0;
            precise float acc50 = 0.0, acc51 = 0.0, acc52 = 0.0, acc53 = 0.0;
            precise float acc60 = 0.0, acc61 = 0.0, acc62 = 0.0, acc63 = 0.0;
            precise float acc70 = 0.0, acc71 = 0.0, acc72 = 0.0, acc73 = 0.0;
            L4(0u, acc00, acc01, acc02, acc03)
            L4(1u, acc10, acc11, acc12, acc13)
            L4(2u, acc20, acc21, acc22, acc23)
            L4(3u, acc30, acc31, acc32, acc33)
            L4(4u, acc40, acc41, acc42, acc43)
            L4(5u, acc50, acc51, acc52, acc53)
            L4(6u, acc60, acc61, acc62, acc63)
            L4(7u, acc70, acc71, acc72, acc73)

            for (uint tt = 0u; tt < tn; ++tt) {
                uint v_off = kv_base + KV_ROW(tt) * params.n_kv_heads * head_dim + kv_h * head_dim;
                vec2 v01 = KV_LOAD2(v_buf, v_off + d0);
                vec2 v23 = KV_LOAD2(v_buf, v_off + d0 + 2u);
                V4(0u, acc00, acc01, acc02, acc03)
                V4(1u, acc10, acc11, acc12, acc13)
                V4(2u, acc20, acc21, acc22, acc23)
                V4(3u, acc30, acc31, acc32, acc33)
                V4(4u, acc40, acc41, acc42, acc43)
                V4(5u, acc50, acc51, acc52, acc53)
                V4(6u, acc60, acc61, acc62, acc63)
                V4(7u, acc70, acc71, acc72, acc73)
            }

            W4(0u, acc00, acc01, acc02, acc03)
            W4(1u, acc10, acc11, acc12, acc13)
            W4(2u, acc20, acc21, acc22, acc23)
            W4(3u, acc30, acc31, acc32, acc33)
            W4(4u, acc40, acc41, acc42, acc43)
            W4(5u, acc50, acc51, acc52, acc53)
            W4(6u, acc60, acc61, acc62, acc63)
            W4(7u, acc70, acc71, acc72, acc73)
        }
    } else if (head_dim > 64u) {
        uint d0 = local * 2u;
        if (d0 < head_dim) {
            precise float acc00 = 0.0, acc01 = 0.0, acc10 = 0.0, acc11 = 0.0;
            precise float acc20 = 0.0, acc21 = 0.0, acc30 = 0.0, acc31 = 0.0;
            precise float acc40 = 0.0, acc41 = 0.0, acc50 = 0.0, acc51 = 0.0;
            precise float acc60 = 0.0, acc61 = 0.0, acc70 = 0.0, acc71 = 0.0;
            L2(0u, acc00, acc01)
            L2(1u, acc10, acc11)
            L2(2u, acc20, acc21)
            L2(3u, acc30, acc31)
            L2(4u, acc40, acc41)
            L2(5u, acc50, acc51)
            L2(6u, acc60, acc61)
            L2(7u, acc70, acc71)

            for (uint tt = 0u; tt < tn; ++tt) {
                uint v_off = kv_base + KV_ROW(tt) * params.n_kv_heads * head_dim + kv_h * head_dim;
                vec2 v01 = KV_LOAD2(v_buf, v_off + d0);
                V2(0u, acc00, acc01)
                V2(1u, acc10, acc11)
                V2(2u, acc20, acc21)
                V2(3u, acc30, acc31)
                V2(4u, acc40, acc41)
                V2(5u, acc50, acc51)
                V2(6u, acc60, acc61)
                V2(7u, acc70, acc71)
            }

            W2(0u, acc00, acc01)
            W2(1u, acc10, acc11)
            W2(2u, acc20, acc21)
            W2(3u, acc30, acc31)
            W2(4u, acc40, acc41)
            W2(5u, acc50, acc51)
            W2(6u, acc60, acc61)
            W2(7u, acc70, acc71)
        }
    } else {
        uint d0 = local;
        if (d0 < head_dim) {
            precise float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            precise float acc4 = 0.0, acc5 = 0.0, acc6 = 0.0, acc7 = 0.0;
            L1(0u, acc0)
            L1(1u, acc1)
            L1(2u, acc2)
            L1(3u, acc3)
            L1(4u, acc4)
            L1(5u, acc5)
            L1(6u, acc6)
            L1(7u, acc7)

            for (uint tt = 0u; tt < tn; ++tt) {
                uint v_off = kv_base + KV_ROW(tt) * params.n_kv_heads * head_dim + kv_h * head_dim;
                float v0 = KV_LOAD(v_buf, v_off + d0);
                V1(0u, acc0)
                V1(1u, acc1)
                V1(2u, acc2)
                V1(3u, acc3)
                V1(4u, acc4)
                V1(5u, acc5)
                V1(6u, acc6)
                V1(7u, acc7)
            }

            W1(0u, acc0)
            W1(1u, acc1)
            W1(2u, acc2)
            W1(3u, acc3)
            W1(4u, acc4)
            W1(5u, acc5)
            W1(6u, acc6)
            W1(7u, acc7)
        }
    }

#ifdef REL_BIAS
    // The next tile overwrites the scores and the rescale, so every chain must finish this one.
    barrier();
    }

    for (uint e = local; e < n_q * head_dim; e += 64u) {
        uint qi = e / head_dim;
        uint d = e - qi * head_dim;
        part_buf.data[rec0 + qi * rec_stride + d] = acc_lds[qi * uint(ATTN_D_MAX) + d];
    }

    if (local < n_q) {
        uint r = rec0 + local * rec_stride + head_dim;
        part_buf.data[r] = run_m[local];
        part_buf.data[r + 1u] = run_l[local];
    }
#else
    // Lane qi writes m and l of query qi. The sum tree left l in the first slot of each column.
    if (local < n_q) {
        uint r = rec0 + local * rec_stride + head_dim;
        part_buf.data[r] = m_lds[local];
        part_buf.data[r + 1u] = reduce_lds[local * 64u];
    }
#endif
}
