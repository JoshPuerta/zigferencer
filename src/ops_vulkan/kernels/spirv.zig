//! The SPIR-V blob of each compute shader, and the table that names each blob in a trace build.
//!
//! SPIR-V embeds. `glslc` makes each blob at build time, and `build.zig` declares its anonymous
//! import. `createShaderModule` casts the blob back to `[*]const u32`, so every declaration forces
//! `align(@alignOf(u32))` on the embed. A bare `@embedFile` has alignment 1.

const std = @import("std");
const build_options = @import("build_options");
const core_log = @import("../../core/utils/log.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The blobs whose bits depend on the order of their float sums. A driver can fuse a multiply
/// and an add that carry no NoContraction mark, and a fused pair rounds once in place of twice.
/// So each blob here must mark every float add, subtract, and multiply. Add the name of a blob
/// when its header states such a bit rule.
const ordered_blobs = [_][]const u8{
    "inkling_mix",
    "inkling_prep",
    "inkling_prep_f16",
    "inkling_conv_res",
    "moe_sum_conv",
    "moe_topk",
    "linear_q8_0_reduce",
    "linear_q4_0_reduce",
    "linear_f32_reduce",
    "gdn_decode",
    "gdn_decode_grouped",
    "gdn_decode_heads1",
    "gdn_decode_heads2",
    "gdn_decode_grouped_heads3",
    "study_index_score",
    "attention_split_select",
    "attention_split_select_f16",
};

/// The families of one blob per row count. A blob joins the rule when its name starts with a
/// prefix here, so a new row count needs no new line. Each prefix must match at least one blob.
const ordered_prefixes = [_][]const u8{
    "linear_q2_0_span_rows",
    "linear_q2_0_group_rows",
    "linear_q2_0_frames_rows",
    "linear_q6_k_span_rows",
    "linear_q6_k_softcap_rows",
    "linear_iq4_nl_group_rows",
    "linear_iq4_nl_frames_rows",
    "linear_iq2_xxs_group_rows",
    "linear_iq2_xxs_situ_rows",
    "linear_iq2_xxs_situ_frames_rows",
    "study_q2_down_",
    "study_kq_",
    "study_gdn_precise_",
    "study_topk_",
};

const spirv_magic: u32 = 0x07230203;
const header_words = 5;
const op_decorate: u32 = 71;
const op_fadd: u32 = 129;
const op_fsub: u32 = 131;
const op_fmul: u32 = 133;
const decoration_no_contraction: u32 = 42;
const op_ext_inst_import: u32 = 11;
const op_ext_inst: u32 = 12;
/// The instruction number of `Fma` in the GLSL.std.450 set.
const glsl_fma: u32 = 50;

// One blob per shader, in the form that "SPIR-V embeds" in the header states.
pub const vec_add_spv: [
    @embedFile(
        "vec_add.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("vec_add.spv").*;

pub const residual_add_spv: [
    @embedFile(
        "residual_add.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("residual_add.spv").*;

pub const sigmoid_gate_spv: [
    @embedFile(
        "sigmoid_gate.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("sigmoid_gate.spv").*;

pub const attention_spv: [
    @embedFile(
        "attention.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention.spv").*;

pub const attention_f16_spv: [
    @embedFile(
        "attention_f16.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention_f16.spv").*;

pub const attention_split_spv: [
    @embedFile(
        "attention_split.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention_split.spv").*;

pub const attention_split_f16_spv: [
    @embedFile(
        "attention_split_f16.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention_split_f16.spv").*;

pub const attention_merge_spv: [
    @embedFile(
        "attention_merge.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention_merge.spv").*;

pub const rope_spv: [@embedFile("rope.spv").len]u8 align(@alignOf(u32)) = @embedFile("rope.spv").*;

pub const rope_multi_spv: [
    @embedFile(
        "rope_multi.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("rope_multi.spv").*;

pub const rmsnorm_spv: [
    @embedFile(
        "rmsnorm.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("rmsnorm.spv").*;

pub const swiglu_spv: [
    @embedFile(
        "swiglu.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("swiglu.spv").*;

pub const linear_q8_0_spv: [
    @embedFile(
        "linear_q8_0.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q8_0.spv").*;

pub const linear_q8_0_reduce_spv: [
    @embedFile(
        "linear_q8_0_reduce.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q8_0_reduce.spv").*;

pub const linear_q4_0_reduce_spv: [
    @embedFile(
        "linear_q4_0_reduce.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q4_0_reduce.spv").*;

pub const linear_q8_0_subgroup_spv: [
    @embedFile(
        "linear_q8_0_subgroup.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q8_0_subgroup.spv").*;

pub const linear_q8_0_batch_spv: [
    @embedFile(
        "linear_q8_0_batch.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q8_0_batch.spv").*;

pub const linear_q8_0_gemm_spv: [
    @embedFile(
        "linear_q8_0_gemm.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q8_0_gemm.spv").*;

pub const linear_q4_0_batch_spv: [
    @embedFile(
        "linear_q4_0_batch.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q4_0_batch.spv").*;

pub const linear_q2_0_span_rows1_spv: [
    @embedFile(
        "linear_q2_0_span_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_span_rows1.spv").*;

pub const linear_q2_0_span_rows2_spv: [
    @embedFile(
        "linear_q2_0_span_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_span_rows2.spv").*;

pub const linear_q2_0_span_rows3_spv: [
    @embedFile(
        "linear_q2_0_span_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_span_rows3.spv").*;

pub const linear_q2_0_span_rows4_spv: [
    @embedFile(
        "linear_q2_0_span_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_span_rows4.spv").*;

pub const linear_q2_0_span_rows5_spv: [
    @embedFile(
        "linear_q2_0_span_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_span_rows5.spv").*;

pub const linear_q2_0_span_rows6_spv: [
    @embedFile(
        "linear_q2_0_span_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_span_rows6.spv").*;

pub const linear_q2_0_span_rows7_spv: [
    @embedFile(
        "linear_q2_0_span_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_span_rows7.spv").*;

pub const linear_q2_0_span_rows8_spv: [
    @embedFile(
        "linear_q2_0_span_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_span_rows8.spv").*;

pub const linear_q2_0_batch_spv: [
    @embedFile(
        "linear_q2_0_batch.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_batch.spv").*;

pub const linear_q2_0_gemm_spv: [
    @embedFile(
        "linear_q2_0_gemm.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_gemm.spv").*;

pub const linear_f32_reduce_spv: [
    @embedFile(
        "linear_f32_reduce.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_f32_reduce.spv").*;

pub const rmsnorm_batch_spv: [
    @embedFile(
        "rmsnorm_batch.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("rmsnorm_batch.spv").*;

pub const rope_multi_batch_spv: [
    @embedFile(
        "rope_multi_batch.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("rope_multi_batch.spv").*;

pub const attention_batch_spv: [
    @embedFile(
        "attention_batch.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention_batch.spv").*;

pub const attention_batch_f16_spv: [
    @embedFile(
        "attention_batch_f16.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention_batch_f16.spv").*;

pub const attention_multi_stream_spv: [
    @embedFile(
        "attention_multi_stream.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention_multi_stream.spv").*;

pub const attention_multi_stream_f16_spv: [
    @embedFile(
        "attention_multi_stream_f16.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention_multi_stream_f16.spv").*;

pub const kv_commit_f16_spv: [
    @embedFile(
        "kv_commit_f16.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("kv_commit_f16.spv").*;

pub const gdn_decode_spv: [
    @embedFile(
        "gdn_decode.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gdn_decode.spv").*;

pub const gdn_chunk_conv_spv: [
    @embedFile(
        "gdn_chunk_conv.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gdn_chunk_conv.spv").*;

pub const gdn_chunk_scan_spv: [
    @embedFile(
        "gdn_chunk_scan.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gdn_chunk_scan.spv").*;

pub const gdn_chunk_norm_spv: [
    @embedFile(
        "gdn_chunk_norm.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gdn_chunk_norm.spv").*;

pub const qwen_qk_norm_spv: [
    @embedFile(
        "qwen_qk_norm.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("qwen_qk_norm.spv").*;

pub const nextn_pair_spv: [
    @embedFile(
        "nextn_pair.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("nextn_pair.spv").*;

pub const memory_roof_read_spv: [
    @embedFile(
        "memory_roof_read.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("memory_roof_read.spv").*;

pub const hadamard_rotate_spv: [
    @embedFile(
        "hadamard_rotate.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("hadamard_rotate.spv").*;

pub const gdn_decode_grouped_spv: [
    @embedFile(
        "gdn_decode_grouped.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gdn_decode_grouped.spv").*;

pub const gdn_decode_heads1_spv: [
    @embedFile(
        "gdn_decode_heads1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gdn_decode_heads1.spv").*;

pub const gdn_decode_heads2_spv: [
    @embedFile(
        "gdn_decode_heads2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gdn_decode_heads2.spv").*;

pub const gdn_decode_grouped_heads3_spv: [
    @embedFile(
        "gdn_decode_grouped_heads3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gdn_decode_grouped_heads3.spv").*;

pub const gdn_chunk_scan_grouped_spv: [
    @embedFile(
        "gdn_chunk_scan_grouped.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gdn_chunk_scan_grouped.spv").*;

pub const gdn_chunk_norm_grouped_spv: [
    @embedFile(
        "gdn_chunk_norm_grouped.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gdn_chunk_norm_grouped.spv").*;

pub const inkling_mix_spv: [
    @embedFile(
        "inkling_mix.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("inkling_mix.spv").*;

pub const inkling_gate_spv: [
    @embedFile(
        "inkling_gate.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("inkling_gate.spv").*;

pub const inkling_control_spv: [
    @embedFile(
        "inkling_control.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("inkling_control.spv").*;

pub const inkling_prep_spv: [
    @embedFile(
        "inkling_prep.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("inkling_prep.spv").*;

pub const inkling_prep_f16_spv: [
    @embedFile(
        "inkling_prep_f16.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("inkling_prep_f16.spv").*;

pub const inkling_conv_res_spv: [
    @embedFile(
        "inkling_conv_res.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("inkling_conv_res.spv").*;

pub const moe_sum_conv_spv: [
    @embedFile(
        "moe_sum_conv.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("moe_sum_conv.spv").*;
pub const moe_topk_spv: [
    @embedFile(
        "moe_topk.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("moe_topk.spv").*;

pub const moe_groups_spv: [
    @embedFile(
        "moe_groups.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("moe_groups.spv").*;

pub const linear_q2_0_group_rows1_spv: [
    @embedFile(
        "linear_q2_0_group_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_group_rows1.spv").*;

pub const linear_q2_0_group_rows2_spv: [
    @embedFile(
        "linear_q2_0_group_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_group_rows2.spv").*;

pub const linear_q2_0_group_rows3_spv: [
    @embedFile(
        "linear_q2_0_group_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_group_rows3.spv").*;

pub const linear_q2_0_group_rows4_spv: [
    @embedFile(
        "linear_q2_0_group_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_group_rows4.spv").*;

pub const linear_q2_0_group_rows5_spv: [
    @embedFile(
        "linear_q2_0_group_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_group_rows5.spv").*;

pub const linear_q2_0_group_rows6_spv: [
    @embedFile(
        "linear_q2_0_group_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_group_rows6.spv").*;

pub const linear_q2_0_group_rows7_spv: [
    @embedFile(
        "linear_q2_0_group_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_group_rows7.spv").*;

pub const linear_q2_0_group_rows8_spv: [
    @embedFile(
        "linear_q2_0_group_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_group_rows8.spv").*;

pub const linear_iq4_nl_group_rows1_spv: [
    @embedFile(
        "linear_iq4_nl_group_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_group_rows1.spv").*;

pub const linear_iq4_nl_group_rows2_spv: [
    @embedFile(
        "linear_iq4_nl_group_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_group_rows2.spv").*;

pub const linear_iq4_nl_group_rows3_spv: [
    @embedFile(
        "linear_iq4_nl_group_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_group_rows3.spv").*;

pub const linear_iq4_nl_group_rows4_spv: [
    @embedFile(
        "linear_iq4_nl_group_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_group_rows4.spv").*;

pub const linear_iq4_nl_group_rows5_spv: [
    @embedFile(
        "linear_iq4_nl_group_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_group_rows5.spv").*;

pub const linear_iq4_nl_group_rows6_spv: [
    @embedFile(
        "linear_iq4_nl_group_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_group_rows6.spv").*;

pub const linear_iq4_nl_group_rows7_spv: [
    @embedFile(
        "linear_iq4_nl_group_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_group_rows7.spv").*;

pub const linear_iq4_nl_group_rows8_spv: [
    @embedFile(
        "linear_iq4_nl_group_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_group_rows8.spv").*;

pub const linear_iq2_xxs_group_rows1_spv: [
    @embedFile(
        "linear_iq2_xxs_group_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_group_rows1.spv").*;

pub const linear_iq2_xxs_group_rows2_spv: [
    @embedFile(
        "linear_iq2_xxs_group_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_group_rows2.spv").*;

pub const linear_iq2_xxs_group_rows3_spv: [
    @embedFile(
        "linear_iq2_xxs_group_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_group_rows3.spv").*;

pub const linear_iq2_xxs_group_rows4_spv: [
    @embedFile(
        "linear_iq2_xxs_group_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_group_rows4.spv").*;

pub const linear_iq2_xxs_group_rows5_spv: [
    @embedFile(
        "linear_iq2_xxs_group_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_group_rows5.spv").*;

pub const linear_iq2_xxs_group_rows6_spv: [
    @embedFile(
        "linear_iq2_xxs_group_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_group_rows6.spv").*;

pub const linear_iq2_xxs_group_rows7_spv: [
    @embedFile(
        "linear_iq2_xxs_group_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_group_rows7.spv").*;

pub const linear_iq2_xxs_group_rows8_spv: [
    @embedFile(
        "linear_iq2_xxs_group_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_group_rows8.spv").*;

pub const linear_iq2_xxs_situ_rows1_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_rows1.spv").*;

pub const linear_iq2_xxs_situ_rows2_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_rows2.spv").*;

pub const linear_iq2_xxs_situ_rows3_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_rows3.spv").*;

pub const linear_iq2_xxs_situ_rows4_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_rows4.spv").*;

pub const linear_iq2_xxs_situ_rows5_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_rows5.spv").*;

pub const linear_iq2_xxs_situ_rows6_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_rows6.spv").*;

pub const linear_iq2_xxs_situ_rows7_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_rows7.spv").*;

pub const linear_iq2_xxs_situ_rows8_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_rows8.spv").*;

pub const linear_q6_k_span_rows1_spv: [
    @embedFile(
        "linear_q6_k_span_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_span_rows1.spv").*;

pub const linear_q6_k_span_rows2_spv: [
    @embedFile(
        "linear_q6_k_span_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_span_rows2.spv").*;

pub const linear_q6_k_span_rows3_spv: [
    @embedFile(
        "linear_q6_k_span_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_span_rows3.spv").*;

pub const linear_q6_k_span_rows4_spv: [
    @embedFile(
        "linear_q6_k_span_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_span_rows4.spv").*;

pub const linear_q6_k_span_rows5_spv: [
    @embedFile(
        "linear_q6_k_span_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_span_rows5.spv").*;

pub const linear_q6_k_span_rows6_spv: [
    @embedFile(
        "linear_q6_k_span_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_span_rows6.spv").*;

pub const linear_q6_k_span_rows7_spv: [
    @embedFile(
        "linear_q6_k_span_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_span_rows7.spv").*;

pub const linear_q6_k_span_rows8_spv: [
    @embedFile(
        "linear_q6_k_span_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_span_rows8.spv").*;

pub const linear_q6_k_softcap_rows1_spv: [
    @embedFile(
        "linear_q6_k_softcap_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_softcap_rows1.spv").*;

pub const linear_q6_k_softcap_rows2_spv: [
    @embedFile(
        "linear_q6_k_softcap_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_softcap_rows2.spv").*;

pub const linear_q6_k_softcap_rows3_spv: [
    @embedFile(
        "linear_q6_k_softcap_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_softcap_rows3.spv").*;

pub const linear_q6_k_softcap_rows4_spv: [
    @embedFile(
        "linear_q6_k_softcap_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_softcap_rows4.spv").*;

pub const linear_q6_k_softcap_rows5_spv: [
    @embedFile(
        "linear_q6_k_softcap_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_softcap_rows5.spv").*;

pub const linear_q6_k_softcap_rows6_spv: [
    @embedFile(
        "linear_q6_k_softcap_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_softcap_rows6.spv").*;

pub const linear_q6_k_softcap_rows7_spv: [
    @embedFile(
        "linear_q6_k_softcap_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_softcap_rows7.spv").*;

pub const linear_q6_k_softcap_rows8_spv: [
    @embedFile(
        "linear_q6_k_softcap_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_softcap_rows8.spv").*;

pub const linear_q2_0_frames_rows1_spv: [
    @embedFile(
        "linear_q2_0_frames_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_frames_rows1.spv").*;

pub const linear_q2_0_frames_rows2_spv: [
    @embedFile(
        "linear_q2_0_frames_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_frames_rows2.spv").*;

pub const linear_q2_0_frames_rows3_spv: [
    @embedFile(
        "linear_q2_0_frames_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_frames_rows3.spv").*;

pub const linear_q2_0_frames_rows4_spv: [
    @embedFile(
        "linear_q2_0_frames_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_frames_rows4.spv").*;

pub const linear_q2_0_frames_rows5_spv: [
    @embedFile(
        "linear_q2_0_frames_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_frames_rows5.spv").*;

pub const linear_q2_0_frames_rows6_spv: [
    @embedFile(
        "linear_q2_0_frames_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_frames_rows6.spv").*;

pub const linear_q2_0_frames_rows7_spv: [
    @embedFile(
        "linear_q2_0_frames_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_frames_rows7.spv").*;

pub const linear_q2_0_frames_rows8_spv: [
    @embedFile(
        "linear_q2_0_frames_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q2_0_frames_rows8.spv").*;

pub const linear_iq4_nl_frames_rows1_spv: [
    @embedFile(
        "linear_iq4_nl_frames_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_frames_rows1.spv").*;

pub const linear_iq4_nl_frames_rows2_spv: [
    @embedFile(
        "linear_iq4_nl_frames_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_frames_rows2.spv").*;

pub const linear_iq4_nl_frames_rows3_spv: [
    @embedFile(
        "linear_iq4_nl_frames_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_frames_rows3.spv").*;

pub const linear_iq4_nl_frames_rows4_spv: [
    @embedFile(
        "linear_iq4_nl_frames_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_frames_rows4.spv").*;

pub const linear_iq4_nl_frames_rows5_spv: [
    @embedFile(
        "linear_iq4_nl_frames_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_frames_rows5.spv").*;

pub const linear_iq4_nl_frames_rows6_spv: [
    @embedFile(
        "linear_iq4_nl_frames_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_frames_rows6.spv").*;

pub const linear_iq4_nl_frames_rows7_spv: [
    @embedFile(
        "linear_iq4_nl_frames_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_frames_rows7.spv").*;

pub const linear_iq4_nl_frames_rows8_spv: [
    @embedFile(
        "linear_iq4_nl_frames_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq4_nl_frames_rows8.spv").*;

pub const linear_iq2_xxs_situ_frames_rows1_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_frames_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_frames_rows1.spv").*;

pub const linear_iq2_xxs_situ_frames_rows2_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_frames_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_frames_rows2.spv").*;

pub const linear_iq2_xxs_situ_frames_rows3_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_frames_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_frames_rows3.spv").*;

pub const linear_iq2_xxs_situ_frames_rows4_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_frames_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_frames_rows4.spv").*;

pub const linear_iq2_xxs_situ_frames_rows5_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_frames_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_frames_rows5.spv").*;

pub const linear_iq2_xxs_situ_frames_rows6_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_frames_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_frames_rows6.spv").*;

pub const linear_iq2_xxs_situ_frames_rows7_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_frames_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_frames_rows7.spv").*;

pub const linear_iq2_xxs_situ_frames_rows8_spv: [
    @embedFile(
        "linear_iq2_xxs_situ_frames_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_situ_frames_rows8.spv").*;
pub const attention_split_rel_spv: [
    @embedFile(
        "attention_split_rel.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention_split_rel.spv").*;

pub const attention_split_rel_f16_spv: [
    @embedFile(
        "attention_split_rel_f16.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention_split_rel_f16.spv").*;

pub const attention_merge_rel_spv: [
    @embedFile(
        "attention_merge_rel.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention_merge_rel.spv").*;

pub const attention_split_select_spv: [
    @embedFile(
        "attention_split_select.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention_split_select.spv").*;

pub const attention_split_select_f16_spv: [
    @embedFile(
        "attention_split_select_f16.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("attention_split_select_f16.spv").*;

pub const study_q2_down_rows_named_spv: [
    @embedFile(
        "study_q2_down_rows_named.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_q2_down_rows_named.spv").*;

pub const study_q2_down_all_named_spv: [
    @embedFile(
        "study_q2_down_all_named.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_q2_down_all_named.spv").*;

pub const study_q2_down_late_levels_spv: [
    @embedFile(
        "study_q2_down_late_levels.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_q2_down_late_levels.spv").*;

pub const study_q2_down_outer_outputs_spv: [
    @embedFile(
        "study_q2_down_outer_outputs.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_q2_down_outer_outputs.spv").*;

/// The study forms of the grouped Q2_0 down at 8 rows, in the order of their VARIANT. Only the
/// developer selftest reads them.
pub const study_q2_down_spvs = [_][]align(@alignOf(u32)) const u8{
    &study_q2_down_rows_named_spv,
    &study_q2_down_all_named_spv,
    &study_q2_down_late_levels_spv,
    &study_q2_down_outer_outputs_spv,
};

pub const study_kq_column_spv: [
    @embedFile(
        "study_kq_column.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_kq_column.spv").*;

pub const study_kq_unit_spv: [
    @embedFile(
        "study_kq_unit.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_kq_unit.spv").*;

pub const study_kq_walk_spv: [
    @embedFile(
        "study_kq_walk.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_kq_walk.spv").*;

pub const study_kq_walk_unit_spv: [
    @embedFile(
        "study_kq_walk_unit.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_kq_walk_unit.spv").*;

/// The study forms of the Q4_K expert gate-up at one row, in the order of their VARIANT. Only the
/// developer selftest reads them.
pub const study_kq_spvs = [_][]align(@alignOf(u32)) const u8{
    &study_kq_column_spv,
    &study_kq_unit_spv,
    &study_kq_walk_spv,
    &study_kq_walk_unit_spv,
};

pub const study_gdn_precise_prod_spv: [
    @embedFile(
        "study_gdn_precise_prod.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_gdn_precise_prod.spv").*;

pub const study_gdn_open_hold_spv: [
    @embedFile(
        "study_gdn_open_hold.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_gdn_open_hold.spv").*;

pub const study_gdn_precise_hold_spv: [
    @embedFile(
        "study_gdn_precise_hold.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_gdn_precise_hold.spv").*;

pub const study_gdn_precise_lanes_spv: [
    @embedFile(
        "study_gdn_precise_lanes.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_gdn_precise_lanes.spv").*;

pub const study_gdn_precise_halves_spv: [
    @embedFile(
        "study_gdn_precise_halves.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_gdn_precise_halves.spv").*;

pub const study_gdn_precise_quarters_spv: [
    @embedFile(
        "study_gdn_precise_quarters.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_gdn_precise_quarters.spv").*;

/// The study forms of the Qwen4 GDN step: `prod_precise`, `hold`, `hold_precise`, and
/// `lanes_precise`, in this order. Only the developer selftest reads them.
pub const study_gdn_spvs = [_][]align(@alignOf(u32)) const u8{
    &study_gdn_precise_prod_spv,
    &study_gdn_open_hold_spv,
    &study_gdn_precise_hold_spv,
    &study_gdn_precise_lanes_spv,
    &study_gdn_precise_halves_spv,
    &study_gdn_precise_quarters_spv,
};

pub const study_topk_word_spv: [
    @embedFile(
        "study_topk_word.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_topk_word.spv").*;

/// The form of the top k study. Only the developer selftest reads it.
pub const study_e0 = struct {
    pub const topk_word: []align(@alignOf(u32)) const u8 = &study_topk_word_spv;
};

pub const study_index_score_spv: [
    @embedFile(
        "study_index_score.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_index_score.spv").*;

pub const study_index_digit_recount_spv: [
    @embedFile(
        "study_index_digit_recount.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_index_digit_recount.spv").*;

pub const study_index_digit_carry_spv: [
    @embedFile(
        "study_index_digit_carry.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_index_digit_carry.spv").*;

pub const study_index_list_recount_spv: [
    @embedFile(
        "study_index_list_recount.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_index_list_recount.spv").*;

pub const study_index_list_carry_spv: [
    @embedFile(
        "study_index_list_carry.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("study_index_list_carry.spv").*;

/// The kernels of the indexer study. Only the developer selftest reads them.
pub const study_index = struct {
    pub const score: []align(@alignOf(u32)) const u8 = &study_index_score_spv;
    pub const digit_recount: []align(@alignOf(u32)) const u8 = &study_index_digit_recount_spv;
    pub const digit_carry: []align(@alignOf(u32)) const u8 = &study_index_digit_carry_spv;
    pub const list_recount: []align(@alignOf(u32)) const u8 = &study_index_list_recount_spv;
    pub const list_carry: []align(@alignOf(u32)) const u8 = &study_index_list_carry_spv;
};

/// The blobs of the q8 input form, in a build with `-Dmatmul-input=q8` alone.
pub const q8 = if (build_options.matmul_input == .q8) @import("spirv_q8.zig") else struct {
    pub const ordered_blobs = [_][]const u8{};
    pub const spv_name_list = [_]SpvName{};
};

/// The blobs of the expert kernels and of the gated residual kernels. Each file holds the embeds,
/// the names, and the ordered blobs of one shader table file.
pub const experts = @import("spirv_experts.zig");
pub const gated = @import("spirv_gated.zig");

/// The name of each SPIR-V blob, keyed by its address. A trace build reads it to name the shader
/// of a recorded dispatch, and a build without trace holds an empty table.
pub const spv_names: []const SpvName = if (core_log.hot)
    &(base_spv_names ++ q8.spv_name_list ++ experts.spv_name_list ++ gated.spv_name_list)
else
    &.{};

const base_spv_names = [_]SpvName{
    .{ .code = &vec_add_spv, .name = "vec_add" },
    .{ .code = &residual_add_spv, .name = "residual_add" },
    .{ .code = &sigmoid_gate_spv, .name = "sigmoid_gate" },
    .{ .code = &attention_spv, .name = "attention" },
    .{ .code = &attention_f16_spv, .name = "attention_f16" },
    .{ .code = &attention_split_spv, .name = "attention_split" },
    .{ .code = &attention_split_f16_spv, .name = "attention_split_f16" },
    .{ .code = &attention_merge_spv, .name = "attention_merge" },
    .{ .code = &rope_spv, .name = "rope" },
    .{ .code = &rope_multi_spv, .name = "rope_multi" },
    .{ .code = &rmsnorm_spv, .name = "rmsnorm" },
    .{ .code = &swiglu_spv, .name = "swiglu" },
    .{ .code = &linear_q8_0_spv, .name = "linear_q8_0" },
    .{ .code = &linear_q8_0_reduce_spv, .name = "linear_q8_0_reduce" },
    .{ .code = &linear_q4_0_reduce_spv, .name = "linear_q4_0_reduce" },
    .{ .code = &linear_q8_0_subgroup_spv, .name = "linear_q8_0_subgroup" },
    .{ .code = &linear_q8_0_batch_spv, .name = "linear_q8_0_batch" },
    .{ .code = &linear_q8_0_gemm_spv, .name = "linear_q8_0_gemm" },
    .{ .code = &linear_q4_0_batch_spv, .name = "linear_q4_0_batch" },
    .{ .code = &linear_q2_0_span_rows1_spv, .name = "linear_q2_0_span_rows1" },
    .{ .code = &linear_q2_0_span_rows2_spv, .name = "linear_q2_0_span_rows2" },
    .{ .code = &linear_q2_0_span_rows3_spv, .name = "linear_q2_0_span_rows3" },
    .{ .code = &linear_q2_0_span_rows4_spv, .name = "linear_q2_0_span_rows4" },
    .{ .code = &linear_q2_0_span_rows5_spv, .name = "linear_q2_0_span_rows5" },
    .{ .code = &linear_q2_0_span_rows6_spv, .name = "linear_q2_0_span_rows6" },
    .{ .code = &linear_q2_0_span_rows7_spv, .name = "linear_q2_0_span_rows7" },
    .{ .code = &linear_q2_0_span_rows8_spv, .name = "linear_q2_0_span_rows8" },
    .{ .code = &linear_q2_0_batch_spv, .name = "linear_q2_0_batch" },
    .{ .code = &linear_q2_0_gemm_spv, .name = "linear_q2_0_gemm" },
    .{ .code = &linear_f32_reduce_spv, .name = "linear_f32_reduce" },
    .{ .code = &rmsnorm_batch_spv, .name = "rmsnorm_batch" },
    .{ .code = &rope_multi_batch_spv, .name = "rope_multi_batch" },
    .{ .code = &attention_batch_spv, .name = "attention_batch" },
    .{ .code = &attention_batch_f16_spv, .name = "attention_batch_f16" },
    .{ .code = &attention_multi_stream_spv, .name = "attention_multi_stream" },
    .{ .code = &attention_multi_stream_f16_spv, .name = "attention_multi_stream_f16" },
    .{ .code = &kv_commit_f16_spv, .name = "kv_commit_f16" },
    .{ .code = &gdn_decode_spv, .name = "gdn_decode" },
    .{ .code = &gdn_chunk_conv_spv, .name = "gdn_chunk_conv" },
    .{ .code = &gdn_chunk_scan_spv, .name = "gdn_chunk_scan" },
    .{ .code = &gdn_chunk_norm_spv, .name = "gdn_chunk_norm" },
    .{ .code = &qwen_qk_norm_spv, .name = "qwen_qk_norm" },
    .{ .code = &nextn_pair_spv, .name = "nextn_pair" },
    .{ .code = &memory_roof_read_spv, .name = "memory_roof_read" },
    .{ .code = &hadamard_rotate_spv, .name = "hadamard_rotate" },
    .{ .code = &gdn_decode_grouped_spv, .name = "gdn_decode_grouped" },
    .{ .code = &gdn_decode_heads1_spv, .name = "gdn_decode_heads1" },
    .{ .code = &gdn_decode_heads2_spv, .name = "gdn_decode_heads2" },
    .{ .code = &gdn_decode_grouped_heads3_spv, .name = "gdn_decode_grouped_heads3" },
    .{ .code = &gdn_chunk_scan_grouped_spv, .name = "gdn_chunk_scan_grouped" },
    .{ .code = &gdn_chunk_norm_grouped_spv, .name = "gdn_chunk_norm_grouped" },
    .{ .code = &inkling_mix_spv, .name = "inkling_mix" },
    .{ .code = &inkling_gate_spv, .name = "inkling_gate" },
    .{ .code = &inkling_control_spv, .name = "inkling_control" },
    .{ .code = &inkling_prep_spv, .name = "inkling_prep" },
    .{ .code = &inkling_prep_f16_spv, .name = "inkling_prep_f16" },
    .{ .code = &inkling_conv_res_spv, .name = "inkling_conv_res" },
    .{ .code = &moe_sum_conv_spv, .name = "moe_sum_conv" },
    .{ .code = &moe_topk_spv, .name = "moe_topk" },
    .{ .code = &moe_groups_spv, .name = "moe_groups" },
    .{ .code = &linear_q2_0_group_rows1_spv, .name = "linear_q2_0_group_rows1" },
    .{ .code = &linear_q2_0_group_rows2_spv, .name = "linear_q2_0_group_rows2" },
    .{ .code = &linear_q2_0_group_rows3_spv, .name = "linear_q2_0_group_rows3" },
    .{ .code = &linear_q2_0_group_rows4_spv, .name = "linear_q2_0_group_rows4" },
    .{ .code = &linear_q2_0_group_rows5_spv, .name = "linear_q2_0_group_rows5" },
    .{ .code = &linear_q2_0_group_rows6_spv, .name = "linear_q2_0_group_rows6" },
    .{ .code = &linear_q2_0_group_rows7_spv, .name = "linear_q2_0_group_rows7" },
    .{ .code = &linear_q2_0_group_rows8_spv, .name = "linear_q2_0_group_rows8" },
    .{ .code = &linear_iq4_nl_group_rows1_spv, .name = "linear_iq4_nl_group_rows1" },
    .{ .code = &linear_iq4_nl_group_rows2_spv, .name = "linear_iq4_nl_group_rows2" },
    .{ .code = &linear_iq4_nl_group_rows3_spv, .name = "linear_iq4_nl_group_rows3" },
    .{ .code = &linear_iq4_nl_group_rows4_spv, .name = "linear_iq4_nl_group_rows4" },
    .{ .code = &linear_iq4_nl_group_rows5_spv, .name = "linear_iq4_nl_group_rows5" },
    .{ .code = &linear_iq4_nl_group_rows6_spv, .name = "linear_iq4_nl_group_rows6" },
    .{ .code = &linear_iq4_nl_group_rows7_spv, .name = "linear_iq4_nl_group_rows7" },
    .{ .code = &linear_iq4_nl_group_rows8_spv, .name = "linear_iq4_nl_group_rows8" },
    .{ .code = &linear_iq2_xxs_group_rows1_spv, .name = "linear_iq2_xxs_group_rows1" },
    .{ .code = &linear_iq2_xxs_group_rows2_spv, .name = "linear_iq2_xxs_group_rows2" },
    .{ .code = &linear_iq2_xxs_group_rows3_spv, .name = "linear_iq2_xxs_group_rows3" },
    .{ .code = &linear_iq2_xxs_group_rows4_spv, .name = "linear_iq2_xxs_group_rows4" },
    .{ .code = &linear_iq2_xxs_group_rows5_spv, .name = "linear_iq2_xxs_group_rows5" },
    .{ .code = &linear_iq2_xxs_group_rows6_spv, .name = "linear_iq2_xxs_group_rows6" },
    .{ .code = &linear_iq2_xxs_group_rows7_spv, .name = "linear_iq2_xxs_group_rows7" },
    .{ .code = &linear_iq2_xxs_group_rows8_spv, .name = "linear_iq2_xxs_group_rows8" },
    .{ .code = &linear_iq2_xxs_situ_rows1_spv, .name = "linear_iq2_xxs_situ_rows1" },
    .{ .code = &linear_iq2_xxs_situ_rows2_spv, .name = "linear_iq2_xxs_situ_rows2" },
    .{ .code = &linear_iq2_xxs_situ_rows3_spv, .name = "linear_iq2_xxs_situ_rows3" },
    .{ .code = &linear_iq2_xxs_situ_rows4_spv, .name = "linear_iq2_xxs_situ_rows4" },
    .{ .code = &linear_iq2_xxs_situ_rows5_spv, .name = "linear_iq2_xxs_situ_rows5" },
    .{ .code = &linear_iq2_xxs_situ_rows6_spv, .name = "linear_iq2_xxs_situ_rows6" },
    .{ .code = &linear_iq2_xxs_situ_rows7_spv, .name = "linear_iq2_xxs_situ_rows7" },
    .{ .code = &linear_iq2_xxs_situ_rows8_spv, .name = "linear_iq2_xxs_situ_rows8" },
    .{ .code = &linear_q6_k_span_rows1_spv, .name = "linear_q6_k_span_rows1" },
    .{ .code = &linear_q6_k_span_rows2_spv, .name = "linear_q6_k_span_rows2" },
    .{ .code = &linear_q6_k_span_rows3_spv, .name = "linear_q6_k_span_rows3" },
    .{ .code = &linear_q6_k_span_rows4_spv, .name = "linear_q6_k_span_rows4" },
    .{ .code = &linear_q6_k_span_rows5_spv, .name = "linear_q6_k_span_rows5" },
    .{ .code = &linear_q6_k_span_rows6_spv, .name = "linear_q6_k_span_rows6" },
    .{ .code = &linear_q6_k_span_rows7_spv, .name = "linear_q6_k_span_rows7" },
    .{ .code = &linear_q6_k_span_rows8_spv, .name = "linear_q6_k_span_rows8" },
    .{ .code = &linear_q6_k_softcap_rows1_spv, .name = "linear_q6_k_softcap_rows1" },
    .{ .code = &linear_q6_k_softcap_rows2_spv, .name = "linear_q6_k_softcap_rows2" },
    .{ .code = &linear_q6_k_softcap_rows3_spv, .name = "linear_q6_k_softcap_rows3" },
    .{ .code = &linear_q6_k_softcap_rows4_spv, .name = "linear_q6_k_softcap_rows4" },
    .{ .code = &linear_q6_k_softcap_rows5_spv, .name = "linear_q6_k_softcap_rows5" },
    .{ .code = &linear_q6_k_softcap_rows6_spv, .name = "linear_q6_k_softcap_rows6" },
    .{ .code = &linear_q6_k_softcap_rows7_spv, .name = "linear_q6_k_softcap_rows7" },
    .{ .code = &linear_q6_k_softcap_rows8_spv, .name = "linear_q6_k_softcap_rows8" },
    .{ .code = &linear_q2_0_frames_rows1_spv, .name = "linear_q2_0_frames_rows1" },
    .{ .code = &linear_q2_0_frames_rows2_spv, .name = "linear_q2_0_frames_rows2" },
    .{ .code = &linear_q2_0_frames_rows3_spv, .name = "linear_q2_0_frames_rows3" },
    .{ .code = &linear_q2_0_frames_rows4_spv, .name = "linear_q2_0_frames_rows4" },
    .{ .code = &linear_q2_0_frames_rows5_spv, .name = "linear_q2_0_frames_rows5" },
    .{ .code = &linear_q2_0_frames_rows6_spv, .name = "linear_q2_0_frames_rows6" },
    .{ .code = &linear_q2_0_frames_rows7_spv, .name = "linear_q2_0_frames_rows7" },
    .{ .code = &linear_q2_0_frames_rows8_spv, .name = "linear_q2_0_frames_rows8" },
    .{ .code = &linear_iq4_nl_frames_rows1_spv, .name = "linear_iq4_nl_frames_rows1" },
    .{ .code = &linear_iq4_nl_frames_rows2_spv, .name = "linear_iq4_nl_frames_rows2" },
    .{ .code = &linear_iq4_nl_frames_rows3_spv, .name = "linear_iq4_nl_frames_rows3" },
    .{ .code = &linear_iq4_nl_frames_rows4_spv, .name = "linear_iq4_nl_frames_rows4" },
    .{ .code = &linear_iq4_nl_frames_rows5_spv, .name = "linear_iq4_nl_frames_rows5" },
    .{ .code = &linear_iq4_nl_frames_rows6_spv, .name = "linear_iq4_nl_frames_rows6" },
    .{ .code = &linear_iq4_nl_frames_rows7_spv, .name = "linear_iq4_nl_frames_rows7" },
    .{ .code = &linear_iq4_nl_frames_rows8_spv, .name = "linear_iq4_nl_frames_rows8" },
    .{ .code = &linear_iq2_xxs_situ_frames_rows1_spv, .name = "linear_iq2_xxs_situ_frames_rows1" },
    .{ .code = &linear_iq2_xxs_situ_frames_rows2_spv, .name = "linear_iq2_xxs_situ_frames_rows2" },
    .{ .code = &linear_iq2_xxs_situ_frames_rows3_spv, .name = "linear_iq2_xxs_situ_frames_rows3" },
    .{ .code = &linear_iq2_xxs_situ_frames_rows4_spv, .name = "linear_iq2_xxs_situ_frames_rows4" },
    .{ .code = &linear_iq2_xxs_situ_frames_rows5_spv, .name = "linear_iq2_xxs_situ_frames_rows5" },
    .{ .code = &linear_iq2_xxs_situ_frames_rows6_spv, .name = "linear_iq2_xxs_situ_frames_rows6" },
    .{ .code = &linear_iq2_xxs_situ_frames_rows7_spv, .name = "linear_iq2_xxs_situ_frames_rows7" },
    .{ .code = &linear_iq2_xxs_situ_frames_rows8_spv, .name = "linear_iq2_xxs_situ_frames_rows8" },
    .{ .code = &attention_split_rel_spv, .name = "attention_split_rel" },
    .{ .code = &attention_split_rel_f16_spv, .name = "attention_split_rel_f16" },
    .{ .code = &attention_merge_rel_spv, .name = "attention_merge_rel" },
    .{ .code = &attention_split_select_spv, .name = "attention_split_select" },
    .{ .code = &attention_split_select_f16_spv, .name = "attention_split_select_f16" },
    .{ .code = &study_q2_down_rows_named_spv, .name = "study_q2_down_rows_named" },
    .{ .code = &study_q2_down_all_named_spv, .name = "study_q2_down_all_named" },
    .{ .code = &study_q2_down_late_levels_spv, .name = "study_q2_down_late_levels" },
    .{ .code = &study_q2_down_outer_outputs_spv, .name = "study_q2_down_outer_outputs" },
    .{ .code = &study_kq_column_spv, .name = "study_kq_column" },
    .{ .code = &study_kq_unit_spv, .name = "study_kq_unit" },
    .{ .code = &study_kq_walk_spv, .name = "study_kq_walk" },
    .{ .code = &study_kq_walk_unit_spv, .name = "study_kq_walk_unit" },
    .{ .code = &study_gdn_precise_prod_spv, .name = "study_gdn_precise_prod" },
    .{ .code = &study_gdn_open_hold_spv, .name = "study_gdn_open_hold" },
    .{ .code = &study_gdn_precise_hold_spv, .name = "study_gdn_precise_hold" },
    .{ .code = &study_gdn_precise_lanes_spv, .name = "study_gdn_precise_lanes" },
    .{ .code = &study_gdn_precise_halves_spv, .name = "study_gdn_precise_halves" },
    .{ .code = &study_gdn_precise_quarters_spv, .name = "study_gdn_precise_quarters" },
    .{ .code = &study_topk_word_spv, .name = "study_topk_word" },
    .{ .code = &study_index_score_spv, .name = "study_index_score" },
    .{ .code = &study_index_digit_recount_spv, .name = "study_index_digit_recount" },
    .{ .code = &study_index_digit_carry_spv, .name = "study_index_digit_carry" },
    .{ .code = &study_index_list_recount_spv, .name = "study_index_list_recount" },
    .{ .code = &study_index_list_carry_spv, .name = "study_index_list_carry" },
};

// -- types ------------------------------------------------------------------

/// One entry of `spv_names`.
pub const SpvName = struct { code: *const anyopaque, name: []const u8 };

/// The float adds, subtracts, and multiplies of a blob, the count of them without the
/// NoContraction mark, and the count of the fused multiply-adds of the GLSL.std.450 set.
pub const FloatOps = struct { ops: u32, open: u32, fma: u32 = 0 };

// -- api --------------------------------------------------------------------

/// Count the float operations of a SPIR-V module and those that a driver can fuse.
pub fn floatOps(gpa: Allocator, words: []const u32) (Allocator.Error || error{Invalid})!FloatOps {
    if (words.len < header_words) return error.Invalid;
    if (words[0] != spirv_magic) return error.Invalid;

    const bound = words[3];
    var pinned: std.DynamicBitSetUnmanaged = try .initEmpty(gpa, bound);
    defer pinned.deinit(gpa);

    // The first pass reads the marks and the second reads the operations, so the order of the
    // module sections does not matter.
    var counts: FloatOps = .{ .ops = 0, .open = 0 };
    var glsl_set: ?u32 = null;
    for (0..2) |pass| {
        var at: usize = header_words;
        // Each step moves past one instruction of at least one word.
        while (at < words.len) {
            const count = words[at] >> 16;
            const opcode = words[at] & 0xffff;
            if (count == 0 or at + count > words.len) return error.Invalid;

            const float_op = opcode == op_fadd or opcode == op_fsub or opcode == op_fmul;
            const marks = opcode == op_decorate and count >= 3 and
                words[at + 2] == decoration_no_contraction;
            if (pass == 0 and marks) {
                if (words[at + 1] >= bound) return error.Invalid;
                pinned.set(words[at + 1]);
            } else if (pass == 0 and opcode == op_ext_inst_import and count >= 3) {
                const name = std.mem.sliceAsBytes(words[at + 2 .. at + count]);
                if (std.mem.startsWith(u8, name, "GLSL.std.450\x00")) {
                    glsl_set = words[at + 1];
                }
            } else if (pass == 1 and opcode == op_ext_inst) {
                if (count < 5) return error.Invalid;
                const set = words[at + 3];
                counts.fma += @intFromBool(set == glsl_set and words[at + 4] == glsl_fma);
            } else if (pass == 1 and float_op) {
                if (count < 5 or words[at + 2] >= bound) return error.Invalid;
                counts.ops += 1;
                counts.open += @intFromBool(!pinned.isSet(words[at + 2]));
            }

            at += count;
        }
    }

    assert(counts.open <= counts.ops);
    return counts;
}

// -- tests ------------------------------------------------------------------

test "spv_names holds an entry for every SPIR-V blob of this file" {
    const source = @embedFile("spirv.zig");
    var declared: usize = 0;
    var lines = std.mem.splitScalar(u8, source, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "pub const ")) continue;

        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = line["pub const ".len..colon];
        if (!std.mem.endsWith(u8, name, "_spv")) continue;

        var needle_buffer: [96]u8 = undefined;
        const needle = try std.fmt.bufPrint(&needle_buffer, ".code = &{s},", .{name});
        std.testing.expect(std.mem.indexOf(u8, source, needle) != null) catch |err| {
            std.debug.print("spv_names lacks an entry for {s}\n", .{name});
            return err;
        };
        declared += 1;
    }

    try std.testing.expect(declared > 0);
    if (core_log.hot) {
        const tables = experts.spv_name_list.len + gated.spv_name_list.len;
        try std.testing.expectEqual(declared + q8.spv_name_list.len + tables, spv_names.len);
    }
}

const OrderedHits = struct { names: usize, prefixes: usize, prefix_at: ?usize };

fn orderedHits(
    comptime names: []const []const u8,
    comptime prefixes: []const []const u8,
    comptime name: []const u8,
) OrderedHits {
    var hits = OrderedHits{ .names = 0, .prefixes = 0, .prefix_at = null };
    for (names) |blob| {
        if (std.mem.eql(u8, blob, name)) {
            hits.names += 1;
        }
    }

    for (prefixes, 0..) |prefix, at| {
        if (std.mem.startsWith(u8, name, prefix)) {
            hits.prefixes += 1;
            hits.prefix_at = at;
        }
    }

    return hits;
}

test "every blob of ordered_blobs marks each float add and multiply NoContraction" {
    const parsed = try checkOrdered(@This(), &ordered_blobs, &ordered_prefixes);
    try std.testing.expect(parsed > ordered_blobs.len);
    const q8_parsed = try checkOrdered(q8, &q8.ordered_blobs, &.{});
    try std.testing.expect(q8_parsed >= q8.ordered_blobs.len);
}

/// The families whose pass 1 must read no local array at a run-time index. A family joins with
/// its prefix here, or with a list of its own file and a call of `checkLocalReads`.
const local_read_prefixes = [_][]const u8{
    "linear_q2_0_span_rows",
    "linear_q2_0_group_rows",
    "linear_q2_0_frames_rows",
};

test "no blob of local_read_prefixes reads a local array at a run-time index in pass 1" {
    const spirv_local = @import("spirv_local.zig");
    const limits = @import("../../core/limits.zig");
    const checked = try spirv_local.checkLocalReads(@This(), &local_read_prefixes);
    try std.testing.expectEqual(local_read_prefixes.len * limits.span_rows_max, checked);
}

/// The lanes blobs of the GDN step. Each lane holds its state column in registers for a whole
/// run, so no read of that column can go through a local array.
const gdn_lanes_prefixes = [_][]const u8{ "gdn_decode_heads", "gdn_decode_grouped_heads" };

test "no lanes blob of the GDN step reads a local array at a run-time index" {
    const spirv_local = @import("spirv_local.zig");
    const checked = try spirv_local.checkLocalReads(@This(), &gdn_lanes_prefixes);
    const fused_prefixes = [_][]const u8{"gdn_decode_fused_sigmoid_heads"};
    const checked_gated = try spirv_local.checkLocalReads(gated, &fused_prefixes);
    try std.testing.expectEqual(3, checked);
    try std.testing.expectEqual(1, checked_gated);
}

/// Parse every blob of `namespace`, and check that each blob that `names` lists or that a prefix
/// of `prefixes` matches marks every float add and multiply NoContraction. Each name and each
/// prefix must match a blob. Returns the count of the parsed blobs.
pub fn checkOrdered(
    comptime namespace: type,
    comptime names: []const []const u8,
    comptime prefixes: []const []const u8,
) !usize {
    // The loop walks every declaration of the namespace at compile time.
    @setEvalBranchQuota(200_000);
    const gpa = std.testing.allocator;
    var parsed: usize = 0;
    var ordered: usize = 0;
    var prefix_hits = [_]usize{0} ** prefixes.len;
    inline for (@typeInfo(namespace).@"struct".decls) |decl| {
        if (comptime !std.mem.endsWith(u8, decl.name, "_spv")) continue;

        const name = decl.name[0 .. decl.name.len - "_spv".len];
        const words = std.mem.bytesAsSlice(u32, &@field(namespace, decl.name));
        const counts = try floatOps(gpa, words);
        parsed += 1;
        const hits = comptime orderedHits(names, prefixes, name);
        if (comptime hits.names + hits.prefixes == 0) continue;

        ordered += hits.names;
        if (hits.prefix_at) |at| {
            prefix_hits[at] += 1;
        }

        try std.testing.expect(counts.ops > 0);
        if (counts.fma != 0) {
            std.log.err("{s}: {d} fused multiply-adds round once", .{ name, counts.fma });
            return error.TestExpectedEqual;
        }
        if (counts.open != 0) {
            std.log.err("{s}: {d} of {d} float ops lack NoContraction", .{
                name,
                counts.open,
                counts.ops,
            });
            return error.TestExpectedEqual;
        }
    }

    try std.testing.expectEqual(names.len, ordered);
    for (prefix_hits) |hits| {
        try std.testing.expect(hits > 0);
    }

    return parsed;
}

/// Check that `list` names each blob of `namespace` once, by its address and its name, and that
/// `list` holds no other entry.
pub fn checkNames(comptime namespace: type, list: []const SpvName) !void {
    // The loop walks every declaration of the namespace at compile time.
    @setEvalBranchQuota(200_000);
    var declared: usize = 0;
    inline for (@typeInfo(namespace).@"struct".decls) |decl| {
        if (comptime !std.mem.endsWith(u8, decl.name, "_spv")) continue;

        const name = decl.name[0 .. decl.name.len - "_spv".len];
        const code: *const anyopaque = &@field(namespace, decl.name);
        var hits: usize = 0;
        for (list) |entry| {
            if (entry.code == code and std.mem.eql(u8, entry.name, name)) {
                hits += 1;
            }
        }

        std.testing.expectEqual(1, hits) catch |err| {
            std.log.err("spv_name_list holds {d} entries for {s}", .{ hits, name });
            return err;
        };
        declared += 1;
    }

    try std.testing.expectEqual(declared, list.len);
}

test "floatOps counts the unmarked float operations and each Fma, and refuses a cut module" {
    const gpa = std.testing.allocator;
    // Ids: 1 the float type, 2 an operand, 3 to 6 results. Only result 3 carries the mark.
    const words = [_]u32{ spirv_magic, 0x00010500, 0, 7, 0 } ++
        [_]u32{ 3 << 16 | op_decorate, 3, decoration_no_contraction } ++
        [_]u32{ 5 << 16 | op_fadd, 1, 3, 2, 2 } ++
        [_]u32{ 5 << 16 | op_fmul, 1, 4, 2, 2 } ++
        [_]u32{ 5 << 16 | op_fsub, 1, 5, 2, 2 } ++
        // OpIAdd: an integer add is not a float operation.
        [_]u32{ 5 << 16 | 128, 1, 6, 2, 2 };
    try std.testing.expectEqual(FloatOps{ .ops = 3, .open = 2 }, try floatOps(gpa, &words));
    // Id 7 imports GLSL.std.450, and result 8 is its Fma of three operands.
    const glsl = [_]u32{ 6 << 16 | op_ext_inst_import, 7 } ++
        @as([4]u32, @bitCast(@as([16]u8, "GLSL.std.450\x00\x00\x00\x00".*)));
    const fma = [_]u32{ 8 << 16 | op_ext_inst, 1, 8, 7, glsl_fma, 2, 2, 2 };
    var with_fma = words ++ glsl ++ fma;
    with_fma[3] = 9;
    const want: FloatOps = .{ .ops = 3, .open = 2, .fma = 1 };
    try std.testing.expectEqual(want, try floatOps(gpa, &with_fma));
    try std.testing.expectError(error.Invalid, floatOps(gpa, words[0 .. words.len - 1]));
    try std.testing.expectError(error.Invalid, floatOps(gpa, words[1..]));
}
