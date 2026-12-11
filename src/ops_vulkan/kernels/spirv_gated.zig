//! The SPIR-V blobs of the gated residual kernels, the engram gate, the Qwen4 GDN step, the
//! k-split mix down GEMM, and the Qwen4 indexer.
//! `build.zig` compiles each row of `shaders/table_gated.zig`, and this file embeds each blob in
//! the form that "SPIR-V embeds" of `spirv.zig` states. The two tests of `spirv.zig` run over the
//! blobs of this file.

const std = @import("std");
const spirv = @import("spirv.zig");

const SpvName = spirv.SpvName;

// -- constants --------------------------------------------------------------

/// The blobs of this file whose bits depend on the order of their float sums, as `ordered_blobs`
/// of `spirv.zig`.
const ordered_blobs = [_][]const u8{
    "gated_residual_epilogue",
    "gated_residual_epilogue_ffn",
    "gated_residual_epilogue_reload",
    "gated_residual_epilogue_ffn_reload",
    "gated_residual_rank",
    "gated_residual_mix",
    "engram_gate",
    "gdn_decode_fused_sigmoid",
    "gdn_decode_fused_sigmoid_heads2",
    "linear_q8_0_gemm_split",
    "linear_gemm_split_sum",
    "index_score",
    "index_norm",
};

/// The families of one blob per row count under the same rule, as `ordered_prefixes` of
/// `spirv.zig`. Each prefix must match at least one blob.
const ordered_prefixes = [_][]const u8{};

// One blob per shader row, in the form that "SPIR-V embeds" of `spirv.zig` states.
pub const gated_residual_epilogue_spv: [
    @embedFile(
        "gated_residual_epilogue.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gated_residual_epilogue.spv").*;

pub const gated_residual_epilogue_ffn_spv: [
    @embedFile(
        "gated_residual_epilogue_ffn.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gated_residual_epilogue_ffn.spv").*;

pub const gated_residual_epilogue_reload_spv: [
    @embedFile(
        "gated_residual_epilogue_reload.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gated_residual_epilogue_reload.spv").*;

pub const gated_residual_epilogue_ffn_reload_spv: [
    @embedFile(
        "gated_residual_epilogue_ffn_reload.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gated_residual_epilogue_ffn_reload.spv").*;

pub const gated_residual_rank_spv: [
    @embedFile(
        "gated_residual_rank.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gated_residual_rank.spv").*;

pub const gated_residual_mix_spv: [
    @embedFile(
        "gated_residual_mix.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gated_residual_mix.spv").*;

pub const engram_gate_spv: [
    @embedFile(
        "engram_gate.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("engram_gate.spv").*;

pub const gdn_decode_fused_sigmoid_spv: [
    @embedFile(
        "gdn_decode_fused_sigmoid.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gdn_decode_fused_sigmoid.spv").*;

pub const gdn_decode_fused_sigmoid_heads2_spv: [
    @embedFile(
        "gdn_decode_fused_sigmoid_heads2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("gdn_decode_fused_sigmoid_heads2.spv").*;

pub const linear_q8_0_gemm_split_spv: [
    @embedFile(
        "linear_q8_0_gemm_split.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q8_0_gemm_split.spv").*;

pub const linear_gemm_split_sum_spv: [
    @embedFile(
        "linear_gemm_split_sum.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_gemm_split_sum.spv").*;

pub const index_score_spv: [
    @embedFile(
        "index_score.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("index_score.spv").*;

pub const index_digit_spv: [
    @embedFile(
        "index_digit.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("index_digit.spv").*;

pub const index_list_spv: [
    @embedFile(
        "index_list.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("index_list.spv").*;

pub const index_norm_spv: [
    @embedFile(
        "index_norm.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("index_norm.spv").*;

/// The name of each blob of this file. `spirv.spv_names` holds them in a trace build.
pub const spv_name_list = [_]SpvName{
    .{ .code = &gated_residual_epilogue_spv, .name = "gated_residual_epilogue" },
    .{ .code = &gated_residual_epilogue_ffn_spv, .name = "gated_residual_epilogue_ffn" },
    .{ .code = &gated_residual_epilogue_reload_spv, .name = "gated_residual_epilogue_reload" },
    .{
        .code = &gated_residual_epilogue_ffn_reload_spv,
        .name = "gated_residual_epilogue_ffn_reload",
    },
    .{ .code = &gated_residual_rank_spv, .name = "gated_residual_rank" },
    .{ .code = &gated_residual_mix_spv, .name = "gated_residual_mix" },
    .{ .code = &engram_gate_spv, .name = "engram_gate" },
    .{ .code = &gdn_decode_fused_sigmoid_spv, .name = "gdn_decode_fused_sigmoid" },
    .{ .code = &gdn_decode_fused_sigmoid_heads2_spv, .name = "gdn_decode_fused_sigmoid_heads2" },
    .{ .code = &linear_q8_0_gemm_split_spv, .name = "linear_q8_0_gemm_split" },
    .{ .code = &linear_gemm_split_sum_spv, .name = "linear_gemm_split_sum" },
    .{ .code = &index_score_spv, .name = "index_score" },
    .{ .code = &index_digit_spv, .name = "index_digit" },
    .{ .code = &index_list_spv, .name = "index_list" },
    .{ .code = &index_norm_spv, .name = "index_norm" },
};

// -- tests ------------------------------------------------------------------

test "spv_names holds an entry for every SPIR-V blob of this file" {
    try spirv.checkNames(@This(), &spv_name_list);
}

test "every blob of ordered_blobs marks each float add and multiply NoContraction" {
    const parsed = try spirv.checkOrdered(@This(), &ordered_blobs, &ordered_prefixes);
    try std.testing.expect(parsed >= ordered_blobs.len);
}
