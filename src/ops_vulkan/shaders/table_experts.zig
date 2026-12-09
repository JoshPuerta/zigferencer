//! The shader rows of the expert kernels: the grouped K-quant expert linears and the router.
//! `build.zig` compiles each row under `-Druntime=vulkan`, and `kernels/spirv_experts.zig` embeds
//! each blob.

const shader_rows = @import("shader_rows.zig");

const ShaderRow = shader_rows.ShaderRow;
const frames_define = shader_rows.frames_define;
const spanFamily = shader_rows.spanFamily;

// -- constants --------------------------------------------------------------

pub const rows = [_]ShaderRow{
    .variant("moe_topk_softmax", "moe_topk", &(shader_rows.moe_topk_defines ++ .{"SOFTMAX"})),
} ++ spanFamily("linear_q4_k_swiglu_frames", "linear_q4_k_group", &.{ "SWIGLU", frames_define }) ++
    spanFamily("linear_q5_k_swiglu_frames", "linear_q5_k_group", &.{ "SWIGLU", frames_define }) ++
    spanFamily("linear_q5_k_frames", "linear_q5_k_group", &.{frames_define}) ++
    spanFamily("linear_q6_k_frames", "linear_q6_k_span", &.{ "GROUPED", frames_define });
