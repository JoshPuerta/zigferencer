//! The shader rows of the gated residual kernels, the engram gate, and the GDN step of the Qwen4
//! family. `build.zig` compiles each row under `-Druntime=vulkan`, and `kernels/spirv_gated.zig`
//! embeds each blob.

const shader_rows = @import("shader_rows.zig");

const ShaderRow = shader_rows.ShaderRow;

// -- constants --------------------------------------------------------------

pub const rows = [_]ShaderRow{
    .{ .name = "gated_residual_epilogue" },
    .variant("gated_residual_epilogue_ffn", "gated_residual_epilogue", &.{"FFN_SUM"}),
    .variant("gated_residual_epilogue_reload", "gated_residual_epilogue", &.{"RELOAD"}),
    .variant("gated_residual_epilogue_ffn_reload", "gated_residual_epilogue", &.{
        "FFN_SUM",
        "RELOAD",
    }),
    .{ .name = "gated_residual_rank" },
    .{ .name = "gated_residual_mix" },
    .{ .name = "engram_gate" },
    .variant("gdn_decode_fused_sigmoid", "gdn_decode", &.{ "FUSED_PROJ", "SIGMOID_GATE" }),
};
