//! The shader rows of the expert kernels: the grouped K-quant expert linears and the router.
//! `build.zig` compiles each row under `-Druntime=vulkan`, and `kernels/spirv_experts.zig` embeds
//! each blob.

const shader_rows = @import("shader_rows.zig");

const ShaderRow = shader_rows.ShaderRow;

// -- constants --------------------------------------------------------------

pub const rows = [_]ShaderRow{};
