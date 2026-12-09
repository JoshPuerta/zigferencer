//! The shader rows of the gated residual kernels, the engram gate, and the GDN step of the Qwen4
//! family. `build.zig` compiles each row under `-Druntime=vulkan`, and `kernels/spirv_gated.zig`
//! embeds each blob.

const shader_rows = @import("shader_rows.zig");

const ShaderRow = shader_rows.ShaderRow;

// -- constants --------------------------------------------------------------

pub const rows = [_]ShaderRow{};
