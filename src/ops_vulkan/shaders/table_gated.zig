//! The shader rows of the gated residual kernels, the engram gate, and the GDN step of the Qwen4
//! family. `build.zig` compiles each row under `-Druntime=vulkan`, and `kernels/spirv_gated.zig`
//! embeds each blob.

const std = @import("std");
const limits = @import("../../core/limits.zig");
const shader_rows = @import("shader_rows.zig");

const ShaderRow = shader_rows.ShaderRow;

const print = std.fmt.comptimePrint;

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
    gdnLanes("gdn_decode_fused_sigmoid_heads2", &.{ "FUSED_PROJ", "SIGMOID_GATE" }, 2),
};

// -- api --------------------------------------------------------------------

/// The lanes form of `gdn_decode.comp` for `v_per_k` value heads a key head, with the form defines
/// `extra`. The shader refuses a head width or a tap count that its key list and its conv lack.
pub fn gdnLanes(
    comptime name: []const u8,
    comptime extra: []const []const u8,
    comptime v_per_k: u32,
) ShaderRow {
    const known = std.mem.indexOfScalar(u32, &limits.gdn_lanes_v_per_k, v_per_k) != null;
    comptime std.debug.assert(known);
    const defines = extra ++ [_][]const u8{
        "HEAD_LANES",
        print("V_PER_K={d}", .{v_per_k}),
        print("HEAD_DIM={d}", .{limits.gdn_head_dim}),
        print("CONV_TAPS={d}", .{limits.gdn_conv_taps}),
    };
    return .variant(name, "gdn_decode", defines);
}
