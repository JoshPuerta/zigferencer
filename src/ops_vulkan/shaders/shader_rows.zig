//! The row type of the shader table, and the functions that make the rows of a span family.
//! `build.zig` and each table file of this directory read this file, so every row has one type.
//!
//! Defines. Each define reaches `glslc` as a `-D` argument, and the host reads the same constant
//! of `src/core/limits.zig`. A shader whose define is absent fails the compile, so the pair cannot
//! silently fall out of step.

const std = @import("std");
const limits = @import("../../core/limits.zig");

const print = std.fmt.comptimePrint;

// -- constants --------------------------------------------------------------

/// The frame form of a grouped span kernel: the kernel finds the weights of an expert through the
/// frame table of its layer, in the device part or in the host part. `LinearGroup.Quant` binds the
/// same list.
pub const frames_define = "FRAMES";

/// The shared main of the span kernels. Each span kernel includes it.
pub const span_includes = [_][]const u8{"span_body.glsl"};

/// The mains of a block unit kernel: its blob of one row includes the block unit body, its blob of
/// 8 rows the block unit chunk body, and its other chunk blobs the span body.
pub const block_unit_includes = [_][]const u8{
    "span_body.glsl",
    "block_unit_body.glsl",
    "block_unit_chunk_body.glsl",
};

/// The router bounds of the MoE kernels. They size the LDS arrays, and the wrappers refuse a
/// larger router or step.
pub const moe_topk_defines = [_][]const u8{
    print("EXPERTS_MAX={d}u", .{limits.moe_experts_max}),
    print("USED_MAX={d}u", .{limits.moe_used_max}),
};

// -- types ------------------------------------------------------------------

/// One row of the shader table. The import name that source passes to `@embedFile` is
/// `<name>.spv`, and the file is `src/ops_vulkan/shaders/<source>.comp`.
pub const ShaderRow = struct {
    name: []const u8,
    /// The `.comp` stem, when it differs from `name`.
    source: ?[]const u8 = null,
    defines: []const []const u8 = &.{},
    /// The files of `src/ops_vulkan/shaders` that the source includes. `glslc` reports no include
    /// to the build, so an edit of a file that this list lacks leaves a stale blob.
    includes: []const []const u8 = &.{},

    pub fn variant(name: []const u8, source: []const u8, defines: []const []const u8) ShaderRow {
        return .{ .name = name, .source = source, .defines = defines };
    }
};

// -- api --------------------------------------------------------------------

/// The defines of the Q2_0 span matvec at `rows` rows, form A (f32 input). The shader sizes its
/// arrays by OUTPUTS and ROWS, so those values take no `u` suffix.
pub fn spanDefines(comptime rows: u32) [4][]const u8 {
    return spanDefinesOf(rows, "INPUT_F32");
}

/// The span defines at `rows` rows with the input form `input`: `INPUT_F32` or `INPUT_Q8`.
pub fn spanDefinesOf(comptime rows: u32, comptime input: []const u8) [4][]const u8 {
    std.debug.assert(rows >= 1);
    std.debug.assert(rows <= limits.span_rows_max);
    return .{
        print("GRID_X={d}u", .{limits.reduce_grid_x}),
        print("OUTPUTS={d}", .{limits.span_outputs}),
        print("ROWS={d}", .{rows}),
        input,
    };
}

/// A span kernel at one row count. `glslc` reports no include, so the row names the body.
pub fn spanVariant(name: []const u8, source: []const u8, defines: []const []const u8) ShaderRow {
    return .{ .name = name, .source = source, .defines = defines, .includes = &span_includes };
}

/// A span kernel at each row count, one blob per count from 1 to `limits.span_rows_max`. Blob
/// `<stem>_rows<R>` compiles `<source>.comp` with the span defines and `extra`.
pub fn spanFamily(
    comptime stem: []const u8,
    comptime source: []const u8,
    comptime extra: []const []const u8,
) [limits.span_rows_max]ShaderRow {
    return spanFamilyOf(stem, source, extra, "INPUT_F32");
}

/// `spanFamily` of a Q4_K or Q5_K kernel, whose one-row blob steps one block unit a lane.
pub fn blockUnitFamily(
    comptime stem: []const u8,
    comptime source: []const u8,
    comptime extra: []const []const u8,
) [limits.span_rows_max]ShaderRow {
    var family = spanFamily(stem, source, extra);
    for (&family) |*shader| {
        shader.includes = &block_unit_includes;
    }
    return family;
}

/// `spanFamily` with the input form `input`.
pub fn spanFamilyOf(
    comptime stem: []const u8,
    comptime source: []const u8,
    comptime extra: []const []const u8,
    comptime input: []const u8,
) [limits.span_rows_max]ShaderRow {
    // Each blob formats its defines at comptime, which takes more branches than the default quota.
    @setEvalBranchQuota(100_000);
    var family: [limits.span_rows_max]ShaderRow = undefined;
    for (&family, 1..) |*shader, rows| {
        const defines = spanDefinesOf(rows, input) ++ extra[0..extra.len].*;
        shader.* = spanVariant(print("{s}_rows{d}", .{ stem, rows }), source, &defines);
    }
    return family;
}
