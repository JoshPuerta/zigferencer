//! The SPIR-V blobs of the expert kernels. `build.zig` compiles each row of
//! `shaders/table_experts.zig`, and this file embeds each blob in the form that "SPIR-V embeds" of
//! `spirv.zig` states. The two tests of `spirv.zig` run over the blobs of this file.

const std = @import("std");
const spirv = @import("spirv.zig");

const SpvName = spirv.SpvName;

// -- constants --------------------------------------------------------------

/// The blobs of this file whose bits depend on the order of their float sums, as `ordered_blobs`
/// of `spirv.zig`.
const ordered_blobs = [_][]const u8{
    "moe_topk_softmax",
};

/// The families of one blob per row count under the same rule, as `ordered_prefixes` of
/// `spirv.zig`. Each prefix must match at least one blob.
const ordered_prefixes = [_][]const u8{
    "linear_q4_k_swiglu_frames_rows",
    "linear_q5_k_swiglu_frames_rows",
    "linear_q5_k_frames_rows",
    "linear_q6_k_frames_rows",
};

// One blob per shader row, in the form that "SPIR-V embeds" of `spirv.zig` states.
pub const moe_topk_softmax_spv: [
    @embedFile(
        "moe_topk_softmax.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("moe_topk_softmax.spv").*;

pub const linear_q4_k_swiglu_frames_rows1_spv: [
    @embedFile(
        "linear_q4_k_swiglu_frames_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q4_k_swiglu_frames_rows1.spv").*;

pub const linear_q4_k_swiglu_frames_rows2_spv: [
    @embedFile(
        "linear_q4_k_swiglu_frames_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q4_k_swiglu_frames_rows2.spv").*;

pub const linear_q4_k_swiglu_frames_rows3_spv: [
    @embedFile(
        "linear_q4_k_swiglu_frames_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q4_k_swiglu_frames_rows3.spv").*;

pub const linear_q4_k_swiglu_frames_rows4_spv: [
    @embedFile(
        "linear_q4_k_swiglu_frames_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q4_k_swiglu_frames_rows4.spv").*;

pub const linear_q4_k_swiglu_frames_rows5_spv: [
    @embedFile(
        "linear_q4_k_swiglu_frames_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q4_k_swiglu_frames_rows5.spv").*;

pub const linear_q4_k_swiglu_frames_rows6_spv: [
    @embedFile(
        "linear_q4_k_swiglu_frames_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q4_k_swiglu_frames_rows6.spv").*;

pub const linear_q4_k_swiglu_frames_rows7_spv: [
    @embedFile(
        "linear_q4_k_swiglu_frames_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q4_k_swiglu_frames_rows7.spv").*;

pub const linear_q4_k_swiglu_frames_rows8_spv: [
    @embedFile(
        "linear_q4_k_swiglu_frames_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q4_k_swiglu_frames_rows8.spv").*;

pub const linear_q5_k_swiglu_frames_rows1_spv: [
    @embedFile(
        "linear_q5_k_swiglu_frames_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_swiglu_frames_rows1.spv").*;

pub const linear_q5_k_swiglu_frames_rows2_spv: [
    @embedFile(
        "linear_q5_k_swiglu_frames_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_swiglu_frames_rows2.spv").*;

pub const linear_q5_k_swiglu_frames_rows3_spv: [
    @embedFile(
        "linear_q5_k_swiglu_frames_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_swiglu_frames_rows3.spv").*;

pub const linear_q5_k_swiglu_frames_rows4_spv: [
    @embedFile(
        "linear_q5_k_swiglu_frames_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_swiglu_frames_rows4.spv").*;

pub const linear_q5_k_swiglu_frames_rows5_spv: [
    @embedFile(
        "linear_q5_k_swiglu_frames_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_swiglu_frames_rows5.spv").*;

pub const linear_q5_k_swiglu_frames_rows6_spv: [
    @embedFile(
        "linear_q5_k_swiglu_frames_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_swiglu_frames_rows6.spv").*;

pub const linear_q5_k_swiglu_frames_rows7_spv: [
    @embedFile(
        "linear_q5_k_swiglu_frames_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_swiglu_frames_rows7.spv").*;

pub const linear_q5_k_swiglu_frames_rows8_spv: [
    @embedFile(
        "linear_q5_k_swiglu_frames_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_swiglu_frames_rows8.spv").*;

pub const linear_q5_k_frames_rows1_spv: [
    @embedFile(
        "linear_q5_k_frames_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_frames_rows1.spv").*;

pub const linear_q5_k_frames_rows2_spv: [
    @embedFile(
        "linear_q5_k_frames_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_frames_rows2.spv").*;

pub const linear_q5_k_frames_rows3_spv: [
    @embedFile(
        "linear_q5_k_frames_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_frames_rows3.spv").*;

pub const linear_q5_k_frames_rows4_spv: [
    @embedFile(
        "linear_q5_k_frames_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_frames_rows4.spv").*;

pub const linear_q5_k_frames_rows5_spv: [
    @embedFile(
        "linear_q5_k_frames_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_frames_rows5.spv").*;

pub const linear_q5_k_frames_rows6_spv: [
    @embedFile(
        "linear_q5_k_frames_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_frames_rows6.spv").*;

pub const linear_q5_k_frames_rows7_spv: [
    @embedFile(
        "linear_q5_k_frames_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_frames_rows7.spv").*;

pub const linear_q5_k_frames_rows8_spv: [
    @embedFile(
        "linear_q5_k_frames_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q5_k_frames_rows8.spv").*;

pub const linear_q6_k_frames_rows1_spv: [
    @embedFile(
        "linear_q6_k_frames_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_frames_rows1.spv").*;

pub const linear_q6_k_frames_rows2_spv: [
    @embedFile(
        "linear_q6_k_frames_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_frames_rows2.spv").*;

pub const linear_q6_k_frames_rows3_spv: [
    @embedFile(
        "linear_q6_k_frames_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_frames_rows3.spv").*;

pub const linear_q6_k_frames_rows4_spv: [
    @embedFile(
        "linear_q6_k_frames_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_frames_rows4.spv").*;

pub const linear_q6_k_frames_rows5_spv: [
    @embedFile(
        "linear_q6_k_frames_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_frames_rows5.spv").*;

pub const linear_q6_k_frames_rows6_spv: [
    @embedFile(
        "linear_q6_k_frames_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_frames_rows6.spv").*;

pub const linear_q6_k_frames_rows7_spv: [
    @embedFile(
        "linear_q6_k_frames_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_frames_rows7.spv").*;

pub const linear_q6_k_frames_rows8_spv: [
    @embedFile(
        "linear_q6_k_frames_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_q6_k_frames_rows8.spv").*;

/// The name of each blob of this file. `spirv.spv_names` holds them in a trace build.
pub const spv_name_list = [_]SpvName{
    .{ .code = &moe_topk_softmax_spv, .name = "moe_topk_softmax" },
    .{ .code = &linear_q4_k_swiglu_frames_rows1_spv, .name = "linear_q4_k_swiglu_frames_rows1" },
    .{ .code = &linear_q4_k_swiglu_frames_rows2_spv, .name = "linear_q4_k_swiglu_frames_rows2" },
    .{ .code = &linear_q4_k_swiglu_frames_rows3_spv, .name = "linear_q4_k_swiglu_frames_rows3" },
    .{ .code = &linear_q4_k_swiglu_frames_rows4_spv, .name = "linear_q4_k_swiglu_frames_rows4" },
    .{ .code = &linear_q4_k_swiglu_frames_rows5_spv, .name = "linear_q4_k_swiglu_frames_rows5" },
    .{ .code = &linear_q4_k_swiglu_frames_rows6_spv, .name = "linear_q4_k_swiglu_frames_rows6" },
    .{ .code = &linear_q4_k_swiglu_frames_rows7_spv, .name = "linear_q4_k_swiglu_frames_rows7" },
    .{ .code = &linear_q4_k_swiglu_frames_rows8_spv, .name = "linear_q4_k_swiglu_frames_rows8" },
    .{ .code = &linear_q5_k_swiglu_frames_rows1_spv, .name = "linear_q5_k_swiglu_frames_rows1" },
    .{ .code = &linear_q5_k_swiglu_frames_rows2_spv, .name = "linear_q5_k_swiglu_frames_rows2" },
    .{ .code = &linear_q5_k_swiglu_frames_rows3_spv, .name = "linear_q5_k_swiglu_frames_rows3" },
    .{ .code = &linear_q5_k_swiglu_frames_rows4_spv, .name = "linear_q5_k_swiglu_frames_rows4" },
    .{ .code = &linear_q5_k_swiglu_frames_rows5_spv, .name = "linear_q5_k_swiglu_frames_rows5" },
    .{ .code = &linear_q5_k_swiglu_frames_rows6_spv, .name = "linear_q5_k_swiglu_frames_rows6" },
    .{ .code = &linear_q5_k_swiglu_frames_rows7_spv, .name = "linear_q5_k_swiglu_frames_rows7" },
    .{ .code = &linear_q5_k_swiglu_frames_rows8_spv, .name = "linear_q5_k_swiglu_frames_rows8" },
    .{ .code = &linear_q5_k_frames_rows1_spv, .name = "linear_q5_k_frames_rows1" },
    .{ .code = &linear_q5_k_frames_rows2_spv, .name = "linear_q5_k_frames_rows2" },
    .{ .code = &linear_q5_k_frames_rows3_spv, .name = "linear_q5_k_frames_rows3" },
    .{ .code = &linear_q5_k_frames_rows4_spv, .name = "linear_q5_k_frames_rows4" },
    .{ .code = &linear_q5_k_frames_rows5_spv, .name = "linear_q5_k_frames_rows5" },
    .{ .code = &linear_q5_k_frames_rows6_spv, .name = "linear_q5_k_frames_rows6" },
    .{ .code = &linear_q5_k_frames_rows7_spv, .name = "linear_q5_k_frames_rows7" },
    .{ .code = &linear_q5_k_frames_rows8_spv, .name = "linear_q5_k_frames_rows8" },
    .{ .code = &linear_q6_k_frames_rows1_spv, .name = "linear_q6_k_frames_rows1" },
    .{ .code = &linear_q6_k_frames_rows2_spv, .name = "linear_q6_k_frames_rows2" },
    .{ .code = &linear_q6_k_frames_rows3_spv, .name = "linear_q6_k_frames_rows3" },
    .{ .code = &linear_q6_k_frames_rows4_spv, .name = "linear_q6_k_frames_rows4" },
    .{ .code = &linear_q6_k_frames_rows5_spv, .name = "linear_q6_k_frames_rows5" },
    .{ .code = &linear_q6_k_frames_rows6_spv, .name = "linear_q6_k_frames_rows6" },
    .{ .code = &linear_q6_k_frames_rows7_spv, .name = "linear_q6_k_frames_rows7" },
    .{ .code = &linear_q6_k_frames_rows8_spv, .name = "linear_q6_k_frames_rows8" },
};

// -- tests ------------------------------------------------------------------

test "spv_names holds an entry for every SPIR-V blob of this file" {
    try spirv.checkNames(@This(), &spv_name_list);
}

test "no block unit blob reads a local at a run-time index in pass 1, a vec4 chunk blob does" {
    const spirv_local = @import("spirv_local.zig");
    const gpa = std.testing.allocator;
    const unit_blobs = [_][]align(@alignOf(u32)) const u8{
        &linear_q4_k_swiglu_frames_rows1_spv,
        &linear_q5_k_swiglu_frames_rows1_spv,
        &linear_q5_k_frames_rows1_spv,
    };
    for (unit_blobs) |blob| {
        const words = std.mem.bytesAsSlice(u32, blob);
        const none: spirv_local.LocalReads = .{ .reads = 0, .open = 0 };
        try std.testing.expectEqual(none, try spirv_local.localReads(gpa, words));
    }

    // The blob of 8 rows keeps `partial` for the store of pass 2, and its macros index it with
    // constants in pass 1.
    const chunk_unit_blobs = [_][]align(@alignOf(u32)) const u8{
        &linear_q4_k_swiglu_frames_rows8_spv,
        &linear_q5_k_swiglu_frames_rows8_spv,
        &linear_q5_k_frames_rows8_spv,
    };
    for (chunk_unit_blobs) |blob| {
        const words = std.mem.bytesAsSlice(u32, blob);
        try std.testing.expectEqual(0, (try spirv_local.localReads(gpa, words)).open);
    }

    // The chunk blobs keep the row and output loops of the span body, so the count sees them.
    const chunk = std.mem.bytesAsSlice(u32, &linear_q4_k_swiglu_frames_rows2_spv);
    try std.testing.expect((try spirv_local.localReads(gpa, chunk)).open > 0);
}

test "every blob of ordered_blobs marks each float add and multiply NoContraction" {
    const parsed = try spirv.checkOrdered(@This(), &ordered_blobs, &ordered_prefixes);
    try std.testing.expect(parsed >= ordered_blobs.len);
}
