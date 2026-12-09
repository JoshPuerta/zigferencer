//! The SPIR-V blobs of the q8 input form. Only `-Dmatmul-input=q8` builds them, and `spirv.zig`
//! imports this file only in such a build, so the default build embeds none of them.

const std = @import("std");

const SpvName = @import("spirv.zig").SpvName;

// -- constants --------------------------------------------------------------

/// The q8 blobs whose bits depend on the order of their float sums, as `ordered_blobs` of
/// `spirv.zig`. The epilogue and the integer dot add in a fixed order, so every q8 blob is here.
pub const ordered_blobs = [_][]const u8{
    "inkling_mix_q8",
    "inkling_control_q8",
    "linear_iq2_xxs_q8_rows1",
    "linear_iq2_xxs_q8_rows2",
    "linear_iq2_xxs_q8_rows3",
    "linear_iq2_xxs_q8_rows4",
    "linear_iq2_xxs_q8_rows5",
    "linear_iq2_xxs_q8_rows6",
    "linear_iq2_xxs_q8_rows7",
    "linear_iq2_xxs_q8_rows8",
    "linear_iq2_xxs_q8_situ_rows1",
    "linear_iq2_xxs_q8_situ_rows2",
    "linear_iq2_xxs_q8_situ_rows3",
    "linear_iq2_xxs_q8_situ_rows4",
    "linear_iq2_xxs_q8_situ_rows5",
    "linear_iq2_xxs_q8_situ_rows6",
    "linear_iq2_xxs_q8_situ_rows7",
    "linear_iq2_xxs_q8_situ_rows8",
};

// One blob per shader, in the form that "SPIR-V embeds" of `spirv.zig` states.
pub const inkling_mix_q8_spv: [
    @embedFile(
        "inkling_mix_q8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("inkling_mix_q8.spv").*;

pub const inkling_control_q8_spv: [
    @embedFile(
        "inkling_control_q8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("inkling_control_q8.spv").*;

pub const linear_iq2_xxs_q8_rows1_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_rows1.spv").*;

pub const linear_iq2_xxs_q8_rows2_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_rows2.spv").*;

pub const linear_iq2_xxs_q8_rows3_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_rows3.spv").*;

pub const linear_iq2_xxs_q8_rows4_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_rows4.spv").*;

pub const linear_iq2_xxs_q8_rows5_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_rows5.spv").*;

pub const linear_iq2_xxs_q8_rows6_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_rows6.spv").*;

pub const linear_iq2_xxs_q8_rows7_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_rows7.spv").*;

pub const linear_iq2_xxs_q8_rows8_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_rows8.spv").*;

pub const linear_iq2_xxs_q8_situ_rows1_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_situ_rows1.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_situ_rows1.spv").*;

pub const linear_iq2_xxs_q8_situ_rows2_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_situ_rows2.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_situ_rows2.spv").*;

pub const linear_iq2_xxs_q8_situ_rows3_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_situ_rows3.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_situ_rows3.spv").*;

pub const linear_iq2_xxs_q8_situ_rows4_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_situ_rows4.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_situ_rows4.spv").*;

pub const linear_iq2_xxs_q8_situ_rows5_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_situ_rows5.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_situ_rows5.spv").*;

pub const linear_iq2_xxs_q8_situ_rows6_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_situ_rows6.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_situ_rows6.spv").*;

pub const linear_iq2_xxs_q8_situ_rows7_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_situ_rows7.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_situ_rows7.spv").*;

pub const linear_iq2_xxs_q8_situ_rows8_spv: [
    @embedFile(
        "linear_iq2_xxs_q8_situ_rows8.spv",
    ).len
]u8 align(@alignOf(u32)) = @embedFile("linear_iq2_xxs_q8_situ_rows8.spv").*;

/// The name of each blob of this file. `spirv.spv_names` holds them in a trace build.
pub const spv_name_list = [_]SpvName{
    .{ .code = &inkling_mix_q8_spv, .name = "inkling_mix_q8" },
    .{ .code = &inkling_control_q8_spv, .name = "inkling_control_q8" },
    .{ .code = &linear_iq2_xxs_q8_rows1_spv, .name = "linear_iq2_xxs_q8_rows1" },
    .{ .code = &linear_iq2_xxs_q8_rows2_spv, .name = "linear_iq2_xxs_q8_rows2" },
    .{ .code = &linear_iq2_xxs_q8_rows3_spv, .name = "linear_iq2_xxs_q8_rows3" },
    .{ .code = &linear_iq2_xxs_q8_rows4_spv, .name = "linear_iq2_xxs_q8_rows4" },
    .{ .code = &linear_iq2_xxs_q8_rows5_spv, .name = "linear_iq2_xxs_q8_rows5" },
    .{ .code = &linear_iq2_xxs_q8_rows6_spv, .name = "linear_iq2_xxs_q8_rows6" },
    .{ .code = &linear_iq2_xxs_q8_rows7_spv, .name = "linear_iq2_xxs_q8_rows7" },
    .{ .code = &linear_iq2_xxs_q8_rows8_spv, .name = "linear_iq2_xxs_q8_rows8" },
    .{ .code = &linear_iq2_xxs_q8_situ_rows1_spv, .name = "linear_iq2_xxs_q8_situ_rows1" },
    .{ .code = &linear_iq2_xxs_q8_situ_rows2_spv, .name = "linear_iq2_xxs_q8_situ_rows2" },
    .{ .code = &linear_iq2_xxs_q8_situ_rows3_spv, .name = "linear_iq2_xxs_q8_situ_rows3" },
    .{ .code = &linear_iq2_xxs_q8_situ_rows4_spv, .name = "linear_iq2_xxs_q8_situ_rows4" },
    .{ .code = &linear_iq2_xxs_q8_situ_rows5_spv, .name = "linear_iq2_xxs_q8_situ_rows5" },
    .{ .code = &linear_iq2_xxs_q8_situ_rows6_spv, .name = "linear_iq2_xxs_q8_situ_rows6" },
    .{ .code = &linear_iq2_xxs_q8_situ_rows7_spv, .name = "linear_iq2_xxs_q8_situ_rows7" },
    .{ .code = &linear_iq2_xxs_q8_situ_rows8_spv, .name = "linear_iq2_xxs_q8_situ_rows8" },
};
