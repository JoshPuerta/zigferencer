//! The SPIR-V blobs of the gated residual kernels, the engram gate, and the Qwen4 GDN step.
//! `build.zig` compiles each row of `shaders/table_gated.zig`, and this file embeds each blob in
//! the form that "SPIR-V embeds" of `spirv.zig` states. The two tests of `spirv.zig` run over the
//! blobs of this file.

const std = @import("std");
const spirv = @import("spirv.zig");

const SpvName = spirv.SpvName;

// -- constants --------------------------------------------------------------

/// The blobs of this file whose bits depend on the order of their float sums, as `ordered_blobs`
/// of `spirv.zig`.
const ordered_blobs = [_][]const u8{};

/// The families of one blob per row count under the same rule, as `ordered_prefixes` of
/// `spirv.zig`. Each prefix must match at least one blob.
const ordered_prefixes = [_][]const u8{};

/// The name of each blob of this file. `spirv.spv_names` holds them in a trace build.
pub const spv_name_list = [_]SpvName{};

// -- tests ------------------------------------------------------------------

test "spv_names holds an entry for every SPIR-V blob of this file" {
    try spirv.checkNames(@This(), &spv_name_list);
}

test "every blob of ordered_blobs marks each float add and multiply NoContraction" {
    const parsed = try spirv.checkOrdered(@This(), &ordered_blobs, &ordered_prefixes);
    try std.testing.expect(parsed >= ordered_blobs.len);
}
