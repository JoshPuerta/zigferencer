//! Role. The Hadamard rotation of a card: the read of the `prism.hadamard.*` keys. A file with
//! these keys folds a rotation into some matrices. Each key gets a check here, because a wrong
//! sign or block changes every output and nothing downstream detects it. The loader marks each
//! folded tensor with the rotation of its input.

const std = @import("std");
const metadata = @import("../metadata.zig");
const card_gdn = @import("gdn.zig");

const Arch = metadata.Arch;
const Error = metadata.Error;
const GdnParams = card_gdn.GdnParams;
const MetadataReader = metadata.MetadataReader;
const embed_tensor = metadata.embed_tensor;
const findMetadata = metadata.findMetadata;
const head_tensor = metadata.head_tensor;
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The prefix of the metadata keys of the Hadamard rotation.
pub const hadamard_prefix = "prism.hadamard.";

/// The most sign vectors of one file. A folded matrix reads one of a few input widths.
const hadamard_sign_widths_max = 8;

/// The matrices of a family whose input the file can rotate, as the `<kind>` of
/// `blk.<layer>.<kind>.weight`. `output.weight` is foldable in every family.
const llama_foldable = [_][]const u8{
    "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
};
const qwen35_foldable = llama_foldable ++ [_][]const u8{ "attn_qkv", "attn_gate", "ssm_out" };

// -- types ------------------------------------------------------------------

/// The Hadamard rotation of a file with folded matrices. The slices borrow from the parse.
pub const HadamardRotation = struct {
    /// The order of one diagonal block of H, a power of two.
    block: u32,
    /// The input width of each sign vector, in file order. Each is a multiple of `block`.
    sign_widths: []const i32,
    /// The sign vectors back to back, in `sign_widths` order. Each value is +1 or -1.
    sign_values: []const i32,
    /// The folded matrices, by tensor name.
    weight_names: []const []const u8,
    /// The head order of the `ssm_out` input. Null: the file keeps the tiled order.
    head_regroup: ?HeadRegroup,

    /// The sign vector of the input width `width`, or null when the file holds none.
    pub fn signs(self: HadamardRotation, width: usize) ?[]const i32 {
        const offset = self.signOffset(width) orelse return null;
        return self.sign_values[offset..][0..width];
    }

    /// The index in `sign_values` of the first sign of the input width `width`, or null when the
    /// file holds no sign vector of that width.
    pub fn signOffset(self: HadamardRotation, width: usize) ?usize {
        assert(self.sign_widths.len <= hadamard_sign_widths_max);

        var offset: usize = 0;
        for (self.sign_widths) |w| {
            const len: usize = @intCast(w);
            if (len == width) return offset;

            offset += len;
        }

        return null;
    }

    /// The widest input of a rotated matrix, the row width of the rotation scratch.
    pub fn maxWidth(self: HadamardRotation) u32 {
        assert(self.sign_widths.len >= 1);

        var widest: u32 = 0;
        for (self.sign_widths) |w| {
            widest = @max(widest, @as(u32, @intCast(w)));
        }

        return widest;
    }
};

/// The head order of a GDN value vector that a folded `ssm_out` reads: `repeat` heads of each of
/// the `key_heads` key heads, side by side.
pub const HeadRegroup = struct {
    head_dim: u32,
    key_heads: u32,
    repeat: u32,

    pub fn width(self: HeadRegroup) u64 {
        return @as(u64, self.head_dim) * self.key_heads * self.repeat;
    }
};

// -- api --------------------------------------------------------------------

/// The Hadamard rotation of the file, or null when it holds no version key. Each key gets a check
/// here, because a wrong sign or block changes every output and nothing downstream detects it.
pub fn read(meta: MetadataReader, arch: Arch, gdn: ?GdnParams) Error!?HadamardRotation {
    const version_key = hadamard_prefix ++ "version";
    if (findMetadata(meta.parsed, version_key) == null) return null;

    // The Inkling-2 runner applies no rotation, so a folded matrix gives wrong outputs.
    if (arch == .inkling2_loop) {
        meta.fail("the key {s} names a rotation, and Inkling-2 reads no folded matrix", .{
            version_key,
        });
        return error.BadKeyValue;
    }
    // No Qwen4 op applies a rotation either.
    if (arch == .qwen4exp) {
        meta.fail("the key {s} names a rotation, and Qwen4 reads no folded matrix", .{
            version_key,
        });
        return error.BadKeyValue;
    }

    const version = try meta.int(version_key);
    if (version != 1) {
        meta.fail("the key {s} holds {d}, and the engine reads version 1 only", .{
            version_key, version,
        });
        return error.BadKeyValue;
    }

    // Version 1 keeps an lm_head of its own.
    const tied_key = hadamard_prefix ++ "tied_output";
    if (try meta.boolOr(tied_key, false)) {
        meta.fail("the key {s} is true, and version 1 holds no tied output", .{tied_key});
        return error.BadKeyValue;
    }

    const block_key = hadamard_prefix ++ "block_size";
    const block = try meta.int(block_key);
    if (block == 0 or !std.math.isPowerOfTwo(block)) {
        meta.fail("the key {s} holds {d}, which is not a power of two", .{ block_key, block });
        return error.BadKeyValue;
    }

    try meta.expectString(hadamard_prefix ++ "transform", "normalized-sylvester-walsh-hadamard");
    try meta.expectString(hadamard_prefix ++ "axis", "input-last-dimension");
    try meta.expectString(hadamard_prefix ++ "sign_mode", "explicit");

    const widths = try meta.ints(hadamard_prefix ++ "sign_widths");
    const values = try meta.ints(hadamard_prefix ++ "sign_values");
    try checkSigns(meta, block, widths, values);

    const names = try readFoldedNames(meta, arch);
    const inverse_key = hadamard_prefix ++ "inverse_weight_names";
    const inverse = try meta.strings(inverse_key);
    if (inverse.len != 1 or !std.mem.eql(u8, inverse[0], embed_tensor)) {
        meta.fail("the key {s} holds {d} names, and the engine reads [" ++ embed_tensor ++
            "] only", .{ inverse_key, inverse.len });
        return error.BadKeyValue;
    }

    const grouped = try meta.boolOr(hadamard_prefix ++ "gdn_v_grouped", false);
    return .{
        .block = block,
        .sign_widths = widths,
        .sign_values = values,
        .weight_names = names,
        .head_regroup = if (grouped) try headRegroup(meta, gdn) else null,
    };
}

// -- helpers ----------------------------------------------------------------

/// Refuse a sign table whose widths do not split the values into whole blocks, or whose values
/// are not +1 or -1.
fn checkSigns(
    meta: MetadataReader,
    block: u32,
    widths: []const i32,
    values: []const i32,
) Error!void {
    assert(std.math.isPowerOfTwo(block));

    const widths_key = hadamard_prefix ++ "sign_widths";
    if (widths.len == 0 or widths.len > hadamard_sign_widths_max) {
        meta.fail("the key {s} holds {d} widths, and the engine reads 1 to {d}", .{
            widths_key, widths.len, hadamard_sign_widths_max,
        });
        return error.BadKeyValue;
    }

    var total: u64 = 0;
    for (widths, 0..) |w, i| {
        const duplicate = std.mem.indexOfScalar(i32, widths[0..i], w) != null;
        if (w <= 0 or @as(u32, @intCast(w)) % block != 0 or duplicate) {
            meta.fail("the key {s} holds the width {d}, which is not a new multiple of {d}", .{
                widths_key, w, block,
            });
            return error.BadKeyValue;
        }

        total += @intCast(w);
    }

    const values_key = hadamard_prefix ++ "sign_values";
    if (total != values.len) {
        meta.fail("the key {s} holds {d} values, and the widths sum to {d}", .{
            values_key, values.len, total,
        });
        return error.BadKeyValue;
    }

    for (values) |v| {
        if (v == 1 or v == -1) continue;

        meta.fail("the key {s} holds {d}, which is not +1 or -1", .{ values_key, v });
        return error.BadKeyValue;
    }
}

/// The list of folded matrices. The format folds only the foldable matrices of the family.
fn readFoldedNames(meta: MetadataReader, arch: Arch) Error![]const []const u8 {
    const names_key = hadamard_prefix ++ "weight_names";
    const names = try meta.strings(names_key);
    if (names.len == 0) {
        meta.fail("the key {s} is empty", .{names_key});
        return error.BadKeyValue;
    }

    for (names) |name| {
        if (foldable(arch, name)) continue;

        meta.fail("the key {s} names {s}, which is not a foldable matrix of {t}", .{
            names_key, name, arch,
        });
        return error.BadKeyValue;
    }

    return names;
}

/// The regroup of a GDN value vector into the grouped head order of a folded `ssm_out`.
fn headRegroup(meta: MetadataReader, gdn: ?GdnParams) Error!HeadRegroup {
    const key = hadamard_prefix ++ "gdn_v_grouped";
    const g = gdn orelse {
        meta.fail("the key {s} is true, and the architecture has no GDN layer", .{key});
        return error.BadKeyValue;
    };
    if (g.group_count == 0 or g.time_step_rank % g.group_count != 0) {
        meta.fail("the key {s} is true, and {d} value heads do not split over {d} key heads", .{
            key, g.time_step_rank, g.group_count,
        });
        return error.BadKeyValue;
    }

    return .{
        .head_dim = g.state_size,
        .key_heads = g.group_count,
        .repeat = g.time_step_rank / g.group_count,
    };
}

/// Whether `name` is `output.weight` or `blk.<layer>.<kind>.weight` with a foldable kind of `arch`.
fn foldable(arch: Arch, name: []const u8) bool {
    if (std.mem.eql(u8, name, head_tensor)) return true;

    const prefix = "blk.";
    const suffix = ".weight";
    if (!std.mem.startsWith(u8, name, prefix)) return false;
    if (!std.mem.endsWith(u8, name, suffix)) return false;

    const rest = name[prefix.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    if (dot == 0) return false;
    for (rest[0..dot]) |c| {
        if (!std.ascii.isDigit(c)) return false;
    }

    if (rest.len < dot + 1 + suffix.len) return false;
    const kind = rest[dot + 1 .. rest.len - suffix.len];
    const kinds: []const []const u8 = switch (arch) {
        .llama => &llama_foldable,
        .qwen35 => &qwen35_foldable,
        .inkling2_loop, .qwen4exp => &.{},
    };
    for (kinds) |k| {
        if (std.mem.eql(u8, k, kind)) return true;
    }

    return false;
}
