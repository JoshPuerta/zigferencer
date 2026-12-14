//! Role. The metadata reader of a model card. `MetadataReader` reads one typed key of a parsed
//! GGUF file and logs each refusal with the file name. `loader.zig` and each file of `card/` read
//! the file through it.
//!
//! Shared values. `Arch` names the architectures that the engine reads. `CardDims` holds the card
//! values that a card check reads, so no card file imports `loader.zig`. The tensor names are
//! format names that the loader and the card files both read.

const std = @import("std");
const limits = @import("../../core/limits.zig");
const parser = @import("parser.zig");

const log = std.log.scoped(.gguf);
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The tensor that holds the llama3 RoPE frequency factors.
pub const rope_freqs_tensor = "rope_freqs.weight";

/// The token embedding table. A model without `head_tensor` reads it as its lm_head too.
pub const embed_tensor = "token_embd.weight";

/// The lm_head of a model that does not tie it to the embedding table.
pub const head_tensor = "output.weight";

/// The norm before the lm_head.
pub const output_norm_tensor = "output_norm.weight";

// -- types ------------------------------------------------------------------

/// The refusals of a metadata read and of a card check. The loader error set holds all three.
pub const Error = error{ MissingKey, WrongKeyType, BadKeyValue };

/// Architectures the engine understands. The `general.architecture` string is the metadata key
/// prefix.
pub const Arch = enum { llama, qwen35, inkling2_loop, qwen4exp };

/// One dimension of the model card, named by its key after the arch prefix.
pub const Dim = struct { key: []const u8, value: u32 };

/// The shared card values that a card check reads. The loader copies each field from the
/// `ModelCard` field of the same name and type.
pub const CardDims = struct {
    arch: Arch,
    n_layers: u32,
    nextn_layers: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    embedding_length: u32,
    vocab_size: u32,
    rope_dim_count: u32,
};

/// The metadata reads of one card. Each refusal logs one line with the file name, and the key or
/// the value that it refuses.
pub const MetadataReader = struct {
    parsed: parser.Parsed,
    file: []const u8,
    level: std.log.Level,

    pub fn fail(self: MetadataReader, comptime format: []const u8, args: anytype) void {
        switch (self.level) {
            inline else => |level| refuse(level, "{s}: " ++ format, .{self.file} ++ args),
        }
    }

    pub fn value(self: MetadataReader, key: []const u8) Error!*const parser.Value {
        return findMetadata(self.parsed, key) orelse {
            self.fail("the key {s} is missing", .{key});
            return error.MissingKey;
        };
    }

    pub fn wrongType(self: MetadataReader, key: []const u8, v: *const parser.Value) Error {
        self.fail("the key {s} holds a value of type {t}", .{ key, v.* });
        return error.WrongKeyType;
    }

    pub fn string(self: MetadataReader, key: []const u8) Error![]const u8 {
        const v = try self.value(key);
        return switch (v.*) {
            .string => |s| s,
            else => self.wrongType(key, v),
        };
    }

    pub fn strings(self: MetadataReader, key: []const u8) Error![]const []const u8 {
        const v = try self.value(key);
        return switch (v.*) {
            .array => |a| switch (a) {
                .strings => |s| s,
                else => self.wrongType(key, v),
            },
            else => self.wrongType(key, v),
        };
    }

    pub fn ints(self: MetadataReader, key: []const u8) Error![]const i32 {
        const v = try self.value(key);
        return switch (v.*) {
            .array => |a| switch (a) {
                .i32s => |s| s,
                else => self.wrongType(key, v),
            },
            else => self.wrongType(key, v),
        };
    }

    /// The values of a key that holds an array of 64-bit unsigned integers.
    pub fn u64s(self: MetadataReader, key: []const u8) Error![]const u64 {
        const v = try self.value(key);
        return switch (v.*) {
            .array => |a| switch (a) {
                .u64s => |s| s,
                else => self.wrongType(key, v),
            },
            else => self.wrongType(key, v),
        };
    }

    /// The values of a key that holds an array of bools.
    pub fn bools(self: MetadataReader, key: []const u8) Error![]const bool {
        const v = try self.value(key);
        return switch (v.*) {
            .array => |a| switch (a) {
                .bools => |s| s,
                else => self.wrongType(key, v),
            },
            else => self.wrongType(key, v),
        };
    }

    /// A count that the file holds as one value, or as an array of one value per layer. The
    /// runners size every layer alike, so an array of unequal values fails with its key.
    pub fn uniformInt(self: MetadataReader, key: []const u8, n_layers: u32) Error!u32 {
        const v = try self.value(key);
        const arr = switch (v.*) {
            .array => |a| a,
            else => return self.int(key),
        };

        return switch (arr) {
            inline .u32s, .i32s => |s| self.uniformOf(key, s, n_layers),
            else => self.wrongType(key, v),
        };
    }

    /// The value of an optional key. Only an absent key takes `default`. A bad value fails.
    pub fn uniformIntOr(
        self: MetadataReader,
        key: []const u8,
        n_layers: u32,
        default: u32,
    ) Error!u32 {
        if (findMetadata(self.parsed, key) == null) return default;
        return self.uniformInt(key, n_layers);
    }

    /// The one value of the per-layer array `s` of `key`. The array holds one value for each of
    /// the `n_layers` layers, and every value fits a `u32`.
    pub fn uniformOf(self: MetadataReader, key: []const u8, s: anytype, n_layers: u32) Error!u32 {
        if (s.len != n_layers) {
            self.fail("the key {s} holds {d} values, and the file holds {d} layers", .{
                key, s.len, n_layers,
            });
            return error.BadKeyValue;
        }
        if (s.len == 0) {
            self.fail("the key {s} is an array that holds no values", .{key});
            return error.BadKeyValue;
        }

        assert(s.len >= 1);
        for (s) |x| {
            if (x == s[0]) continue;

            self.fail("the key {s} holds {d} and {d}, and the engine reads one value for " ++
                "every layer", .{ key, s[0], x });
            return error.BadKeyValue;
        }

        return std.math.cast(u32, s[0]) orelse {
            self.fail("the key {s} holds {d}, which is not a 32-bit count", .{ key, s[0] });
            return error.BadKeyValue;
        };
    }

    /// The value of an optional key. Only an absent key takes `default`. A wrong type fails.
    pub fn boolOr(self: MetadataReader, key: []const u8, default: bool) Error!bool {
        const v = findMetadata(self.parsed, key) orelse return default;
        return switch (v.*) {
            .bool_val => |b| b,
            else => self.wrongType(key, v),
        };
    }

    /// Refuse a string key that holds another value than `want`.
    pub fn expectString(self: MetadataReader, key: []const u8, want: []const u8) Error!void {
        const got = try self.string(key);
        if (std.mem.eql(u8, got, want)) return;

        self.fail("the key {s} holds {s}, and the engine reads {s} only", .{ key, got, want });
        return error.BadKeyValue;
    }

    /// A value that does not fit a `u32` is a bad value, not a narrowing cast.
    pub fn int(self: MetadataReader, key: []const u8) Error!u32 {
        const v = try self.value(key);
        const wide: i128 = switch (v.*) {
            .u8_val => |u| u,
            .u16_val => |u| u,
            .i8_val => |i| i,
            .i16_val => |i| i,
            .u32_val => |u| u,
            .u64_val => |u| u,
            .i32_val => |i| i,
            .i64_val => |i| i,
            else => return self.wrongType(key, v),
        };

        return std.math.cast(u32, wide) orelse {
            self.fail("the key {s} holds {d}, which is not a 32-bit count", .{ key, wide });
            return error.BadKeyValue;
        };
    }

    /// The value of an optional key. Only an absent key takes `default`. A bad value fails.
    pub fn intOr(self: MetadataReader, key: []const u8, default: u32) Error!u32 {
        if (findMetadata(self.parsed, key) == null) return default;
        return self.int(key);
    }

    pub fn float(self: MetadataReader, key: []const u8) Error!f32 {
        const v = try self.value(key);
        return switch (v.*) {
            .f32_val => |x| x,
            .f64_val => |x| @floatCast(x),
            else => self.wrongType(key, v),
        };
    }

    /// The value of an optional key. Only an absent key takes `default`. A wrong type fails.
    pub fn floatOr(self: MetadataReader, key: []const u8, default: f32) Error!f32 {
        if (findMetadata(self.parsed, key) == null) return default;
        return self.float(key);
    }
};

// -- api --------------------------------------------------------------------

pub fn findMetadata(p: parser.Parsed, key: []const u8) ?*const parser.Value {
    for (p.metadata) |*pair| {
        if (std.mem.eql(u8, pair.key, key)) return &pair.value;
    }

    return null;
}

/// Build a prefixed metadata key such as `<arch>.block_count` into `buf`. The key always fits.
pub fn pk(buf: []u8, prefix: []const u8, suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ prefix, suffix }) catch unreachable;
}

/// Log one refusal at `level`.
pub fn refuse(comptime level: std.log.Level, comptime format: []const u8, args: anytype) void {
    switch (level) {
        .err => log.err(format, args),
        .warn => log.warn(format, args),
        .info => log.info(format, args),
        .debug => log.debug(format, args),
    }
}

/// The product of two card values, or a refusal when it passes 32 bits.
pub fn cardProduct(
    file: []const u8,
    comptime refusal_level: std.log.Level,
    comptime what: []const u8,
    factors: [2]u32,
) Error!u32 {
    return std.math.mul(u32, factors[0], factors[1]) catch {
        refuse(
            refusal_level,
            "{s}: the card product " ++ what ++ " of {d} and {d} passes 32 bits",
            .{ file, factors[0], factors[1] },
        );
        return error.BadKeyValue;
    };
}

/// The bytes of each layer at or under `layer_max` and their sum at or under `total_max`, or a
/// refusal. `what` names the bytes in the refusal line.
pub fn checkLayerBytes(
    file: []const u8,
    comptime refusal_level: std.log.Level,
    comptime what: []const u8,
    layer_bytes: []const u64,
    layer_max: u64,
    total_max: u64,
) Error!void {
    assert(layer_bytes.len <= limits.max_layers);
    assert(layer_max <= total_max);
    assert(layer_max <= std.math.maxInt(u64) / @as(u64, limits.max_layers));

    // Each term is at or under `layer_max` when it joins, so the sum fits 64 bits.
    var sum: u64 = 0;
    for (layer_bytes, 0..) |bytes, layer| {
        if (bytes > layer_max) {
            refuse(
                refusal_level,
                "{s}: layer {d} holds {d} bytes of " ++ what ++ ", past the limit of {d} bytes " ++
                    "a layer",
                .{ file, layer, bytes, layer_max },
            );
            return error.BadKeyValue;
        }
        sum += bytes;
    }
    if (sum > total_max) {
        refuse(
            refusal_level,
            "{s}: the layers hold {d} bytes of " ++ what ++ " in all, past the limit of {d} bytes",
            .{ file, sum, total_max },
        );
        return error.BadKeyValue;
    }
}

// -- tests ------------------------------------------------------------------

test "MetadataReader.floatOr: an absent key takes the default, and a wrong type refuses" {
    const key = "llama.rope.freq_base";
    const readerOf = struct {
        fn of(metadata: []const parser.MetadataPair) MetadataReader {
            const parsed: parser.Parsed = .{
                .header = undefined,
                .metadata = metadata,
                .tensors = &.{},
                .data_offset = 0,
                .alignment = 1,
            };
            return .{ .parsed = parsed, .file = "case.gguf", .level = .debug };
        }
    }.of;
    const absent = readerOf(&.{});
    const value = readerOf(&.{.{ .key = key, .value = .{ .f32_val = 2.5 } }});
    const wrong = readerOf(&.{.{ .key = key, .value = .{ .string = "2.5" } }});
    try std.testing.expectEqual(7.0, try absent.floatOr(key, 7.0));
    try std.testing.expectEqual(2.5, try value.floatOr(key, 7.0));
    try std.testing.expectError(error.WrongKeyType, wrong.floatOr(key, 7.0));
}

test "uniformInt: a per-layer array of one 32-bit value gives that value" {
    const big: u32 = @as(u32, std.math.maxInt(i32)) + 1;
    const pairs = [_]parser.MetadataPair{
        .{ .key = "big", .value = .{ .array = .{ .u32s = &.{ big, big } } } },
        .{ .key = "negative", .value = .{ .array = .{ .i32s = &.{ -1, -1 } } } },
        .{ .key = "scalar", .value = .{ .u32_val = 7 } },
    };
    const meta: MetadataReader = .{
        .parsed = .{
            .header = undefined,
            .metadata = &pairs,
            .tensors = &.{},
            .data_offset = 0,
            .alignment = 1,
        },
        .file = "case.gguf",
        .level = .debug,
    };
    try std.testing.expectEqual(big, try meta.uniformInt("big", 2));
    try std.testing.expectError(error.BadKeyValue, meta.uniformInt("negative", 2));
    try std.testing.expectEqual(@as(u32, 7), try meta.uniformInt("scalar", 2));
    try std.testing.expectEqual(@as(u32, 7), try meta.uniformIntOr("missing", 2, 7));
}
