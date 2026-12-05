//! Bit gate of the GPU Hadamard rotation.
//!
//! Oracle. The gate runs `hadamard_rotate` through `ops_vulkan.HadamardRotate`, and each row must
//! equal the CPU `hadamard.rotateInput` of that row with no regroup, bit for bit. The shader runs
//! the CPU operations in the CPU order, one f32 operation per value and pass, so bit equality is
//! reachable and the gate asks for it.
//!
//! Values. Vulkan lets a device flush a subnormal value to zero, so the claim covers zero and
//! normal values. Each input is a multiple of 2^-43. Every value of the transform is then a
//! multiple of 2^-48, so it is zero or normal.
//!
//! Zeros. Vulkan fixes the sign of a zero only under `SignedZeroInfNanPreserve`, which the kernel
//! does not declare. A zero of either sign matches a zero. One block of each case with more than
//! one block is all zero, where the CPU gives zeros of both signs.
//!
//! Cases. The widths are one block and the three sign widths of the 27B model, each with 1 row
//! and with 3 rows. The sign buffer holds the sign vector of every width end to end, so a case
//! reads its signs at an offset. The rows start past a prefix that 1024 does not divide, and a
//! suffix follows them: the dispatch must leave both as they are. Each case runs in place, with
//! one buffer as the source and the destination, and then from that source into the front of a
//! second buffer.
//!
//! Device. `vulkan_device.zig` opens the context, on the software device when the environment
//! asks for it, and it skips the test when Vulkan cannot start.

const std = @import("std");
const zigferencer = @import("zigferencer");
const hadamard = zigferencer.hadamard;
const vulkan_device = @import("vulkan_device.zig");
const kernels = zigferencer.ops_vulkan;

// -- fixtures ---------------------------------------------------------------

const block = kernels.HadamardRotate.block;

const widths = [_]u32{ 1024, 5120, 6144, 17408 };

/// The sign buffer holds one sign vector per width.
const signs_len = blk: {
    var len: u32 = 0;
    for (widths) |width| {
        len += width;
    }

    break :blk len;
};

const row_counts = [_]u32{ 1, 3 };

/// The values before row 0 and after the last row.
const prefix_len = 37;
const suffix_len = 64;

/// Fill `x` with zeros and with values `m * 2^p` of 24 bits across 30 binades.
fn fillValues(r: std.Random, x: []f32) void {
    for (x) |*v| {
        if (r.uintLessThan(u32, 16) == 0) {
            v.* = 0;
            continue;
        }

        const m: f32 = @floatFromInt(r.intRangeAtMost(i32, -(1 << 23), 1 << 23));
        v.* = std.math.ldexp(m, r.intRangeAtMost(i32, -43, -14));
    }
}

fn sameBits(want: f32, got: f32) bool {
    if (want == 0 and got == 0) return true;

    return @as(u32, @bitCast(want)) == @as(u32, @bitCast(got));
}

fn expectSameBits(what: []const u8, want: []const f32, got: []const f32) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        if (sameBits(w, g)) continue;

        std.debug.print(
            "{s}: index {d}: want 0x{x:0>8} ({e}), got 0x{x:0>8} ({e})\n",
            .{ what, i, @as(u32, @bitCast(w)), w, @as(u32, @bitCast(g)), g },
        );
        return error.GpuResultMismatchesCpu;
    }
}

/// Rotate `rows` rows of `width` values on the device and on the CPU, and compare the two.
fn checkCase(
    kernel: *const kernels.HadamardRotate,
    r: std.Random,
    signs_f32: []const f32,
    signs_i32: []const i32,
    sign_off: u32,
    width: u32,
    rows: u32,
) !void {
    const gpa = std.testing.allocator;
    const n: usize = @as(usize, rows) * width;
    const total = prefix_len + n + suffix_len;

    const src = try gpa.alloc(f32, total);
    defer gpa.free(src);

    const got = try gpa.alloc(f32, total);
    defer gpa.free(got);

    const want = try gpa.alloc(f32, n);
    defer gpa.free(want);

    fillValues(r, src);
    if (n > block) {
        @memset(src[prefix_len + n - block ..][0..block], 0);
    }

    const width_signs = signs_i32[sign_off..][0..width];
    for (0..rows) |row| {
        const at = row * width;
        const row_src = src[prefix_len + at ..][0..width];
        hadamard.rotateInput(row_src, want[at..][0..width], width_signs, block, null);
    }

    // In place: one buffer is the source and the destination.
    @memcpy(got, src);
    try kernels.hadamardRotateOneShot(kernel, null, got, signs_f32, .{
        .rows = rows,
        .width = width,
        .src_off = prefix_len,
        .dst_off = prefix_len,
        .sign_off = sign_off,
    });

    try expectSameBits("rotated rows in place", want, got[prefix_len..][0..n]);
    const bytes = std.mem.sliceAsBytes;
    const tail = prefix_len + n;
    try std.testing.expectEqualSlices(u8, bytes(src[0..prefix_len]), bytes(got[0..prefix_len]));
    try std.testing.expectEqualSlices(u8, bytes(src[tail..]), bytes(got[tail..]));

    // Into a second buffer: the rows land at its front, and the values past them stay.
    const dst = try gpa.alloc(f32, n + suffix_len);
    defer gpa.free(dst);

    fillValues(r, dst);
    @memcpy(got[0..suffix_len], dst[n..]);
    try kernels.hadamardRotateOneShot(kernel, src, dst, signs_f32, .{
        .rows = rows,
        .width = width,
        .src_off = prefix_len,
        .sign_off = sign_off,
    });

    try expectSameBits("rotated rows of a second buffer", want, dst[0..n]);
    try std.testing.expectEqualSlices(u8, bytes(got[0..suffix_len]), bytes(dst[n..]));
}

// -- tests ------------------------------------------------------------------

test "hadamard_rotate: each row equals the CPU rotation bit for bit" {
    var prng = std.Random.DefaultPrng.init(0x4AD4_0005);
    const r = prng.random();

    var signs_i32: [signs_len]i32 = undefined;
    var signs_f32: [signs_len]f32 = undefined;
    for (&signs_i32, &signs_f32) |*i, *f| {
        i.* = if (r.boolean()) 1 else -1;
        f.* = @floatFromInt(i.*);
    }

    var ctx = try vulkan_device.openContext(std.testing.allocator);
    defer ctx.deinit();

    var kernel = try kernels.HadamardRotate.init(&ctx);
    defer kernel.deinit();

    var sign_off: u32 = 0;
    for (widths) |width| {
        for (row_counts) |rows| {
            checkCase(&kernel, r, &signs_f32, &signs_i32, sign_off, width, rows) catch |err| {
                std.debug.print("case width={d} rows={d}\n", .{ width, rows });
                return err;
            };
        }

        sign_off += width;
    }
}
