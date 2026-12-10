//! Bit gate of the grouped head order of the GPU GDN kernels.
//!
//! Oracle. A folded `ssm_out` with a head regroup reads the GDN output in the grouped order. The
//! grouped kernels compute what the tiled kernels compute and write each value head at another
//! place. So on one device the grouped output must equal `hadamard.regroupHeads` of the tiled
//! output bit for bit, and the state and the conv ring must not differ at all. The tiled kernels
//! have their own gates against the CPU reference.
//!
//! Cases. One decode step and one prefill chunk at 3 and at 2 value heads per key head. The chunk
//! passes one sub-chunk of the scan, so the scan and the norm both carry a head across workgroups.
//!
//! Device. `vulkan_device.zig` opens the context, on the software device when the environment
//! asks for it, and it skips the test when Vulkan cannot start.

const std = @import("std");
const zigferencer = @import("zigferencer");
const vulkan_device = @import("vulkan_device.zig");
const hadamard = zigferencer.hadamard;
const kernels = zigferencer.ops_vulkan;
const limits = zigferencer.limits;

// -- fixtures ---------------------------------------------------------------

const head_dim = limits.gdn_head_dim;
const conv_kernel = 4;
const eps: f32 = 1e-6;

const Shape = struct {
    key_heads: u32,
    repeat: u32,
    tokens: u32,

    fn valueHeads(self: Shape) u32 {
        return self.key_heads * self.repeat;
    }
};

/// The inputs of one case, and the state and the conv ring before the step.
const Inputs = struct {
    qkv: []f32,
    z: []f32,
    alpha: []f32,
    beta: []f32,
    conv_w: []f32,
    ssm_a: []f32,
    dt_bias: []f32,
    ssm_norm: []f32,
    state: []f32,
    conv_state: []f32,

    fn init(arena: std.mem.Allocator, r: std.Random, shape: Shape) !Inputs {
        const t: usize = shape.tokens;
        const n_v: usize = shape.valueHeads();
        const key_dim: usize = shape.key_heads * head_dim;
        const value_dim = n_v * head_dim;
        const conv_dim = 2 * key_dim + value_dim;
        const self: Inputs = .{
            .qkv = try arena.alloc(f32, t * conv_dim),
            .z = try arena.alloc(f32, t * value_dim),
            .alpha = try arena.alloc(f32, t * n_v),
            .beta = try arena.alloc(f32, t * n_v),
            .conv_w = try arena.alloc(f32, conv_kernel * conv_dim),
            .ssm_a = try arena.alloc(f32, n_v),
            .dt_bias = try arena.alloc(f32, n_v),
            .ssm_norm = try arena.alloc(f32, head_dim),
            .state = try arena.alloc(f32, n_v * head_dim * head_dim),
            .conv_state = try arena.alloc(f32, (conv_kernel - 1) * conv_dim),
        };
        const signed = [_][]f32{
            self.qkv,   self.z,       self.alpha,    self.beta,
            self.state, self.dt_bias, self.ssm_norm, self.conv_state,
        };
        for (signed) |values| {
            for (values) |*v| {
                v.* = r.float(f32) * 2 - 1;
            }
        }

        // A small tap keeps the conv output near its input, and a negative rate makes a decay.
        for (self.conv_w) |*v| {
            v.* = (r.float(f32) * 2 - 1) * 0.25;
        }

        for (self.ssm_a) |*v| {
            v.* = -(r.float(f32) + 0.5);
        }

        return self;
    }
};

/// What one kernel run writes.
const Outputs = struct {
    state: []f32,
    conv_state: []f32,
    o_out: []f32,

    fn init(arena: std.mem.Allocator, in: *const Inputs) !Outputs {
        return .{
            .state = try arena.dupe(f32, in.state),
            .conv_state = try arena.dupe(f32, in.conv_state),
            .o_out = try arena.alloc(f32, in.z.len),
        };
    }
};

fn runDecode(
    ctx: *const zigferencer.vulkan_ctx.Context,
    order: kernels.GdnHeadOrder,
    shape: Shape,
    in: *const Inputs,
    out: *Outputs,
) !void {
    var kernel = try kernels.GdnDecode.initBlob(ctx, .split_silu, order, .memory);
    defer kernel.deinit();

    try kernel.run(
        shape.key_heads,
        shape.valueHeads(),
        head_dim,
        conv_kernel,
        in.qkv,
        in.z,
        in.alpha,
        in.beta,
        in.conv_w,
        in.ssm_a,
        in.dt_bias,
        in.ssm_norm,
        eps,
        out.state,
        out.conv_state,
        out.o_out,
    );
}

fn runChunk(
    ctx: *const zigferencer.vulkan_ctx.Context,
    order: kernels.GdnHeadOrder,
    shape: Shape,
    in: *const Inputs,
    out: *Outputs,
) !void {
    var kernel = try kernels.GdnChunkParallel.initWith(ctx, order);
    defer kernel.deinit();

    try kernel.runChunkParallel(
        shape.tokens,
        shape.key_heads,
        shape.valueHeads(),
        head_dim,
        conv_kernel,
        in.qkv,
        in.z,
        in.alpha,
        in.beta,
        in.conv_w,
        in.ssm_a,
        in.dt_bias,
        in.ssm_norm,
        eps,
        out.state,
        out.conv_state,
        out.o_out,
    );
}

fn expectSameBytes(want: []const f32, got: []const f32) !void {
    const bytes = std.mem.sliceAsBytes;
    try std.testing.expectEqualSlices(u8, bytes(want), bytes(got));
}

/// Run `run` in both head orders on one input, and compare the grouped run with the regroup of
/// the tiled run.
fn checkCase(
    ctx: *const zigferencer.vulkan_ctx.Context,
    shape: Shape,
    seed: u64,
    comptime run: anytype,
) !void {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();

    const arena = arena_state.allocator();
    var prng = std.Random.DefaultPrng.init(seed);
    const in = try Inputs.init(arena, prng.random(), shape);
    var tiled = try Outputs.init(arena, &in);
    var grouped = try Outputs.init(arena, &in);
    try run(ctx, .tiled, shape, &in, &tiled);
    try run(ctx, .grouped, shape, &in, &grouped);

    const regroup: hadamard.HeadRegroup = .{
        .head_dim = head_dim,
        .key_heads = shape.key_heads,
        .repeat = shape.repeat,
    };
    const width = regroup.width();
    const want = try arena.alloc(f32, tiled.o_out.len);
    var at: usize = 0;
    while (at < want.len) : (at += width) {
        hadamard.regroupHeads(tiled.o_out[at..][0..width], want[at..][0..width], regroup);
    }

    // The regroup moves whole heads, so a kernel that ignores the order fails here.
    try std.testing.expect(!std.mem.eql(f32, tiled.o_out, want));
    try expectSameBytes(want, grouped.o_out);
    try expectSameBytes(tiled.state, grouped.state);
    try expectSameBytes(tiled.conv_state, grouped.conv_state);
}

// -- tests ------------------------------------------------------------------

test "gdn_decode: the grouped output is the regroup of the tiled output" {
    var ctx = try vulkan_device.openContext(std.testing.allocator);
    defer ctx.deinit();

    try checkCase(&ctx, .{ .key_heads = 4, .repeat = 3, .tokens = 1 }, 0x6D4E_0001, runDecode);
    try checkCase(&ctx, .{ .key_heads = 4, .repeat = 2, .tokens = 1 }, 0x6D4E_0002, runDecode);
}

test "gdn_chunk_scan and gdn_chunk_norm: the grouped output is the regroup of the tiled output" {
    var ctx = try vulkan_device.openContext(std.testing.allocator);
    defer ctx.deinit();

    const tokens = limits.gdn_scan_sub + 3;
    try checkCase(&ctx, .{ .key_heads = 4, .repeat = 3, .tokens = tokens }, 0x6D4E_0003, runChunk);
    try checkCase(&ctx, .{ .key_heads = 4, .repeat = 2, .tokens = tokens }, 0x6D4E_0004, runChunk);
}
