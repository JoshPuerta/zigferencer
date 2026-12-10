//! The rate harness of `gpu-selftest`: it times one kernel over rotated weight copies, and it reads
//! the output back for a bit compare. It does not name a kernel family. The caller gives the byte
//! count that each run reads, the descriptor bindings of each copy, and the reference words.
//!
//! Comptime. `Rate.time` and `Rate.check` take the kernel and the arguments of its `recordInto`
//! as `anytype`, so a kernel with another signature stops the build. The Vulkan imports resolve
//! to `void` on a CPU build, so the pure helpers and their tests compile there.
//!
//! Rotation. A run on copy `i % copies.len` after the one on copy `i - 1` finds its weights out of
//! the last-level cache. The hot rate runs copy 0 alone and shows the cached rate.
//!
//! One run. Each run is one submit that stamps the kernel alone, and `submitOnce` waits before it
//! returns. So the host gap between runs does not count.
//!
//! Chain. `timeChain` stamps one submit of many dispatches and divides by their count. The device
//! then runs at the clock of a model step, which a lone dispatch does not reach. A chain with a
//! `recordBefore` method records that work into the submit before the first stamp, so the work
//! is not timed. `checkChain` runs the same chain once with no stamps, and it reads the output
//! back for the value check of the chain line.

const std = @import("std");
const build_options = @import("build_options");

const zigferencer = @import("zigferencer");

// These imports resolve to `void` on a CPU build, so the file still compiles there.
const vk = if (build_options.use_vulkan) @import("vulkan") else void;
const vulkan_ctx = if (build_options.use_vulkan) zigferencer.vulkan_ctx else void;
const kernels = if (build_options.use_vulkan) zigferencer.ops_vulkan else void;

// -- constants --------------------------------------------------------------

/// The most runs of one line.
pub const repeat_max: u32 = 64;

/// The most dispatches of one chain. A chain line binds one descriptor set for each dispatch.
pub const chain_max: u32 = 64;

/// The untimed runs before each line.
pub const warm_runs: u32 = 5;

/// The fill of the output before a compared run: a quiet NaN.
const output_clear_word: u32 = 0xFFFF_FFFF;

// -- types ------------------------------------------------------------------

/// The median, the fastest, and the slowest run of one line, in nanoseconds.
pub const Spread = struct {
    median_ns: f64,
    min_ns: f64,
    max_ns: f64,
};

/// The rates of one kernel in GB/s of the byte count that the caller gives.
pub const Rates = struct {
    median_ns: f64,
    median_gbps: f64,
    best_gbps: f64,
    hot_gbps: f64,
};

/// The count of the words that differ, and the index of the first one. `first` is 0 when none
/// differs.
pub const BitDiff = struct {
    count: u32,
    first: u32,
};

/// The output words of one run, and their difference from the reference. The words stay valid
/// until the next call that stages data.
pub const Checked = struct {
    words: []const u32,
    diff: BitDiff,
};

pub const Rate = struct {
    ctx: *const vulkan_ctx.Context,
    profile: kernels.GpuProfile,
    /// The upload of an input and the readback of an output.
    staging: kernels.HostBuffer,

    pub fn init(ctx: *const vulkan_ctx.Context) !Rate {
        var staging: kernels.HostBuffer = .{ .ctx = ctx };
        errdefer staging.deinit();
        try staging.ensure(@sizeOf(f32));

        var profile = try kernels.GpuProfile.init(ctx, .off, .off);
        errdefer profile.deinit();
        try profile.reserve(.submit);
        profile.setLevel(.submit);
        return .{ .ctx = ctx, .profile = profile, .staging = staging };
    }

    pub fn deinit(self: *Rate) void {
        // A failed wait can leave the submit pending, and it can still use these objects.
        if (!kernels.drainStaging(self.ctx)) return;

        self.profile.deinit();
        self.staging.deinit();
    }

    /// Copy `words` into `dst` on the device.
    pub fn upload(self: *Rate, dst: *const kernels.DeviceBuffer, words: []const u32) !void {
        const bytes = @as(u64, words.len) * @sizeOf(u32);
        try self.staging.ensure(bytes);
        @memcpy(self.staging.sliceTyped(u32, @intCast(words.len)), words);
        const recorder: Upload = .{ .rate = self, .buffer = dst.buffer, .bytes = bytes };
        try kernels.submitOnce(self.ctx, .copy, recorder);
    }

    /// Time `kernel` over `copies`: `repeat` runs that step through the copies, and `repeat` runs
    /// on copy 0 alone. Each copy lists the descriptor bindings that `set` takes for it. `bytes`
    /// is what one run reads.
    pub fn time(
        self: *Rate,
        kernel: anytype,
        args: anytype,
        set: vk.DescriptorSet,
        copies: []const []const vk.DescriptorBufferInfo,
        bytes: u64,
        repeat: u32,
    ) !Rates {
        std.debug.assert(copies.len >= 1);
        std.debug.assert(repeat >= 1 and repeat <= repeat_max);
        var samples: [repeat_max]f64 = undefined;
        for (0..warm_runs) |i| {
            _ = try self.timedRun(kernel, args, set, copies[i % copies.len]);
        }

        for (samples[0..repeat], 0..) |*s, i| {
            s.* = try self.timedRun(kernel, args, set, copies[i % copies.len]);
        }
        const rotated = spreadOf(samples[0..repeat]);

        for (samples[0..repeat]) |*s| {
            s.* = try self.timedRun(kernel, args, set, copies[0]);
        }
        const hot = spreadOf(samples[0..repeat]);

        return .{
            .median_ns = rotated.median_ns,
            .median_gbps = gbPerS(bytes, rotated.median_ns),
            .best_gbps = gbPerS(bytes, rotated.min_ns),
            .hot_gbps = gbPerS(bytes, hot.median_ns),
        };
    }

    /// Time `chain.recordChain(cb)`, which records `dispatches` dispatches into one submit between
    /// the two stamps. Returns the spread of the time of one dispatch: a run over `dispatches`.
    /// A chain keeps the device busy as a model step does, so a lone dispatch can run slower.
    pub fn timeChain(self: *Rate, chain: anytype, dispatches: u32, repeat: u32) !Spread {
        std.debug.assert(dispatches >= 1);
        std.debug.assert(dispatches <= chain_max);
        std.debug.assert(repeat >= 1 and repeat <= repeat_max);
        const run: ChainRun(@TypeOf(chain)) = .{ .rate = self, .chain = chain };
        for (0..warm_runs) |_| {
            try kernels.submitOnce(self.ctx, .dispatch, run);
            _ = try self.profile.collect() orelse return error.TimestampMissing;
        }

        var samples: [repeat_max]f64 = undefined;
        for (samples[0..repeat]) |*s| {
            try kernels.submitOnce(self.ctx, .dispatch, run);
            const readout = try self.profile.collect() orelse return error.TimestampMissing;
            const ticks: f64 = @floatFromInt(readout.gpu_end - readout.gpu_start);
            s.* = ticks * readout.period_ns / @as(f64, @floatFromInt(dispatches));
        }

        return spreadOf(samples[0..repeat]);
    }

    /// One run of `chain` with no stamps, and the first `count` words of `out` after it. The
    /// output holds NaN words before the run, so a chain that skips a word cannot pass a compare.
    /// The words stay valid until the next call that stages data.
    pub fn checkChain(
        self: *Rate,
        chain: anytype,
        out: *const kernels.DeviceBuffer,
        count: usize,
    ) ![]const u32 {
        const bytes = @as(u64, count) * @sizeOf(u32);
        std.debug.assert(count >= 1);
        std.debug.assert(bytes <= out.capacity);
        try self.staging.ensure(bytes);
        const run: ChainCheck(@TypeOf(chain)) = .{
            .rate = self,
            .chain = chain,
            .out = out.buffer,
            .bytes = bytes,
        };
        try kernels.submitOnce(self.ctx, .dispatch, run);
        return self.staging.sliceTyped(u32, @intCast(count));
    }

    /// One more run of `kernel` on `infos`, and its `out` words compared with `want`. The output
    /// holds NaN words before the run, so a word that the kernel skips cannot keep an old value.
    pub fn check(
        self: *Rate,
        kernel: anytype,
        args: anytype,
        set: vk.DescriptorSet,
        infos: []const vk.DescriptorBufferInfo,
        out: *const kernels.DeviceBuffer,
        want: []const u32,
    ) !Checked {
        const bytes = @as(u64, want.len) * @sizeOf(u32);
        try self.staging.ensure(bytes);
        kernels.updateStorageBindings(self.ctx, set, infos);
        const Record = Recorder(@TypeOf(kernel.*), @TypeOf(args));
        const recorder: Record = .{
            .rate = self,
            .kernel = kernel,
            .set = set,
            .args = args,
            .out = .{ .buffer = out.buffer, .bytes = bytes },
        };
        try kernels.submitOnce(self.ctx, .dispatch, recorder);
        const words = self.staging.sliceTyped(u32, @intCast(want.len));
        return .{ .words = words, .diff = bitDiff(want, words) };
    }

    /// The first `count` words of `buffer`, with no run before the copy. A check of a kernel that
    /// writes a buffer in place reads it here, because `check` fills its output before the run.
    /// The words stay valid until the next call that stages data.
    pub fn read(self: *Rate, buffer: *const kernels.DeviceBuffer, count: usize) ![]const u32 {
        const bytes = @as(u64, count) * @sizeOf(u32);
        std.debug.assert(bytes <= buffer.capacity);
        try self.staging.ensure(bytes);
        const recorder: ReadBack = .{ .rate = self, .buffer = buffer.buffer, .bytes = bytes };
        try kernels.submitOnce(self.ctx, .copy, recorder);
        return self.staging.sliceTyped(u32, @intCast(count));
    }

    fn timedRun(
        self: *Rate,
        kernel: anytype,
        args: anytype,
        set: vk.DescriptorSet,
        infos: []const vk.DescriptorBufferInfo,
    ) !f64 {
        kernels.updateStorageBindings(self.ctx, set, infos);
        const Record = Recorder(@TypeOf(kernel.*), @TypeOf(args));
        const recorder: Record = .{
            .rate = self,
            .kernel = kernel,
            .set = set,
            .args = args,
            .out = null,
        };
        try kernels.submitOnce(self.ctx, .dispatch, recorder);
        const readout = try self.profile.collect() orelse return error.TimestampMissing;
        const ticks: f64 = @floatFromInt(readout.gpu_end - readout.gpu_start);
        return ticks * readout.period_ns;
    }
};

/// Copies the first `bytes` of the staging buffer to `buffer`.
const Upload = struct {
    rate: *Rate,
    buffer: vk.Buffer,
    bytes: u64,

    pub fn record(self: Upload, cb: vk.CommandBuffer) kernels.Recorded {
        const vkd = self.rate.ctx.vkd;
        const region = [_]vk.BufferCopy{.{ .src_offset = 0, .dst_offset = 0, .size = self.bytes }};
        vkd.cmdCopyBuffer(cb, self.rate.staging.buffer, self.buffer, &region);
        memoryBarrier(self.rate.ctx, cb, .{ .transfer_bit = true }, .{ .all_commands_bit = true });
        return .{ .copies = 1, .bytes = self.bytes };
    }
};

/// Copies the first `bytes` of `buffer` to the staging buffer, after the writes of the submits
/// before it.
const ReadBack = struct {
    rate: *Rate,
    buffer: vk.Buffer,
    bytes: u64,

    pub fn record(self: ReadBack, cb: vk.CommandBuffer) kernels.Recorded {
        const ctx = self.rate.ctx;
        memoryBarrier(ctx, cb, .{ .all_commands_bit = true }, .{ .transfer_bit = true });
        const region = [_]vk.BufferCopy{.{ .src_offset = 0, .dst_offset = 0, .size = self.bytes }};
        ctx.vkd.cmdCopyBuffer(cb, self.buffer, self.rate.staging.buffer, &region);
        memoryBarrier(ctx, cb, .{ .transfer_bit = true }, .{ .host_bit = true });
        return .{ .copies = 1, .bytes = self.bytes };
    }
};

/// Records one run of a chain between the two stamps.
fn ChainRun(comptime Chain: type) type {
    return struct {
        rate: *Rate,
        chain: Chain,

        pub fn record(self: @This(), cb: vk.CommandBuffer) kernels.Recorded {
            if (@hasDecl(Chain, "recordBefore")) {
                self.chain.recordBefore(cb);
            }

            self.rate.profile.begin(cb);
            self.chain.recordChain(cb);
            self.rate.profile.end(cb);
            return .{};
        }
    };
}

/// Records one run of a chain with no stamps: the fill of the output, the chain, and the copy of
/// the output to the staging buffer.
fn ChainCheck(comptime Chain: type) type {
    return struct {
        rate: *Rate,
        chain: Chain,
        out: vk.Buffer,
        bytes: u64,

        pub fn record(self: @This(), cb: vk.CommandBuffer) kernels.Recorded {
            const r = self.rate;
            const compute: vk.PipelineStageFlags = .{ .compute_shader_bit = true };
            const transfer: vk.PipelineStageFlags = .{ .transfer_bit = true };
            if (@hasDecl(Chain, "recordBefore")) {
                self.chain.recordBefore(cb);
            }

            r.ctx.vkd.cmdFillBuffer(cb, self.out, 0, self.bytes, output_clear_word);
            memoryBarrier(r.ctx, cb, transfer, compute);
            self.chain.recordChain(cb);
            memoryBarrier(r.ctx, cb, compute, transfer);
            const copy: vk.BufferCopy = .{ .src_offset = 0, .dst_offset = 0, .size = self.bytes };
            r.ctx.vkd.cmdCopyBuffer(cb, self.out, r.staging.buffer, &.{copy});
            memoryBarrier(r.ctx, cb, transfer, .{ .host_bit = true });
            return .{ .copies = 1, .bytes = self.bytes };
        }
    };
}

/// Records one run of the kernel between the two stamps. A run with `out` also fills the output
/// first, and copies it to the staging buffer after. A run that never collects the stamps leaves
/// them unread.
fn Recorder(comptime Kernel: type, comptime Args: type) type {
    return struct {
        const Self = @This();

        rate: *Rate,
        kernel: *Kernel,
        set: vk.DescriptorSet,
        args: Args,
        out: ?struct { buffer: vk.Buffer, bytes: u64 },

        pub fn record(self: Self, cb: vk.CommandBuffer) kernels.Recorded {
            const r = self.rate;
            const vkd = r.ctx.vkd;
            const compute: vk.PipelineStageFlags = .{ .compute_shader_bit = true };
            const transfer: vk.PipelineStageFlags = .{ .transfer_bit = true };
            if (self.out) |o| {
                vkd.cmdFillBuffer(cb, o.buffer, 0, o.bytes, output_clear_word);
                memoryBarrier(r.ctx, cb, transfer, compute);
            }

            r.profile.begin(cb);
            @call(.auto, Kernel.recordInto, .{ self.kernel, cb, self.set } ++ self.args);
            r.profile.end(cb);

            const o = self.out orelse return .{};
            memoryBarrier(r.ctx, cb, compute, transfer);
            const region = [_]vk.BufferCopy{.{ .src_offset = 0, .dst_offset = 0, .size = o.bytes }};
            vkd.cmdCopyBuffer(cb, o.buffer, r.staging.buffer, &region);
            memoryBarrier(r.ctx, cb, transfer, .{ .host_bit = true });
            return .{ .copies = 1, .bytes = o.bytes };
        }
    };
}

// -- api --------------------------------------------------------------------

/// The median of `samples`, which this sorts in place.
pub fn median(samples: []f64) f64 {
    std.debug.assert(samples.len >= 1);

    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const mid = samples.len / 2;
    if (samples.len % 2 == 1) return samples[mid];
    return (samples[mid - 1] + samples[mid]) / 2.0;
}

/// The median, the fastest, and the slowest of `samples`. The median sorts the samples in place.
pub fn spreadOf(samples: []f64) Spread {
    std.debug.assert(samples.len >= 1);
    var min_ns = samples[0];
    var max_ns = samples[0];
    for (samples) |s| {
        min_ns = @min(min_ns, s);
        max_ns = @max(max_ns, s);
    }

    return .{ .median_ns = median(samples), .min_ns = min_ns, .max_ns = max_ns };
}

/// Bytes over nanoseconds, as GB/s.
pub fn gbPerS(bytes: u64, ns: f64) f64 {
    std.debug.assert(ns > 0);
    return @as(f64, @floatFromInt(bytes)) / ns;
}

/// The words of `got` whose bits differ from `want`, and the first of them.
pub fn bitDiff(want: []const u32, got: []const u32) BitDiff {
    std.debug.assert(want.len == got.len);
    var diff: BitDiff = .{ .count = 0, .first = 0 };
    for (want, got, 0..) |a, b, i| {
        if (a == b) continue;

        if (diff.count == 0) {
            diff.first = @intCast(i);
        }
        diff.count += 1;
    }

    return diff;
}

/// The barrier between two dispatches of a chain: the barrier of the fused runner between two
/// kernels of a step.
pub fn barrierShader(ctx: *const vulkan_ctx.Context, cb: vk.CommandBuffer) void {
    const barriers = [_]vk.MemoryBarrier{.{
        .src_access_mask = .{ .shader_write_bit = true },
        .dst_access_mask = .{ .shader_read_bit = true, .shader_write_bit = true },
    }};
    const compute: vk.PipelineStageFlags = .{ .compute_shader_bit = true };
    ctx.vkd.cmdPipelineBarrier(cb, compute, compute, .{}, &barriers, null, null);
}

// -- helpers ----------------------------------------------------------------

fn memoryBarrier(
    ctx: *const vulkan_ctx.Context,
    cb: vk.CommandBuffer,
    src: vk.PipelineStageFlags,
    dst: vk.PipelineStageFlags,
) void {
    const barriers = [_]vk.MemoryBarrier{.{
        .src_access_mask = .{ .memory_write_bit = true },
        .dst_access_mask = .{ .memory_read_bit = true, .memory_write_bit = true },
    }};
    ctx.vkd.cmdPipelineBarrier(cb, src, dst, .{}, &barriers, null, null);
}

// -- tests ------------------------------------------------------------------

test "median: the middle sample, or the mean of the two middle samples" {
    var odd = [_]f64{ 5, 1, 3 };
    var even = [_]f64{ 4, 1, 3, 2 };
    try std.testing.expectEqual(@as(f64, 3), median(&odd));
    try std.testing.expectEqual(@as(f64, 2.5), median(&even));
}

test "bitDiff: the count and the first index of the differing words" {
    const want = [_]u32{ 1, 2, 3, 4 };
    try std.testing.expectEqual(@as(u32, 0), bitDiff(&want, &want).count);
    const got = [_]u32{ 1, 9, 3, 8 };
    const diff = bitDiff(&want, &got);
    try std.testing.expectEqual(@as(u32, 2), diff.count);
    try std.testing.expectEqual(@as(u32, 1), diff.first);
}

test "spreadOf and gbPerS: the median, the fastest and slowest runs, and the rate" {
    var samples = [_]f64{ 30, 10, 20 };
    const spread = spreadOf(&samples);
    try std.testing.expectEqual(@as(f64, 20), spread.median_ns);
    try std.testing.expectEqual(@as(f64, 10), spread.min_ns);
    try std.testing.expectEqual(@as(f64, 30), spread.max_ns);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), gbPerS(2000, 1000), 1e-12);
}

test "output_clear_word: a quiet NaN, so a skipped output cannot pass a compare" {
    try std.testing.expect(std.math.isNan(@as(f32, @bitCast(output_clear_word))));
}
