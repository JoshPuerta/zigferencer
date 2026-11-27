//! The memory roof of the device: what it copies and what it reads per second.
//!
//! Lines. `copy` times one `vkCmdCopyBuffer` from one device buffer to another. `read` times
//! `memory_roof_read.comp`, a read of a whole buffer with one word per lane per step.
//!
//! One run. The staging buffer records the work between the two stamps of a `GpuProfile` at the
//! `submit` level, and `submitOnce` waits before it returns. So each run times one submit alone,
//! and the host gap between runs does not count.
//!
//! Buffers. `init` allocates the source and the target of the copy at the run size, and
//! `releaseCopyBuffers` frees them for the weights of a later run.

const std = @import("std");
const vk = @import("vulkan");
const gpu_profile = @import("../gpu_profile.zig");
const vulkan_ctx = @import("../vulkan_ctx.zig");
const spirv = @import("spirv.zig");
const pipeline = @import("pipeline.zig");
const memory = @import("memory.zig");
const pipeline_stats = @import("pipeline_stats.zig");
const submit = @import("submit.zig");

const Pipeline = pipeline.Pipeline;
const DeviceBuffer = memory.DeviceBuffer;
const HostBuffer = memory.HostBuffer;

// -- constants --------------------------------------------------------------

/// The largest copy and read of one run.
pub const bytes_max: u64 = 1 << 30;

/// The read kernel stores its sum only when the sum equals this word. The source holds zeros.
pub const read_magic: u32 = 0xFFFF_FFFF;

const read_bindings = 2;
const sink_words = 2;
const sink_bytes: u64 = sink_words * @sizeOf(u32);

// -- types ------------------------------------------------------------------

/// What one read run gives back.
pub const ReadResult = struct {
    ns: f64,
    /// The `gl_SubgroupSize` of the read pipeline.
    subgroup: u32,
};

pub const MemoryRoof = struct {
    /// Stable for the lifetime of the probe.
    ctx: *const vulkan_ctx.Context,
    read: Pipeline,
    read_pool: vk.DescriptorPool,
    read_set: vk.DescriptorSet,
    src: DeviceBuffer,
    dst: DeviceBuffer,
    sink: HostBuffer,
    profile: gpu_profile.GpuProfile,
    /// The bytes of the copy and the read buffers, 0 after `releaseCopyBuffers`.
    bytes: u64,

    /// Build the read pipeline, and allocate the copy buffers at `bytes`. The source holds zeros.
    /// `internal` keeps the internal representations of the read pipeline, which only a dump
    /// needs.
    pub fn init(ctx: *const vulkan_ctx.Context, bytes: u64, internal: bool) !MemoryRoof {
        std.debug.assert(bytes >= 4);
        std.debug.assert(bytes <= bytes_max);
        std.debug.assert(bytes % 4 == 0);

        const read = try Pipeline.initFlags(
            ctx,
            &spirv.memory_roof_read_spv,
            read_bindings,
            2 * @sizeOf(u32),
            pipeline_stats.captureFlags(ctx, internal),
        );
        errdefer read.deinit(ctx);

        const read_pool = try pipeline.createSingleSetPool(ctx, read_bindings);
        errdefer ctx.vkd.destroyDescriptorPool(ctx.device, read_pool, null);

        const read_set = try pipeline.allocateOneSet(ctx, read_pool, read.set_layout);

        var src: DeviceBuffer = .{ .ctx = ctx };
        errdefer src.deinit();
        try src.ensure(bytes);

        var dst: DeviceBuffer = .{ .ctx = ctx };
        errdefer dst.deinit();
        try dst.ensure(bytes);

        var sink: HostBuffer = .{ .ctx = ctx };
        errdefer sink.deinit();
        try sink.ensure(sink_bytes);

        var profile = try gpu_profile.GpuProfile.init(ctx, .off, .off);
        errdefer profile.deinit();
        try profile.reserve(.submit);
        profile.setLevel(.submit);

        const infos = [read_bindings]vk.DescriptorBufferInfo{
            .{ .buffer = src.buffer, .offset = 0, .range = bytes },
            .{ .buffer = sink.buffer, .offset = 0, .range = sink_bytes },
        };
        pipeline.updateStorageBindings(ctx, read_set, &infos);

        var self: MemoryRoof = .{
            .ctx = ctx,
            .read = read,
            .read_pool = read_pool,
            .read_set = read_set,
            .src = src,
            .dst = dst,
            .sink = sink,
            .profile = profile,
            .bytes = bytes,
        };
        try self.submitRun(.{ .fill = .{ .buffer = src.buffer, .bytes = bytes, .word = 0 } });
        return self;
    }

    pub fn deinit(self: *MemoryRoof) void {
        // A failed wait can leave the submit pending, and it can still use these objects.
        if (!submit.drainStaging(self.ctx)) return;

        self.profile.deinit();
        self.sink.deinit();
        self.releaseCopyBuffers();
        self.ctx.vkd.destroyDescriptorPool(self.ctx.device, self.read_pool, null);
        self.read.deinit(self.ctx);
    }

    /// Free the copy and the read buffers, so the weights of a later run can take their memory.
    pub fn releaseCopyBuffers(self: *MemoryRoof) void {
        self.dst.deinit();
        self.src.deinit();
        self.bytes = 0;
    }

    /// The device nanoseconds of one copy of all the buffer bytes.
    pub fn copy(self: *MemoryRoof) !f64 {
        std.debug.assert(self.bytes > 0);
        return self.timedRun(.{ .copy = self.bytes });
    }

    /// The device nanoseconds of one read of all the buffer bytes by `groups` waves.
    pub fn readAll(self: *MemoryRoof, groups: u32) !ReadResult {
        std.debug.assert(self.bytes > 0);
        std.debug.assert(groups >= 1);
        std.debug.assert(groups <= self.ctx.max_workgroup_count[0]);

        const sink = self.sink.sliceTyped(u32, sink_words);
        @memset(sink, 0);
        const ns = try self.timedRun(.{ .read = groups });
        std.debug.assert(sink[0] == 0);
        return .{ .ns = ns, .subgroup = sink[1] };
    }

    fn timedRun(self: *MemoryRoof, work: Work) !f64 {
        try self.submitRun(work);
        const readout = try self.profile.collect() orelse return error.TimestampMissing;
        const ticks: f64 = @floatFromInt(readout.gpu_end - readout.gpu_start);
        return ticks * readout.period_ns;
    }

    fn submitRun(self: *MemoryRoof, work: Work) !void {
        const label: submit.SubmitLabel = switch (work) {
            .fill => .fill,
            .copy => .copy,
            .read => .dispatch,
        };
        try submit.submitOnce(self.ctx, label, Recorder{ .roof = self, .work = work });
    }
};

/// One kind of work of a submit. Only `copy` and `read` record the two stamps.
const Work = union(enum) {
    fill: struct { buffer: vk.Buffer, bytes: u64, word: u32 },
    copy: u64,
    read: u32,
};

/// Records one `Work` into the staging buffer.
const Recorder = struct {
    roof: *MemoryRoof,
    work: Work,

    pub fn record(self: Recorder, cb: vk.CommandBuffer) submit.Recorded {
        const r = self.roof;
        const vkd = r.ctx.vkd;
        switch (self.work) {
            .fill => |f| {
                vkd.cmdFillBuffer(cb, f.buffer, 0, f.bytes, f.word);
                memoryBarrier(r.ctx, cb, .{ .transfer_bit = true }, .{ .all_commands_bit = true });
                return .{};
            },
            .copy => |bytes| {
                const region = [_]vk.BufferCopy{
                    .{ .src_offset = 0, .dst_offset = 0, .size = bytes },
                };
                r.profile.begin(cb);
                vkd.cmdCopyBuffer(cb, r.src.buffer, r.dst.buffer, &region);
                r.profile.end(cb);
                return .{ .copies = 1, .bytes = bytes };
            },
            .read => |groups| {
                const push = [2]u32{ @intCast(r.bytes / @sizeOf(u32)), read_magic };
                bindAndPush(r, cb, r.read, r.read_set, &push);
                r.profile.begin(cb);
                vkd.cmdDispatch(cb, groups, 1, 1);
                r.profile.end(cb);
                memoryBarrier(r.ctx, cb, .{ .compute_shader_bit = true }, .{ .host_bit = true });
                return .{};
            },
        }
    }
};

// -- helpers ----------------------------------------------------------------

fn bindAndPush(
    r: *MemoryRoof,
    cb: vk.CommandBuffer,
    pipe: Pipeline,
    set: vk.DescriptorSet,
    push: *const [2]u32,
) void {
    const vkd = r.ctx.vkd;
    vkd.cmdBindPipeline(cb, .compute, pipe.handle);
    const sets = [_]vk.DescriptorSet{set};
    vkd.cmdBindDescriptorSets(cb, .compute, pipe.pipeline_layout, 0, &sets, null);
    const stage: vk.ShaderStageFlags = .{ .compute_bit = true };
    vkd.cmdPushConstants(cb, pipe.pipeline_layout, stage, 0, @sizeOf([2]u32), @ptrCast(push));
}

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

test "read_magic: a zero source never stores, and the read words fit the push constant" {
    try std.testing.expect(read_magic != 0);
    try std.testing.expect(bytes_max / @sizeOf(u32) <= std.math.maxInt(u32));
}
