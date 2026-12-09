//! The frame store of a GPU runner: the bytes of the expert frames of every MoE layer, in device
//! memory and in host-visible memory, and the record of the exchanges of a step.
//!
//! Datapath. `core/expert_frames.zig` is the control unit: it holds the frame table of each layer
//! and every decision. This file holds the bytes and no decision. It keeps no copy of a table. It
//! reads the table of the caller at each entry, so a dropped recording leaves nothing to undo here.
//!
//! Layout. A layer gives a list of part strides: the bytes of one expert in one binding of its
//! kernel. Each (layer, part, tier) is one view of `count * stride` bytes, with `count` the device
//! frames or the host frames of the plan. Index i of a tier sits at `i * stride` of its view, so a
//! frame part never leaves its view. Frame f is index f of the device tier when f is below the
//! device frames, and index `f - dev` of the host tier otherwise (`expert_frames.tierIndex`).
//!
//! Spare frames. A size class is one distinct frame size. Each class has `spare_frames` spare
//! frames in device memory. Spare frame i holds the parts of one frame back to back, part p at
//! `i * frame_bytes + spare_offset(p)`. No kernel binds a spare frame.
//!
//! Frame table. One device buffer holds the table of every layer at `layer * table_stride`. Word
//! 0 of a layer holds the device frames, and word `1 + e` holds the frame of expert e. So the
//! device table of a layer is the table of the control unit word for word.
//!
//! Prologue. `recordPlan` records the exchanges of one layer: the three copy calls of each part
//! with a barrier after each call, then the table words with `cmdUpdateBuffer`, then a barrier.
//! Between the first copy and the table write a frame holds the bytes of another expert, so one
//! entry records all of them, and the runner calls it before the first dispatch of the step. The
//! table words travel inside the command buffer. So a recording of the next step leaves the table
//! of the running step alone.
//!
//! Budget. `init` takes the frame counts of a `FramePlan`, which come from byte budgets. It
//! allocates the bytes of the plan and nothing more. A failed allocation is an error with one
//! line, never a retry with a smaller count, because a failed allocation of host-visible memory
//! can remove the device.
//!
//! Boot fill. `fillAt` writes one file range into a part of a frame, at an offset inside the
//! part, so two ranges of the file can fill one part. The fills of a (part, expert) must come in
//! ascending order with no gap and no overlap, so a part is complete when the next free byte
//! equals its stride. Then its fills cover it exactly once. `finishFill` checks that each part
//! of each expert is complete.
//!
//! Allocation. Every device byte, every host frame, and every scratch array comes from `init`.
//! `finishFill` frees the boot stage. `scrub` is a test entry and allocates its own stage.

const std = @import("std");
const builtin = @import("builtin");
const vk = @import("vulkan");

const expert_frames = @import("../../core/expert_frames.zig");
const limits = @import("../../core/limits.zig");
const kernels = @import("../../ops_vulkan/kernels.zig");
const vulkan_ctx = @import("../../ops_vulkan/vulkan_ctx.zig");

const Allocator = std.mem.Allocator;
const ExpertFrames = expert_frames.ExpertFrames;
const FrameCopy = expert_frames.FrameCopy;
const FrameCopies = expert_frames.FrameCopies;
const FrameLayout = expert_frames.FrameLayout;
const View = vk.DescriptorBufferInfo;
const assert = std.debug.assert;

const log = std.log.scoped(.runner);

// -- constants --------------------------------------------------------------

/// The most parts of one frame: the weight bindings of the expert kernels of one layer.
pub const parts_max: u32 = 16;

/// The copies of one flush of the boot stage.
const fill_copies_max: u32 = 256;

/// The default size of the boot stage.
pub const stage_bytes_default: u64 = 64 << 20;

/// The test runner fails a test that logs an error, and a refusal test expects these lines.
const refusal_level: std.log.Level = if (builtin.is_test) .debug else .err;

const device_short_fmt = "expert frames: the device frames need {d} bytes, and the device frame " ++
    "budget holds {d}. Raise the device frame budget";
const host_short_fmt = "expert frames: the host frames need {d} bytes of host-visible memory, " ++
    "and the host frame budget holds {d}. Raise the host frame budget or the device frame budget";

// -- types ------------------------------------------------------------------

/// The shape of a store. The counts come from `planFrames`, never from a probe by allocation.
pub const Config = struct {
    experts: u32,
    plan: expert_frames.FramePlan,
    /// The spare frames of each size class: the `spare_frames` of the budget input, and the
    /// most pairs of one plan.
    spare_frames: u32,
    /// The part strides of each layer in bytes, in the binding order of its kernels.
    layers: []const []const u64,
    /// The bytes of the boot stage. `init` raises it to the largest part stride.
    stage_bytes: u64 = stage_bytes_default,
};

/// The two views of one part. A tier with no frame gives the view of the other tier, because a
/// kernel binds both and reads only the tier that the table names.
pub const PartViews = struct { device: View, host: View };

/// What `scrub` found: the table words and the frame parts that differ from the control unit.
pub const Scrub = struct {
    table_words_bad: u32 = 0,
    frame_parts_bad: u32 = 0,

    pub fn clean(self: Scrub) bool {
        return self.table_words_bad == 0 and self.frame_parts_bad == 0;
    }
};

pub const PlanError = error{ DeviceFramesShort, HostFramesShort };

/// The refusals of a fill range: it starts before or after the next free byte of its part, or it
/// passes the end of the part.
pub const FillError = error{ FillOverlap, FillGap, FillPastPart };

pub const InitError = error{
    FrameViewPastRange,
    FrameViewPastAllocation,
} || Allocator.Error || kernels.VramArena.AllocError || kernels.HostArena.AllocError;

const Part = struct {
    layout: FrameLayout,
    /// The strides of the parts before this one: its offset inside a spare frame.
    spare_offset: u64,
    /// Null: the plan holds no device frame.
    device: ?View = null,
    /// Null: the plan holds no host frame.
    host: ?View = null,
    /// The mapped bytes of `host`.
    host_bytes: []u8 = &.{},
};

const Layer = struct {
    first_part: u32,
    parts: u32,
    frame_bytes: u64,
    class: u32,
};

const Class = struct {
    frame_bytes: u64,
    /// Null: the store holds no spare frame.
    spare: ?View = null,
};

/// A byte range of one buffer.
const Range = struct { buffer: vk.Buffer, offset: u64 };

/// The frames of every MoE layer of one runner.
pub const FrameStore = struct {
    ctx: *const vulkan_ctx.Context,
    gpa: Allocator,
    experts: u32,
    dev: u32,
    host: u32,
    spare_frames: u32,
    layers: []Layer,
    /// The parts of every layer, layer-major.
    parts: []Part,
    /// The size classes: the first entries of an array of one entry per layer.
    classes: []Class,
    device: kernels.VramArena,
    host_arena: kernels.HostArena,
    table: kernels.DeviceBuffer,
    table_stride: u64,
    /// The scratch of `recordPlan`: the three copy lists, the regions of one copy call, and the
    /// table words of one layer.
    copy_bufs: [3][]FrameCopy,
    regions: []vk.BufferCopy,
    words: []u32,
    /// The boot stage and its pending copies. `finishFill` frees the stage.
    stage: kernels.HostBuffer,
    stage_used: u64 = 0,
    pending: []kernels.Copy,
    pending_len: u32 = 0,
    /// The next free byte of each (part, expert): the bytes that the fills wrote from offset 0.
    filled: []u64,
    booted: bool = false,

    /// Allocate the frames of `config.plan`. Refuses a view past a device limit before the first
    /// allocation.
    pub fn init(
        gpa: Allocator,
        ctx: *const vulkan_ctx.Context,
        config: Config,
    ) InitError!FrameStore {
        assertConfig(config);
        try checkViews(ctx, config);

        const plan = config.plan;
        const n_layers = config.layers.len;
        var n_parts: usize = 0;
        for (config.layers) |strides| {
            n_parts += strides.len;
        }

        const layers = try gpa.alloc(Layer, n_layers);
        errdefer gpa.free(layers);
        const parts = try gpa.alloc(Part, n_parts);
        errdefer gpa.free(parts);
        const classes_buf = try gpa.alloc(Class, n_layers);
        errdefer gpa.free(classes_buf);
        const n_classes = shapeLayers(config, layers, parts, classes_buf);
        const classes = classes_buf[0..n_classes];

        var copy_bufs: [3][]FrameCopy = @splat(&.{});
        errdefer for (copy_bufs) |buf| gpa.free(buf);
        for (&copy_bufs) |*buf| {
            buf.* = try gpa.alloc(FrameCopy, config.spare_frames);
        }

        const regions = try gpa.alloc(vk.BufferCopy, config.spare_frames);
        errdefer gpa.free(regions);
        const words = try gpa.alloc(u32, 1 + config.experts);
        errdefer gpa.free(words);
        const pending = try gpa.alloc(kernels.Copy, fill_copies_max);
        errdefer gpa.free(pending);
        const filled = try gpa.alloc(u64, n_parts * config.experts);
        errdefer gpa.free(filled);
        @memset(filled, 0);

        const lim = ctx.buffer_limits;
        const seg = @min(kernels.VramArena.seg_bytes_quants, lim.allocation_size);
        const frame_usage: vk.BufferUsageFlags = .{
            .storage_buffer_bit = true,
            .transfer_src_bit = true,
            .transfer_dst_bit = true,
        };
        var self: FrameStore = .{
            .ctx = ctx,
            .gpa = gpa,
            .experts = config.experts,
            .dev = plan.dev,
            .host = plan.host,
            .spare_frames = config.spare_frames,
            .layers = layers,
            .parts = parts,
            .classes = classes,
            .device = .init(ctx, gpa, frame_usage, seg),
            .host_arena = .init(ctx, gpa, seg),
            .table = .{ .ctx = ctx },
            .table_stride = tableStride(config.experts, lim.offset_alignment),
            .copy_bufs = copy_bufs,
            .regions = regions,
            .words = words,
            .stage = .{ .ctx = ctx },
            .pending = pending,
            .filled = filled,
        };
        errdefer self.table.deinit();
        errdefer self.stage.deinit();
        errdefer self.host_arena.deinit();
        errdefer self.device.deinit();

        try self.allocDevice();
        try self.allocHost();
        self.table.ensure(n_layers * self.table_stride) catch |err| {
            return allocFailed("frame table", err, n_layers * self.table_stride, plan);
        };

        var stride_max: u64 = 0;
        for (parts) |p| {
            stride_max = @max(stride_max, p.layout.stride);
        }

        if (plan.dev > 0) {
            const stage_bytes = @max(config.stage_bytes, stride_max);
            self.stage.ensure(stage_bytes) catch |err| {
                return allocFailed("boot stage", err, stage_bytes, plan);
            };
        }

        // The views hold the bytes of the plan. An arena pads a view by less than one alignment.
        assert(self.device.packing.request_bytes == plan.device_bytes);
        assert(self.host_arena.packing.request_bytes == plan.host_bytes);
        log.info(
            "expert frames: {d} device frames and {d} host frames per layer, {d} MiB of device " ++
                "memory, {d} MiB of host-visible memory",
            .{ plan.dev, plan.host, self.deviceBytes() >> 20, self.hostBytes() >> 20 },
        );
        return self;
    }

    /// Free the store. The caller drains every submit first.
    pub fn deinit(self: *FrameStore) void {
        const gpa = self.gpa;
        self.stage.deinit();
        self.table.deinit();
        self.host_arena.deinit();
        self.device.deinit();
        gpa.free(self.filled);
        gpa.free(self.pending);
        gpa.free(self.words);
        gpa.free(self.regions);
        for (self.copy_bufs) |buf| {
            gpa.free(buf);
        }

        gpa.free(self.classes.ptr[0..self.layers.len]);
        gpa.free(self.parts);
        gpa.free(self.layers);
        self.* = undefined;
    }

    // -- queries --------------------------------------------------------

    /// The device memory of the frames, the spare frames, and the frame tables.
    pub fn deviceBytes(self: *const FrameStore) u64 {
        return self.device.memory_bytes + self.table.capacity;
    }

    /// The host-visible memory of the host frames.
    pub fn hostBytes(self: *const FrameStore) u64 {
        return self.host_arena.memory_bytes;
    }

    /// The parts of one frame of `layer`.
    pub fn partCount(self: *const FrameStore, layer: u32) u32 {
        return self.layers[layer].parts;
    }

    /// The views that a kernel binds for part `part` of `layer`.
    pub fn partViews(self: *const FrameStore, layer: u32, part: u32) PartViews {
        const p = self.partOf(layer, part);
        // A read-through plan gives each expert a frame, so one tier holds a frame.
        const device = p.device orelse p.host.?;
        const host = p.host orelse p.device.?;
        return .{ .device = device, .host = host };
    }

    /// The frame table of `layer`: the device frames, then the frame of each expert.
    pub fn tableView(self: *const FrameStore, layer: u32) View {
        assert(layer < self.layers.len);
        const range = @as(u64, @sizeOf(u32)) * (1 + self.experts);
        assert(range <= self.table_stride);
        const offset = layer * self.table_stride;
        return .{ .buffer = self.table.buffer, .offset = offset, .range = range };
    }

    // -- boot fill ------------------------------------------------------

    /// Copy every byte of part `part` of `expert` into the frame that `table` names, in one fill.
    pub fn fill(
        self: *FrameStore,
        layer: u32,
        table: *const ExpertFrames,
        part: u32,
        expert: u32,
        bytes: []const u8,
    ) kernels.SubmitError!void {
        assert(bytes.len == self.partOf(layer, part).layout.stride);
        assert(self.filled[self.fillIndex(layer, part, expert)] == 0);
        self.fillAt(layer, table, part, expert, 0, bytes) catch |err| switch (err) {
            // A whole part at offset 0 of an empty part is the next range.
            error.FillOverlap, error.FillGap, error.FillPastPart => unreachable,
            else => |e| return e,
        };
    }

    /// Copy `bytes` into part `part` of `expert` at `offset`, in the frame that `table` names.
    /// The range must start at the next free byte of the part and end inside it. A host frame
    /// takes the bytes in place. A device frame takes them through the boot stage.
    pub fn fillAt(
        self: *FrameStore,
        layer: u32,
        table: *const ExpertFrames,
        part: u32,
        expert: u32,
        offset: u64,
        bytes: []const u8,
    ) (FillError || kernels.SubmitError)!void {
        assert(!self.booted);
        assert(bytes.len >= 1);
        assert(expert < self.experts);
        self.assertTable(table);
        const p = self.partOf(layer, part);
        const index = self.fillIndex(layer, part, expert);
        self.filled[index] = try fillRange(self.filled[index], p.layout.stride, offset, bytes.len);

        const at = expert_frames.tierIndex(self.dev, table.frameOf(expert).?);
        switch (at.tier) {
            .host => @memcpy(self.hostBytesOf(p, at.index)[offset..][0..bytes.len], bytes),
            .device => {
                const full = self.stage_used + bytes.len > self.stage.capacity;
                if (full or self.pending_len == self.pending.len) {
                    try self.flush();
                }

                const to = self.deviceRange(p, at.index);
                @memcpy(self.stage.mapped[self.stage_used..][0..bytes.len], bytes);
                self.pending[self.pending_len] = .{
                    .src = self.stage.buffer,
                    .dst = to.buffer,
                    .size = bytes.len,
                    .src_offset = self.stage_used,
                    .dst_offset = to.offset + offset,
                };
                self.pending_len += 1;
                self.stage_used += bytes.len;
            },
        }
    }

    /// End the boot fill: flush the stage, write the frame table of each layer, and free the
    /// stage. Each part of each expert of each layer has its bytes.
    pub fn finishFill(self: *FrameStore, tables: []const ExpertFrames) kernels.SubmitError!void {
        assert(!self.booted);
        assert(tables.len == self.layers.len);
        // `fillRange` admits no gap and no overlap, so a full part holds each byte once.
        for (self.parts, 0..) |p, i| {
            for (self.filled[i * self.experts ..][0..self.experts]) |covered| {
                assert(covered == p.layout.stride);
            }
        }
        try self.flush();

        const Tables = struct {
            store: *FrameStore,
            tables: []const ExpertFrames,

            pub fn record(r: @This(), cb: vk.CommandBuffer) kernels.Recorded {
                for (r.tables, 0..) |*table, layer| {
                    r.store.assertTable(table);
                    assert(!table.pending.held);
                    r.store.tableWords(table, &.{});
                    r.store.updateTable(cb, @intCast(layer));
                }

                return .{};
            }
        };
        try kernels.submitOnce(self.ctx, .fill, Tables{ .store = self, .tables = tables });

        // A failed wait can leave a copy that reads the stage pending.
        if (kernels.drainStaging(self.ctx)) {
            self.stage.deinit();
        }
        self.booted = true;
    }

    // -- prologue -------------------------------------------------------

    /// Take `plan` as the plan of the step that `cb` records, and record its exchanges: the
    /// copies of each part, then the table of `layer`. A refusal of the table records no command.
    /// The caller records it before the first dispatch, then submits or invalidates `table`.
    pub fn recordPlan(
        self: *FrameStore,
        cb: vk.CommandBuffer,
        layer: u32,
        table: *ExpertFrames,
        plan: expert_frames.Plan,
    ) expert_frames.RecordError!void {
        assert(self.booted);
        assert(layer < self.layers.len);
        self.assertTable(table);
        assert(plan.pairs.len <= self.spare_frames);

        const copies = try table.record(plan, .{
            .victims_to_spare = self.copy_bufs[0],
            .host_to_device = self.copy_bufs[1],
            .spare_to_host = self.copy_bufs[2],
        });
        assert(table.pending.held);
        const n = copies.host_to_device.len;
        assert(copies.victims_to_spare.len == n);
        assert(copies.spare_to_host.len == n);
        // A plan with no pair moves no byte and keeps the table.
        if (n == 0) return;

        const l = self.layers[layer];
        const class = self.classes[l.class];
        const frame_parts = self.parts[l.first_part..][0..l.parts];
        const frame_bytes = l.frame_bytes;
        const spare = class.spare.?;
        const transfer: vk.PipelineStageFlags = .{ .transfer_bit = true };
        const both: vk.AccessFlags = .{ .transfer_read_bit = true, .transfer_write_bit = true };

        // The dispatches of the steps before this one read the frames that the copies write.
        self.barrier(
            cb,
            .{ .compute_shader_bit = true, .transfer_bit = true },
            .{ .shader_read_bit = true, .transfer_write_bit = true },
            transfer,
            both,
        );
        for (frame_parts) |*p| {
            for (copies.victims_to_spare, self.regions[0..n]) |c, *region| {
                assert(c.dst < self.spare_frames);
                region.* = .{
                    .src_offset = self.deviceRange(p, c.src).offset,
                    .dst_offset = spare.offset + c.dst * frame_bytes + p.spare_offset,
                    .size = p.layout.stride,
                };
            }
            self.ctx.vkd.cmdCopyBuffer(cb, p.device.?.buffer, spare.buffer, self.regions[0..n]);
        }
        self.barrier(cb, transfer, both, transfer, both);

        for (frame_parts) |*p| {
            for (copies.host_to_device, self.regions[0..n]) |c, *region| {
                region.* = .{
                    .src_offset = self.hostRange(p, c.src).offset,
                    .dst_offset = self.deviceRange(p, c.dst).offset,
                    .size = p.layout.stride,
                };
            }
            const regions = self.regions[0..n];
            self.ctx.vkd.cmdCopyBuffer(cb, p.host.?.buffer, p.device.?.buffer, regions);
        }
        self.barrier(cb, transfer, both, transfer, both);

        for (frame_parts) |*p| {
            for (copies.spare_to_host, self.regions[0..n]) |c, *region| {
                assert(c.src < self.spare_frames);
                region.* = .{
                    .src_offset = spare.offset + c.src * frame_bytes + p.spare_offset,
                    .dst_offset = self.hostRange(p, c.dst).offset,
                    .size = p.layout.stride,
                };
            }
            self.ctx.vkd.cmdCopyBuffer(cb, spare.buffer, p.host.?.buffer, self.regions[0..n]);
        }
        self.barrier(cb, transfer, both, transfer, both);

        self.tableWords(table, copies.host_to_device);
        self.updateTable(cb, layer);
        self.barrier(
            cb,
            transfer,
            .{ .transfer_write_bit = true },
            .{ .compute_shader_bit = true, .transfer_bit = true },
            .{ .shader_read_bit = true, .transfer_read_bit = true, .transfer_write_bit = true },
        );
    }

    // -- scrub ----------------------------------------------------------

    /// For tests, with no step in flight and no plan pending. Read the table words and every
    /// frame part back: frame f must hold `source.part(layer, part, expert)` of the expert that
    /// owns f in `tables`. The entry allocates its own stage.
    pub fn scrub(self: *FrameStore, tables: []const ExpertFrames, source: anytype) !Scrub {
        assert(self.booted);
        assert(tables.len == self.layers.len);
        var stage_bytes: u64 = self.layers.len * self.table_stride;
        for (self.parts) |p| {
            if (p.device) |view| {
                stage_bytes = @max(stage_bytes, view.range);
            }
        }

        var stage: kernels.HostBuffer = .{ .ctx = self.ctx };
        defer if (kernels.drainStaging(self.ctx)) stage.deinit();
        try stage.ensure(stage_bytes);

        var found: Scrub = .{};
        const table_bytes = self.layers.len * self.table_stride;
        try kernels.runStagingCopies(self.ctx, &.{.{
            .src = self.table.buffer,
            .dst = stage.buffer,
            .size = table_bytes,
        }});
        for (tables, 0..) |*table, layer| {
            self.assertTable(table);
            assert(!table.pending.held);
            const at = layer * self.table_stride;
            const got: []align(1) const u32 =
                std.mem.bytesAsSlice(u32, stage.mapped[at..][0 .. 4 * (1 + self.experts)]);
            found.table_words_bad += @intFromBool(got[0] != self.dev);
            for (table.frame_of, got[1..]) |want, word| {
                found.table_words_bad += @intFromBool(want != word);
            }
        }

        for (tables, 0..) |*table, layer_index| {
            const layer: u32 = @intCast(layer_index);
            const l = self.layers[layer];
            for (self.parts[l.first_part..][0..l.parts], 0..) |*p, part_index| {
                const part: u32 = @intCast(part_index);
                const stride = p.layout.stride;
                if (p.device) |view| {
                    try kernels.runStagingCopies(self.ctx, &.{.{
                        .src = view.buffer,
                        .dst = stage.buffer,
                        .size = view.range,
                        .src_offset = view.offset,
                    }});
                }

                for (table.owner, 0..) |expert, f| {
                    const at = expert_frames.tierIndex(self.dev, @intCast(f));
                    const got: []const u8 = switch (at.tier) {
                        .device => stage.mapped[p.layout.offset(at.index)..][0..stride],
                        .host => self.hostBytesOf(p, at.index),
                    };
                    const want: []const u8 = source.part(layer, part, expert);
                    found.frame_parts_bad += @intFromBool(!std.mem.eql(u8, want, got));
                }
            }
        }

        return found;
    }

    // -- helpers --------------------------------------------------------

    /// The entry of (part, expert) of `layer` in `filled`.
    fn fillIndex(self: *const FrameStore, layer: u32, part: u32, expert: u32) usize {
        assert(part < self.layers[layer].parts);
        assert(expert < self.experts);
        return (@as(usize, self.layers[layer].first_part) + part) * self.experts + expert;
    }

    fn partOf(self: *const FrameStore, layer: u32, part: u32) *const Part {
        assert(layer < self.layers.len);
        const l = self.layers[layer];
        assert(part < l.parts);
        return &self.parts[l.first_part + part];
    }

    /// The table must have the shape of the store: read-through over every expert, with the
    /// device frames of the plan and a budget that the spare frames hold.
    fn assertTable(self: *const FrameStore, table: *const ExpertFrames) void {
        const c = table.config;
        assert(c.protocol == .read_through);
        assert(c.experts == self.experts);
        assert(c.frames == self.experts);
        assert(c.dev == self.dev);
        assert(c.exchange_budget <= self.spare_frames);
    }

    /// The bytes of index `index` of the device tier of `p`.
    fn deviceRange(self: *const FrameStore, p: *const Part, index: u32) Range {
        assert(index < self.dev);
        const view = p.device.?;
        const offset = p.layout.offset(index);
        assert(offset + p.layout.stride <= view.range);
        return .{ .buffer = view.buffer, .offset = view.offset + offset };
    }

    /// The bytes of host frame `frame` of `p`. A frame below the device frames is no host frame.
    fn hostRange(self: *const FrameStore, p: *const Part, frame: u32) Range {
        const at = expert_frames.tierIndex(self.dev, frame);
        assert(at.tier == .host);
        assert(at.index < self.host);
        const view = p.host.?;
        const offset = p.layout.offset(at.index);
        assert(offset + p.layout.stride <= view.range);
        return .{ .buffer = view.buffer, .offset = view.offset + offset };
    }

    /// The mapped bytes of index `index` of the host tier of `p`.
    fn hostBytesOf(self: *const FrameStore, p: *const Part, index: u32) []u8 {
        assert(index < self.host);
        const offset = p.layout.offset(index);
        assert(offset + p.layout.stride <= p.host_bytes.len);
        return p.host_bytes[offset..][0..p.layout.stride];
    }

    /// Write the table of the step into `words`: the table of `table`, then each pair of the
    /// pending plan. Region i of `host_to_device` moves the host pick from its host frame `src`
    /// to the device frame `dst` of its victim.
    fn tableWords(
        self: *FrameStore,
        table: *const ExpertFrames,
        host_to_device: []const FrameCopy,
    ) void {
        self.words[0] = self.dev;
        @memcpy(self.words[1..], table.frame_of);
        for (host_to_device) |c| {
            const pick = table.owner[c.src];
            const victim = table.owner[c.dst];
            assert(self.words[1 + pick] == c.src);
            assert(self.words[1 + victim] == c.dst);
            self.words[1 + pick] = c.dst;
            self.words[1 + victim] = c.src;
        }
    }

    fn updateTable(self: *const FrameStore, cb: vk.CommandBuffer, layer: u32) void {
        const bytes = std.mem.sliceAsBytes(self.words);
        assert(bytes.len <= self.table_stride);
        const offset = layer * self.table_stride;
        self.ctx.vkd.cmdUpdateBuffer(cb, self.table.buffer, offset, bytes.len, bytes.ptr);
    }

    fn barrier(
        self: *const FrameStore,
        cb: vk.CommandBuffer,
        src_stage: vk.PipelineStageFlags,
        src_access: vk.AccessFlags,
        dst_stage: vk.PipelineStageFlags,
        dst_access: vk.AccessFlags,
    ) void {
        const mems = [_]vk.MemoryBarrier{.{
            .src_access_mask = src_access,
            .dst_access_mask = dst_access,
        }};
        self.ctx.vkd.cmdPipelineBarrier(cb, src_stage, dst_stage, .{}, &mems, null, null);
    }

    /// Submit the pending copies of the boot stage and wait.
    fn flush(self: *FrameStore) kernels.SubmitError!void {
        if (self.pending_len == 0) return;

        try kernels.runStagingCopies(self.ctx, self.pending[0..self.pending_len]);
        self.pending_len = 0;
        self.stage_used = 0;
    }

    /// The device views in layer order, then the spare frames of each class. A dry run sizes the
    /// segments, so no segment keeps an unused tail.
    fn allocDevice(self: *FrameStore) InitError!void {
        const classes = self.classes;
        const spare_bytes = spareBytes(self.spare_frames, classes);
        const plan_bytes = self.dev * rowBytes(self.layers) + spare_bytes;
        var dry: kernels.VramArena.Packing =
            .init(self.device.packing.seg_capacity, self.device.packing.align_bytes);
        defer dry.deinit(self.gpa);
        if (self.dev > 0) {
            for (self.parts) |p| {
                _ = try dry.place(self.gpa, self.dev * p.layout.stride);
            }
        }
        if (self.spare_frames > 0) {
            for (classes) |c| {
                _ = try dry.place(self.gpa, self.spare_frames * c.frame_bytes);
            }
        }
        try self.device.setPlan(&dry);

        if (self.dev > 0) {
            for (self.parts) |*p| {
                const bytes = self.dev * p.layout.stride;
                p.device = self.device.alloc(bytes) catch |err| {
                    return self.deviceFailed(err, bytes, plan_bytes);
                };
            }
        }
        if (self.spare_frames > 0) {
            for (classes) |*c| {
                const bytes = self.spare_frames * c.frame_bytes;
                c.spare = self.device.alloc(bytes) catch |err| {
                    return self.deviceFailed(err, bytes, plan_bytes);
                };
            }
        }
    }

    fn allocHost(self: *FrameStore) InitError!void {
        if (self.host == 0) return;

        const plan_bytes = self.host * rowBytes(self.layers);
        var dry: kernels.VramArena.Packing =
            .init(self.host_arena.packing.seg_capacity, self.host_arena.packing.align_bytes);
        defer dry.deinit(self.gpa);
        for (self.parts) |p| {
            _ = try dry.place(self.gpa, self.host * p.layout.stride);
        }
        try self.host_arena.setPlan(&dry);

        for (self.parts) |*p| {
            const bytes = self.host * p.layout.stride;
            const placed = self.host_arena.alloc(bytes) catch |err| {
                refuse(
                    "expert frames: the allocation of {d} bytes of host frames failed: {t}. The " ++
                        "plan holds {d} bytes of host frames, and {d} were allocated",
                    .{ bytes, err, plan_bytes, self.host_arena.memory_bytes },
                );
                return err;
            };
            p.host = placed.view;
            p.host_bytes = placed.bytes;
        }
    }

    fn deviceFailed(
        self: *const FrameStore,
        err: anytype,
        bytes: u64,
        plan_bytes: u64,
    ) @TypeOf(err) {
        refuse(
            "expert frames: the allocation of {d} bytes of device frames failed: {t}. The plan " ++
                "holds {d} bytes of device frames, and {d} were allocated",
            .{ bytes, err, plan_bytes, self.device.memory_bytes },
        );
        return err;
    }
};

// -- api --------------------------------------------------------------------

/// The frame plan of `in`, or the typed refusal with one line that names the need and the budget.
pub fn planOrRefuse(in: expert_frames.FrameBudgetInput) PlanError!expert_frames.FramePlan {
    switch (expert_frames.planFrames(in)) {
        .plan => |plan| return plan,
        .device_short => |short| {
            refuse(device_short_fmt, .{ short.need, short.budget });
            return error.DeviceFramesShort;
        },
        .host_short => |short| {
            refuse(host_short_fmt, .{ short.need, short.budget });
            return error.HostFramesShort;
        },
    }
}

/// The refusal line of a budget into `buf`, or null for a plan. `planOrRefuse` logs this line.
pub fn refusalLine(buf: []u8, budget: expert_frames.FrameBudget) ?[]const u8 {
    return switch (budget) {
        .plan => null,
        .device_short => |s| std.fmt.bufPrint(buf, device_short_fmt, .{ s.need, s.budget }) catch
            unreachable,
        .host_short => |s| std.fmt.bufPrint(buf, host_short_fmt, .{ s.need, s.budget }) catch
            unreachable,
    };
}

/// The next free byte of a part of `stride` bytes after a fill of `len` bytes at `offset`, with
/// `covered` bytes filled before. The fills of a part go in ascending order: one that starts
/// before `covered` overlaps a fill, and one that starts after it leaves a gap.
pub fn fillRange(covered: u64, stride: u64, offset: u64, len: u64) FillError!u64 {
    assert(len >= 1);
    assert(covered <= stride);
    if (offset < covered) return error.FillOverlap;
    if (offset > covered) return error.FillGap;
    if (len > stride - offset) return error.FillPastPart;

    const next = covered + len;
    assert(next <= stride);
    return next;
}

/// The bytes between the frame tables of two layers: the words of one table, up to a multiple of
/// the storage offset alignment.
pub fn tableStride(experts: u32, offset_alignment: u64) u64 {
    assert(experts >= 1);
    assert(std.math.isPowerOfTwo(offset_alignment));
    const words = @as(u64, @sizeOf(u32)) * (1 + experts);
    const stride = std.mem.alignForward(u64, words, @max(offset_alignment, @sizeOf(u32)));
    assert(stride >= words);
    return stride;
}

// -- helpers ----------------------------------------------------------------

/// The config must be a read-through plan of its own layers: each expert has a frame, and the
/// bytes of the plan are the bytes of the frames.
fn assertConfig(config: Config) void {
    const plan = config.plan;
    assert(config.experts >= 1);
    assert(config.experts <= limits.moe_experts_max);
    assert(config.spare_frames <= limits.moe_experts_max);
    assert(config.layers.len >= 1);
    assert(config.layers.len <= limits.max_layers);
    // The kernel lookup reads a frame for each expert, so the stop protocol has no store.
    assert(plan.unframed == 0);
    assert(plan.dev + plan.host == config.experts);

    var row_bytes: u64 = 0;
    var spare_bytes: u64 = 0;
    for (config.layers, 0..) |strides, layer| {
        assert(strides.len >= 1);
        assert(strides.len <= parts_max);
        var frame_bytes: u64 = 0;
        for (strides) |stride| {
            assert(stride >= 1);
            frame_bytes += stride;
        }

        row_bytes += frame_bytes;
        var seen = false;
        for (config.layers[0..layer]) |before| {
            seen = seen or sum(before) == frame_bytes;
        }
        if (!seen) {
            spare_bytes += config.spare_frames * frame_bytes;
        }
    }

    assert(plan.device_bytes == spare_bytes + plan.dev * row_bytes);
    assert(plan.host_bytes == plan.host * row_bytes);
}

/// Refuse a view that a kernel cannot bind or a buffer cannot hold, before any allocation.
fn checkViews(ctx: *const vulkan_ctx.Context, config: Config) InitError!void {
    const lim = ctx.buffer_limits;
    const past_range = limits.frame_view_past_range.get(ctx.driver);
    var logged: u32 = 0;
    for (config.layers, 0..) |strides, layer| {
        for (strides, 0..) |stride, part| {
            const counts = [2]u32{ config.plan.dev, config.plan.host };
            for (counts, [2][]const u8{ "device", "host" }) |n, t| {
                // The bytes fit a `u64`: `planFrames` bounds a frame, and the counts are small.
                const bytes = stride * n;
                if (bytes > lim.allocation_size) {
                    refuse("expert frames: the {s} frames of layer {d} part {d} need a view of " ++
                        "{d} bytes, and one buffer of this device holds {d}", .{
                        t, layer, part, bytes, lim.allocation_size,
                    });
                    return error.FrameViewPastAllocation;
                }
                if (expert_frames.framesFit(stride, n, lim.storage_range)) continue;

                switch (past_range) {
                    .refuse => {
                        refuse("expert frames: the {s} frames of layer {d} part {d} need a " ++
                            "view of {d} bytes, and the storage range of this device is {d}", .{
                            t, layer, part, bytes, lim.storage_range,
                        });
                        return error.FrameViewPastRange;
                    },
                    .log => logged += 1,
                }
            }
        }

        const spare = config.spare_frames * sum(strides);
        if (spare > lim.allocation_size) {
            refuse("expert frames: the spare frames of layer {d} need {d} bytes, and one buffer " ++
                "of this device holds {d}", .{ layer, spare, lim.allocation_size });
            return error.FrameViewPastAllocation;
        }
    }

    if (logged > 0) {
        log.info("expert frames: {d} part views pass the reported storage range of {d} MiB", .{
            logged, lim.storage_range >> 20,
        });
    }
}

/// Fill `layers`, `parts`, and the size classes from the strides. Returns the class count.
fn shapeLayers(config: Config, layers: []Layer, parts: []Part, classes: []Class) u32 {
    var n_classes: u32 = 0;
    var first: u32 = 0;
    for (config.layers, layers) |strides, *l| {
        var frame_bytes: u64 = 0;
        for (strides, parts[first..][0..strides.len]) |stride, *p| {
            p.* = .{ .layout = .{ .stride = stride }, .spare_offset = frame_bytes };
            frame_bytes += stride;
        }

        var class: u32 = 0;
        while (class < n_classes and classes[class].frame_bytes != frame_bytes) : (class += 1) {}
        if (class == n_classes) {
            classes[class] = .{ .frame_bytes = frame_bytes };
            n_classes += 1;
        }

        l.* = .{
            .first_part = first,
            .parts = @intCast(strides.len),
            .frame_bytes = frame_bytes,
            .class = class,
        };
        first += @intCast(strides.len);
    }

    assert(first == parts.len);
    assert(n_classes >= 1);
    return n_classes;
}

fn sum(values: []const u64) u64 {
    var total: u64 = 0;
    for (values) |v| {
        total += v;
    }

    return total;
}

/// One frame of every layer.
fn rowBytes(layers: []const Layer) u64 {
    var total: u64 = 0;
    for (layers) |l| {
        total += l.frame_bytes;
    }

    return total;
}

fn spareBytes(spare_frames: u32, classes: []const Class) u64 {
    var total: u64 = 0;
    for (classes) |c| {
        total += spare_frames * c.frame_bytes;
    }

    return total;
}

fn allocFailed(
    what: []const u8,
    err: anytype,
    bytes: u64,
    plan: expert_frames.FramePlan,
) @TypeOf(err) {
    refuse("expert frames: the allocation of {d} bytes for the {s} failed: {t}. The plan holds " ++
        "{d} bytes of device frames and {d} bytes of host frames", .{
        bytes, what, err, plan.device_bytes, plan.host_bytes,
    });
    return err;
}

fn refuse(comptime fmt: []const u8, args: anytype) void {
    switch (refusal_level) {
        .err => log.err(fmt, args),
        else => log.debug(fmt, args),
    }
}

// -- tests ------------------------------------------------------------------

test "tableStride: the table of a layer fits its stride at each alignment" {
    for ([_]u32{ 1, 8, 128, 256 }) |experts| {
        for ([_]u64{ 1, 16, 64, 256 }) |alignment| {
            const stride = tableStride(experts, alignment);
            try std.testing.expect(stride >= 4 * (1 + @as(u64, experts)));
            try std.testing.expect(stride < 4 * (1 + @as(u64, experts)) + @max(alignment, 4));
            try std.testing.expectEqual(@as(u64, 0), stride % @max(alignment, 4));
        }
    }
}

test "fillRange: two fills cover a part once, and a gap, an overlap, or a long fill refuses" {
    // The gate bytes, then the up bytes of one expert: one part of two fills.
    const gate = 1_179_648 / 2;
    const stride = 2 * gate;
    const after_gate = try fillRange(0, stride, 0, gate);
    try std.testing.expectEqual(@as(u64, gate), after_gate);
    try std.testing.expectEqual(@as(u64, stride), try fillRange(after_gate, stride, gate, gate));

    try std.testing.expectError(error.FillGap, fillRange(0, stride, 1, gate));
    try std.testing.expectError(error.FillGap, fillRange(after_gate, stride, gate + 1, 1));
    try std.testing.expectError(error.FillOverlap, fillRange(after_gate, stride, gate - 1, gate));
    try std.testing.expectError(error.FillOverlap, fillRange(stride, stride, 0, stride));
    try std.testing.expectError(error.FillPastPart, fillRange(after_gate, stride, gate, gate + 1));
    try std.testing.expectError(error.FillPastPart, fillRange(0, stride, 0, stride + 1));
}

test "fillRange: every split of a part into ascending ranges covers each byte once" {
    // Each set bit of `cuts` ends a range, so the walk tries every split of 12 bytes.
    const stride = 12;
    var cuts: u16 = 0;
    while (cuts < 1 << (stride - 1)) : (cuts += 1) {
        var covered: u64 = 0;
        var start: u64 = 0;
        for (1..stride + 1) |end| {
            const last = end == stride;
            if (!last and (cuts >> @intCast(end - 1)) & 1 == 0) continue;
            covered = try fillRange(covered, stride, start, end - start);
            start = end;
        }
        try std.testing.expectEqual(@as(u64, stride), covered);
    }
}

test "refusalLine: a short budget names the need and the budget" {
    var buf: [256]u8 = undefined;
    const frame_bytes = [_]u64{ 1000, 1000, 3000 };
    const in: expert_frames.FrameBudgetInput = .{
        .frame_bytes = &frame_bytes,
        .experts = 8,
        .device_bytes = 4 * 4000 + 3 * 5000,
        .host_bytes = 5 * 5000 - 1,
        .spare_frames = 4,
        .protocol = .read_through,
        .row_picks = 2,
    };
    const host_short = expert_frames.planFrames(in);
    const line = refusalLine(&buf, host_short).?;
    try std.testing.expect(std.mem.indexOf(u8, line, "need 25000 bytes") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "holds 24999") != null);
    try std.testing.expectError(error.HostFramesShort, planOrRefuse(in));

    var short = in;
    short.device_bytes = 4 * 4000 - 1;
    const device_line = refusalLine(&buf, expert_frames.planFrames(short)).?;
    try std.testing.expect(std.mem.indexOf(u8, device_line, "need 16000 bytes") != null);
    try std.testing.expect(std.mem.indexOf(u8, device_line, "holds 15999") != null);
    try std.testing.expectError(error.DeviceFramesShort, planOrRefuse(short));

    var fits = in;
    fits.host_bytes = 5 * 5000;
    const plan = try planOrRefuse(fits);
    try std.testing.expectEqual(@as(u32, 3), plan.dev);
    try std.testing.expectEqual(@as(u32, 5), plan.host);
    try std.testing.expect(refusalLine(&buf, .{ .plan = plan }) == null);
}
