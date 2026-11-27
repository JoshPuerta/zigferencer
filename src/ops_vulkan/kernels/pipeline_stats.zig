//! The statistics and the internal representations that a driver reports for a compute pipeline,
//! such as the register count and the ISA text. The pipeline must be created with the flags of
//! `captureFlags`, and the device must have the pipeline executable properties.

const std = @import("std");
const vk = @import("vulkan");
const vulkan_ctx = @import("../vulkan_ctx.zig");

const Allocator = std.mem.Allocator;

// -- constants --------------------------------------------------------------

/// The most pipeline statistics one read returns. A read past it states the full count.
pub const statistics_max: u32 = 32;

// -- types ------------------------------------------------------------------

/// The pipeline statistics of one kernel, as the driver names them.
pub const Statistics = struct {
    items: [statistics_max]vk.PipelineExecutableStatisticKHR,
    len: u32,
    /// The count that the driver states. It is larger than `len` when the read dropped some.
    total: u32,

    pub fn slice(self: *const Statistics) []const vk.PipelineExecutableStatisticKHR {
        std.debug.assert(self.len <= statistics_max);
        return self.items[0..self.len];
    }
};

/// One internal representation of a kernel, such as the ISA text of the driver.
pub const Representation = struct {
    name: []const u8,
    description: []const u8,
    is_text: bool,
    /// Without the final 0 of a text.
    data: []const u8,
};

// -- api --------------------------------------------------------------------

/// The pipeline create flags that capture the statistics, and the internal representations when
/// `internal` is set. They are empty when the device create did not enable the capture.
pub fn captureFlags(ctx: *const vulkan_ctx.Context, internal: bool) vk.PipelineCreateFlags {
    return .{
        .capture_statistics_bit_khr = ctx.pipeline_stats,
        .capture_internal_representations_bit_khr = ctx.pipeline_stats and internal,
    };
}

/// The statistics of the first executable of `handle`. Empty when the device create did not enable
/// them.
pub fn statistics(
    ctx: *const vulkan_ctx.Context,
    handle: vk.Pipeline,
    out: *Statistics,
) !void {
    out.len = 0;
    out.total = 0;
    const vkd = ctx.vkd;
    if (!ctx.pipeline_stats) return;
    if (vkd.dispatch.vkGetPipelineExecutableStatisticsKHR == null) return;

    const info: vk.PipelineExecutableInfoKHR = .{ .pipeline = handle, .executable_index = 0 };
    var total: u32 = 0;
    _ = try vkd.getPipelineExecutableStatisticsKHR(ctx.device, &info, &total, null);

    var count: u32 = @min(total, statistics_max);
    for (out.items[0..count]) |*item| {
        item.* = .{
            .name = undefined, // written by the query below
            .description = undefined,
            .format = undefined,
            .value = undefined,
        };
    }

    _ = try vkd.getPipelineExecutableStatisticsKHR(ctx.device, &info, &count, &out.items);
    out.len = count;
    out.total = total;
}

/// The internal representations of the first executable of `handle`, copied into `arena`. Empty
/// when the pipeline did not capture them.
pub fn representations(
    ctx: *const vulkan_ctx.Context,
    handle: vk.Pipeline,
    arena: Allocator,
) ![]Representation {
    const vkd = ctx.vkd;
    if (!ctx.pipeline_stats) return &.{};
    if (vkd.dispatch.vkGetPipelineExecutableInternalRepresentationsKHR == null) return &.{};

    const info: vk.PipelineExecutableInfoKHR = .{ .pipeline = handle, .executable_index = 0 };
    var count: u32 = 0;
    _ = try vkd.getPipelineExecutableInternalRepresentationsKHR(ctx.device, &info, &count, null);

    // The first fill reads each size, and the second fill writes the data.
    const items = try arena.alloc(vk.PipelineExecutableInternalRepresentationKHR, count);
    for (items) |*item| {
        item.* = .{
            .name = undefined, // written by the query below
            .description = undefined,
            .is_text = .false,
            .data_size = 0,
            .p_data = null,
        };
    }

    _ = try vkd.getPipelineExecutableInternalRepresentationsKHR(
        ctx.device,
        &info,
        &count,
        items.ptr,
    );
    for (items[0..count]) |*item| {
        const data = try arena.alloc(u8, item.data_size);
        item.p_data = data.ptr;
    }

    _ = try vkd.getPipelineExecutableInternalRepresentationsKHR(
        ctx.device,
        &info,
        &count,
        items.ptr,
    );
    const out = try arena.alloc(Representation, count);
    for (items[0..count], out) |*item, *rep| {
        const bytes: [*]const u8 = @ptrCast(item.p_data.?);
        const is_text = item.is_text == .true;
        const data = bytes[0..item.data_size];
        rep.* = .{
            .name = try arena.dupe(u8, std.mem.sliceTo(&item.name, 0)),
            .description = try arena.dupe(u8, std.mem.sliceTo(&item.description, 0)),
            .is_text = is_text,
            .data = if (is_text) std.mem.sliceTo(data, 0) else data,
        };
    }

    return out;
}
