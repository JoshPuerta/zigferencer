//! The dev flags of the expert frames: `--expert-frames`, `--expert-device-mib`, and
//! `--expert-host-mib`. `bench-model` and `dump` take them. `run` takes `--expert-frames` alone.
//! The default keeps every expert on the device.
//!
//! Forms. `--expert-frames N` gives exactly N device frames per layer and a host frame for each
//! other expert. N below the picks of one row is legal, because each pick outside the device
//! frames reads its host frame. `auto` plans the frames in the boot preflight, from the byte
//! figures of a runner with frame needs. The two byte budgets go together and map through the
//! frame plan of a runner without frame needs. A short budget is a refusal line with the need and
//! the budget.

const std = @import("std");
const zigferencer = @import("zigferencer");

const args = zigferencer.cli.args;
const boot_resources = zigferencer.cli.boot_resources;
const resolve_mod = zigferencer.resolve;
const device_placement = resolve_mod.device_placement;

/// The budget of the expert frames, in the form of the flags.
pub const Budget = union(enum) {
    /// The boot preflight plans the frames.
    auto,
    /// Exactly this many device frames per layer.
    device_frames: u32,
    /// The device bytes and the host-visible bytes of the frames.
    bytes: struct { device: u64, host: u64 },
};

const group = boot_resources.expert_frames_doc.group;

/// The flags, nested in the flag struct of a command.
pub const Flags = struct {
    expert_frames: ?[]const u8 = null,
    expert_device_mib: ?u64 = null,
    expert_host_mib: ?u64 = null,

    pub const docs = .{
        .expert_frames = boot_resources.expert_frames_doc,
        .expert_device_mib = args.Doc{
            .group = group,
            .text = "the device memory of the expert frames, with --expert-host-mib",
            .value = "MIB",
        },
        .expert_host_mib = args.Doc{
            .group = group,
            .text = "the host-visible memory of the expert frames, with --expert-device-mib",
            .value = "MIB",
        },
    };
};

/// The budget that the flags name, or null for every expert on the device.
pub fn budgetOf(io: std.Io, flags: Flags) error{UsageError}!?Budget {
    const device = flags.expert_device_mib;
    const host = flags.expert_host_mib;
    if (try boot_resources.framesFlag(io, flags.expert_frames)) |flag| {
        if (device != null or host != null) {
            return args.fail(io, "--expert-frames does not combine with the byte budgets", .{});
        }
        return switch (flag) {
            .all => null,
            .auto => .auto,
            .count => |n| .{ .device_frames = n },
        };
    }

    if (device == null and host == null) return null;
    if (device == null or host == null) {
        return args.fail(io, "--expert-device-mib and --expert-host-mib go together", .{});
    }

    const mib_max = std.math.maxInt(u64) >> 20;
    if (device.? > mib_max or host.? > mib_max) {
        return args.fail(io, "an expert frame budget is past {d} MiB", .{mib_max});
    }
    return .{ .bytes = .{ .device = device.? << 20, .host = host.? << 20 } };
}

/// The `--expert-frames` value that the boot preflight reads. The byte budgets map through the
/// runner alone, so the preflight sees no flag for them.
pub fn inputFlag(budget: ?Budget) ?resolve_mod.FramesFlag {
    const b = budget orelse return null;
    return switch (b) {
        .auto => .auto,
        .device_frames => |n| .{ .count = n },
        .bytes => null,
    };
}

/// The expert frames option of `Runner` for a placement with the frames `frames`, or null for
/// none. A runner with frame needs takes the plan of the boot preflight. Every other runner maps
/// a count or the byte budgets.
pub fn runnerOption(
    comptime Runner: type,
    io: std.Io,
    frames: ?device_placement.Frames,
    budget: ?Budget,
) error{UsageError}!?boot_resources.FramesOptionOf(Runner) {
    const b = budget orelse return boot_resources.framesOption(Runner, io, frames, null);
    if (b != .bytes) return boot_resources.framesOption(Runner, io, frames, inputFlag(b));

    if (comptime boot_resources.hasFrameNeeds(Runner)) {
        return args.fail(io, "the byte budgets of the expert frames apply to a runner without " ++
            "frame needs. Pass --expert-frames auto or a count", .{});
    } else if (comptime boot_resources.FramesOptionOf(Runner) == void) {
        return args.fail(io, "--expert-device-mib: this runner has no expert frames", .{});
    } else {
        return .{ .budget = .{ .bytes = .{ .device = b.bytes.device, .host = b.bytes.host } } };
    }
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

test "budgetOf: off by default, a count, all, auto, and the byte pair" {
    const io = testing.io;
    try testing.expectEqual(null, try budgetOf(io, .{}));
    try testing.expectEqual(null, try budgetOf(io, .{ .expert_frames = "all" }));
    try testing.expectEqual(Budget.auto, (try budgetOf(io, .{ .expert_frames = "auto" })).?);
    const n = (try budgetOf(io, .{ .expert_frames = "0" })).?;
    try testing.expectEqual(@as(u32, 0), n.device_frames);
    const b = (try budgetOf(io, .{ .expert_device_mib = 3, .expert_host_mib = 5 })).?;
    try testing.expectEqual(@as(u64, 3 << 20), b.bytes.device);
    try testing.expectEqual(@as(u64, 5 << 20), b.bytes.host);
    try testing.expectEqual(resolve_mod.FramesFlag{ .count = 0 }, inputFlag(n).?);
    try testing.expectEqual(null, inputFlag(b));
}

test "runnerOption: a count and the byte pair map for a runner without frame needs" {
    const Runner = struct {
        pub const FramesOption = struct { budget: FramesBudget };
        pub const FramesBudget = union(enum) {
            device_frames: u32,
            bytes: struct { device: u64, host: u64 },
        };
    };
    const io = testing.io;
    try testing.expectEqual(null, try runnerOption(Runner, io, null, null));
    const counted = (try runnerOption(Runner, io, null, .{ .device_frames = 8 })).?;
    try testing.expectEqual(@as(u32, 8), counted.budget.device_frames);
    const sized = (try runnerOption(Runner, io, null, .{ .bytes = .{ .device = 1, .host = 2 } })).?;
    try testing.expectEqual(@as(u64, 2), sized.budget.bytes.host);
}
