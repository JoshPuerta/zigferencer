//! The dev flags of the expert frames: `--expert-frames`, `--expert-device-mib`, and
//! `--expert-host-mib`. `bench-model` and `dump` take them, and the Inkling-2 fused runner reads
//! the budget. The default is off: the expert matrices stay resident.
//!
//! Forms. `--expert-frames N` gives exactly N device frames per layer and a host frame for each
//! other expert. N below the picks of one row is legal, because each pick outside the device
//! frames reads its host frame. The two byte budgets go together and map through the frame plan
//! of the runner. A short budget is the refusal line of the runner, with the need and the budget.

const std = @import("std");
const zigferencer = @import("zigferencer");

const args = zigferencer.cli.args;

/// The budget of the expert frames, in the form of the flags.
pub const Budget = union(enum) {
    /// Exactly this many device frames per layer.
    device_frames: u32,
    /// The device bytes and the host-visible bytes of the frames.
    bytes: struct { device: u64, host: u64 },
};

const group = "expert frames (Inkling-2 fused-GPU only)";

/// The flags, nested in the flag struct of a command.
pub const Flags = struct {
    expert_frames: ?[]const u8 = null,
    expert_device_mib: ?u64 = null,
    expert_host_mib: ?u64 = null,

    pub const docs = .{
        .expert_frames = args.Doc{
            .group = group,
            .text = "N device frames per layer, 0 to the experts of the file, and a host frame\n" ++
                "for each other expert. all keeps every expert resident",
            .value = "N|all",
            .default = "all",
        },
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

/// The budget that the flags name, or null for resident experts.
pub fn budgetOf(io: std.Io, flags: Flags) error{UsageError}!?Budget {
    const device = flags.expert_device_mib;
    const host = flags.expert_host_mib;
    if (flags.expert_frames) |text| {
        if (device != null or host != null) {
            return args.fail(io, "--expert-frames does not combine with the byte budgets", .{});
        }
        if (std.mem.eql(u8, text, "all")) return null;

        const n = std.fmt.parseInt(u32, text, 10) catch {
            return args.fail(io, "--expert-frames takes a count or all, not '{s}'", .{text});
        };
        return .{ .device_frames = n };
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

/// The budget in the form of `Runner.FramesBudget`.
pub fn runnerBudget(comptime RunnerBudget: type, budget: Budget) RunnerBudget {
    return switch (budget) {
        .device_frames => |n| .{ .device_frames = n },
        .bytes => |b| .{ .bytes = .{ .device = b.device, .host = b.host } },
    };
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

test "budgetOf: off by default, a count, all, and the byte pair" {
    const io = testing.io;
    try testing.expectEqual(null, try budgetOf(io, .{}));
    try testing.expectEqual(null, try budgetOf(io, .{ .expert_frames = "all" }));
    const n = (try budgetOf(io, .{ .expert_frames = "0" })).?;
    try testing.expectEqual(@as(u32, 0), n.device_frames);
    const b = (try budgetOf(io, .{ .expert_device_mib = 3, .expert_host_mib = 5 })).?;
    try testing.expectEqual(@as(u64, 3 << 20), b.bytes.device);
    try testing.expectEqual(@as(u64, 5 << 20), b.bytes.host);
}
