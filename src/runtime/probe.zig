//! The comptime dump hook of a runner step. A runner with the probe entry declares its checkpoint
//! enum `Checkpoint` and a step `stepBatchProbed(rows, probe)`. The step hands the probe the values
//! of each checkpoint of each row. Every product build takes `NoProbe(Checkpoint)`, whose `active`
//! is false, so the step compiles no call and no copy for it. A dev build can take a probe that
//! writes a dump, and a test can take a probe that records the checkpoints of two runs.
//!
//! Comptime. `NoProbe` builds the silent probe of one checkpoint enum, and `assertProbe` checks a
//! probe type against that enum at build time.
//!
//! Probe shape. A probe type declares `active: bool`, and a probe value has two methods:
//! `floats(cp, visit, row, part, values)` and `ids(cp, visit, row, part, values)`. `cp` is a value
//! of the checkpoint enum of the runner, so a probe of another runner does not compile. `visit` is
//! the visit of the checkpoint in forward order: the visit of a looped runner, or the layer index
//! of a layer runner. It is null for a checkpoint outside the visits. `part` is the rank of the
//! expert for a per-expert checkpoint, and 0 for every other checkpoint.

const std = @import("std");
const StepRow = @import("step_row.zig").StepRow;

// -- types ------------------------------------------------------------------

/// The probe of every product build for the checkpoints `Checkpoint`: no call, no copy.
pub fn NoProbe(comptime Checkpoint: type) type {
    comptime assertCheckpoint(Checkpoint);
    return struct {
        pub const active = false;

        const Self = @This();

        pub fn floats(_: Self, _: Checkpoint, _: ?u32, _: StepRow, _: u32, _: []const f32) void {}

        pub fn ids(_: Self, _: Checkpoint, _: ?u32, _: StepRow, _: u32, _: []const u32) void {}
    };
}

// -- api --------------------------------------------------------------------

/// Stop the build when `P` lacks a part of the probe shape, or when its methods take another
/// checkpoint enum than `Checkpoint`.
pub fn assertProbe(comptime P: type, comptime Checkpoint: type) void {
    comptime assertCheckpoint(Checkpoint);
    const Base = baseOf(P);
    inline for (.{ "active", "floats", "ids" }) |name| {
        if (!@hasDecl(Base, name)) {
            @compileError("probe: " ++ @typeName(Base) ++ " has no declaration '" ++ name ++ "'");
        }
    }

    if (@TypeOf(Base.active) != bool) {
        @compileError("probe: " ++ @typeName(Base) ++ ".active is not a bool");
    }

    inline for (.{ .{ "floats", f32 }, .{ "ids", u32 } }) |m| {
        const Want = fn (Base, Checkpoint, ?u32, StepRow, u32, []const m[1]) void;
        if (@TypeOf(@field(Base, m[0])) != Want) {
            @compileError("probe: " ++ @typeName(Base) ++ "." ++ m[0] ++ " is " ++
                @typeName(@TypeOf(@field(Base, m[0]))) ++ ", the probe shape states " ++
                @typeName(Want));
        }
    }
}

/// True when the step must call the probe of type `P`.
pub fn isActive(comptime P: type) bool {
    const Base = baseOf(P);
    if (!@hasDecl(Base, "active") or @TypeOf(Base.active) != bool) {
        @compileError("probe: " ++ @typeName(Base) ++ " has no 'active: bool'");
    }

    return Base.active;
}

// -- helpers ----------------------------------------------------------------

/// A probe can pass by value or by pointer.
fn baseOf(comptime P: type) type {
    return switch (@typeInfo(P)) {
        .pointer => |p| p.child,
        else => P,
    };
}

/// A checkpoint enum names its values for a dump, so it must be an exhaustive enum.
fn assertCheckpoint(comptime Checkpoint: type) void {
    const info = @typeInfo(Checkpoint);
    if (info != .@"enum" or !info.@"enum".is_exhaustive) {
        @compileError("probe: " ++ @typeName(Checkpoint) ++ " is not an exhaustive enum");
    }
}

// -- tests ------------------------------------------------------------------

test "NoProbe is inactive, and each checkpoint enum gets its own probe type" {
    const A = enum { embed, logits };
    const B = enum { embed, logits };
    try std.testing.expect(!isActive(NoProbe(A)));
    comptime assertProbe(NoProbe(A), A);
    comptime assertProbe(*const NoProbe(A), A);
    try std.testing.expect(NoProbe(A) != NoProbe(B));
}
