//! The wrapper of the engram gate of `ops/engram.zig` on the device: the norms, the gated values,
//! the short conv, and the add into the state, after the key and value linears of the engram
//! layer. The shader header owns the math, the schedule, and the bound.
//!
//! Runs. The conv state of a slot steps once a row, in row order. So one dispatch runs the
//! adjacent rows of one slot, and a step of several slots records one dispatch for each slot, as
//! `GdnDecode.recordRun` does. A run of n rows gives the bits of n dispatches of one row.

const std = @import("std");
const vk = @import("vulkan");
const op_requires = @import("../../core/op_requires.zig");
const vulkan_ctx = @import("../vulkan_ctx.zig");

const spirv = @import("spirv.zig");
const gated_residual = @import("gated_residual.zig");
const max_workgroups_x = @import("pipeline.zig").max_workgroups_x;

const Core = gated_residual.Core;
const Shape = gated_residual.Shape;
const Stage = gated_residual.Stage;
const assert = std.debug.assert;

// -- types ------------------------------------------------------------------

/// The engram gate of one layer over a run of rows of one slot (`engram_gate.comp`).
pub const EngramGate = struct {
    core: Core,
    shape: Shape,

    pub const bindings = 8;

    pub const requires: op_requires.OpRequires = .{
        .arch = .any,
        .runtime = .vulkan,
        .tolerance = .{ .relative = 1e-4 },
    };

    /// Must match the `Params` block of `engram_gate.comp`.
    pub const Push = extern struct {
        d: u32,
        streams: u32,
        /// The taps of the conv, `ple.conv_kernel`.
        kernel: u32,
        dilation: u32,
        n_rows: u32,
        /// The first row of the run in the key, value, and state buffers.
        row0: u32,
        /// The element offset of the conv state of the slot.
        conv_off: u32,
        eps: f32,
        /// `sqrt(d)` in f32, as `engram.gatedValues` forms it.
        root_d: f32,
    };

    pub const InitError = gated_residual.InitError;
    pub const RunError = gated_residual.RunError;

    pub fn init(ctx: *const vulkan_ctx.Context, shape: Shape) InitError!EngramGate {
        assert(gated_residual.shapeFits(shape));
        const spv = &spirv.gated.engram_gate_spv;
        return .{ .core = try .init(ctx, spv, bindings, @sizeOf(Push)), .shape = shape };
    }

    pub fn deinit(self: *EngramGate) void {
        self.core.deinit();
    }

    /// The root of `d` that the push block carries.
    pub fn rootOf(d: u32) f32 {
        assert(d >= 1);
        return @sqrt(@as(f32, @floatFromInt(d)));
    }

    /// The floats of the conv state of one slot: `(kernel - 1) * dilation` rows of the state.
    pub fn convStateLen(shape: Shape, kernel: u32, dilation: u32) u64 {
        assert(kernel >= 2);
        assert(dilation >= 1);
        return @as(u64, kernel - 1) * dilation * shape.state();
    }

    /// Record one dispatch over the run of `push`. The caller binds the 8 buffers in `desc_set`.
    pub fn record(
        self: *const EngramGate,
        cb: vk.CommandBuffer,
        desc_set: vk.DescriptorSet,
        push: Push,
    ) void {
        self.check(push);
        self.core.record(cb, desc_set, std.mem.asBytes(&push), .{ push.streams, 1, 1 });
    }

    /// Stage the buffers in binding order, run `record` once, and wait.
    pub fn run(self: *EngramGate, stages: *const [bindings]Stage, push: Push) RunError!void {
        self.check(push);
        const rows_end: u64 = push.row0 + push.n_rows;
        const state: u64 = self.shape.state();
        const want = [bindings]u64{
            4 * rows_end * state,
            4 * rows_end * self.shape.d,
            4 * state,
            4 * state,
            4 * state,
            4 * state * push.kernel,
            4 * rows_end * state,
            4 * (push.conv_off + convStateLen(self.shape, push.kernel, push.dilation)),
        };
        for (stages, want) |stage, bytes| {
            if (stage.bytes.len < bytes) return error.BuffersLengthMismatch;
        }

        try self.core.run(stages, std.mem.asBytes(&push), .{ push.streams, 1, 1 });
    }

    fn check(self: *const EngramGate, push: Push) void {
        assert(push.d == self.shape.d);
        assert(push.streams == self.shape.streams);
        assert(push.streams <= max_workgroups_x);
        assert(push.kernel >= 2);
        assert(push.dilation >= 1);
        assert(push.n_rows >= 1);
        assert(std.math.isFinite(push.eps));
        assert(push.eps >= 0);
        assert(push.root_d == rootOf(push.d));
        const conv_end = push.conv_off + convStateLen(self.shape, push.kernel, push.dilation);
        assert(conv_end <= std.math.maxInt(u32));
    }
};
