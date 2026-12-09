//! The comptime dump hook of the Inkling-2 step. The step takes a probe type at comptime and
//! hands it the values of each checkpoint of each row. Every product build takes `NoProbe`, whose
//! `active` is false, so the step compiles no call and no copy for it. A dev build can take a
//! probe that writes a dump, and a test can take a probe that records the checkpoints of two
//! runs.
//!
//! Probe shape. A probe type declares `active: bool`, and a probe value has two methods:
//! `floats(cp, visit, row, part, values)` and `ids(cp, visit, row, part, values)`. `visit` is null
//! for a checkpoint outside the visits. `part` is the rank of the expert for a per-expert
//! checkpoint, and 0 for every other checkpoint.

const std = @import("std");
const StepRow = @import("../step_row.zig").StepRow;

// -- types ------------------------------------------------------------------

/// The checkpoints of one row, in forward order. The tag is the name in a dump.
pub const Checkpoint = enum {
    embed,
    embed_norm,
    attn_q,
    attn_k,
    attn_v,
    attn_rel,
    attn_heads,
    attn_post,
    attn_residual,
    ffn_router_logits,
    ffn_expert_ids,
    ffn_route_weights,
    ffn_gate_up_proj,
    ffn_situ,
    ffn_down_proj,
    ffn_expert_sum,
    ffn_post,
    ffn_residual,
    final_norm,
    logits,
};

/// The probe of every product build: no call, no copy.
pub const NoProbe = struct {
    pub const active = false;

    pub fn floats(_: NoProbe, _: Checkpoint, _: ?u32, _: StepRow, _: u32, _: []const f32) void {}

    pub fn ids(_: NoProbe, _: Checkpoint, _: ?u32, _: StepRow, _: u32, _: []const u32) void {}
};

// -- api --------------------------------------------------------------------

/// Stop the build when `P` lacks a part of the probe shape.
pub fn assertProbe(comptime P: type) void {
    const Base = switch (@typeInfo(P)) {
        .pointer => |p| p.child,
        else => P,
    };
    inline for (.{ "active", "floats", "ids" }) |name| {
        if (!@hasDecl(Base, name)) {
            @compileError("probe: " ++ @typeName(Base) ++ " has no declaration '" ++ name ++ "'");
        }
    }

    if (@TypeOf(Base.active) != bool) {
        @compileError("probe: " ++ @typeName(Base) ++ ".active is not a bool");
    }
}

/// True when the step must call the probe of type `P`.
pub fn isActive(comptime P: type) bool {
    comptime assertProbe(P);
    const Base = switch (@typeInfo(P)) {
        .pointer => |p| p.child,
        else => P,
    };
    return Base.active;
}

// -- tests ------------------------------------------------------------------

test "NoProbe is inactive, and the checkpoints run from the embedding to the logits" {
    try std.testing.expect(!isActive(NoProbe));
    const all = std.enums.values(Checkpoint);
    try std.testing.expectEqual(Checkpoint.embed, all[0]);
    try std.testing.expectEqual(Checkpoint.logits, all[all.len - 1]);
}
