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

/// The checkpoints of one row, in forward order. `dumpName` gives the name of the dump format.
pub const Checkpoint = enum {
    embd,
    norm,
    q_cur,
    k_cur,
    v_cur,
    r_cur,
    kqv_out,
    attn_out,
    ffn_inp,
    ffn_moe_logits,
    ffn_moe_topk,
    ffn_moe_weights_scaled,
    ffn_moe_gate_up,
    ffn_moe_situ,
    ffn_moe_down,
    ffn_moe_out,
    ffn_out,
    l_out,
    result_norm,
    result_output,

    /// The name of the checkpoint in the dump format, before the visit suffix.
    pub fn dumpName(self: Checkpoint) []const u8 {
        return switch (self) {
            .q_cur => "Qcur",
            .k_cur => "Kcur",
            .v_cur => "Vcur",
            .r_cur => "Rcur",
            else => @tagName(self),
        };
    }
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

test "NoProbe is inactive, and every checkpoint has a dump name" {
    try std.testing.expect(!isActive(NoProbe));
    for (std.enums.values(Checkpoint)) |cp| {
        try std.testing.expect(cp.dumpName().len >= 1);
    }

    try std.testing.expectEqualStrings("Qcur", Checkpoint.q_cur.dumpName());
    try std.testing.expectEqualStrings("l_out", Checkpoint.l_out.dumpName());
}
