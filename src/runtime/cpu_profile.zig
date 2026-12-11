//! The per-op CPU decode profile, shared by the CPU runners of every family.
//!
//! Lines. The ops of `layer_op.LayerOp` are the lines of every family, and a report groups them by
//! `OpClass`. A family times a fixed set of ops, and the timed brackets do not overlap. For the
//! llama runner and the Qwen3.5 runner the set partitions one decode step: together the brackets
//! cover the step. The inkling runner times only the ops of the enum with the same meaning, so its
//! depth mixes, router, and conv steps stay outside every bracket. The Qwen4 runner takes the qwen
//! lines in the same way, and its header names the parts outside. `CpuProfile` records its family,
//! so the report prints only the lines of the family. Every Llama op is also a Qwen op.
//!
//! Source. The runners open one `span.begin` scope per op. A caller installs `CpuProfile.sums`
//! with `span.installSums` on the decode thread, and each closed op scope adds its time there.
//! `bench-model --profile-cpu-decode` is the one caller. The profile is plain data in every build,
//! and a build without `-Dtrace` leaves it at zero.

const std = @import("std");
const span = @import("../core/span.zig");
const layer_op = @import("../core/layer_op.zig");

const LayerOp = layer_op.LayerOp;
const OpKey = layer_op.OpKey;

// -- types ------------------------------------------------------------------

/// The runner family a profile belongs to. Each family times its own subset of the ops.
pub const Family = enum { llama, qwen, inkling };

/// Per-op CPU-time accumulator. The caller installs `sums` and sets `steps`.
pub const CpuProfile = struct {
    family: Family,
    sums: span.Sums = .{},
    steps: u64 = 0,

    /// Nanoseconds attributed to one op.
    pub fn nsOf(self: *const CpuProfile, op: LayerOp) u64 {
        return self.sums.get(.ofOp(op));
    }

    /// Sum across the ops of the family. The per-step CPU time is `total() / steps`.
    pub fn total(self: *const CpuProfile) u64 {
        var sum: u64 = 0;
        for (std.enums.values(LayerOp)) |op| {
            if (usedBy(op, self.family)) {
                sum += self.nsOf(op);
            }
        }

        return sum;
    }

    /// Time in the ops that fan out on the pool.
    pub fn nsParallel(self: *const CpuProfile) u64 {
        var sum: u64 = 0;
        for (std.enums.values(LayerOp)) |op| {
            if (usedBy(op, self.family) and isParallel(op)) {
                sum += self.nsOf(op);
            }
        }

        return sum;
    }
};

// -- api --------------------------------------------------------------------

/// True for the ops that fan out on the pool: the matmuls, the attention, and the GDN step. The
/// report labels the other lines serial.
pub fn isParallel(op: LayerOp) bool {
    return switch (op.class()) {
        .matmul, .attention, .recurrent => true,
        .elementwise, .norm, .transfer, .drafts => false,
    };
}

/// True when `family` times this op. The transfers, the rotation pass, and the draft round parts
/// of a GPU step have no CPU form: a CPU projection rotates its own input inside its span. The
/// ops of the next-token block and of the indexer take time only in a step that runs them.
pub fn usedBy(op: LayerOp, family: Family) bool {
    return switch (op) {
        .embed,
        .attn_proj,
        .kv_commit,
        .attention,
        .o_proj,
        .gate_up_proj,
        .final_norm,
        .lm_head,
        => true,
        // The inkling expert loop times its down projection inside `gate_up_proj`.
        .attn_norm,
        .rope,
        .mixer_residual,
        .ffn_norm,
        .swiglu,
        .down_proj,
        .ffn_residual,
        => family != .inkling,
        .gdn_proj,
        .gdn,
        .gdn_out,
        .qk_norm,
        .attn_gate,
        .nextn_pair,
        .nextn_proj,
        .index_proj,
        .index_key,
        .index_score,
        .index_select,
        => family == .qwen,
        .stage_in, .readback, .frame_exchange, .hadamard_rotate => false,
        .draft, .nextn_keys, .commit => false,
    };
}

// -- tests ------------------------------------------------------------------

test "cpu profile: each family times a fixed op set" {
    var llama: u32 = 0;
    var qwen: u32 = 0;
    var inkling: u32 = 0;
    for (std.enums.values(LayerOp)) |op| {
        // Only the GPU transfers, the GPU rotation pass, and the parts of a GPU draft round are
        // dead on the CPU.
        const gpu_only = op == .stage_in or op == .readback or op == .frame_exchange or
            op == .hadamard_rotate or op.class() == .drafts;
        try std.testing.expectEqual(!gpu_only, usedBy(op, .llama) or usedBy(op, .qwen));
        if (usedBy(op, .llama)) {
            // One op has one name, so a Llama line is also a Qwen line.
            try std.testing.expect(usedBy(op, .qwen));
            llama += 1;
        }

        if (usedBy(op, .qwen)) {
            qwen += 1;
        }

        if (usedBy(op, .inkling)) {
            // An inkling line has the meaning of the Llama line of the same name.
            try std.testing.expect(usedBy(op, .llama));
            inkling += 1;
        }
    }

    try std.testing.expectEqual(@as(u32, 15), llama);
    try std.testing.expectEqual(@as(u32, 26), qwen);
    try std.testing.expectEqual(@as(u32, 8), inkling);
}

test "cpu profile: the parallel lines are the matmul, attention, and recurrent classes" {
    for (std.enums.values(LayerOp)) |op| {
        const pooled = op.class() == .matmul or op.class() == .attention or op == .gdn;
        try std.testing.expectEqual(pooled, isParallel(op));
    }

    try std.testing.expect(isParallel(.lm_head));
    try std.testing.expect(!isParallel(.attn_norm));
    try std.testing.expect(!isParallel(.kv_commit));
}
