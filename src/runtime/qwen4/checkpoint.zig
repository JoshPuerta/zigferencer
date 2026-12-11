//! The checkpoints of the Qwen4 step, the enum of its probe entry (`../probe.zig`). The visit of a
//! layer checkpoint is the layer index.
//!
//! Values. `engram` is the output that the engram adds to every residual stream (8192 values at
//! the real widths). `attn_mix` and `ffn_mix` are the stream mixes that each unit reads.
//! `attn_selection` is the selection list of a row past the dense bound on an attention layer:
//! the picked groups in ascending order, then the open group. A row at or under the bound has
//! none.
//! `attn_output` is the output of `attn_output` or of `ssm_out`. The residual checkpoints hold
//! the whole state of the row after the write back of a unit: `attn_residual` on an attention
//! layer, `mixer_residual` on a GDN layer. `ffn_shexp` is the shared expert before its gate.
//! `final_norm` is the output mix, the input of the head.

const std = @import("std");

// -- types ------------------------------------------------------------------

/// The checkpoints of one row, in forward order. The tag is the name in a dump.
pub const Checkpoint = enum {
    embed,
    engram,
    attn_mix,
    attn_selection,
    attn_output,
    attn_residual,
    mixer_residual,
    ffn_mix,
    ffn_router_logits,
    ffn_expert_ids,
    ffn_route_weights,
    ffn_down_proj,
    ffn_expert_sum,
    ffn_shexp,
    ffn_residual,
    final_norm,
    logits,
};

// -- tests ------------------------------------------------------------------

test "the checkpoints run from the embedding to the logits" {
    const all = std.enums.values(Checkpoint);
    try std.testing.expectEqual(Checkpoint.embed, all[0]);
    try std.testing.expectEqual(Checkpoint.logits, all[all.len - 1]);
}
