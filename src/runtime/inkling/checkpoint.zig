//! The checkpoints of the Inkling-2 step, the enum of its probe entry (`../probe.zig`).

const std = @import("std");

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

// -- tests ------------------------------------------------------------------

test "the checkpoints run from the embedding to the logits" {
    const all = std.enums.values(Checkpoint);
    try std.testing.expectEqual(Checkpoint.embed, all[0]);
    try std.testing.expectEqual(Checkpoint.logits, all[all.len - 1]);
}
