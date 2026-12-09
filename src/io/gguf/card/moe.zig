//! Role. The mixture-of-experts values of a card: the expert count, the experts of one row, the
//! expert width, the router form, the shared expert, the route factor, and the two clips of the
//! activation. The read takes the key prefix, so each family with experts reads its own keys
//! through this file.
//!
//! Forms. Inkling-2 routes through a sigmoid with a selection bias, scales the route weights, and
//! clips its experts with SiTU. Qwen4 routes through a softmax over every expert, renormalizes the
//! picks with no factor, gates its experts with SiLU, and adds one gated shared expert. `read`
//! gives the first form and `readSoftmax` the second. `check` holds the expert rules of the
//! second form.

const std = @import("std");
const limits = @import("../../../core/limits.zig");
const metadata = @import("../metadata.zig");

const Dim = metadata.Dim;
const Error = metadata.Error;
const MetadataReader = metadata.MetadataReader;
const pk = metadata.pk;
const refuse = metadata.refuse;

// -- types ------------------------------------------------------------------

/// The mixture-of-experts values of a card.
pub const MoeParams = struct {
    /// Experts of each layer, `expert_count`.
    experts: u32,
    /// Experts that one row selects, `expert_used_count`.
    experts_used: u32,
    /// Outputs of the gate half and of the up half of one expert, `expert_feed_forward_length`.
    expert_ffn: u32,
    /// The factor of the route weights, `expert_weights_scale`. The softmax form holds 1.
    weights_scale: f32,
    /// The tanh clip of the gate half in the SiTU activation, `activation.situ_beta`. Only the
    /// SiTU form reads it.
    situ_beta: f32,
    /// The tanh clip of the up half in the SiTU activation, `activation.situ_linear_beta`. Only
    /// the SiTU form reads it.
    situ_linear_beta: f32,
    /// The function of the router logits that gives the route probabilities.
    router: Router = .sigmoid,
    /// The activation between the gate half and the up half of an expert.
    activation: Activation = .situ,
    /// Outputs of the gate and up halves of the shared expert,
    /// `expert_shared_feed_forward_length`. 0: the layer holds no shared expert.
    shared_ffn: u32 = 0,
};

/// The router of a layer: a sigmoid with a selection bias (`moe.routeTopK`), or a softmax over
/// every expert (`moe.routeTopKSoftmax`).
pub const Router = enum { sigmoid, softmax };

/// The expert activation: SiTU with the two clips, or SiLU of the gate times the up half.
pub const Activation = enum { situ, silu };

// -- api --------------------------------------------------------------------

/// The expert values under `prefix` in the sigmoid and SiTU form. The expert width can be an
/// array of one value per block.
pub fn read(meta: MetadataReader, prefix: []const u8, block_count: u32) Error!MoeParams {
    var kb: [96]u8 = undefined;
    return .{
        .experts = try meta.int(pk(&kb, prefix, ".expert_count")),
        .experts_used = try meta.int(pk(&kb, prefix, ".expert_used_count")),
        .expert_ffn = try meta.uniformInt(
            pk(&kb, prefix, ".expert_feed_forward_length"),
            block_count,
        ),
        .weights_scale = try meta.float(pk(&kb, prefix, ".expert_weights_scale")),
        .situ_beta = try meta.float(pk(&kb, prefix, ".activation.situ_beta")),
        .situ_linear_beta = try meta.float(pk(&kb, prefix, ".activation.situ_linear_beta")),
    };
}

/// The expert values under `prefix` in the softmax and SiLU form, with one shared expert. The
/// definition renormalizes the picks and applies no factor, so the route factor is 1.
pub fn readSoftmax(meta: MetadataReader, prefix: []const u8, block_count: u32) Error!MoeParams {
    var kb: [96]u8 = undefined;
    return .{
        .experts = try meta.int(pk(&kb, prefix, ".expert_count")),
        .experts_used = try meta.int(pk(&kb, prefix, ".expert_used_count")),
        .expert_ffn = try meta.uniformInt(
            pk(&kb, prefix, ".expert_feed_forward_length"),
            block_count,
        ),
        .weights_scale = 1.0,
        .situ_beta = 0,
        .situ_linear_beta = 0,
        .router = .softmax,
        .activation = .silu,
        .shared_ffn = try meta.int(pk(&kb, prefix, ".expert_shared_feed_forward_length")),
    };
}

/// The expert rules of the softmax form: each count sizes a buffer, the router keeps its picks
/// on the stack, and the picks come from the experts of the layer.
pub fn check(moe: MoeParams, file: []const u8, comptime refusal_level: std.log.Level) Error!void {
    std.debug.assert(moe.router == .softmax);
    std.debug.assert(moe.activation == .silu);

    const counts = [_]Dim{
        .{ .key = "expert_count", .value = moe.experts },
        .{ .key = "expert_used_count", .value = moe.experts_used },
        .{ .key = "expert_feed_forward_length", .value = moe.expert_ffn },
        .{ .key = "expert_shared_feed_forward_length", .value = moe.shared_ffn },
    };
    for (counts) |c| {
        if (c.value != 0) continue;

        refuse(refusal_level, "{s}: the card value {s} is 0", .{ file, c.key });
        return error.BadKeyValue;
    }

    const caps = [_]struct { key: []const u8, value: u32, max: u32 }{
        .{ .key = "expert_count", .value = moe.experts, .max = limits.moe_experts_max },
        .{ .key = "expert_used_count", .value = moe.experts_used, .max = limits.moe_used_max },
        .{
            .key = "expert_feed_forward_length",
            .value = moe.expert_ffn,
            .max = limits.moe_expert_ffn_max,
        },
        .{
            .key = "expert_shared_feed_forward_length",
            .value = moe.shared_ffn,
            .max = limits.moe_expert_ffn_max,
        },
    };
    for (caps) |c| {
        if (c.value <= c.max) continue;

        refuse(refusal_level, "{s}: the card value {s} is {d}, past the limit of {d}", .{
            file, c.key, c.value, c.max,
        });
        return error.BadKeyValue;
    }

    if (moe.experts_used > moe.experts) {
        refuse(
            refusal_level,
            "{s}: the card value expert_used_count {d} passes expert_count {d}",
            .{ file, moe.experts_used, moe.experts },
        );
        return error.BadKeyValue;
    }

    std.debug.assert(moe.experts_used >= 1);
    std.debug.assert(moe.experts_used <= limits.moe_used_max);
}
