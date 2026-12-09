//! Role. The mixture-of-experts values of a card: the expert count, the experts of one row, the
//! expert width, the route factor, and the two clips of the activation. The read takes the key
//! prefix, so each family with experts reads its own keys through this file.

const metadata = @import("../metadata.zig");

const Error = metadata.Error;
const MetadataReader = metadata.MetadataReader;
const pk = metadata.pk;

// -- types ------------------------------------------------------------------

/// The mixture-of-experts values of an Inkling-2 card.
pub const MoeParams = struct {
    /// Experts of each layer, `expert_count`.
    experts: u32,
    /// Experts that one row selects, `expert_used_count`.
    experts_used: u32,
    /// Outputs of the gate half and of the up half of one expert, `expert_feed_forward_length`.
    expert_ffn: u32,
    /// The factor of the route weights, `expert_weights_scale`.
    weights_scale: f32,
    /// The tanh clip of the gate half in the SiTU activation, `activation.situ_beta`.
    situ_beta: f32,
    /// The tanh clip of the up half in the SiTU activation, `activation.situ_linear_beta`.
    situ_linear_beta: f32,
};

// -- api --------------------------------------------------------------------

/// The expert values under `prefix`. The expert width can be an array of one value per block.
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
