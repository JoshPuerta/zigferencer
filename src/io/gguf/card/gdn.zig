//! Role. The Gated-DeltaNet values of a card: the read of the `<prefix>.ssm.*` keys, and the rules
//! that the GDN kernels and the state planner need. The prefix is the architecture string of the
//! file, so each family with GDN layers reads its own keys through this file.

const std = @import("std");
const limits = @import("../../../core/limits.zig");
const metadata = @import("../metadata.zig");

const CardDims = metadata.CardDims;
const Error = metadata.Error;
const MetadataReader = metadata.MetadataReader;
const cardProduct = metadata.cardProduct;
const pk = metadata.pk;
const refuse = metadata.refuse;

// -- types ------------------------------------------------------------------

/// Gated-DeltaNet (linear-attention) parameters, under `<arch>.ssm.*`. Present for `.qwen35` and
/// `.qwen4exp`.
pub const GdnParams = struct {
    /// Causal depthwise conv kernel width over the q|k|v channels (= 4).
    conv_kernel: u32,
    /// Per-head recurrent state dimension d (= 128), the GDN "head_dim".
    state_size: u32,
    /// Number of GDN heads (= 16 on the 2B).
    group_count: u32,
    /// Width of v, z, and the readout: time_step_rank * state_size. The loader refuses another
    /// value, and only `inspect` reads it.
    inner_size: u32,
    /// Rank of the dt (time-step) projection feeding the decay gate (= 16).
    time_step_rank: u32,
    /// Every `full_attention_interval`-th layer is full softmax attention. The
    /// rest are GDN. Layer i is full iff (i+1) % interval == 0 (interval = 4).
    full_attention_interval: u32,

    /// True for the full-attention (softmax) layers, false for GDN layers. The rule holds for the
    /// trunk layers only, and the card counts no next-token block in `n_layers`.
    pub fn isFullAttention(self: GdnParams, layer: u32) bool {
        return (layer + 1) % self.full_attention_interval == 0;
    }
};

// -- api --------------------------------------------------------------------

/// The GDN values under `prefix`, the architecture string of the file.
pub fn read(meta: MetadataReader, prefix: []const u8) Error!GdnParams {
    var kb: [96]u8 = undefined;
    return .{
        .conv_kernel = try meta.int(pk(&kb, prefix, ".ssm.conv_kernel")),
        .state_size = try meta.int(pk(&kb, prefix, ".ssm.state_size")),
        .group_count = try meta.int(pk(&kb, prefix, ".ssm.group_count")),
        .inner_size = try meta.int(pk(&kb, prefix, ".ssm.inner_size")),
        .time_step_rank = try meta.int(pk(&kb, prefix, ".ssm.time_step_rank")),
        .full_attention_interval = try meta.int(pk(&kb, prefix, ".full_attention_interval")),
    };
}

/// The GDN rules of Qwen3.5 and Qwen4: the GDN state fits the scratch of the kernels, the conv
/// ring holds at least one past step, and every GDN width fits a u32.
pub fn check(
    card: CardDims,
    g: GdnParams,
    q_dim: u32,
    file: []const u8,
    comptime refusal_level: std.log.Level,
) Error!void {
    std.debug.assert(card.arch == .qwen35 or card.arch == .qwen4exp);
    std.debug.assert(q_dim >= 1);

    if (g.state_size > limits.gdn_head_dim) {
        refuse(
            refusal_level,
            "{s}: the GDN state size {d} passes the limit of {d}",
            .{ file, g.state_size, limits.gdn_head_dim },
        );
        return error.BadKeyValue;
    }
    if (g.conv_kernel < 2) {
        refuse(
            refusal_level,
            "{s}: the GDN conv kernel {d} is less than 2",
            .{ file, g.conv_kernel },
        );
        return error.BadKeyValue;
    }

    // The q projection interleaves q and the attention gate per head.
    _ = try cardProduct(file, refusal_level, "2 * head_count * key_length", .{ 2, q_dim });
    const key_dim = try cardProduct(file, refusal_level, "group_count * state_size", .{
        g.group_count, g.state_size,
    });
    const value_dim = try cardProduct(file, refusal_level, "time_step_rank * state_size", .{
        g.time_step_rank, g.state_size,
    });
    if (g.inner_size != value_dim) {
        refuse(
            refusal_level,
            "{s}: the GDN inner size {d} differs from time_step_rank * state_size, {d}",
            .{ file, g.inner_size, value_dim },
        );
        return error.BadKeyValue;
    }

    // Each key head serves a whole tile of value heads. The zero check ran before this one.
    std.debug.assert(g.group_count >= 1);
    if (g.time_step_rank % g.group_count != 0) {
        refuse(
            refusal_level,
            "{s}: the GDN value heads {d} do not split into groups over {d} key heads",
            .{ file, g.time_step_rank, g.group_count },
        );
        return error.BadKeyValue;
    }

    const qkv_wide = 2 * @as(u64, key_dim) + value_dim;
    const qkv = std.math.cast(u32, qkv_wide) orelse {
        refuse(
            refusal_level,
            "{s}: the GDN qkv width {d} passes 32 bits",
            .{ file, qkv_wide },
        );
        return error.BadKeyValue;
    };
    const state = try cardProduct(file, refusal_level, "time_step_rank * state_size^2", .{
        value_dim, g.state_size,
    });
    const conv = try cardProduct(file, refusal_level, "(conv_kernel - 1) * qkv width", .{
        g.conv_kernel - 1, qkv,
    });

    // The planner sizes the GDN state of one slot under the two ceilings of `limits.zig`.
    const layer_bytes = slotStateBytes(g);
    std.debug.assert(layer_bytes == (@as(u64, state) + conv) * @sizeOf(f32));
    const n_gdn: u64 = card.n_layers - card.n_layers / g.full_attention_interval;
    if (layer_bytes > limits.max_fixed_state_bytes_per_layer or
        n_gdn * layer_bytes > limits.max_fixed_state_bytes)
    {
        refuse(
            refusal_level,
            "{s}: the GDN state of one slot is {d} bytes on each of {d} layers, past the " ++
                "limits of {d} bytes a layer and {d} bytes in all",
            .{
                file,
                layer_bytes,
                n_gdn,
                limits.max_fixed_state_bytes_per_layer,
                limits.max_fixed_state_bytes,
            },
        );
        return error.BadKeyValue;
    }
}

/// The f32 bytes of the recurrent state and the conv ring of one GDN layer and slot. `check`
/// refuses a card with a term past 32 bits first, so the sum fits 64 bits.
pub fn slotStateBytes(g: GdnParams) u64 {
    std.debug.assert(g.conv_kernel >= 1);
    std.debug.assert(g.state_size <= limits.gdn_head_dim);

    const key_dim: u64 = @as(u64, g.group_count) * g.state_size;
    const value_dim: u64 = @as(u64, g.time_step_rank) * g.state_size;
    const state: u64 = value_dim * g.state_size;
    const conv: u64 = @as(u64, g.conv_kernel - 1) * (2 * key_dim + value_dim);
    return (state + conv) * @sizeOf(f32);
}
