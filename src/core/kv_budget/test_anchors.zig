//! The test fixtures that more than one planner file reads: the Llama-3.1-8B caps and cost model,
//! the Qwen3.5-2B and Inkling-2-Mini cost vectors, and the KV structure of the RAM anchors. Only
//! tests read these names.

const slot_cost = @import("slot_cost.zig");
const kv_plan = @import("kv_plan.zig");

const KvCostModel = slot_cost.KvCostModel;
const KvCostVector = slot_cost.KvCostVector;
const KvStructure = slot_cost.KvStructure;
const Caps = kv_plan.Caps;

// -- fixtures ---------------------------------------------------------------

// The default windows of Llama-3.1-8B at f32 KV: `134217728 / 262144 = 512` at the serve budget
// and `2147483648 / 262144 = 8192` at the run budget. The fixtures carry them at every dtype.
pub const llama_8b_serve_default: u32 = 512;
pub const llama_8b_default_ceil: u32 = 8192;

// A shared fixture: Llama-3.1-8B holds 2 * 32 layers * 1024 bytes * 4 = 262144
// KV bytes per token, and declares no fixed per-slot state.
pub const llama_8b_cost: KvCostModel = .{ .kv_bytes_per_token = 262_144 };

pub fn llama8bCaps(vram_free: u64) Caps {
    return .{
        .vram_free = vram_free,
        .weights = 0,
        .logits = 0,
        .model_ctx = 131_072,
        .serve_default = llama_8b_serve_default,
        .default_ceil = llama_8b_default_ceil,
    };
}

/// The Qwen3.5-2B shape as a synthetic vector: 24 layers at a full-attention
/// interval of 4, so layers 3, 7, 11, 15, 19, and 23 hold 4096 KV bytes a
/// token and the other 18 hold a 1122304-byte recurrent slab.
pub fn qwen2bCosts() KvCostVector {
    var costs = KvCostVector.uniform(24, 0);
    var i: u32 = 0;
    while (i < 24) : (i += 1) {
        if ((i + 1) % 4 == 0) {
            costs.set(i, 4_096, 0);
        } else {
            costs.set(i, 0, 1_122_304);
        }
    }

    return costs;
}

/// The Inkling-2-Mini vector at f16 KV: 24 layers, a core of layers 6 to 17 that runs 3 laps,
/// and global layers 5, 11, 17, and 23. A global visit holds a 4096-byte row pair a token and a
/// 79872-byte conv state. A window visit holds a ring of 1287 row pairs and a conv state.
pub fn inkling2MiniCosts() KvCostVector {
    var costs = KvCostVector.uniform(24, 0);
    var i: u32 = 0;
    while (i < 24) : (i += 1) {
        const visits: u64 = if (i >= 6 and i < 18) 3 else 1;
        if (i % 6 == 5) {
            costs.set(i, visits * 4_096, visits * 79_872);
        } else {
            costs.set(i, 0, visits * (1_287 * 4_096 + 79_872));
        }
    }

    return costs;
}

pub fn ramAnchorKv(window: u32) KvStructure {
    return .{ .n_slots = 1, .window = window, .costs = KvCostVector.uniform(32, 4_096) };
}
