//! The KV budget planner: byte budgets in, `n_slots x window` out, and the layer split that puts
//! each layer on the host or the GPU. One arithmetic serves both the plan and the preflight, and
//! any caller can replay it in a test. This file is the table of contents: it re-exports the
//! public names of `kv_budget/`.
//!
//! Modes. Mode A takes a VRAM byte budget X. Alone, X holds slots at the resolved window. With a
//! slot count beside it (`--vram-slots`), the count is pinned and the window follows the budget.
//! Mode B has no budget: the caller's structure passes through and the window is the serve
//! default.
//!
//! Files. Each file holds one concept, and its tests sit beside it:
//! - `slot_cost.zig`: what one KV slot costs, for the whole model and per layer.
//! - `kv_plan.zig`: the slot plan, its caps, its request, its windows, and the RAM budget division.
//! - `layer_split.zig`: the layer split planner and the host RAM plan of a layer split.
//! - `swap_stage.zig`: the stage size, the chunk walk, and the copy clip.
//! - `plan_text.zig`: the printed text of plans and refusals, and the buffer ceilings.
//! - `test_anchors.zig`: the test fixtures that more than one file reads.
//!
//! Import order. The production imports point one way: `swap_stage` and `slot_cost`, then
//! `kv_plan`, then `layer_split`, then `plan_text`.

const swap_stage = @import("kv_budget/swap_stage.zig");
const slot_cost = @import("kv_budget/slot_cost.zig");
const kv_plan = @import("kv_budget/kv_plan.zig");
const test_anchors = @import("kv_budget/test_anchors.zig");
const layer_split = @import("kv_budget/layer_split.zig");
const plan_text = @import("kv_budget/plan_text.zig");

// -- api --------------------------------------------------------------------

// The swap stage size, the chunk walk, and the copy clip.
pub const ChunkWalk = swap_stage.ChunkWalk;
pub const stageBytes = swap_stage.stageBytes;
pub const assertStageCap = swap_stage.assertStageCap;
pub const clipCopies = swap_stage.clipCopies;

// The cost of one KV slot.
pub const KvCostModel = slot_cost.KvCostModel;
pub const KvShape = slot_cost.KvShape;
pub const KvCostVector = slot_cost.KvCostVector;
pub const KvStructure = slot_cost.KvStructure;
pub const costModel = slot_cost.costModel;
pub const slotSpanBytes = slot_cost.slotSpanBytes;
pub const perSlotBytes = slot_cost.perSlotBytes;
pub const max_kv_bytes_per_token = slot_cost.max_kv_bytes_per_token;

// The slot plan, its caps, its request, and its windows.
pub const Caps = kv_plan.Caps;
pub const Request = kv_plan.Request;
pub const KvPlan = kv_plan.KvPlan;
pub const kvPlan = kv_plan.kvPlan;
pub const pinned = kv_plan.pinned;
pub const planFits = kv_plan.planFits;
pub const slotSize = kv_plan.slotSize;
pub const defaultWindow = kv_plan.defaultWindow;
pub const defaultWindows = kv_plan.defaultWindows;
pub const defaultWindowsOf = kv_plan.defaultWindowsOf;
pub const fitWindow = kv_plan.fitWindow;
pub const largestFittingWindow = kv_plan.largestFittingWindow;
pub const windowCeil = kv_plan.windowCeil;
pub const derivedX = kv_plan.derivedX;

// The layer split planner and the host RAM plan.
pub const LayerSplit = layer_split.LayerSplit;
pub const GpuLayers = layer_split.GpuLayers;
pub const HostRequest = layer_split.HostRequest;
pub const DraftCost = layer_split.DraftCost;
pub const RamRefusal = layer_split.RamRefusal;
pub const BlobTier = layer_split.BlobTier;
pub const RamPlan = layer_split.RamPlan;
pub const BlobRefusal = layer_split.BlobRefusal;
pub const planLayerSplit = layer_split.planLayerSplit;
pub const layerSplitNeed = layer_split.layerSplitNeed;
pub const planRam = layer_split.planRam;
pub const ramRefusal = layer_split.ramRefusal;
pub const blobRefusal = layer_split.blobRefusal;

// The printed text and its buffer ceilings.
pub const blob_refusal_text_max = plan_text.blob_refusal_text_max;
pub const ram_refusal_text_max = plan_text.ram_refusal_text_max;
pub const layer_split_text_max = plan_text.layer_split_text_max;
pub const layer_split_ledger_text_max = plan_text.layer_split_ledger_text_max;
pub const vram_refusal_text_max = plan_text.vram_refusal_text_max;
pub const formatBlobRefusal = plan_text.formatBlobRefusal;
pub const formatRamRefusal = plan_text.formatRamRefusal;
pub const formatLayerSplit = plan_text.formatLayerSplit;
pub const formatLedger = plan_text.formatLedger;
pub const formatVramRefusal = plan_text.formatVramRefusal;

// -- tests ------------------------------------------------------------------

test {
    _ = swap_stage;
    _ = slot_cost;
    _ = kv_plan;
    _ = test_anchors;
    _ = layer_split;
    _ = plan_text;
}
