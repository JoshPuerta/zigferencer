//! The head of a fused runner in the plane form: the planes of a Q6_K head over the logits rows of
//! a step, one dispatch for each chunk of at most `LinearHead.rows_max` rows, and the copy of each
//! chunk into the output stage.
//!
//! Chunks. The caller puts the rows that want logits at the front of the head input. The set of
//! chunk c binds the head input from row `c * LinearHead.rows_max`, and every chunk writes the
//! one logits buffer. So the dispatch of chunk c + 1 waits on the copy of chunk c, and a step of
//! two chunks or more needs whole chunks.

const std = @import("std");
const vk = @import("vulkan");

const kernels = @import("../../ops_vulkan/kernels.zig");
const fused_commands = @import("fused_commands.zig");

const assert = std.debug.assert;

// -- types ------------------------------------------------------------------

/// The buffers and the shape of the head of one runner. The values hold for every step.
pub const PlaneHead = struct {
    head: *const kernels.LinearHead,
    /// The set of each chunk, in chunk order.
    sets: []const vk.DescriptorSet,
    /// The logits of one chunk, which each dispatch writes.
    logits: vk.Buffer,
    /// The host-visible stage that takes the logits rows of the step back to back.
    stage_out: vk.Buffer,
    /// The inputs of a row.
    k: u32,
    /// The outputs of a row: the vocabulary.
    vocab: u32,
    /// The rows of each plane of the weight, at least `vocab`.
    weight_rows: u32,
    /// The rows of one chunk. A step of one chunk can take fewer than `LinearHead.rows_max`.
    chunk_rows: u32,
    /// The softcap of the file. The plain variant does not read it.
    cap: f32 = 1,
};

// -- api --------------------------------------------------------------------

/// Record the head over the first `rows` rows of the head input, then the copy of their logits to
/// the output stage. The caller records the barrier that makes the head input visible to a shader.
pub fn recordPlaneHead(vkd: vk.DeviceWrapper, cb: vk.CommandBuffer, h: PlaneHead, rows: u32) void {
    assert(rows >= 1);
    assert(h.chunk_rows >= 1);
    assert(h.chunk_rows <= kernels.LinearHead.rows_max);
    assert(h.weight_rows >= h.vocab);
    assert(rows <= h.sets.len * h.chunk_rows);

    const vocab_bytes = 4 * @as(u64, h.vocab);
    var done: u32 = 0;
    var chunk: u32 = 0;
    while (done < rows) : (chunk += 1) {
        assert(chunk < h.sets.len);
        // The sets bind chunk c at row c * rows_max, so a second chunk needs full chunks.
        if (chunk > 0) assert(h.chunk_rows == kernels.LinearHead.rows_max);
        const n = @min(rows - done, h.chunk_rows);
        h.head.recordInto(cb, h.sets[chunk], .{
            .k = h.k,
            .n = h.vocab,
            .weight_rows = h.weight_rows,
            .rows = n,
            .cap = h.cap,
        });
        fused_commands.barrierShaderToTransfer(vkd, cb);
        fused_commands.copyDeviceToDevice(
            vkd,
            cb,
            h.logits,
            0,
            h.stage_out,
            done * vocab_bytes,
            n * vocab_bytes,
        );
        done += n;
        // The next chunk writes the logits buffer that this copy reads.
        if (done < rows) {
            fused_commands.barrierTransferToShader(vkd, cb);
        }
    }

    assert(done == rows);
}
