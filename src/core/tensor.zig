//! An immutable tensor view, the boundary value modules pass to each other.
//!
//! Ownership. Storage (mmap, arena, scratch slab) lives outside, owned by the caller. Ops
//! never allocate, because the caller supplies the output buffer. `data` stays
//! a borrow (`[]const u8`) and allocation stays at the edges, so the kernels
//! compose with no hidden lifecycle and each op tests on its own.
//!
//! Layout. GGUF stores 2D weight shapes REVERSED vs PyTorch: a linear weight that is
//! PyTorch [out_features, in_features] arrives here as shape = [in, out].
//! Memory is row-major by output, so the linear kernels read w[j*in + k]
//! for output j, input k:
//!
//!   shape = [in, out]                 memory (row-major, by output)
//!                                       +------------------------------+
//!                           output 0 -> | w[0,0] w[0,1] ... w[0,in-1]  |
//!                           output 1 -> | w[1,0] w[1,1] ...            |
//!                                ...    |        (out outputs)         |
//!                                       +------------------------------+
//!
//! Rank. It is fixed at 4 (`limits.max_n_dims`). `data` is the raw byte view (use
//! `bytesAsSlice` for the f32 view of an f32 tensor).

const std = @import("std");
const dtype = @import("dtype.zig");
const limits = @import("limits.zig");

/// How the input of a matrix is rotated before its matmul. The loader sets it from the file.
pub const InputRotation = enum {
    none,
    /// The signs of the input width, then the block Hadamard transform.
    hadamard,
    /// The GDN value heads move from the tiled into the grouped order, then `hadamard`.
    hadamard_after_head_regroup,
};

pub const Tensor = struct {
    dtype: dtype.GgmlType,
    n_dims: u8,
    shape: [limits.max_n_dims]u32,
    /// Only `byte_stride[0]` has a meaning: the bytes of `shape[0]` elements: one output of a
    /// linear weight, or the embedding of one token. No reader uses the other entries.
    byte_stride: [limits.max_n_dims]u32,
    /// Caller-owned. Tensor never frees.
    data: []const u8,
    input_rotation: InputRotation = .none,

    /// Total element count (product of the active dims).
    pub fn numel(self: Tensor) usize {
        var n: usize = 1;
        for (self.shape[0..self.n_dims]) |d| {
            n *= d;
        }

        return n;
    }

    /// Bytes `data` must hold for this dtype and shape.
    pub fn bytesRequired(self: Tensor) usize {
        return dtype.bytesForNumel(self.dtype, self.numel());
    }

    /// Assert rank, positive dims, and that `data` is large enough.
    pub fn assertValid(self: Tensor) void {
        std.debug.assert(self.n_dims >= 1);
        std.debug.assert(self.n_dims <= limits.max_n_dims);

        for (self.shape[0..self.n_dims]) |d| {
            std.debug.assert(d > 0);
        }

        std.debug.assert(self.data.len >= self.bytesRequired());
    }
};

// -- tests ------------------------------------------------------------------
