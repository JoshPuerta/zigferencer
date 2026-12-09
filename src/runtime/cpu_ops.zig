//! The op backend of the CPU runners. The runner, its layer kernels, and the batched-linear
//! dispatch read the same module from here, so the three cannot select different backends.
//!
//! Comptime. `cpu_ops_simd_pf` and `cpu_ops_simd` pick the SIMD modules, and the naive module
//! serves a build with neither. The runners call the kernels of the picked module only.
//!
//! Backend surface. `backend_surface` lists the declarations that the engine reads from a
//! backend. Every build checks all three backend files against it, so a file that the build does
//! not pick still keeps the surface. The check reads the signatures and compiles no kernel body.
//! A unit test below compiles the bodies. `docs/extending.md` holds the same list, and
//! `tests/tidy_test.zig` compares the two.

const build_options = @import("build_options");
const naive = @import("../ops/naive.zig");
const simd = @import("../ops/simd.zig");
const simd_pf = @import("../ops/simd_pf.zig");
const surface = @import("../core/surface.zig");
const OpRequires = @import("../core/op_requires.zig").OpRequires;
const Tensor = @import("../core/tensor.zig").Tensor;
const HeadRange = @import("../ops/inkling.zig").HeadRange;
const gdn = @import("../ops/gdn.zig");

// -- constants --------------------------------------------------------------

/// The module that `-Dops-backend` resolved. A GPU build takes the CPU variant that the build
/// resolved.
pub const ops = if (build_options.cpu_ops_simd_pf)
    simd_pf
else if (build_options.cpu_ops_simd)
    simd
else
    naive;

/// The suffix that names `ops` in the provenance tag of a cache blob, because the backends differ
/// in their bits. The default `simd_pf` adds nothing, so its tag keeps the shipped literal.
pub const tag_suffix: []const u8 = if (build_options.cpu_ops_simd_pf)
    ""
else if (build_options.cpu_ops_simd)
    "-simd"
else
    "-naive";

/// The three CPU backends, in the order of `-Dops-backend`.
pub const backends = .{ naive, simd, simd_pf };

/// The declarations that the engine reads from a CPU backend, with their exact types. A new
/// weight format adds its two linears here. The engine calls the batch form alone, so the
/// single-row form is optional: the tests of a backend compare the batch form with it.
pub const backend_surface = [_]surface.Entry{
    // `cli/info` reads `requires` of every backend. `runtime/parallel` weighs its units by FLOPs.
    .{ .name = "requires", .Type = OpRequires },
    .{ .name = "swiglu_flops_per_element", .Type = u64 },
    .{ .name = "hadamard_flops_per_element", .Type = u64 },

    // The vector ops of a layer.
    .{ .name = "embedLookup", .Type = fn (Tensor, u32, usize, []f32) void },
    .{ .name = "rmsnorm", .Type = fn ([]const f32, []const f32, f32, []f32) void },
    .{ .name = "residualAdd", .Type = fn ([]const f32, []f32) void },
    .{ .name = "swiglu", .Type = fn ([]const f32, []const f32, []f32) void },
    .{ .name = "sigmoidGate", .Type = fn ([]const f32, []f32) void },
    .{ .name = "ropeHeads", .Type = fn (
        []f32,
        []f32,
        usize,
        u32,
        naive.RopeTable,
        naive.RopeStyle,
    ) void },
    .{ .name = "gdnStepKeyHead", .Type = fn (
        gdn.Dims,
        []f32,
        []const f32,
        []f32,
        gdn.Heads,
        usize,
    ) void },
    .{ .name = "hadamardRotateBlocks", .Type = fn ([]const f32, []f32, []const i32, u32) void },
    .{ .name = "hadamardUnrotateEmbedding", .Type = fn ([]f32, []const i32, u32) void },

    // Attention. The first argument is the element type of the KV cache, so the KV arguments
    // depend on it and the check reads them as `anytype`.
    .{ .name = "attentionPartTyped", .Type = fn (
        comptime type,
        []const f32,
        usize,
        usize,
        usize,
        usize,
        anytype,
        anytype,
        usize,
        usize,
        usize,
        []f32,
        usize,
    ) void },
    .{ .name = "attentionMerge", .Type = fn ([]const f32, usize, usize, usize, []f32) void },
    .{ .name = "attentionRowTyped", .Type = fn (
        comptime type,
        []const f32,
        usize,
        usize,
        anytype,
        anytype,
        usize,
        usize,
        []f32,
        []f32,
    ) void },
    .{ .name = "relBiasAttention", .Type = fn (comptime type, anytype, HeadRange, []f32) void },

    // The linears that `runtime/linear_dispatch` calls, one per weight format.
    .{ .name = "linearF32Batch", .Type = LinearBatch },
    .{ .name = "linearF32Q80Batch", .Type = LinearBatch },
    .{ .name = "linearF32Q40Batch", .Type = LinearBatch },
    .{ .name = "linearF32Q41Batch", .Type = LinearBatch },
    .{ .name = "linearF32Q20Batch", .Type = LinearBatch },
    .{ .name = "linearF32Q4KBatch", .Type = LinearBatch },
    .{ .name = "linearF32Q5KBatch", .Type = LinearBatch },
    .{ .name = "linearF32Q6KBatch", .Type = LinearBatch },
    .{ .name = "linearF32Iq2XxsBatch", .Type = LinearBatch },
    .{ .name = "linearF32Iq4NlBatch", .Type = LinearBatch },

    // The single-row linears.
    .{ .name = "linearF32", .Type = Linear, .presence = .optional },
    .{ .name = "linearF32Q80", .Type = Linear, .presence = .optional },
    .{ .name = "linearF32Q40", .Type = Linear, .presence = .optional },
    .{ .name = "linearF32Q41", .Type = Linear, .presence = .optional },
    .{ .name = "linearF32Q20", .Type = Linear, .presence = .optional },
    .{ .name = "linearF32Q4K", .Type = Linear, .presence = .optional },
    .{ .name = "linearF32Q5K", .Type = Linear, .presence = .optional },
    .{ .name = "linearF32Q6K", .Type = Linear, .presence = .optional },
    .{ .name = "linearF32Iq2Xxs", .Type = Linear, .presence = .optional },
    .{ .name = "linearF32Iq4Nl", .Type = Linear, .presence = .optional },
};

comptime {
    for (backends) |backend| {
        assertCpuBackend(backend);
    }
}

// -- types ------------------------------------------------------------------

/// A single-row linear: the input, the weight, and the output.
const Linear = fn ([]const f32, Tensor, []f32) void;

/// A batch linear: the inputs, the weight, the outputs, the batch rows, and the output stride.
const LinearBatch = fn ([]const f32, Tensor, []f32, usize, usize) void;

// -- api --------------------------------------------------------------------

/// Stop the build when the backend `B` lacks a required declaration of `backend_surface`, or when
/// a declaration of it has another type than the table states.
pub fn assertCpuBackend(comptime B: type) void {
    surface.check("CPU backend", B, &backend_surface);
}

// -- tests ------------------------------------------------------------------

test "every CPU backend compiles each kernel of its surface" {
    // The check reads signatures alone. A reference to each function compiles its body, so a
    // kernel of a backend that the build does not pick cannot rot. A generic kernel has no body
    // before its first call, and the tests of its own file call it.
    inline for (backends) |backend| {
        inline for (backend_surface) |entry| {
            const info = @typeInfo(entry.Type);
            const plain_fn = info == .@"fn" and !info.@"fn".is_generic;
            if (plain_fn and @hasDecl(backend, entry.name)) {
                _ = &@field(backend, entry.name);
            }
        }
    }
}
