//! The op backend of the CPU runners. The runner, its layer kernels, and the batched-linear
//! dispatch read the same module from here, so the three cannot select different backends.
//!
//! Comptime. `cpu_ops_simd_pf` and `cpu_ops_simd` pick the SIMD modules, and the naive module
//! serves a build with neither. A build never reads the modules it does not pick.

const build_options = @import("build_options");

// -- constants --------------------------------------------------------------

/// The module that `-Dops-backend` resolved. A GPU build takes the CPU variant that the build
/// resolved.
pub const ops = if (build_options.cpu_ops_simd_pf)
    @import("../ops/simd_pf.zig")
else if (build_options.cpu_ops_simd)
    @import("../ops/simd.zig")
else
    @import("../ops/naive.zig");

/// The suffix that names `ops` in the provenance tag of a cache blob, because the backends differ
/// in their bits. The default `simd_pf` adds nothing, so its tag keeps the shipped literal.
pub const tag_suffix: []const u8 = if (build_options.cpu_ops_simd_pf)
    ""
else if (build_options.cpu_ops_simd)
    "-simd"
else
    "-naive";
