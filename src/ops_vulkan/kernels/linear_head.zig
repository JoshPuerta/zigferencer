//! The Q6_K head of the Inkling-2 files: the span matvec of `linear_q6_k_span.comp` over the
//! planes of a Q6_K weight, with the softcap of the file in the store.
//!
//! Rows. One dispatch takes the 1 to `rows_max` rows of a step. The k segments come from k and n
//! alone, so each row gets the bits of a one-row dispatch.
//!
//! Outputs. The head reads the first `n` rows of the weight. A file can hold more weight rows
//! than its vocabulary, and the rows past `n` take no read.

const std = @import("std");
const vk = @import("vulkan");
const limits = @import("../../core/limits.zig");
const core_log = @import("../../core/utils/log.zig");
const time = @import("../../core/utils/time.zig");
const op_requires = @import("../../core/op_requires.zig");
const vulkan_ctx = @import("../vulkan_ctx.zig");

const spirv = @import("spirv.zig");
const Pipeline = @import("pipeline.zig").Pipeline;
const max_workgroups_x = @import("pipeline.zig").max_workgroups_x;
const PlaneWeight = @import("planes.zig").PlaneWeight;
const moe = @import("moe.zig");
const Staged = moe.Staged;

// -- constants --------------------------------------------------------------

/// The bindings of the kernel: the input, the d, ql, qh, and scale planes, and the output.
const bindings = 6;

/// The values of one Q6_K block.
const block_values = 256;

// -- types ------------------------------------------------------------------

/// The Q6_K head matvec, with one pipeline per row count.
pub const LinearHead = struct {
    ctx: *const vulkan_ctx.Context,
    variant: Variant,
    /// The pipeline of each row count, one row first.
    pipelines: [rows_max]Pipeline,
    /// The build time of each pipeline in nanoseconds, one row first.
    build_ns: [rows_max]u64,

    pub const rows_max: u32 = limits.span_rows_max;

    /// The SPIR-V of one store form at each row count, and its bound.
    pub const Variant = struct {
        capped: bool,
        spvs: [rows_max][]align(@alignOf(u32)) const u8,
        tolerance: op_requires.Tolerance,

        /// The raw sums. The tests hold each output within this share of the largest output of
        /// the f64 sum of the file weights.
        pub const plain: Variant = .{
            .capped = false,
            .spvs = .{
                &spirv.linear_q6_k_span_rows1_spv, &spirv.linear_q6_k_span_rows2_spv,
                &spirv.linear_q6_k_span_rows3_spv, &spirv.linear_q6_k_span_rows4_spv,
                &spirv.linear_q6_k_span_rows5_spv, &spirv.linear_q6_k_span_rows6_spv,
                &spirv.linear_q6_k_span_rows7_spv, &spirv.linear_q6_k_span_rows8_spv,
            },
            .tolerance = .{ .relative = 1e-5 },
        };

        /// The sums through `cap * tanh(z / cap)`. The tests hold each output within this share
        /// of `max(cap, largest |z|)` of `inkling.softcap` over the f64 sums. The slope of tanh
        /// is at most 1, so the sum error passes through, and the device tanh adds its own.
        pub const softcap: Variant = .{
            .capped = true,
            .spvs = .{
                &spirv.linear_q6_k_softcap_rows1_spv, &spirv.linear_q6_k_softcap_rows2_spv,
                &spirv.linear_q6_k_softcap_rows3_spv, &spirv.linear_q6_k_softcap_rows4_spv,
                &spirv.linear_q6_k_softcap_rows5_spv, &spirv.linear_q6_k_softcap_rows6_spv,
                &spirv.linear_q6_k_softcap_rows7_spv, &spirv.linear_q6_k_softcap_rows8_spv,
            },
            .tolerance = .{ .relative = 1e-5 },
        };
    };

    /// The shape of one dispatch.
    pub const Shape = struct {
        /// The width of an input row and of a weight row, a multiple of 256.
        k: u32,
        /// The outputs of a row: the first `n` rows of the weight.
        n: u32,
        /// The rows of the weight. The views of the planes hold this many rows.
        weight_rows: u32,
        /// The rows of the step, 1 to `rows_max`.
        rows: u32,
        /// The softcap of the file. The plain variant does not read it.
        cap: f32 = 1,

        /// The k segments of the matrix: a function of k and n alone.
        pub fn segments(shape: Shape) u32 {
            return limits.spanSegments(shape.k, shape.n);
        }
    };

    /// Must match the `Params` block of `linear_q6_k_span.comp`.
    const PushConsts = extern struct { k: u32, n: u32, segments: u32, cap: f32 };

    pub const InitError = Pipeline.InitError;

    /// The target needs of the form at `variant`.
    pub fn requires(variant: Variant) op_requires.OpRequires {
        return .{ .arch = .any, .runtime = .vulkan, .tolerance = variant.tolerance };
    }

    pub fn init(ctx: *const vulkan_ctx.Context, variant: Variant) InitError!LinearHead {
        var pipelines: [rows_max]Pipeline = undefined; // each entry written by the loop below
        var build_ns: [rows_max]u64 = undefined; // each entry written by the loop below
        var built: u32 = 0;
        errdefer for (pipelines[0..built]) |*p| {
            p.deinit(ctx);
        };
        while (built < rows_max) : (built += 1) {
            const t0 = core_log.now();
            pipelines[built] = try Pipeline.init(
                ctx,
                variant.spvs[built],
                bindings,
                @sizeOf(PushConsts),
            );
            build_ns[built] = time.rawElapsedNs(t0, core_log.now());
        }

        return .{
            .ctx = ctx,
            .variant = variant,
            .pipelines = pipelines,
            .build_ns = build_ns,
        };
    }

    pub fn deinit(self: *LinearHead) void {
        for (&self.pipelines) |*p| {
            p.deinit(self.ctx);
        }
    }

    /// The set layout that each pipeline of the kernel shares.
    pub fn setLayout(self: *const LinearHead) vk.DescriptorSetLayout {
        return self.pipelines[0].set_layout;
    }

    /// Record one dispatch for the rows of a step. The caller binds the set in the order of the
    /// shader header, inserts the barriers, and owns the buffer extents: `rows * k` inputs,
    /// `weight_rows` rows in each plane, and `rows * n` outputs.
    pub fn recordInto(
        self: *const LinearHead,
        cb: vk.CommandBuffer,
        set: vk.DescriptorSet,
        shape: Shape,
    ) void {
        assertShape(self.variant, shape);

        const segments = shape.segments();
        const grid = limits.reduceGrid(limits.spanGroups(shape.n, segments));
        std.debug.assert(grid.x <= max_workgroups_x);
        std.debug.assert(grid.y <= max_workgroups_x);

        const pc: PushConsts = .{
            .k = shape.k,
            .n = shape.n,
            .segments = segments,
            .cap = shape.cap,
        };
        const pipeline = &self.pipelines[shape.rows - 1];
        moe.recordPipeline(self.ctx, cb, pipeline, set, std.mem.asBytes(&pc));
        self.ctx.vkd.cmdDispatch(cb, grid.x, grid.y, 1);
    }

    /// Run one dispatch on host data and wait. `input` holds `shape.rows` rows, and `out` gets
    /// `shape.rows` rows of `shape.n` outputs. For the per-op tests.
    pub fn runOneShot(
        self: *const LinearHead,
        weight: *const PlaneWeight,
        input: []const f32,
        shape: Shape,
        out: []f32,
    ) !void {
        assertShape(self.variant, shape);
        if (weight.form != .q6_k) return error.WeightFormMismatch;
        if (weight.in_features != shape.k) return error.InputShapeMismatch;
        if (weight.rows != shape.weight_rows) return error.InputShapeMismatch;
        if (input.len != @as(usize, shape.rows) * shape.k) return error.InputShapeMismatch;
        if (out.len != @as(usize, shape.rows) * shape.n) return error.OutputShapeMismatch;

        var staged: [bindings]Staged = undefined; // each entry written below
        staged[0] = .{ .host = .{ .in = std.mem.sliceAsBytes(input) } };
        for (0..4) |i| {
            staged[1 + i] = .{ .device = weight.plane(i) };
        }
        const out_bytes = std.mem.sliceAsBytes(out);
        staged[5] = .{ .host = .{ .in = out_bytes, .out = out_bytes } };

        const pipeline = &self.pipelines[shape.rows - 1];
        try moe.dispatchStaged(self.ctx, pipeline, &staged, self, shape);
    }
};

// -- helpers ----------------------------------------------------------------

/// The bounds of every push constant that the shader indexes with. A plane index, an input
/// index, and an output index each stay below 2^31.
fn assertShape(variant: LinearHead.Variant, shape: LinearHead.Shape) void {
    std.debug.assert(shape.k >= block_values);
    std.debug.assert(shape.k % block_values == 0);
    std.debug.assert(shape.n >= 1);
    std.debug.assert(shape.n <= shape.weight_rows);
    std.debug.assert(shape.n <= limits.max_vocab);
    std.debug.assert(shape.rows >= 1);
    std.debug.assert(shape.rows <= LinearHead.rows_max);
    // The ql plane holds the most words of a row: k / 8.
    std.debug.assert(@as(u64, shape.weight_rows) * (shape.k / 8) <= limits.max_kv_index_elems);
    std.debug.assert(@as(u64, shape.rows) * (shape.k / 4) <= limits.max_kv_index_elems);
    std.debug.assert(@as(u64, shape.rows) * shape.n <= limits.max_kv_index_elems);
    if (variant.capped) {
        std.debug.assert(std.math.isFinite(shape.cap));
        std.debug.assert(shape.cap > 0);
    }
}
