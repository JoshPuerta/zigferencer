//! The grouped span linears of the expert layers: one dispatch runs every (expert, pair) of a
//! step over the span map of `span_body.glsl`.
//!
//! Grid. The x axis walks the output groups of one expert matrix, and the y axis walks the group
//! slots of the step: slot s takes the expert at `used[1 + s]` and its pairs at
//! `order[offsets[e] ..]`. A slot past the used count exits. So the host needs no readback of the
//! routes, and the y axis takes `min(experts, pairs)` slots.
//!
//! Rows. The pairs of one expert run in chunks of R rows, with R the blob of the dispatch. An
//! expert holds at most one pair per step row, so R is the step rows, at most `rows_max`, except
//! under the block unit rule below. Each pair sums as a row alone, and the k segments come from
//! the matrix shape and the picks per row, so a pair has the bits of a step of one row.
//!
//! Block units. The blobs of 1 and of `rows_max` rows of a Q4_K or Q5_K quant step the vec4s L
//! and L + 32 of a block together. They add in the order of the other chunk blobs only when each k
//! segment holds whole blocks. A step of another shape runs the blob of 2 rows or of
//! `rows_max - 1` rows, so no segment count and no bit moves.
//!
//! Sets. A workgroup walks `Shape.sets` adjacent output sets of its slot. At decode a slot holds
//! one pair and k is short, so a workgroup of one set spends most of its time on the slot, the
//! offsets, the pairs, and the decode table. A workgroup of more sets runs those loads once for
//! all of its sets.
//!
//! Frames. A frame quant reads the weights of an expert through the frame table of its layer:
//! `table[0]` holds the device frames D, and `table[1 + e]` holds the frame f of expert e. Frame
//! f < D is index f of the device part, and frame f >= D is index f - D of the host part. Each
//! part holds one expert at `index * stride`, so the kernel keeps the address arithmetic and the
//! add order of the resident form, and an output has the same bits for every table. The
//! bindings of the resident form keep their numbers. The host parts and the table follow them.
//!
//! Input form. A q8 quant reads its input rows in the row layout of `ops/q8_input.zig`, and it
//! exists only in a `-Dmatmul-input=q8` build. It sums at `q8_segments` segments for every shape,
//! so its bits are a function of k alone and equal `q8_input.linearIq2XxsQ8` at that count.

const std = @import("std");
const vk = @import("vulkan");
const limits = @import("../../core/limits.zig");
const core_log = @import("../../core/utils/log.zig");
const time = @import("../../core/utils/time.zig");
const op_requires = @import("../../core/op_requires.zig");
const quant_decode = @import("../../ops/quant_decode.zig");
const q8_input = @import("../../ops/q8_input.zig");
const vulkan_ctx = @import("../vulkan_ctx.zig");

const spirv = @import("spirv.zig");
const Pipeline = @import("pipeline.zig").Pipeline;
const max_workgroups_x = @import("pipeline.zig").max_workgroups_x;
const HostBuffer = @import("memory.zig").HostBuffer;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;
const Copy = @import("submit.zig").Copy;
const runStagingCopies = @import("submit.zig").runStagingCopies;
const Q80Weight = @import("weights.zig").Q80Weight;
const PlaneWeight = @import("planes.zig").PlaneWeight;
const PlaneForm = @import("planes.zig").PlaneForm;
const planes_max = @import("planes.zig").planes_max;
const moe = @import("moe.zig");
const Staged = moe.Staged;

// -- types ------------------------------------------------------------------

/// The grouped span linear of one weight quant, with one pipeline per chunk row count.
pub const LinearGroup = struct {
    ctx: *const vulkan_ctx.Context,
    quant: Quant,
    /// The pipeline of each chunk row count, one row first.
    pipelines: [rows_max]Pipeline,
    /// The build time of each pipeline in nanoseconds, one row first.
    build_ns: [rows_max]u64,
    /// The decode table of the quant in device memory: the IQ2_XXS grid or the IQ4_NL levels.
    table: DeviceBuffer,

    pub const rows_max: u32 = limits.span_rows_max;

    /// The k segments of every q8 quant. One wave sums an output, so the tree has 5 levels. The
    /// device study of the gate-up measured one segment faster than two at decode.
    pub const q8_segments: u32 = 1;

    /// The bindings of the widest kernel: the Q6_K frame form.
    pub const bindings_max = moe.staged_bindings_max;

    comptime {
        const quants = [_]Quant{
            .q2_0,               .iq4_nl,        .iq2_xxs,             .iq2_xxs_situ,
            .q2_0_frames,        .iq4_nl_frames, .iq2_xxs_situ_frames, .q4_k_swiglu_frames,
            .q5_k_swiglu_frames, .q5_k_frames,   .q6_k_frames,
        };
        const q8_quants = if (q8_input.build_form == .q8)
            [_]Quant{ .iq2_xxs_q8, .iq2_xxs_q8_situ }
        else
            [_]Quant{};
        for (quants ++ q8_quants) |quant| {
            std.debug.assert(quant.bindings() <= bindings_max);
            std.debug.assert(quant.weightViews() <= FrameWeight.parts_max);
            // A K-quant expert runs the frame form alone: a file that fits takes D = E.
            if (quant.isKQuant()) std.debug.assert(quant.frames);
        }
        std.debug.assert(Quant.q6_k_frames.bindings() == bindings_max);
    }

    /// The SPIR-V of one quant at each chunk row count, its bindings, and its bound against the
    /// f64 sum of the file weights.
    pub const Quant = struct {
        kind: Kind,
        /// The frame form: the kernel finds each expert through a frame table.
        frames: bool = false,
        /// The input form of the kernel. A q8 quant exists only in a q8 build.
        input: q8_input.Form = .f32,
        spvs: [rows_max][]align(@alignOf(u32)) const u8,
        tolerance: op_requires.Tolerance,

        /// The weight format and the store. A SwiGLU kind reads an expert matrix of the gate
        /// outputs, then the up outputs, and stores `silu(gate) * up`.
        pub const Kind = enum {
            q2_0,
            iq4_nl,
            iq2_xxs,
            iq2_xxs_situ,
            q4_k_swiglu,
            q5_k_swiglu,
            q5_k,
            q6_k,
        };

        /// The expert down linear of the Q2_0 layers.
        pub const q2_0: Quant = .{
            .kind = .q2_0,
            .spvs = .{
                &spirv.linear_q2_0_group_rows1_spv, &spirv.linear_q2_0_group_rows2_spv,
                &spirv.linear_q2_0_group_rows3_spv, &spirv.linear_q2_0_group_rows4_spv,
                &spirv.linear_q2_0_group_rows5_spv, &spirv.linear_q2_0_group_rows6_spv,
                &spirv.linear_q2_0_group_rows7_spv, &spirv.linear_q2_0_group_rows8_spv,
            },
            // The span sum of `LinearSpan.Quant.q2_0`, with the same bound.
            .tolerance = .{ .relative = 1e-5 },
        };

        /// The expert down linear of the IQ4_NL layers.
        pub const iq4_nl: Quant = .{
            .kind = .iq4_nl,
            .spvs = .{
                &spirv.linear_iq4_nl_group_rows1_spv, &spirv.linear_iq4_nl_group_rows2_spv,
                &spirv.linear_iq4_nl_group_rows3_spv, &spirv.linear_iq4_nl_group_rows4_spv,
                &spirv.linear_iq4_nl_group_rows5_spv, &spirv.linear_iq4_nl_group_rows6_spv,
                &spirv.linear_iq4_nl_group_rows7_spv, &spirv.linear_iq4_nl_group_rows8_spv,
            },
            // The tests hold each output within this share of the largest output of the f64 sum.
            .tolerance = .{ .relative = 1e-5 },
        };

        /// The expert gate-up linear without the activation, in the file row order.
        pub const iq2_xxs: Quant = .{
            .kind = .iq2_xxs,
            .spvs = .{
                &spirv.linear_iq2_xxs_group_rows1_spv, &spirv.linear_iq2_xxs_group_rows2_spv,
                &spirv.linear_iq2_xxs_group_rows3_spv, &spirv.linear_iq2_xxs_group_rows4_spv,
                &spirv.linear_iq2_xxs_group_rows5_spv, &spirv.linear_iq2_xxs_group_rows6_spv,
                &spirv.linear_iq2_xxs_group_rows7_spv, &spirv.linear_iq2_xxs_group_rows8_spv,
            },
            // The tests hold each output within this share of the largest output of the f64 sum.
            .tolerance = .{ .relative = 1e-5 },
        };

        /// The expert gate-up linear with SiTU in the store: `act` of width n / 2 per pair.
        pub const iq2_xxs_situ: Quant = .{
            .kind = .iq2_xxs_situ,
            .spvs = .{
                &spirv.linear_iq2_xxs_situ_rows1_spv, &spirv.linear_iq2_xxs_situ_rows2_spv,
                &spirv.linear_iq2_xxs_situ_rows3_spv, &spirv.linear_iq2_xxs_situ_rows4_spv,
                &spirv.linear_iq2_xxs_situ_rows5_spv, &spirv.linear_iq2_xxs_situ_rows6_spv,
                &spirv.linear_iq2_xxs_situ_rows7_spv, &spirv.linear_iq2_xxs_situ_rows8_spv,
            },
            // The tests hold each act within this share of the largest act of SiTU over the f64
            // sums. The device `tanh` and `exp` add to the bound of the sum.
            .tolerance = .{ .relative = 1e-5 },
        };

        /// The gate-up linear over the q8 input form, without the activation. Its outputs equal
        /// `q8_input.linearIq2XxsQ8` at `q8_segments` bit for bit.
        pub const iq2_xxs_q8: Quant = .{
            .kind = .iq2_xxs,
            .input = .q8,
            .spvs = .{
                &spirv.q8.linear_iq2_xxs_q8_rows1_spv, &spirv.q8.linear_iq2_xxs_q8_rows2_spv,
                &spirv.q8.linear_iq2_xxs_q8_rows3_spv, &spirv.q8.linear_iq2_xxs_q8_rows4_spv,
                &spirv.q8.linear_iq2_xxs_q8_rows5_spv, &spirv.q8.linear_iq2_xxs_q8_rows6_spv,
                &spirv.q8.linear_iq2_xxs_q8_rows7_spv, &spirv.q8.linear_iq2_xxs_q8_rows8_spv,
            },
            .tolerance = .bit_exact,
        };

        /// The gate-up linear over the q8 input form with SiTU in the store. The tests hold each
        /// act within this share of the largest act of SiTU over the outputs of `iq2_xxs_q8`.
        pub const iq2_xxs_q8_situ: Quant = .{
            .kind = .iq2_xxs_situ,
            .input = .q8,
            .spvs = .{
                &spirv.q8.linear_iq2_xxs_q8_situ_rows1_spv,
                &spirv.q8.linear_iq2_xxs_q8_situ_rows2_spv,
                &spirv.q8.linear_iq2_xxs_q8_situ_rows3_spv,
                &spirv.q8.linear_iq2_xxs_q8_situ_rows4_spv,
                &spirv.q8.linear_iq2_xxs_q8_situ_rows5_spv,
                &spirv.q8.linear_iq2_xxs_q8_situ_rows6_spv,
                &spirv.q8.linear_iq2_xxs_q8_situ_rows7_spv,
                &spirv.q8.linear_iq2_xxs_q8_situ_rows8_spv,
            },
            .tolerance = .{ .relative = 1e-5 },
        };

        /// The frame form of `q2_0`. Its bits are the bits of `q2_0`.
        pub const q2_0_frames: Quant = .{
            .kind = .q2_0,
            .frames = true,
            .spvs = .{
                &spirv.linear_q2_0_frames_rows1_spv, &spirv.linear_q2_0_frames_rows2_spv,
                &spirv.linear_q2_0_frames_rows3_spv, &spirv.linear_q2_0_frames_rows4_spv,
                &spirv.linear_q2_0_frames_rows5_spv, &spirv.linear_q2_0_frames_rows6_spv,
                &spirv.linear_q2_0_frames_rows7_spv, &spirv.linear_q2_0_frames_rows8_spv,
            },
            .tolerance = q2_0.tolerance,
        };

        /// The frame form of `iq4_nl`. Its bits are the bits of `iq4_nl`.
        pub const iq4_nl_frames: Quant = .{
            .kind = .iq4_nl,
            .frames = true,
            .spvs = .{
                &spirv.linear_iq4_nl_frames_rows1_spv, &spirv.linear_iq4_nl_frames_rows2_spv,
                &spirv.linear_iq4_nl_frames_rows3_spv, &spirv.linear_iq4_nl_frames_rows4_spv,
                &spirv.linear_iq4_nl_frames_rows5_spv, &spirv.linear_iq4_nl_frames_rows6_spv,
                &spirv.linear_iq4_nl_frames_rows7_spv, &spirv.linear_iq4_nl_frames_rows8_spv,
            },
            .tolerance = iq4_nl.tolerance,
        };

        /// The frame form of `iq2_xxs_situ`. Its bits are the bits of `iq2_xxs_situ`.
        pub const iq2_xxs_situ_frames: Quant = .{
            .kind = .iq2_xxs_situ,
            .frames = true,
            .spvs = .{
                &spirv.linear_iq2_xxs_situ_frames_rows1_spv,
                &spirv.linear_iq2_xxs_situ_frames_rows2_spv,
                &spirv.linear_iq2_xxs_situ_frames_rows3_spv,
                &spirv.linear_iq2_xxs_situ_frames_rows4_spv,
                &spirv.linear_iq2_xxs_situ_frames_rows5_spv,
                &spirv.linear_iq2_xxs_situ_frames_rows6_spv,
                &spirv.linear_iq2_xxs_situ_frames_rows7_spv,
                &spirv.linear_iq2_xxs_situ_frames_rows8_spv,
            },
            .tolerance = iq2_xxs_situ.tolerance,
        };

        /// The expert gate-up linear of the Q4_K layers, SwiGLU in the store: `act` of width
        /// n / 2 per pair. The tests hold each act within this share of the largest gate times
        /// the largest up of the f64 sums of its pair. The worst of the lavapipe test shapes is
        /// 1.9e-7, so the bound leaves a factor of 5.
        pub const q4_k_swiglu_frames: Quant = .{
            .kind = .q4_k_swiglu,
            .frames = true,
            .spvs = .{
                &spirv.experts.linear_q4_k_swiglu_frames_rows1_spv,
                &spirv.experts.linear_q4_k_swiglu_frames_rows2_spv,
                &spirv.experts.linear_q4_k_swiglu_frames_rows3_spv,
                &spirv.experts.linear_q4_k_swiglu_frames_rows4_spv,
                &spirv.experts.linear_q4_k_swiglu_frames_rows5_spv,
                &spirv.experts.linear_q4_k_swiglu_frames_rows6_spv,
                &spirv.experts.linear_q4_k_swiglu_frames_rows7_spv,
                &spirv.experts.linear_q4_k_swiglu_frames_rows8_spv,
            },
            .tolerance = .{ .relative = 1e-6 },
        };

        /// The expert gate-up linear of the Q5_K layers, SwiGLU in the store, with the bound
        /// rule of `q4_k_swiglu_frames`. The worst of the lavapipe test shapes is 2.0e-7.
        pub const q5_k_swiglu_frames: Quant = .{
            .kind = .q5_k_swiglu,
            .frames = true,
            .spvs = .{
                &spirv.experts.linear_q5_k_swiglu_frames_rows1_spv,
                &spirv.experts.linear_q5_k_swiglu_frames_rows2_spv,
                &spirv.experts.linear_q5_k_swiglu_frames_rows3_spv,
                &spirv.experts.linear_q5_k_swiglu_frames_rows4_spv,
                &spirv.experts.linear_q5_k_swiglu_frames_rows5_spv,
                &spirv.experts.linear_q5_k_swiglu_frames_rows6_spv,
                &spirv.experts.linear_q5_k_swiglu_frames_rows7_spv,
                &spirv.experts.linear_q5_k_swiglu_frames_rows8_spv,
            },
            .tolerance = .{ .relative = 1e-6 },
        };

        /// The expert down linear of the Q5_K layers. The tests hold each output within this
        /// share of the largest output of the f64 sum. The worst of the lavapipe test shapes is
        /// 2.6e-7, so the bound leaves a factor of 4.
        pub const q5_k_frames: Quant = .{
            .kind = .q5_k,
            .frames = true,
            .spvs = .{
                &spirv.experts.linear_q5_k_frames_rows1_spv,
                &spirv.experts.linear_q5_k_frames_rows2_spv,
                &spirv.experts.linear_q5_k_frames_rows3_spv,
                &spirv.experts.linear_q5_k_frames_rows4_spv,
                &spirv.experts.linear_q5_k_frames_rows5_spv,
                &spirv.experts.linear_q5_k_frames_rows6_spv,
                &spirv.experts.linear_q5_k_frames_rows7_spv,
                &spirv.experts.linear_q5_k_frames_rows8_spv,
            },
            .tolerance = .{ .relative = 1e-6 },
        };

        /// The expert down linear of the Q6_K layers, the grouped form of the head kernel. The
        /// tests hold each output within this share of the largest output of the f64 sum. The
        /// worst of the lavapipe test shapes is 2.0e-7, so the bound leaves a factor of 5.
        pub const q6_k_frames: Quant = .{
            .kind = .q6_k,
            .frames = true,
            .spvs = .{
                &spirv.experts.linear_q6_k_frames_rows1_spv,
                &spirv.experts.linear_q6_k_frames_rows2_spv,
                &spirv.experts.linear_q6_k_frames_rows3_spv,
                &spirv.experts.linear_q6_k_frames_rows4_spv,
                &spirv.experts.linear_q6_k_frames_rows5_spv,
                &spirv.experts.linear_q6_k_frames_rows6_spv,
                &spirv.experts.linear_q6_k_frames_rows7_spv,
                &spirv.experts.linear_q6_k_frames_rows8_spv,
            },
            .tolerance = .{ .relative = 1e-6 },
        };

        /// The bindings of the resident form: the input, the weight views, the output, the
        /// offsets, the order, the used list, and the decode table of an IQ quant.
        fn residentBindings(quant: Quant) u32 {
            return 1 + quant.weightViews() + 4 + @intFromBool(quant.hasTable());
        }

        /// Whether the kernel reads a decode table: the IQ quants alone.
        fn hasTable(quant: Quant) bool {
            return switch (quant.kind) {
                .iq4_nl, .iq2_xxs, .iq2_xxs_situ => true,
                .q2_0, .q4_k_swiglu, .q5_k_swiglu, .q5_k, .q6_k => false,
            };
        }

        /// Whether the quant is a K-quant: its block decodes with no table.
        pub fn isKQuant(quant: Quant) bool {
            return switch (quant.kind) {
                .q4_k_swiglu, .q5_k_swiglu, .q5_k, .q6_k => true,
                .q2_0, .iq4_nl, .iq2_xxs, .iq2_xxs_situ => false,
            };
        }

        /// Whether the one-row blob steps one block unit a lane: the Q4_K and Q5_K kinds. Its k
        /// segments must hold whole blocks.
        pub fn stepsBlockUnits(quant: Quant) bool {
            return switch (quant.kind) {
                .q4_k_swiglu, .q5_k_swiglu, .q5_k => true,
                .q2_0, .iq4_nl, .iq2_xxs, .iq2_xxs_situ, .q6_k => false,
            };
        }

        /// Whether the store pairs a gate and an up output into one act: n / 2 acts per pair.
        pub fn halvesOutputs(quant: Quant) bool {
            return switch (quant.kind) {
                .iq2_xxs_situ, .q4_k_swiglu, .q5_k_swiglu => true,
                .q2_0, .iq4_nl, .iq2_xxs, .q5_k, .q6_k => false,
            };
        }

        /// The bindings of the kernel. A frame quant adds the host part of each weight view and
        /// the frame table.
        pub fn bindings(quant: Quant) u32 {
            const resident = quant.residentBindings();
            return if (quant.frames) resident + quant.weightViews() + 1 else resident;
        }

        /// The weight views of the quant: scales and codes, the planes, or one whole block part.
        /// They are the parts of a frame, in binding order.
        pub fn weightViews(quant: Quant) u32 {
            return switch (quant.kind) {
                .q2_0, .iq4_nl => 2,
                .iq2_xxs, .iq2_xxs_situ => 3,
                .q4_k_swiglu, .q5_k_swiglu, .q5_k => 1,
                .q6_k => 4,
            };
        }

        /// The plane form of the weight views. Q2_0 has its own scales and codes.
        pub fn planeForm(quant: Quant) ?PlaneForm {
            return switch (quant.kind) {
                .q2_0 => null,
                .iq4_nl => .iq4_nl,
                .iq2_xxs, .iq2_xxs_situ => .iq2_xxs,
                .q4_k_swiglu => .q4_k,
                .q5_k_swiglu, .q5_k => .q5_k,
                .q6_k => .q6_k,
            };
        }

        /// Whether the kernel reads the q8 input form. False at comptime in an f32 build, so such
        /// a build compiles no q8 branch.
        pub fn readsQ8(quant: Quant) bool {
            return q8_input.build_form == .q8 and quant.input == .q8;
        }

        /// The values of one weight block.
        pub fn blockValues(quant: Quant) u32 {
            return switch (quant.kind) {
                .q2_0 => 64,
                .iq4_nl => 32,
                .iq2_xxs, .iq2_xxs_situ, .q4_k_swiglu, .q5_k_swiglu, .q5_k, .q6_k => 256,
            };
        }
    };

    /// The weight of a frame quant: the views of each part in both tiers, in the order of the
    /// weight views of the resident form, and the frame table of the layer. A tier with no frame
    /// binds the view of the other tier, because the kernel never reads it.
    pub const FrameWeight = struct {
        device: [parts_max]vk.DescriptorBufferInfo,
        host: [parts_max]vk.DescriptorBufferInfo,
        table: vk.DescriptorBufferInfo,
        in_features: u32,
        /// The outputs of every expert.
        rows: u32,

        /// The most parts of one grouped weight: the 4 planes of Q6_K.
        pub const parts_max = planes_max;
    };

    /// The weight of one dispatch: the resident Q2_0 weight, the planes of an IQ weight, or the
    /// frames of either. Its rows are the outputs of every expert, expert-major.
    pub const Weight = union(enum) {
        q2_0: *const Q80Weight,
        planes: *const PlaneWeight,
        frames: *const FrameWeight,

        fn rows(weight: Weight) u32 {
            return switch (weight) {
                .q2_0 => |w| w.out_features,
                .planes => |w| w.rows,
                .frames => |w| w.rows,
            };
        }

        fn inFeatures(weight: Weight) u32 {
            return switch (weight) {
                .q2_0 => |w| w.in_features,
                .planes => |w| w.in_features,
                .frames => |w| w.in_features,
            };
        }
    };

    /// The shape of one dispatch.
    pub const Shape = struct {
        /// The width of an input row and of an expert row.
        k: u32,
        /// The outputs of one expert matrix.
        n: u32,
        /// The experts of the weight tensor.
        experts: u32,
        /// The rows of the step. The chunk blob takes the rows of `blobRowsOf`.
        rows: u32,
        /// The picks of each row. Pair p is `row * used + rank`.
        used: u32,
        /// Pair p reads input row `p / pair_div`: `used` for the gate-up, 1 for the down.
        pair_div: u32,
        beta: f32 = 1,
        linear_beta: f32 = 1,
        /// The output sets of one workgroup. Null takes `limits.groupSets`. A test or a selftest
        /// sets it to compare counts, because no count moves a bit.
        group_sets: ?u32 = null,

        /// The k segments of the matrix: a function of the matrix and the picks per row alone.
        pub fn segments(shape: Shape) u32 {
            return limits.spanSegments(shape.k, shape.n * shape.used);
        }

        /// The group slots of the grid y axis.
        pub fn slots(shape: Shape) u32 {
            return @min(shape.experts, shape.rows * shape.used);
        }

        /// The output sets that one workgroup walks.
        pub fn sets(shape: Shape) u32 {
            return shape.setsAt(shape.segments());
        }

        /// The output sets that one workgroup walks at `k_segments` segments.
        pub fn setsAt(shape: Shape, k_segments: u32) u32 {
            const groups = limits.spanGroups(shape.n, k_segments);
            const count = shape.group_sets orelse limits.groupSets(groups, shape.slots());
            std.debug.assert(count >= 1);
            std.debug.assert(count <= limits.group_sets_max);
            return count;
        }
    };

    /// Must match the `Params` block of the grouped kernels. Every kernel but the IQ2_XXS one
    /// reads the first five words, and the push range covers all seven.
    const PushConsts = extern struct {
        k: u32,
        n: u32,
        segments: u32,
        pair_div: u32,
        sets: u32,
        beta: f32,
        linear_beta: f32,
    };

    pub const InitError = Pipeline.InitError || PlaneWeight.InitError;

    /// The target needs of the form at `quant`.
    pub fn requires(quant: Quant) op_requires.OpRequires {
        return .{ .arch = .any, .runtime = .vulkan, .tolerance = quant.tolerance };
    }

    pub fn init(ctx: *const vulkan_ctx.Context, quant: Quant) InitError!LinearGroup {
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
                quant.spvs[built],
                quant.bindings(),
                @sizeOf(PushConsts),
            );
            build_ns[built] = time.rawElapsedNs(t0, core_log.now());
        }

        var table: DeviceBuffer = .{ .ctx = ctx };
        errdefer table.deinit();
        try uploadTable(ctx, quant, &table);

        return .{
            .ctx = ctx,
            .quant = quant,
            .pipelines = pipelines,
            .build_ns = build_ns,
            .table = table,
        };
    }

    pub fn deinit(self: *LinearGroup) void {
        self.table.deinit();
        for (&self.pipelines) |*p| {
            p.deinit(self.ctx);
        }
    }

    /// The set layout that each pipeline of the kernel shares.
    pub fn setLayout(self: *const LinearGroup) vk.DescriptorSetLayout {
        return self.pipelines[0].set_layout;
    }

    /// The view of the decode table, the last binding of an IQ quant. Q2_0 and the K-quants have
    /// none.
    pub fn tableView(self: *const LinearGroup) ?vk.DescriptorBufferInfo {
        if (!self.quant.hasTable()) return null;

        return .{ .buffer = self.table.buffer, .offset = 0, .range = self.table.capacity };
    }

    /// Record one dispatch over every group slot of a step. The caller binds the set, inserts the
    /// barriers, and owns the buffer extents. Check arrays that it builds with `checkGroupArrays`.
    /// The offsets, the order, and the used list come from `MoeGroups` of the step.
    pub fn recordInto(
        self: *const LinearGroup,
        cb: vk.CommandBuffer,
        set: vk.DescriptorSet,
        shape: Shape,
    ) void {
        assertShape(self.quant, shape);

        const segments = segmentsOf(self.quant, shape);
        const groups = limits.spanGroups(shape.n, segments);
        // The grouped kernels read the x index alone, so the groups must fit one axis.
        std.debug.assert(groups <= limits.reduce_grid_x);
        std.debug.assert(groups <= max_workgroups_x);
        const sets = shape.setsAt(segments);
        const workgroups = std.math.divCeil(u32, groups, sets) catch unreachable;
        std.debug.assert(@as(u64, workgroups) * sets >= groups);

        const rows = blobRowsOf(self.quant, shape, segments);
        std.debug.assert(rows >= 1);
        std.debug.assert(rows <= rows_max);
        const pc: PushConsts = .{
            .k = shape.k,
            .n = shape.n,
            .segments = segments,
            .pair_div = shape.pair_div,
            .sets = sets,
            .beta = shape.beta,
            .linear_beta = shape.linear_beta,
        };
        moe.recordPipeline(self.ctx, cb, &self.pipelines[rows - 1], set, std.mem.asBytes(&pc));
        self.ctx.vkd.cmdDispatch(cb, workgroups, shape.slots(), 1);
    }

    /// Run one dispatch on host data and wait. `input` holds the input rows, the groups come from
    /// the CPU, and `out` holds one output row per pair. For the per-op tests.
    pub fn runOneShot(
        self: *const LinearGroup,
        weight: Weight,
        input: []const f32,
        offsets: []const u32,
        order: []const u32,
        used: []const u32,
        shape: Shape,
        out: []f32,
    ) !void {
        std.debug.assert(!self.quant.readsQ8());
        if (input.len % shape.k != 0) return error.InputShapeMismatch;
        const bytes = std.mem.sliceAsBytes(input);
        try self.runBytes(weight, bytes, input.len / shape.k, offsets, order, used, shape, out);
    }

    /// `runOneShot` of a q8 quant: `words` holds the input rows in the q8 row layout.
    pub fn runOneShotQ8(
        self: *const LinearGroup,
        weight: Weight,
        words: []const u32,
        offsets: []const u32,
        order: []const u32,
        used: []const u32,
        shape: Shape,
        out: []f32,
    ) !void {
        std.debug.assert(self.quant.readsQ8());
        const row_words = q8_input.rowWords(shape.k);
        if (words.len % row_words != 0) return error.InputShapeMismatch;
        const bytes = std.mem.sliceAsBytes(words);
        try self.runBytes(weight, bytes, words.len / row_words, offsets, order, used, shape, out);
    }

    fn runBytes(
        self: *const LinearGroup,
        weight: Weight,
        input: []const u8,
        input_rows: usize,
        offsets: []const u32,
        order: []const u32,
        used: []const u32,
        shape: Shape,
        out: []f32,
    ) !void {
        assertShape(self.quant, shape);
        if (weight.inFeatures() != shape.k) return error.InputShapeMismatch;
        if (weight.rows() != shape.experts * shape.n) return error.InputShapeMismatch;
        if (offsets.len != shape.experts + 1) return error.InputShapeMismatch;
        if (order.len != shape.rows * shape.used) return error.InputShapeMismatch;
        if (used.len != shape.experts + 1) return error.InputShapeMismatch;
        try checkGroupArrays(shape, input_rows, offsets, order, used);
        const width = if (self.quant.halvesOutputs()) shape.n / 2 else shape.n;
        if (out.len != order.len * width) return error.OutputShapeMismatch;

        var staged: [bindings_max]Staged = undefined; // entries 0..bindings written below
        var at: usize = 0;
        staged[at] = .{ .host = .{ .in = input } };
        at += 1;
        const views = self.quant.weightViews();
        switch (weight) {
            .q2_0 => |w| {
                std.debug.assert(self.quant.kind == .q2_0);
                std.debug.assert(!self.quant.frames);
                staged[at] = .{ .device = w.scales };
                staged[at + 1] = .{ .device = w.quants };
            },
            .planes => |w| {
                std.debug.assert(self.quant.kind != .q2_0);
                std.debug.assert(!self.quant.frames);
                for (0..views) |i| {
                    staged[at + i] = .{ .device = w.plane(i) };
                }
            },
            .frames => |w| {
                std.debug.assert(self.quant.frames);
                for (0..views) |i| {
                    staged[at + i] = .{ .device = w.device[i] };
                }
            },
        }
        at += views;
        const out_bytes = std.mem.sliceAsBytes(out);
        staged[at] = .{ .host = .{ .in = out_bytes, .out = out_bytes } };
        staged[at + 1] = .{ .host = .{ .in = std.mem.sliceAsBytes(offsets) } };
        staged[at + 2] = .{ .host = .{ .in = std.mem.sliceAsBytes(order) } };
        staged[at + 3] = .{ .host = .{ .in = std.mem.sliceAsBytes(used) } };
        at += 4;
        if (self.tableView()) |view| {
            staged[at] = .{ .device = view };
            at += 1;
        }
        switch (weight) {
            .q2_0, .planes => {},
            .frames => |w| {
                for (0..views) |i| {
                    staged[at + i] = .{ .device = w.host[i] };
                }
                staged[at + views] = .{ .device = w.table };
                at += views + 1;
            },
        }
        std.debug.assert(at == self.quant.bindings());

        const rows = @min(shape.rows, rows_max);
        try moe.dispatchStaged(self.ctx, &self.pipelines[rows - 1], staged[0..at], self, shape);
    }
};

// -- api --------------------------------------------------------------------

/// Check the arrays of a dispatch against the shape: the input rows cover every pair, each order
/// entry is below `rows * used`, the offsets rise from 0 to the pair count, and the used list
/// stays within the slots and the experts. The order array is not checked as a permutation.
pub fn checkGroupArrays(
    shape: LinearGroup.Shape,
    input_rows: usize,
    offsets: []const u32,
    order: []const u32,
    used: []const u32,
) error{InvalidGroupArrays}!void {
    const pairs = @as(usize, shape.rows) * shape.used;
    if (shape.pair_div == 0) return error.InvalidGroupArrays;
    if (input_rows < std.math.divCeil(usize, pairs, shape.pair_div) catch unreachable) {
        return error.InvalidGroupArrays;
    }
    if (order.len != pairs) return error.InvalidGroupArrays;
    for (order) |pair| {
        if (pair >= pairs) return error.InvalidGroupArrays;
    }
    if (offsets.len != @as(usize, shape.experts) + 1) return error.InvalidGroupArrays;
    if (offsets[0] != 0 or offsets[shape.experts] != pairs) return error.InvalidGroupArrays;
    for (offsets[0..shape.experts], offsets[1..]) |lo, hi| {
        if (lo > hi) return error.InvalidGroupArrays;
    }
    if (used.len != @as(usize, shape.experts) + 1) return error.InvalidGroupArrays;
    if (used[0] > shape.slots()) return error.InvalidGroupArrays;
    for (used[1..][0..used[0]]) |expert| {
        if (expert >= shape.experts) return error.InvalidGroupArrays;
    }
}

/// The k segments of a dispatch of `quant`: `q8_segments` for a q8 quant, else the shape rule.
pub fn segmentsOf(quant: LinearGroup.Quant, shape: LinearGroup.Shape) u32 {
    if (quant.readsQ8()) return LinearGroup.q8_segments;
    return shape.segments();
}

/// The rows of the blob of a dispatch: the step rows, at most `rows_max`. When the segments split
/// a block, a block unit quant takes the blob of 2 rows for one row, and the blob of
/// `rows_max - 1` rows from `rows_max` rows. Both keep the vec4 order, so no bit moves.
pub fn blobRowsOf(quant: LinearGroup.Quant, shape: LinearGroup.Shape, segments: u32) u32 {
    std.debug.assert(shape.rows >= 1);
    std.debug.assert(segments >= 1);

    const rows = @min(shape.rows, LinearGroup.rows_max);
    if (!quant.stepsBlockUnits()) return rows;
    if (rows > 1 and rows < LinearGroup.rows_max) return rows;

    std.debug.assert(shape.k % quant.blockValues() == 0);
    const whole_blocks = (shape.k / quant.blockValues()) % segments == 0;
    if (whole_blocks) return rows;
    return if (rows == 1) 2 else LinearGroup.rows_max - 1;
}

// -- helpers ----------------------------------------------------------------

fn assertShape(quant: LinearGroup.Quant, shape: LinearGroup.Shape) void {
    std.debug.assert(shape.k >= quant.blockValues());
    std.debug.assert(shape.k % quant.blockValues() == 0);
    std.debug.assert(shape.k % 64 == 0);
    std.debug.assert(shape.n >= 1);
    std.debug.assert(shape.experts >= 1);
    std.debug.assert(shape.experts <= limits.moe_experts_max);
    std.debug.assert(shape.rows >= 1);
    std.debug.assert(shape.used >= 1);
    std.debug.assert(shape.used <= limits.moe_used_max);
    std.debug.assert(shape.rows * shape.used <= limits.moe_group_pairs_max);
    std.debug.assert(shape.pair_div == 1 or shape.pair_div == shape.used);
    // The last code word or plane word of the last expert must stay below 2^31.
    const words_last = @as(u64, shape.experts) * shape.n * (shape.k / 4);
    std.debug.assert(words_last <= limits.max_kv_index_elems);
    if (quant.kind == .iq2_xxs or quant.kind == .iq2_xxs_situ) {
        // An output group holds 2 gate rows and 2 up rows.
        std.debug.assert(shape.n % 4 == 0);
        std.debug.assert(std.math.isFinite(shape.beta) and shape.beta > 0);
        std.debug.assert(std.math.isFinite(shape.linear_beta) and shape.linear_beta > 0);
    }
    if (quant.halvesOutputs()) {
        // An output group holds 2 gate outputs and 2 up outputs.
        std.debug.assert(shape.n % 4 == 0);
    }
}

/// Upload the decode table of `quant`: the IQ2_XXS grid as 256 entries of 8 f32 magnitudes, or
/// the 16 IQ4_NL levels as f32. A quant with no table takes one word, because a buffer of zero
/// bytes is not valid. A q8 quant takes the grid as 256 entries of 8 magnitude bytes.
fn uploadTable(
    ctx: *const vulkan_ctx.Context,
    quant: LinearGroup.Quant,
    table: *DeviceBuffer,
) !void {
    if (quant.readsQ8()) return uploadWords(ctx, &q8GridWords(), table);

    const kind = quant.kind;
    var values: [256 * 8]f32 = undefined;
    const count: usize = switch (kind) {
        .q2_0, .q4_k_swiglu, .q5_k_swiglu, .q5_k, .q6_k => 1,
        .iq4_nl => 16,
        .iq2_xxs, .iq2_xxs_situ => 256 * 8,
    };
    switch (kind) {
        .q2_0, .q4_k_swiglu, .q5_k_swiglu, .q5_k, .q6_k => values[0] = 0,
        .iq4_nl => for (values[0..16], quant_decode.iq4nl_levels) |*v, level| {
            v.* = @floatFromInt(level);
        },
        .iq2_xxs, .iq2_xxs_situ => for (quant_decode.iq2xxs_grid, 0..) |entry, i| {
            for (entry, 0..) |magnitude, j| {
                values[i * 8 + j] = @floatFromInt(magnitude);
            }
        },
    }

    const words = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(values[0..count]));
    try uploadWords(ctx, @alignCast(words), table);
}

/// The IQ2_XXS grid of the q8 kernels: two words of magnitude bytes per entry.
fn q8GridWords() [256 * 2]u32 {
    var words: [256 * 2]u32 = undefined;
    for (0..256) |index| {
        const pair = q8_input.gridWords(@intCast(index));
        words[2 * index] = pair[0];
        words[2 * index + 1] = pair[1];
    }
    return words;
}

/// Copy `words` to the device buffer `table` through a staging buffer.
fn uploadWords(ctx: *const vulkan_ctx.Context, words: []const u32, table: *DeviceBuffer) !void {
    const bytes = words.len * @sizeOf(u32);
    var staging: HostBuffer = .{ .ctx = ctx };
    defer staging.deinit();
    try staging.ensure(bytes);
    @memcpy(staging.sliceTyped(u32, words.len), words);

    try table.ensure(bytes);
    const copies = [_]Copy{.{ .src = staging.buffer, .dst = table.buffer, .size = bytes }};
    try runStagingCopies(ctx, &copies);
}

// -- tests ------------------------------------------------------------------

test "blobRowsOf: whole blocks take the block unit blobs, part blocks the blobs beside them" {
    const Q = LinearGroup.Quant;
    const decode: LinearGroup.Shape = .{
        .k = 2048,
        .n = 1024,
        .experts = 256,
        .rows = 1,
        .used = 8,
        .pair_div = 8,
    };
    var down = decode;
    down.k = 512;
    down.n = 2048;
    down.pair_div = 1;
    // The Qwen4 expert linears: 8 blocks at 4 segments, 2 blocks at 2 segments.
    try std.testing.expectEqual(1, blobRowsOf(Q.q4_k_swiglu_frames, decode, decode.segments()));
    try std.testing.expectEqual(1, blobRowsOf(Q.q5_k_frames, down, down.segments()));

    // At 3 picks the rule gives the down 4 segments over 2 blocks.
    var picks3 = down;
    picks3.used = 3;
    try std.testing.expectEqual(4, picks3.segments());
    try std.testing.expectEqual(2, blobRowsOf(Q.q5_k_frames, picks3, picks3.segments()));
    try std.testing.expectEqual(2, blobRowsOf(Q.q5_k_swiglu_frames, picks3, 4));
    try std.testing.expectEqual(1, blobRowsOf(Q.q6_k_frames, picks3, picks3.segments()));

    // A step of 2 to 7 rows takes its own chunk blob.
    var chunk = picks3;
    chunk.rows = 5;
    try std.testing.expectEqual(5, blobRowsOf(Q.q5_k_frames, chunk, chunk.segments()));

    // A prefill step takes the blob of 8 rows at whole blocks, and the blob of 7 rows when the
    // segments split a block. The Q6_K blob of 8 rows steps vec4s at any segment count.
    var prefill = down;
    prefill.rows = 128;
    try std.testing.expectEqual(8, blobRowsOf(Q.q5_k_frames, prefill, prefill.segments()));
    chunk.rows = 12;
    try std.testing.expectEqual(7, blobRowsOf(Q.q5_k_frames, chunk, chunk.segments()));
    try std.testing.expectEqual(8, blobRowsOf(Q.q4_k_swiglu_frames, chunk, 2));
    try std.testing.expectEqual(7, blobRowsOf(Q.q5_k_swiglu_frames, chunk, 4));
    try std.testing.expectEqual(8, blobRowsOf(Q.q6_k_frames, chunk, chunk.segments()));
}
