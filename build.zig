//! The Zig build script: the release and developer executables, the tests, the benches, and the
//! SIMD probe. The ops backend is a build-time decision, so an unsupported target fails here and
//! never as a runtime SIGILL. Only `-Druntime=vulkan` touches glslc and the Vulkan registry.
//!
//! Vulkan loader. A GPU binary links no Vulkan library and opens the loader at run time, so a
//! cross build for Windows works from Linux. A Linux GPU binary links libc, because the loader
//! needs the TLS init of the C runtime and `std.DynLib` calls `dlopen` only with libc. A Windows
//! binary loads the library through kernel32 and links no libc.
//! `ops_vulkan/vulkan_loader_library.zig` stops the compiler for a target that opens no library.
//!
//! Common invocations. The Makefile wraps most of these as short targets, and
//! `check-fmt` has no target of its own:
//!   zig build                                Debug, auto-picks strongest CPU backend
//!   zig build -Doptimize=ReleaseFast         release build (best perf)
//!   zig build install dev                    both executables from one build
//!   zig build -Dops-backend=naive            force the scalar correctness reference
//!   zig build test --summary all             unit + integration tests + fmt check
//!   zig build bench                          op micro-benchmarks (kernels follow -Doptimize)
//!   zig build check                          type-check only, no artifact (used by ZLS)
//!   zig build check-fmt                      fail if any source is unformatted
//!   zig build test-install -Dtest-bin=unit -Dtest-filter="<name>" -Dllvm=true
//!                                            install one test binary at zig-out/test/
//!                                            for a debugger (the stem of a tests/ file
//!                                            names an integration test)
//!   zig build -Druntime=vulkan -Dops-backend=vulkan_fused
//!                                            GPU build (needs glslc and vk.xml)
//!   zig build -Druntime=vulkan -Dops-backend=vulkan_fused -Dmatmul-input=q8
//!                                            GPU build with the q8 input form

const std = @import("std");
const builtin = @import("builtin");
const limits = @import("src/core/limits.zig");
const shader_rows = @import("src/ops_vulkan/shaders/shader_rows.zig");
const table_experts = @import("src/ops_vulkan/shaders/table_experts.zig");
const table_gated = @import("src/ops_vulkan/shaders/table_gated.zig");

const Compile = std.Build.Step.Compile;
const Module = std.Build.Module;
const Step = std.Build.Step;
const ShaderRow = shader_rows.ShaderRow;
const print = std.fmt.comptimePrint;
const spanDefines = shader_rows.spanDefines;
const spanVariant = shader_rows.spanVariant;
const spanFamily = shader_rows.spanFamily;
const spanFamilyOf = shader_rows.spanFamilyOf;
const frames_define = shader_rows.frames_define;
const moe_topk_defines = shader_rows.moe_topk_defines;

// -- constants: shader defines ----------------------------------------------

// Each value below reaches `glslc` as a `-D` define, and the host reads the same constant of
// `src/core/limits.zig`. The tile a shader walks and the grid the host dispatches read one number.
// A shader whose define is absent fails the compile, so the pair cannot silently fall out of step.

/// The split length of attention. It sizes the LDS score row of the resident kernels and of the
/// split pass, and the split and merge passes derive the split geometry of a row from it.
const attn_split_define = print("ATTN_SPLIT={d}", .{limits.attn_split_len});

/// The widest head of the split pass. It sizes the LDS q row of a head, and
/// `AttentionSplit.recordSplit` asserts the same bound on the host.
const attn_d_max_define = print("ATTN_D_MAX={d}", .{limits.attn_max_head_dim});

/// The query heads of one split workgroup. It sizes the LDS rows of the split pass and picks its
/// named registers, and `AttentionSplit.recordSplit` derives its grid from the same constant.
const attn_queries_define = print("ATTN_QUERIES={d}", .{limits.attn_split_queries});

/// The KV element type of the attention variants. One source keeps their arithmetic from drifting.
const kv_f16_define = "KV_F16";

const attention_defines = [_][]const u8{attn_split_define};
const attention_f16_defines = [_][]const u8{ kv_f16_define, attn_split_define };

const attention_split_defines = [_][]const u8{
    attn_split_define,
    attn_d_max_define,
    attn_queries_define,
};
const attention_split_f16_defines = [_][]const u8{kv_f16_define} ++ attention_split_defines;
/// The split pass includes its `main`, so an edit of the body rebuilds every variant.
const attention_split_includes = [_][]const u8{"attention_split_body.glsl"};

/// The Inkling form of the split and merge passes: the window, the ring, the relative bias, and the
/// sink. `InklingAttention` and `attn_split.relSplitCount` read the same constants.
const attn_rel_defines = [_][]const u8{
    "REL_BIAS",
    print("REL_SPLITS_MAX={d}u", .{limits.attn_rel_splits_max}),
    print("REL_SPLIT_MIN={d}u", .{limits.attn_rel_split_min}),
    print("REL_RANK_MAX={d}", .{limits.rel_bias_rank_max}),
};
const attention_split_rel_defines = attention_split_defines ++ attn_rel_defines;
const attention_split_rel_f16_defines = attention_split_f16_defines ++ attn_rel_defines;
const attention_merge_rel_defines = attention_defines ++ attn_rel_defines;
const inkling_prep_f16_defines = [_][]const u8{kv_f16_define};

const q8_batch_defines = [_][]const u8{
    print("B_TILE={d}u", .{limits.q8_batch_b_tile}),
    print("N_TILE={d}u", .{limits.q8_batch_n_tile}),
};
const q4_batch_defines = [_][]const u8{
    print("B_TILE={d}u", .{limits.q4_batch_b_tile}),
    print("N_TILE={d}u", .{limits.q4_batch_n_tile}),
};
const q2_batch_defines = [_][]const u8{
    print("B_TILE={d}u", .{limits.q2_batch_b_tile}),
    print("N_TILE={d}u", .{limits.q2_batch_n_tile}),
};
const gemm_defines = [_][]const u8{
    print("BM={d}u", .{limits.gemm_m_tile}),
    print("BN={d}u", .{limits.gemm_n_tile}),
    print("BK={d}u", .{limits.gemm_k_tile}),
    print("LDS_PAD={d}u", .{limits.gemm_lds_pad}),
};
/// The Q2_0 form of the GEMM source. A k-tile stays 32 values, half a Q2_0 block, because a tile of
/// 64 values passes the 32 KiB LDS limit.
const gemm_q2_defines = gemm_defines ++ [_][]const u8{"W_Q2_0"};
const gdn_scan_defines = [_][]const u8{
    print("CSUB={d}u", .{limits.gdn_scan_sub}),
    print("W={d}u", .{limits.gdn_scan_cols}),
    print("DH={d}u", .{limits.gdn_head_dim}),
};
const subgroup_defines = [_][]const u8{
    print("LDS_CAPACITY={d}", .{limits.subgroup_lds_capacity}),
    print("GRID_X={d}u", .{limits.reduce_grid_x}),
};

const reduce_defines = [_][]const u8{
    print("GRID_X={d}u", .{limits.reduce_grid_x}),
};

const moe_groups_defines = [_][]const u8{
    print("EXPERTS_MAX={d}u", .{limits.moe_experts_max}),
    print("PAIRS_MAX={d}u", .{limits.moe_group_pairs_max}),
};

/// The GDN kernels of a file that folds `ssm_out` in the grouped head order.
const grouped_heads_define = "GROUPED_HEADS";
const gdn_grouped_defines = [_][]const u8{grouped_heads_define};
const gdn_scan_grouped_defines = gdn_scan_defines ++ gdn_grouped_defines;

/// The include file tests the value in an `#if`, so the value takes no `u` suffix.
const hadamard_defines = [_][]const u8{
    print("HADAMARD_BLOCK={d}", .{limits.hadamard_block}),
};
const hadamard_includes = [_][]const u8{"hadamard_block.glsl"};

/// The Q8_0 reduce shader sizes its arrays by OUTPUTS, so the value takes no `u` suffix.
const q8_reduce_defines = reduce_defines ++ [_][]const u8{
    print("OUTPUTS={d}", .{limits.reduce_workgroup_outputs}),
};

// -- constants: shader table ------------------------------------------------

const shader_dir = "src/ops_vulkan/shaders";

/// The shaders that `-Druntime=vulkan` compiles. To add a kernel, add one entry and the `.comp`
/// file. A variant compiles the source of another shader with other defines. An entry names every
/// file that its source includes. The expert kernels and the gated residual kernels keep their
/// rows in table files of `src/ops_vulkan/shaders`, so each kernel area edits a file of its own.
const vulkan_shaders = [_]ShaderRow{
    .{ .name = "vec_add" },
    .{ .name = "linear_q8_0" },
    .{ .name = "linear_q8_0_reduce", .defines = &q8_reduce_defines },
    .{ .name = "linear_q4_0_reduce", .defines = &reduce_defines },
    .{ .name = "linear_q8_0_subgroup", .defines = &subgroup_defines },
    .{ .name = "linear_q8_0_batch", .defines = &q8_batch_defines },
    .{ .name = "linear_q8_0_gemm", .defines = &gemm_defines },
    .{ .name = "linear_q4_0_batch", .defines = &q4_batch_defines },
    spanVariant("linear_q2_0_span_rows1", "linear_q2_0_span", &spanDefines(1)),
    spanVariant("linear_q2_0_span_rows2", "linear_q2_0_span", &spanDefines(2)),
    spanVariant("linear_q2_0_span_rows3", "linear_q2_0_span", &spanDefines(3)),
    spanVariant("linear_q2_0_span_rows4", "linear_q2_0_span", &spanDefines(4)),
    spanVariant("linear_q2_0_span_rows5", "linear_q2_0_span", &spanDefines(5)),
    spanVariant("linear_q2_0_span_rows6", "linear_q2_0_span", &spanDefines(6)),
    spanVariant("linear_q2_0_span_rows7", "linear_q2_0_span", &spanDefines(7)),
    spanVariant("linear_q2_0_span_rows8", "linear_q2_0_span", &spanDefines(8)),
    .{ .name = "linear_q2_0_batch", .defines = &q2_batch_defines },
    .variant("linear_q2_0_gemm", "linear_q8_0_gemm", &gemm_q2_defines),
    .{ .name = "linear_f32_reduce", .defines = &reduce_defines },
    .{ .name = "rmsnorm_batch" },
    .{ .name = "rope_multi_batch" },
    .{ .name = "attention_batch", .defines = &attention_defines },
    .{ .name = "attention_multi_stream", .defines = &attention_defines },
    .{ .name = "residual_add" },
    .{ .name = "swiglu" },
    .{ .name = "rmsnorm" },
    .{ .name = "rope" },
    .{ .name = "rope_multi" },
    .{ .name = "attention", .defines = &attention_defines },
    .{ .name = "gdn_decode" },
    .{ .name = "gdn_chunk_conv" },
    .{ .name = "gdn_chunk_scan", .defines = &gdn_scan_defines },
    .{ .name = "gdn_chunk_norm" },
    .{ .name = "sigmoid_gate" },
    .{ .name = "qwen_qk_norm" },
    .{ .name = "nextn_pair" },
    .{ .name = "kv_commit_f16" },
    .variant("attention_f16", "attention", &attention_f16_defines),
    .variant("attention_batch_f16", "attention_batch", &attention_f16_defines),
    .variant("attention_multi_stream_f16", "attention_multi_stream", &attention_f16_defines),
    .{
        .name = "attention_split",
        .defines = &attention_split_defines,
        .includes = &attention_split_includes,
    },
    .{
        .name = "attention_split_f16",
        .source = "attention_split",
        .defines = &attention_split_f16_defines,
        .includes = &attention_split_includes,
    },
    .{ .name = "attention_merge", .defines = &attention_defines },
    .{ .name = "memory_roof_read" },
    .{ .name = "hadamard_rotate", .defines = &hadamard_defines, .includes = &hadamard_includes },
    .variant("gdn_decode_grouped", "gdn_decode", &gdn_grouped_defines),
    table_gated.gdnLanes("gdn_decode_heads1", &.{}, 1),
    table_gated.gdnLanes("gdn_decode_heads2", &.{}, 2),
    table_gated.gdnLanes("gdn_decode_grouped_heads3", &gdn_grouped_defines, 3),
    .variant("gdn_chunk_scan_grouped", "gdn_chunk_scan", &gdn_scan_grouped_defines),
    .variant("gdn_chunk_norm_grouped", "gdn_chunk_norm", &gdn_grouped_defines),
    .{ .name = "inkling_mix" },
    .{ .name = "inkling_gate" },
    .{ .name = "inkling_control" },
    .{ .name = "inkling_prep" },
    .variant("inkling_prep_f16", "inkling_prep", &inkling_prep_f16_defines),
    .{ .name = "inkling_conv_res" },
    .{ .name = "moe_sum_conv" },
    .{ .name = "moe_topk", .defines = &moe_topk_defines },
    .{ .name = "moe_groups", .defines = &moe_groups_defines },
    .{
        .name = "attention_split_rel",
        .source = "attention_split",
        .defines = &attention_split_rel_defines,
        .includes = &attention_split_includes,
    },
    .{
        .name = "attention_split_rel_f16",
        .source = "attention_split",
        .defines = &attention_split_rel_f16_defines,
        .includes = &attention_split_includes,
    },
    .variant("attention_merge_rel", "attention_merge", &attention_merge_rel_defines),
    // The sparse attention form reads the KV through a selection list.
    .{
        .name = "attention_split_select",
        .source = "attention_split",
        .defines = &(attention_split_defines ++ [_][]const u8{"SELECT"}),
        .includes = &attention_split_includes,
    },
    .{
        .name = "attention_split_select_f16",
        .source = "attention_split",
        .defines = &(attention_split_f16_defines ++ [_][]const u8{"SELECT"}),
        .includes = &attention_split_includes,
    },
} ++ spanFamily("linear_q2_0_group", "linear_q2_0_span", &.{"GROUPED"}) ++
    spanFamily("linear_iq4_nl_group", "linear_iq4_nl_group", &.{}) ++
    spanFamily("linear_iq2_xxs_group", "linear_iq2_xxs_group", &.{}) ++
    spanFamily("linear_iq2_xxs_situ", "linear_iq2_xxs_group", &.{"SITU"}) ++
    spanFamily("linear_q6_k_span", "linear_q6_k_span", &.{}) ++
    spanFamily("linear_q6_k_softcap", "linear_q6_k_span", &.{"SOFTCAP"}) ++
    spanFamily("linear_q2_0_frames", "linear_q2_0_span", &.{ "GROUPED", frames_define }) ++
    spanFamily("linear_iq4_nl_frames", "linear_iq4_nl_group", &.{frames_define}) ++
    spanFamily("linear_iq2_xxs_situ_frames", "linear_iq2_xxs_group", &.{ "SITU", frames_define }) ++
    table_experts.rows ++ table_gated.rows ++ study_shaders;

/// The study forms that `gpu-selftest moe --study q2down` and `--study kq`, `gdn --study g1`, and
/// `gated --study e0` compare with the production blobs. No runner binds them.
const study_shaders = [_]ShaderRow{
    studyQ2Down("study_q2_down_rows_named", "VARIANT=1"),
    studyQ2Down("study_q2_down_all_named", "VARIANT=2"),
    studyQ2Down("study_q2_down_late_levels", "VARIANT=3"),
    studyQ2Down("study_q2_down_outer_outputs", "VARIANT=4"),
    studyKq("study_kq_column", "VARIANT=1"),
    studyKq("study_kq_unit", "VARIANT=2"),
    studyKq("study_kq_walk", "VARIANT=3"),
    studyKq("study_kq_walk_unit", "VARIANT=4"),
    // The forms of the Qwen4 GDN step that `gpu-selftest gdn --study g1` compares with the
    // production blob. The pinned forms share the prefix of their `ordered_blobs` entry.
    .variant("study_gdn_precise_prod", "study_gdn_memory", &.{"PRECISE"}),
    .variant("study_gdn_open_hold", "study_gdn_hold", &.{}),
    .variant("study_gdn_precise_hold", "study_gdn_hold", &.{"PRECISE"}),
    .variant("study_gdn_precise_lanes", "study_gdn_hold", &.{
        "PRECISE",
        "HEAD_LANES",
        "V_PER_K=2",
    }),
    .variant("study_gdn_precise_halves", "study_gdn_parts", &.{ "V_PER_K=2", "PARTS=2" }),
    .variant("study_gdn_precise_quarters", "study_gdn_parts", &.{ "V_PER_K=2", "PARTS=4" }),
    // The form that `gpu-selftest gated --study e0` compares with the top k.
    .{ .name = "study_topk_word", .defines = &moe_topk_defines },
    // The indexer kernels that `gpu-selftest indexer` checks against the CPU selection.
    studyIndex("study_index_score", &.{"KERNEL=1"}),
    studyIndex("study_index_digit_recount", &.{"KERNEL=2"}),
    studyIndex("study_index_digit_carry", &.{ "KERNEL=2", "CARRY" }),
    studyIndex("study_index_list_recount", &.{"KERNEL=3"}),
    studyIndex("study_index_list_carry", &.{ "KERNEL=3", "CARRY" }),
};

/// The quantize epilogue of the q8 input form. The mix and control blobs that write an expert
/// input include it.
const q8_quantize_includes = [_][]const u8{"q8_quantize.glsl"};

/// The shaders of the q8 input form. Only `-Dmatmul-input=q8` compiles them into the binary, and
/// the lint compiles them in every build.
const q8_shaders = [_]ShaderRow{
    .{
        .name = "inkling_mix_q8",
        .source = "inkling_mix",
        .defines = &.{"Q8"},
        .includes = &q8_quantize_includes,
    },
    .{
        .name = "inkling_control_q8",
        .source = "inkling_control",
        .defines = &.{"Q8"},
        .includes = &q8_quantize_includes,
    },
} ++ spanFamilyOf("linear_iq2_xxs_q8", "linear_iq2_xxs_q8", &.{}, "INPUT_Q8") ++
    spanFamilyOf("linear_iq2_xxs_q8_situ", "linear_iq2_xxs_q8", &.{"SITU"}, "INPUT_Q8");

// -- constants: integration tests -------------------------------------------

// Integration tests live under tests/ and run the engine against real files on disk. A test finds
// its fixture through `test_fixtures`. A missing file skips the test when no models directory is
// set, and fails it when the set directory lacks the file.

const cpu_integration_tests = [_][]const u8{
    "tests/gguf_smollm2_test.zig",
    "tests/tokenizer_smollm2_test.zig",
    "tests/tokenizer_llama3_test.zig",
    "tests/tokenizer_qwen_test.zig",
    "tests/tokenizer_inkling_test.zig",
    "tests/tokenizer_qwen4_test.zig",
    "tests/chat_prompt_test.zig",
    "tests/chat_format_test.zig",
    "tests/snapshot_smollm2_test.zig",
    "tests/llama_session_equivalence_test.zig",
    "tests/llama_prefix_runner_test.zig",
    "tests/serve_integration_test.zig",
    "tests/serve_resume_test.zig",
    "tests/client_compaction_test.zig",
    "tests/zmq_interop_test.zig",
    "tests/openai_integration_test.zig",
    "tests/qwen_session_equivalence_test.zig",
    "tests/qwen_prefix_runner_test.zig",
    "tests/cpu_prefill_chunk_test.zig",
    "tests/qwen_draft_round_test.zig",
    "tests/tidy_test.zig",
};

/// The tests that need the Vulkan context and the kernels alone. Each one references the `vulkan`
/// module and the SPIR-V imports, so it compiles only under `-Druntime=vulkan`.
const vulkan_integration_tests = [_][]const u8{
    "tests/vulkan_vec_add_test.zig",
    "tests/vulkan_kv_commit_f16_test.zig",
    "tests/vulkan_linear_q8_0_test.zig",
    "tests/vulkan_moe_test.zig",
    "tests/vulkan_q6_k_head_test.zig",
    "tests/vulkan_hadamard_rotate_test.zig",
    "tests/vulkan_gdn_head_order_test.zig",
    "tests/vulkan_gdn_forms_test.zig",
    "tests/vulkan_attention_test.zig",
    "tests/vulkan_prefill_kernels_test.zig",
    "tests/vulkan_inkling_kernels_test.zig",
    "tests/vulkan_inkling_attention_test.zig",
    "tests/vulkan_kquant_group_test.zig",
    "tests/vulkan_gated_residual_test.zig",
    "tests/vulkan_indexer_test.zig",
};

/// The tests that reach a fused or a hybrid runner. `src/main.zig` re-exports those runners under
/// `use_vulkan_fused_ops` alone, so these tests compile only under `-Dops-backend=vulkan_fused`.
const fused_integration_tests = [_][]const u8{
    "tests/llama_vulkan_serve_equivalence_test.zig",
    "tests/qwen_vulkan_serve_equivalence_test.zig",
    "tests/qwen_vulkan_rotation_test.zig",
    "tests/qwen_vulkan_draft_round_test.zig",
    "tests/inkling_vulkan_runner_test.zig",
    "tests/vulkan_expert_frames_test.zig",
    "tests/inkling_vulkan_frames_test.zig",
    "tests/llama_hybrid_residency_test.zig",
    "tests/llama_hybrid_serve_test.zig",
    "tests/qwen4_vulkan_runner_test.zig",
    "tests/qwen4_vulkan_frames_test.zig",
};

/// The tests of the q8 input form. They reference the q8 blobs, so they compile only under
/// `-Druntime=vulkan -Dmatmul-input=q8`.
const q8_integration_tests = [_][]const u8{
    "tests/vulkan_q8_input_test.zig",
};

const all_integration_tests = cpu_integration_tests ++ vulkan_integration_tests ++
    fused_integration_tests ++ q8_integration_tests;

// -- constants: option help -------------------------------------------------

const ops_backend_help = "Op kernel backend. 'auto' (default) picks the strongest variant whose " ++
    "OpRequires the target satisfies. 'naive' = scalar f32 reference. 'simd' = @Vector(8) " ++
    "path for x86_64 with AVX2+FMA or aarch64 with NEON. The build fails on any other target.";

const runtime_help = "Dispatch runtime. 'cpu' = the ops/ variants alone. " ++
    "'vulkan' = also compile src/ops_vulkan/shaders/*.comp to SPIR-V with glslc, " ++
    "and pull vulkan-zig as a build dependency. The binary opens the Vulkan loader at run time. " ++
    "It needs glslc on PATH and the Vulkan registry (see -Dvk-registry). " ++
    "The default is 'vulkan' for a GPU ops backend, otherwise 'cpu'.";

const attn_kernel_help = "GPU attention kernel set. " ++
    "'split' (default) = the resident kernels inside one split and the split " ++
    "and merge passes past it. A CPU build ignores it.";

const matmul_input_help = "Input form of the quantized matmuls. " ++
    "'f32' (default) = every matmul reads f32 inputs. " ++
    "'q8' = a matmul with a q8 kernel in the build reads its input as 8-bit values in blocks of " ++
    "32 with one f32 scale each, and every other matmul keeps f32. Today one matmul has a q8 " ++
    "kernel: the IQ2_XXS expert gate-up of the Inkling runner on vulkan_fused. " ++
    "A q8 GPU build needs a device with the integer dot product.";

const vk_registry_help = "Path to the Vulkan registry XML (vk.xml). " ++
    "The build reads it only under -Druntime=vulkan. " ++
    "The default is the Ubuntu and Debian libvulkan-dev location. " ++
    "On a Windows host it is the registry of the Vulkan SDK that VULKAN_SDK names.";

const trace_help = "Compile the trace: the span sites, the per-op CPU timer, " ++
    "and the layer, dispatch, and token log scopes. The default is false in every mode. " ++
    "A trace still needs $ZIGFERENCER_TRACE_OUT, and a log scope needs $ZIGFERENCER_LOG.";

// GPU tests run one at a time on a shared device, so the suite needs to run a single named test.
// A filtered-out test never executes, so its binary touches no device.
const test_filter_help = "Run only tests whose name contains this string (repeatable).";

const test_threads_help = "Pool threads of the runner tests whose thread count is incidental " ++
    "(default 4, at least 1). Serial reference runs keep 1 thread.";

const llvm_help =
    "Build both executables and every test binary with the LLVM code generator (default: " ++
    "the Zig choice for the target). " ++
    "A debugger shows local variables only in an LLVM Debug build.";

const test_bin_help = "The test binary that test-install puts at zig-out/test/<name>: " ++
    "unit (the tests of src/ outside src/dev/), dev_unit (the tests of src/dev/), " ++
    "or the stem of a tests/*_test.zig file (default unit).";

// -- types ------------------------------------------------------------------

const OpsBackendOption = enum { auto, naive, simd, simd_pf, vulkan_fused };
const OpsBackendResolved = enum { naive, simd, simd_pf, vulkan_fused };
const RuntimeOption = enum { cpu, vulkan };
const AttnKernelOption = enum { split };
const MatmulInputOption = enum { f32, q8 };

/// The build options, resolved once by `readConfig`.
const Config = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    runtime: RuntimeOption,
    ops_backend: OpsBackendResolved,
    attn_kernel: AttnKernelOption,
    matmul_input: MatmulInputOption,
    vk_registry: []const u8,
    trace_hot: bool,
    test_filters: []const []const u8,
    test_threads: u32,
    use_llvm: ?bool,
    test_bin: []const u8,
};

const Modules = struct {
    build_options: *Module,
    test_options: *Module,
    exe: *Module,
    dev: *Module,
};

// -- api --------------------------------------------------------------------

pub fn build(b: *std.Build) void {
    const config = readConfig(b);
    const modules = addModules(b, config);

    if (config.runtime == .vulkan) {
        wireVulkan(b, config, modules);
    }

    const exe = addExecutables(b, config, modules);
    addCheck(b, modules);
    addRun(b, exe);

    const test_step = addTests(b, config, modules);
    addFmtCheck(b, test_step);

    addBench(b, config, modules);
    addSimdProbe(b, config, modules);
    addShaderLint(b, config, test_step);
}

// -- helpers: options -------------------------------------------------------

/// Read every build option. `--help` lists the options in this order.
fn readConfig(b: *std.Build) Config {
    const target = resolveTarget(b);
    const optimize = b.standardOptimizeOption(.{});
    const requested_backend =
        b.option(OpsBackendOption, "ops-backend", ops_backend_help) orelse .auto;
    const requested_runtime = b.option(RuntimeOption, "runtime", runtime_help);
    // A GPU backend cannot run without the Vulkan runtime, so it selects the runtime by itself.
    const runtime: RuntimeOption = requested_runtime orelse switch (requested_backend) {
        .vulkan_fused => .vulkan,
        else => .cpu,
    };

    return .{
        .target = target,
        .optimize = optimize,
        .runtime = runtime,
        .ops_backend = resolveOpsBackend(requested_backend, target, runtime),
        .attn_kernel = b.option(AttnKernelOption, "attn-kernel", attn_kernel_help) orelse .split,
        .matmul_input = b.option(MatmulInputOption, "matmul-input", matmul_input_help) orelse .f32,
        .vk_registry = b.option([]const u8, "vk-registry", vk_registry_help) orelse
            defaultVkRegistry(b),
        .trace_hot = b.option(bool, "trace", trace_help) orelse false,
        .test_filters = b.option([]const []const u8, "test-filter", test_filter_help) orelse &.{},
        .test_threads = checkTestThreads(b.option(u32, "test-threads", test_threads_help) orelse 4),
        .use_llvm = b.option(bool, "llvm", llvm_help),
        .test_bin = b.option([]const u8, "test-bin", test_bin_help) orelse "unit",
    };
}

/// Resolve `-Dtarget` and `-Dcpu`. A build that names an x86_64 target and no CPU gets the
/// `x86_64_v3` level, which has AVX2 and FMA. Without this rule such a target has the baseline CPU,
/// and `auto` then selects `naive` with no message. A build with no `-Dtarget` keeps the CPU of the
/// host, and an explicit `-Dcpu` always wins.
fn resolveTarget(b: *std.Build) std.Build.ResolvedTarget {
    var query = b.standardTargetOptionsQueryOnly(.{});
    if (query.cpu_arch == .x86_64 and query.cpu_model == .determined_by_arch_os) {
        query.cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64_v3 };
    }
    // Std compiles unix sockets in only for a Windows minimum of 1803 or later (`Io/net.zig`).
    // A native build takes the version of the host, and a minimum that the user names stays.
    if (query.os_tag == .windows and query.os_version_min == null) {
        query.os_version_min = .{ .windows = .win10_rs5 };
    }

    return b.resolveTargetQuery(query);
}

/// The registry path when the user names none. A Windows host has no fixed place for the file,
/// so the build takes it from the Vulkan SDK that `VULKAN_SDK` names. Every other host keeps the
/// libvulkan-dev path of Ubuntu and Debian.
fn defaultVkRegistry(b: *std.Build) []const u8 {
    const linux_path = "/usr/share/vulkan/registry/vk.xml";
    if (builtin.os.tag != .windows) return linux_path;

    const sdk = b.graph.environ_map.get("VULKAN_SDK") orelse return linux_path;
    return b.pathJoin(&.{ sdk, "share", "vulkan", "registry", "vk.xml" });
}

fn checkTestThreads(test_threads: u32) u32 {
    if (test_threads == 0) @panic("-Dtest-threads must be at least 1");
    return test_threads;
}

/// Map `-Dops-backend` to a concrete variant. `.auto` picks the strongest variant that the target
/// satisfies: `simd_pf` on x86_64 with AVX2+FMA or on aarch64 with NEON. An explicit choice on an
/// unsupported target fails the build.
fn resolveOpsBackend(
    requested: OpsBackendOption,
    target: std.Build.ResolvedTarget,
    runtime: RuntimeOption,
) OpsBackendResolved {
    const needs_simd = " needs AVX2+FMA on x86_64 or NEON on aarch64. This target lacks it. " ++
        "Use -Dops-backend=naive or =auto.";
    // The vulkan runtime owns the shader compiles and the vulkan-zig import. Without this refusal
    // the build fails later at a confusing missing-import error.
    const needs_vulkan = " needs -Druntime=vulkan to wire the shaders and the Vulkan bindings.";

    const simd_ok = simdBackendSupportedBy(target.result.cpu);
    const vulkan_ok = runtime == .vulkan;
    return switch (requested) {
        .naive => .naive,
        .simd => if (simd_ok) .simd else @panic("ops-backend=simd" ++ needs_simd),
        .simd_pf => if (simd_ok) .simd_pf else @panic("ops-backend=simd_pf" ++ needs_simd),
        .vulkan_fused => if (vulkan_ok)
            .vulkan_fused
        else
            @panic("ops-backend=vulkan_fused" ++ needs_vulkan),
        .auto => if (simd_ok) .simd_pf else .naive,
    };
}

/// The build-time mirror of the simd requirements in `core/op_requires.zig`: x86_64 with AVX2 and
/// FMA, or aarch64 with NEON. The `pub const requires` of the variant file is the source of truth.
/// The two must agree.
fn simdBackendSupportedBy(cpu: std.Target.Cpu) bool {
    return switch (cpu.arch) {
        .x86_64 => std.Target.x86.featureSetHas(cpu.features, .avx2) and
            std.Target.x86.featureSetHas(cpu.features, .fma),
        .aarch64 => std.Target.aarch64.featureSetHas(cpu.features, .neon),
        else => false,
    };
}

/// The CPU variant of a binary. A GPU binary still owns runners that the GPU does not cover, such
/// as the qwen session runner on a fused build. They must run on the strongest CPU variant.
fn cpuOpsBackend(config: Config) OpsBackendResolved {
    const simd_ok = simdBackendSupportedBy(config.target.result.cpu);
    return switch (config.ops_backend) {
        .naive, .simd, .simd_pf => config.ops_backend,
        .vulkan_fused => if (simd_ok) .simd_pf else .naive,
    };
}

// -- helpers: modules -------------------------------------------------------

fn addModules(b: *std.Build, config: Config) Modules {
    const test_options = addTestOptions(b, config);
    const build_options = addBuildOptions(b, config);

    const exe = createExeModule(b, config, "src/main.zig", &.{
        .{ .name = "build_options", .module = build_options },
    });
    // The developer executable builds on `exe` with the same target and optimize mode, so the
    // engine code of the two binaries is equal.
    const dev = createExeModule(b, config, "src/dev/dev_main.zig", &.{
        .{ .name = "zigferencer", .module = exe },
        .{ .name = "build_options", .module = build_options },
    });

    // A dependent package reads the engine with `dep.module("zigferencer")`.
    b.modules.put(b.allocator, "zigferencer", exe) catch @panic("OOM");

    return .{
        .build_options = build_options,
        .test_options = test_options,
        .exe = exe,
        .dev = dev,
    };
}

fn createExeModule(
    b: *std.Build,
    config: Config,
    root_source_file: []const u8,
    imports: []const Module.Import,
) *Module {
    return b.createModule(.{
        .root_source_file = b.path(root_source_file),
        .target = config.target,
        .optimize = config.optimize,
        .imports = imports,
        // The perf profiler walks the call stacks by the frame pointer.
        .omit_frame_pointer = false,
    });
}

fn addBuildOptions(b: *std.Build, config: Config) *Module {
    const cpu_ops = cpuOpsBackend(config);

    const options = b.addOptions();
    options.addOption(bool, "cpu_ops_simd", cpu_ops == .simd);
    options.addOption(bool, "cpu_ops_simd_pf", cpu_ops == .simd_pf);
    options.addOption(bool, "use_vulkan_fused_ops", config.ops_backend == .vulkan_fused);
    options.addOption([]const u8, "ops_backend", @tagName(config.ops_backend));
    options.addOption(bool, "use_vulkan", config.runtime == .vulkan);
    options.addOption([]const u8, "runtime", @tagName(config.runtime));
    options.addOption(bool, "trace_hot", config.trace_hot);
    options.addOption(AttnKernelOption, "attn_kernel", config.attn_kernel);
    options.addOption(MatmulInputOption, "matmul_input", config.matmul_input);
    return options.createModule();
}

fn addTestOptions(b: *std.Build, config: Config) *Module {
    const options = b.addOptions();
    options.addOption(u32, "test_threads", config.test_threads);
    return options.createModule();
}

// -- helpers: executables ---------------------------------------------------

/// Add the release executable to the default install step and the developer executable to `dev`.
/// The developer executable holds the release commands plus the benches, the kernel checks, the
/// demo, and the tokenizer dump.
fn addExecutables(b: *std.Build, config: Config, modules: Modules) *Compile {
    const exe = b.addExecutable(.{
        .name = "zigferencer",
        .root_module = modules.exe,
        .use_llvm = config.use_llvm,
    });
    // A build id lets perf cache each binary by its id.
    exe.build_id = .fast;
    b.installArtifact(exe);

    const dev_exe = b.addExecutable(.{
        .name = "zigferencer-dev",
        .root_module = modules.dev,
        .use_llvm = config.use_llvm,
    });
    dev_exe.build_id = .fast;
    const dev_step = b.step("dev", "Build and install zigferencer-dev");
    dev_step.dependOn(&b.addInstallArtifact(dev_exe, .{}).step);

    return exe;
}

// -- helpers: check and run -------------------------------------------------

/// ZLS runs this step for diagnostics, so that named imports such as `@import("build_options")`
/// resolve in the editor.
fn addCheck(b: *std.Build, modules: Modules) void {
    const check_step = b.step("check", "Type-check without producing artifacts (used by ZLS)");

    const check_exe = b.addExecutable(.{ .name = "zigferencer-check", .root_module = modules.exe });
    check_step.dependOn(&check_exe.step);

    const check_dev_exe = b.addExecutable(.{
        .name = "zigferencer-dev-check",
        .root_module = modules.dev,
    });
    check_step.dependOn(&check_dev_exe.step);
}

fn addRun(b: *std.Build, exe: *Compile) void {
    const run_step = b.step("run", "Run zigferencer");
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| {
        run_cmd.addArgs(args);
    }

    run_step.dependOn(&run_cmd.step);
}

// -- helpers: tests ---------------------------------------------------------

/// Add the test steps and return `test`, so that later areas can add to it.
fn addTests(b: *std.Build, config: Config, modules: Modules) *Step {
    // Declare the steps.
    const test_step = b.step("test", "Run zigferencer tests");
    // This step compiles a test that cannot run where the build runs, such as a GPU test on a host
    // without a device.
    const test_build_step = b.step("test-build", "Compile all tests without running them");
    const test_install_step = b.step(
        "test-install",
        "Install the test binary of -Dtest-bin at zig-out/test/<name> for a debugger",
    );
    // The unit tests alone run in seconds in Debug, so a gate that runs the whole suite in an
    // optimized mode keeps their Debug checks here.
    const test_unit_step = b.step("test-unit", "Run the unit tests of src/ only");

    // Add the unit tests of both executables.
    var binaries: std.ArrayList(*Compile) = .empty;

    const unit_tests = b.addTest(.{
        .name = "unit",
        .root_module = modules.exe,
        .filters = config.test_filters,
        .use_llvm = config.use_llvm,
    });
    const dev_unit_tests = b.addTest(.{
        .name = "dev_unit",
        .root_module = modules.dev,
        .filters = config.test_filters,
        .use_llvm = config.use_llvm,
    });

    for ([_]*Compile{ unit_tests, dev_unit_tests }) |binary| {
        binaries.append(b.allocator, binary) catch @panic("OOM");

        const run_binary = addTestRun(b, binary);
        test_step.dependOn(&run_binary.step);
        test_build_step.dependOn(&binary.step);
        test_unit_step.dependOn(&run_binary.step);
    }

    // Add the shader lint tests.
    const lint_tests = b.addTest(.{
        .name = "shader_lint",
        .root_module = createLintModule(b, config.target, config.optimize),
        .filters = config.test_filters,
        .use_llvm = config.use_llvm,
    });
    binaries.append(b.allocator, lint_tests) catch @panic("OOM");

    const run_lint_tests = addTestRun(b, lint_tests);
    test_step.dependOn(&run_lint_tests.step);
    test_build_step.dependOn(&lint_tests.step);
    test_unit_step.dependOn(&run_lint_tests.step);

    // Add the integration tests.
    requireListed(b, &all_integration_tests);

    for (integrationTestPaths(config)) |path| {
        const binary = addIntegrationTest(b, config, modules, path);
        binaries.append(b.allocator, binary) catch @panic("OOM");

        const run_binary = addTestRun(b, binary);
        // The tidy test reads the source tree through relative paths.
        if (std.mem.eql(u8, path, "tests/tidy_test.zig")) {
            run_binary.setCwd(b.path("."));
        }

        test_step.dependOn(&run_binary.step);
        test_build_step.dependOn(&binary.step);
    }

    // Wire the install step.
    wireTestInstall(b, test_install_step, config.test_bin, binaries.items);
    return test_step;
}

/// The lists follow the two levels of the Vulkan aliases in `src/main.zig`, and the q8 tests join
/// a q8 build.
fn integrationTestPaths(config: Config) []const []const u8 {
    if (config.runtime != .vulkan) return &cpu_integration_tests;
    const q8 = config.matmul_input == .q8;
    const kernel_tests = cpu_integration_tests ++ vulkan_integration_tests;
    if (config.ops_backend == .vulkan_fused) {
        const fused_tests = kernel_tests ++ fused_integration_tests;
        return if (q8) &(fused_tests ++ q8_integration_tests) else &fused_tests;
    }
    return if (q8) &(kernel_tests ++ q8_integration_tests) else &kernel_tests;
}

fn addIntegrationTest(b: *std.Build, config: Config, modules: Modules, path: []const u8) *Compile {
    const module = b.createModule(.{
        .root_source_file = b.path(path),
        .target = config.target,
        .optimize = config.optimize,
        .imports = &.{
            .{ .name = "zigferencer", .module = modules.exe },
            .{ .name = "test_options", .module = modules.test_options },
        },
    });
    // The interop test opens the system libzmq with `dlopen`. The pure-Zig ELF loader does not
    // resolve the dependencies of that library.
    if (std.mem.eql(u8, path, "tests/zmq_interop_test.zig")) {
        module.link_libc = true;
    }

    return b.addTest(.{
        .name = std.fs.path.stem(path),
        .root_module = module,
        .filters = config.test_filters,
        .use_llvm = config.use_llvm,
    });
}

fn addTestRun(b: *std.Build, binary: *Compile) *Step.Run {
    const run = b.addRunArtifact(binary);
    // The model tests read files and environment variables that the build graph does not see, so
    // a cached pass can hide a missing model.
    run.has_side_effects = true;
    return run;
}

/// Make `test-install` install the binary that `-Dtest-bin` names, so only that binary compiles for
/// the step. An unknown name fails the step alone, and the other steps of the build stay usable.
fn wireTestInstall(
    b: *std.Build,
    test_install_step: *Step,
    test_bin: []const u8,
    binaries: []const *Compile,
) void {
    var names: std.ArrayList(u8) = .empty;
    for (binaries, 0..) |binary, index| {
        if (std.mem.eql(u8, test_bin, binary.name)) {
            test_install_step.dependOn(&installTestBin(b, binary).step);
            return;
        }

        const separator = if (index == 0) "" else ", ";
        names.print(b.allocator, "{s}{s}", .{ separator, binary.name }) catch @panic("OOM");
    }

    const message = b.fmt(
        "-Dtest-bin={s} names no test binary of this build. Valid names: {s}",
        .{ test_bin, names.items },
    );
    test_install_step.dependOn(&b.addFail(message).step);
}

/// Install a test binary at `zig-out/test/<name>`, apart from the release executables.
fn installTestBin(b: *std.Build, binary: *Compile) *Step.InstallArtifact {
    std.debug.assert(binary.kind == .@"test");

    return b.addInstallArtifact(binary, .{ .dest_dir = .{ .override = .{ .custom = "test" } } });
}

/// Fail the build when a `tests/*_test.zig` file sits in none of the lists. Such a file never runs,
/// and nothing else says so.
fn requireListed(b: *std.Build, listed: []const []const u8) void {
    const io = b.graph.io;

    // A fetched package can omit tests/. Then the check has nothing to read.
    var dir = b.build_root.handle.openDir(io, "tests", .{ .iterate = true }) catch |err| {
        switch (err) {
            error.FileNotFound => return,
            else => std.debug.panic("cannot open tests/: {s}", .{@errorName(err)}),
        }
    };
    defer dir.close(io);

    var it = dir.iterate();
    while (it.next(io) catch |err| {
        std.debug.panic("cannot read tests/: {s}", .{@errorName(err)});
    }) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, "_test.zig")) continue;

        const found = for (listed) |path| {
            if (std.mem.eql(u8, path["tests/".len..], entry.name)) break true;
        } else false;

        if (!found) {
            std.debug.panic("tests/{s} is in no test list in build.zig", .{entry.name});
        }
    }
}

// -- helpers: format check --------------------------------------------------

/// `test` depends on the format check, so unformatted code blocks the test suite.
fn addFmtCheck(b: *std.Build, test_step: *Step) void {
    const check_fmt_step = b.step("check-fmt", "Verify all source is zig-fmt clean");
    const fmt_check = b.addFmt(.{
        .paths = &.{ "src", "tests", "tools", "build.zig", "build.zig.zon" },
        .check = true,
    });
    check_fmt_step.dependOn(&fmt_check.step);
    test_step.dependOn(&fmt_check.step);
}

// -- helpers: bench and probe -----------------------------------------------

fn addBench(b: *std.Build, config: Config, modules: Modules) void {
    const bench_exe = addToolExe(b, config, modules, .{
        .name = "zigferencer-bench",
        .root_source_file = "tools/bench.zig",
    });

    const bench_step = b.step("bench", "Run op micro-benchmarks");
    const run_bench = b.addRunArtifact(bench_exe);
    if (config.optimize == .Debug) {
        run_bench.step.dependOn(debugNoteStep(
            b,
            "bench times Debug kernels. Pass -Doptimize=ReleaseFast for real numbers.",
        ));
    }

    if (b.args) |args| {
        run_bench.addArgs(args);
    }

    bench_step.dependOn(&run_bench.step);

    // Some kernels have their only caller in the bench, so no other step type-checks those calls.
    // This step also compiles the Vulkan entries on a host without a device.
    const bench_build_step = b.step("bench-build", "Compile the bench without running it");
    bench_build_step.dependOn(&bench_exe.step);
}

/// The probe pins every op kernel to a standalone symbol, so `tools/simd-report.sh` can read each
/// one. The step installs the assembly and never runs the probe. The probe source says why the
/// release binary cannot serve instead.
fn addSimdProbe(b: *std.Build, config: Config, modules: Modules) void {
    const probe_exe = addToolExe(b, config, modules, .{
        .name = "zigferencer-simd-probe",
        .root_source_file = "tools/simd_probe.zig",
    });

    const probe_step = b.step(
        "simd-probe",
        "Emit per-op target-native assembly (for tools/simd-report.sh)",
    );
    // The emitted `.s` is target-native for any backend Zig can compile, so the report works under
    // cross-compilation and needs no multi-arch objdump. The script finds the fixed install path.
    const probe_asm = b.addInstallFile(probe_exe.getEmittedAsm(), "zigferencer-simd-probe.s");
    probe_step.dependOn(&probe_asm.step);
    if (config.optimize == .Debug) {
        probe_step.dependOn(debugNoteStep(
            b,
            "simd-probe emits Debug assembly. Pass -Doptimize=ReleaseFast for the real report.",
        ));
    }
}

/// A tool root is always ReleaseFast, but the kernels come from the zigferencer module and follow
/// `-Doptimize`. A Debug build therefore gets a note from each tool step.
fn addToolExe(
    b: *std.Build,
    config: Config,
    modules: Modules,
    options: struct { name: []const u8, root_source_file: []const u8 },
) *Compile {
    const module = b.createModule(.{
        .root_source_file = b.path(options.root_source_file),
        .target = config.target,
        .optimize = .ReleaseFast,
        .imports = &.{
            .{ .name = "zigferencer", .module = modules.exe },
            .{ .name = "build_options", .module = modules.build_options },
        },
    });

    const exe = b.addExecutable(.{ .name = options.name, .root_module = module });
    exe.build_id = .fast;
    return exe;
}

/// A step that prints `note` when the build graph runs it.
fn debugNoteStep(b: *std.Build, comptime note: []const u8) *Step {
    const Note = struct {
        fn make(_: *Step, _: Step.MakeOptions) anyerror!void {
            std.debug.print("note: " ++ note ++ "\n", .{});
        }
    };

    const step = b.allocator.create(Step) catch @panic("OOM");
    step.* = Step.init(.{ .id = .custom, .name = "debug note", .owner = b, .makeFn = Note.make });
    return step;
}

// -- helpers: vulkan --------------------------------------------------------

/// Add vulkan-zig and compile `vulkan_shaders` to SPIR-V. Each blob becomes an anonymous import, so
/// source can call `@embedFile("vec_add.spv")` wherever the build wrote it.
fn wireVulkan(b: *std.Build, config: Config, modules: Modules) void {
    const exe_mod = modules.exe;
    // A lazy dependency is null on the first pass. The build runner then fetches it and runs
    // `build` again.
    const vk_dep = b.lazyDependency("vulkan", .{ .registry = config.vk_registry }) orelse return;
    exe_mod.addImport("vulkan", vk_dep.module("vulkan-zig"));
    modules.dev.addImport("vulkan", vk_dep.module("vulkan-zig"));

    // The Linux loader needs the TLS init of libc, and libc makes `std.DynLib` call `dlopen`.
    // Windows opens the loader through kernel32, so a Windows binary stays free of libc.
    if (config.target.result.os.tag == .linux) {
        exe_mod.link_libc = true;
    }

    for (vulkan_shaders) |shader| {
        addShaderImport(b, exe_mod, shader);
    }

    if (config.matmul_input == .q8) {
        for (q8_shaders) |shader| {
            addShaderImport(b, exe_mod, shader);
        }
    }
}

/// One study form of `study_q2_down.comp`: the grouped span defines at 8 rows and its variant.
fn studyQ2Down(comptime name: []const u8, comptime variant: []const u8) ShaderRow {
    const defines = spanDefines(limits.span_rows_max) ++ [_][]const u8{ "GROUPED", variant };
    return spanVariant(name, "study_q2_down", &defines);
}

/// One study form of `study_kq.comp`: the defines of the Q4_K gate-up frame blob at one row and its
/// variant. The column form includes the production body, and the others include the study body.
fn studyKq(comptime name: []const u8, comptime variant: []const u8) ShaderRow {
    const defines = spanDefines(1) ++ [_][]const u8{ "SWIGLU", frames_define, variant };
    return .{
        .name = name,
        .source = "study_kq",
        .defines = &defines,
        .includes = &.{ "span_body.glsl", "study_kq_body.glsl" },
    };
}

/// One kernel of `study_index.comp` at the indexer shape of the Qwen4 card: 4 heads of 128.
fn studyIndex(comptime name: []const u8, comptime extra: []const []const u8) ShaderRow {
    const defines = [_][]const u8{ "HEADS=4", "KEY_WIDTH=128" } ++ extra[0..extra.len].*;
    return .variant(name, "study_index", &defines);
}

fn addShaderImport(b: *std.Build, exe_mod: *Module, shader: ShaderRow) void {
    const import_name = b.fmt("{s}.spv", .{shader.name});
    const spv = addGlslc(b, shader, false);
    exe_mod.addAnonymousImport(import_name, .{ .root_source_file = spv });
}

/// Compile one shader entry and return the blob. The release build passes `strict = false`, because
/// a newer `glslc` can add a warning and the build must not depend on that. The lint passes true.
fn addGlslc(b: *std.Build, shader: ShaderRow, strict: bool) std.Build.LazyPath {
    // `--target-env=vulkan1.2` keeps the output within the version the target driver advertises.
    const glslc = b.addSystemCommand(&.{ "glslc", "--target-env=vulkan1.2", "-O" });
    if (strict) {
        glslc.addArg("-Werror");
    }

    for (shader.defines) |define| {
        glslc.addArg(b.fmt("-D{s}", .{define}));
    }

    glslc.addPrefixedDirectoryArg("-I", b.path(shader_dir));
    for (shader.includes) |include| {
        glslc.addFileInput(b.path(b.fmt("{s}/{s}", .{ shader_dir, include })));
    }

    const source = shader.source orelse shader.name;
    glslc.addFileArg(b.path(b.fmt("{s}/{s}.comp", .{ shader_dir, source })));
    glslc.addArg("-o");

    return glslc.addOutputFileArg(b.fmt("{s}.spv", .{shader.name}));
}

// -- helpers: shader lint ---------------------------------------------------

fn createLintModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *Module {
    return b.createModule(.{
        .root_source_file = b.path("tools/shader_lint.zig"),
        .target = target,
        .optimize = optimize,
    });
}

/// `lint-shaders` runs the style rules of `tools/shader_lint.zig` and needs no Vulkan SDK. Under
/// `-Druntime=vulkan` it also compiles each shader with `glslc -Werror` and runs `spirv-val`.
/// The step names its inputs, so `--watch` runs it again on a save. `test` depends on the style
/// rules alone, so a default `zig build test` stays free of a Vulkan SDK.
/// Add each file of the directory `path` as an input of `run`. The cache key of a directory
/// argument holds its path alone, so an edit of a file there leaves the step cached.
fn addDirectoryInputs(b: *std.Build, run: *Step.Run, path: []const u8) void {
    const io = b.graph.io;
    var dir = b.build_root.handle.openDir(io, path, .{ .iterate = true }) catch |err| {
        std.debug.panic("cannot open {s}: {s}", .{ path, @errorName(err) });
    };
    defer dir.close(io);

    var it = dir.iterate();
    while (it.next(io) catch |err| {
        std.debug.panic("cannot read {s}: {s}", .{ path, @errorName(err) });
    }) |entry| {
        if (entry.kind != .file) continue;
        run.addFileInput(b.path(b.fmt("{s}/{s}", .{ path, entry.name })));
    }
}

fn addShaderLint(b: *std.Build, config: Config, test_step: *Step) void {
    const lint_step = b.step(
        "lint-shaders",
        "Check the shader rules (with -Druntime=vulkan: also glslc -Werror and spirv-val)",
    );
    const lint_exe = b.addExecutable(.{
        .name = "shader-lint",
        .root_module = createLintModule(b, b.graph.host, .ReleaseSafe),
    });

    const run_lint = b.addRunArtifact(lint_exe);
    const lint_dirs = [_][]const u8{ shader_dir, "src/ops_vulkan/kernels" };
    for (lint_dirs) |dir| {
        run_lint.addDirectoryArg(b.path(dir));
        addDirectoryInputs(b, run_lint, dir);
    }
    run_lint.expectExitCode(0);
    lint_step.dependOn(&run_lint.step);
    test_step.dependOn(&run_lint.step);

    if (config.runtime != .vulkan) return;

    for (vulkan_shaders ++ q8_shaders) |shader| {
        const spirv_val = b.addSystemCommand(&.{ "spirv-val", "--target-env", "vulkan1.2" });
        spirv_val.addFileArg(addGlslc(b, shader, true));
        lint_step.dependOn(&spirv_val.step);
    }
}
