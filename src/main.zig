//! Executable entry point. `main` passes control to `entry` with the release command table.
//! `src/dev/dev_main.zig` calls `entry` with the dev table.
//!
//! Re-exports. The file re-exports the sub-modules of the engine. An integration test under
//! `tests/` then imports `zigferencer` and needs no relative path across a module root, which Zig
//! forbids.
//!
//! Aliases. A CPU build compiles no Vulkan module, so each alias is an empty namespace.
//! The context, the kernels, and the per-op runner follow `use_vulkan`. The fused and the hybrid
//! runners follow `use_vulkan_fused_ops`, the flag every construction site gates on. The
//! `test {}` block and the integration-test lists of `build.zig` hold the same two levels.
//!
//! User errors. A handled user error has a handler that already printed a message. `entry`
//! exits non-zero and drops the return trace. Any other error keeps its trace.
//!
//! Tests. The `test {}` block pulls in every module without a production caller.

const std = @import("std");
const File = std.Io.File;
const builtin = @import("builtin");
const build_options = @import("build_options");
pub const cli = @import("cli.zig");
pub const log = @import("core/utils/log.zig");
pub const span = @import("core/span.zig");
const console = @import("os/console.zig");

// -- constants --------------------------------------------------------------

/// Route `std.log` through the gated stderr handler.
pub const std_options: std.Options = .{
    .logFn = log.logFn,
    .log_level = .debug,
};

// -- re-exports, by directory -----------------------------------------------

// core/: tensors, limits, KV budgets, tokenizer, small utilities
pub const attn_cpu = @import("core/attn_cpu.zig");
pub const attn_split = @import("core/attn_split.zig");
pub const bpe = @import("core/tokenizer/bpe.zig");
pub const chat = @import("core/chat.zig");
pub const chat_format = @import("core/chat_format.zig");
pub const dtype = @import("core/dtype.zig");
pub const expert_frames = @import("core/expert_frames.zig");
pub const hwinfo = @import("core/utils/hwinfo.zig");
pub const kv_budget = @import("core/kv_budget.zig");
pub const kv_index = @import("core/kv_index.zig");
pub const layer_op = @import("core/layer_op.zig");
pub const limits = @import("core/limits.zig");
pub const op_requires = @import("core/op_requires.zig");
pub const registry = @import("core/registry.zig");
pub const slab_arena = @import("core/utils/slab_arena.zig");
pub const step_stats = @import("core/step_stats.zig");
pub const surface = @import("core/surface.zig");
pub const tensor = @import("core/tensor.zig");
pub const time = @import("core/utils/time.zig");
pub const vocab = @import("core/tokenizer/vocab.zig");

// io/: GGUF file parser and model loader
pub const loader = @import("io/gguf/loader.zig");
pub const parser = @import("io/gguf/parser.zig");

// ops/: CPU reference and SIMD kernels
pub const engram = @import("ops/engram.zig");
pub const exp_simd = @import("ops/exp_simd.zig");
pub const gated_attention = @import("ops/gated_attention.zig");
pub const gated_residual = @import("ops/gated_residual.zig");
pub const gdn = @import("ops/gdn.zig");
pub const gdn_simd = @import("ops/gdn_simd.zig");
pub const hadamard = @import("ops/hadamard.zig");
pub const indexer = @import("ops/indexer.zig");
pub const inkling = @import("ops/inkling.zig");
pub const lane_tree_simd = @import("ops/lane_tree_simd.zig");
pub const moe = @import("ops/moe.zig");
pub const ops = @import("ops/naive.zig");
pub const ops_simd = @import("ops/simd.zig");
pub const ops_simd_pf = @import("ops/simd_pf.zig");
pub const quant_decode = @import("ops/quant_decode.zig");
pub const q8_input = @import("ops/q8_input.zig");

// Build-option aliases: empty namespaces when the build leaves the module out.
pub const dispatch_list = if (build_options.use_vulkan and log.hot)
    @import("ops_vulkan/dispatch_list.zig")
else
    struct {};

const fused_runner = if (build_options.use_vulkan_fused_ops)
    @import("runtime/gpu/fused_runner.zig")
else
    struct {};

pub const hybrid_runner = if (build_options.use_vulkan_fused_ops)
    @import("runtime/hybrid_runner.zig")
else
    struct {};

/// The frame store of the expert frames and the Inkling upload that fills it.
pub const frame_store = if (build_options.use_vulkan_fused_ops)
    @import("runtime/gpu/frame_store.zig")
else
    struct {};

pub const inkling_upload = if (build_options.use_vulkan_fused_ops)
    @import("runtime/inkling/fused_upload.zig")
else
    struct {};

pub const qwen4_upload = if (build_options.use_vulkan_fused_ops)
    @import("runtime/qwen4/fused_upload.zig")
else
    struct {};

pub const ops_vulkan = if (build_options.use_vulkan)
    @import("ops_vulkan/kernels.zig")
else
    struct {};

pub const vulkan_ctx = if (build_options.use_vulkan)
    @import("ops_vulkan/vulkan_ctx.zig")
else
    struct {};

pub const vulkan_runner = if (build_options.use_vulkan)
    @import("ops_vulkan/vulkan_runner.zig")
else
    struct {};

// os/: host process control
pub const os_process = @import("os/process.zig");

// resolve/: the model family and the boot decisions
pub const family = @import("resolve/family.zig");
pub const resolve = @import("resolve/resolve.zig");

// runtime/: runners, sessions, sampling, caches, thread pool
pub const attn_record = @import("runtime/gpu/attn_record.zig");
pub const cpu_ops = @import("runtime/cpu_ops.zig");
pub const cpu_profile = @import("runtime/cpu_profile.zig");
const cpu_runner = @import("runtime/cpu_runner.zig");
pub const draft_round = @import("runtime/draft_round.zig");
pub const generate = @import("runtime/generate.zig");
const kv_cache = @import("runtime/kv_cache.zig");
pub const kv_cost = @import("runtime/kv_cost.zig");
pub const parallel = @import("runtime/parallel.zig");
pub const pool = @import("runtime/pool.zig");
pub const probe = @import("runtime/probe.zig");
pub const prompt_cache = @import("runtime/prompt_cache.zig");
pub const runner_surface = @import("runtime/runner_surface.zig");
pub const sampler = @import("runtime/sampler.zig");
pub const session = @import("runtime/session.zig");
pub const step_row = @import("runtime/step_row.zig");
pub const tensor_lookup = @import("runtime/tensor_lookup.zig");
pub const thread_policy = @import("runtime/thread_policy.zig");

// serve/: protocol, scheduler, server, client, OpenAI front end
pub const serve_client = @import("serve/client.zig");
pub const serve_engine = @import("serve/engine.zig");
pub const serve_event = @import("serve/event.zig");
pub const serve_openai_http = @import("serve/openai/http_server.zig");
pub const serve_openai_map = @import("serve/openai/map.zig");
pub const serve_openai_raw_codec = @import("serve/openai/raw_codec.zig");
pub const serve_prefill_chunk = @import("serve/prefill_chunk.zig");
pub const serve_protocol = @import("serve/protocol.zig");
pub const serve_reply_scan = @import("serve/reply_scan.zig");
pub const serve_residency = @import("serve/residency.zig");
pub const serve_scheduler = @import("serve/scheduler.zig");
pub const serve_server = @import("serve/server.zig");
pub const serve_timed_stream = @import("serve/timed_stream.zig");
pub const serve_zmtp = @import("serve/zmtp.zig");

// cli/: client transcript and codec parts
pub const client_transcript = @import("cli/client/client_transcript.zig");
pub const codec_parts = @import("cli/boot/codec_parts.zig");

// -- api --------------------------------------------------------------------

pub fn main(init: std.process.Init) !void {
    return entry(init, cli.command.dispatchRelease);
}

/// Set the log checks and the trace recorder from the environment, then run `dispatch`.
/// Both executables share this body. It owns the stdout writer, so it can read a write failure.
pub fn entry(
    init: std.process.Init,
    comptime dispatch: fn (std.process.Init, *File.Writer) anyerror!void,
) !void {
    // A Ctrl-C leaves the console in UTF-8, because no handler runs the restore.
    const old_code_page = console.setUtf8Output(init.io);
    defer console.restoreOutput(init.io, old_code_page);

    var stdout_buffer: [cli.context.stdout_buffer_bytes]u8 = undefined;
    var stdout: File.Writer = .initStreaming(.stdout(), init.io, &stdout_buffer);

    // Run the top-level help before the trace setup, so a bad trace variable cannot hide it.
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    if (argv.len > 1 and cli.command.isHelpWord(argv[1])) return dispatch(init, &stdout);

    // Set the log checks and the trace recorder.
    log.setFromEnv(init.environ_map.get("ZIGFERENCER_LOG"));
    const trace_spans = init.environ_map.get(limits.trace_spans_env);
    span.setFromEnv(init.io, .{
        .out = init.environ_map.get("ZIGFERENCER_TRACE_OUT"),
        .seconds = init.environ_map.get("ZIGFERENCER_TRACE_SECONDS"),
        .gpu = init.environ_map.get("ZIGFERENCER_TRACE_GPU"),
        .spans = trace_spans,
    }) catch {
        printBadTraceSpans(init.io, trace_spans.?);
        exitAfterRestore(init.io, old_code_page);
    };
    defer span.finish();

    // Run the command, and map each failure to an exit.
    dispatch(init, &stdout) catch |err| {
        if (isUserError(err)) {
            span.finish();
            exitAfterRestore(init.io, old_code_page);
        }

        // A reader that closes the pipe ends the output on purpose.
        if (stdoutCause(err, &stdout)) |cause| {
            if (cause != error.BrokenPipe) {
                printStdoutFailure(init.io, cause);
            }

            span.finish();
            exitAfterRestore(init.io, old_code_page);
        }

        return err;
    };
}

// -- helpers ----------------------------------------------------------------

/// Exit with status 1. A `defer` does not run before `exit`, so this restores the code page first.
fn exitAfterRestore(io: std.Io, old_code_page: ?u32) noreturn {
    console.restoreOutput(io, old_code_page);
    std.process.exit(1);
}

fn printBadTraceSpans(io: std.Io, text: []const u8) void {
    var buf: [256]u8 = undefined;
    var fw: std.Io.File.Writer = .initStreaming(.stderr(), io, &buf);
    const w = &fw.interface;
    w.print(
        "error: " ++ limits.trace_spans_env ++ " must be a ring capacity in 1..{d}. " ++
            "The value is '{s}'\n",
        .{ limits.spans_per_thread_max, text },
    ) catch return;
    w.flush() catch {};
}

fn printStdoutFailure(io: std.Io, cause: File.Writer.Error) void {
    var buf: [128]u8 = undefined;
    var fw: File.Writer = .initStreaming(.stderr(), io, &buf);
    fw.interface.print("error: cannot write the output: {t}\n", .{cause}) catch return;
    fw.interface.flush() catch {};
}

/// The cause of a failed write to stdout, or null when `err` came from another writer.
/// `error.WriteFailed` names no device, so the concrete writer holds the cause.
fn stdoutCause(err: anyerror, stdout: *const File.Writer) ?File.Writer.Error {
    if (err != error.WriteFailed) return null;
    return stdout.err;
}

/// The errors whose handler already explained itself to the user. A new usage error belongs here.
/// An internal failure does not.
fn isUserError(err: anyerror) bool {
    return switch (err) {
        error.UsageError,
        error.UnknownModel,
        error.ModelNotOnDisk,
        error.UnknownSubcommand,
        error.NoModelsPresent,
        error.BadHfPath,
        // Download failures: io/gguf logged the HTTP status and the body fault.
        error.HttpStatusNotOk,
        error.UnexpectedEncoding,
        error.DownloadTruncated,
        error.NotAGguf,
        error.TargetInUse,
        // `fetch` printed the shard count and the download URL.
        error.ShardedModel,
        // The loader or `inspect` logged the file and the local-disk advice.
        loader.LoadError.ModelFileNotMapped,
        // Load failures: the loader logged the file and the key or the tensor.
        loader.LoadError.MissingKey,
        loader.LoadError.WrongKeyType,
        loader.LoadError.UnsupportedArchitecture,
        loader.LoadError.BadKeyValue,
        loader.LoadError.TooManyLayers,
        loader.LoadError.VocabTooLarge,
        loader.LoadError.UnsupportedTensorDtype,
        loader.LoadError.BadTensorShape,
        loader.LoadError.TensorSizeOverflow,
        loader.LoadError.TensorDataUnaligned,
        loader.LoadError.TensorDataOverlap,
        loader.LoadError.NotEnoughBytes,
        loader.LoadError.UnsupportedRopeScaling,
        loader.LoadError.SplitMismatch,
        loader.LoadError.TensorNameRepeated,
        // Parse failures: the loader or `inspect` logged the file and the fault.
        parser.Error.BadMagic,
        parser.Error.UnsupportedVersion,
        parser.Error.Truncated,
        parser.Error.BadValueType,
        parser.Error.NestedArray,
        parser.Error.NameTooLong,
        parser.Error.BadAlignment,
        parser.Error.BadTensorDims,
        parser.Error.CountExceedsFile,
        parser.Error.TensorOffsetsUnordered,
        parser.Error.TensorOffsetUnaligned,
        // The runner init logged the tensor and the dtype no kernel reads.
        error.UnsupportedWeightDtype,
        // The weight check logged the name of the absent tensor.
        error.MissingTensor,
        // The decode loop logged the non-finite logits of a step.
        error.NonFiniteLogits,
        // The tokenizer build logged the key, the merge, a count, a special id, or the pre-type.
        error.MissingTokenizerKey,
        error.WrongTokenizerKeyType,
        error.InvalidMerge,
        error.TokenStringTooLong,
        error.BadTokenizerValue,
        error.UnknownPreTokenizer,
        // The serve boot logged the token and its bytes, or the tags and their ids.
        error.TokenPieceTooLong,
        error.ReplyTagsUnusable,
        // Backend and architecture refusals.
        error.UnsupportedServeBackend,
        error.UnsupportedArchForBackend,
        error.RequiresVulkan,
        // Prompt problems.
        error.EmptyPrompt,
        error.PromptTooLong,
        // Budget and device-limit refusals.
        error.VramBudgetExceeded,
        error.KvVramBudgetTooSmall,
        error.HostRamBudgetTooSmall,
        error.BlobRamBudgetTooSmall,
        error.WindowExceedsCeiling,
        error.KvRegionPastDeviceLimit,
        error.StepBufferPastDeviceLimit,
        error.AttentionScratchPastDeviceLimit,
        error.AttentionHeadDimUnsupported,
        error.GdnHeadDimUnsupported,
        error.GdnHeadsUnsupported,
        error.HeadsPastDispatchLimit,
        error.HadamardRotationUnsupported,
        error.QwenHeadDimUnsupported,
        error.NoKvLayerInRange,
        // The Inkling GPU runner logged the file value, the plan, or the step past a kernel.
        error.SplitUnsupported,
        error.ModelShapeUnsupported,
        error.MixStatesPastKernel,
        error.AttentionShape,
        error.AttentionView,
        error.AttentionRowTable,
        error.AttentionBufferShort,
        error.AttentionIndexOverflow,
        error.AttentionHeadsUnsupported,
        // The Qwen4 runners logged the file value, the window, or the slots past a kernel.
        error.ContextPastDenseBound,
        error.EngramHashInvalid,
        error.GatedResidualShapeUnsupported,
        error.TooManySlots,
        // The expert frames logged the build option, the count, the budget, or the device limit.
        error.ExpertFramesNeedF32Input,
        error.FramesPastExperts,
        error.DeviceFramesShort,
        error.HostFramesShort,
        error.FrameViewPastAllocation,
        error.FrameViewPastRange,
        // The fused init logged the device failure and the retry.
        error.DeviceFailedAtInit,
        // Configuration refusals.
        error.InvalidStorageRange,
        error.InvalidSoftwareDevice,
        // The context logged the workgroup counts of the device.
        error.WorkgroupCountBelowMinimum,
        // The context logged the subgroup sizes of the device and the pinned size.
        error.SubgroupSizeUnsupported,
        // The context logged the missing feature and the build option that needs it.
        error.IntegerDotProductMissing,
        // The loader library logged its file name and the cause.
        error.VulkanLoaderLibraryMissing,
        error.VulkanLoaderEntryPointMissing,
        // The profile logged the timestamp bits and the period.
        error.TimestampsUnsupported,
        // Client errors.
        error.WindowOutOfRange,
        error.ReserveOutOfRange,
        error.ThinkingUnsupported,
        error.ConnectionClosed,
        error.SessionLost,
        error.ServerChanged,
        error.ReconnectFailed,
        error.ConnectionRefused,
        => true,
        else => false,
    };
}

// -- tests ------------------------------------------------------------------

pub const test_fakes = @import("runtime/testing/test_fakes.zig");
pub const test_gguf = @import("runtime/testing/test_gguf.zig");
pub const inkling_reference = @import("runtime/inkling/reference_test.zig");
pub const test_fixtures = @import("core/test_fixtures.zig");
const prop = @import("core/utils/prop.zig");

test {
    _ = dtype;
    _ = tensor;
    _ = log;
    _ = ops;
    _ = parser;
    _ = loader;
    _ = @import("io/gguf/metadata.zig");
    _ = @import("io/gguf/card/gdn.zig");
    _ = @import("io/gguf/card/hadamard.zig");
    _ = @import("io/gguf/card/inkling.zig");
    _ = @import("io/gguf/card/moe.zig");
    _ = registry;
    _ = chat_format;
    _ = limits;
    _ = kv_budget;
    _ = kv_index;
    _ = attn_split;
    _ = attn_cpu;
    _ = layer_op;
    _ = attn_record;
    _ = @import("runtime/layer_kernels.zig");
    _ = @import("runtime/qwen_layer.zig");
    _ = @import("runtime/llama_layer.zig");
    _ = @import("core/utils/time.zig");
    _ = @import("core/step_stats.zig");
    _ = @import("core/record_ring.zig");
    _ = @import("core/expert_frames.zig");
    _ = span;
    _ = prop;
    _ = test_fixtures;
    _ = vocab;
    _ = chat;
    _ = @import("core/tool_form.zig");
    _ = @import("ops/engram.zig");
    _ = @import("ops/gated_attention.zig");
    _ = @import("ops/gated_residual.zig");
    _ = @import("ops/indexer.zig");
    _ = @import("ops/inkling.zig");
    _ = @import("ops/moe.zig");
    _ = q8_input;
    _ = @import("runtime/inkling/runner.zig");
    _ = @import("runtime/qwen4/runner.zig");
    // A test binary has no `main`, so name `dispatchRelease` here.
    _ = &cli.command.dispatchRelease;
    // CLI sub-modules whose tests belong under `zig build test`.
    _ = @import("cli/info/arch_matrix.zig");
    _ = @import("cli/args.zig");
    _ = @import("cli/flag_groups.zig");
    _ = @import("resolve/resolve.zig");
    _ = @import("cli/client/client_blocking.zig");
    _ = @import("cli/client/client_chat.zig");
    _ = @import("cli/client/client_cmd.zig");
    _ = @import("cli/client/client_history.zig");
    _ = @import("cli/client/client_input.zig");
    _ = @import("cli/client/client_output.zig");
    _ = @import("cli/client/client_reconnect.zig");
    _ = @import("cli/client/client_startup.zig");
    _ = @import("cli/client/client_streaming.zig");
    _ = @import("cli/client/client_transcript.zig");
    _ = @import("cli/fetch_cmd.zig");
    _ = @import("cli/inspect_cmd.zig");
    _ = @import("cli/prompt.zig");
    _ = @import("cli/select.zig");
    _ = @import("cli/boot/boot_resources.zig");
    _ = @import("cli/boot/boot_lines.zig");
    _ = @import("cli/boot/codec_parts.zig");
    _ = @import("cli/boot/serve_boot.zig");
    _ = @import("cli/boot/serve_checks.zig");
    _ = @import("cli/style.zig");
    _ = gdn;
    _ = prompt_cache;
    _ = kv_cache;
    _ = cpu_runner;
    _ = session;
    _ = sampler;
    _ = @import("runtime/generate.zig");
    _ = tensor_lookup;
    _ = @import("runtime/linear_dispatch.zig");
    _ = @import("runtime/weight_check.zig");
    _ = @import("runtime/gpu/dispatch_guard.zig");
    _ = @import("runtime/gpu/rotation_plan.zig");
    _ = @import("runtime/gpu/matmul_kernel.zig");
    _ = @import("runtime/gpu/fused_drafts.zig");
    _ = parallel;
    _ = pool;
    _ = hwinfo;
    _ = console;
    _ = os_process;
    _ = @import("os/dynamic_library.zig");
    _ = @import("os/file_map.zig");
    _ = @import("os/host_cores.zig");
    _ = @import("os/host_cpu_name.zig");
    _ = @import("os/host_gpu.zig");
    _ = @import("os/host_memory.zig");
    _ = @import("os/socket_wait.zig");
    _ = @import("os/threads.zig");
    _ = kv_cost;
    _ = op_requires;
    _ = surface;
    _ = cpu_ops;
    _ = serve_protocol;
    _ = serve_residency;
    _ = serve_scheduler;
    _ = @import("serve/scheduler_test.zig");
    _ = serve_prefill_chunk;
    _ = serve_server;
    _ = @import("serve/conn_slots.zig");
    _ = @import("serve/timed_stream.zig");
    _ = @import("serve/openai/map.zig");
    _ = @import("serve/openai/body.zig");
    _ = serve_zmtp;
    _ = ops_simd;
    _ = ops_simd_pf;
    _ = @import("ops/attention_simd.zig");
    _ = lane_tree_simd;
    _ = gdn_simd;
    _ = @import("ops/linear_simd.zig");
    _ = @import("ops/hadamard.zig");
    _ = @import("ops/hadamard_simd.zig");
    _ = @import("ops/elementwise_simd.zig");
    if (build_options.use_vulkan and log.hot) {
        _ = dispatch_list;
    }
    if (build_options.use_vulkan) {
        // The kernel tests are device-free, so every Vulkan build runs them.
        _ = ops_vulkan;
    }

    if (build_options.use_vulkan_fused_ops) {
        // The fused runner tests are device-free and run only through this pull.
        _ = fused_runner;
        _ = @import("runtime/gpu/fused_weights.zig");
        _ = frame_store;
        // The hybrid tests are device-free and run only through this pull.
        _ = hybrid_runner;
        // These methods reach production only through comptime branches, so take their addresses.
        _ = &family.Of(.llama).Hybrid.logitRowsMax;
        _ = &family.Of(.qwen35).Hybrid.logitRowsMax;
        _ = &family.Of(.llama).Fused.init;
        _ = &family.Of(.qwen35).Fused.init;
        // The device-free tests of the own GPU runners run only through this pull.
        _ = @import("runtime/inkling/fused_runner.zig");
        _ = @import("runtime/gpu/frame_plans.zig");
        _ = @import("runtime/gpu/fused_head.zig");
        _ = @import("runtime/qwen4/fused_runner.zig");
        _ = &family.Of(.inkling2_loop).Fused.init;
        _ = &family.Of(.qwen4exp).Fused.init;
    }
}

test "every refusal of a model file is a user error" {
    // `loader.Error` holds every parser and metadata error. Its allocation failure is internal.
    inline for (@typeInfo(loader.Error).error_set.?) |refusal| {
        const err = @field(anyerror, refusal.name);
        errdefer std.debug.print("the error {t}\n", .{err});
        try std.testing.expectEqual(err != error.OutOfMemory, isUserError(err));
    }
}

test "a failed write to stdout names its cause, and no other error does" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    const io = std.testing.io;
    const full = try std.Io.Dir.openFileAbsolute(io, "/dev/full", .{ .mode = .write_only });
    defer full.close(io);

    var buffer: [16]u8 = undefined;
    var writer: File.Writer = .initStreaming(full, io, &buffer);
    try std.testing.expectEqual(null, stdoutCause(error.WriteFailed, &writer));

    try writer.interface.writeAll("text");
    try std.testing.expectError(error.WriteFailed, writer.interface.flush());
    try std.testing.expectEqual(error.NoSpaceLeft, stdoutCause(error.WriteFailed, &writer).?);
    try std.testing.expectEqual(null, stdoutCause(error.OutOfMemory, &writer));
}
