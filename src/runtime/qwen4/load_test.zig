//! Role. The tests of a Qwen4 model in shard files: the load of one table over two shards, the
//! single file on the same path, each split refusal, the unmap of every shard on each path, the
//! weight table, the half widen, the load rule of the registry entry, and the header read of the
//! real file.

const std = @import("std");
const builtin = @import("builtin");
const dtype = @import("../../core/dtype.zig");
const loader = @import("../../io/gguf/loader.zig");
const registry = @import("../../core/registry.zig");
const process = @import("../../os/process.zig");
const widen = @import("../../io/gguf/widen.zig");
const test_fixtures = @import("../../core/test_fixtures.zig");
const test_gguf = @import("../testing/test_gguf.zig");
const weights = @import("weights.zig");

const Io = std.Io;
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

const two_names = [_][]const u8{ "m-00001-of-00002.gguf", "m-00002-of-00002.gguf" };

/// The trailing bytes of the first shard of the load-rule test: 32 MiB. A file read can map a
/// large page cache unit of up to 2 MiB at one fault, so the map must be much larger than that.
const pad = 32 << 20;

/// Two files whose names count three shards, so the first file and its name disagree.
const three_names = [_][]const u8{ "m-00001-of-00003.gguf", "m-00002-of-00003.gguf" };

// -- types ------------------------------------------------------------------

/// A temporary folder that holds the shard files of one test.
const Folder = struct {
    tmp: std.testing.TmpDir,
    root: []const u8,

    fn init(arena: std.mem.Allocator) !Folder {
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        const root = try std.fmt.allocPrint(arena, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        return .{ .tmp = tmp, .root = root };
    }

    fn deinit(self: *Folder) void {
        self.tmp.cleanup();
    }

    /// Write `files` as `<stem>-0000i-of-0000n.gguf`, or `single` as the name of one file.
    /// Return the path of the first file.
    fn write(
        self: *Folder,
        arena: std.mem.Allocator,
        files: []const test_gguf.Built,
        names: []const []const u8,
    ) ![]const u8 {
        for (files, names) |f, name| {
            try self.tmp.dir.writeFile(std.testing.io, .{ .sub_path = name, .data = f.bytes });
        }

        return std.Io.Dir.path.join(arena, &.{ self.root, names[0] });
    }

    /// The maps of this process that name a file of the folder. Null: the OS gives no map list.
    fn mapsOpen(self: *const Folder, arena: std.mem.Allocator) !?usize {
        // A proc file states a size of 0, so the read streams to the end. An OS without the file
        // skips the count.
        const io = std.testing.io;
        const file = Io.Dir.cwd().openFile(io, "/proc/self/maps", .{}) catch |err| switch (err) {
            error.FileNotFound => return null,
            else => return err,
        };
        defer file.close(io);
        var buf: [4096]u8 = undefined;
        var reader = file.readerStreaming(io, &buf);
        const maps = try reader.interface.allocRemaining(arena, .limited(1 << 24));
        assert(maps.len > 0);
        return std.mem.count(u8, maps, &self.tmp.sub_path);
    }
};

// -- helpers ----------------------------------------------------------------

/// Load the files of `options` from a fresh folder. Check that no map stays after the load fails
/// or after `close`.
fn loadQwen4(arena: std.mem.Allocator, options: test_gguf.Qwen4Options) !void {
    var folder = try Folder.init(arena);
    defer folder.deinit();

    const files = try test_gguf.buildQwen4(arena, options);
    const names: []const []const u8 = if (files.len == 2) &two_names else &.{"single.gguf"};
    const path = try folder.write(arena, files, names);
    defer {
        const open = folder.mapsOpen(arena) catch null;
        if (open) |n| {
            std.testing.expectEqual(@as(usize, 0), n) catch @panic("a shard stays mapped");
        }
    }

    var loaded = try loader.loadWith(std.testing.io, arena, path, .{
        .prefault = false,
        .quiet = true,
    });
    loaded.close();
}

// -- tests ------------------------------------------------------------------

test "two shards load as one table, and each entry names its shard" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var folder = try Folder.init(arena);
    defer folder.deinit();

    const files = try test_gguf.buildQwen4(arena, .{});
    const path = try folder.write(arena, files, &two_names);
    var loaded = try loader.loadWith(std.testing.io, arena, path, .{ .prefault = false });

    try std.testing.expectEqual(@as(usize, 2), loaded.shards.len);
    if (try folder.mapsOpen(arena)) |n| {
        try std.testing.expect(n >= 2);
    }

    const total = loaded.shards[0].parsed.tensors.len + loaded.shards[1].parsed.tensors.len;
    try std.testing.expectEqual(total, loaded.tensors.len);
    try std.testing.expectEqual(@as(usize, 1), loaded.shards[1].parsed.tensors.len);
    const file_bytes: u64 = files[0].bytes.len + files[1].bytes.len;
    try std.testing.expectEqual(file_bytes, loaded.fileBytes());
    for (loaded.tensors) |r| {
        const in_second = std.mem.eql(u8, r.name, weights.engram_table_tensor);
        try std.testing.expectEqual(@as(u32, @intFromBool(in_second)), r.shard);
        const bytes = loaded.shards[r.shard].map.bytes();
        const lo = @intFromPtr(bytes.ptr);
        const at = @intFromPtr(r.tensor.data.ptr);
        try std.testing.expect(at >= lo and at + r.tensor.data.len <= lo + bytes.len);
    }

    // The card comes from the first shard, and the weight table passes the file.
    const card = loaded.card;
    try std.testing.expectEqual(loader.Arch.qwen4exp, card.arch);
    try std.testing.expectEqual(test_gguf.qwen4Card().qwen4.?.indexer, card.qwen4.?.indexer);
    try std.testing.expectEqual(test_gguf.qwen4Card().moe.?, card.moe.?);
    try weights.checkWeights(&card, loaded.tensors);

    // The widen turns each half tensor into f32, and the table still passes.
    const refs = try arena.dupe(loader.TensorRef, loaded.tensors);
    try widen.widenHalfTensors(arena, refs);
    for (refs) |r| {
        try std.testing.expect(r.tensor.dtype != .bf16 and r.tensor.dtype != .f16);
    }
    try weights.checkWeights(&card, refs);

    loaded.close();
    if (try folder.mapsOpen(arena)) |n| {
        try std.testing.expectEqual(@as(usize, 0), n);
    }
}

test "a single file takes the path of the shards with one shard" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var folder = try Folder.init(arena);
    defer folder.deinit();

    const files = try test_gguf.buildQwen4(arena, .{ .shards = 1 });
    const path = try folder.write(arena, files, &.{"single.gguf"});
    var loaded = try loader.loadWith(std.testing.io, arena, path, .{ .prefault = false });
    defer loaded.close();

    try std.testing.expectEqual(@as(usize, 1), loaded.shards.len);
    try std.testing.expectEqual(@as(u64, files[0].bytes.len), loaded.fileBytes());
    for (loaded.tensors) |r| {
        try std.testing.expectEqual(@as(u32, 0), r.shard);
    }
    try weights.checkWeights(&loaded.card, loaded.tensors);
}

test "each split refusal names its rule, and every refused load unmaps its shards" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const Case = struct { options: test_gguf.Qwen4Options, want: anyerror };
    const cases = [_]Case{
        .{ .options = .{ .second_no = 2 }, .want = error.SplitMismatch },
        .{ .options = .{ .second_no = 0 }, .want = error.SplitMismatch },
        .{ .options = .{ .second_count = 3 }, .want = error.SplitMismatch },
        .{ .options = .{ .second_tensors = 7 }, .want = error.SplitMismatch },
        .{ .options = .{ .repeat_name = true }, .want = error.TensorNameRepeated },
    };
    var failed: u32 = 0;
    for (cases, 0..) |c, i| {
        loadQwen4(arena, c.options) catch |err| {
            if (err == c.want) continue;
        };
        std.debug.print("split case {d} failed\n", .{i});
        failed += 1;
    }
    try std.testing.expectEqual(@as(u32, 0), failed);
}

test "a missing shard and a first name without the split form refuse, and unmap" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const files = try test_gguf.buildQwen4(arena, .{});
    const Case = struct { names: []const []const u8, n_files: usize, want: anyerror };
    const cases = [_]Case{
        .{ .names = &two_names, .n_files = 1, .want = error.FileNotFound },
        .{ .names = &.{"m.gguf"}, .n_files = 1, .want = error.SplitMismatch },
        .{ .names = &three_names, .n_files = 2, .want = error.SplitMismatch },
    };
    for (cases) |c| {
        var folder = try Folder.init(arena);
        defer folder.deinit();

        const path = try folder.write(arena, files[0..c.n_files], c.names[0..c.n_files]);
        const opts: loader.LoadOptions = .{ .prefault = false, .quiet = true };
        const got = loader.loadWith(std.testing.io, arena, path, opts);
        try std.testing.expectError(c.want, got);
        if (try folder.mapsOpen(arena)) |n| {
            try std.testing.expectEqual(@as(usize, 0), n);
        }
    }
}

test "checkWeights: a missing role, a shape off the card, and a dtype off the table refuse" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var folder = try Folder.init(arena);
    defer folder.deinit();

    const files = try test_gguf.buildQwen4(arena, .{ .shards = 1 });
    const path = try folder.write(arena, files, &.{"single.gguf"});
    var loaded = try loader.loadWith(std.testing.io, arena, path, .{ .prefault = false });
    defer loaded.close();

    const Edit = *const fn ([]loader.TensorRef) void;
    const E = struct {
        fn rename(refs: []loader.TensorRef, name: []const u8) void {
            for (refs) |*r| {
                if (std.mem.eql(u8, r.name, name)) {
                    r.name = "renamed.weight";
                }
            }
        }
        fn find(refs: []loader.TensorRef, name: []const u8) *loader.TensorRef {
            for (refs) |*r| {
                if (std.mem.eql(u8, r.name, name)) return r;
            }
            unreachable;
        }
        fn noQkvGate(refs: []loader.TensorRef) void {
            rename(refs, "blk.0.attn_qkv_gate.weight");
        }
        fn noIndexer(refs: []loader.TensorRef) void {
            rename(refs, "blk.3.indexer.k_proj.weight");
        }
        fn noEngramKey(refs: []loader.TensorRef) void {
            rename(refs, "blk.1.ple_key.weight");
        }
        fn noTable(refs: []loader.TensorRef) void {
            rename(refs, weights.engram_table_tensor);
        }
        fn noOutputMix(refs: []loader.TensorRef) void {
            rename(refs, weights.output_mix_down_tensor);
        }
        fn upWide(refs: []loader.TensorRef) void {
            find(refs, "blk.2.hc_ffn_up.weight").tensor.shape[1] -= 1;
        }
        fn tableShort(refs: []loader.TensorRef) void {
            find(refs, weights.engram_table_tensor).tensor.shape[1] = 25;
        }
        fn expertsFlat(refs: []loader.TensorRef) void {
            find(refs, "blk.0.ffn_down_exps.weight").tensor.n_dims = 2;
        }
        fn routerQuant(refs: []loader.TensorRef) void {
            find(refs, "blk.0.ffn_gate_inp.weight").tensor.dtype = .q2_0;
        }
        fn normQuant(refs: []loader.TensorRef) void {
            find(refs, "blk.0.hc_attn_norm.weight").tensor.dtype = .q8_0;
        }
        fn tokensNoDecode(refs: []loader.TensorRef) void {
            find(refs, loader.embed_tensor).tensor.dtype = .q5_1;
        }
        fn tableNoDecode(refs: []loader.TensorRef) void {
            find(refs, weights.engram_table_tensor).tensor.dtype = .q5_1;
        }
        fn tableHalfShort(refs: []loader.TensorRef) void {
            const t = &find(refs, weights.engram_table_tensor).tensor;
            t.dtype = .bf16;
            t.shape[1] = 25;
        }
    };
    const Case = struct { edit: Edit, want: weights.Error };
    const cases = [_]Case{
        .{ .edit = &E.noQkvGate, .want = error.MissingTensor },
        .{ .edit = &E.noIndexer, .want = error.MissingTensor },
        .{ .edit = &E.noEngramKey, .want = error.MissingTensor },
        .{ .edit = &E.noTable, .want = error.MissingTensor },
        .{ .edit = &E.noOutputMix, .want = error.MissingTensor },
        .{ .edit = &E.upWide, .want = error.BadTensorShape },
        .{ .edit = &E.tableShort, .want = error.BadTensorShape },
        .{ .edit = &E.expertsFlat, .want = error.BadTensorShape },
        .{ .edit = &E.routerQuant, .want = error.UnsupportedWeightDtype },
        .{ .edit = &E.normQuant, .want = error.UnsupportedWeightDtype },
        .{ .edit = &E.tokensNoDecode, .want = error.UnsupportedWeightDtype },
        .{ .edit = &E.tableNoDecode, .want = error.UnsupportedWeightDtype },
        .{ .edit = &E.tableHalfShort, .want = error.BadTensorShape },
    };
    for (cases) |c| {
        const refs = try arena.dupe(loader.TensorRef, loaded.tensors);
        c.edit(refs);
        try std.testing.expectError(c.want, weights.checkWeights(&loaded.card, refs));
    }

    // A BF16 or F16 table passes: the lookup widens each entry that it reads.
    for ([_]dtype.GgmlType{ .bf16, .f16 }) |half| {
        const refs = try arena.dupe(loader.TensorRef, loaded.tensors);
        E.find(refs, weights.engram_table_tensor).tensor.dtype = half;
        E.find(refs, loader.embed_tensor).tensor.dtype = half;
        try weights.checkWeights(&loaded.card, refs);
    }

    // A tensor that no role reads passes, as the next-token block does.
    const refs = try arena.dupe(loader.TensorRef, loaded.tensors);
    E.find(refs, "blk.4.nextn.enorm.weight").name = "blk.0.unknown.weight";
    try weights.checkWeights(&loaded.card, refs);
}

test "the real Qwen4 file: two shards, 912 tensors, the card, and the weight table, headers only" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const path = test_fixtures.path(arena, "Qwen4-35B-A3B-UD-Q4_K_XL") catch |err| switch (err) {
        error.SkipZigTest => return error.SkipZigTest,
        else => return err,
    };

    // The map stays lazy, and no step below reads a tensor byte.
    var loaded = try loader.loadWith(std.testing.io, arena, path, .{
        .prefault = false,
        .quiet = true,
    });
    defer loaded.close();

    try std.testing.expectEqual(@as(usize, 2), loaded.shards.len);
    try std.testing.expectEqual(@as(usize, 912), loaded.tensors.len);
    try std.testing.expectEqual(@as(usize, 1), loaded.shards[1].parsed.tensors.len);

    const c = loaded.card;
    const q = c.qwen4.?;
    try std.testing.expectEqual(@as(u32, 40), c.n_layers);
    try std.testing.expectEqual(@as(u32, 1), c.nextn_layers);
    try std.testing.expectEqual(@as(u32, 4), q.streams);
    try std.testing.expectEqual(@as(u32, 256), q.mix_rank);
    try std.testing.expectEqual(@as(u32, 512), q.indexer.budgetGroups());
    try std.testing.expectEqual(@as(u32, 16), q.engram.heads());
    try std.testing.expectEqual(@as(u32, 256), c.moe.?.experts);
    try std.testing.expectEqual(@as(u32, 512), c.moe.?.shared_ffn);
    for (0..c.n_layers) |layer| {
        try std.testing.expectEqual(layer % 4 == 3, q.isAttention(@intCast(layer)));
    }
    try weights.checkWeights(&c, loaded.tensors);
}

test "the Qwen4 entry maps its shards without a page read in advance, and the default reads all" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var folder = try Folder.init(arena);
    defer folder.deinit();
    const files = try test_gguf.buildQwen4(arena, .{});

    // Trailing bytes past the last tensor make the first shard much larger than the pages that a
    // read of its header maps, so the two rules give apart counts.
    const first = files[0].bytes;
    const padded = try arena.alignedAlloc(u8, .fromByteUnits(test_gguf.alignment), first.len + pad);
    @memcpy(padded[0..first.len], first);
    @memset(padded[first.len..], 0);
    files[0].bytes = padded;
    const path = try folder.write(arena, files, &two_names);

    const rule = registry.lookup("Qwen4-35B-A3B-UD-Q4_K_XL").?.prefault;
    try std.testing.expect(!rule);
    const io = std.testing.io;
    for ([_]bool{ rule, true }) |prefault| {
        var loaded = try loader.loadWith(io, arena, path, .{ .prefault = prefault, .quiet = true });
        defer loaded.close();

        // The first shard holds the weights. The load reads a few pages around its header.
        const map = loaded.shards[0].map.bytes();
        const map_kib = std.mem.alignForward(usize, map.len, std.heap.pageSize()) / 1024;
        const kib = process.mapResidentKib(io, arena, @intFromPtr(map.ptr)) orelse
            return error.SkipZigTest;
        if (prefault) {
            try std.testing.expectEqual(map_kib, kib);
        } else {
            try std.testing.expect(kib < map_kib / 8);
        }
    }
}
