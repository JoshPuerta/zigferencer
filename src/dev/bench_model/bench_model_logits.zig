//! The logits file of `bench-model --logits-out` and `--force-tokens`, and `LogitsRecorder`, the
//! runner wrapper that writes the file and feeds the forced ids. `compare-logits` reads the file.
//!
//! Format. All integers and floats are little-endian. The file starts with the 8-byte `magic`,
//! then three u32 values and one u64: the vocab size, the prompt length, the first decode
//! position, and the FNV-1a 64 hash of the prompt ids. Each entry follows as one u32 and `vocab`
//! f32 values: the logits. The u32 is the id that the run fed after the entry, and the last entry
//! holds `last_entry_id`. The first entry holds the logits of the prefill.
//!
//! Trust. A file comes from another run or from a person. So the reader checks the magic, the
//! range of each u32 header field, the file size, and each fed id before a caller sees a value.
//!
//! Recorder. `generate.decode` steps a runner with the argmax id of the logits that the previous
//! call returned. The recorder keeps those logits, so each `step` first writes them with the id it
//! feeds. The logits stay valid only until the next runner call, because the runner owns the
//! buffer. The hash sink of the caller still takes the argmax ids that `decode` picks.
//!
//! Comptime. `LogitsRecorder` is generic over the runner pointer type. `@hasDecl` finds the
//! optional `decodeHost` of the runner, which `decode` reads.

const std = @import("std");
const builtin = @import("builtin");
const zigferencer = @import("zigferencer");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const args = zigferencer.cli.args;
const limits = zigferencer.limits;
const step_stats = zigferencer.step_stats;
const StepRow = zigferencer.step_row.StepRow;

// -- constants --------------------------------------------------------------

/// The first 8 bytes of every logits file. The digit is the format version.
pub const magic: [8]u8 = "ZFLOGIT2".*;

/// The magic, the three u32 header fields, and the u64 prompt hash.
pub const header_bytes: u64 = magic.len + 3 * @sizeOf(u32) + @sizeOf(u64);

/// The fed id of the last entry: no step followed it.
pub const last_entry_id: u32 = 0xFFFF_FFFF;

/// The buffer of one file writer or one file reader.
const io_buffer_bytes = 64 * 1024;

const native_little = builtin.cpu.arch.endian() == .little;

// -- types ------------------------------------------------------------------

/// The header fields after the magic.
pub const Header = struct {
    vocab: u32,
    prompt_len: u32,
    first_pos: u32,
    /// The FNV-1a 64 hash of the prompt ids, from `promptHash`.
    prompt_hash: u64,

    /// The bytes of one entry with this vocab.
    pub fn entryBytes(self: Header) u64 {
        assert(self.vocab > 0);

        return @sizeOf(u32) + @as(u64, self.vocab) * @sizeOf(f32);
    }
};

/// A file that is not a valid logits file.
pub const FormatError = error{
    ShortHeader,
    NotLogitsFile,
    BadHeader,
    EntryRemainder,
    NoEntries,
    BadFedId,
};

pub const OpenError = Io.File.OpenError || Io.File.Reader.SizeError || Io.Reader.Error ||
    FormatError;

pub const ReadError = Io.File.Reader.SeekError || Io.Reader.Error || FormatError;

pub const CreateError = Io.File.OpenError || Io.Writer.Error;

/// A logits file open for reading, entry by entry.
pub const Reader = struct {
    file: Io.File,
    reader: Io.File.Reader,
    header: Header,
    entries: u64,

    /// Open `path` and validate the header and the size. `buffer` backs the file reader.
    pub fn open(io: Io, path: []const u8, buffer: []u8) OpenError!Reader {
        assert(buffer.len > 0);

        const file = try Io.Dir.cwd().openFile(io, path, .{});
        errdefer file.close(io);

        var reader = file.reader(io, buffer);
        const size = try reader.getSize();
        if (size < header_bytes) return error.ShortHeader;

        var head: [header_bytes]u8 = undefined;
        try reader.interface.readSliceAll(&head);
        const header = try parseHeader(&head);

        const body = size - header_bytes;
        const entry_bytes = header.entryBytes();
        if (body % entry_bytes != 0) return error.EntryRemainder;
        if (body == 0) return error.NoEntries;

        const out: Reader = .{
            .file = file,
            .reader = reader,
            .header = header,
            .entries = body / entry_bytes,
        };
        assert(out.entries >= 1);
        return out;
    }

    pub fn close(self: *Reader, io: Io) void {
        self.file.close(io);
    }

    /// Read entry `index` into `logits` and return its fed id. Every entry but the last feeds an
    /// id inside the vocab, and the last entry holds `last_entry_id`.
    pub fn readEntry(self: *Reader, index: u64, logits: []f32) ReadError!u32 {
        assert(index < self.entries);
        assert(logits.len == self.header.vocab);

        const id = try self.fedId(index);
        const bits: []u32 = @ptrCast(logits);
        try self.reader.interface.readSliceAll(std.mem.sliceAsBytes(bits));
        if (!native_little) {
            for (bits) |*b| {
                b.* = @byteSwap(b.*);
            }
        }

        return id;
    }

    /// Return the fed id of entry `index`. The read position ends at the first value of the entry.
    pub fn fedId(self: *Reader, index: u64) ReadError!u32 {
        assert(index < self.entries);

        try self.reader.seekTo(header_bytes + index * self.header.entryBytes());
        const id = try self.reader.interface.takeInt(u32, .little);
        try checkFedId(self.header, self.entries, index, id);
        return id;
    }
};

/// A logits file open for writing. `create` writes the header, `writeEntry` appends one entry.
pub const Writer = struct {
    file: Io.File,
    writer: Io.File.Writer,
    header: Header,
    entries: u64 = 0,

    pub fn create(io: Io, path: []const u8, header: Header, buffer: []u8) CreateError!Writer {
        assert(header.vocab > 0);
        assert(buffer.len > 0);

        const file = try Io.Dir.cwd().createFile(io, path, .{});
        errdefer file.close(io);

        var out: Writer = .{ .file = file, .writer = file.writer(io, buffer), .header = header };
        const w = &out.writer.interface;
        try w.writeAll(&magic);
        try w.writeInt(u32, header.vocab, .little);
        try w.writeInt(u32, header.prompt_len, .little);
        try w.writeInt(u32, header.first_pos, .little);
        try w.writeInt(u64, header.prompt_hash, .little);
        return out;
    }

    pub fn writeEntry(self: *Writer, fed_id: u32, logits: []const f32) Io.Writer.Error!void {
        assert(logits.len == self.header.vocab);
        assert(fed_id < self.header.vocab or fed_id == last_entry_id);

        const w = &self.writer.interface;
        try w.writeInt(u32, fed_id, .little);
        if (native_little) {
            try w.writeAll(std.mem.sliceAsBytes(logits));
        } else {
            for (logits) |v| {
                try w.writeInt(u32, @bitCast(v), .little);
            }
        }

        self.entries += 1;
    }

    pub fn flush(self: *Writer) Io.Writer.Error!void {
        try self.writer.interface.flush();
    }

    pub fn close(self: *Writer, io: Io) void {
        self.file.close(io);
    }
};

/// The two flags of one bench run. Null leaves the flag off.
pub const Paths = struct {
    out: ?[]const u8 = null,
    force: ?[]const u8 = null,

    pub fn active(self: Paths) bool {
        return self.out != null or self.force != null;
    }
};

/// The open files of one bench run: the output file and the forced ids, read in full at open.
pub const RunFiles = struct {
    out: ?Writer = null,
    forced: ?[]const u32 = null,

    /// Open the files of `paths` for a run of `header` that steps `decode_len` times. A forced
    /// file must match the header and hold at least `decode_len` fed ids.
    pub fn open(
        io: Io,
        arena: Allocator,
        paths: Paths,
        header: Header,
        decode_len: u32,
    ) (CreateError || ReadError || Allocator.Error || error{UsageError})!RunFiles {
        assert(paths.active());
        assert(decode_len >= 1);

        var files: RunFiles = .{};
        if (paths.force) |path| {
            files.forced = try readForced(io, arena, path, header, decode_len);
        }

        if (paths.out) |path| {
            const buffer = try arena.alloc(u8, io_buffer_bytes);
            files.out = Writer.create(io, path, header, buffer) catch |err| {
                return args.fail(io, "--logits-out {s}: {t}", .{ path, err });
            };
        }

        if (files.forced) |f| assert(f.len == decode_len);
        return files;
    }

    pub fn close(self: *RunFiles, io: Io) void {
        if (self.out) |*w| {
            w.close(io);
        }
    }
};

// -- api --------------------------------------------------------------------

/// The FNV-1a 64 hash of the prompt ids, in the byte order of the token hash of `bench-model`.
pub fn promptHash(ids: []const u32) u64 {
    assert(ids.len >= 1);

    var hasher = std.hash.Fnv1a_64.init();
    for (ids) |id| {
        hasher.update(std.mem.asBytes(&id));
    }

    return hasher.final();
}

/// A runner wrapper that writes all logits it sees to `out` and feeds the ids of `forced` in place
/// of the ids that `decode` picks. `Runner` is the runner pointer type. A runner with draft entries
/// gets them through the wrapper, so the draft loop of `decode` writes the file of the plain loop.
pub fn LogitsRecorder(comptime Runner: type) type {
    const Inner = switch (@typeInfo(Runner)) {
        .pointer => |p| p.child,
        else => @compileError("LogitsRecorder takes a runner pointer type"),
    };
    const inner_drafts = zigferencer.runner_surface.hasDraftEntries(Inner);

    return struct {
        const Self = @This();

        pub const Error = StepErrorOf(Inner) || Io.Writer.Error;

        inner: Runner,
        out: ?*Writer,
        forced: ?[]const u32,
        /// The logits of the last row that `decode` picked from, the logits of the prefill at the
        /// start. The next fed id writes them.
        held: []f32,
        /// The positions the runner stepped, one for each written entry.
        steps: u32 = 0,
        /// The draft rows of the inner runner, and its logits rows, which the draft loop reads.
        draft_rows_max: u32,
        logits: []f32,
        /// The tokens of the last verify run, so its commit writes the fed id of each kept row.
        run_tokens: [1 + limits.max_draft_rows]u32 = undefined,
        run_len: u32 = 0,

        pub fn init(inner: Runner, first_logits: []f32, out: ?*Writer, forced: ?[]const u32) Self {
            assert(first_logits.len > 0);
            if (out) |w| assert(w.header.vocab == first_logits.len);

            return .{
                .inner = inner,
                .out = out,
                .forced = forced,
                .held = first_logits,
                .draft_rows_max = if (inner_drafts) inner.draft_rows_max else 0,
                .logits = if (inner_drafts) inner.logits else &.{},
            };
        }

        /// Write the held logits with the id this call feeds, then step the runner with that id.
        pub fn step(self: *Self, id: u32, pos: u32) Error![]f32 {
            const fed = self.feedFor(self.steps, id);
            try self.write(fed);

            self.held = try self.inner.step(fed, pos);
            self.steps += 1;
            return self.held;
        }

        /// The forced id of the emitted token `index`, or `pick` with no forced ids.
        pub fn feedFor(self: *const Self, index: u32, pick: u32) u32 {
            const f = self.forced orelse return pick;
            assert(index < f.len);
            return f[index];
        }

        /// One verify run of the draft loop. Its first row feeds the held logits. Only the commit
        /// knows the rows that the run keeps, so the commit writes their logits.
        pub fn stepBatch(self: *Self, rows: []const StepRow) !void {
            if (comptime !inner_drafts) unreachable;
            assert(rows.len >= 1);
            assert(rows.len <= self.run_tokens.len);
            assert(!rows[0].draft);
            if (self.forced) |f| assert(rows[0].token == f[self.steps]);

            try self.write(rows[0].token);
            try self.inner.stepBatch(rows);
            for (rows, self.run_tokens[0..rows.len]) |r, *t| {
                t.* = r.token;
            }

            self.run_len = @intCast(rows.len);
        }

        /// Commit the first `matched` draft rows, then write the logits of each kept row before the
        /// last with the id that the next kept row feeds. The last kept row holds the next logits.
        pub fn commitDrafts(self: *Self, slot: u32, matched: u32) !void {
            if (comptime !inner_drafts) unreachable;
            assert(slot == 0);
            assert(matched < self.run_len);

            try self.inner.commitDrafts(slot, matched);
            const vocab = self.held.len;
            for (self.run_tokens[1..][0..matched], 0..) |fed, i| {
                if (self.forced) |f| assert(fed == f[self.steps + 1 + i]);
                self.held = self.logits[i * vocab ..][0..vocab];
                try self.write(fed);
            }

            self.held = self.logits[matched * vocab ..][0..vocab];
            self.steps += 1 + matched;
            self.run_len = 0;
        }

        pub fn draftStep(self: *Self, slot: u32, token: u32, pos: u32, from: anytype) ![]f32 {
            if (comptime !inner_drafts) unreachable;
            return self.inner.draftStep(slot, token, pos, from);
        }

        pub fn decodeHost(self: *Self) ?*step_stats.DecodeHost {
            if (comptime @hasDecl(Inner, "decodeHost")) return self.inner.decodeHost();
            return null;
        }

        /// Write the last entry and flush. No step follows it.
        pub fn finish(self: *Self) Io.Writer.Error!void {
            const w = self.out orelse return;

            try w.writeEntry(last_entry_id, self.held);
            try w.flush();
            assert(w.entries == self.steps + 1);
        }

        fn write(self: *Self, fed: u32) Io.Writer.Error!void {
            assert(fed < self.held.len);
            const w = self.out orelse return;
            try w.writeEntry(fed, self.held);
        }
    };
}

// -- helpers ----------------------------------------------------------------

fn StepErrorOf(comptime Inner: type) type {
    const Return = @typeInfo(@TypeOf(Inner.step)).@"fn".return_type.?;
    return @typeInfo(Return).error_union.error_set;
}

fn parseHeader(head: *const [header_bytes]u8) FormatError!Header {
    if (!std.mem.eql(u8, head[0..magic.len], &magic)) return error.NotLogitsFile;

    const header: Header = .{
        .vocab = std.mem.readInt(u32, head[8..12], .little),
        .prompt_len = std.mem.readInt(u32, head[12..16], .little),
        .first_pos = std.mem.readInt(u32, head[16..20], .little),
        .prompt_hash = std.mem.readInt(u64, head[20..28], .little),
    };
    if (header.vocab == 0 or header.vocab > limits.max_vocab) return error.BadHeader;
    if (header.prompt_len == 0 or header.prompt_len > limits.max_model_ctx) return error.BadHeader;
    if (header.first_pos == 0 or header.first_pos > limits.max_model_ctx) return error.BadHeader;

    return header;
}

fn checkFedId(header: Header, entries: u64, index: u64, id: u32) FormatError!void {
    assert(index < entries);

    const last = index + 1 == entries;
    if (last and id != last_entry_id) return error.BadFedId;
    if (!last and id >= header.vocab) return error.BadFedId;
}

/// Read the first `decode_len` fed ids of the file at `path`, after the checks against the run.
fn readForced(
    io: Io,
    arena: Allocator,
    path: []const u8,
    header: Header,
    decode_len: u32,
) (ReadError || Allocator.Error || error{UsageError})![]const u32 {
    const buffer = try arena.alloc(u8, io_buffer_bytes);
    var r = Reader.open(io, path, buffer) catch |err| {
        return args.fail(io, "--force-tokens {s}: {t}", .{ path, err });
    };
    defer r.close(io);

    const h = r.header;
    if (h.vocab != header.vocab) {
        return args.fail(io, "--force-tokens {s}: vocab {d}, this run {d}", .{
            path, h.vocab, header.vocab,
        });
    }
    if (h.prompt_len != header.prompt_len) {
        return args.fail(io, "--force-tokens {s}: prompt length {d}, this run {d}", .{
            path, h.prompt_len, header.prompt_len,
        });
    }
    if (h.first_pos != header.first_pos) {
        return args.fail(io, "--force-tokens {s}: first position {d}, this run {d}", .{
            path, h.first_pos, header.first_pos,
        });
    }
    if (h.prompt_hash != header.prompt_hash) {
        return args.fail(io, "--force-tokens {s}: prompt hash 0x{x:0>16}, this run 0x{x:0>16}", .{
            path, h.prompt_hash, header.prompt_hash,
        });
    }

    const fed_entries = r.entries - 1;
    if (fed_entries < decode_len) {
        return args.fail(io, "--force-tokens {s}: {d} fed ids, this run needs {d}", .{
            path, fed_entries, decode_len,
        });
    }

    const ids = try arena.alloc(u32, decode_len);
    for (ids, 0..) |*id, i| {
        id.* = r.fedId(i) catch |err| {
            return args.fail(io, "--force-tokens {s}: entry {d}: {t}", .{ path, i, err });
        };
    }

    return ids;
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;
const generate = zigferencer.generate;

// A canned-logits runner in the shape of the one of the `generate` tests. Each call returns the
// next fixed logits and records the id it got.
const CannedRunner = struct {
    seq: []const []f32,
    fed: [8]u32 = undefined,
    i: usize = 0,

    pub fn step(self: *CannedRunner, id: u32, pos: u32) error{}![]f32 {
        _ = pos;
        self.fed[self.i] = id;
        defer self.i += 1;

        return self.seq[self.i];
    }
};

const IdSink = struct {
    buf: [8]u32 = undefined,
    n: usize = 0,

    pub fn onToken(self: *IdSink, id: u32) !void {
        self.buf[self.n] = id;
        self.n += 1;
    }
};

fn tmpPath(tmp: *testing.TmpDir, name: []const u8, out: []u8) ![]const u8 {
    return std.fmt.bufPrint(out, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, name });
}

fn writeFile(tmp: *testing.TmpDir, name: []const u8, bytes: []const u8) !void {
    const file = try tmp.dir.createFile(testing.io, name, .{});
    defer file.close(testing.io);

    var buffer: [256]u8 = undefined;
    var w = file.writer(testing.io, &buffer);
    try w.interface.writeAll(bytes);
    try w.interface.flush();
}

/// Decode `budget` tokens from `l0` over `seq` through a recorder into `path`.
fn recordRun(
    path: []const u8,
    l0: []f32,
    seq: []const []f32,
    forced: ?[]const u32,
    budget: u32,
    runner: *CannedRunner,
    sink: *IdSink,
) !void {
    const io = testing.io;
    var buffer: [256]u8 = undefined;
    const header: Header = .{
        .vocab = @intCast(l0.len),
        .prompt_len = 3,
        .first_pos = 3,
        .prompt_hash = 0x5eed,
    };
    var out = try Writer.create(io, path, header, &buffer);
    defer out.close(io);

    runner.* = .{ .seq = seq };
    var rec = LogitsRecorder(*CannedRunner).init(runner, l0, &out, forced);
    const t0 = Io.Clock.Timestamp.now(io, .awake);
    _ = try generate.decode(&rec, l0, 3, budget, 100, 99, true, io, t0, sink);
    try rec.finish();
}

test "LogitsRecorder: the file holds every entry with the id fed after it" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [128]u8 = undefined;
    const path = try tmpPath(&tmp, "free.bin", &path_buf);

    var l0 = [_]f32{ 0, 9, 0, 0 }; // -> 1
    var l1 = [_]f32{ 0, 0, 9, 0 }; // -> 2
    var l2 = [_]f32{ 9, 0, 0, 0 }; // -> 0
    const seq = [_][]f32{ &l1, &l2, &l1 };
    var runner: CannedRunner = undefined;
    var sink: IdSink = .{};
    try recordRun(path, &l0, &seq, null, 3, &runner, &sink);

    try testing.expectEqualSlices(u32, &.{ 1, 2, 0 }, sink.buf[0..sink.n]);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 0 }, runner.fed[0..runner.i]);

    var buffer: [256]u8 = undefined;
    var r = try Reader.open(io, path, &buffer);
    defer r.close(io);
    try testing.expectEqual(@as(u64, 4), r.entries);
    const want: Header = .{ .vocab = 4, .prompt_len = 3, .first_pos = 3, .prompt_hash = 0x5eed };
    try testing.expectEqual(want, r.header);

    var logits: [4]f32 = undefined;
    const want_seq = [_][]const f32{ &l0, &l1, &l2, &l1 };
    const want_ids = [_]u32{ 1, 2, 0, last_entry_id };
    for (want_seq, want_ids, 0..) |want_logits, want_id, i| {
        try testing.expectEqual(want_id, try r.readEntry(i, &logits));
        try testing.expectEqualSlices(f32, want_logits, &logits);
    }
}

test "LogitsRecorder: forced ids reach the runner, and the hash ids stay the argmax" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [128]u8 = undefined;
    const path = try tmpPath(&tmp, "forced.bin", &path_buf);

    var l0 = [_]f32{ 0, 9, 0, 0 }; // -> 1
    var l1 = [_]f32{ 0, 0, 9, 0 }; // -> 2
    const seq = [_][]f32{ &l1, &l1 };
    const forced = [_]u32{ 3, 0 };
    var runner: CannedRunner = undefined;
    var sink: IdSink = .{};
    try recordRun(path, &l0, &seq, &forced, 2, &runner, &sink);

    try testing.expectEqualSlices(u32, &.{ 1, 2 }, sink.buf[0..sink.n]);
    try testing.expectEqualSlices(u32, &forced, runner.fed[0..runner.i]);

    var buffer: [256]u8 = undefined;
    var r = try Reader.open(testing.io, path, &buffer);
    defer r.close(testing.io);
    try testing.expectEqual(@as(u64, 3), r.entries);
    try testing.expectEqual(@as(u32, 3), try r.fedId(0));
    try testing.expectEqual(@as(u32, 0), try r.fedId(1));
    try testing.expectEqual(last_entry_id, try r.fedId(2));
}

test "Reader: refuses a short header, a bad magic, a bad header, a remainder, and no entries" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [128]u8 = undefined;
    var buffer: [256]u8 = undefined;

    // A valid header of vocab 2: magic, vocab, prompt length, first position, prompt hash.
    var good: [header_bytes]u8 = undefined;
    @memcpy(good[0..8], &magic);
    std.mem.writeInt(u32, good[8..12], 2, .little);
    std.mem.writeInt(u32, good[12..16], 5, .little);
    std.mem.writeInt(u32, good[16..20], 5, .little);
    std.mem.writeInt(u64, good[20..28], 0x5eed, .little);

    const Case = struct { name: []const u8, bytes: []const u8, err: OpenError };
    var bad_magic = good;
    bad_magic[0] = 'X';
    // A file of the first format version holds the old magic.
    var old_magic = good;
    old_magic[7] = '1';
    var zero_vocab = good;
    std.mem.writeInt(u32, zero_vocab[8..12], 0, .little);
    var huge_vocab = good;
    std.mem.writeInt(u32, huge_vocab[8..12], limits.max_vocab + 1, .little);
    var zero_prompt = good;
    std.mem.writeInt(u32, zero_prompt[12..16], 0, .little);
    // One full entry of vocab 2 is 12 bytes. Five bytes past it leave a remainder.
    const remainder = good ++ [_]u8{0} ** 17;

    const cases = [_]Case{
        .{ .name = "short", .bytes = good[0 .. header_bytes - 1], .err = error.ShortHeader },
        .{ .name = "magic", .bytes = &bad_magic, .err = error.NotLogitsFile },
        .{ .name = "version", .bytes = &old_magic, .err = error.NotLogitsFile },
        .{ .name = "vocab0", .bytes = &zero_vocab, .err = error.BadHeader },
        .{ .name = "vocabmax", .bytes = &huge_vocab, .err = error.BadHeader },
        .{ .name = "prompt0", .bytes = &zero_prompt, .err = error.BadHeader },
        .{ .name = "remainder", .bytes = &remainder, .err = error.EntryRemainder },
        .{ .name = "noentries", .bytes = &good, .err = error.NoEntries },
    };
    for (cases) |c| {
        try writeFile(&tmp, c.name, c.bytes);
        const path = try tmpPath(&tmp, c.name, &path_buf);
        try testing.expectError(c.err, Reader.open(io, path, &buffer));
    }
}

test "promptHash: equals the FNV-1a 64 of the id bytes, and the order of the ids counts" {
    const ids = [_]u32{ 7, 1, 300 };
    try testing.expectEqual(std.hash.Fnv1a_64.hash(std.mem.sliceAsBytes(&ids)), promptHash(&ids));
    try testing.expect(promptHash(&ids) != promptHash(&.{ 1, 7, 300 }));
}

test "Reader: refuses a fed id outside the vocab and a last entry without the end id" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [128]u8 = undefined;
    var buffer: [256]u8 = undefined;

    var bytes: [header_bytes + 2 * 12]u8 = @splat(0);
    @memcpy(bytes[0..8], &magic);
    std.mem.writeInt(u32, bytes[8..12], 2, .little);
    std.mem.writeInt(u32, bytes[12..16], 1, .little);
    std.mem.writeInt(u32, bytes[16..20], 1, .little);
    // Entry 0 feeds id 2, outside a vocab of 2. Entry 1 holds id 0, not the end id.
    std.mem.writeInt(u32, bytes[header_bytes..][0..4], 2, .little);
    try writeFile(&tmp, "ids", &bytes);

    const path = try tmpPath(&tmp, "ids", &path_buf);
    var r = try Reader.open(io, path, &buffer);
    defer r.close(io);
    try testing.expectError(error.BadFedId, r.fedId(0));
    try testing.expectError(error.BadFedId, r.fedId(1));
}

// -- tests: the draft loop on a real runner ---------------------------------

const QwenCpu = zigferencer.family.Of(.qwen35).Cpu;
const QwenLayer = zigferencer.family.Of(.qwen35).Layer;

/// The prompt, the window, and the decode length of the draft loop tests. The last verify run of
/// the turn stays inside the window.
const draft_prompt = [_]u32{ 2, 5, 3, 7, 4, 6 };
const draft_window: u32 = 64;
const draft_tokens: u32 = 24;

comptime {
    assert(draft_prompt.len + draft_tokens + limits.max_draft_rows <= draft_window);
}

/// The emitted ids of one turn.
const TurnIds = struct {
    buf: [draft_tokens]u32 = undefined,
    n: u32 = 0,

    pub fn onToken(self: *TurnIds, id: u32) !void {
        self.buf[self.n] = id;
        self.n += 1;
    }
};

/// The drafts of a test: each draft equals the fed id of its position at a set rate, and a seeded
/// random id otherwise. So the turn commits every matched count, which the block of a small test
/// file does not reach.
const PlannedDrafts = struct {
    runner: *QwenCpu,
    draft_rows_max: u32,
    logits: []f32,
    /// The fed ids of the turn. Entry `i` feeds position `first_pos + i`.
    fed: []const u32,
    first_pos: u32,
    right_pct: u32,
    prng: std.Random.DefaultPrng,
    draft_logits: []f32,

    pub fn step(self: *PlannedDrafts, id: u32, pos: u32) ![]f32 {
        return self.runner.step(id, pos);
    }

    pub fn stepBatch(self: *PlannedDrafts, rows: []const StepRow) !void {
        return self.runner.stepBatch(rows);
    }

    pub fn commitDrafts(self: *PlannedDrafts, slot: u32, matched: u32) !void {
        return self.runner.commitDrafts(slot, matched);
    }

    /// The draft logits after the token at `pos`: all the weight on the draft of `pos + 1`.
    pub fn draftStep(self: *PlannedDrafts, slot: u32, token: u32, pos: u32, from: anytype) ![]f32 {
        _ = token;
        _ = from;
        assert(slot == 0);
        assert(pos >= self.first_pos);

        const random = self.prng.random();
        const next = pos + 1 - self.first_pos;
        const right = next < self.fed.len and random.uintLessThan(u32, 100) < self.right_pct;
        const vocab: u32 = @intCast(self.draft_logits.len);
        const draft = if (right) self.fed[next] else random.uintLessThan(u32, vocab);
        @memset(self.draft_logits, 0);
        self.draft_logits[draft] = 1;
        return self.draft_logits;
    }
};

/// Where the drafts of a turn come from: none, the next-token block, or a plan over `fed`.
const DraftMode = union(enum) {
    none,
    block,
    planned: []const u32,
};

/// One turn of a test. A null `eos` ignores the end of sequence.
const TurnSpec = struct {
    mode: DraftMode,
    forced: ?[]const u32 = null,
    max_tokens: u32 = draft_tokens,
    eos: ?u32 = null,
    /// The rate of planned drafts that equal the fed id, in percent.
    right_pct: u32 = 60,
};

/// One recorded turn: the emitted ids and the counts of its draft rounds.
const RecordedTurn = struct {
    ids: TurnIds,
    draft: step_stats.DraftCounts,
};

/// Load the small test file with a next-token block from `tmp`.
fn loadBlockFile(arena: Allocator, tmp: *testing.TmpDir) !zigferencer.loader.Loaded {
    const built = try zigferencer.test_gguf.build(arena, QwenLayer, .{ .nextn_layers = 1 });
    try writeFile(tmp, "block.gguf", built.bytes);
    var path_buf: [128]u8 = undefined;
    const path = try tmpPath(tmp, "block.gguf", &path_buf);
    return zigferencer.loader.loadWith(testing.io, arena, path, .{
        .prefault = false,
        .quiet = true,
    });
}

/// Prefill the prompt on a fresh runner, then decode the turn of `spec` through a recorder into
/// `path`.
fn recordTurn(
    arena: Allocator,
    loaded: *const zigferencer.loader.Loaded,
    pool: *zigferencer.pool.Pool,
    spec: TurnSpec,
    path: []const u8,
) !RecordedTurn {
    assert(spec.max_tokens <= draft_tokens);
    assert(spec.right_pct <= 100);

    const io = testing.io;
    const mode = spec.mode;
    const forced = spec.forced;
    var runner = try QwenCpu.init(arena, loaded, .{
        .plan = zigferencer.kv_budget.pinned(1, draft_window),
        .max_rows = 8,
        .pool = pool,
        .policy = .{ .n_threads = 1 },
        .kv_dtype = .f32,
        .draft_rows_max = if (mode == .none) 0 else limits.draft_rows_default,
    });
    const prefilled = try generate.prefillChunks(&runner, &draft_prompt);
    const header: Header = .{
        .vocab = loaded.card.vocab_size,
        .prompt_len = draft_prompt.len,
        .first_pos = prefilled.pos,
        .prompt_hash = promptHash(&draft_prompt),
    };
    const buffer = try arena.alloc(u8, io_buffer_bytes);
    var out = try Writer.create(io, path, header, buffer);
    defer out.close(io);

    var turn: RecordedTurn = .{ .ids = .{}, .draft = .{} };
    const t0 = Io.Clock.Timestamp.now(io, .awake);
    const eos = spec.eos orelse loaded.card.vocab_size;
    const ignore_eos = spec.eos == null;
    const g = switch (mode) {
        .none, .block => blk: {
            var rec = LogitsRecorder(*QwenCpu).init(&runner, prefilled.last_logits, &out, forced);
            const g = try generate.decode(
                &rec,
                prefilled.last_logits,
                prefilled.pos,
                spec.max_tokens,
                draft_window,
                eos,
                ignore_eos,
                io,
                t0,
                &turn.ids,
            );
            try rec.finish();
            break :blk g;
        },
        .planned => |fed| blk: {
            var planned: PlannedDrafts = .{
                .runner = &runner,
                .draft_rows_max = runner.draft_rows_max,
                .logits = runner.logits,
                .fed = fed,
                .first_pos = prefilled.pos,
                .right_pct = spec.right_pct,
                .prng = .init(0xd4af7),
                .draft_logits = try arena.alloc(f32, loaded.card.vocab_size),
            };
            var rec = LogitsRecorder(*PlannedDrafts)
                .init(&planned, prefilled.last_logits, &out, forced);
            const g = try generate.decode(
                &rec,
                prefilled.last_logits,
                prefilled.pos,
                spec.max_tokens,
                draft_window,
                eos,
                ignore_eos,
                io,
                t0,
                &turn.ids,
            );
            try rec.finish();
            break :blk g;
        },
    };

    assert(g.tokens_generated == turn.ids.n);
    if (ignore_eos) assert(g.tokens_generated == spec.max_tokens);
    turn.draft = g.draft;
    return turn;
}

fn expectSameFile(arena: Allocator, want_path: []const u8, got_path: []const u8) !void {
    const dir = Io.Dir.cwd();
    const want = try dir.readFileAlloc(testing.io, want_path, arena, .unlimited);
    const got = try dir.readFileAlloc(testing.io, got_path, arena, .unlimited);
    try testing.expect(want.len > header_bytes);
    try testing.expectEqualSlices(u8, want, got);
}

test "LogitsRecorder: a run with drafts writes the bytes of the run with no drafts" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var loaded = try loadBlockFile(arena, &tmp);
    defer loaded.close();

    var pool: zigferencer.pool.Pool = undefined;
    try zigferencer.thread_policy.initPool(&pool, testing.io, .{ .n_threads = 1 });
    defer pool.deinit();

    var paths: [6][128]u8 = undefined;
    const names = [_][]const u8{ "plain", "block", "planned", "forced", "forced-d", "forced-b" };
    var p: [names.len][]const u8 = undefined;
    for (names, &paths, &p) |name, *buf, *path| {
        path.* = try tmpPath(&tmp, name, buf);
    }

    // The drafts of the block and the planned drafts each give the bytes of the plain turn.
    const plain = try recordTurn(arena, &loaded, &pool, .{ .mode = .none }, p[0]);
    try testing.expectEqual(@as(u64, 0), plain.draft.draft_rounds);
    const block = try recordTurn(arena, &loaded, &pool, .{ .mode = .block }, p[1]);
    try expectSameFile(arena, p[0], p[1]);
    try testing.expectEqualSlices(u32, &plain.ids.buf, &block.ids.buf);
    try testing.expect(block.draft.draft_rounds > 0);

    const planned_mode: DraftMode = .{ .planned = &plain.ids.buf };
    const planned = try recordTurn(arena, &loaded, &pool, .{ .mode = planned_mode }, p[2]);
    try expectSameFile(arena, p[0], p[2]);
    try testing.expectEqualSlices(u32, &plain.ids.buf, &planned.ids.buf);
    try testing.expect(planned.draft.matched > 0);
    try testing.expect(planned.draft.matched < planned.draft.drafts);

    // Forced ids that differ from the picks: the drafts match the forced ids, and the hash ids
    // stay the picks of the plain turn with the same forced ids.
    var forced: [draft_tokens]u32 = undefined;
    var prng: std.Random.DefaultPrng = .init(0xf0cced);
    for (&forced) |*id| {
        id.* = prng.random().uintLessThan(u32, loaded.card.vocab_size);
    }

    const forced_plain_spec: TurnSpec = .{ .mode = .none, .forced = &forced };
    const forced_plain = try recordTurn(arena, &loaded, &pool, forced_plain_spec, p[3]);
    const forced_spec: TurnSpec = .{ .mode = .{ .planned = &forced }, .forced = &forced };
    const forced_drafts = try recordTurn(arena, &loaded, &pool, forced_spec, p[4]);
    try expectSameFile(arena, p[3], p[4]);
    try testing.expectEqualSlices(u32, &forced_plain.ids.buf, &forced_drafts.ids.buf);
    try testing.expect(forced_drafts.draft.matched > 0);
    const forced_block_spec: TurnSpec = .{ .mode = .block, .forced = &forced };
    const forced_block = try recordTurn(arena, &loaded, &pool, forced_block_spec, p[5]);
    try expectSameFile(arena, p[3], p[5]);
    try testing.expectEqualSlices(u32, &forced_plain.ids.buf, &forced_block.ids.buf);

    var r_buffer: [256]u8 = undefined;
    var r = try Reader.open(testing.io, p[4], &r_buffer);
    defer r.close(testing.io);
    try testing.expectEqual(@as(u64, draft_tokens + 1), r.entries);
    for (forced, 0..) |id, i| {
        try testing.expectEqual(id, try r.fedId(i));
    }
}

test "LogitsRecorder: an EOS in a draft round and a full match at the cap keep the bytes" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var loaded = try loadBlockFile(arena, &tmp);
    defer loaded.close();

    var pool: zigferencer.pool.Pool = undefined;
    try zigferencer.thread_policy.initPool(&pool, testing.io, .{ .n_threads = 1 });
    defer pool.deinit();

    var want_buf: [128]u8 = undefined;
    var got_buf: [128]u8 = undefined;
    const want_path = try tmpPath(&tmp, "want", &want_buf);
    const got_path = try tmpPath(&tmp, "got", &got_buf);

    // The picks of the small test file repeat one id, so random forced ids vary the picks.
    var forced: [draft_tokens]u32 = undefined;
    var prng: std.Random.DefaultPrng = .init(0xe05);
    for (&forced) |*id| {
        id.* = prng.random().uintLessThan(u32, loaded.card.vocab_size);
    }

    const stream_spec: TurnSpec = .{ .mode = .none, .forced = &forced };
    const stream = try recordTurn(arena, &loaded, &pool, stream_spec, want_path);
    const ids = stream.ids.buf[0..stream.ids.n];

    // Every planned draft matches its forced id, so each draft round after the first pick takes
    // `run_rows` tokens, and the drafts of pick `j` sit at `j % run_rows` in 1, 2, and 3. An EOS at
    // 1 or 2 has a matched draft after it, which the draft round must drop.
    const run_rows = 1 + limits.draft_rows_default;
    const eos_at: u32 = for (run_rows + 1..ids.len) |j| {
        const inside = j % run_rows == 1 or j % run_rows == 2;
        const first = std.mem.findScalar(u32, ids[0..j], ids[j]) == null;
        if (inside and first) break @intCast(j);
    } else return error.NoEosCandidate;

    const eos = ids[eos_at];
    const plain_spec: TurnSpec = .{ .mode = .none, .forced = &forced, .eos = eos };
    const plain = try recordTurn(arena, &loaded, &pool, plain_spec, want_path);
    try testing.expectEqual(eos_at + 1, plain.ids.n);
    const modes = [_]DraftMode{ .{ .planned = &forced }, .block };
    for (modes) |mode| {
        const spec: TurnSpec = .{
            .mode = mode,
            .forced = &forced,
            .eos = eos,
            .right_pct = 100,
        };
        const got = try recordTurn(arena, &loaded, &pool, spec, got_path);
        try expectSameFile(arena, want_path, got_path);
        try testing.expectEqualSlices(u32, ids[0 .. eos_at + 1], got.ids.buf[0..got.ids.n]);
        if (mode == .planned) {
            try testing.expect(got.draft.matched < got.draft.drafts);
        }
    }

    // Each cap from one full draft round to the next ends with a full match at the cap, with the
    // last draft round cut to the tokens that the cap leaves.
    var cap: u32 = 1 + run_rows;
    while (cap <= 1 + 2 * run_rows) : (cap += 1) {
        errdefer std.debug.print("cap {d}\n", .{cap});
        const capped_spec: TurnSpec = .{ .mode = .none, .forced = &forced, .max_tokens = cap };
        const capped = try recordTurn(arena, &loaded, &pool, capped_spec, want_path);
        const spec: TurnSpec = .{
            .mode = .{ .planned = &forced },
            .forced = &forced,
            .max_tokens = cap,
            .right_pct = 100,
        };
        const got = try recordTurn(arena, &loaded, &pool, spec, got_path);
        try expectSameFile(arena, want_path, got_path);
        try testing.expectEqualSlices(u32, capped.ids.buf[0..cap], got.ids.buf[0..cap]);
        try testing.expect(got.draft.draft_rounds > 0);
        try testing.expectEqual(got.draft.drafts, got.draft.matched);
    }
}
