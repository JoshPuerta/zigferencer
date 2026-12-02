//! The disk tier of the prompt cache: the `.zkv` snapshot format, the files of one namespace in
//! one directory, and the index of their prefixes. `prompt_cache.zig` holds the RAM tier and the
//! admission policy over both tiers. This file reads no RAM state, so a test can run it alone.
//!
//! Disk file. `<dir>/<hexkey>.zkv` holds a fixed `DiskHeader`, then the tokens, the last logits,
//! and the blob. `payload_fnv` guards a torn file, and `model_fp` plus the stored tokens guard
//! hash collisions across models. A bad file is deleted and reads as a miss. A failed write
//! closes and deletes its file, so it leaves no torn file.
//!
//! Disk index. `loadBestPrefix` needs the disk tier scannable, because its callers track no
//! boundary lists. An entry holds the key and the tokens of one file, never the blob. An entry
//! goes stale when its file is deleted from outside or torn, and the verified load drops it, so
//! the index heals itself. Eviction removes the entry of each file that it deletes. The index
//! holds at most `limits.serve_prefix_disk_index_max` entries, and `loadIndex` reports the files
//! past the bound. For a new key at the bound, `persist` evicts the oldest own file and its entry.
//! When stale entries still fill the index, `persist` writes nothing, counts the refusal, and warns
//! once, because a capped index must never read as a complete one. `persist` reserves the entry
//! before the write, so the tier writes no file that the index does not hold.
//!
//! Namespaces. `model_fp` names the namespace of every file a tier writes, and `budget` bounds
//! that namespace alone. Many models and processes can share one directory. A scan skips a
//! foreign file silently, uses none of the bound on it, and never counts or deletes it. A file
//! that fails to open, to read, or to stat skips both roles, so one transient IO error never
//! makes a namespace look small enough to keep growing.
//!
//! Ownership. `load` and `loadBestPrefix` return a `DiskEntry` whose slices come from `gpa`. The
//! map closes before they return, so no view into a file leaves the tier.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const file_map = @import("../os/file_map.zig");
const mmap = @import("../io/mmap.zig");
const limits = @import("../core/limits.zig");
const prop = @import("../core/utils/prop.zig");
const time = @import("../core/utils/time.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.cache);

/// An expected warning stays out of the test output, so the test runner logs it at debug.
const expected_warn_level: std.log.Level = if (@import("builtin").is_test) .debug else .warn;

// -- constants --------------------------------------------------------------

/// Magic and version of the snapshot file.
pub const magic: u32 = 0x315A4B5A; // "ZKV1"

pub const version: u32 = 1;

// -- types ------------------------------------------------------------------

/// Why a snapshot image does not parse.
pub const ImageError = error{ ImageTruncated, ImageForeign, ImageSizeOverflow, ImageTorn };

/// The views of one snapshot image into its bytes.
pub const Image = struct {
    n_tokens: u32,
    tokens: []const u8,
    logits: []const u8,
    blob: []const u8,
};

pub const DiskHeader = extern struct {
    magic: u32,
    version: u32,
    model_fp: u64,
    n_tokens: u32,
    n_logits: u32,
    blob_len: u64,
    payload_fnv: u64,
};

comptime {
    // A field change must not move the bytes of the files that users already keep.
    assert(@sizeOf(DiskHeader) == 40);
    assert(@offsetOf(DiskHeader, "magic") == 0);
    assert(@offsetOf(DiskHeader, "version") == 4);
    assert(@offsetOf(DiskHeader, "model_fp") == 8);
    assert(@offsetOf(DiskHeader, "n_tokens") == 16);
    assert(@offsetOf(DiskHeader, "n_logits") == 20);
    assert(@offsetOf(DiskHeader, "blob_len") == 24);
    assert(@offsetOf(DiskHeader, "payload_fnv") == 32);
}

/// What `persist` did with a snapshot: wrote and indexed it, or refused a new key.
pub const PersistResult = enum { written, index_full };

/// The owned content of one disk file: a cache entry without its LRU fields.
pub const DiskEntry = struct {
    key: u64,
    tokens: []u32, // owned
    n: u32, // == tokens.len
    blob: []u8, // owned
    last_logits: []f32, // owned
};

/// One entry of the disk index: the key and the prefix tokens of a file, never the blob.
const DiskIndexEntry = struct {
    key: u64,
    tokens: []u32, // owned
};

/// The result of one read of a disk file: an owned entry, a miss, or a file that fails validation.
const DiskLoad = union(enum) {
    entry: DiskEntry,
    miss,
    invalid,
};

/// The disk level of the prompt cache: one directory, one namespace, and its index.
pub const DiskTier = struct {
    gpa: Allocator,
    io: Io,
    dir: []const u8, // cwd-relative, outlives the tier
    budget: usize, // bytes of the own namespace
    model_fp: u64,
    bw_bps: f64 = 200.0e6,
    /// The disk index. Empty until `loadIndex`, then kept in step by persist, drop, and eviction.
    index: std.ArrayList(DiskIndexEntry) = .empty,
    /// The new keys that `persist` refused at a full index.
    index_refused: u64 = 0,
    /// Whether the warn line of the current full spell is out. A drop below the bound clears it.
    index_full_warned: bool = false,

    pub const InitError = Io.Dir.CreateDirPathError;
    pub const PersistError = std.fmt.BufPrintError || Allocator.Error || Io.File.OpenError ||
        Io.Writer.Error;

    /// Create `dir` (cwd-relative) and record the budget and fingerprint.
    /// `dir` must outlive the tier.
    pub fn init(
        gpa: Allocator,
        io: Io,
        dir: []const u8,
        budget: usize,
        model_fp: u64,
    ) InitError!DiskTier {
        assert(dir.len > 0);
        assert(budget > 0);
        try Io.Dir.cwd().createDirPath(io, dir);
        return .{ .gpa = gpa, .io = io, .dir = dir, .budget = budget, .model_fp = model_fp };
    }

    pub fn deinit(self: *DiskTier) void {
        if (self.index_refused > 0) {
            logExpectedWarn("disk index: {d} new keys refused at {d} entries in {s}", .{
                self.index_refused, limits.serve_prefix_disk_index_max, self.dir,
            });
        }

        for (self.index.items) |*ie| {
            self.gpa.free(ie.tokens);
        }

        self.index.deinit(self.gpa);
    }

    // -- the disk index -----------------------------------------------------

    /// Build the disk index: one entry per `.zkv` file of this namespace. Best-effort, because a
    /// missing entry is a cache miss.
    pub fn loadIndex(self: *DiskTier) void {
        assert(self.index.items.len == 0);
        defer assert(self.index.items.len <= limits.serve_prefix_disk_index_max);

        const io = self.io;
        var dir = Io.Dir.cwd().openDir(io, self.dir, .{ .iterate = true }) catch return;
        defer dir.close(io);

        var skipped: usize = 0;
        var it = dir.iterate();
        while (it.next(io) catch null) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".zkv")) continue;

            // Check the fingerprint before the cap, so a foreign file uses no capacity.
            const tokens = (self.readOwnTokens(io, entry.name) catch continue) orelse continue;
            if (self.index.items.len >= limits.serve_prefix_disk_index_max) {
                self.gpa.free(tokens);
                skipped += 1;
                continue;
            }

            self.addIndexEntry(prefixKey(self.model_fp, tokens), tokens) catch
                self.gpa.free(tokens);
        }

        if (skipped > 0) {
            log.warn("disk index full at {d} entries: {d} files not indexed in {s}", .{
                limits.serve_prefix_disk_index_max, skipped, self.dir,
            });
        }
    }

    /// The count of indexed disk entries, for the startup witness.
    pub fn indexLen(self: *const DiskTier) usize {
        return self.index.items.len;
    }

    // -- load ---------------------------------------------------------------

    /// Load and verify the snapshot for `key` and `tokens`. Returns an owned entry, or null
    /// for an absent, corrupt, or mismatched file. A bad file is deleted.
    pub fn load(self: *DiskTier, key: u64, tokens: []const u32) Allocator.Error!?DiskEntry {
        // Windows refuses to delete a mapped file, so the delete starts after the map closes.
        const loaded = switch (try self.readDiskEntry(key, tokens)) {
            .entry => |e| e,
            .miss => null,
            .invalid => self.dropDisk(key),
        };
        if (loaded) |e| {
            assert(e.n == tokens.len);
            assert(std.mem.eql(u32, e.tokens, tokens));
        }

        return loaded;
    }

    /// Try the index entries longer than `floor_n`, longest first, and return the first file
    /// that loads. A failed entry drops, so the loop ends within the index length.
    pub fn loadBestPrefix(self: *DiskTier, tokens: []const u32, floor_n: u32) ?DiskEntry {
        while (true) {
            var best_i: ?usize = null;
            var best_n: usize = floor_n;
            for (self.index.items, 0..) |*ie, i| {
                if (ie.tokens.len <= best_n or ie.tokens.len > tokens.len) continue;
                if (!std.mem.eql(u32, ie.tokens, tokens[0..ie.tokens.len])) continue;

                best_i = i;
                best_n = ie.tokens.len;
            }

            const i = best_i orelse return null;
            const key = self.index.items[i].key;
            const loaded = (self.load(
                key,
                self.index.items[i].tokens,
            ) catch null) orelse {
                self.removeIndexEntry(key);
                continue;
            };
            assert(loaded.n > floor_n);
            assert(std.mem.eql(u32, loaded.tokens, tokens[0..loaded.n]));
            return loaded;
        }
    }

    // -- persist ------------------------------------------------------------

    /// Write a snapshot file and index it, or refuse a new key when the index stays full.
    pub fn persist(
        self: *DiskTier,
        key: u64,
        tokens: []const u32,
        blob: []const u8,
        last_logits: []const f32,
    ) PersistError!PersistResult {
        assert(tokens.len > 0);
        assert(key == prefixKey(self.model_fp, tokens));
        const bound = limits.serve_prefix_disk_index_max;
        defer assert(self.index.items.len <= bound);

        // Reserve the index entry first, so a failed allocation leaves no file without an entry.
        const dup = try self.gpa.dupe(u32, tokens);
        errdefer self.gpa.free(dup);

        try self.index.ensureUnusedCapacity(self.gpa, 1);
        const new_key = self.indexEntryOf(key) == null;
        const need = @sizeOf(DiskHeader) + std.mem.sliceAsBytes(tokens).len +
            std.mem.sliceAsBytes(last_logits).len + blob.len;
        self.diskEvictToFit(need, new_key);
        if (new_key and self.index.items.len >= bound) {
            self.gpa.free(dup);
            self.refuseKey(key);
            return .index_full;
        }

        try self.persistToDisk(key, tokens, blob, last_logits);
        assert(self.bw_bps > 0);
        self.addIndexEntry(key, dup) catch unreachable; // the capacity is reserved
        assert(self.indexEntryOf(key) != null);
        return .written;
    }

    /// The read-back time of a blob of `blob_len` bytes at the measured bandwidth.
    pub fn readBackNs(self: *const DiskTier, blob_len: usize) u64 {
        return @intFromFloat(@as(f64, @floatFromInt(blob_len)) / self.bw_bps * 1e9);
    }

    // -- internals ----------------------------------------------------------

    /// Return the owned prefix tokens of one file, or null for a foreign, bad, or short file.
    /// The caller derives the key from the tokens, so a renamed file cannot alias a prefix.
    /// The promotion load checks the payload FNV before any byte reaches a KV slot.
    fn readOwnTokens(self: *DiskTier, io: Io, name: []const u8) !?[]u32 {
        var pathbuf: [512]u8 = undefined;
        const path = try std.fmt.bufPrint(&pathbuf, "{s}/{s}", .{ self.dir, name });
        var mapped = try mmap.openReadOnly(io, path);
        defer mapped.close();

        const bytes = mapped.bytes();
        if (bytes.len < @sizeOf(DiskHeader)) return null;

        var hdr: DiskHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(DiskHeader)]);
        if (hdr.magic != magic or hdr.version != version or hdr.model_fp != self.model_fp) {
            return null;
        }

        const tok_bytes: usize = @as(usize, hdr.n_tokens) * @sizeOf(u32);
        if (hdr.n_tokens == 0 or bytes.len < @sizeOf(DiskHeader) + tok_bytes) return null;

        const tokens = try self.gpa.alloc(u32, hdr.n_tokens);
        @memcpy(std.mem.sliceAsBytes(tokens), bytes[@sizeOf(DiskHeader)..][0..tok_bytes]);
        return tokens;
    }

    /// Take ownership of `tokens` and record the entry. An entry for the same key is replaced.
    fn addIndexEntry(self: *DiskTier, key: u64, tokens: []u32) !void {
        if (self.indexEntryOf(key)) |i| {
            self.gpa.free(self.index.items[i].tokens);
            self.index.items[i].tokens = tokens;
            return;
        }

        try self.index.append(self.gpa, .{ .key = key, .tokens = tokens });
    }

    fn indexEntryOf(self: *const DiskTier, key: u64) ?usize {
        for (self.index.items, 0..) |*ie, i| {
            if (ie.key == key) return i;
        }

        return null;
    }

    fn removeIndexEntry(self: *DiskTier, key: u64) void {
        const i = self.indexEntryOf(key) orelse return;
        self.gpa.free(self.index.items[i].tokens);
        _ = self.index.swapRemove(i);
        assert(self.index.items.len < limits.serve_prefix_disk_index_max);
        self.index_full_warned = false;
    }

    /// Count a new key that a full index refuses. The first refusal of a full spell warns.
    fn refuseKey(self: *DiskTier, key: u64) void {
        self.index_refused += 1;
        const format = "disk index full at {d} entries in {s}: {x:0>16}.zkv not written";
        const args = .{ limits.serve_prefix_disk_index_max, self.dir, key };
        if (self.index_full_warned) {
            log.debug(format, args);
            return;
        }

        self.index_full_warned = true;
        logExpectedWarn(format, args);
    }

    /// `<dir>/<hexkey>.zkv` into `buf`.
    fn diskPath(self: *const DiskTier, key: u64, buf: []u8) ![]u8 {
        return std.fmt.bufPrint(buf, "{s}/{x:0>16}.zkv", .{ self.dir, key });
    }

    /// Map, verify, and copy the snapshot for `key` and `tokens`. The map closes when this
    /// function returns, so the entry owns copies of all its bytes.
    fn readDiskEntry(self: *DiskTier, key: u64, tokens: []const u32) !DiskLoad {
        // Map the file.
        const io = self.io;
        var pathbuf: [512]u8 = undefined;
        const path = self.diskPath(key, &pathbuf) catch return .miss;
        var mapped = mmap.openReadOnly(io, path) catch |err| {
            // A file that is absent is a plain miss. A directory that Windows cannot map gives
            // only misses, so that case gets a line.
            if (err == error.ModelFileNotMapped) {
                log.warn("disk cache: {x:0>16}.zkv: {s}", .{ key, file_map.not_mapped_message });
            }

            return .miss;
        };
        defer mapped.close();

        // Validate the image, then the collision guard.
        const bytes = mapped.bytes();
        const image = parseImage(bytes, self.model_fp) catch |err| {
            const format = "disk cache: {x:0>16}.zkv is not a valid snapshot ({t}), " ++
                "so it is a miss";
            logExpectedWarn(format, .{ key, err });
            return .invalid;
        };
        if (!std.mem.eql(u8, image.tokens, std.mem.sliceAsBytes(tokens))) {
            return .miss; // collision: different prompt
        }

        // Copy the payload into an owned entry.
        const e_tokens = try self.gpa.dupe(u32, tokens);
        errdefer self.gpa.free(e_tokens);

        const e_logits = try self.gpa.alloc(f32, image.logits.len / @sizeOf(f32));
        errdefer self.gpa.free(e_logits);

        @memcpy(std.mem.sliceAsBytes(e_logits), image.logits);
        const e_blob = try self.gpa.dupe(u8, image.blob);
        log.debug("disk restore: {x:0>16}.zkv, {d} bytes read", .{ key, bytes.len });
        return .{ .entry = .{
            .key = key,
            .tokens = e_tokens,
            .n = image.n_tokens,
            .blob = e_blob,
            .last_logits = e_logits,
        } };
    }

    /// Delete a bad or stale disk file, and report a miss.
    fn dropDisk(self: *DiskTier, key: u64) ?DiskEntry {
        const io = self.io;
        self.removeIndexEntry(key);
        var pathbuf: [512]u8 = undefined;
        const path = self.diskPath(key, &pathbuf) catch return null;
        Io.Dir.cwd().deleteFile(io, path) catch {};
        return null;
    }

    /// Write a snapshot file. The caller evicts first, so the file fits the budget.
    /// Refines `bw_bps` from the write throughput, which stands in for the read speed.
    fn persistToDisk(
        self: *DiskTier,
        key: u64,
        tokens: []const u32,
        blob: []const u8,
        last_logits: []const f32,
    ) !void {
        // Build the header.
        const io = self.io;
        const tok_bytes = std.mem.sliceAsBytes(tokens);
        const log_bytes = std.mem.sliceAsBytes(last_logits);
        const total = @sizeOf(DiskHeader) + tok_bytes.len + log_bytes.len + blob.len;

        var h = std.hash.Fnv1a_64.init();
        h.update(tok_bytes);
        h.update(log_bytes);
        h.update(blob);
        const hdr: DiskHeader = .{
            .magic = magic,
            .version = version,
            .model_fp = self.model_fp,
            .n_tokens = @intCast(tokens.len),
            .n_logits = @intCast(last_logits.len),
            .blob_len = blob.len,
            .payload_fnv = h.final(),
        };

        // Write the file, and time it.
        var pathbuf: [512]u8 = undefined;
        const path = try self.diskPath(key, &pathbuf);
        const wbuf = try self.gpa.alloc(u8, 1 << 20);
        defer self.gpa.free(wbuf);

        const t0 = Io.Clock.Timestamp.now(io, .awake);
        const file = try Io.Dir.cwd().createFile(io, path, .{});
        var fw: Io.File.Writer = .init(file, io, wbuf);
        const parts = [_][]const u8{ std.mem.asBytes(&hdr), tok_bytes, log_bytes, blob };
        writeParts(&fw.interface, &parts) catch |err| {
            if (fw.err) |cause| {
                log.debug("disk persist: {x:0>16}.zkv, write failed: {t}", .{ key, cause });
            }

            // A file that stays does no harm. A short file is not an own file, and a longer
            // one fails the image check of the next load of its key, which deletes it.
            file.close(io);
            Io.Dir.cwd().deleteFile(io, path) catch {};
            return err;
        };
        file.close(io);
        log.debug("disk persist: {x:0>16}.zkv, {d} bytes written", .{ key, total });
        const dt_ns: f64 = @floatFromInt(time.elapsedNs(t0, Io.Clock.Timestamp.now(io, .awake)));
        if (dt_ns > 0) {
            self.bw_bps = @as(f64, @floatFromInt(total)) / (dt_ns / 1e9);
        }
    }

    /// The own-namespace share of the directory: bytes, file count, and the oldest file by mtime.
    const OwnScan = struct {
        total: u64,
        count: usize,
        oldest: [256]u8,
        oldest_len: usize,
    };

    /// Measure the own-namespace share of the directory. Only the `model_fp` in the header tells
    /// an own file from a foreign one. Null means the directory did not open.
    fn scanOwnNamespace(self: *const DiskTier, io: Io) ?OwnScan {
        var dir = Io.Dir.cwd().openDir(io, self.dir, .{ .iterate = true }) catch return null;
        defer dir.close(io);

        var scan: OwnScan = .{ .total = 0, .count = 0, .oldest = undefined, .oldest_len = 0 };
        var oldest_ns: i96 = std.math.maxInt(i96);
        var it = dir.iterate();
        while (it.next(io) catch null) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".zkv")) continue;
            if (!self.ownsFile(io, &dir, entry.name)) continue;

            const st = dir.statFile(io, entry.name, .{}) catch continue;
            scan.total += st.size;
            scan.count += 1;
            if (st.mtime.nanoseconds < oldest_ns and entry.name.len <= scan.oldest.len) {
                oldest_ns = st.mtime.nanoseconds;
                @memcpy(scan.oldest[0..entry.name.len], entry.name);
                scan.oldest_len = entry.name.len;
            }
        }

        return scan;
    }

    /// Report whether `name` holds a snapshot of this namespace. It reads the header alone.
    fn ownsFile(self: *const DiskTier, io: Io, dir: *Io.Dir, name: []const u8) bool {
        const file = dir.openFile(io, name, .{}) catch return false;
        defer file.close(io);

        var hdr: DiskHeader = undefined;
        const n = file.readPositionalAll(io, std.mem.asBytes(&hdr), 0) catch return false;
        if (n < @sizeOf(DiskHeader)) return false;

        return hdr.magic == magic and hdr.version == version and hdr.model_fp == self.model_fp;
    }

    /// Evict the oldest own file by mtime until this namespace plus `need` fits `budget`, and for
    /// a new key until the index has a free entry. Best-effort: a directory error stops it.
    fn diskEvictToFit(self: *DiskTier, need: usize, new_key: bool) void {
        const io = self.io;
        var scan = self.scanOwnNamespace(io) orelse return;
        // Each pass deletes one own file, so the first scan count bounds the passes.
        const max_passes = scan.count;
        for (0..max_passes) |_| {
            const over = scan.total + need > self.budget;
            const full = new_key and self.index.items.len >= limits.serve_prefix_disk_index_max;
            if (!over and !full) return;
            if (scan.oldest_len == 0) return;

            var pathbuf: [512]u8 = undefined;
            const path = std.fmt.bufPrint(&pathbuf, "{s}/{s}", .{
                self.dir, scan.oldest[0..scan.oldest_len],
            }) catch return;
            Io.Dir.cwd().deleteFile(io, path) catch return;
            if (keyOfName(scan.oldest[0..scan.oldest_len])) |key| {
                self.removeIndexEntry(key);
            }
            log.debug("disk evict: {s}, own namespace over {s}", .{
                scan.oldest[0..scan.oldest_len], if (over) "budget" else "the index bound",
            });
            scan = self.scanOwnNamespace(io) orelse return;
        }
    }
};

// -- api --------------------------------------------------------------------

/// Parse the bytes of one `.zkv` file of the namespace `model_fp`. The file is input, so every size
/// sum is checked and every view lies inside `bytes`.
pub fn parseImage(bytes: []const u8, model_fp: u64) ImageError!Image {
    if (bytes.len < @sizeOf(DiskHeader)) return error.ImageTruncated;

    var hdr: DiskHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(DiskHeader)]);
    if (hdr.magic != magic or hdr.version != version or hdr.model_fp != model_fp) {
        return error.ImageForeign;
    }

    // Size the three parts in u64, then check each sum.
    const tok_bytes: u64 = @as(u64, hdr.n_tokens) * @sizeOf(u32);
    const log_bytes: u64 = @as(u64, hdr.n_logits) * @sizeOf(f32);
    const after_tokens = std.math.add(u64, @sizeOf(DiskHeader), tok_bytes) catch unreachable;
    const after_logits = std.math.add(u64, after_tokens, log_bytes) catch unreachable;
    const need = std.math.add(u64, after_logits, hdr.blob_len) catch {
        return error.ImageSizeOverflow;
    };
    if (bytes.len < need) return error.ImageTruncated;

    // Check the payload FNV.
    const image: Image = .{
        .n_tokens = hdr.n_tokens,
        .tokens = bytes[@sizeOf(DiskHeader)..@intCast(after_tokens)],
        .logits = bytes[@intCast(after_tokens)..@intCast(after_logits)],
        .blob = bytes[@intCast(after_logits)..@intCast(need)],
    };
    var h = std.hash.Fnv1a_64.init();
    h.update(image.tokens);
    h.update(image.logits);
    h.update(image.blob);
    if (h.final() != hdr.payload_fnv) return error.ImageTorn;

    return image;
}

/// Key for the prefix `tokens` under `model_fp`: FNV-1a over the fingerprint, then the token
/// bytes. The lookup compares the stored tokens, so the hash only needs a good spread.
pub fn prefixKey(model_fp: u64, tokens: []const u32) u64 {
    var h = std.hash.Fnv1a_64.init();
    h.update(std.mem.asBytes(&model_fp));
    h.update(std.mem.sliceAsBytes(tokens));
    return h.final();
}

// -- helpers ----------------------------------------------------------------

/// Write each part, then flush.
fn writeParts(w: *Io.Writer, parts: []const []const u8) Io.Writer.Error!void {
    for (parts) |part| {
        try w.writeAll(part);
    }

    try w.flush();
}

/// Log a warning that a test expects at debug, and at warn in every other build.
fn logExpectedWarn(comptime format: []const u8, args: anytype) void {
    if (expected_warn_level == .debug) {
        log.debug(format, args);
    } else {
        log.warn(format, args);
    }
}

/// The key that `<hexkey>.zkv` names, or null for another name. It accepts exactly what
/// `diskPath` writes: 16 lowercase hex digits and the extension.
fn keyOfName(name: []const u8) ?u64 {
    if (name.len != 16 + ".zkv".len or !std.mem.endsWith(u8, name, ".zkv")) return null;

    var key: u64 = 0;
    for (name[0..16]) |c| {
        const digit: u64 = switch (c) {
            '0'...'9' => c - '0',
            'a'...'f' => c - 'a' + 10,
            else => return null,
        };
        key = key << 4 | digit;
    }

    return key;
}

// -- tests ------------------------------------------------------------------

/// Test helper: the on-disk path of one cached prefix. The tests of the parent use it too.
pub fn testDiskPath(buf: []u8, dir: []const u8, key: u64) ![]u8 {
    return std.fmt.bufPrint(buf, "{s}/{x:0>16}.zkv", .{ dir, key });
}

/// Test helper: whether a snapshot file is present. The tests of the parent use it too.
pub fn testDiskFileExists(io: Io, dir: []const u8, key: u64) bool {
    var buf: [256]u8 = undefined;
    const path = testDiskPath(&buf, dir, key) catch return false;
    const f = Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

/// Test helper: pin one snapshot file's mtime. Eviction follows mtime, and back-to-back files tie.
fn testSetMtime(io: Io, dir: []const u8, key: u64, ns: i96) !void {
    var buf: [256]u8 = undefined;
    const path = try testDiskPath(&buf, dir, key);
    // Windows sets the time through a handle, and the write mode grants the attribute write right.
    const file = try Io.Dir.cwd().openFile(io, path, .{ .mode = .write_only });
    defer file.close(io);

    try file.setTimestamps(io, .{
        .modify_timestamp = .{ .new = .{ .nanoseconds = ns } },
    });
}

/// Test helper: persist a snapshot that the tier must write.
fn testPersist(
    tier: *DiskTier,
    key: u64,
    tokens: []const u32,
    blob: []const u8,
    logits: []const f32,
) !void {
    try std.testing.expectEqual(.written, try tier.persist(key, tokens, blob, logits));
}

/// Test helper: free the owned slices of a loaded entry.
fn testFreeEntry(gpa: Allocator, e: DiskEntry) void {
    gpa.free(e.tokens);
    gpa.free(e.blob);
    gpa.free(e.last_logits);
}

/// Test helper: the keys of the own files of the directory of `tier`, at most `out.len`.
fn testOwnKeys(tier: *const DiskTier, out: []u64) ![]u64 {
    const io = tier.io;
    var dir = try Io.Dir.cwd().openDir(io, tier.dir, .{ .iterate = true });
    defer dir.close(io);

    var n: usize = 0;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (!tier.ownsFile(io, &dir, entry.name)) continue;

        try std.testing.expect(n < out.len);
        out[n] = keyOfName(entry.name) orelse return error.TestUnexpectedNull;
        n += 1;
    }

    return out[0..n];
}

/// Test helper: check that the index holds every own file of the directory.
fn testIndexHoldsFiles(tier: *const DiskTier) !void {
    var buf: [64]u64 = undefined;
    for (try testOwnKeys(tier, &buf)) |key| {
        try std.testing.expect(tier.indexEntryOf(key) != null);
    }
}

test "DiskTier: disk pressure evicts the oldest file of the same namespace" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dirbuf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dirbuf, ".zig-cache/tmp/{s}/pc", .{&tmp.sub_path});

    const fp: u64 = 0xF00D;
    const blob = [_]u8{7} ** 256;
    const logits = [_]f32{ 0, 1 };
    const t1 = [_]u32{ 1, 1, 1, 1 };
    const t2 = [_]u32{ 2, 2, 2, 2 };
    const t3 = [_]u32{ 3, 3, 3, 3 };
    // The persisted file is header + tokens + logits + blob. A budget of two
    // files plus a margin takes the third only after one eviction.
    const file_bytes: u64 = @sizeOf(
        DiskHeader,
    ) + t1.len * @sizeOf(u32) + logits.len * @sizeOf(f32) + blob.len;
    const budget: usize = @intCast(2 * file_bytes + 8);

    var cache: DiskTier = try .init(gpa, io, dir, budget, fp);
    defer cache.deinit();

    try testPersist(&cache, prefixKey(fp, &t1), &t1, &blob, &logits);
    try testSetMtime(io, dir, prefixKey(fp, &t1), 1_000_000_000);

    try testPersist(&cache, prefixKey(fp, &t2), &t2, &blob, &logits);
    try testSetMtime(io, dir, prefixKey(fp, &t2), 2_000_000_000);

    // Two files already fill the budget, so the third forces one eviction.
    try testPersist(&cache, prefixKey(fp, &t3), &t3, &blob, &logits);
    try testSetMtime(io, dir, prefixKey(fp, &t3), 3_000_000_000);

    try std.testing.expect(!testDiskFileExists(io, dir, prefixKey(fp, &t1))); // oldest
    try std.testing.expect(testDiskFileExists(io, dir, prefixKey(fp, &t2)));
    try std.testing.expect(testDiskFileExists(io, dir, prefixKey(fp, &t3)));

    const scan = cache.scanOwnNamespace(io) orelse return error.TestUnexpectedNull;
    try std.testing.expectEqual(@as(usize, 2), scan.count);
    try std.testing.expect(scan.total <= budget);
}

test "DiskTier: disk eviction never counts or deletes a foreign namespace" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dirbuf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dirbuf, ".zig-cache/tmp/{s}/pc", .{&tmp.sub_path});

    const fp_a: u64 = 0xA;
    const fp_b: u64 = 0xB;
    const blob = [_]u8{7} ** 256;
    const logits = [_]f32{ 0, 1 };
    const t1 = [_]u32{ 1, 1, 1, 1 };
    const t2 = [_]u32{ 2, 2, 2, 2 };
    const t3 = [_]u32{ 3, 3, 3, 3 };
    const t4 = [_]u32{ 4, 4, 4, 4 };
    const file_bytes: u64 = @sizeOf(
        DiskHeader,
    ) + t1.len * @sizeOf(u32) + logits.len * @sizeOf(f32) + blob.len;
    // One file per namespace. Every further persist must evict.
    const budget: usize = @intCast(file_bytes);

    // Both tiers point at one directory under their own fingerprints. The
    // prefix tokens repeat across the two, and the key folds the fingerprint,
    // so the two namespaces hold different files for the same prefix.
    var a: DiskTier = try .init(gpa, io, dir, budget, fp_a);
    defer a.deinit();
    var b: DiskTier = try .init(gpa, io, dir, budget, fp_b);
    defer b.deinit();

    // B lays down two files, both older than anything A writes. A blind policy
    // that summed the directory evicts these first.
    try testPersist(&b, prefixKey(fp_b, &t1), &t1, &blob, &logits);
    try testSetMtime(io, dir, prefixKey(fp_b, &t1), 1_000_000_000);
    b.budget = 1 << 20; // hold both B files while A takes the pressure
    try testPersist(&b, prefixKey(fp_b, &t2), &t2, &blob, &logits);
    try testSetMtime(io, dir, prefixKey(fp_b, &t2), 2_000_000_000);

    // A now writes four files under a one-file budget.
    const a_keys = [_]u64{
        prefixKey(fp_a, &t1),
        prefixKey(fp_a, &t2),
        prefixKey(fp_a, &t3),
        prefixKey(fp_a, &t4),
    };
    const a_tokens = [_][]const u32{ &t1, &t2, &t3, &t4 };
    for (a_keys, a_tokens, 0..) |k, toks, i| {
        try testPersist(&a, k, toks, &blob, &logits);
        try testSetMtime(io, dir, k, @as(i96, @intCast(3 + i)) * 1_000_000_000);
    }

    // Every B file survives, and A holds one file inside its own budget.
    try std.testing.expect(testDiskFileExists(io, dir, prefixKey(fp_b, &t1)));
    try std.testing.expect(testDiskFileExists(io, dir, prefixKey(fp_b, &t2)));
    const scan_a = a.scanOwnNamespace(io) orelse return error.TestUnexpectedNull;
    try std.testing.expectEqual(@as(usize, 1), scan_a.count);
    try std.testing.expect(scan_a.total <= budget);
    try std.testing.expect(testDiskFileExists(io, dir, a_keys[3])); // newest A file

    // The other direction. A's one file becomes the oldest in the directory,
    // and B goes over its budget. A blind policy takes A's file.
    try testSetMtime(io, dir, a_keys[3], 500_000_000);
    b.budget = budget;
    try testPersist(&b, prefixKey(fp_b, &t3), &t3, &blob, &logits);
    try testSetMtime(io, dir, prefixKey(fp_b, &t3), 9_000_000_000);

    try std.testing.expect(testDiskFileExists(io, dir, a_keys[3]));
    const scan_a2 = a.scanOwnNamespace(io) orelse return error.TestUnexpectedNull;
    try std.testing.expectEqual(@as(usize, 1), scan_a2.count);
    const scan_b = b.scanOwnNamespace(io) orelse return error.TestUnexpectedNull;
    try std.testing.expectEqual(@as(usize, 1), scan_b.count);
    try std.testing.expect(scan_b.total <= budget);
    try std.testing.expect(!testDiskFileExists(io, dir, prefixKey(fp_b, &t1))); // oldest B file
    try std.testing.expect(!testDiskFileExists(io, dir, prefixKey(fp_b, &t2)));
    try std.testing.expect(testDiskFileExists(io, dir, prefixKey(fp_b, &t3)));
}

test "DiskTier: a failed write closes the file and leaves no partial file" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // A device that refuses every write makes the flush fail after the open.
    const full = "/dev/full";
    const probe = Io.Dir.cwd().openFile(io, full, .{ .mode = .write_only }) catch
        return error.SkipZigTest;
    probe.close(io);

    var dirbuf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dirbuf, ".zig-cache/tmp/{s}/pc", .{&tmp.sub_path});
    const fp: u64 = 0xF00D;
    const tokens = [_]u32{ 1, 2, 3 };
    const key = prefixKey(fp, &tokens);

    var tier: DiskTier = try .init(gpa, io, dir, 1 << 20, fp);
    defer tier.deinit();

    var pathbuf: [256]u8 = undefined;
    const path = try testDiskPath(&pathbuf, dir, key);
    Io.Dir.cwd().symLink(io, full, path, .{}) catch return error.SkipZigTest;

    const blob = [_]u8{7} ** 64;
    try std.testing.expectError(error.WriteFailed, tier.persist(key, &tokens, &blob, &.{}));
    try std.testing.expect(!testDiskFileExists(io, dir, key));
    try std.testing.expectEqual(@as(usize, 0), tier.indexLen());
}

test "DiskTier: the index holds every file that the tier writes" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dirbuf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dirbuf, ".zig-cache/tmp/{s}/pc", .{&tmp.sub_path});
    const fp: u64 = 0xF00D;
    const blob = [_]u8{7} ** 64;
    const t1 = [_]u32{ 1, 1 };
    const t2 = [_]u32{ 2, 2 };
    const t3 = [_]u32{ 3, 3 };
    const t4 = [_]u32{ 4, 4 };
    const file_bytes = @sizeOf(DiskHeader) + t1.len * @sizeOf(u32) + blob.len;

    // Budget eviction deletes the file of t1, and its index entry goes with it.
    var tier: DiskTier = try .init(gpa, io, dir, file_bytes, fp);
    defer tier.deinit();

    try testPersist(&tier, prefixKey(fp, &t1), &t1, &blob, &.{});
    try testSetMtime(io, dir, prefixKey(fp, &t1), 1_000_000_000);
    try testPersist(&tier, prefixKey(fp, &t2), &t2, &blob, &.{});
    try std.testing.expect(!testDiskFileExists(io, dir, prefixKey(fp, &t1)));
    try std.testing.expectEqual(@as(usize, 1), tier.indexLen());
    try testIndexHoldsFiles(&tier);

    // Fill the index to its bound with entries that no file backs.
    const bound = limits.serve_prefix_disk_index_max;
    while (tier.indexLen() < bound) {
        const fake = try gpa.alloc(u32, 1);
        fake[0] = @intCast(tier.indexLen());
        tier.index.append(gpa, .{ .key = tier.indexLen(), .tokens = fake }) catch |err| {
            gpa.free(fake);
            return err;
        };
    }

    // A new key at the bound evicts the oldest own file and its entry, then lands indexed.
    tier.budget = 1 << 20;
    try testPersist(&tier, prefixKey(fp, &t3), &t3, &blob, &.{});
    try std.testing.expect(!testDiskFileExists(io, dir, prefixKey(fp, &t2)));
    try std.testing.expectEqual(bound, tier.indexLen());
    try testIndexHoldsFiles(&tier);

    // With no own file left to evict, a new key is refused and its file is never written.
    var pathbuf: [256]u8 = undefined;
    try Io.Dir.cwd().deleteFile(io, try testDiskPath(&pathbuf, dir, prefixKey(fp, &t3)));
    for (0..2) |_| {
        const result = try tier.persist(prefixKey(fp, &t4), &t4, &blob, &.{});
        try std.testing.expectEqual(.index_full, result);
    }
    try std.testing.expect(!testDiskFileExists(io, dir, prefixKey(fp, &t4)));
    try std.testing.expectEqual(@as(u64, 2), tier.index_refused);
    try std.testing.expectEqual(bound, tier.indexLen());
    try testIndexHoldsFiles(&tier);
}

test "DiskTier: a stale index entry drops and a shorter entry loads" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dirbuf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dirbuf, ".zig-cache/tmp/{s}/pc", .{&tmp.sub_path});
    const fp: u64 = 0xF00D;
    const seq = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const blob = [_]u8{7} ** 64;

    var tier: DiskTier = try .init(gpa, io, dir, 1 << 20, fp);
    defer tier.deinit();

    try testPersist(&tier, prefixKey(fp, seq[0..2]), seq[0..2], &blob, &.{});
    try testPersist(&tier, prefixKey(fp, seq[0..4]), seq[0..4], &blob, &.{});
    try std.testing.expectEqual(@as(usize, 2), tier.indexLen());

    // The longer file goes behind the back of the tier, so its index entry is stale.
    var pathbuf: [256]u8 = undefined;
    try Io.Dir.cwd().deleteFile(io, try testDiskPath(&pathbuf, dir, prefixKey(fp, seq[0..4])));

    const hit = tier.loadBestPrefix(&seq, 0) orelse return error.TestUnexpectedNull;
    defer testFreeEntry(gpa, hit);

    try std.testing.expectEqual(@as(u32, 2), hit.n);
    try std.testing.expectEqualSlices(u32, seq[0..2], hit.tokens);
    try std.testing.expectEqualSlices(u8, &blob, hit.blob);
    try std.testing.expectEqual(@as(usize, 1), tier.indexLen());
}

test "DiskTier: keyOfName accepts exactly the names that diskPath writes" {
    var buf: [64]u8 = undefined;
    for ([_]u64{ 0, 1, 0x0123_4567_89AB_CDEF, std.math.maxInt(u64) }) |key| {
        const path = try testDiskPath(&buf, "d", key);
        try std.testing.expectEqual(@as(?u64, key), keyOfName(path["d/".len..]));
    }

    const refused = [_][]const u8{
        "+123456789abcdef.zkv",
        "0123_56789abcdef.zkv",
        "0123456789ABCDEF.zkv",
        "0123456789abcdef.ZKV",
        "0123456789abcde.zkv",
        "0123456789abcdef.zkv.tmp",
        "0123456789abcdefg.zkv",
    };
    for (refused) |name| {
        try std.testing.expectEqual(@as(?u64, null), keyOfName(name));
    }
}

/// One image of the format that users keep: fingerprint 0x0123456789ABCDEF, tokens {1, 2},
/// logits {1.0}, and blob {0xAA, 0xBB, 0xCC}. Each byte comes from the header layout by hand.
const golden_image = [_]u8{
    0x5A, 0x4B, 0x5A, 0x31, 0x01, 0x00, 0x00, 0x00, // magic "ZKV1", version 1
    0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01, // model_fp
    0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, // n_tokens 2, n_logits 1
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // blob_len 3
    0x58, 0xC6, 0xB8, 0x18, 0x52, 0x5B, 0x32, 0xBE, // payload_fnv
    0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, // tokens
    0x00, 0x00, 0x80, 0x3F, 0xAA, 0xBB, 0xCC, // logits, blob
};

test "DiskTier: the writer and the parser keep the golden image byte for byte" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dirbuf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dirbuf, ".zig-cache/tmp/{s}/pc", .{&tmp.sub_path});
    const fp: u64 = 0x0123_4567_89AB_CDEF;
    const tokens = [_]u32{ 1, 2 };
    const logits = [_]f32{1.0};
    const blob = [_]u8{ 0xAA, 0xBB, 0xCC };

    const image = try parseImage(&golden_image, fp);
    try std.testing.expectEqual(@as(u32, 2), image.n_tokens);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&tokens), image.tokens);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&logits), image.logits);
    try std.testing.expectEqualSlices(u8, &blob, image.blob);

    var tier: DiskTier = try .init(gpa, io, dir, 1 << 20, fp);
    defer tier.deinit();

    try testPersist(&tier, prefixKey(fp, &tokens), &tokens, &blob, &logits);
    var pathbuf: [256]u8 = undefined;
    const path = try testDiskPath(&pathbuf, dir, prefixKey(fp, &tokens));
    var filebuf: [2 * golden_image.len]u8 = undefined;
    const written = try Io.Dir.cwd().readFile(io, path, &filebuf);
    try std.testing.expectEqualSlices(u8, &golden_image, written);
}

// The agreement property draws prefixes of 1 to 3 tokens over 3 values: 39 sequences.
const agree_values = 3;
const agree_tokens_max = 3;
const agree_seqs = 3 + 9 + 27;

/// What the last persist wrote for one sequence, while the test knows its file is valid.
const AgreeFile = struct { blob_len: u8, n_logits: u8 };

const agree_blob = [_]u8{0x5A} ** 64;
const agree_logits = [_]f32{0.5} ** 4;

/// The state of one agreement case: the tier, what the test knows of each file, and the keys
/// that a step touched from outside the tier.
const Agree = struct {
    r: std.Random,
    tier: *DiskTier,
    files: [agree_seqs]?AgreeFile = @splat(null),
    outside: [agree_seqs]bool = @splat(false),
    keys: [agree_seqs]u64 = undefined,
};

/// Test helper: the tokens of sequence `id`, a base-3 count with the length in front.
fn agreeTokens(id: usize, buf: *[agree_tokens_max]u32) []u32 {
    var rest = id;
    var n: usize = 1;
    var span: usize = agree_values;
    while (rest >= span) {
        rest -= span;
        n += 1;
        span *= agree_values;
    }

    for (buf[0..n]) |*t| {
        t.* = @intCast(rest % agree_values);
        rest /= agree_values;
    }

    return buf[0..n];
}

fn agreePersist(a: *Agree, id: usize, tokens: []const u32) !void {
    const f: AgreeFile = .{
        .blob_len = a.r.uintAtMost(u8, agree_blob.len),
        .n_logits = a.r.uintAtMost(u8, agree_logits.len),
    };
    const blob = agree_blob[0..f.blob_len];
    try testPersist(a.tier, a.keys[id], tokens, blob, agree_logits[0..f.n_logits]);
    a.files[id] = f;
    const scan = a.tier.scanOwnNamespace(a.tier.io) orelse return error.TestUnexpectedNull;
    try std.testing.expect(scan.total <= a.tier.budget);
}

/// Delete the file of `id`, or overwrite its header with zeros, behind the back of the tier.
fn agreeOutside(a: *Agree, id: usize, zero_header: bool) !void {
    const io = a.tier.io;
    var pathbuf: [256]u8 = undefined;
    const path = try testDiskPath(&pathbuf, a.tier.dir, a.keys[id]);
    if (zero_header) {
        const zeros = [_]u8{0} ** @sizeOf(DiskHeader);
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = &zeros });
    } else {
        Io.Dir.cwd().deleteFile(io, path) catch {};
    }

    a.files[id] = null;
    a.outside[id] = true;
}

fn agreeLoad(a: *Agree, id: usize, tokens: []const u32) !void {
    const got = try a.tier.load(a.keys[id], tokens);
    const e = got orelse {
        // Only an eviction removes a file that the test believes valid.
        try std.testing.expect(!testDiskFileExists(a.tier.io, a.tier.dir, a.keys[id]));
        a.files[id] = null;
        return;
    };
    defer testFreeEntry(a.tier.gpa, e);

    const f = a.files[id] orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualSlices(u32, tokens, e.tokens);
    try std.testing.expectEqualSlices(u8, agree_blob[0..f.blob_len], e.blob);
    try std.testing.expectEqualSlices(f32, agree_logits[0..f.n_logits], e.last_logits);
}

/// A fresh boot scan indexes exactly the own files.
fn agreeBoot(a: *Agree) !void {
    var fresh: DiskTier = try .init(a.tier.gpa, a.tier.io, a.tier.dir, a.tier.budget, 0xF00D);
    defer fresh.deinit();

    fresh.loadIndex();
    var buf: [64]u64 = undefined;
    try std.testing.expectEqual((try testOwnKeys(&fresh, &buf)).len, fresh.indexLen());
    try testIndexHoldsFiles(&fresh);
}

/// After each step: the index holds every own file, and each index key names an own file or a
/// key that a step touched from outside.
fn agreeCheck(a: *const Agree) !void {
    try std.testing.expect(a.tier.indexLen() <= limits.serve_prefix_disk_index_max);
    try testIndexHoldsFiles(a.tier);

    var buf: [64]u64 = undefined;
    const own = try testOwnKeys(a.tier, &buf);
    for (a.tier.index.items) |*ie| {
        var known = std.mem.indexOfScalar(u64, own, ie.key) != null;
        for (a.keys, a.outside) |key, touched| {
            known = known or (touched and key == ie.key);
        }
        try std.testing.expect(known);
    }
}

/// Over random persists, outside deletes, outside zero headers, loads, and boot scans, a load
/// returns what the last persist wrote, and the index and the own files agree.
fn checkIndexAgrees(_: void, seed: u64) anyerror!void {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dirbuf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dirbuf, ".zig-cache/tmp/{s}/pc", .{&tmp.sub_path});
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    // The largest file is 40 + 12 + 16 + 64 bytes, so every file fits the budget alone.
    var tier: DiskTier = try .init(gpa, io, dir, 132 + r.uintAtMost(usize, 400), 0xF00D);
    defer tier.deinit();

    var a: Agree = .{ .r = r, .tier = &tier };
    for (&a.keys, 0..) |*key, id| {
        var buf: [agree_tokens_max]u32 = undefined;
        key.* = prefixKey(tier.model_fp, agreeTokens(id, &buf));
    }

    for (0..1 + r.uintAtMost(usize, 15)) |_| {
        const id = r.uintLessThan(usize, agree_seqs);
        var buf: [agree_tokens_max]u32 = undefined;
        const tokens = agreeTokens(id, &buf);
        switch (r.uintLessThan(u8, 5)) {
            0 => try agreePersist(&a, id, tokens),
            1 => try agreeOutside(&a, id, false),
            2 => try agreeOutside(&a, id, true),
            3 => try agreeLoad(&a, id, tokens),
            else => try agreeBoot(&a),
        }

        try agreeCheck(&a);
    }
}

test "DiskTier: property: the index and the directory agree" {
    try prop.forAll(
        .{ .site = 0xD15C_0001, .cases = 40 },
        {},
        u64,
        prop.genSeed(void),
        checkIndexAgrees,
    );
}
