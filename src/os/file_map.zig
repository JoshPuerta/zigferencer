//! What a read-only map of a file needs on each OS, beside the map that the standard library
//! makes: the populate flag, the test for a heap copy, the prefault calls, and the refusal text.
//!
//! Platforms. On Linux the populate flag prefaults, the heap-copy test is false, and the
//! prefault call does nothing. On Windows the populate flag commits the section, a heap copy in
//! place of a map is a refusal, and the prefault is one `PrefetchVirtualMemory` call. Another OS
//! behaves as Linux.
//!
//! Range prefault. `prefaultRanges` asks the OS to read the pages of a list of byte ranges before
//! the first touch, so the reads of scattered cold pages wait together and not one after another.
//! On Linux it is one `madvise(MADV_WILLNEED)` call a range, which starts the reads and does not
//! wait for them. On Windows it is one `PrefetchVirtualMemory` call for the whole list. Both are
//! hints: a refusal costs only speed. Another OS does nothing.

const std = @import("std");
const builtin = @import("builtin");
const kernel32 = @import("windows_kernel32_declarations.zig");
const File = std.Io.File;

const log = std.log.scoped(.gguf);
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The text of the refusal for a heap copy. A caller logs it after the file name.
pub const not_mapped_message = "Windows cannot memory-map the file. A network share is the " ++
    "usual cause. Copy the file to a local disk.";

// -- types ------------------------------------------------------------------

/// A page-aligned byte range of a map. Its layout is the layout of `WIN32_MEMORY_RANGE_ENTRY`,
/// so a list of ranges goes to Windows with no copy.
pub const Range = extern struct {
    start: [*]const u8,
    len: usize,
};

comptime {
    const Entry = kernel32.WIN32_MEMORY_RANGE_ENTRY;
    assert(@sizeOf(Range) == @sizeOf(Entry));
    assert(@offsetOf(Range, "start") == @offsetOf(Entry, "VirtualAddress"));
    assert(@offsetOf(Range, "len") == @offsetOf(Entry, "NumberOfBytes"));
}

/// The OS refused a range prefault. `RangeNotMapped`: a range holds an address outside every map.
pub const PrefaultError = error{ RangeNotMapped, PrefaultRefused };

// -- api --------------------------------------------------------------------

/// The `populate` option of the map, for a caller that asks for a prefault or not.
pub fn populate(prefault_wanted: bool) bool {
    return switch (builtin.os.tag) {
        // The flag means commit, the default attribute of a file map, and an empty attribute set
        // can fail.
        .windows => true,
        else => prefault_wanted,
    };
}

/// True when std gave a heap copy of the file in place of a map. The RAM plan does not count that
/// memory, so the caller refuses it.
pub fn isHeapCopy(mm: File.MemoryMap) bool {
    return switch (builtin.os.tag) {
        .windows => mm.section == null,
        else => false,
    };
}

/// Read the whole map into memory before the first touch, where the populate flag does not.
pub const prefault = switch (builtin.os.tag) {
    .windows => prefaultWindows,
    else => prefaultNone,
};

/// The pages that hold `bytes`: from the start of the first page to the end of the last page.
/// Each page of the result holds a byte of `bytes`, so the result stays inside the map of
/// `bytes`, also when the map ends inside its last page.
pub fn pageRange(bytes: []const u8, page_size: usize) Range {
    assert(bytes.len >= 1);
    assert(std.math.isPowerOfTwo(page_size));

    const first = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), page_size);
    const end = std.mem.alignForward(usize, @intFromPtr(bytes.ptr) + bytes.len, page_size);
    const range: Range = .{ .start = @ptrFromInt(first), .len = end - first };
    assert(range.len >= bytes.len);
    assert(range.len - bytes.len < 2 * page_size);
    return range;
}

/// Ask the OS to read the pages of `ranges` into memory before the first touch. Each range starts
/// and ends at a page boundary of `page_size`. The OS reads every range that it accepts, also
/// after it refuses another one.
pub fn prefaultRanges(ranges: []const Range, page_size: usize) PrefaultError!void {
    for (ranges) |r| {
        assert(r.len >= page_size);
        assert(@intFromPtr(r.start) % page_size == 0);
        assert(r.len % page_size == 0);
    }

    if (ranges.len == 0) return;
    return switch (builtin.os.tag) {
        .windows => prefaultRangesWindows(ranges),
        .linux => prefaultRangesLinux(ranges),
        else => {},
    };
}

// -- helpers ----------------------------------------------------------------

/// One call for each range, because `madvise` takes one range. A refusal of one range does not
/// stop the next ones.
fn prefaultRangesLinux(ranges: []const Range) PrefaultError!void {
    const linux = std.os.linux;
    var result: PrefaultError!void = {};
    for (ranges) |r| {
        // The std wrapper takes an `EBADF` as unreachable, but `EBADF` is the answer of a kernel
        // with no swap for a range of anonymous memory. So the call goes to the kernel directly.
        const rc = linux.madvise(@constCast(r.start), r.len, linux.MADV.WILLNEED);
        const err: PrefaultError = switch (linux.errno(rc)) {
            .SUCCESS => continue,
            .NOMEM, .BADF => error.RangeNotMapped,
            else => error.PrefaultRefused,
        };
        if (result) |_| {
            result = err;
        } else |_| {}
    }

    return result;
}

fn prefaultRangesWindows(ranges: []const Range) PrefaultError!void {
    const windows = std.os.windows;
    const entries: [*]const kernel32.WIN32_MEMORY_RANGE_ENTRY = @ptrCast(ranges.ptr);
    const ok = kernel32.PrefetchVirtualMemory(windows.current_process, ranges.len, entries, 0);
    if (!ok.toBool()) return error.PrefaultRefused;
}

/// Ask Windows to read the whole map into the file cache. A failure costs only speed, because
/// the pages then fault in on first touch.
fn prefaultWindows(path: []const u8, memory: []const u8) void {
    if (memory.len == 0) return;

    const windows = std.os.windows;
    const ranges = [_]kernel32.WIN32_MEMORY_RANGE_ENTRY{
        .{ .VirtualAddress = memory.ptr, .NumberOfBytes = memory.len },
    };
    const ok = kernel32.PrefetchVirtualMemory(windows.current_process, ranges.len, &ranges, 0);
    if (!ok.toBool()) {
        log.warn("{s}: the prefetch of the map failed ({t}), so pages fault in on first touch", .{
            std.Io.Dir.path.basename(path), windows.GetLastError(),
        });
    }
}

fn prefaultNone(path: []const u8, memory: []const u8) void {
    _ = path;
    _ = memory;
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

test "pageRange covers the bytes with whole pages, and with no page outside them" {
    const page = 4096;
    var buf: [4 * page]u8 align(page) = undefined;
    const base = @intFromPtr(&buf);
    const cases = [_]struct { at: usize, len: usize, first: usize, pages: usize }{
        .{ .at = 0, .len = 1, .first = 0, .pages = 1 },
        .{ .at = page - 1, .len = 2, .first = 0, .pages = 2 },
        .{ .at = page, .len = page, .first = page, .pages = 1 },
        .{ .at = page + 100, .len = 2 * page, .first = page, .pages = 3 },
        .{ .at = 4 * page - 72, .len = 72, .first = 3 * page, .pages = 1 },
    };
    for (cases) |c| {
        const r = pageRange(buf[c.at..][0..c.len], page);
        try testing.expectEqual(base + c.first, @intFromPtr(r.start));
        try testing.expectEqual(c.pages * page, r.len);
    }
}

test "a range prefault of a map whose last entry ends at the map end reads the file bytes" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // 200 entries of 72 bytes end inside the fourth page, so the last range rounds past the end.
    const entry_bytes = 72;
    var content: [200 * entry_bytes]u8 = undefined;
    for (&content, 0..) |*byte, i| {
        byte.* = @truncate(i *% 13 +% 5);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "table.bin", .data = &content });

    const file = try tmp.dir.openFile(io, "table.bin", .{ .mode = .read_only });
    defer file.close(io);
    var mm = try File.MemoryMap.create(io, file, .{
        .len = content.len,
        .protection = .{ .read = true, .write = false },
        .populate = false,
    });
    defer mm.destroy(io);

    const page = std.heap.pageSize();
    const picks = [_]usize{ 199, 0, 57, 199 };
    var ranges: [picks.len]Range = undefined;
    for (picks, &ranges) |entry, *r| {
        r.* = pageRange(mm.memory[entry * entry_bytes ..][0..entry_bytes], page);
    }

    try prefaultRanges(&ranges, page);
    try testing.expectEqualSlices(u8, &content, mm.memory);
}

test "a range outside every map is a refusal of the prefault, in each place of the list" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;

    const page = std.heap.pageSize();
    var buf: [2 * 4096]u8 align(4096) = @splat(7);
    // No process maps the first pages of the address space.
    const unmapped: Range = .{ .start = @ptrFromInt(page), .len = page };
    const mapped = pageRange(buf[0..1], page);

    try testing.expectError(error.RangeNotMapped, prefaultRanges(&.{ unmapped, mapped }, page));
    try testing.expectError(error.RangeNotMapped, prefaultRanges(&.{ mapped, unmapped }, page));
    try testing.expectEqual(7, buf[0]);
}
