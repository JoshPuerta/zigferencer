//! The local array reads of a SPIR-V blob. A driver that keeps a loop can put a local array with
//! a run-time index in scratch memory. The native AMD compiler did that to the Q2_0 span blobs,
//! and their dispatches ran slower than on a translation-layer driver. This file finds such reads.
//!
//! A read is a load through an access chain into a Function variable with an index that is not a
//! constant. The one read that a span blob keeps is the store of `partial` to the lines of pass 2:
//! that load feeds a Workgroup store and nothing else. Every other read is open.

const std = @import("std");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

const spirv_magic: u32 = 0x07230203;
const header_words = 5;

const op_source: u32 = 3;
const op_name: u32 = 5;
const op_member_name: u32 = 6;
const op_string: u32 = 7;
const op_line: u32 = 8;
const op_extension: u32 = 10;
const op_ext_inst_import: u32 = 11;
const op_memory_model: u32 = 14;
const op_entry_point: u32 = 15;
const op_execution_mode: u32 = 16;
const op_capability: u32 = 17;
const op_constant: u32 = 43;
const op_spec_constant: u32 = 50;
const op_variable: u32 = 59;
const op_load: u32 = 61;
const op_store: u32 = 62;
const op_access_chain: u32 = 65;
const op_in_bounds_access_chain: u32 = 66;
const op_decorate: u32 = 71;
const op_member_decorate: u32 = 72;

const storage_workgroup: u32 = 4;
const storage_function: u32 = 7;
const storage_storage_buffer: u32 = 12;

// -- types ------------------------------------------------------------------

/// The run-time indexed reads of local arrays in one blob. `open` counts the reads whose value
/// goes anywhere other than one Workgroup store.
pub const LocalReads = struct { reads: u32, open: u32 };

/// The id sets that the first pass of `localReads` fills.
const Marks = struct {
    constant: *std.DynamicBitSetUnmanaged,
    local: *std.DynamicBitSetUnmanaged,
    shared: *std.DynamicBitSetUnmanaged,
    indexed: *std.DynamicBitSetUnmanaged,
    read: *std.DynamicBitSetUnmanaged,
};

// -- api --------------------------------------------------------------------

/// Count the run-time indexed reads of local arrays in a SPIR-V module.
pub fn localReads(
    gpa: Allocator,
    words: []const u32,
) (Allocator.Error || error{Invalid})!LocalReads {
    if (words.len < header_words) return error.Invalid;
    if (words[0] != spirv_magic) return error.Invalid;

    const bound = words[3];
    // Per id: a constant, a pointer into a Function variable, a pointer into a Workgroup variable,
    // a pointer with a run-time index, a read, and the uses of a read.
    var constant: std.DynamicBitSetUnmanaged = try .initEmpty(gpa, bound);
    defer constant.deinit(gpa);
    var local: std.DynamicBitSetUnmanaged = try .initEmpty(gpa, bound);
    defer local.deinit(gpa);
    var shared: std.DynamicBitSetUnmanaged = try .initEmpty(gpa, bound);
    defer shared.deinit(gpa);
    var indexed: std.DynamicBitSetUnmanaged = try .initEmpty(gpa, bound);
    defer indexed.deinit(gpa);
    var read: std.DynamicBitSetUnmanaged = try .initEmpty(gpa, bound);
    defer read.deinit(gpa);
    const uses = try gpa.alloc(u32, bound);
    defer gpa.free(uses);
    @memset(uses, 0);

    // The first pass finds the reads, and the second counts the uses of each read. SPIR-V defines
    // an id before its use inside a function, so one pass in order finds every pointer.
    var counts: LocalReads = .{ .reads = 0, .open = 0 };
    for (0..2) |pass| {
        var at: usize = header_words;
        // Each step moves past one instruction of at least one word.
        while (at < words.len) {
            const count = words[at] >> 16;
            const opcode = words[at] & 0xffff;
            if (count == 0 or at + count > words.len) return error.Invalid;

            const operands = words[at + 1 .. at + count];
            if (pass == 0) {
                try markIds(opcode, operands, bound, .{
                    .constant = &constant,
                    .local = &local,
                    .shared = &shared,
                    .indexed = &indexed,
                    .read = &read,
                });
            } else if (opcode == op_store and operands.len >= 2 and operands[1] < bound and
                read.isSet(operands[1]) and operands[0] < bound and shared.isSet(operands[0]))
            {
                // The store of a read to the lines of pass 2 is the one use that keeps it closed.
                uses[operands[1]] += 1;
            } else if (!literalOnly(opcode)) {
                for (operands) |word| {
                    if (word < bound and read.isSet(word)) {
                        uses[word] += 2;
                    }
                }
            }

            at += count;
        }
    }

    var ids = read.iterator(.{});
    while (ids.next()) |id| {
        counts.reads += 1;
        // The load itself names its result once, so a closed read has 2 + 1 uses.
        counts.open += @intFromBool(uses[id] != 3);
    }

    assert(counts.open <= counts.reads);
    return counts;
}

/// Check that no blob of `namespace` whose name starts with a prefix of `prefixes` holds an open
/// read. Each prefix must match a blob. Returns the count of the checked blobs.
pub fn checkLocalReads(comptime namespace: type, comptime prefixes: []const []const u8) !usize {
    // The loop walks every declaration of the namespace at compile time.
    @setEvalBranchQuota(200_000);
    const gpa = std.testing.allocator;
    var checked: usize = 0;
    var prefix_hits = [_]usize{0} ** prefixes.len;
    inline for (@typeInfo(namespace).@"struct".decls) |decl| {
        if (comptime !std.mem.endsWith(u8, decl.name, "_spv")) continue;

        const name = decl.name[0 .. decl.name.len - "_spv".len];
        const at = comptime prefixAt(prefixes, name) orelse continue;
        prefix_hits[at] += 1;
        const words = std.mem.bytesAsSlice(u32, &@field(namespace, decl.name));
        const counts = try localReads(gpa, words);
        checked += 1;
        if (counts.open != 0) {
            std.log.err("{s}: {d} of {d} local reads at a run-time index stay open", .{
                name,
                counts.open,
                counts.reads,
            });
            return error.TestExpectedEqual;
        }
    }

    for (prefix_hits) |hits| {
        try std.testing.expect(hits > 0);
    }

    return checked;
}

// -- helpers ----------------------------------------------------------------

fn markIds(opcode: u32, operands: []const u32, bound: u32, marks: Marks) error{Invalid}!void {
    switch (opcode) {
        op_constant, op_spec_constant => {
            if (operands.len < 3 or operands[1] >= bound) return error.Invalid;
            marks.constant.set(operands[1]);
        },
        op_variable => {
            if (operands.len < 3 or operands[1] >= bound) return error.Invalid;
            if (operands[2] == storage_function) {
                marks.local.set(operands[1]);
            }
            if (operands[2] == storage_workgroup) {
                marks.shared.set(operands[1]);
            }
        },
        op_access_chain, op_in_bounds_access_chain => {
            if (operands.len < 3) return error.Invalid;
            for (operands[0..3]) |id| {
                if (id >= bound) return error.Invalid;
            }

            const result = operands[1];
            const base = operands[2];
            if (marks.shared.isSet(base)) {
                marks.shared.set(result);
            }
            if (!marks.local.isSet(base)) return;

            marks.local.set(result);
            if (marks.indexed.isSet(base)) {
                marks.indexed.set(result);
            }
            for (operands[3..]) |index| {
                if (index >= bound) return error.Invalid;
                if (!marks.constant.isSet(index)) {
                    marks.indexed.set(result);
                }
            }
        },
        op_load => {
            if (operands.len < 3) return error.Invalid;
            if (operands[1] >= bound or operands[2] >= bound) return error.Invalid;
            if (marks.local.isSet(operands[2]) and marks.indexed.isSet(operands[2])) {
                marks.read.set(operands[1]);
            }
        },
        else => {},
    }
}

/// The instructions whose operands hold names, strings, or literal values. A literal that equals
/// a read id counts as a use, so the scan skips them.
fn literalOnly(opcode: u32) bool {
    return switch (opcode) {
        op_source, op_name, op_member_name, op_string, op_line, op_extension => true,
        op_ext_inst_import, op_memory_model, op_entry_point, op_execution_mode => true,
        op_capability, op_constant, op_spec_constant, op_decorate, op_member_decorate => true,
        else => false,
    };
}

fn prefixAt(comptime prefixes: []const []const u8, comptime name: []const u8) ?usize {
    for (prefixes, 0..) |prefix, at| {
        if (std.mem.startsWith(u8, name, prefix)) return at;
    }

    return null;
}

// -- tests ------------------------------------------------------------------

test "localReads closes a read that feeds a Workgroup store, and opens every other read" {
    const gpa = std.testing.allocator;
    // Ids: 1 the pointer type, 2 a Function array, 3 a Workgroup array, 4 a constant index, 5 a
    // run-time index, 6 to 8 access chains, 9 and 10 loads, 11 a float add.
    const head = [_]u32{ spirv_magic, 0x00010500, 0, 12, 0 } ++
        [_]u32{ 4 << 16 | op_constant, 1, 4, 0 } ++
        [_]u32{ 4 << 16 | op_variable, 1, 2, storage_function } ++
        [_]u32{ 4 << 16 | op_variable, 1, 3, storage_workgroup } ++
        [_]u32{ 5 << 16 | op_access_chain, 1, 6, 2, 5 } ++
        [_]u32{ 5 << 16 | op_access_chain, 1, 7, 3, 5 } ++
        [_]u32{ 5 << 16 | op_access_chain, 1, 8, 2, 4 } ++
        [_]u32{ 4 << 16 | op_load, 1, 9, 6 } ++
        [_]u32{ 4 << 16 | op_load, 1, 10, 8 };
    const closed = head ++ [_]u32{ 3 << 16 | op_store, 7, 9 };
    try std.testing.expectEqual(LocalReads{ .reads = 1, .open = 0 }, try localReads(gpa, &closed));

    // The read feeds a float add: an index into the array stays at run time inside pass 1.
    const open = closed ++ [_]u32{ 5 << 16 | 129, 1, 11, 9, 10 };
    try std.testing.expectEqual(LocalReads{ .reads = 1, .open = 1 }, try localReads(gpa, &open));

    // A store of the read back to the Function array is a use other than the lines of pass 2.
    const back = head ++ [_]u32{ 3 << 16 | op_store, 6, 9 };
    try std.testing.expectEqual(LocalReads{ .reads = 1, .open = 1 }, try localReads(gpa, &back));

    // Ids: 2 a Function array, 3 a StorageBuffer array, 5 a run-time index, 6 and 7 access chains,
    // 8 and 9 loads, 10 a float add. A buffer read at a run-time index is not a local read.
    const in_bounds = [_]u32{ spirv_magic, 0x00010500, 0, 11, 0 } ++
        [_]u32{ 4 << 16 | op_variable, 1, 2, storage_function } ++
        [_]u32{ 4 << 16 | op_variable, 1, 3, storage_storage_buffer } ++
        [_]u32{ 5 << 16 | op_in_bounds_access_chain, 1, 6, 2, 5 } ++
        [_]u32{ 5 << 16 | op_access_chain, 1, 7, 3, 5 } ++
        [_]u32{ 4 << 16 | op_load, 1, 8, 6 } ++
        [_]u32{ 4 << 16 | op_load, 1, 9, 7 } ++
        [_]u32{ 5 << 16 | 129, 1, 10, 8, 9 };
    const in_bounds_reads = try localReads(gpa, &in_bounds);
    try std.testing.expectEqual(LocalReads{ .reads = 1, .open = 1 }, in_bounds_reads);

    try std.testing.expectError(error.Invalid, localReads(gpa, closed[0 .. closed.len - 1]));
    try std.testing.expectError(error.Invalid, localReads(gpa, closed[1..]));
}
