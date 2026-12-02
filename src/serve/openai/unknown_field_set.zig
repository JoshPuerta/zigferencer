//! The set of unknown request field names that the OpenAI frontend has logged.
//!
//! Bound. The table holds at most `UnknownFields.table_cap` names of at most
//! `UnknownFields.name_cap` bytes each, so a client cannot grow the log or the memory.
//!
//! Threads. Every handler thread shares one table, so a spin lock guards each `note`.

const std = @import("std");

// -- types ------------------------------------------------------------------

/// The set of unknown top-level field names the server has reported. A name
/// longer than `name_cap` bytes compares by its first `name_cap` bytes.
pub const UnknownFields = struct {
    pub const table_cap = 32;
    pub const name_cap = 64;

    pub const Verdict = enum { seen, new, full };

    lock: std.atomic.Mutex = .unlocked,
    count: u32 = 0,
    full_reported: bool = false,
    lens: [table_cap]u8 = undefined,
    names: [table_cap][name_cap]u8 = undefined,

    /// Record `name`. `new` tells the caller to log it once.
    /// `full` is the first name past the table, so the caller logs that the
    /// table is full. `seen` needs no log.
    pub fn note(self: *UnknownFields, name: []const u8) Verdict {
        const key = capped(name);
        while (!self.lock.tryLock()) {
            std.atomic.spinLoopHint();
        }

        defer self.lock.unlock();

        for (self.names[0..self.count], self.lens[0..self.count]) |*have, len| {
            if (std.mem.eql(u8, have[0..len], key)) return .seen;
        }

        if (self.count == table_cap) {
            if (self.full_reported) return .seen;
            self.full_reported = true;
            return .full;
        }

        @memcpy(self.names[self.count][0..key.len], key);
        self.lens[self.count] = @intCast(key.len);
        self.count += 1;
        std.debug.assert(self.count <= table_cap);
        return .new;
    }

    /// The part of `name` that the table compares and the log prints.
    pub fn capped(name: []const u8) []const u8 {
        return name[0..@min(name.len, name_cap)];
    }
};

// -- tests ------------------------------------------------------------------

test "UnknownFields: a full table reports once, then stays quiet" {
    var seen: UnknownFields = .{};
    var buf: [8]u8 = undefined;
    for (0..UnknownFields.table_cap) |i| {
        const name = std.fmt.bufPrint(&buf, "f{d}", .{i}) catch unreachable;
        try std.testing.expectEqual(UnknownFields.Verdict.new, seen.note(name));
    }

    try std.testing.expectEqual(UnknownFields.Verdict.full, seen.note("extra"));
    try std.testing.expectEqual(UnknownFields.Verdict.seen, seen.note("extra2"));
    try std.testing.expectEqual(UnknownFields.Verdict.seen, seen.note("f0"));
}
