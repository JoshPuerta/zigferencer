//! A promised surface: the table of the declarations that an extender must or can provide, the
//! build-time check of an implementation against the table, and the text of the table that
//! `docs/extending.md` holds. `tests/tidy_test.zig` compares that text with the page.
//!
//! Comptime. The check and the text run at build time. An implementation that drifts from its
//! table stops the build with a message that names the declaration and the type to write.
//!
//! Type text. `typeText` writes a type from its `@typeInfo`, not from `@typeName`. A named type
//! shows its name without the module path, so the text does not change when a file moves or when
//! the test root differs. An anonymous type has a compiler number in its name, so the text refuses
//! it. A parameter that depends on a comptime parameter shows as `anytype`, as in `@typeName`.

const std = @import("std");

// -- constants --------------------------------------------------------------

/// The width of a line of `docs/extending.md`, as the tidy test states it for source.
const line_columns_max = 100;

// -- types ------------------------------------------------------------------

/// A required entry must be in every implementation. An implementation can omit an optional
/// entry, but an entry that it declares must have the type of the table.
pub const Presence = enum { required, optional };

/// One declaration of a surface: the name and the exact type that the readers expect.
pub const Entry = struct {
    name: []const u8,
    Type: type,
    presence: Presence = .required,
};

/// How a function type writes its parameters: all on one line, or one line for each.
const Layout = enum { inline_params, wrapped };

// -- api --------------------------------------------------------------------

/// Stop the build when `Impl` lacks a required entry of `entries`, or when it declares an entry
/// with a type that differs from the table. `label` names the surface in the message.
pub fn check(
    comptime label: []const u8,
    comptime Impl: type,
    comptime entries: []const Entry,
) void {
    const where = label ++ " " ++ @typeName(Impl);
    inline for (entries) |entry| {
        const want = typeText(entry.Type);
        if (!@hasDecl(Impl, entry.name)) {
            if (entry.presence == .required) {
                @compileError(where ++ " lacks '" ++ entry.name ++ "'. Declare 'pub const " ++
                    entry.name ++ "' or 'pub fn " ++ entry.name ++ "' with the type " ++ want ++
                    ". docs/extending.md lists the surface.");
            }
            continue;
        }

        const Have = @TypeOf(@field(Impl, entry.name));
        if (Have != entry.Type) {
            @compileError(where ++ ": '" ++ entry.name ++ "' has the type " ++ @typeName(Have) ++
                ". The surface states " ++ want ++ ". Change the declaration, or change the " ++
                "table and docs/extending.md in the same change set.");
        }
    }
}

/// The lines `name: type` of the entries of one presence, in table order. A function type that
/// does not fit in `line_columns_max` takes one line per parameter, as `zig fmt` writes it. The
/// text ends with a newline, so it equals the body of a fenced block of the page.
pub fn text(comptime entries: []const Entry, comptime presence: Presence) []const u8 {
    comptime {
        @setEvalBranchQuota(200_000);
        var out: []const u8 = "";
        for (entries) |entry| {
            if (entry.presence != presence) continue;

            const line = entry.name ++ ": " ++ typeText(entry.Type);
            const info = @typeInfo(entry.Type);
            if (line.len > line_columns_max and info == .@"fn") {
                out = out ++ entry.name ++ ": " ++ fnText(info.@"fn", .wrapped) ++ "\n";
            } else {
                out = out ++ line ++ "\n";
            }
        }
        return out;
    }
}

/// The body of the fenced block of `page` that opens with the line "```text <marker>". Null when
/// the page holds no such block, or when the block has no closing fence.
pub fn pageBlock(page: []const u8, marker: []const u8) ?[]const u8 {
    const open = "```text ";
    var body_start: ?usize = null;
    var at: usize = 0;
    while (at < page.len) {
        const end = std.mem.findScalarPos(u8, page, at, '\n') orelse page.len;
        const line = page[at..end];
        const opens = std.mem.startsWith(u8, line, open) and
            std.mem.eql(u8, line[open.len..], marker);
        if (body_start) |start| {
            if (std.mem.eql(u8, line, "```")) return page[start..at];
        } else if (opens) {
            body_start = end + 1;
        }
        at = end + 1;
    }
    return null;
}

/// The text of the type `T` for a surface line. A function shows its parameter types, an
/// error set its sorted names, and a named type its name without the module path.
pub fn typeText(comptime T: type) []const u8 {
    comptime {
        @setEvalBranchQuota(200_000);
        return switch (@typeInfo(T)) {
            .@"fn" => |info| fnText(info, .inline_params),
            .pointer => |info| pointerText(info),
            .optional => |info| "?" ++ typeText(info.child),
            .array => |info| std.fmt.comptimePrint("[{d}]", .{info.len}) ++ typeText(info.child),
            .vector => |info| std.fmt.comptimePrint("@Vector({d}, {s})", .{
                info.len,
                typeText(info.child),
            }),
            .error_union => |info| typeText(info.error_set) ++ "!" ++ typeText(info.payload),
            .error_set => |info| errorSetText(info),
            .@"struct", .@"enum", .@"union", .@"opaque" => namedText(T),
            else => @typeName(T),
        };
    }
}

// -- helpers ----------------------------------------------------------------

fn fnText(comptime info: std.builtin.Type.Fn, comptime layout: Layout) []const u8 {
    const open, const sep, const close = switch (layout) {
        .inline_params => .{ "fn (", ", ", ") " },
        .wrapped => .{ "fn (\n    ", ",\n    ", ",\n) " },
    };

    var out: []const u8 = open;
    for (info.params, 0..) |param, i| {
        if (i > 0) {
            out = out ++ sep;
        }
        if (param.is_noalias) {
            out = out ++ "noalias ";
        }
        out = out ++ paramText(param.type);
    }
    if (info.is_var_args) {
        out = out ++ sep ++ "...";
    }
    out = out ++ close;
    if (info.calling_convention != .auto) {
        out = out ++ "callconv(." ++ @tagName(info.calling_convention) ++ ") ";
    }
    return out ++ if (info.return_type) |Ret| typeText(Ret) else "anytype";
}

/// A `type` parameter is always comptime. A parameter with no type depends on a comptime
/// parameter, and `@typeInfo` states no type for it.
fn paramText(comptime Param: ?type) []const u8 {
    const T = Param orelse return "anytype";
    if (T == type) return "comptime type";
    return typeText(T);
}

fn pointerText(comptime info: std.builtin.Type.Pointer) []const u8 {
    var out: []const u8 = switch (info.size) {
        .one => "*",
        .many => "[*",
        .slice => "[",
        .c => "[*c",
    };
    if (info.size != .one) {
        if (info.sentinel()) |end| {
            out = out ++ std.fmt.comptimePrint(":{any}", .{end});
        }
        out = out ++ "]";
    }
    if (info.alignment) |bytes| {
        out = out ++ std.fmt.comptimePrint("align({d}) ", .{bytes});
    }
    if (info.is_allowzero) {
        out = out ++ "allowzero ";
    }
    if (info.is_const) {
        out = out ++ "const ";
    }
    if (info.is_volatile) {
        out = out ++ "volatile ";
    }
    return out ++ typeText(info.child);
}

fn errorSetText(comptime info: std.builtin.Type.ErrorSet) []const u8 {
    const errors = info orelse return "anyerror";
    var names: [errors.len][]const u8 = undefined;
    for (errors, &names) |err, *name| {
        name.* = err.name;
    }
    std.sort.insertion([]const u8, &names, {}, lessThan);

    var out: []const u8 = "error{";
    for (names, 0..) |name, i| {
        if (i > 0) {
            out = out ++ ",";
        }
        out = out ++ name;
    }
    return out ++ "}";
}

/// The name of a container type with each module path removed: `core.tensor.Tensor` gives
/// `Tensor`, and `gdn.Kernels(gdn_simd.LaneMath)` gives `Kernels(LaneMath)`.
fn namedText(comptime T: type) []const u8 {
    const full = @typeName(T);
    for ([_][]const u8{ "__struct_", "__enum_", "__union_", "__opaque_" }) |anon| {
        if (std.mem.find(u8, full, anon) != null) {
            @compileError("surface: the type " ++ full ++ " is anonymous, so its text changes " ++
                "from build to build. Give it a name with a 'pub const' declaration.");
        }
    }

    // The path before the name can hold the name of a test, with spaces, so the head drops it
    // whole. The arguments of a type function hold plain paths.
    const args_at = std.mem.findScalar(u8, full, '(') orelse full.len;
    const head = full[0..args_at];
    const name_at = if (std.mem.findScalarLast(u8, head, '.')) |dot| dot + 1 else 0;
    return head[name_at..] ++ argumentsText(full[args_at..]);
}

/// `args` with each module path removed. A run of digits before a dot is a number, not a path.
fn argumentsText(comptime args: []const u8) []const u8 {
    var out: []const u8 = "";
    var segment_start: usize = 0;
    for (args, 0..) |char, i| {
        const in_name = std.ascii.isAlphanumeric(char) or char == '_';
        if (char == '.' and segment_start < i and !std.ascii.isDigit(args[segment_start])) {
            out = out[0 .. out.len - (i - segment_start)];
        } else {
            out = out ++ [_]u8{char};
        }
        if (!in_name) {
            segment_start = i + 1;
        }
    }
    return out;
}

fn lessThan(_: void, lhs: []const u8, rhs: []const u8) bool {
    return std.mem.lessThan(u8, lhs, rhs);
}

// -- tests ------------------------------------------------------------------

const testing = std.testing;

test "typeText writes a function type without module paths" {
    const Named = struct {
        pub const Shape = struct { n: u32 };
        pub const Error = error{ Short, Empty };
    };

    try testing.expectEqualStrings(
        "fn ([]const f32, Shape, []f32, usize) void",
        comptime typeText(fn ([]const f32, Named.Shape, []f32, usize) void),
    );
    try testing.expectEqualStrings(
        "fn (comptime type, *const [4]u8, ?[*:0]u8) error{Empty,Short}!u32",
        comptime typeText(fn (comptime type, *const [4]u8, ?[*:0]u8) Named.Error!u32),
    );
    try testing.expectEqualStrings("[]align(32) const u8", comptime typeText([]align(32) const u8));

    const Long = fn ([]const f32, []const f32, []const f32, usize, usize, usize, usize, []f32) void;
    const long = [_]Entry{.{ .name = "attentionOverManyHeadsAndParts", .Type = Long }};
    try testing.expectEqualStrings(
        \\attentionOverManyHeadsAndParts: fn (
        \\    []const f32,
        \\    []const f32,
        \\    []const f32,
        \\    usize,
        \\    usize,
        \\    usize,
        \\    usize,
        \\    []f32,
        \\) void
        \\
    , comptime text(&long, .required));
}

test "a second surface: check, text, and the page block agree" {
    // A tiny surface with one required and one optional entry, and a page that lists it.
    const entries = [_]Entry{
        .{ .name = "width", .Type = u32 },
        .{ .name = "scale", .Type = fn ([]f32, f32) void },
        .{ .name = "trace", .Type = fn () void, .presence = .optional },
    };
    const Impl = struct {
        pub const width: u32 = 8;
        pub fn scale(x: []f32, by: f32) void {
            for (x) |*v| {
                v.* *= by;
            }
        }
    };
    comptime check("test surface", Impl, &entries);

    const page =
        \\# Page
        \\
        \\```text demo-required
        \\width: u32
        \\scale: fn ([]f32, f32) void
        \\```
        \\
        \\```text demo-optional
        \\trace: fn () void
        \\```
        \\
    ;
    try testing.expectEqualStrings(
        comptime text(&entries, .required),
        pageBlock(page, "demo-required").?,
    );
    try testing.expectEqualStrings(
        comptime text(&entries, .optional),
        pageBlock(page, "demo-optional").?,
    );
    try testing.expectEqual(null, pageBlock(page, "demo-absent"));
    try testing.expectEqual(null, pageBlock("```text open\nwidth: u32\n", "open"));
}
