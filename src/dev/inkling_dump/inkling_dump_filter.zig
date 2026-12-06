//! The name filter of `inkling-dump --dump-filter`: a small regular expression that selects
//! checkpoint names. The filter takes a subset of the ECMAScript syntax and the search rule of
//! `std::regex_search`, the filter of the reference dump. So one filter file has the same syntax
//! for both dumps. The names differ: our names end in the visit, and the oracle names end in the
//! cache layer. So a numbered alternative selects other layers once the loop laps. The compare
//! script maps the two kinds of name.
//!
//! Syntax. Literal bytes, `.`, `^`, `$`, groups `( )`, alternation `|`, the quantifiers `*`, `+`,
//! and `?`, classes `[a-z]` and `[^...]`, and the escapes `\d` and `\c` for a literal `c`. Every
//! other construct (`{m,n}`, `(?`, a backreference) is a refusal, so a filter never selects
//! names by a rule that the reference reads in another way. A quantifier must follow an atom
//! other than `^` or `$`, and a second quantifier after it is a refusal. `.` excludes `\n` only,
//! where ECMAScript also excludes `\r`, U+2028, and U+2029. The names hold none of them.
//!
//! Search. A name matches when any substring matches, as `std::regex_search`. A filter anchors
//! with `^...$` to take a whole name.
//!
//! Model. `compile` parses the pattern into a tree, then emits the program of a Thompson
//! automaton. `matches` runs the automaton as a Pike machine: a set of program counters per input
//! byte. So the time is linear in the name length times the program length, with no backtrack.

const std = @import("std");
const assert = std.debug.assert;

// -- constants --------------------------------------------------------------

/// The longest pattern. The filter of the test below has 330 bytes.
pub const pattern_max = 1024;

/// A byte of the pattern adds at most two nodes: `a|` makes a leaf, a concatenation, an empty
/// branch, and an alternation for two bytes. One empty node starts the pattern.
const nodes_max = 2 * pattern_max + 1;

/// A node emits at most two instructions, and the program ends with one `match`.
const insts_max = 2 * nodes_max + 1;

const classes_max = 64;

/// The deepest group nesting. It bounds the recursion of the parser.
const depth_max = 32;

const Index = u16;

comptime {
    assert(insts_max <= std.math.maxInt(Index));
}

// -- types ------------------------------------------------------------------

pub const Error = error{ PatternTooLong, BadPattern, TooComplex };

const Class = std.StaticBitSet(256);

const Node = union(enum) {
    empty,
    byte: u8,
    any,
    class: u8,
    line_start,
    line_end,
    cat: [2]Index,
    alt: [2]Index,
    star: Index,
    plus: Index,
    quest: Index,
};

const Inst = union(enum) {
    byte: u8,
    any,
    class: u8,
    line_start,
    line_end,
    split: [2]Index,
    jump: Index,
    match,
};

/// A compiled filter. It holds no pointer, so a copy is a valid filter.
pub const Filter = struct {
    insts: [insts_max]Inst,
    len: Index,
    classes: [classes_max]Class,
    n_classes: u8,

    // -- api ----------------------------------------------------------------

    /// Compile `pattern` into `out`. The filter is large, so the caller owns its memory.
    pub fn compile(out: *Filter, pattern: []const u8) Error!void {
        if (pattern.len > pattern_max) return error.PatternTooLong;

        var p: Parser = .{ .src = pattern, .filter = out };
        out.len = 0;
        out.n_classes = 0;
        const root = try p.parseAlt(0);
        if (p.pos != pattern.len) return error.BadPattern;

        try p.emit(root);
        try p.push(.match);
        assert(out.len >= 1);
        assert(out.insts[out.len - 1] == .match);
    }

    /// True when a substring of `text` matches.
    pub fn matches(self: *const Filter, text: []const u8) bool {
        assert(self.len >= 1);

        var lists: [2]List = .{ .{}, .{} };
        var cur: usize = 0;
        var i: usize = 0;
        while (i <= text.len) : (i += 1) {
            const now = &lists[cur];
            const next = &lists[cur ^ 1];
            // A new thread at each position gives the search rule.
            if (self.add(now, 0, i, text)) return true;
            if (i == text.len) break;

            next.clear();
            for (now.pcs[0..now.len]) |pc| {
                if (!self.consumes(pc, text[i])) continue;
                if (self.add(next, pc + 1, i + 1, text)) return true;
            }
            now.clear();
            cur ^= 1;
        }

        return false;
    }

    // -- helpers ------------------------------------------------------------

    /// Add the thread at `pc` and every thread that its empty moves reach. True on a match.
    fn add(self: *const Filter, list: *List, pc: Index, i: usize, text: []const u8) bool {
        // An instruction pushes at most two targets, and each instruction runs once per call.
        var stack: [2 * insts_max + 1]Index = undefined;
        var top: usize = 1;
        stack[0] = pc;
        while (top > 0) {
            top -= 1;
            const at = stack[top];
            assert(at < self.len);
            if (list.seen.isSet(at)) continue;

            list.seen.set(at);
            assert(top + 2 <= stack.len);
            switch (self.insts[at]) {
                .match => return true,
                .jump => |to| {
                    stack[top] = to;
                    top += 1;
                },
                .split => |to| {
                    stack[top] = to[1];
                    stack[top + 1] = to[0];
                    top += 2;
                },
                .line_start => if (i == 0) {
                    stack[top] = at + 1;
                    top += 1;
                },
                .line_end => if (i == text.len) {
                    stack[top] = at + 1;
                    top += 1;
                },
                .byte, .any, .class => {
                    list.pcs[list.len] = at;
                    list.len += 1;
                },
            }
        }

        return false;
    }

    fn consumes(self: *const Filter, pc: Index, c: u8) bool {
        return switch (self.insts[pc]) {
            .byte => |b| b == c,
            .any => c != '\n',
            .class => |k| self.classes[k].isSet(c),
            else => unreachable,
        };
    }
};

/// The threads of one input position: the set and the consuming instructions in add order.
const List = struct {
    seen: std.StaticBitSet(insts_max) = .initEmpty(),
    pcs: [insts_max]Index = undefined,
    len: usize = 0,

    fn clear(self: *List) void {
        self.seen = .initEmpty();
        self.len = 0;
    }
};

const Parser = struct {
    src: []const u8,
    pos: usize = 0,
    filter: *Filter,
    nodes: [nodes_max]Node = undefined,
    n_nodes: usize = 0,

    fn peek(self: *const Parser) ?u8 {
        return if (self.pos < self.src.len) self.src[self.pos] else null;
    }

    fn node(self: *Parser, n: Node) Error!Index {
        if (self.n_nodes == nodes_max) return error.TooComplex;
        self.nodes[self.n_nodes] = n;
        self.n_nodes += 1;
        return @intCast(self.n_nodes - 1);
    }

    fn parseAlt(self: *Parser, depth: u32) Error!Index {
        var left = try self.parseCat(depth);
        while (self.peek() == '|') {
            self.pos += 1;
            const right = try self.parseCat(depth);
            left = try self.node(.{ .alt = .{ left, right } });
        }

        return left;
    }

    fn parseCat(self: *Parser, depth: u32) Error!Index {
        var left = try self.node(.empty);
        while (self.peek()) |c| {
            if (c == '|' or c == ')') break;
            const right = try self.parseRepeat(depth);
            left = try self.node(.{ .cat = .{ left, right } });
        }

        return left;
    }

    fn parseRepeat(self: *Parser, depth: u32) Error!Index {
        const atom = try self.parseAtom(depth);
        const c = self.peek() orelse return atom;
        const quantified = switch (c) {
            '*' => Node{ .star = atom },
            '+' => Node{ .plus = atom },
            '?' => Node{ .quest = atom },
            else => return atom,
        };
        // An anchor has nothing to repeat, and a second quantifier is a lazy or a stacked form.
        switch (self.nodes[atom]) {
            .line_start, .line_end => return error.BadPattern,
            else => {},
        }
        self.pos += 1;
        if (self.peek()) |d| {
            if (d == '*' or d == '+' or d == '?') return error.BadPattern;
        }
        return self.node(quantified);
    }

    fn parseAtom(self: *Parser, depth: u32) Error!Index {
        const c = self.peek() orelse return error.BadPattern;
        self.pos += 1;
        switch (c) {
            '(' => {
                if (depth == depth_max) return error.TooComplex;
                if (self.peek() == '?') return error.BadPattern;
                const inner = try self.parseAlt(depth + 1);
                if (self.peek() != ')') return error.BadPattern;
                self.pos += 1;
                return inner;
            },
            '[' => return self.node(.{ .class = try self.parseClass() }),
            '.' => return self.node(.any),
            '^' => return self.node(.line_start),
            '$' => return self.node(.line_end),
            '\\' => {
                const e = self.peek() orelse return error.BadPattern;
                self.pos += 1;
                if (e == 'd') return self.node(.{ .class = try self.digitClass() });
                if (std.ascii.isAlphanumeric(e)) return error.BadPattern;
                return self.node(.{ .byte = e });
            },
            '*', '+', '?', '{', '}', ')', ']' => return error.BadPattern,
            else => return self.node(.{ .byte = c }),
        }
    }

    fn newClass(self: *Parser) Error!u8 {
        const f = self.filter;
        if (f.n_classes == classes_max) return error.TooComplex;
        f.classes[f.n_classes] = .initEmpty();
        f.n_classes += 1;
        return f.n_classes - 1;
    }

    fn digitClass(self: *Parser) Error!u8 {
        const k = try self.newClass();
        self.filter.classes[k].setRangeValue(.{ .start = '0', .end = '9' + 1 }, true);
        return k;
    }

    /// The class after `[`, up to and with the closing `]`.
    fn parseClass(self: *Parser) Error!u8 {
        const k = try self.newClass();
        const set = &self.filter.classes[k];
        const negate = self.peek() == '^';
        if (negate) {
            self.pos += 1;
        }

        var items: usize = 0;
        while (true) {
            const c = self.peek() orelse return error.BadPattern;
            self.pos += 1;
            if (c == ']' and items > 0) break;
            if (c == ']') return error.BadPattern;

            items += 1;
            var lo = c;
            if (c == '\\') {
                lo = try self.classEscape(set) orelse continue;
            }
            const range = self.peek() == '-' and self.pos + 1 < self.src.len and
                self.src[self.pos + 1] != ']';
            if (range) {
                self.pos += 1;
                var hi = self.peek().?;
                self.pos += 1;
                if (hi == '\\') {
                    hi = try self.classEscape(set) orelse return error.BadPattern;
                }
                if (hi < lo) return error.BadPattern;
                set.setRangeValue(.{ .start = lo, .end = @as(usize, hi) + 1 }, true);
            } else {
                set.set(lo);
            }
        }

        if (negate) {
            set.toggleAll();
        }
        return k;
    }

    /// The byte of an escape inside a class, or null after `\d`, which sets the digits itself.
    fn classEscape(self: *Parser, set: *Class) Error!?u8 {
        const e = self.peek() orelse return error.BadPattern;
        self.pos += 1;
        if (e == 'd') {
            set.setRangeValue(.{ .start = '0', .end = '9' + 1 }, true);
            return null;
        }
        if (std.ascii.isAlphanumeric(e)) return error.BadPattern;
        return e;
    }

    fn push(self: *Parser, inst: Inst) Error!void {
        const f = self.filter;
        if (f.len == insts_max) return error.TooComplex;
        f.insts[f.len] = inst;
        f.len += 1;
    }

    fn here(self: *const Parser) Index {
        return self.filter.len;
    }

    /// Emit the program of node `n`. A loop or a choice patches its forward target after the body.
    fn emit(self: *Parser, n: Index) Error!void {
        const f = self.filter;
        switch (self.nodes[n]) {
            .empty => {},
            .byte => |b| try self.push(.{ .byte = b }),
            .any => try self.push(.any),
            .class => |k| try self.push(.{ .class = k }),
            .line_start => try self.push(.line_start),
            .line_end => try self.push(.line_end),
            .cat => |pair| {
                try self.emit(pair[0]);
                try self.emit(pair[1]);
            },
            .alt => |pair| {
                const split = self.here();
                try self.push(.{ .split = .{ split + 1, 0 } });
                try self.emit(pair[0]);
                const jump = self.here();
                try self.push(.{ .jump = 0 });
                f.insts[split].split[1] = self.here();
                try self.emit(pair[1]);
                f.insts[jump] = .{ .jump = self.here() };
            },
            .star => |body| {
                const split = self.here();
                try self.push(.{ .split = .{ split + 1, 0 } });
                try self.emit(body);
                try self.push(.{ .jump = split });
                f.insts[split].split[1] = self.here();
            },
            .plus => |body| {
                const start = self.here();
                try self.emit(body);
                try self.push(.{ .split = .{ start, self.here() + 1 } });
            },
            .quest => |body| {
                const split = self.here();
                try self.push(.{ .split = .{ split + 1, 0 } });
                try self.emit(body);
                f.insts[split].split[1] = self.here();
            },
        }
    }
};

// -- tests ------------------------------------------------------------------

const testing = std.testing;

fn expectMatches(pattern: []const u8, yes: []const []const u8, no: []const []const u8) !void {
    const f = try testing.allocator.create(Filter);
    defer testing.allocator.destroy(f);
    try f.compile(pattern);
    // A failure prints the name that the filter judged wrong.
    for (yes) |name| {
        try testing.expectEqualStrings(name, if (f.matches(name)) name else "<no match>");
    }
    for (no) |name| {
        try testing.expectEqualStrings(name, if (f.matches(name)) "<match>" else name);
    }
}

test "Filter: a reference filter of every checkpoint kind selects by the search rule" {
    const reference =
        "embd|norm|(Qcur|Kcur|Vcur|Rcur|kq_mask_rel_pos|kq_soft_max|kqv_out|attn_out|ffn_inp|" ++
        "ffn_moe_logits|ffn_moe_probs_biased|ffn_moe_topk|ffn_moe_weights_scaled|" ++
        "ffn_moe_gate_up|ffn_moe_situ|ffn_moe_down|ffn_moe_out|ffn_out|l_out)-" ++
        "(0|1|5|6|11|12|17|18|23|24|29|35|36|41|47)|result_norm|result_output|" ++
        "attn_inp_rel_pos(_swa)?";
    // A search takes a name that holds a selected name, so `Qcur-10` holds `Qcur-1`.
    try expectMatches(reference, &.{
        "embd",          "norm",   "Qcur-0",           "l_out-47",             "Qcur-10",
        "result_output", "norm-3", "attn_inp_rel_pos", "attn_inp_rel_pos_swa", "ffn_moe_down-24",
    }, &.{ "Qcur-2", "l_out-4", "ffn_moe_down-3", "Kcur-9", "" });
}

test "Filter: anchors, classes, quantifiers, and escapes" {
    try expectMatches("^l_out-1$", &.{"l_out-1"}, &.{ "l_out-10", "xl_out-1" });
    const no_cur = [_][]const u8{ "qcur-1", "Qcur-", "Qcur-1a" };
    try expectMatches("^[A-Z]cur-\\d+$", &.{ "Qcur-0", "Kcur-47" }, &no_cur);
    try expectMatches("^[^_]+$", &.{ "embd", "Qcur-3" }, &.{ "l_out-1", "" });
    try expectMatches("^a(bc)*d?$", &.{ "a", "abc", "abcbcd", "ad" }, &.{ "ab", "abcdd" });
    try expectMatches("a.c", &.{ "abc", "xa-cx" }, &.{ "ac", "a\nc" });
    try expectMatches("^\\.\\(x\\)$", &.{".(x)"}, &.{"a(x)"});
    try expectMatches("", &.{ "", "anything" }, &.{});
    try expectMatches("^(a|)$", &.{ "a", "" }, &.{"aa"});
    try expectMatches("^(a*)*$", &.{ "", "aaaa" }, &.{"b"});
    const digits = "\\d" ** 65;
    try expectError65(digits);
    try expectMatches("[\\d]", &.{ "x5", "5" }, &.{ "x", "" });
    try expectMatches("^[a-]$", &.{ "a", "-" }, &.{ "b", "" });
}

fn expectError65(pattern: []const u8) !void {
    const f = try testing.allocator.create(Filter);
    defer testing.allocator.destroy(f);
    try testing.expectError(error.TooComplex, f.compile(pattern));
}

test "Filter: a construct outside the syntax is a refusal, not a silent rule" {
    const f = try testing.allocator.create(Filter);
    defer testing.allocator.destroy(f);
    const bad = [_][]const u8{
        "(", "a)", "*a", "[a", "[]", "a{2}", "(?:a)", "\\w", "a\\", "[z-a]", "a+?", "a**", "^*",
    };
    for (bad) |pattern| {
        try testing.expectError(error.BadPattern, f.compile(pattern));
    }

    const long = [_]u8{'a'} ** (pattern_max + 1);
    try testing.expectError(error.PatternTooLong, f.compile(&long));

    const deep = ("(" ** (depth_max + 1)) ++ (")" ** (depth_max + 1));
    try testing.expectError(error.TooComplex, f.compile(deep));
}

test "Filter: the longest pattern of the syntax compiles within the program bound" {
    const f = try testing.allocator.create(Filter);
    defer testing.allocator.destroy(f);
    // Each pair `a|` takes four nodes, so the node count reaches its bound.
    const pattern = "a|" ** (pattern_max / 2);
    try f.compile(pattern);
    try testing.expect(f.matches("b"));
    try testing.expect(f.matches("a"));
    try f.compile("a*" ** (pattern_max / 2));
    try testing.expect(f.matches("b"));
    try testing.expect(f.len <= insts_max);
}
