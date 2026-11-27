#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Print the import graph of `src/` and `tests/`, and find the cycles of the production graph.

An edge is test when its import line sits inside a `test` block or in the tests section of a file.
The tests section starts at the first top-level `test` or at the `// -- tests` banner. A file of
`tests/` holds test edges only. Every other edge is production. To allow one more cycle between
directories, add it to `ALLOWED_CYCLES`. A file that only tests import counts as test support, and
all its edges are test edges.
"""

import argparse
import contextlib
import io
import posixpath
import re
import sys
import tempfile
import unittest
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCAN_DIRS = ("src", "tests")
ROOT_LABEL = "src"
TESTS_BANNER = "// -- tests"
IMPORT = re.compile(r'@import\("([^"]+)"\)')
TEST_START = re.compile(r'^test(?:\s+"|\s*\{|\s+[A-Za-z_@])')
STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
# The directory cycles that stay on purpose. The tokenizer of core reads the GGUF parser of io.
ALLOWED_CYCLES: tuple[frozenset[str], ...] = (frozenset({"core", "io"}),)


@dataclass(frozen=True, slots=True)
class Edge:
    source: str
    line: int
    target: str
    test: bool


def strip_code(line: str) -> str:
    """Remove the strings and the line comment, so a brace count sees code only."""
    code = STRING.sub('""', line)
    cut = code.find("//")
    return code if cut < 0 else code[:cut]


def import_lines(text: str, whole_file_is_test: bool) -> Iterable[tuple[int, str, bool]]:
    """Yield the line number, the import name, and the test flag of each import."""
    in_section = whole_file_is_test
    depth = 0
    test_depth: int | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        if line.startswith(TESTS_BANNER):
            in_section = True
        if line.lstrip().startswith("\\\\"):
            continue
        code = strip_code(line)
        if test_depth is None and TEST_START.match(code):
            test_depth = depth
            in_section = True
        in_test = in_section or test_depth is not None
        for name in IMPORT.findall(line.split("//")[0]):
            yield number, name, in_test
        depth += code.count("{") - code.count("}")
        if test_depth is not None and depth <= test_depth and "}" in code:
            test_depth = None


def label_of(path: str) -> str:
    """The directory node of a file: the first directory under `src/`, or `tests`."""
    parts = path.split("/")
    if parts[0] == "tests":
        return "tests"
    return parts[1] if len(parts) > 2 else ROOT_LABEL


def scan(root: Path) -> tuple[list[Edge], list[str]]:
    """Return every import edge and the sorted list of files. Externals read as `@name`."""
    files = sorted(
        str(p.relative_to(root))
        for top in SCAN_DIRS
        if (root / top).is_dir()
        for p in (root / top).rglob("*.zig")
    )
    known = set(files)
    edges: list[Edge] = []
    for path in files:
        text = (root / path).read_text(encoding="utf-8")
        for line, name, in_test in import_lines(text, path.startswith("tests/")):
            if name in ("std", "builtin"):
                continue
            if name.endswith(".zig"):
                target = posixpath.normpath(f"{Path(path).parent}/{name}")
                if target not in known:
                    continue
            else:
                target = "@" + name
            edges.append(Edge(path, line, target, in_test))
    return mark_test_support(edges), files


def mark_test_support(edges: list[Edge]) -> list[Edge]:
    """Make every edge of a test-support file a test edge.

    A test-support file has at least one importer, and each of its importers sits in a test.
    The marking repeats until no file changes, so a helper of a helper counts too.
    """
    while True:
        inbound: dict[str, list[Edge]] = {}
        for edge in edges:
            inbound.setdefault(edge.target, []).append(edge)
        support = {t for t, ins in inbound.items() if all(e.test for e in ins)}
        changed = [e for e in edges if e.source in support and not e.test]
        if not changed:
            return edges
        edges = [replace(e, test=True) if e in changed else e for e in edges]


def tarjan(nodes: Iterable[str], succ: Mapping[str, set[str]]) -> list[list[str]]:
    """Strongly connected components of size 2 or more, with a self-loop never counted."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    found: list[list[str]] = []
    counter = 0

    def visit(start: str) -> None:
        nonlocal counter
        work = [(start, iter(sorted(succ.get(start, ()))))]
        index[start] = low[start] = counter
        counter += 1
        stack.append(start)
        on_stack.add(start)
        while work:
            node, children = work[-1]
            advanced = False
            for child in children:
                if child not in index:
                    index[child] = low[child] = counter
                    counter += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(succ.get(child, ())))))
                    advanced = True
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                members = []
                while True:
                    top = stack.pop()
                    on_stack.discard(top)
                    members.append(top)
                    if top == node:
                        break
                if len(members) > 1:
                    found.append(sorted(members))

    for node in sorted(nodes):
        if node not in index:
            visit(node)
    return sorted(found)


def project(edges: Iterable[Edge], key) -> dict[str, set[str]]:
    succ: dict[str, set[str]] = {}
    for edge in edges:
        a, b = key(edge.source), key(edge.target)
        if a != b:
            succ.setdefault(a, set()).add(b)
    return succ


def node_id(name: str) -> str:
    return re.sub(r"\W", "_", name)


def render_dirs(edges: Sequence[Edge]) -> str:
    counts: dict[tuple[str, str, bool], int] = {}
    names: set[str] = set()
    for edge in edges:
        a = label_of(edge.source)
        b = edge.target if edge.target.startswith("@") else label_of(edge.target)
        if a == b:
            continue
        names.update((a, b))
        counts[(a, b, edge.test)] = counts.get((a, b, edge.test), 0) + 1
    out = ["graph LR"]
    out += [f'    {node_id(n)}["{n}"]' for n in sorted(names)]
    for (a, b, test), count in sorted(counts.items()):
        arrow = "-.->" if test else "-->"
        out.append(f"    {node_id(a)} {arrow}|{count}| {node_id(b)}")
    return "\n".join(out)


def render_files(edges: Sequence[Edge], directory: str) -> str:
    prefix = directory.strip("/") + "/"
    chosen = [e for e in edges if e.source.startswith(prefix) and e.source != e.target]
    names = {e.source for e in chosen} | {e.target for e in chosen}
    out = ["graph LR"]
    out += [f'    {node_id(n)}["{n}"]' for n in sorted(names)]
    seen: set[tuple[str, str, bool]] = set()
    for edge in chosen:
        key = (edge.source, edge.target, edge.test)
        if key in seen:
            continue
        seen.add(key)
        arrow = "-.->" if edge.test else "-->"
        out.append(f"    {node_id(edge.source)} {arrow} {node_id(edge.target)}")
    return "\n".join(out)


def render_dot(edges: Sequence[Edge]) -> str:
    out = ["digraph imports {", "    rankdir=LR;"]
    seen: set[tuple[str, str, bool]] = set()
    for edge in edges:
        key = (edge.source, edge.target, edge.test)
        if key in seen or edge.source == edge.target:
            continue
        seen.add(key)
        style = ' [style=dashed]' if edge.test else ""
        out.append(f'    "{edge.source}" -> "{edge.target}"{style};')
    out.append("}")
    return "\n".join(out)


def report_cycles(edges: Sequence[Edge]) -> tuple[str, bool]:
    """Return the text of the cycle report and whether a cycle breaks the rule."""
    prod = [e for e in edges if not e.test and e.target[0] != "@"]
    lines: list[str] = []
    broken = False
    for title, key in (("directory", label_of), ("file", lambda p: p)):
        succ = project(prod, key)
        groups = tarjan(succ.keys() | {t for s in succ.values() for t in s}, succ)
        lines.append(f"{title} cycles: {len(groups)}")
        for group in groups:
            allowed = frozenset(group) in ALLOWED_CYCLES
            if title == "directory" and not allowed:
                broken = True
            note = " (allowed)" if allowed else ""
            lines.append(f"  cycle{note}: {' <-> '.join(group)}")
            members = set(group)
            for edge in prod:
                a, b = key(edge.source), key(edge.target)
                if a != b and a in members and b in members:
                    lines.append(f"    {edge.source}:{edge.line} -> {edge.target}")
    return "\n".join(lines), broken


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="the repository root")
    parser.add_argument("--self-test", action="store_true", help="run the tests of this tool")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("dirs", help="the directory graph as Mermaid")
    files = sub.add_parser("files", help="the file graph of one directory as Mermaid")
    files.add_argument("directory", help="a directory such as src/runtime")
    sub.add_parser("dot", help="the file graph as DOT")
    sub.add_parser("cycles", help="the cycles of the production graph, exit 1 on a bad one")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_parser()
    ns = parser.parse_args(argv)
    if ns.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(SelfTest)
        return 0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1
    if ns.command is None:
        parser.error("name a command: dirs, files, dot, or cycles")
    edges, _ = scan(ns.root)
    if ns.command == "dirs":
        print(render_dirs(edges))
    elif ns.command == "files":
        print(render_files(edges, ns.directory))
    elif ns.command == "dot":
        print(render_dot(edges))
    else:
        text, broken = report_cycles(edges)
        print(text)
        return 1 if broken else 0
    return 0


FIXTURE = {
    "src/a/x.zig": 'const y = @import("../b/y.zig");\n',
    "src/b/y.zig": 'const x = @import("../a/x.zig");\n',
    "src/c/p.zig": 'const q = @import("../d/q.zig");\n',
    "src/d/q.zig": (
        'const std = @import("std");\n'
        '// -- tests ---\n'
        'const p = @import("../c/p.zig");\n'
    ),
    "src/e/m.zig": (
        'const w = @import("../f/w.zig");\n'
        'test "m" {\n'
        '    const s = "}";\n'
        '    _ = @import("../g/z.zig");\n'
        '}\n'
        'const k = @import("../h/k.zig");\n'
    ),
    "src/f/w.zig": "",
    "src/i/helper.zig": 'const j = @import("../a/x.zig");\n',
    "src/i/user.zig": '// -- tests ---\nconst h = @import("helper.zig");\n',
    "src/g/z.zig": "",
    "src/h/k.zig": "",
    "src/j/call.zig": 'const k = @import("../h/k.zig");\n    test_x.f();\n',
}


class SelfTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name, text in FIXTURE.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_tool(self, *args: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["--root", str(self.root), *args])
        return code, out.getvalue()

    def test_production_cycle_found(self) -> None:
        code, out = self.run_tool("cycles")
        self.assertEqual(code, 1)
        self.assertIn("cycle: a <-> b", out)
        self.assertIn("src/a/x.zig:1 -> src/b/y.zig", out)

    def test_test_only_cycle_not_reported(self) -> None:
        _, out = self.run_tool("cycles")
        self.assertNotIn("c <-> d", out)
        self.assertNotIn("src/c/p.zig", out)

    # An import after the first top-level test belongs to the tests section.
    def test_test_block_import_is_test(self) -> None:
        edges, _ = scan(self.root)
        kind = {e.target: e.test for e in edges if e.source == "src/e/m.zig"}
        self.assertEqual(
            kind, {"src/f/w.zig": False, "src/g/z.zig": True, "src/h/k.zig": True})

    # A call that starts with `test` and a letter is code, not a test declaration.
    def test_call_named_test_is_not_a_test(self) -> None:
        edges, _ = scan(self.root)
        kind = {e.target: e.test for e in edges if e.source == "src/j/call.zig"}
        self.assertEqual(kind, {"src/h/k.zig": False})

    def test_allowed_cycle_exits_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in {
                "src/core/t.zig": 'const p = @import("../io/p.zig");\n',
                "src/io/p.zig": 'const t = @import("../core/t.zig");\n',
            }.items():
                path = Path(tmp) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["--root", tmp, "cycles"])
        self.assertEqual(code, 0)
        self.assertIn("(allowed)", out.getvalue())

    def test_support_file_edges_are_test(self) -> None:
        edges, _ = scan(self.root)
        kind = {e.target: e.test for e in edges if e.source == "src/i/helper.zig"}
        self.assertEqual(kind, {"src/a/x.zig": True})


if __name__ == "__main__":
    sys.exit(main())
