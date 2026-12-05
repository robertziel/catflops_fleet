"""THE README CITES CODE BY NAME, AND EVERY NAME EXISTS. A `file.py:123` cite goes stale with the next change above
that line (the recipes standard table had one off by two within a day), so the README names a function, method or
constant instead — `recipes.py · check_library`, `recipe_dirs.py · STANDARD_FILES` — and this test holds each to the
code: a renamed or removed name fails here, naming the cite, and a line-number cite is refused outright.

A cite is `<file>.py · <name>` in backticks, where <file> is a module of lb/vllm_lb and <name> a top-level function,
class or assignment of it, or `<Class>.<method>`. Stdlib only (ast): the deploy suite runs on python:3.12-slim.
"""
from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
README = REPO / "README.md"
PACKAGE = REPO / "lb" / "vllm_lb"
CITE = re.compile(r"`([a-z_]+)\.py · ([A-Za-z_][A-Za-z0-9_.]*)`")
LINE_CITE = re.compile(r"\b[a-z_]+\.py:\d+")


def names_of(path: Path) -> set[str]:
    """Every name a cite may use in `path`: top-level functions, classes and assignments, and `Class.method`."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.add(node.name)
        elif isinstance(node, ast.ClassDef):
            out.add(node.name)
            out |= {f"{node.name}.{n.name}" for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        out.add(n.id)
    return out


class ReadmeCites(unittest.TestCase):
    def setUp(self):
        self.text = README.read_text(encoding="utf-8")

    def test_no_line_number_cites(self):
        self.assertEqual(LINE_CITE.findall(self.text), [],
                         "README.md cites code by line number: cite `<file>.py · <name>` instead")

    def test_every_cited_name_exists(self):
        cites = CITE.findall(self.text)
        self.assertTrue(cites, "README.md cites no `<file>.py · <name>`: the recipes standard table does")
        for module, name in sorted(set(cites)):
            with self.subTest(cite=f"{module}.py · {name}"):
                path = PACKAGE / f"{module}.py"
                self.assertTrue(path.is_file(), f"README.md cites {module}.py, which lb/vllm_lb does not have")
                self.assertIn(name, names_of(path), f"README.md cites {module}.py · {name}, which it does not define")

    def test_the_checker_catches_a_missing_name(self):
        """The rule bites: a name the module does not define is not among its names."""
        self.assertIn("check_library", names_of(PACKAGE / "recipes.py"))
        self.assertIn("_Reader.keys", names_of(PACKAGE / "recipes.py"))
        self.assertNotIn("check_library_renamed", names_of(PACKAGE / "recipes.py"))


if __name__ == "__main__":
    unittest.main()
