"""ONE VERSION, STATED IN ONE PLACE AND REPEATED EVERYWHERE IT SHOWS. The release number is the newest
`## [X.Y.Z]` section of CHANGELOG.md; the `vX.Y.Z` tag and its GitHub release are cut from it. Every other place
that names the version — usage-mcp's `__version__` (and the MCP server's handshake, which must read it, not
repeat it), the legacy dashboard's package.json, the README's status badge and SECURITY.md's supported line —
has to say the same number. A release that bumps the changelog but not the handshake would announce one version
to an MCP client and another to a reader, and nobody would notice until a bug report quoted the wrong one.

The changelog also keeps its shape: Keep a Changelog headers only, semantic versions only (no pre-release suffix
in a released section), newest first.

Stdlib only: the deploy suite runs on python:3.12-slim.
"""
from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SECTION = re.compile(r"^## \[(?P<name>[^\]]+)\](?: — (?P<date>\d{4}-\d{2}-\d{2}))?\s*$", re.M)
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


def _sections() -> list[tuple[str, str | None]]:
    return [(m["name"], m["date"]) for m in SECTION.finditer((REPO / "CHANGELOG.md").read_text())]


def released_version() -> str:
    released = [name for name, _ in _sections() if name != "Unreleased"]
    if not released:
        raise AssertionError("CHANGELOG.md has no released `## [X.Y.Z] — YYYY-MM-DD` section")
    return released[0]


def _usage_mcp_version() -> str:
    tree = ast.parse((REPO / "usage-mcp" / "usage_mcp" / "__init__.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "__version__" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("usage-mcp/usage_mcp/__init__.py defines no __version__")


class ChangelogShape(unittest.TestCase):
    def test_every_released_section_is_a_dated_plain_semver(self):
        for name, date in _sections():
            if name == "Unreleased":
                continue
            with self.subTest(section=name):
                self.assertRegex(name, SEMVER, "a released section is X.Y.Z, no pre-release suffix")
                self.assertIsNotNone(date, f"## [{name}] carries its release date: `## [{name}] — YYYY-MM-DD`")

    def test_released_sections_are_newest_first(self):
        versions = [tuple(map(int, n.split("."))) for n, _ in _sections() if n != "Unreleased" and SEMVER.match(n)]
        self.assertEqual(versions, sorted(versions, reverse=True))


class OneVersionEverywhere(unittest.TestCase):
    def setUp(self):
        self.version = released_version()

    def test_usage_mcp_version(self):
        self.assertEqual(_usage_mcp_version(), self.version)

    def test_usage_mcp_handshake_reads_the_package_version(self):
        src = (REPO / "usage-mcp" / "usage_mcp" / "server.py").read_text()
        self.assertRegex(src, r"version=__version__\b", "MCPServer(version=...) must read usage_mcp.__version__")
        self.assertNotRegex(src, r"version=\"\d", "the handshake repeats a version literal")

    def test_dashboard_package_version(self):
        self.assertEqual(json.loads((REPO / "dashboard" / "package.json").read_text())["version"], self.version)

    def test_readme_badge(self):
        badge = self.version.replace("-", "--")
        self.assertIn(f"badge/version-{badge}-", (REPO / "README.md").read_text())

    def test_security_supported_line(self):
        major_minor = ".".join(self.version.split(".")[:2])
        self.assertIn(f"| {major_minor}.x | yes |", (REPO / "SECURITY.md").read_text())


if __name__ == "__main__":
    unittest.main()
