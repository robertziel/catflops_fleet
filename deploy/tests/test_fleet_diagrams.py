"""THE FLEET DIAGRAMS ARE THEIR GENERATOR'S OUTPUT. docs/images/fleet-*.svg (the README's "Servers, load balancers and
networks" and "Recipes") are rendered by docs/images/fleet_diagrams.py. A hand edit to one SVG, or a generator change nobody
rendered, would leave the picture and its source saying different things, and the next render would silently undo
the hand edit. So every committed SVG must be byte for byte what the generator renders now, each takes its style from
architecture.svg (the one source of the palette), and the README embeds every one and names the generator.

Stdlib only, like the generator: the deploy suite runs on python:3.12-slim.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import shutil
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "docs" / "images"
GENERATOR = IMAGES / "fleet_diagrams.py"


def _load():
    spec = importlib.util.spec_from_file_location("fleet_diagrams", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FleetDiagrams(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = _load()
        cls.rendered = cls.gen.render()

    def test_the_diagrams(self):
        self.assertEqual(sorted(self.rendered), sorted(
            ["fleet-request-path.svg", "fleet-who-answers.svg", "fleet-controls.svg", "fleet-networks.svg",
             "fleet-recipe-anatomy.svg", "fleet-recipe-blocks.svg", "fleet-recipe-life.svg"]))

    def test_no_orphan_svg(self):
        """A diagram dropped from the generator leaves no fleet-*.svg behind for the README to keep showing."""
        self.assertEqual(sorted(p.name for p in IMAGES.glob("fleet-*.svg")), sorted(self.rendered))

    def test_each_committed_svg_is_its_render(self):
        for name, text in self.rendered.items():
            with self.subTest(svg=name):
                committed = IMAGES / name
                self.assertTrue(committed.is_file(), f"docs/images/{name} is missing: python3 {GENERATOR.relative_to(REPO)}")
                self.assertEqual(committed.read_text(), text,
                                 f"docs/images/{name} differs from its render: edit {GENERATOR.relative_to(REPO)}, "
                                 f"then run it — never the SVG by hand")

    def test_the_style_is_architecture_svgs(self):
        style = self.gen.defs()
        self.assertIn("<style>", style)
        self.assertIn(style, (IMAGES / "architecture.svg").read_text())
        for name, text in self.rendered.items():
            with self.subTest(svg=name):
                self.assertIn(style, text)

    def test_check_fails_on_a_drifted_svg(self):
        """--check exits 1 naming the SVG when one differs, 0 when none does — the CLI a person runs before a commit."""
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp)
            shutil.copy(IMAGES / "architecture.svg", here / "architecture.svg")
            for name, text in self.rendered.items():
                (here / name).write_text(text)
            gen = _load()
            gen.HERE, gen.STYLE_SOURCE = here, here / "architecture.svg"
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(gen.main(["--check"]), 0)
            drifted = here / "fleet-networks.svg"
            drifted.write_text(drifted.read_text().replace("RoCE", "Roce", 1))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(gen.main(["--check"]), 1)
            self.assertIn("docs/images/fleet-networks.svg differs", err.getvalue())

    def test_the_readme_embeds_each_and_names_the_generator(self):
        readme = (REPO / "README.md").read_text()
        for name in self.rendered:
            with self.subTest(svg=name):
                self.assertIn(f"](docs/images/{name})", readme)
        self.assertIn("docs/images/fleet_diagrams.py", readme)


if __name__ == "__main__":
    unittest.main()
