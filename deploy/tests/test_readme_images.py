"""THE README'S PICTURES EXIST, AND THE BUILD THAT TAKES THEM WRITES ALL OR NOTHING.

WHY. A README image ref to a file that was renamed or removed shows a broken picture on the project's front page, and
nothing else notices. And deploy/readme-images/build replaces docs/images/ from a demo it brings up: if it wrote the
images one by one, a capture failing half-way would leave a README mixing two fleets' pictures; if it did not tear
the demo down on every exit, a failed run would leave containers and volumes behind. So:

- every image README.md shows from the checkout (markdown `![..](..)`, `<img src>`, `<a href>` to an image) is a file in the checkout;
- every picture the build makes is shown by the README (a picture nobody cites is a stale file in the next run);
- the build tears down from an EXIT trap set before the demo comes up, and copies into docs/images/ once, after its
  last check.
Stdlib only: the deploy suite runs on python:3.12-slim.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
README = REPO / "README.md"
BUILD = REPO / "deploy" / "readme-images" / "build"
IMAGE = r"[^\s\"')]+\.(?:png|webp|gif|jpe?g|svg)"
REFS = re.compile(rf"!\[[^\]]*\]\(({IMAGE})\)|<img [^>]*src=\"({IMAGE})\"|<a href=\"({IMAGE})\"")


def readme_images() -> list[str]:
    """The README's images in this checkout (a badge served from elsewhere, `https://…`, is not one)."""
    refs = [next(g for g in m.groups() if g) for m in REFS.finditer(README.read_text(encoding="utf-8"))]
    return [r for r in refs if "://" not in r]


def built_images() -> list[str]:
    """The pictures the build makes: its `want` stills as WebP, and the film."""
    text = BUILD.read_text(encoding="utf-8")
    want = re.search(r'^want="([^"]+)"', text, re.M)
    assert want, "the build names its stills in want=\"…\""
    return [f"docs/images/{n}.webp" for n in want.group(1).split()] + ["docs/images/fleet.gif"]


class ReadmeImagesTest(unittest.TestCase):
    def test_every_readme_image_exists(self):
        refs = readme_images()
        self.assertTrue(refs, "the README shows pictures")
        missing = [r for r in refs if not (REPO / r).is_file()]
        self.assertEqual(missing, [], "README.md shows images that are not in the checkout")

    def test_every_built_image_is_shown_and_committed(self):
        refs = set(readme_images())
        for img in built_images():
            self.assertIn(img, refs, f"the build makes {img}; README.md never shows it")
            self.assertTrue((REPO / img).is_file(), f"{img}: run deploy/readme-images/build")

    def test_build_tears_down_on_every_exit(self):
        text = BUILD.read_text(encoding="utf-8")
        trap = text.index("trap cleanup EXIT")
        self.assertIn("down.sh", text[text.index("cleanup() {"):trap], "cleanup runs the demo's down.sh")
        self.assertLess(trap, text.index('"$demo/up.sh"'), "the trap is set before the demo comes up")

    def test_build_writes_docs_once_after_every_check(self):
        text = BUILD.read_text(encoding="utf-8")
        writes = [m.start() for m in re.finditer(r'"\$repo/docs/images/', text)]
        self.assertEqual(len(writes), 1, "docs/images/ is written in one place")
        for check in ("pw capture.mjs", "pw film.mjs", "offenders", "over its cap", "was not made"):
            self.assertLess(text.index(check), writes[0], f"{check!r} runs before docs/images/ is written")


if __name__ == "__main__":
    unittest.main()
