"""NOTICE NAMES EVERYTHING SHIPPED THAT IS NOT CODE. NOTICE is the provenance of the fonts and the skin wallpapers:
the fonts' folder as it is now (lb/vllm_lb/static/fonts, not the retired panel styles' folder), every font licence
file, and every wallpaper by its folder and file name — a new background file needs its line.

WHY HERE, NOT IN THE LB SUITE: NOTICE sits at the repository root, and the lb suite runs with only lb/ mounted (the
documented command and CI: `-v "$PWD/lb":/app`), so a test there reading ../NOTICE passes on a whole-repo mount and
fails in CI. The deploy suite runs on the whole tree. Stdlib only: it runs on python:3.12-slim, so the
wallpapers are found on disk (every image under a skin's backgrounds/ folder), not through the lb's skin loader.
"""
from __future__ import annotations

import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NOTICE = REPO / "NOTICE"
PACKAGE = REPO / "lb" / "vllm_lb"
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".avif"}
RETIRED_STYLES = ('"Clean"', '"Glass"', '"Mono"', '"Terminal"')


class NoticeTest(unittest.TestCase):
    def setUp(self):
        self.notice = NOTICE.read_text(encoding="utf-8")

    def test_names_the_fonts_folder_as_it_is_now(self):
        self.assertIn("lb/vllm_lb/static/fonts/", self.notice)
        self.assertNotIn("styles/fonts", self.notice)
        for old in RETIRED_STYLES:
            self.assertNotIn(old, self.notice, f"NOTICE still names the retired style {old}")

    def test_names_every_font_licence(self):
        licences = sorted((PACKAGE / "static" / "fonts").glob("*-OFL.txt"))
        self.assertTrue(licences, "no font licence files found: the fonts folder moved?")
        for f in licences:
            self.assertIn(f.name, self.notice, f"{f.name} has no NOTICE line")

    def test_names_every_skin_wallpaper(self):
        walls = sorted(p for p in (PACKAGE / "library" / "skins").glob("*/backgrounds/*") if p.suffix.lower() in IMAGES)
        self.assertTrue(walls, "no skin wallpapers found: the skins library moved?")
        for p in walls:
            folder = p.parent.relative_to(REPO).as_posix() + "/"
            self.assertIn(folder, self.notice, f"wallpaper {folder}{p.name}: its folder has no NOTICE line")
            self.assertIn(p.name, self.notice, f"wallpaper {folder}{p.name} has no NOTICE line")


if __name__ == "__main__":
    unittest.main()
