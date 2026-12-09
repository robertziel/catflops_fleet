"""THE RECIPE STANDARD IS THE LOADER'S SCHEMA. docs/design/recipes.md is what a person (or a setup agent) writes a
recipe from; vllm_lb/recipes.py is what reads it. Two lists of the same keys drift unless one is held to the other, so
the doc's two key tables must equal `recipes.SCHEMA` exactly, in order — a key added to the loader without its line in
the doc (or the other way round) fails here.

The deploy suite runs on python:3.12-slim without PyYAML: vllm_lb.recipes is stdlib-only at import for this test, and
the renderer's own YAML reader (deploy/setup/miniyaml) must read every recipe exactly as the LB's PyYAML does, since
the setup wizard's library choices (`draft_models`) are read from those files by the renderer.
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "lb"))
sys.path.insert(0, str(REPO / "deploy" / "setup"))

from vllm_lb import recipe_dirs, recipes, stats_check  # noqa: E402  (stdlib-only at import)
import miniyaml  # noqa: E402

DOC = REPO / "docs" / "design" / "recipes.md"
#: The shipped recipes root (the gateway reads whichever root LB_RECIPES_ROOT names; this one ships in its image).
SHIPPED = REPO / "lb" / "vllm_lb" / "library" / "recipes"
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


def _table_keys(text: str, heading: str) -> tuple[str, ...]:
    """The backticked first cells of the table under `## <heading>`, in order."""
    section = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if section is None:
        raise AssertionError(f"{DOC.name} has no '## {heading}' section")
    return tuple(re.findall(r"^\| `([a-z_]+)` \|", section.group(1), re.M))


def _sub_table(text: str, heading: str) -> tuple[str, ...]:
    """The backticked first cells of the table under `### <heading>`, in order."""
    section = re.search(rf"^### {re.escape(heading)}\n(.*?)(?=^##+ |\Z)", text, re.M | re.S)
    if section is None:
        raise AssertionError(f"{DOC.name} has no '### {heading}' section")
    return tuple(re.findall(r"^\| `([^`]+)` \|", section.group(1), re.M))


class RecipeStandard(unittest.TestCase):

    def test_the_doc_states_exactly_the_recipe_directory_standard(self):
        """The file set and the README sections a recipe directory is held to (vllm_lb/recipe_dirs.py) are the doc's
        tables, in order — one list, read by both."""
        text = DOC.read_text(encoding="utf-8")
        self.assertEqual(_sub_table(text, "Standard files"), recipe_dirs.STANDARD_FILES)
        self.assertEqual(_sub_table(text, "Image files"), recipe_dirs.IMAGE_FILES)
        self.assertEqual(_sub_table(text, "Standalone files"), recipe_dirs.STANDALONE_FILES)
        self.assertEqual(_sub_table(text, "README sections"), recipe_dirs.README_SECTIONS)

    def test_the_doc_states_exactly_the_loaders_keys(self):
        text = DOC.read_text(encoding="utf-8")
        self.assertEqual(_table_keys(text, "Recipe keys"), recipes.SCHEMA["recipe"])
        self.assertEqual(_table_keys(text, "Target keys"), recipes.SCHEMA["target"])

    def test_the_licence_every_recipe_carries_is_this_repositorys(self):
        """A recipe directory's LICENSE is rendered from the template (the gateway image has no repository root); the
        template is this repository's LICENSE byte for byte."""
        self.assertEqual((recipe_dirs.TEMPLATE_DIR / "LICENSE").read_bytes(), (REPO / "LICENSE").read_bytes())

    def test_the_recipe_files_are_where_the_doc_says(self):
        files = sorted(SHIPPED.glob(f"*/{recipes.RECIPE_FILE}"))
        self.assertTrue(files, f"no recipe in {SHIPPED}")
        self.assertEqual(sorted(SHIPPED.glob("*.yml")), [], "a flat <model-id>.yml is retired: <model-id>/recipe.yml")
        self.assertFalse(SHIPPED.with_name("recipes.json").exists(), "recipes.json is retired")

    @unittest.skipUnless(HAS_YAML, "the cross-read needs PyYAML (the fleet-lb image)")
    def test_the_renderers_reader_reads_every_recipe_as_pyyaml_does(self):
        for f in sorted(SHIPPED.glob(f"*/{recipes.RECIPE_FILE}")):
            with self.subTest(f=f.parent.name):
                text = f.read_text(encoding="utf-8")
                self.assertEqual(miniyaml.parse(text, str(f)), yaml.safe_load(text))


if __name__ == "__main__":
    unittest.main()


class InferenceStatsStandard(unittest.TestCase):
    """docs/design/recipes.md "Inference stats" is the standard; vllm_lb.stats_check is its check (a recipe's smoke
    test runs it) — one list of required figures, said in both."""

    def test_the_standard_states_every_figure_the_check_requires(self):
        section = DOC.read_text().split("## Inference stats", 1)[1].split("\n## ", 1)[0]
        for kind, keys in stats_check.REQUIRED.items():
            for key in keys:
                self.assertIn(f"`{key}`", section, (kind, key))



README = REPO / "README.md"
LINK = "lb/vllm_lb/library/recipes/"
START, END = "<!-- supported-recipes:start -->", "<!-- supported-recipes:end -->"


def _supported_block() -> str:
    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise AssertionError(f"README.md has no {START} … {END} block")
    return text.split(START, 1)[1].split(END, 1)[0].strip("\n") + "\n"


class SupportedRecipes(unittest.TestCase):
    """README.md's "Supported recipes" table is the library's own render (`python -m vllm_lb.recipe_dirs table
    lb/vllm_lb/library/recipes/`), never a hand-kept list: a recipe added, retargeted or measured changes the render,
    and this fails until the README carries it."""

    def test_the_readme_lists_exactly_the_shipped_recipe_directories(self):
        listed = re.findall(rf"^\| \[`([^`]+)`\]\({re.escape(LINK)}\1/README\.md\) \|", _supported_block(), re.M)
        self.assertEqual(listed, sorted(p.name for p in recipes.recipe_dirs(SHIPPED)))

    @unittest.skipUnless(HAS_YAML, "the render reads the library with PyYAML (the fleet-lb image)")
    def test_the_readme_table_is_the_librarys_render(self):
        self.assertEqual(_supported_block(), recipe_dirs.supported(SHIPPED, LINK),
                         f"re-render it: python -m vllm_lb.recipe_dirs table {LINK}")
