"""THE IMAGE PINS ARE IN THE GATEWAY'S IMAGE. `recipes.unlit` judges whether a recipe target can be placed, and one of
its reasons is the image pin (deploy/images/<engine>/<build>.<accelerator>.env, judged by deploy/images/build.sh `pin`
— the one place the pin standard lives). The LB image was built from lb/ alone, so it had no deploy/images and every
target read "the image pins are not in this checkout". The image now carries deploy/images itself, through a named
build context (`pins`: lb/docker-compose.yml additional_contexts, `docker build --build-context pins=deploy/images`),
copied to /deploy/images — where `recipes.PINS_DIR` (lb/../deploy/images) resolves from /app/vllm_lb. One source:
the checkout's own directory, never a copy kept in lb/.

These run where the suite runs: in the image (lb mounted over /app, the pins from the image's /deploy/images) and on
a checkout (the repository's deploy/images). Either way the real pins must be read — no skip when they are absent.

A target's placeability is the BOARD's state; it never refuses a Start of a profile the deployment already runs: the
cluster profile's `unlit` comes only from the recipe targets (no target for the cards, or no tested settings), so a
gateway whose pins were missing still started the pair (the last test holds that).
"""
from __future__ import annotations

import shutil
from pathlib import Path

from vllm_lb import recipes
from vllm_lb.catalog import CLUSTER_MODE, ModelCatalog, current_deployment, document, library_sources

#: Recipes whose 2x-gb10 target has a complete pin and sourced weights (deploy/images/vllm/glm53.nvidia-sm121.env,
#: deploy/images/vllm/deepseek-v4-b12x.nvidia-sm121.env, deploy/images/sglang/fleet.2.nvidia-sm121.env — the 27B
#: SGLang row's build, whose missing pin left it "not available to install yet" though both boxes hold the image) and
#: deploy/images/tensorfold/native.nvidia-sm121.env (the Flash-Next base, pinned by registry digest).
PINNED = ("glm-5.3-flash-nvfp4", "deepseek-v4-flash-nvfp4", "qwen3.8-27b-sglang-dflash2",
          "qwen3.8-flash-next-tensorfold-nvfp4")


def test_the_pins_are_where_recipes_reads_them():
    assert (recipes.PINS_DIR / "build.sh").is_file(), f"{recipes.PINS_DIR}: no deploy/images/build.sh"
    assert sorted(recipes.PINS_DIR.glob("*/*.env")), f"{recipes.PINS_DIR}: no pin files"


def test_a_target_whose_pin_is_complete_and_weights_sourced_is_lit_with_the_default_pins():
    recipes.pin_problem.cache_clear()
    lib, sources = recipes.library(), library_sources()
    for model in PINNED:
        r = lib[model]
        assert recipes.unlit(r, r.targets["2x-gb10"], sources=sources[model]) == "", model


def test_no_target_reads_the_pins_as_missing():
    recipes.pin_problem.cache_clear()
    lib, sources = recipes.library(), library_sources()
    for model, r in lib.items():
        for key, t in r.targets.items():
            assert "not in this checkout" not in recipes.unlit(r, t, sources=sources[model]), (model, key)


def test_an_incomplete_pin_still_reads_as_incomplete(tmp_path):
    """No committed pin is incomplete now; the statement stays in the standard, so a copy of the real pins whose native
    pin is a local-name BASE held to BASE_ID (BASE_DIGEST=unknown) must still read as "not available to install yet"."""
    pins = tmp_path / "deploy" / "images"          # build.sh reads its tags from <root>/lb/vllm_lb/library/images
    shutil.copytree(recipes.PINS_DIR, pins)
    shutil.copytree(Path(recipes.__file__).parent / "library" / "images", tmp_path / "lb" / "vllm_lb" / "library" / "images")
    native = pins / "tensorfold" / "native.nvidia-sm121.env"
    native.write_text("".join(
        {"BASE": "BASE=tensorfold-qwen38fn:zig-db28187-ghcr\nBASE_ID=sha256:" + "5" * 64 + "\nBASE_DIGEST=unknown\n"}.get(
            ln.split("=", 1)[0], ln + "\n") for ln in native.read_text().splitlines()))
    recipes.pin_problem.cache_clear()
    r = recipes.library()["qwen3.8-flash-next-tensorfold-nvfp4"]
    why = recipes.unlit(r, r.targets["2x-gb10"], sources=library_sources()[r.model], pins_dir=pins)
    recipes.pin_problem.cache_clear()
    assert why.startswith(recipes.NOT_YET) and "pin is incomplete" in why, why


def test_the_pairs_profile_never_reads_the_pins(monkeypatch):
    """The cluster profile (what a Start resolves) never asks for a pin: lit, its Start not refused, pins or none."""
    def no_pins(*_a, **_k):
        raise AssertionError("the cluster profile read an image pin")
    monkeypatch.setattr(recipes, "pin_problem", no_pins)
    dep = current_deployment()
    c = ModelCatalog.from_dict(document(dep), targets=dict(dep.targets))
    assert not c.error, c.error
    for model in ("qwen3.8-flash-next-hibrid48", *PINNED):
        profile = c.get(model).profile(CLUSTER_MODE)
        assert profile.unlit == "", (model, profile.unlit)
        c.choice(CLUSTER_MODE, model)          # raises if the Start would be refused
