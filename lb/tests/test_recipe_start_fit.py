"""EVERY RECIPE TARGET THE BOARD OFFERS AS INSTALLABLE CAN BE STARTED (the board once lit the one-box Flash Next
recipe — pin complete, checkpoints sourced — and every Start of it was refused, because the catalog stated no
`engine_memory` for it and the startup reserve of the largest build serving its architecture did not leave room for
its pool).

`recipes.unlit` judges whether a target can be PLACED (image pin, sources); the Start judges whether it FITS. The two
must agree: a target `unlit` calls installable and that runs as a one-box node is launched on a generic box of its
type — built from the example fleet's values (`memory_free`) — through the gateway's own launch fit (the engine's
`fit`: the figures, the pool against the box's pool, the startup reserve) and its start need (`start_need_gib`, for an
engine that keeps memory free at start), both of which a Start takes. A refusal here is a target the board offers and
a Start refuses; none is exempted.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from vllm_lb import recipe_dirs, recipes
from vllm_lb.catalog import library_sources
from vllm_lb.fleet import ENGINES, Box, Card, _model, _pools, recipe_launch
from vllm_lb.hardware import types

EXAMPLE = Path(__file__).resolve().parent.parent / "fleet.example.yml"
#: a unified-memory type states no memory of its own: the box states its RAM (the example's GB10 box has 128 GB)
APU_RAM_GIB = 128


def _generic_box(type_key: str) -> tuple[Box, object]:
    hw = types()[type_key]
    free = yaml.safe_load(EXAMPLE.read_text())["memory_free"]
    box = Box(name="box-a", hostname="box-a.example", label=None, ssh=None, cards=(Card("box-a", 0, hw, True),),
              platform=hw.host_platform.value, ram_gib=None if hw.memory_gb.known else APU_RAM_GIB)
    return _pools("fleet.example.yml", {"box-a": box}, {}, (free["ram_gib"], free["vram_gib"]))["box-a"], hw


#: what `recipes.pin_problem` says when it cannot judge a pin at all (its words): the pins directory is absent or the
#: script fails — a fault of the CHECKOUT, never a reason about the recipe, so a target behind it is not "unlit": the
#: test fails rather than drop it from the set it judges.
PIN_UNREADABLE = ("is not in this checkout", "are not in this checkout", "cannot be read")


def _one_box_nodes():
    """EVERY one-box node target of the shipped library with settings, as (recipe, target key, why it is not lit). The
    set is derived from the library: nothing here lists a recipe."""
    sources = library_sources()
    recipes.pin_problem.cache_clear()
    for recipe in recipes.library().values():
        if recipe.node_build is None or recipe.targets is None:
            continue
        for tkey, target in recipe.targets.items():
            if target.boxes == 1 and target.settings is not None:
                yield recipe, tkey, recipes.unlit(recipe, target, sources=sources[recipe.model])


def _installable_one_box_nodes():
    """The judged set: every one-box node target `unlit` calls installable. A target that is not is accepted out of the
    set only for a reason about the RECIPE (its pin incomplete, a checkpoint with no source); a pin that cannot be READ
    is a failure of this run (the pins missing or broken), so the judged set cannot silently shrink to what happens to
    be readable."""
    for recipe, tkey, why in _one_box_nodes():
        if why == "":
            yield recipe, tkey
        else:
            unreadable = [w for w in PIN_UNREADABLE if w in why]
            assert not unreadable, (f"{recipe.model} {tkey} cannot be judged, so it would drop out of this test: {why} "
                                    f"(the image pins must be readable here: deploy/images mounted beside lb/)")


def test_the_judged_set_holds_the_flash_next_recipe_and_every_one_box_node_target_is_in_it_or_unlit_for_its_recipe():
    judged = {(r.model, k) for r, k in _installable_one_box_nodes()}
    assert ("qwen3.8-flash-next-fp4-abliterated-tensorfold", "1x-gb10") in judged, sorted(judged)
    every = {(r.model, k) for r, k, _ in _one_box_nodes()}
    assert judged <= every and judged, "the judged set is derived from the library's one-box node targets"


def test_every_installable_one_box_target_starts_on_a_generic_box_of_its_type():
    catalog = recipe_dirs._catalog()
    refused = {}
    seen = 0
    for recipe, tkey in _installable_one_box_nodes():
        seen += 1
        target = recipe.targets[tkey]
        box, hw = _generic_box(target.type)
        model = _model("t", recipe.model, catalog, store=True)
        launch = recipe_launch("t", recipe, tkey, model)[0]
        engine = ENGINES[recipe.node_engine]
        try:
            engine.fit(f"{recipe.model} {tkey}", model, hw, launch, box=box)
            need = engine.start_need_gib(model, hw, launch)
            if need is not None and box.pool_gib is not None and need[0] > box.pool_gib + 1e-9:
                raise ValueError(f"a start needs {need[0]:g} GiB ({need[1]}) > the box's {box.pool_gib:g} GiB pool")
        except ValueError as exc:
            refused[f"{recipe.model} {tkey}"] = str(exc)
    assert seen, "no installable one-box target was judged"
    assert refused == {}, "the board offers these and a Start refuses them:\n" + "\n".join(f"  {k}: {v}" for k, v in refused.items())


def test_every_version_of_such_a_recipe_starts_too():
    """A version (Uncensored) is a model of its own: its catalog row, its start need."""
    catalog = recipe_dirs._catalog()
    sources = library_sources()
    refused = {}
    for recipe, tkey in _installable_one_box_nodes():
        for model_id in recipe.versions:
            target = recipe.targets[tkey]
            if recipes.unlit(recipe, target, sources=sources[model_id]) != "":
                continue
            box, hw = _generic_box(target.type)
            model = _model("t", model_id, catalog, store=True)
            launch = recipe_launch("t", recipe, tkey, model)[0]
            engine = ENGINES[recipe.node_engine]
            try:
                engine.fit(f"{model_id} {tkey}", model, hw, launch, box=box)
                need = engine.start_need_gib(model, hw, launch)
                if need is not None and box.pool_gib is not None and need[0] > box.pool_gib + 1e-9:
                    raise ValueError(f"a start needs {need[0]:g} GiB ({need[1]}) > the box's {box.pool_gib:g} GiB pool")
            except ValueError as exc:
                refused[f"{model_id} {tkey}"] = str(exc)
    assert refused == {}, "the board offers these versions and a Start refuses them"
