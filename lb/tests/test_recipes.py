"""THE RECIPES (vllm_lb/recipes.py; docs/design/recipes.md): library/recipes/<model-id>/recipe.yml, one file a model — how it
is launched, and per hardware shape (`targets.<boxes>x-<type>`) the settings of every knob a Start takes, each sourced.

What this pins:
  * the library check (`check_library`) refuses each broken recipe in its own words, naming the file;
  * a target's settings are the ONE home of the tuned knobs: measurements.json has no `tuned`, the old keys are refused
    naming the move, and the catalog's profile — so `DesiredStore.defaults_for` — reads the matching target;
  * placement is runtime state, never a refusal: a target with no tested settings or an incomplete image pin is unlit,
    saying why;
  * a deployment whose cards match no target gets the profile UNLIT: no settings are borrowed from another shape.
"""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from vllm_lb import catalog as catalog_mod
from vllm_lb import recipes
from vllm_lb.catalog import CLUSTER_MODE, LIBRARY_DIR, ModelCatalog, current_deployment, document, library_sources
from vllm_lb.cluster import DesiredStore
from vllm_lb.hardware import accelerator
from vllm_lb.resolve import Target

HIBRID, NATIVE, DENSE = "qwen3.8-flash-next-hibrid48", "qwen3.8-flash-next-tensorfold-nvfp4", "qwen3.8-27b-nvidia-nvfp4"


def _library(tmp_path: Path, monkeypatch, edits: dict) -> Path:
    """A copy of the shipped library with `edits` applied ({file under library/: edit(doc)}), made the catalog's."""
    lib = tmp_path / "library"
    shutil.copytree(LIBRARY_DIR, lib)
    for name, edit in edits.items():
        f = lib / name
        if name.endswith(".yml"):
            doc = yaml.safe_load(f.read_text())
            edit(doc)
            f.write_text(yaml.safe_dump(doc, sort_keys=False, width=10 ** 6))
        else:
            doc = json.loads(f.read_text())
            edit(doc)
            f.write_text(json.dumps(doc))
    monkeypatch.setattr(catalog_mod, "LIBRARY_DIR", lib)
    monkeypatch.setenv("LB_RECIPES_ROOT", str(lib / "recipes"))
    return lib


def _refused(tmp_path, monkeypatch, edits: dict) -> str:
    lib = _library(tmp_path, monkeypatch, edits)
    with pytest.raises(ValueError) as e:
        recipes.library(lib / "recipes")
    return str(e.value)


def _target(doc: dict, key: str = "2x-gb10") -> dict:
    return doc["targets"][key]


# ── the shipped library ─────────────────────────────────────────────────────────────────────────────

def test_every_model_has_one_recipe_and_every_recipe_passes_the_library_check():
    lib = recipes.library()
    models = [m["id"] for m in json.loads((LIBRARY_DIR / "models.json").read_text())["models"]]
    assert sorted(lib) == sorted(models)
    for mid, r in lib.items():
        assert r.file == f"recipes/{r.base}/recipe.yml"


def test_every_cluster_recipe_states_its_gb10_pair_target_and_every_stated_knob_says_where_it_comes_from():
    for r in recipes.library().values():
        if r.cluster is None:
            # No cluster build: only one-box targets, each run by the recipe's node build — none without one.
            assert all(t.boxes == 1 for t in r.targets.values()) and (r.node_build is not None or not r.targets), \
                r.model
            for t in r.targets.values():
                if t.settings is None:                  # no tested settings: the target says why, in words
                    assert t.source, (r.model, t.key)
                    continue
                assert set(t.settings) == set(recipes.NODE_KNOBS), r.model
                for knob, value in t.settings.items():
                    assert (value is None) == (t.source_of(knob) == ""), (r.model, knob)
            continue
        t = r.targets["2x-gb10"]
        assert (t.type, t.boxes, t.cards_per_box, t.link, t.estimated) == ("gb10", 2, 1, ("roce",), False), r.model
        assert set(t.settings) == set(recipes.CLUSTER_KNOBS), r.model
        for knob, value in t.settings.items():
            assert (value is None) == (t.source_of(knob) == ""), (r.model, knob)


def test_measurements_hold_no_tuned_block_any_more():
    text = (LIBRARY_DIR / "measurements.json").read_text()
    assert '"tuned"' not in text


def test_recipes_json_is_gone_and_a_leftover_one_is_refused_naming_the_directory(tmp_path, monkeypatch):
    assert not (LIBRARY_DIR / "recipes.json").exists()
    lib = _library(tmp_path, monkeypatch, {})
    (lib / "recipes.json").write_text("{}")
    with pytest.raises(ValueError, match="library/recipes/<model-id>/recipe.yml"):
        recipes.library(lib / "recipes")
    c = ModelCatalog.load()
    assert "library/recipes.json is retired" in c.error, c.error


def test_a_flat_recipe_file_left_in_the_root_is_refused_naming_its_directory(tmp_path, monkeypatch):
    """The flat library/recipes/<model-id>/recipe.yml is retired (2026-12-04): a leftover one — a local edit — is refused
    naming where it goes, never ignored."""
    lib = _library(tmp_path, monkeypatch, {})
    shutil.copy(lib / "recipes" / HIBRID / "recipe.yml", lib / "recipes" / f"{HIBRID}.yml")
    with pytest.raises(ValueError, match=rf"library/recipes/{HIBRID}\.yml is retired .*library/recipes/{HIBRID}/recipe\.yml"):
        recipes.library(lib / "recipes")
    assert "is retired" in ModelCatalog.load().error


def test_a_recipe_directory_without_its_recipe_file_is_refused(tmp_path, monkeypatch):
    lib = _library(tmp_path, monkeypatch, {})
    (lib / "recipes" / "stray").mkdir()
    with pytest.raises(ValueError, match="recipes/stray/recipe.yml: missing"):
        recipes.library(lib / "recipes")


def test_the_recipes_root_is_the_env_var_and_its_absence_is_refused_naming_it(tmp_path, monkeypatch):
    """LB_RECIPES_ROOT names the recipes root — the shipped library or a recipes repository mounted beside it — with
    no default: unset, the library is refused naming the var; a root elsewhere is read from there."""
    monkeypatch.delenv("LB_RECIPES_ROOT")
    with pytest.raises(ValueError, match="LB_RECIPES_ROOT is not set"):
        recipes.library()
    assert "LB_RECIPES_ROOT is not set" in ModelCatalog.load().error
    monkeypatch.setenv("LB_RECIPES_ROOT", str(tmp_path / "nowhere"))
    with pytest.raises(ValueError, match="no such directory"):
        recipes.library()
    elsewhere = tmp_path / "my-recipes"
    shutil.copytree(LIBRARY_DIR / "recipes", elsewhere)
    monkeypatch.setenv("LB_RECIPES_ROOT", str(elsewhere))
    assert recipes.library()[HIBRID].file == f"my-recipes/{HIBRID}/recipe.yml"


# ── the library check, one refusal each ─────────────────────────────────────────────────────────────

def test_a_recipe_whose_stem_is_not_its_model_is_refused(tmp_path, monkeypatch):
    why = _refused(tmp_path, monkeypatch, {f"recipes/{HIBRID}/recipe.yml": lambda d: d.update(model="qwen9")})
    assert "is not its directory's name" in why and f"recipes/{HIBRID}/recipe.yml:" in why, why


def test_a_build_that_cannot_serve_the_architecture_is_refused(tmp_path, monkeypatch):
    why = _refused(tmp_path, monkeypatch, {
        f"recipes/{HIBRID}/recipe.yml": lambda d: d["launch"]["cluster"].update(engine="tensorfold", build="inkling2")})
    assert "cannot serve" in why and "architectures" in why and "Qwen4ExpForConditionalGeneration" in why, why


def test_three_boxes_are_refused_because_tp_rank_is_two_rank(tmp_path, monkeypatch):
    def three(d):
        t = d["targets"].pop("2x-gb10")
        d["targets"]["3x-gb10"] = {**t, "boxes": 3}
    why = _refused(tmp_path, monkeypatch, {f"recipes/{HIBRID}/recipe.yml": three})
    assert "tp-rank is two-rank" in why, why


def test_a_roce_link_on_a_type_that_never_ran_one_is_refused(tmp_path, monkeypatch):
    def on_5090s(d):
        d["targets"]["2x-rtx5090"] = {**d["targets"]["2x-gb10"], "type": "rtx5090", "estimated": True}
    why = _refused(tmp_path, monkeypatch, {f"recipes/{DENSE}/recipe.yml": on_5090s})
    assert "link roce" in why and "hardware type rtx5090 has not run two boxes over it" in why, why


def test_roce_in_engine_args_is_refused_naming_the_box_groups_link(tmp_path, monkeypatch):
    why = _refused(tmp_path, monkeypatch, {
        f"recipes/{NATIVE}/recipe.yml": lambda d: d["launch"]["cluster"]["engine_args"].update(roce=1)})
    assert "box_groups.<group>.link" in why and f"recipes/{NATIVE}/recipe.yml:" in why, why


def test_settings_missing_the_kv_dtype_are_refused(tmp_path, monkeypatch):
    def drop(d):
        t = _target(d)
        del t["settings"]["kv_cache_dtype"]
        t["source"] = {k.replace("kv_cache_dtype, ", ""): v for k, v in t["source"].items()}
    why = _refused(tmp_path, monkeypatch, {f"recipes/{HIBRID}/recipe.yml": drop})
    assert "missing kv_cache_dtype" in why, why


def test_a_null_on_a_knob_the_engine_takes_is_refused(tmp_path, monkeypatch):
    def null(d):
        t = _target(d)
        t["settings"]["kv_offload_gib"] = None
        t["source"] = {k.replace("kv_offload_gib, ", ""): v for k, v in t["source"].items()}
    why = _refused(tmp_path, monkeypatch, {f"recipes/{HIBRID}/recipe.yml": null})
    assert "settings.kv_offload_gib is null" in why and "vllm takes it" in why, why


def test_a_value_on_a_knob_the_engine_refuses_is_refused(tmp_path, monkeypatch):
    def budget(d):
        t = _target(d)
        t["settings"]["max_num_batched_tokens"] = 4096
        t["source"]["max_num_batched_tokens"] = "a test"
    why = _refused(tmp_path, monkeypatch, {f"recipes/{NATIVE}/recipe.yml": budget})
    assert "settings.max_num_batched_tokens must be null" in why and "prompt chunk" in why, why


def test_estimated_false_without_a_measurement_covering_the_shape_is_refused(tmp_path, monkeypatch):
    def elsewhere(d):
        row = next(m for m in d["measurements"] if m["model"] == HIBRID)
        row["covers"] = [{"engine": "vllm", "accelerator": "nvidia-sm121", "tp": 4}]
    why = _refused(tmp_path, monkeypatch, {"measurements.json": elsewhere})
    assert "estimated: false, but no measurement" in why and "vllm × nvidia-sm121 × 2" in why, why


def test_weights_past_one_box_are_refused_naming_the_gib(tmp_path, monkeypatch):
    def one_box(d):
        d["targets"]["1x-gb10"] = {**d["targets"]["2x-gb10"], "boxes": 1, "link": None, "settings": None,
                                   "source": "a test", "estimated": True}
    why = _refused(tmp_path, monkeypatch, {f"recipes/{NATIVE}/recipe.yml": one_box})
    assert "123.6 GiB" in why and "119.2 GiB" in why, why


def test_weights_are_held_to_every_memory_figure_the_type_states_and_refused_where_it_states_none(tmp_path, monkeypatch):
    """A unified type whose memory is the box's (radeon8060s: no nameplate memory_gb) is held to the pool its GPU was
    measured to see (visible_gib); a type stating neither is refused, naming both."""
    q4 = "qwen4-35b-a3b-tensorfold-mlx"
    big = lambda d: [m.update(size_gib=130.0) for m in d["models"] if m["id"] == q4]
    why = _refused(tmp_path, monkeypatch, {"models.json": big})
    assert "130.0 GiB" in why and "124.0 GiB" in why and "visible_gib" in why, why
    import dataclasses
    from vllm_lb.hardware import Fact
    real = recipes._types()
    blind = dataclasses.replace(real["radeon8060s"], visible_gib=Fact(None, "a test"))
    monkeypatch.setattr(recipes, "_types", lambda: {**real, "radeon8060s": blind})
    why = _refused(tmp_path / "b", monkeypatch, {})
    assert "states no memory_gb" in why and "no visible_gib" in why, why


def test_a_type_stating_both_figures_holds_the_weights_to_the_smaller(tmp_path, monkeypatch):
    """Both figures are the same memory read two ways: a weight past EITHER does not fit. A 40 GB nameplate (37.3 GiB)
    under a 124 GiB measured pool refuses 38 GiB of weights, naming the nameplate."""
    import dataclasses
    from vllm_lb.hardware import Fact
    q4 = "qwen4-35b-a3b-tensorfold-mlx"
    real = recipes._types()
    both = dataclasses.replace(real["radeon8060s"], memory_gb=Fact(40, "a test"))
    monkeypatch.setattr(recipes, "_types", lambda: {**real, "radeon8060s": both})
    why = _refused(tmp_path, monkeypatch, {"models.json": lambda d: [m.update(size_gib=38.0) for m in d["models"]
                                                                     if m["id"] == q4]})
    assert "38.0 GiB" in why and "37.3 GiB" in why and "memory_gb 40 GB" in why, why


def test_an_unknown_variant_is_refused(tmp_path, monkeypatch):
    why = _refused(tmp_path, monkeypatch, {f"recipes/{DENSE}/recipe.yml": lambda d: _target(d).update(variant="spicy")})
    assert "variant 'spicy' is not a sourced variant" in why and "uncensored" in why, why


def test_an_unknown_key_is_refused_naming_file_and_line(tmp_path, monkeypatch):
    why = _refused(tmp_path, monkeypatch, {f"recipes/{HIBRID}/recipe.yml": lambda d: _target(d).update(colour="red")})
    assert f"recipes/{HIBRID}/recipe.yml:" in why and "colour" in why and "unknown key" in why, why
    line = int(why.split(f"{HIBRID}/recipe.yml:")[1].split(":")[0])
    text = (catalog_mod.LIBRARY_DIR / "recipes" / HIBRID / "recipe.yml").read_text().splitlines()
    assert text[line - 1].strip().startswith("colour:"), (line, text[line - 1])


@pytest.mark.parametrize("key, says", [
    ("kv_cache_dtype", "settings.kv_cache_dtype"),
    ("kv_cache_memory", "settings.kv_cache_memory"),
    ("ple_replicate", "settings.ple_replicate"),
    ("tuned", "max_num_seqs, max_model_len"),
])
def test_a_knob_written_in_the_launch_is_refused_naming_its_target(tmp_path, monkeypatch, key, says):
    why = _refused(tmp_path, monkeypatch, {f"recipes/{HIBRID}/recipe.yml": lambda d: d["launch"]["cluster"].update({key: 1})})
    assert says in why and "moved to" in why, why


def test_an_unsourced_figure_is_refused(tmp_path, monkeypatch):
    def unsourced(d):
        t = _target(d)
        t["source"] = {k.replace("kv_offload_gib, ", ""): v for k, v in t["source"].items()}
    why = _refused(tmp_path, monkeypatch, {f"recipes/{HIBRID}/recipe.yml": unsourced})
    assert "no source for kv_offload_gib" in why, why


# ── one home: the catalog's profile reads the matching target ───────────────────────────────────────

def test_the_reference_pairs_profile_carries_the_2x_gb10_targets_settings():
    t = recipes.library()[HIBRID].targets["2x-gb10"]
    p = ModelCatalog.load().get(HIBRID).profile(CLUSTER_MODE)
    assert p.tuned.stated == {k: t.settings[k] for k in ("max_num_seqs", "max_model_len", "max_num_batched_tokens",
                                                         "num_speculative_tokens")}
    assert p.tuned.source == t.source_of("max_num_seqs")
    assert (p.kv_cache_dtype, p.kv_cache_memory, p.ple_replicate) == ("fp8_e4m3", 28_000_000_000, False)
    assert p.unlit == ""


def test_defaults_for_the_pair_are_the_measured_tuned_setup(tmp_path):
    store = DesiredStore(str(tmp_path / "desired.json"), catalog=ModelCatalog.load())
    d = store.defaults_for(HIBRID)
    assert (d.max_num_seqs, d.max_model_len) == (6, 262_144)
    assert ModelCatalog.load().get(HIBRID).profile(CLUSTER_MODE).prefill_budget == 4096


def test_vllms_own_auto_kv_dtype_sends_no_flag():
    """A vLLM row that never named a KV dtype states `auto` — the launch still sends none (vLLM's own default)."""
    assert recipes.library()["qwen3.8-27b-dflash2"].targets["2x-gb10"].settings["kv_cache_dtype"] == "auto"
    assert ModelCatalog.load().get("qwen3.8-27b-dflash2").profile(CLUSTER_MODE).kv_cache_dtype is None


def test_a_deployment_whose_cards_match_no_target_gets_the_profile_unlit_and_its_start_refused():
    dep = current_deployment()
    tp4 = Target(accelerator("nvidia-sm121"), "linux/arm64", 4, source="test: four GB10s")
    doc = document(replace(dep, targets={**dep.targets, CLUSTER_MODE: tp4}))
    row = next(m for m in doc["models"] if m["id"] == HIBRID)
    assert "tuned" not in row["launch"]["cluster"]
    assert "no recipe target for nvidia-sm121 at TP=4" in row["launch"]["cluster"]["unlit"]
    c = ModelCatalog.from_dict(doc, targets={CLUSTER_MODE: tp4, "classic": "none here"})
    assert not c.error, c.error
    with pytest.raises(ValueError, match="no recipe target for nvidia-sm121 at TP=4"):
        c.choice(CLUSTER_MODE, HIBRID, estimated=True)
    store = DesiredStore("/nonexistent/desired.json", catalog=c)
    assert store.defaults_for(HIBRID).max_num_seqs is None, "no settings are offered for a shape nobody stated"


def test_target_for_is_the_one_resolver():
    r = recipes.library()[DENSE]
    assert recipes.target_for(r, accelerator="nvidia-sm121", tp=2).key == "2x-gb10"
    assert recipes.target_for(r, accelerator="nvidia-sm120", tp=1).key == "1x-rtx5090"
    assert recipes.target_for(r, accelerator="nvidia-sm121", tp=1) is None


# ── placement: runtime state, never a refusal ───────────────────────────────────────────────────────

def _pins(tmp_path: Path, said: str, code: int = 0) -> Path:
    d = tmp_path / "images"
    d.mkdir()
    (d / "build.sh").write_text(f"#!/bin/bash\necho '{said}'\nexit {code}\n")
    return d


def test_a_one_box_target_with_no_tested_settings_is_unlit_saying_so():
    r = recipes.library()[DENSE]
    t = r.targets["1x-rtx5090"]
    assert t.settings is None
    assert recipes.unlit(r, t, sources=library_sources()[DENSE]) == "no tested settings for 1 box"
    assert recipes.unlit(r, t, sources=library_sources()[DENSE]).kind == "untested"


def test_native_with_an_incomplete_pin_is_not_available_to_install_yet(tmp_path):
    r = recipes.library()[NATIVE]
    pins = _pins(tmp_path, "incomplete: BASE registry digest unknown (BASE_DIGEST=unknown)")
    why = recipes.unlit(r, r.targets["2x-gb10"], sources=library_sources()[NATIVE], pins_dir=pins)
    assert why.startswith("not available to install yet") and "BASE registry digest unknown" in why, why
    assert why.kind == "image_pin"


def test_native_with_a_complete_pin_and_sourced_weights_is_lit(tmp_path):
    r = recipes.library()[NATIVE]
    assert recipes.unlit(r, r.targets["2x-gb10"], sources=library_sources()[NATIVE],
                         pins_dir=_pins(tmp_path, "complete")) == ""


def test_a_checkout_without_the_pins_is_unlit_naming_them(tmp_path):
    r = recipes.library()[NATIVE]
    why = recipes.unlit(r, r.targets["2x-gb10"], sources=library_sources()[NATIVE], pins_dir=tmp_path / "none")
    assert why.startswith("not available to install yet") and "deploy/images/build.sh" in why, why
    assert why.kind == "image_pin"


def test_a_model_with_no_weights_source_is_unlit_naming_the_role(tmp_path):
    r = recipes.library()[HIBRID]
    why = recipes.unlit(r, r.targets["2x-gb10"], sources=library_sources()[HIBRID], pins_dir=_pins(tmp_path, "complete"))
    assert why.startswith("not available to install yet") and "no source to fetch its weights" in why, why
    assert why.kind == "no_source"


def test_a_target_is_never_unlit_for_its_box_count(tmp_path):
    """One-box targets are placed too (a recipe server on one box, applied by the gateway over its ssh): a complete
    target of either count is lit — no reason, no kind, for the number of boxes alone."""
    r = recipes.library()["qwen3.8-27b-tensorfold-nvfp4"]
    assert r.targets["1x-gb10"].boxes == 1
    assert recipes.unlit(r, r.targets["1x-gb10"], sources=library_sources()[r.model],
                         pins_dir=_pins(tmp_path, "complete")) == ""


# ── the refusals the review's mutants found unkilled (R4, R6, R7) and the limits no-default ─────────────────────────

def _twin_type(monkeypatch):
    """A second hardware type running the GB10's accelerator (`gb10twin`), so one recipe can state two targets of one
    shape — the shipped type library has one type per accelerator today, a new product of the same arch would not."""
    import dataclasses
    real = recipes._types()
    lib = {**real, "gb10twin": dataclasses.replace(real["gb10"], key="gb10twin")}
    monkeypatch.setattr(recipes, "_types", lambda: lib)


@pytest.mark.parametrize("where", ["library", "resolver"])
def test_two_targets_of_one_shape_are_refused(tmp_path, monkeypatch, where):
    """R4: two targets whose types run one accelerator at one TP — which settings would a Start get? Refused by the
    library check (at boot, before any deployment asks) and by the resolver itself."""
    _twin_type(monkeypatch)
    twin = lambda d: d["targets"].__setitem__("2x-gb10twin", {**d["targets"]["2x-gb10"], "type": "gb10twin"})
    if where == "library":
        why = _refused(tmp_path, monkeypatch, {f"recipes/{HIBRID}/recipe.yml": twin})
    else:
        lib = _library(tmp_path, monkeypatch, {f"recipes/{HIBRID}/recipe.yml": twin})
        r = recipes.load(lib / "recipes")[HIBRID]
        with pytest.raises(ValueError) as e:
            recipes.target_for(r, accelerator="nvidia-sm121", tp=2)
        why = str(e.value)
    assert "2x-gb10, 2x-gb10twin all run nvidia-sm121 at TP=2" in why and "one shape, one set of settings" in why, why


@pytest.mark.parametrize("model", [HIBRID, DENSE])
def test_estimated_true_on_a_measured_shape_is_refused(tmp_path, monkeypatch, model):
    """R6: a shape a measurement covers is stated as measured — `estimated: true` there would hide the measurement."""
    why = _refused(tmp_path, monkeypatch, {f"recipes/{model}/recipe.yml": lambda d: _target(d).update(estimated=True)})
    assert "estimated: true, but" in why and "is measured on" in why and "estimated must be false" in why, why


def _limits(model: str, **edit):
    def apply(d):
        row = next(m for m in d["models"] if m["id"] == model)
        for k, v in edit.items():
            if v is None:
                row["limits"].pop(k)
            else:
                row["limits"][k] = v
    return {"models.json": apply}


@pytest.mark.parametrize("edit, says", [
    ({"max_num_seqs": [8, 48]}, "settings.max_num_seqs 6 is outside qwen3.8-flash-next-hibrid48's own 8..48"),
    ({"max_num_seqs": [1, 4]}, "settings.max_num_seqs 6 is outside qwen3.8-flash-next-hibrid48's own 1..4"),
    ({"max_model_len": 131072}, "settings.max_model_len 262144 is past qwen3.8-flash-next-hibrid48's own window 131072"),
])
def test_seats_or_context_outside_the_models_limits_are_refused(tmp_path, monkeypatch, edit, says):
    """R7: the target's seats within the model's own max_num_seqs range, its context within its window."""
    why = _refused(tmp_path, monkeypatch, _limits(HIBRID, **edit))
    assert says in why, why


@pytest.mark.parametrize("missing", ["max_num_seqs", "max_model_len"])
def test_a_model_row_missing_a_limit_is_refused_naming_it(tmp_path, monkeypatch, missing):
    """No defaults: a row without its limit is refused naming the key — never checked against a stand-in range."""
    why = _refused(tmp_path, monkeypatch, _limits(HIBRID, **{missing: None}))
    assert f"limits.{missing}" in why and "models.json" in why, why


def test_a_model_row_with_no_limits_is_refused_naming_it(tmp_path, monkeypatch):
    def drop(d):
        next(m for m in d["models"] if m["id"] == HIBRID).pop("limits")
    why = _refused(tmp_path, monkeypatch, {"models.json": drop})
    assert "limits.max_num_seqs" in why and "models.json" in why, why


# ── one-box targets: a local node's knobs, its node build, placed like any other ───────────────────────────────────

TF27 = "qwen3.8-27b-tensorfold-nvfp4"


def _node_target(**settings) -> dict:
    """A one-box GB10 target of the TensorFold 27B — the shape its measurement covers (tensorfold × sm121 × 1)."""
    s = {k: None for k in recipes.NODE_KNOBS}
    s.update(max_num_seqs=8, max_model_len=131072, kv_cache_memory=60 * 2 ** 30)
    s.update(settings)
    return {"type": "gb10", "boxes": 1, "cards_per_box": 1, "link": None, "variant": None, "settings": s,
            "source": {", ".join(k for k, v in s.items() if v is not None): "a test"}, "estimated": False}


def _on_one_gb10(d, **settings):
    d["launch"] = {"node": {"build": "mia27b"}}
    d["targets"] = {"1x-gb10": _node_target(**settings)}


def test_the_node_knobs_are_a_local_launchs_movable_keys_and_its_parsers():
    from vllm_lb.fleet import MOVABLE, OPTIONAL_FIXED
    assert recipes.NODE_KNOBS == tuple(k for k in MOVABLE if k != "model") + OPTIONAL_FIXED


def test_a_one_box_target_states_the_node_knobs_and_its_recipe_names_the_node_build(tmp_path, monkeypatch):
    lib = _library(tmp_path, monkeypatch, {f"recipes/{TF27}/recipe.yml": _on_one_gb10})
    r = recipes.library(lib / "recipes")[TF27]
    assert (r.node_build, r.engine_of(r.targets["1x-gb10"]), r.build_of(r.targets["1x-gb10"])) == \
        ("mia27b", "tensorfold", "mia27b")
    assert "node" not in r.launch                          # not a ServingMode of the catalog's profiles


def test_a_one_box_target_with_settings_and_no_node_build_is_refused(tmp_path, monkeypatch):
    def no_build(d):
        _on_one_gb10(d)
        d["launch"] = {}
    why = _refused(tmp_path, monkeypatch, {f"recipes/{TF27}/recipe.yml": no_build})
    assert "launch.node" in why and "build" in why, why


def test_a_one_box_target_stating_a_cluster_knob_is_refused_naming_the_node_knobs(tmp_path, monkeypatch):
    def cluster_knob(d):
        _on_one_gb10(d)
        d["targets"]["1x-gb10"]["settings"]["num_speculative_tokens"] = 4
    why = _refused(tmp_path, monkeypatch, {f"recipes/{TF27}/recipe.yml": cluster_knob})
    assert "num_speculative_tokens" in why and "no knob of a one-box Start" in why, why


def test_a_node_knob_the_engine_does_not_read_must_be_null(tmp_path, monkeypatch):
    why = _refused(tmp_path, monkeypatch, {f"recipes/{TF27}/recipe.yml": lambda d: _on_one_gb10(d, gpu_memory_utilization=0.9)})
    assert "settings.gpu_memory_utilization must be null" in why and "tensorfold" in why, why


def test_a_tensorfold_node_target_names_its_pinned_pool(tmp_path, monkeypatch):
    why = _refused(tmp_path, monkeypatch, {f"recipes/{TF27}/recipe.yml": lambda d: _on_one_gb10(d, kv_cache_memory=None)})
    assert "settings.kv_cache_memory is null" in why and "tensorfold" in why, why


def test_parsers_on_an_engine_that_reads_none_are_refused(tmp_path, monkeypatch):
    why = _refused(tmp_path, monkeypatch, {f"recipes/{TF27}/recipe.yml": lambda d: _on_one_gb10(d, tool_call_parser="qwen3_xml")})
    assert "settings.tool_call_parser must be null" in why, why


def test_node_seats_past_the_models_limits_are_refused(tmp_path, monkeypatch):
    why = _refused(tmp_path, monkeypatch, {f"recipes/{TF27}/recipe.yml": lambda d: _on_one_gb10(d, max_num_seqs=9)})
    assert "settings.max_num_seqs 9 is outside" in why, why


def test_a_node_build_that_cannot_serve_the_architecture_is_refused(tmp_path, monkeypatch):
    def native(d):
        _on_one_gb10(d)
        d["launch"]["node"]["build"] = "native"
    why = _refused(tmp_path, monkeypatch, {f"recipes/{TF27}/recipe.yml": native})
    assert "cannot serve" in why and "Qwen3_5ForConditionalGeneration" in why, why


def test_a_one_box_target_is_placed_now(tmp_path, monkeypatch):
    """Check 5 lifted: a one-box target with tested settings, a complete pin and sourced checkpoints is lit."""
    lib = _library(tmp_path, monkeypatch, {f"recipes/{TF27}/recipe.yml": _on_one_gb10})
    r = recipes.library(lib / "recipes")[TF27]
    assert recipes.unlit(r, r.targets["1x-gb10"], sources=library_sources()[TF27],
                         pins_dir=_pins(tmp_path, "complete")) == ""
    assert not hasattr(recipes, "PLACED_BOXES")


def test_a_one_box_targets_pin_is_its_node_builds(tmp_path, monkeypatch):
    lib = _library(tmp_path, monkeypatch, {f"recipes/{TF27}/recipe.yml": _on_one_gb10})
    r = recipes.library(lib / "recipes")[TF27]
    d = tmp_path / "said"
    d.mkdir()
    (d / "build.sh").write_text('#!/bin/bash\n[[ "$1 $2 $3 $4" == "tensorfold mia27b nvidia-sm121 pin" ]] '
                                '&& echo complete || echo "incomplete: asked $*"\n')
    recipes.pin_problem.cache_clear()
    assert recipes.unlit(r, r.targets["1x-gb10"], sources=library_sources()[TF27], pins_dir=d) == ""


@pytest.mark.parametrize("knob", ["tool_call_parser", "reasoning_parser", "compute_type", "kv_cache_dtype"])
def test_a_named_setting_carrying_a_line_break_or_a_stray_character_is_refused_at_load(tmp_path, monkeypatch, knob):
    """A named knob is written into an env file (targets/<t>.env, a node's node.env): a newline in it would add lines
    (EDGE_NODE_IMAGE, COMPOSE_FILE…). Every string setting is a NAME, [A-Za-z0-9._-]+, refused naming file:key."""
    why = _refused(tmp_path, monkeypatch, {f"recipes/{TF27}/recipe.yml":
                                           lambda d: _on_one_gb10(d, **{knob: "x\nEDGE_NODE_IMAGE=evil:1"})})
    assert f"recipes/{TF27}/recipe.yml:" in why and f"settings.{knob}" in why and "[A-Za-z0-9._-]+" in why, why



_FLEET_DOC = ("model: {m}\nname: x\nversion: null\nversions: {{}}\nnode_engine: vllm\nnode_draft_checkpoint: false\nlaunch: {launch}\n"
              "overrides: {{}}\ntargets: {{}}\n")


def test_launch_fleet_true_is_data_the_fleet_files_server_entry_runs_it_and_no_serving_mode():
    r = recipes.parse("m", _FLEET_DOC.format(m="m", launch="{fleet: true}"), "f")
    assert r.fleet_launch is True
    assert dict(r.launch) == {} and not r.startable
    assert recipes.parse("m", _FLEET_DOC.format(m="m", launch="{classic: {}}"), "f").fleet_launch is False


@pytest.mark.parametrize("launch, says", [
    ("{fleet: false}", "launch.fleet: must be true (the fleet file's server entry runs it), got False"),
    ("{fleet: 'the fleet runs it'}", "launch.fleet: must be true (the fleet file's server entry runs it), got 'the"),
    ("{fleet: 1}", "launch.fleet: must be true (the fleet file's server entry runs it), got 1"),
    ("{fleet: null}", "launch.fleet: must be true (the fleet file's server entry runs it), got None"),
    ("{fleet: true, classic: {}}", "launch.fleet: the fleet file's server entry runs it, so the recipe states no "
                                   "launch of its own, got classic"),
    ("{fleet: true, node: {build: b}}", "launch.fleet: the fleet file's server entry runs it, so the recipe states "
                                        "no launch of its own, got node"),
    ("{fleet: true, cluster: {build: b}}", "launch.fleet: the fleet file's server entry runs it, so the recipe "
                                           "states no launch of its own, got cluster"),
])
def test_launch_fleet_is_refused_not_true_or_beside_another_launch(launch, says):
    with pytest.raises(ValueError, match=re.escape(says)):
        recipes.parse("m", _FLEET_DOC.format(m="m", launch=launch), "f")



_LAUNCH_DOC = ("model: m\nname: x\nversion: null\nversions: {{}}\nnode_engine: vllm\nnode_draft_checkpoint: false\nlaunch:\n  {mode}:\n"
               "    {key}: {value}\noverrides: {{}}\ntargets: {{}}\n")


@pytest.mark.parametrize("mode", ["classic", "cluster"])
@pytest.mark.parametrize("key", ["tool_call_parser", "reasoning_parser", "compute_type"])
@pytest.mark.parametrize("value", ['"qwen3\\nEDGE_NODE_IMAGE=evil:1"', '"a b"', '"x;y"'])
def test_a_parser_or_compute_type_in_any_launch_is_a_name_naming_file_and_key(mode, key, value):
    """One rule for every parser / compute-type string, wherever it is stated: a target's settings and every
    launch.<mode> alike (recipes._NAME) — refused naming file:line and the key."""
    with pytest.raises(ValueError, match=re.escape(f"launch.{mode}.{key}: must be a name, [A-Za-z0-9._-]+")):
        recipes.parse("m", _LAUNCH_DOC.format(mode=mode, key=key, value=value), "library/recipes/m/recipe.yml")


@pytest.mark.parametrize("value, read", [("qwen3_coder", "qwen3_coder"), ("''", "")])
def test_a_parser_name_in_a_launch_is_accepted_and_empty_is_the_profiles_none(value, read):
    r = recipes.parse("m", _LAUNCH_DOC.format(mode="classic", key="tool_call_parser", value=value), "f")
    assert r.launch["classic"]["tool_call_parser"] == read


def test_both_qwen4_recipes_serve_one_window_and_stream_count():
    """Qwen4 35B on the Strix Halo box (MLX) and on a GB10 (NVFP4) are two catalog rows — no checkpoint runs on both
    engines — but one load balancer offers them side by side: they keep one context window and stream count, so a
    client moved from one to the other never meets a smaller window."""
    lib = recipes.library()
    mlx = lib["qwen4-35b-a3b-tensorfold-mlx"].targets["1x-radeon8060s"].settings
    nv = lib["qwen4-35b-a3b-tensorfold-nvfp4"].targets["1x-gb10"].settings
    assert (mlx["max_model_len"], mlx["max_num_seqs"]) == (nv["max_model_len"], nv["max_num_seqs"]) == (131072, 4)


@pytest.mark.parametrize("uncensored, original, target", [
    ("qwen4-35b-a3b-uncensored-tensorfold-mlx", "qwen4-35b-a3b-tensorfold-mlx", "1x-radeon8060s"),
    ("qwen4-35b-a3b-uncensored-tensorfold-nvfp4", "qwen4-35b-a3b-tensorfold-nvfp4", "1x-gb10"),
    ("inkling-2-mini-derisked-tensorfold-nvfp4", "inkling-2-mini-tensorfold-nvfp4", "1x-gb10"),
])
def test_an_uncensored_model_stands_beside_its_original_never_in_its_place(uncensored, original, target):
    """The operator, 2026-12-15: the uncensored models are set up ALONGSIDE the originals. Each is a model of its own —
    its own served name, so no request for the original is ever answered by it — launched exactly as its original is."""
    rows = {m["id"]: m for m in catalog_mod.document()["models"]}
    assert rows[uncensored]["served_name"] != rows[original]["served_name"]
    assert rows[uncensored]["path"] != rows[original]["path"]
    lib = recipes.library()
    assert lib[uncensored].launch == lib[original].launch
    assert lib[uncensored].targets[target].settings == lib[original].targets[target].settings
    assert lib[original].targets[target].variant is None


# ── versions: one recipe, several weights (operator, 2026-12-15) ─────────────────────────────────────

MLX, MLX_UNC = "qwen4-35b-a3b-tensorfold-mlx", "qwen4-35b-a3b-uncensored-tensorfold-mlx"


def test_one_recipe_launches_every_version_at_the_settings_it_states_once():
    lib = recipes.library()
    assert (lib[MLX].version, lib[MLX].base, lib[MLX].name) == ("Original", MLX, "qwen4-tf")
    assert (lib[MLX_UNC].version, lib[MLX_UNC].base, lib[MLX_UNC].name) == ("Uncensored", MLX, "qwen4-unc-tf")
    assert lib[MLX_UNC].targets is lib[MLX].targets and lib[MLX_UNC].launch is lib[MLX].launch
    assert lib[DENSE].version is None and lib[DENSE].base == DENSE and not lib[DENSE].versions


def test_a_version_says_its_weights_file_name():
    rows = {m["id"]: m for m in json.loads((LIBRARY_DIR / "models.json").read_text())["models"]}
    assert recipes.weights_file(rows[MLX]) == "Qwen4-35B-A3B-4bit"
    assert recipes.weights_file(rows[MLX_UNC]) == "Qwen4-35B-A3B-Uncensored-MLX-4bit"
    assert recipes.weights_file({"sources": {"weights": None}}) is None


@pytest.mark.parametrize("edit, said", [
    (lambda d: d.update(version=None), "state it exactly when `versions` names others"),
    (lambda d: d.update(versions={}), "state it exactly when `versions` names others"),
    (lambda d: d["versions"][MLX_UNC].update(label="Original"), f"'Original' is already {MLX}'s"),
    (lambda d: d["versions"][MLX_UNC].update(name="qwen4-tf"), f"'qwen4-tf' is already {MLX}'s"),
    (lambda d: d["versions"][MLX_UNC].update(label="a\nb"), "must be a short label"),
    (lambda d: d["versions"][MLX_UNC].update(settings={}), "unknown key"),
    (lambda d: d["versions"].update({MLX: {"label": "X", "name": "x"}}), "is the recipe's own model"),
    (lambda d: d["versions"].update({"nope": {"label": "X", "name": "x"}}), "'nope' is in no library/models.json row"),
    (lambda d: d["versions"].update({DENSE: {"label": "X", "name": "x"}}), "a model is launched by one recipe"),
], ids=["unlabelled", "label-alone", "label-twice", "name-twice", "label-line", "own-settings", "itself", "unknown", "two-recipes"])
def test_a_broken_version_is_refused_naming_it(tmp_path, monkeypatch, edit, said):
    assert said in _refused(tmp_path, monkeypatch, {f"recipes/{MLX}/recipe.yml": edit})


def test_a_version_not_measured_is_refused_never_called_measured(tmp_path, monkeypatch):
    def unmeasure(doc):
        doc["measurements"] = [m for m in doc["measurements"] if m["model"] != MLX_UNC]
    why = _refused(tmp_path, monkeypatch, {"measurements.json": unmeasure})
    assert f"no measurement of {MLX_UNC} covers" in why, why


def test_a_recipe_with_versions_states_its_other_weights_once_as_versions_never_also_as_a_variant():
    """ONE PLACE PER WEIGHTS FILE (architecture review 2026-12-16): the uncensored Inkling was both a recipe version and
    the original's `@uncensored` variant, and the two behaved apart (their windows, their names). A model that has
    versions has no variant."""
    from vllm_lb import recipes
    from vllm_lb.catalog import library_sources
    sources = library_sources()
    both = [r.model for r in recipes.library().values() if r.versions or r.version_of
            if r.model in sources and any(sources[r.model].variants.values())]
    assert both == []
