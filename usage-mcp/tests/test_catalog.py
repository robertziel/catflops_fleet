"""The recorded configuration, read from the fleet's own model library (lb/vllm_lb/library)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from usage_mcp import catalog as catalog_mod
from usage_mcp.readonly import ReadOnlyViolation, Sources, SourceUnavailable


def test_the_real_catalog_loads_and_names_its_engines(src: Sources):
    doc = catalog_mod.load(src)
    engines = catalog_mod.engines(doc)
    assert engines, doc.keys()
    assert set(engines.values()) <= {"vllm", "sglang", "tensorfold"}, engines
    assert any(v == "sglang" for v in engines.values()), engines
    assert any(v == "vllm" for v in engines.values()), engines


def test_every_catalog_entry_shapes_without_losing_the_calibration(src: Sources):
    entries = catalog_mod.index(catalog_mod.load(src))
    assert len(entries) >= 4, sorted(entries)
    calibrated = 0
    for name, entry in entries.items():
        shaped = catalog_mod.shape_one(entry)
        assert shaped["id"] == name
        assert shaped["engine"] in ("vllm", "sglang", "tensorfold")
        assert shaped["limits"]["max_model_len"], name
        if shaped["memory"]["calibration"]:
            calibrated += 1
            assert shaped["memory"]["kv_bytes_per_token"], name
    assert calibrated >= 2, "the catalog records calibration runs; none survived the shaping"


def test_exactly_one_entry_is_the_cluster_default(src: Sources):
    entries = catalog_mod.index(catalog_mod.load(src))
    defaults = [catalog_mod.shape_one(e)["id"] for e in entries.values()
                if catalog_mod.shape_one(e)["is_cluster_default"]]
    assert len(defaults) == 1, defaults


def test_the_sglang_entry_carries_its_engine_arguments(src: Sources):
    entries = catalog_mod.index(catalog_mod.load(src))
    sglang = [catalog_mod.shape_one(e) for e in entries.values()
              if catalog_mod.shape_one(e)["engine"] == "sglang"]
    assert sglang, sorted(entries)
    one = sglang[0]
    assert one["launch"]["build"], one          # the image is per deployment: /lb/status resolves it
    assert one["launch"]["num_speculative_tokens"], one


def test_the_live_block_picks_only_configuration_keys(real_status: dict):
    shaped = catalog_mod.shape_live(real_status["server"])
    assert shaped["loaded_model_choice"] == "qwen3.8-27b-sglang-dflash2"
    assert shaped["effective"]["max_num_seqs"] == 16
    assert shaped["effective"]["generation"] == 123
    assert shaped["defaults"] and shaped["limits"] and shaped["recommended"]
    for block in ("effective", "desired", "defaults", "recommended", "limits"):
        extra = set(shaped[block]) - set(catalog_mod._LIVE_KEYS)
        assert not extra, (block, extra)


def test_the_live_block_is_none_when_the_lb_said_nothing():
    assert catalog_mod.shape_live(None) is None
    assert catalog_mod.shape_live({}) is None


def test_the_catalog_is_not_reachable_outside_the_roots(src: Sources, state_dir):
    import dataclasses
    elsewhere = dataclasses.replace(src, catalog=state_dir.parent / ".env")
    # The catalog path itself is allowlisted by identity, so a repointed catalog is read - what is
    # structural is that it must still be JSON a model catalog, and nothing else is reachable.
    with pytest.raises(SourceUnavailable):
        catalog_mod.load(elsewhere)
    with pytest.raises(ReadOnlyViolation):
        from usage_mcp import readonly
        readonly.read_text(state_dir.parent / ".env", src)


def test_a_non_catalog_json_is_refused(src: Sources, tmp_path):
    import dataclasses
    bogus = tmp_path / "library"
    bogus.mkdir()
    for name in ("models.json", "measurements.json"):
        (bogus / name).write_text(json.dumps({"not": "a catalog"}))
    (bogus / "recipes" / "x").mkdir(parents=True)
    (bogus / "recipes" / "x" / "recipe.yml").write_text("not: a recipe\n")
    with pytest.raises(SourceUnavailable):
        catalog_mod.load(dataclasses.replace(src, catalog=bogus, recipes=bogus / "recipes"))


def test_the_retired_catalog_env_is_refused_naming_its_replacement():
    with pytest.raises(ValueError, match="USAGE_MCP_LIBRARY"):
        Sources.from_env({"USAGE_MCP_CATALOG": "/catalog.json"})


def test_the_live_blocks_of_several_servers_are_by_name(real_status: dict):
    """`model_configuration` read the one-server view only: with several servers it said nothing was loaded."""
    doc = json.loads(json.dumps(real_status))
    pair = doc["server"]
    doc["servers"] = {"pair": pair, "gui": {**pair, "state": "off", "loaded_model": None}}
    doc["server"] = {"configured": False, "servers": ["pair", "gui"]}
    got = catalog_mod.shape_live_servers(doc)
    assert set(got) == {"pair", "gui"}
    assert got["pair"]["loaded_model_choice"] == "qwen3.8-27b-sglang-dflash2" and got["gui"]["loaded_model_choice"] is None
    assert catalog_mod.shape_live_servers({}) == {} and catalog_mod.shape_live_servers(None) == {}


def test_the_recipes_are_read_from_the_recipe_directory_with_their_targets(catalog_path, tmp_path):
    """The LB's recipes are library/recipes/<model-id>/recipe.yml (recipes.json gone 2026-12-03, a directory a recipe
    since 2026-12-04): each model's launch
    comes from its recipe, and its per-hardware settings from the recipe's targets — read here, never re-derived."""
    import dataclasses
    src = dataclasses.replace(Sources.from_env({"USAGE_MCP_RECIPES": str(catalog_path / "recipes")}),
                              state_dir=tmp_path, catalog=catalog_path)
    assert not (catalog_path / "recipes.json").exists()
    entries = catalog_mod.index(catalog_mod.load(src))
    hibrid = catalog_mod.shape_one(entries["qwen3.8-flash-next-hibrid48"])
    assert hibrid["launch"]["build"] == "fleet" and hibrid["is_cluster_default"] is True
    pair = hibrid["targets"]["2x-gb10"]
    assert (pair["boxes"], pair["estimated"]) == (2, False)
    assert pair["settings"]["max_num_seqs"] == 6 and pair["settings"]["kv_cache_dtype"] == "fp8_e4m3"
    assert catalog_mod.shape_one(entries["mai-ui-2b"])["targets"] == {}, "a node-only model states no target"
    mai = catalog_mod.index(catalog_mod.load(src))["mai-ui-2b"]
    assert mai["launch"] == {} and mai["fleet_launch"] is True, \
        "launch.fleet: true (the fleet file's server entry runs it) is shown beside the launch, never a serving mode"


def test_a_flat_recipe_file_is_refused_as_the_lb_refuses_it(src: Sources, catalog_path, tmp_path):
    import dataclasses
    import shutil
    lib = tmp_path / "library"
    shutil.copytree(catalog_path, lib)
    shutil.copy(lib / "recipes" / "mai-ui-2b" / "recipe.yml", lib / "recipes" / "mai-ui-2b.yml")
    with pytest.raises(SourceUnavailable, match="retired flat recipe"):
        catalog_mod.load(dataclasses.replace(src, catalog=lib, recipes=lib / "recipes"))


def test_the_recipes_are_read_from_the_named_recipes_root_not_the_librarys_copy(src, tmp_path):
    """A recipes root of its own (USAGE_MCP_RECIPES): its recipes are the ones read; the library's shipped copy is
    not consulted."""
    import dataclasses
    import shutil
    own = tmp_path / "own-recipes"
    shutil.copytree(Path(src.catalog) / "recipes" / "mai-ui-2b", own / "mai-ui-2b")
    rows = catalog_mod.load(dataclasses.replace(src, recipes=own))
    launched = {r["id"] for r in rows["models"] if r.get("fleet_launch") or r["launch"]}
    assert launched == {"mai-ui-2b"}
    with pytest.raises(SourceUnavailable, match="own-empty holds no recipe"):
        (tmp_path / "own-empty").mkdir()
        catalog_mod.load(dataclasses.replace(src, recipes=tmp_path / "own-empty"))
