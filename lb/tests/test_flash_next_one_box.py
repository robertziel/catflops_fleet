"""QWEN3.8 FLASH NEXT ON ONE GB10, UNCENSORED ONLY (recipe qwen3.8-flash-next-fp4-abliterated-tensorfold, build flashnext1):
the MiaAI-Lab single-DGX-Spark recipe serving lflare's abliterated edit of the model. The operator shipped this
checkpoint alone: the recipe has no `versions`, and the NVIDIA original is no model of the library (it was never measured
here). What these hold: the recipe resolves to the build's image on one GB10, the target is installable (its image pin
complete, the checkpoint sourced: never "not available to install yet"), it fetches and launches ITS OWN checkpoint — only
the 56 files that make it, not the uploader's measurements/ folder — the image names its prompt cache, and what the recipe
publishes but this fleet has not measured is marked estimated, never a measurement.
"""
from __future__ import annotations

import pytest

from tests.test_local_recipe import IMAGE_ID, library, parse_fleet, text, validate_launch  # noqa: F401 (library: a fixture)
from vllm_lb import recipes
from vllm_lb.catalog import document, library_sources

MODEL = "qwen3.8-flash-next-fp4-abliterated-tensorfold"
IMAGE = "tensorfold-flashnext1:v1.2.7-93a2e93-2d53e041c157-fleet.2"


def _recipe():
    return recipes.library()[MODEL]


def test_the_recipe_is_the_uncensored_models_own_with_no_versions_and_no_original_model():
    r = _recipe()
    assert (r.model, r.version, dict(r.versions)) == (MODEL, None, {})
    ids = {m["id"] for m in document()["models"]}
    assert "qwen3.8-flash-next-fp4-tensorfold" not in ids, "the Original checkpoint is not offered: it was not measured"
    assert "qwen3.8-flash-next-fp4-tensorfold" not in recipes.library()


def test_it_resolves_to_the_flashnext1_image_on_one_gb10():
    recipes.pin_problem.cache_clear()
    r = _recipe()
    assert r.node_build == "flashnext1"
    assert recipes.image_tag(r, r.targets["1x-gb10"]) == IMAGE


def test_it_is_installable_not_awaiting_a_pin_or_a_source():
    recipes.pin_problem.cache_clear()
    r = _recipe()
    assert recipes.unlit(r, r.targets["1x-gb10"], sources=library_sources()[MODEL]) == ""


def test_it_has_its_own_checkpoint_and_fetches_only_the_files_that_make_it():
    unc = library_sources()[MODEL].weights
    assert (unc.repo, unc.revision) == ("lflare/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD-Abliterated",
                                        "8d96cc1d2641b32a680a51a2a9894b45fb2ba30f")
    assert len(unc.files) == 56 and not [f for f in unc.files if f.startswith("measurements/")]
    row = {m["id"]: m for m in document()["models"]}[MODEL]
    assert row["label"] == "Qwen3.8 Flash-Next Uncensored (one box) · TensorFold · MTP"
    assert row["served_name"] == "Qwen3.8-Flash-Next-Uncensored"


def test_the_target_is_measured_at_two_streams_of_131072_and_names_the_publishers_setting_as_theirs():
    t = _recipe().targets["1x-gb10"]
    assert t.estimated is False
    assert (t.settings["max_model_len"], t.settings["max_num_seqs"]) == (131072, 2)
    assert t.settings["kv_cache_memory"] == 6 * 1024 ** 3          # 2 x the measured 2.64 GiB = 5.28, whole GiB up
    assert "MEASURED" in t.source["kv_cache_memory"] and "2.64 GiB" in t.source["kv_cache_memory"]
    assert "TENSORFOLD_KV_POOL_GIB appears nowhere" in t.source["kv_cache_memory"]
    said = t.source["max_num_seqs, max_model_len"]
    assert "The PUBLISHER's own setting, not run here" in said and "PARALLEL 5" in said
    assert "FIVE STREAMS AND A 262,144-TOKEN TEXT WERE NOT MEASURED" in said
    assert "122,507 tokens needs 2,316 MiB and is NOT kept" in said and "59.8 s" in said


def test_the_engine_memory_is_a_careful_estimate_from_one_run_beside_the_stream_pool():
    import json
    from pathlib import Path
    import vllm_lb
    rows = json.loads((Path(vllm_lb.__file__).parent / "library/measurements.json").read_text())["measurements"]
    m = next(r for r in rows if r["model"] == MODEL)
    assert (m["engine_memory"]["gib"], m["engine_memory"]["max_num_seqs"]) == (79.5, 2)
    assert m["covers"] == [{"engine": "tensorfold", "accelerator": "nvidia-sm121", "tp": 1}]
    said = m["engine_memory"]["source"]
    assert "A CAREFUL ESTIMATE from this one run, not a measurement" in said and "between 83 and 90 GiB" in said
    assert "RUN OF THE SHIPPED IMAGE, 2026-12-20" in said and "99d5a7f36110" in said and "loaded in 53.6 s" in said
    assert "the box lost 80 to 85 GiB against the 85.5 planned" in said and "not a measured engine figure" in said
    assert "To be settled" not in said


def test_the_checkpoint_is_stated_served_on_one_dgx_spark_with_nothing_claimed_beyond_it():
    row = {m["id"]: m for m in document()["models"]}[MODEL]
    said = row["chat"]["source"]
    assert "77.82 GiB" in said and "451.6 s" in said
    assert "BF16 vision tower" in row["vision"]["source"]
    assert "Refusals, quality and speed are NOT measured" not in said
    for measured in ("30 of 30 correct", "0 flat refusals in both", "2 empty replies with thinking on",
                     "ESTIMATED from each reply's first 110 characters", "38,124-token prompt was found"):
        assert measured in said, measured
    assert "does not flatly refuse but does not answer everything" in said          # not refusing is not answering all
    assert "NOT MEASURED: five streams at once, a 262,144-token text, any quality benchmark" in said
    assert "prose 20.7 tok/s" in said and "code 39.4 tok/s" in said and "the publisher states 55.6 and 110.5" in said
    assert "122,514-token prompt" in said and "30 of 30 correct at two requests at once" in said


def test_the_models_limits_are_the_measured_window_and_seats_and_a_start_above_them_is_refused_naming_the_limit(library):
    """The engine ignores the pool figure and allocates by --parallel x --context (about 10.6 GiB at 2 x 262,144), and
    engine_memory was measured at 131,072 only: the model's limits (the validators a Start's launch passes: `_figures`)
    are 131,072 and 1..2, not the native 262,144 and the publisher's 5."""
    server = parse_fleet(text().replace("recipe: qwen3.8-27b-tensorfold-nvfp4", f"recipe: {MODEL}"), "fleet.yml").servers["tf"]
    assert (server.launch.max_model_len, server.launch.max_num_seqs) == (131072, 2)
    for window, seats in ((131072, 2), (131072, 1)):
        got = validate_launch(server, {"image": IMAGE_ID, "max_model_len": window, "max_num_seqs": seats})
        assert (got.max_model_len, got.max_num_seqs) == (window, seats)
    for window, seats in ((262144, 2), (262144, 1)):
        with pytest.raises(ValueError, match=r"max_model_len must be a whole number of tokens up to .*131,072"):
            validate_launch(server, {"image": IMAGE_ID, "max_model_len": window, "max_num_seqs": seats})
    with pytest.raises(ValueError, match=r"max_num_seqs must be a whole number in .*1\.\.2"):
        validate_launch(server, {"image": IMAGE_ID, "max_model_len": 131072, "max_num_seqs": 3})


def test_the_start_needs_the_pool_plus_the_engine_plus_the_17_gib_reserve_and_fits_a_generic_box():
    """6 (kv_cache_memory) + 79.5 (engine_memory) + 17 (the image's startup reserve, the largest of the builds serving
    the architecture) = 102.5 GiB, read from the files, against a GB10 box's pool."""
    import json
    from pathlib import Path
    import vllm_lb
    from vllm_lb import recipe_dirs
    from vllm_lb.fleet import ENGINES, _model, recipe_launch
    from vllm_lb.hardware import types
    t = _recipe().targets["1x-gb10"]
    rows = json.loads((Path(vllm_lb.__file__).parent / "library/measurements.json").read_text())["measurements"]
    engine_gib = next(r for r in rows if r["model"] == MODEL)["engine_memory"]["gib"]
    expected = t.settings["kv_cache_memory"] / 1024 ** 3 + engine_gib + 17
    assert expected == 102.5
    model = _model("t", MODEL, recipe_dirs._catalog(), store=True)
    launch = recipe_launch("t", _recipe(), "1x-gb10", model)[0]
    need, why = ENGINES["tensorfold"].start_need_gib(model, types()["gb10"], launch)
    assert need == pytest.approx(102.5), why


def test_the_gateways_live_check_refuses_a_box_with_99_4_gib_available_naming_102_5_and_takes_102_5(library):
    """The run began with 99.4 GiB available on the box and the start's need is what the box loses, so a box that
    reports less than the need is refused (the engine would refuse itself and restart), and one that reports it is not."""
    from vllm_lb.fleet import start_memory_problem
    server = parse_fleet(text().replace("recipe: qwen3.8-27b-tensorfold-nvfp4", f"recipe: {MODEL}"), "fleet.yml").servers["tf"]
    total_mb = 128 * 1024

    def sample(available_gib):
        return {"ram_total_mb": total_mb, "ram_used_mb": total_mb - round(available_gib * 1024), "age_s": 1.0}

    why = start_memory_problem(server, {"image": IMAGE_ID}, sample(99.4))
    assert "102.5 GiB" in why and "99.4 GiB available" in why, why
    assert start_memory_problem(server, {"image": IMAGE_ID}, sample(102.5)) == ""
