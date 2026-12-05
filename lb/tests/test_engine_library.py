"""THE ENGINE LIBRARY (vllm_lb/library/engines/<engine>.yml, read by vllm_lb/engine_library.py): what each server
software SERVES — checkpoint formats, model architectures, quant formats — as data with sources. Its behaviour stays
code (catalog.ENGINE_REFUSES, fleet.NodeEngine, engine_metrics); this is the half the resolver checks a model
against before it asks for an image (docs/design/engines.md, "Resolution at Start")."""
from __future__ import annotations

from pathlib import Path

import pytest

from vllm_lb.catalog import CLUSTER_ENGINES, NODE_ENGINES
from vllm_lb.engine_library import ENGINES_DIR, engine, engines, load_engines, model_problem
from vllm_lb.images import build_of, images


def test_every_engine_the_catalog_and_the_fleet_name_has_a_capability_file():
    assert set(engines()) == set(CLUSTER_ENGINES) | set(NODE_ENGINES)


def test_every_fact_names_its_source():
    for e in engines().values():
        if e.capabilities is None:
            continue
        for f in (e.capabilities.formats, e.capabilities.architectures, e.capabilities.quant_formats):
            assert len(f.source) >= 20, (e.key, f)


def test_an_engine_with_builds_states_what_it_serves_per_build_and_an_engine_without_on_itself():
    """vLLM, SGLang and TensorFold have an image matrix: each BUILD states what it serves (library/images). A node
    engine whose image is the fleet file's (faster-whisper, NeMo) has no build to state it on: its own file does."""
    for key, e in engines().items():
        assert (e.capabilities is None) == (key in images()), key


def test_an_engine_with_builds_refuses_a_model_check_naming_its_builds():
    why = model_problem(engine("vllm"), fmt="hf", architectures=("Qwen3_5ForConditionalGeneration",),
                        quant_format="modelopt_mixed")
    assert "build" in why and "library/images/vllm.yml" in why, why


@pytest.mark.parametrize("key", ["formats", "architectures", "quant_formats"])
def test_a_capability_stated_on_an_engine_with_builds_is_refused_naming_its_new_place(tmp_path: Path, key):
    text = (ENGINES_DIR / "sglang.yml").read_text().replace(
        "facts:\n", f'facts:\n  {key}: {{value: [hf], source: "moved to its builds since 2026-12-03"}}\n', 1)
    (tmp_path / "sglang.yml").write_text(text)
    with pytest.raises(ValueError) as e:
        load_engines(tmp_path)
    said = str(e.value)
    assert "sglang.yml" in said and key in said and "library/images/sglang.yml" in said and "builds" in said, said


def test_a_model_of_an_architecture_the_engine_serves_passes():
    assert model_problem(build_of("vllm", "fleet"), fmt="hf", architectures=("Qwen3_5ForConditionalGeneration",),
                         quant_format="modelopt_mixed") == ""


def test_an_architecture_the_engine_never_served_is_a_refusal_naming_both():
    why = model_problem(build_of("sglang", "fleet.4"), fmt="hf", architectures=("DeepseekV4ForCausalLM",),
                        quant_format="modelopt_mixed")
    assert "DeepseekV4ForCausalLM" in why and "sglang" in why


def test_a_quant_format_the_engine_has_no_method_for_is_a_refusal():
    why = model_problem(build_of("tensorfold", "native"), fmt="hf", architectures=("Qwen4ExpForConditionalGeneration",),
                        quant_format="compressed-tensors")
    assert "compressed-tensors" in why and "tensorfold" in why


def test_a_checkpoint_format_the_engine_cannot_load_is_a_refusal():
    why = model_problem(engine("faster-whisper"), fmt="hf", architectures=("WhisperForConditionalGeneration",),
                        quant_format="none")
    assert "hf" in why and "ctranslate2" in why


def test_a_format_with_no_architectures_is_checked_by_its_format_alone():
    """A CTranslate2 conversion names no architecture: the engine's own file says the format is what it is checked
    against (its `architectures` is an empty list WITH that source) — not an unknown waved through."""
    assert model_problem(engine("faster-whisper"), fmt="ctranslate2", architectures=(), quant_format="none") == ""


def test_unknown_architectures_of_an_hf_model_are_a_refusal_naming_the_tool():
    """A model whose config.json was never read cannot be checked: refused, naming how to read it — never passed."""
    why = model_problem(build_of("vllm", "fleet"), fmt="hf", architectures=None, quant_format="modelopt")
    assert "architectures" in why and "model_facts" in why


GOOD = (ENGINES_DIR / "faster-whisper.yml").read_text()


@pytest.mark.parametrize("broken, says", [
    (GOOD + "colour: green\n", "colour"),
    (GOOD.replace("formats: {value: [ctranslate2]", "formats: {value: [CT2 Folder]"), "formats"),
    (GOOD.replace("quant_formats: {value: [none], source: ", "quant_formats: {value: [none], origin: "), "source"),
    (GOOD.replace("  quant_formats:", "  quant_formatz:"), "quant_format"),
])
def test_a_broken_engine_file_is_refused_naming_file_and_value(tmp_path: Path, broken, says):
    assert broken != GOOD
    (tmp_path / "faster-whisper.yml").write_text(broken)
    with pytest.raises(ValueError) as e:
        load_engines(tmp_path)
    assert "faster-whisper.yml" in str(e.value) and says in str(e.value)


def test_an_unknown_engine_is_refused_naming_the_ones_there_are():
    with pytest.raises(ValueError) as e:
        engine("llama.cpp")
    for known in engines():
        assert known in str(e.value)


def test_sglang_states_its_disk_tiers_page_and_ram_factor_with_their_sources():
    tier = engine("sglang").tier
    assert (tier["tier_page"].value, tier["tier_ram_factor"].value, tier["tier_host_reserve_gib"].value) == (64, 1.32, 10)
    assert all(len(f.source) >= 20 for f in tier.values())


@pytest.mark.parametrize("key", ["tier_page", "tier_ram_factor", "tier_host_reserve_gib"])
def test_a_tier_figure_an_engine_does_not_state_is_refused_naming_it(key):
    with pytest.raises(ValueError, match=f"vllm.*{key}"):
        engine("vllm").tier_fact(key)


def test_every_build_says_whether_its_models_listing_states_the_window():
    """WHERE a server states the context window it serves (`window_in_models`) — a BUILD's fact since 2026-12-03
    (capabilities.py; a build-less node engine states it on its engine): vLLM's and SGLang's /v1/models carry
    `max_model_len`; TensorFold's native server lists ids only (2026-11: the gateway's data[0].max_model_len was null
    while it served, and fullclaudevllm refused every session) — so its window is the one it was LAUNCHED with
    (served_window.py)."""
    from vllm_lb.images import images
    m = images()
    assert all(b.capabilities.window_in_models.value is True for b in m["vllm"].builds.values())
    assert all(b.capabilities.window_in_models.value is True for b in m["sglang"].builds.values())
    assert m["tensorfold"].builds["native"].capabilities.window_in_models.value is False
    facts = [b.capabilities.window_in_models for e in m.values() for b in e.builds.values()]
    facts += [e.capabilities.window_in_models for e in engines().values() if e.capabilities is not None]
    for f in facts:
        assert len(f.source) >= 20, f
    b = m["tensorfold"].builds["native"]
    assert b.capabilities.view()["window_in_models"]["source"] == b.capabilities.window_in_models.source
