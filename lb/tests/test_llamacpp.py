"""LLAMA.CPP, a node engine (fleet.LlamacppEngine; library/engines/llamacpp.yml, library/images/llamacpp.yml): the server
that runs a GGUF checkpoint where no other engine of this fleet runs the model (a Radeon 8060S: SGLang refuses ROCm).
Here it answers `POST /v1/systemone` for a decision model. This module pins what the gateway reads of it:

  * its `/metrics` (`--metrics`): the `llamacpp:` family, in the format tools/server/server-task.cpp `to_metrics` writes
    (tests/fixtures/llamacpp-metrics-b13409-vulkan-2026-12-17.txt is a real scrape of a b13409 Vulkan server
    answering a decision request: 25 names, one slot busy), normalised to the canonical keys;
    a figure it never writes is null with its reason;
  * its stats check (`stats_check --task decision`): `running`, `waiting`, `prompt_tokens_total`;
  * its priority: the decision endpoint refuses a `priority` field, so an `X-Priority` is refused for it, never forwarded;
  * its launch: window per slot, seats, one batch.
"""
from __future__ import annotations

import io
from pathlib import Path

import pytest

from vllm_lb import engine_metrics, stats_check
from vllm_lb.router import priority_refusal

FIXTURE = Path(__file__).parent / "fixtures" / "llamacpp-metrics-b13409-vulkan-2026-12-17.txt"
TEXT = FIXTURE.read_text()


def check(text, task=None):
    out = io.StringIO()
    return stats_check.check(text, None, out, task), out.getvalue()


def test_the_scrape_is_the_llamacpp_vocabulary():
    assert engine_metrics.ENGINE_LLAMACPP == "llamacpp"
    assert engine_metrics.engine_of(TEXT) == "llamacpp"
    assert engine_metrics.ENGINE_TASKS["llamacpp"] == ("decision",)


def test_the_families_it_writes_reach_the_canonical_keys():
    s = engine_metrics.parse_metrics(TEXT)
    assert s["engine"] == "llamacpp"
    assert (s["running"], s["waiting"]) == (1, 0), "requests_processing, requests_deferred"
    assert s["prompt_tokens_total"] == 77815 and s["gen_tokens_total"] == 0


def test_every_other_key_is_null_never_a_zero():
    s = engine_metrics.parse_metrics(TEXT)
    read = {"running", "waiting", "prompt_tokens_total", "gen_tokens_total", "engine"}
    assert {k: v for k, v in s.items() if k not in read and v is not None} == {}


def test_every_unread_key_has_its_reason_and_a_finished_counter_is_said_missing():
    unavailable = engine_metrics.LLAMACPP_UNAVAILABLE
    s = engine_metrics.parse_metrics(TEXT)
    assert {k for k, v in s.items() if v is None} <= set(unavailable)
    assert "finished" in unavailable["requests_finished_total"], "no counter of finished requests: said, not invented"


def test_a_family_it_does_not_write_costs_its_own_key_only():
    text = "\n".join(l for l in TEXT.splitlines() if "prompt_tokens_total" not in l)
    s = engine_metrics.parse_metrics(text)
    assert s["prompt_tokens_total"] is None and s["running"] == 1


def test_a_garbled_line_costs_its_key_and_not_the_scrape():
    s = engine_metrics.parse_metrics(TEXT.replace("llamacpp:requests_processing 1", "llamacpp:requests_processing x"))
    assert s["running"] is None and s["waiting"] == 0 and s["prompt_tokens_total"] == 77815


def test_the_decision_stats_check_passes_a_server_that_gives_its_figures():
    code, said = check(TEXT, "decision")
    assert code == 0 and "engine: llamacpp (decision)" in said and "prompt_tokens_total: 77815" in said, said
    assert check(TEXT)[0] == 0, "with no task: the engine's first, decision"


def test_it_fails_a_server_that_does_not_and_names_the_key():
    text = "\n".join(l for l in TEXT.splitlines() if "requests_deferred" not in l)
    code, said = check(text, "decision")
    assert code == 1 and "waiting: null" in said, said


def test_it_answers_no_chat_so_a_chat_check_of_it_is_refused():
    code, said = check(TEXT, "chat")
    assert code == 2 and "llamacpp answers decision, not chat" in said


def test_an_integer_priority_is_refused_for_it_never_forwarded_to_be_dropped():
    why = priority_refusal("llamacpp")
    assert "llama.cpp" in why and "priority" in why and "unsupported" in why
    assert priority_refusal("vllm") == ""


def test_the_engine_is_a_node_engine_and_a_catalog_word():
    from vllm_lb.catalog import NODE_ENGINES
    from vllm_lb.fleet import ENGINES
    assert "llamacpp" in NODE_ENGINES and ENGINES["llamacpp"].name == "llamacpp"


def test_the_backend_that_runs_a_recipe_node_is_named_by_its_models_node_engine():
    """A one-box recipe server is no cluster: its engine is the catalog row's `node_engine` (what the proxy asks to
    refuse an X-Priority the engine would drop)."""
    from vllm_lb.catalog import ModelCatalog
    from vllm_lb.proxy import effective_engine
    cat = ModelCatalog.load()
    row = "nemotron-3.5-decision-8b-q8-gguf"
    view = {"effective": {"model_choice": row}}
    assert effective_engine(view, cat) == "llamacpp"
    assert effective_engine({"effective": {"model_choice": "nemotron-3.5-decision-8b-nvfp4"}}, cat) == "vllm"
    assert effective_engine({}, cat) is None
