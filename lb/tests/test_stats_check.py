"""THE INFERENCE-STATS CHECK a recipe's smoke test runs (docs/design/recipes.md "Inference stats"): one scrape of the
running server's `/metrics` (and its `/health`, for an engine whose figures need both) read by the gateway's own parser,
and the figures every server of its kind must give the panel — each said with its value, or null with why. Exit 1 when
any is null: a recipe whose server cannot feed the panel is found at its smoke test, not by an operator calling the
panel's numbers fake (operator 2026-12-04)."""
from __future__ import annotations

import io
import json
from pathlib import Path

from vllm_lb import stats_check

FIX = Path(__file__).parent / "fixtures"
TF27 = (FIX / "tensorfold-metrics-27b-nvfp4-2026-12-04.txt").read_text()
SGLANG = (FIX / "sglang-metrics-2026-12-02-hicache-gen401.txt").read_text()
TF27_HEALTH = (FIX / "tensorfold-health-27b-nvfp4-2026-12-04.json").read_text()


def _run(text, health=None):
    out = io.StringIO()
    code = stats_check.check(text, health.encode() if health else None, out)
    return code, out.getvalue()


def test_a_complete_chat_scrape_passes_and_says_every_required_figure():
    code, said = _run(SGLANG)
    assert code == 0, said
    for key in stats_check.REQUIRED["chat"]:
        assert f"{key}: " in said and f"{key}: null" not in said, said


def test_the_27b_tensorfold_scrape_alone_fails_naming_the_figures_only_its_health_gives():
    """The 27B TensorFold image (2026-12-04 live): /metrics writes generation_tokens_total for FINISHED requests only and
    no generation_tokens_running, and its seats are in /health — /metrics alone cannot feed Generated or KV."""
    code, said = _run(TF27)
    assert code == 1
    assert "gen_tokens_total: null" in said and "kv_cache_usage: null" in said and "engine: tensorfold" in said, said


def test_the_27b_tensorfold_scrape_with_its_health_passes():
    code, said = _run(TF27, TF27_HEALTH)
    assert code == 0, said
    assert "gen_tokens_total: 12643" in said and "kv_cache_usage: 0.0" in said, said


def test_a_scrape_of_no_engine_vocabulary_fails_saying_so():
    code, said = _run("# HELP up 1\nup 1\n")
    assert code == 1 and "no engine vocabulary" in said


def test_every_required_figure_is_a_canonical_key():
    keys = {k for k, _ in stats_check.engine_metrics.SCRAPE_KEYS} | {"seats"}
    for kind, required in stats_check.REQUIRED.items():
        assert set(required) <= keys, (kind, set(required) - keys)



def test_tensorfolds_health_gives_live_generated_tokens_and_seats_in_the_27b_builds_spelling():
    """/health `completion_tokens_total` moves WHILE tokens are generated (live 2026-12-04: 12043 → 12200 → 12507 → 12643
    over one 600-token stream, while /metrics' generation_tokens_total sat at 12043 until the request finished), and
    `streams.max` is the lanes the native server calls `max_batch_size`."""
    from vllm_lb import engine_metrics as em
    scrape = em.parse_metrics(TF27)
    assert scrape["gen_tokens_total"] is None
    live = em.with_health(scrape, json.dumps({"completion_tokens_total": 12200, "streams": {"max": 8}}).encode())
    assert live["gen_tokens_total"] == 12200 and live["seats"] == 8 and live["kv_cache_usage"] == 0.0


def test_a_scrape_that_states_its_generated_tokens_keeps_them_over_health():
    from vllm_lb import engine_metrics as em
    scrape = {**em.parse_metrics(TF27), "gen_tokens_total": 500}
    assert em.with_health(scrape, json.dumps({"completion_tokens_total": 9, "max_batch_size": 4}).encode())[
        "gen_tokens_total"] == 500
