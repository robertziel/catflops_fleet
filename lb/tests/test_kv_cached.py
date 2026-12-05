"""THE KV POOL'S THREE SLICES on /lb/status: what running requests hold, the prefix cache no request holds, free.

Operator, 2026-11-29, over the KV tile reading "44 % · 0.98M / 2.23M" while the pair's pool was full: "KV equals sum of
requests context in our panel so it's clearly not attention state cached" — then "Fix panel", "Let's show both? not
one?". The tile drew `kv_pct` (the engine's in-use fraction) alone, so the radix cache — 1.25M of 2.23M tokens that
read 98 % hits — looked free. `kv_cached_pct` is the cache's own ring beside it, on the same probes:

  * SGLang: `sglang:kv_evictable_tokens` over `sglang:max_total_num_tokens`, both off the same scrape;
  * vLLM publishes no count of its cached-but-unreferenced blocks (its `kv_cache_usage_perc` counts them free, and no
    family in any capture under tests/fixtures carries them) — a GAP, never an estimate;
  * TensorFold: no pool figure at all (TENSORFOLD_UNAVAILABLE).
"""
from __future__ import annotations

import pathlib

from vllm_lb.config import Config
from vllm_lb.hub import HISTORY_RINGS, Hub
from vllm_lb.probe import (ENGINE_SGLANG, ENGINE_TENSORFOLD, ENGINE_VLLM, KV_CACHED_WHY, TENSORFOLD_UNAVAILABLE,
                           parse_metrics)
from vllm_lb.proxy import Proxy

from tests.test_cluster_one_host import HOST, NODE

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"
CACHED_A = (FIXTURES / "sglang-metrics-2026-10-03-cached-a.txt").read_text()
CACHED_B = (FIXTURES / "sglang-metrics-2026-10-03-cached-b.txt").read_text()
VLLM = (FIXTURES / "throughput" / "vllm-2eb491e-ram-tier-1.metrics").read_text()
T0 = 1_791_762_772.0


def cfg() -> Config:
    return Config(endpoint_bind="", cluster_name="node", cluster_hosts=(HOST,), cluster_url=NODE, cluster_control="none",
                  listen_host="127.0.0.1", listen_port=0, probe_interval_s=5)


def feed(hub: Hub, text: str | None, at: float) -> None:
    got = parse_metrics(text) if text is not None else None
    hub.update_backend(NODE, live=True, last_probe_at=at, mono_at=at, depth_known=got is not None,
                       waiting=(got or {}).get("waiting") or 0, running=(got or {}).get("running") or 0,
                       served_models=("Qwen/Qwen3.8-27B",), max_model_len=131072, scrape=got)


def history(texts) -> dict:
    config = cfg()
    hub = Hub(config)
    for i, text in enumerate(texts):
        feed(hub, text, T0 + 5 * i)
    return next(b for b in Proxy(config, hub).status()["backends"] if b["url"] == NODE)["history"]


def test_the_cache_has_its_own_ring_beside_what_requests_hold():
    """cached-b: 296,105 cached and 323,157 in use of 3,415,240 — 8.7 % and 9.5 %, on the same probe."""
    assert "kv_cached_pct" in HISTORY_RINGS
    h = history([CACHED_A, CACHED_B])
    assert h["kv_cached_pct"][-1] == round(100 * 296105 / 3415240, 1) == 8.7
    assert h["kv_pct"][-1] == 9.5
    assert len(h["kv_cached_pct"]) == len(h["kv_pct"]) == len(h["at"])


def test_vllm_reports_no_cache_count_and_the_ring_is_a_gap_not_a_zero():
    assert parse_metrics(VLLM)["kv_cached_tokens"] is None
    h = history([VLLM])
    assert h["kv_cached_pct"] == [None] and h["kv_pct"] == [96.3]


def test_a_probe_without_metrics_is_a_gap():
    assert history([None])["kv_cached_pct"] == [None]


TF = (FIXTURES / "tensorfold-metrics-native-db28187.txt").read_text()


def cache_block(texts) -> dict | None:
    config = cfg()
    hub = Hub(config)
    for i, text in enumerate(texts):
        feed(hub, text, T0 + 5 * i)
    return hub.throughput(hub.backend_for(NODE), T0 + 5 * len(texts))["kv_cache"]


def test_the_cache_block_carries_its_tokens_or_why_it_is_a_gap():
    """The tile heads the cache from `throughput.kv_cache`: its tokens, or — on an engine that publishes none — the
    reason, said by the engine that wrote the exposition, never an estimate. Its own block, not `kv_pool`'s: TensorFold
    publishes no pool figure either, and a reason riding on the pool block never reached its tile."""
    # The engine's own three counts (cached-b: 323,157 + 296,105 + 2,795,978 = 3,415,240), never one derived from
    # the rounded in-use share (free from kv_pct at 0.1 % is off by up to ±1.1k tokens on this pool).
    assert cache_block([CACHED_A, CACHED_B]) == {"used": 323157, "cached": 296105, "free": 2795978, "cached_why": None}
    gap = {"used": None, "cached": None, "free": None}
    assert cache_block([VLLM]) == {**gap, "cached_why": KV_CACHED_WHY[ENGINE_VLLM]}
    assert cache_block([TF, TF]) == {**gap, "cached_why": KV_CACHED_WHY[ENGINE_TENSORFOLD]}
    assert KV_CACHED_WHY[ENGINE_TENSORFOLD] == TENSORFOLD_UNAVAILABLE["kv_cached_tokens"]
    assert "vLLM" in KV_CACHED_WHY[ENGINE_VLLM] and "kv_evictable_tokens" in KV_CACHED_WHY[ENGINE_SGLANG]


def test_no_metrics_read_is_no_block():
    assert cache_block([None]) is None
