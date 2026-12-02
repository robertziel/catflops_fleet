"""SGLANG'S KV TIERS (HiCache) in the LB's own vocabulary — host RAM (L2) and disk (L3), read off a real scrape.

Operator, 2026-12-02, over a screenshot of the pair's card: "Why ain't seeing disk KV here ?" The pair ran SGLang with
its disk tier on (`--enable-hierarchical-cache --hicache-size 2 --hicache-storage-backend file`, 64 GiB on disk per
rank) and /lb/status showed the tier's CONFIG only: `backends[*].throughput.kv_offload` was null, because the
vocabulary claimed "no SGLang family reports a host KV tier". The image the pair runs
(the fleet's sglang image, sglang git 708f51e44bc6) refutes that — every family below is cited where
it is mapped (vllm_lb/engine_metrics.py `SGLANG_FAMILIES`, `TIER_KEYS`).

The fixture is the serving head's /metrics of generation 401 with the tier on, unedited
(`sglang-metrics-2026-12-02-hicache-gen401.txt`). Its figures, as the engine printed them:

  * GPU → host RAM: 3,053,912,064 B in 3.6327 s of copies (`hicache_backup_bytes_total`, `_duration_seconds_sum`);
    no host → GPU load yet (`load_back_*` are created at their first increment: absent, never 0);
  * the host RAM pool: 83,584 of 84,288 tokens in use (`hicache_host_used_tokens` / `_total_tokens`);
  * host RAM → disk: 83,648 tokens written (`backuped_tokens_total{storage_backend="file"}`), none read back yet;
  * prompt tokens served from host RAM 0, from disk 0 (`prefill_effective_tokens_total{mode=host_hit|storage_hit}`);
  * disk hits that did not become a prefetch: 0 for each of the six reasons; 63,040 tokens of prefetches forfeited
    before their lookup because an aux pool could not stage them (`hicache_prefetch_aux_alloc_failed_tokens_total`) —
    never found, so not a seventh reason;
  * device tokens destroyed without a host backup: 0 (`hicache_dropped_tokens_total`, both reasons).

A RATE needs two reads; the second is the same capture with its counters moved by a known amount (`moved`), as
test_sglang_probe relabels a capture's rank: an invented exposition would only prove the parser reads its author.
"""
from __future__ import annotations

import pathlib
import re

import pytest

from tests.test_kv_ram_tier import T0, backend, cfg, feed, whys
from vllm_lb.engine_metrics import (DISK_MISS_REASONS, DISK_TIER_KEYS, HOST_TIER_KEYS, KV_DISK_USED_WHY,
                                    SGLANG_AT_FIRST_INCREMENT, SGLANG_BEHIND_A_FLAG, SGLANG_UNAVAILABLE, TIER_KEYS)
from vllm_lb.hub import Hub
from vllm_lb.probe import SCRAPE_KEYS, parse_metrics
from vllm_lb.rates import FIRST_SAMPLE, NOT_EXPOSED, WHY

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"
HICACHE = (FIXTURES / "sglang-metrics-2026-12-02-hicache-gen401.txt").read_text()
#: The pair WITHOUT a tier (generation 123's head, 2026-10-03).
NO_TIER = (FIXTURES / "sglang-metrics-2026-10-03-cached-b.txt").read_text()

#: The capture's own figures.
STORED_BYTES, STORED_S = 3_053_912_064, 3.6326595737934118
HOST_USED, HOST_TOTAL = 83_584, 84_288
WRITTEN, AUX_ALLOC = 83_648, 63_040


def moved(text: str, family: str, by: float, **labels: str) -> str:
    """The capture with every sample of `family` carrying `labels` moved up by `by` — one rank, so the replicas the
    parser picks between stay apart."""
    pattern = re.compile(rf"^({re.escape(family)}\{{([^}}]*)\}}) (\S+)$", re.M)
    hits = 0

    def bump(m: re.Match) -> str:
        nonlocal hits
        if not all(f'{k}="{v}"' in m.group(2) for k, v in labels.items()):
            return m.group(0)
        hits += 1
        return f"{m.group(1)} {float(m.group(3)) + by!r}"
    out = pattern.sub(bump, text)
    assert hits, f"the capture carries {family} {labels}"
    return out


# ── the scrape ─────────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_host_ram_tier_lands_on_the_keys_vllms_ram_tier_uses():
    """SAME MEANING, SAME KEY: GPU → host RAM bytes and the CUDA-event seconds those copies took are what vLLM's
    `kv_offload_store_*` count, so a reader of the scrape never tells the two engines apart by key."""
    got = parse_metrics(HICACHE)
    assert got["engine"] == "sglang"
    assert got["kv_offload_store_bytes_total"] == STORED_BYTES
    assert got["kv_offload_store_seconds_total"] == pytest.approx(STORED_S)
    assert (got["kv_host_used_tokens"], got["kv_host_total_tokens"]) == (HOST_USED, HOST_TOTAL)
    # No host → GPU load yet: SGLang creates `load_back_*` at their first increment — absent, so null, never 0.
    assert got["kv_offload_load_bytes_total"] is None and got["kv_offload_load_seconds_total"] is None
    assert "load_back_bytes_total" not in HICACHE


def test_the_disk_tier_reads_what_was_written_served_and_missed():
    got = parse_metrics(HICACHE)
    assert got["kv_disk_written_tokens_total"] == WRITTEN
    assert (got["prompt_host_hit_total"], got["prompt_disk_hit_total"]) == (0, 0), "a measured 0: the modes exist"
    assert got["kv_disk_forfeited_tokens_total"] == AUX_ALLOC
    for reason in DISK_MISS_REASONS:
        assert got[f"kv_disk_miss_{reason}_total"] == 0, reason
    assert "aux_alloc" not in DISK_MISS_REASONS, "forfeited before the lookup: never found, so never a miss"
    assert got["kv_dropped_tokens_total"] == 0
    # Nothing read back from disk and no disk hit found yet: both counters are created at their first increment.
    assert got["kv_disk_read_tokens_total"] is None and got["kv_disk_found_tokens_total"] is None
    # The hit modes still feed the prefix hit rate exactly as before: the billed prompt and every hit.
    assert got["prefix_hits_total"] == 4_378_240 and got["prompt_tokens_total"] == 4_999_744


def test_every_null_off_the_tiered_scrape_is_declared_with_its_reason():
    """THE HONEST-GAPS RULE (test_sglang_probe `test_the_list_of_honest_gaps_is_exactly_what_comes_back_null`) for a
    pair with its tiers ON: every null is either impossible on SGLang (`SGLANG_UNAVAILABLE`), a counter SGLang creates
    at its first increment that has not happened yet (`SGLANG_AT_FIRST_INCREMENT`), or the two MFU byte estimators the
    vocabulary deliberately leaves unmapped (`SGLANG_FAMILIES`' note). Nothing else may come back null."""
    got = parse_metrics(HICACHE)
    unmapped_estimators = {"est_read_bytes_total", "est_write_bytes_total"}
    declared = set(SGLANG_UNAVAILABLE) | set(SGLANG_AT_FIRST_INCREMENT) | unmapped_estimators
    assert sorted(k for k, v in got.items() if v is None) == sorted(declared)
    assert all(SGLANG_AT_FIRST_INCREMENT.values()) and set(SGLANG_AT_FIRST_INCREMENT) <= {k for k, _ in TIER_KEYS} | {
        "kv_offload_load_bytes_total", "kv_offload_load_seconds_total"}


def test_a_pair_without_the_tiers_reads_them_null_behind_the_switch_that_publishes_them():
    """Off, the families do not exist (the host gauges are created only `if self.enable_hierarchical_cache`,
    metrics_collector.py:641; the disk counters only with a storage backend, `StorageMetricsCollector`), so every
    tier key is null — and declared behind its launch switch, not impossible. The two hit MODES are pre-created
    whatever runs (metrics_collector.py:912), so a pair with no tier reads a measured 0 there."""
    got = parse_metrics(NO_TIER)
    for key in (*HOST_TIER_KEYS, *DISK_TIER_KEYS):
        assert got[key] is None, key
        assert SGLANG_BEHIND_A_FLAG[key].startswith("--") and key not in SGLANG_UNAVAILABLE, key
    assert SGLANG_BEHIND_A_FLAG["kv_host_total_tokens"] == "--enable-hierarchical-cache"
    assert SGLANG_BEHIND_A_FLAG["kv_disk_written_tokens_total"] == "--hicache-storage-backend"
    assert got["prompt_host_hit_total"] == 0 and got["prompt_disk_hit_total"] == 0


def test_what_sglang_cannot_say_about_its_tiers_stays_declared():
    """The tier's SIZE in GiB is a launch argument (`--hicache-size`) that only /get_server_info carries — /metrics
    states the host pool in TOKENS — and the backend word is vLLM's."""
    for key in ("kv_offload_ram_gib", "kv_offload_backend"):
        assert key in SGLANG_UNAVAILABLE and "hicache" in SGLANG_UNAVAILABLE[key], key
    assert "LRUFileEvictor" in KV_DISK_USED_WHY


def test_vllm_reads_none_of_sglangs_tier_keys():
    vllm = (FIXTURES / "throughput" / "vllm-2eb491e-ram-tier-2.metrics").read_text()
    got = parse_metrics(vllm)
    assert all(got[key] is None for key, _ in TIER_KEYS)
    assert {key for key, _ in TIER_KEYS} <= {key for key, _ in SCRAPE_KEYS}


# ── /lb/status: the RAM tier's block and the disk tier's ───────────────────────────────────────────────────────────


def _two_reads(second: str) -> dict:
    config = cfg()
    hub = Hub(config)
    feed(hub, HICACHE, T0)
    feed(hub, second, T0 + 5)
    return backend(hub, config)


def test_the_ram_tier_block_carries_sglangs_host_pool_measured_not_derived():
    """vLLM publishes no occupancy, so its fill is DERIVED; SGLang counts its host pool itself, so the fill is the
    engine's own count — used / total tokens — and says it is measured (`occupancy_derived` null)."""
    second = moved(moved(HICACHE, "sglang:hicache_backup_bytes_total", 500_000_000),
                   "sglang:hicache_backup_duration_seconds_sum", 0.5)
    b = _two_reads(second)
    off = b["throughput"]["kv_offload"]
    assert off["tier_gib"] is None and off["used_gib"] is None, "no GiB figure in /metrics: never a converted guess"
    assert (off["tier_tokens"], off["used_tokens"]) == (HOST_TOTAL, HOST_USED)
    assert off["occupancy_pct"] == pytest.approx(100 * HOST_USED / HOST_TOTAL)
    assert off["occupancy_why"] is None and off["occupancy_derived"] is None
    assert off["store"]["bytes_s"] == pytest.approx(500_000_000 / 5)
    assert off["store"]["copy_gbps"] == pytest.approx((STORED_BYTES + 500_000_000) / (STORED_S + 0.5) / 1e9)
    assert off["reload"]["bytes_s"] is None and off["reload"]["why"] == NOT_EXPOSED
    assert whys(off) <= WHY
    assert b["history"]["kv_ram_pct"][-1] == pytest.approx(off["occupancy_pct"])


def test_the_disk_tier_block_states_written_hits_and_misses_with_rates():
    second = HICACHE
    second = moved(second, "sglang:backuped_tokens_total", 10_000)
    second = moved(second, "sglang:prefill_effective_tokens_total", 6_400, mode="host_hit")
    second = moved(second, "sglang:prefill_effective_tokens_total", 1_280, mode="storage_hit")
    second = moved(second, "sglang:storage_prefetch_unfulfilled_tokens_total", 640, reason="host_capacity")
    disk = _two_reads(second)["throughput"]["kv_disk"]
    assert disk["written"] == {"tokens": WRITTEN + 10_000, "tok_s": pytest.approx(2_000), "window_s": 5, "why": None}
    assert disk["hits"]["ram"]["tokens"] == 6_400 and disk["hits"]["ram"]["tok_s"] == pytest.approx(1_280)
    assert disk["hits"]["disk"]["tokens"] == 1_280 and disk["hits"]["disk"]["tok_s"] == pytest.approx(256)
    assert disk["misses"]["tokens"] == 640
    assert disk["misses"]["by_reason"] == {**dict.fromkeys(DISK_MISS_REASONS, 0), "host_capacity": 640}
    assert disk["misses"]["why"] is None
    assert disk["forfeited"] == {"tokens": AUX_ALLOC, "why": None}
    assert disk["dropped"] == {"tokens": 0, "why": None}
    # Not yet created by the engine: null, with the reason — never 0.
    assert disk["read"]["tokens"] is None and disk["read"]["why"] == NOT_EXPOSED
    # The disk's USE is not in /metrics at all: null and why.
    assert disk["used_bytes"] is None and disk["used_why"] == KV_DISK_USED_WHY
    assert whys({k: v for k, v in disk.items() if k != "used_why"}) <= WHY


def test_the_first_read_has_the_totals_and_no_rate_yet():
    config = cfg()
    hub = Hub(config)
    feed(hub, HICACHE, T0)
    disk = backend(hub, config)["throughput"]["kv_disk"]
    assert disk["written"]["tokens"] == WRITTEN
    assert (disk["written"]["tok_s"], disk["written"]["why"]) == (None, FIRST_SAMPLE)


def test_a_pair_without_the_disk_tier_has_no_disk_block_and_no_ram_block():
    config = cfg()
    hub = Hub(config)
    feed(hub, NO_TIER, T0)
    feed(hub, NO_TIER, T0 + 5)
    t = backend(hub, config)["throughput"]
    assert t["kv_disk"] is None and t["kv_offload"] is None, "no block — not zeros"


def test_a_scrape_that_fails_keeps_the_tiers_and_says_why_their_figures_are_missing():
    config = cfg()
    hub = Hub(config)
    feed(hub, HICACHE, T0)
    feed(hub, None, T0 + 5)
    t = backend(hub, config)["throughput"]
    assert t["kv_disk"] is not None and t["kv_offload"] is not None, "the tier did not go away because /metrics did"
    assert t["kv_disk"]["written"]["tokens"] is None and t["kv_disk"]["written"]["why"] in WHY
    assert t["kv_disk"]["misses"]["tokens"] is None and t["kv_disk"]["misses"]["why"] in WHY
