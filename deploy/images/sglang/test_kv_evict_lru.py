"""POST /cache/evict must drop cached KV by LAST USE — never by age of creation — in every tier.

Runs inside the SGLang image (`python -m pytest`, the Dockerfile's build gate), against the image's own code, on the
CPU: the build has no GPU, so the cache is built on CPU pools (a full-attention MHA pool and, as the fleet's hybrid
models run, a Mamba state pool beside it).

The defect (2026-12-02): the fleet's only way to drop KV was /flush_cache — everything, and only while the
engine is idle. The operator asked for a scoped clear ("all, 25 %, 50 %, or older than 15 min, 30 min") and for
garbage collection that "removes based on last time used, so cached context that lasts for 1h but is used frequently
is not removed". SGLang's radix tree already evicts least recently used first when it needs room, but it stamps a node
with an access COUNTER (tree_component.get_and_increase_time_counter), not a clock, and serves no route to evict.

The patch: the counter keeps (monotonic second, value) samples, so "not used for N s" is one counter cutoff; the cache's
own device and host walks — the ones it runs under memory pressure — stop at the first leaf at or above that cutoff; the
file tier's LRU index keeps a last-use time per file. A share is the cutoff below which that share of the cached tokens
lies. /cache/evict runs while requests run: a node a request holds is never evictable.
"""

import asyncio
import json
import os
import tempfile
from array import array
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.attention.fla.chunk_delta_h import CHUNK_SIZE as FLA_CHUNK_SIZE
from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import EvictUnusedCacheReqInput
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    HybridReqToTokenPool,
    MHATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.file.lru_file_evictor import LRUFileEvictor
from sglang.srt.mem_cache.unified_cache.components import tree_component
from sglang.srt.mem_cache.unified_cache.components.tree_component import (
    ComponentType,
    access_value_cutoff,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

FULL, MAMBA = ComponentType.FULL, ComponentType.MAMBA
LAYERS, ATTENTION = 8, (3, 7)


class Clock:
    """time.monotonic for the access counter's samples, moved by the test."""

    def __init__(self, now=10_000.0):
        self.now = now

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    c = Clock()
    with mock.patch.object(tree_component.time, "monotonic", c):
        tree_component._ACCESS_WINDOWS.clear()
        yield c


def build(components=(FULL,), policy="lru"):
    """A unified radix cache on CPU pools: (cache, insert(tokens) -> node id, match(tokens) -> matched length)."""
    args = ServerArgs(model_path="dummy", page_size=1)
    # The Mamba tree reads mamba_cache_chunk_size, whose property loads the HF config of model_path: the dummy model
    # has none, so it is set to the property's default for one (FLA's chunk), as upstream's fixture does.
    args._mamba_cache_chunk_size = max(FLA_CHUNK_SIZE, 1)
    set_global_server_args_for_scheduler(args)
    non_full = [i for i in range(LAYERS) if i not in ATTENTION]
    if MAMBA in components:
        with envs.SGLANG_MAMBA_SSM_DTYPE.override("bfloat16"):
            shape = Mamba2StateShape.create(tp_world_size=1, intermediate_size=64, n_groups=1, num_heads=2,
                                            head_dim=16, state_size=16, conv_kernel=4)
        req_pool = HybridReqToTokenPool(size=8, mamba_size=16, mamba_spec_state_size=8, max_context_len=256,
                                        device="cpu", enable_memory_saver=False,
                                        cache_params=Mamba2CacheParams(shape=shape, layers=non_full),
                                        mamba_layer_ids=non_full, enable_mamba_extra_buffer=False)
        kv = HybridLinearKVPool(size=512, dtype=torch.bfloat16, page_size=1, head_num=2, head_dim=16,
                                full_attention_layer_ids=list(ATTENTION), device="cpu", enable_memory_saver=False,
                                mamba_pool=req_pool.mamba_pool)
    else:
        req_pool = ReqToTokenPool(size=8, max_context_len=256, device="cpu", enable_memory_saver=False)
        kv = MHATokenToKVPool(size=512, page_size=1, dtype=torch.bfloat16, head_num=2, head_dim=16,
                              layer_num=LAYERS, device="cpu", enable_memory_saver=False)
    alloc = TokenToKVPoolAllocator(size=512, dtype=torch.bfloat16, device="cpu", kvcache=kv, need_sort=False)
    cache = UnifiedRadixCache(CacheInitParams(
        req_to_token_pool=req_pool, token_to_kv_pool_allocator=alloc, page_size=1, disable=False,
        tree_components=tuple(components), eviction_policy=policy))

    def insert(tokens):
        key = RadixKey(array("q", tokens))
        params = InsertParams(key=key, value=alloc.alloc(len(tokens)))
        if MAMBA in components:
            params.mamba_value = req_pool.mamba_allocator.alloc(1)
        return cache.insert(params)

    def match(tokens):
        return len(cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens)))).device_indices)

    return cache, insert, match


A, B, C = list(range(1, 9)), list(range(100, 112)), list(range(200, 204))


# ── the counter's clock ─────────────────────────────────────────────────────────────────────────────────────────────

def test_a_cutoff_is_the_last_access_value_issued_that_long_ago(clock):
    first = tree_component.get_and_increase_time_counter()
    clock.now += 600
    second = tree_component.get_and_increase_time_counter()
    clock.now += 600
    assert access_value_cutoff(900) == first + 0.5, "issued 1200 s ago: older; 600 s ago: not"
    assert access_value_cutoff(300) == second + 0.5
    assert access_value_cutoff(5000) == float("-inf"), "nothing was issued that long ago"


def test_a_cutoff_inside_a_second_of_use_calls_none_of_that_second_old(clock):
    a = tree_component.get_and_increase_time_counter()
    clock.now += 0.5
    b = tree_component.get_and_increase_time_counter()
    clock.now += 100
    assert access_value_cutoff(50) == b + 0.5, "a second that ended by the cutoff: its last value"
    assert access_value_cutoff(100.2) == float("-inf"), "inside the second: nothing of it is called old"
    tree_component.get_and_increase_time_counter()
    assert access_value_cutoff(99) == b + 0.5


@pytest.mark.parametrize("s", [0, -1, tree_component.ACCESS_HORIZON_S + 1])
def test_a_cutoff_outside_the_horizon_is_refused(clock, s):
    with pytest.raises(ValueError, match="older_than_s"):
        access_value_cutoff(s)


# ── the tree: device ────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("components", [(FULL,), (FULL, MAMBA)])
def test_what_was_not_used_goes_and_what_was_used_stays_however_old(clock, components):
    cache, insert, match = build(components)
    insert(A)
    insert(B)
    clock.now += 3600
    assert match(A) == len(A), "A is used again; it is no newer for it"
    got = cache.evict_unused(older_than_s=1800)
    assert got == {"device_tokens": len(B), "host_tokens": 0, "disk_files": 0, "disk_bytes": 0}
    assert (match(A), match(B)) == (len(A), 0)
    cache.sanity_check()


def test_a_shared_prefix_used_through_one_branch_stays_with_it(clock):
    cache, insert, match = build()
    insert(A + B)
    insert(A + C)
    clock.now += 3600
    match(A + C)
    assert cache.evict_unused(older_than_s=1800)["device_tokens"] == len(B)
    assert (match(A + C), match(A + B)) == (len(A + C), len(A))


def test_a_node_a_request_holds_is_never_dropped(clock):
    cache, insert, match = build()
    insert(A)
    node = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", A)))).last_device_node
    cache.inc_lock_ref(node)
    clock.now += 3600
    assert cache.evict_unused(older_than_s=60)["device_tokens"] == 0
    assert match(A) == len(A)


def test_nothing_unused_that_long_drops_nothing(clock):
    cache, insert, match = build()
    insert(A)
    clock.now += 60
    assert cache.evict_unused(older_than_s=1800)["device_tokens"] == 0 and match(A) == len(A)


def test_a_share_takes_the_least_recently_used_tokens_first(clock):
    cache, insert, match = build()
    for seq in (C, B, A):          # C (4 tokens) oldest, then B (12), A (8) newest
        insert(seq)
        clock.now += 60
    match(C)                       # C used last: newest now; B is the least recently used
    assert cache.evict_unused(share=0.25)["device_tokens"] == len(B), "12 of 24 tokens: the first node past 25 %"
    assert (match(A), match(B), match(C)) == (len(A), 0, len(C))


def test_a_share_never_takes_a_node_used_after_the_ones_it_needs(clock):
    cache, insert, match = build()
    insert(B)
    clock.now += 60
    insert(A)
    assert cache.evict_unused(share=0.1)["device_tokens"] == len(B)
    assert match(A) == len(A)


@pytest.mark.parametrize("kwargs, words", [
    ({}, "exactly one"), ({"share": 0.5, "older_than_s": 60}, "exactly one"),
    ({"share": 0}, "share"), ({"share": 1}, "share"), ({"older_than_s": 0}, "older_than_s")])
def test_a_scope_that_is_not_one_number_in_range_is_refused(clock, kwargs, words):
    cache, insert, match = build()
    insert(A)
    with pytest.raises(ValueError, match=words):
        cache.evict_unused(**kwargs)
    assert match(A) == len(A)


# ── the tree: host ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_node_backed_up_on_the_host_is_demoted_then_dropped_there_and_a_used_one_kept(clock):
    """With a host tier a device eviction only DEMOTES a backed-up node: it is still cached, on the host. The host
    walk then drops it — the same cutoff, the host tier's own LRU. (The backup is committed as the controller's ack
    would; the host pool's bytes are not what this checks.)"""
    cache, insert, match = build()
    cache.cache_controller = SimpleNamespace(write_policy="write_through")
    host = iter(range(10_000))
    for seq in (A, B):
        insert(seq)
        node = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", seq)))).last_device_node
        cache.tree_core.commit_backup(node, torch.tensor([next(host) for _ in seq], dtype=torch.int64), {})
    clock.now += 3600
    match(A)
    got = cache.evict_unused(older_than_s=1800)
    assert (got["device_tokens"], got["host_tokens"]) == (len(B), len(B))
    m = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", B))))
    assert (len(m.device_indices), m.host_hit_length) == (0, 0), "gone from both tiers"
    assert match(A) == len(A) and cache.tree_core.is_backuped(
        cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", A)))).last_device_node)


def test_an_eviction_order_other_than_last_use_is_refused(clock):
    cache, insert, match = build(policy="lfu")
    insert(A)
    with pytest.raises(ValueError, match="not lru"):
        cache.evict_unused(older_than_s=60)


def test_a_storage_backend_without_an_lru_index_refuses_before_anything_is_dropped(clock):
    cache, insert, match = build()
    insert(A)
    clock.now += 3600
    cache.enable_storage = True
    cache.cache_controller = SimpleNamespace(storage_backend=object())
    with pytest.raises(ValueError, match="no last-use order"):
        cache.evict_unused(older_than_s=60)
    cache.cache_controller = None
    assert match(A) == len(A)


# ── the file tier ───────────────────────────────────────────────────────────────────────────────────────────────────

class Wall:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def files(capped=True):
    d = tempfile.mkdtemp()
    extra = {"max_size": "1M"} if capped else {}
    return d, LRUFileEvictor(d, "_m_0_1", tp_rank=0, is_mla_model=False, extra_config=extra)


def write(d, ev, key, size):
    suffixed = f"{key}_m_0_1"
    assert ev.reserve(suffixed, size)
    with open(os.path.join(d, f"{suffixed}.bin"), "wb") as f:
        f.write(b"x" * size)
    ev.commit(suffixed)
    return suffixed


def test_the_file_tier_drops_files_not_read_for_that_long_and_keeps_one_read_lately():
    wall = Wall()
    with mock.patch("sglang.srt.mem_cache.storage.file.lru_file_evictor.time.time", wall):
        d, ev = files()
        old, read = write(d, ev, "old", 100), write(d, ev, "read", 200)
        wall.now += 3600
        ev.touch(read, os.path.join(d, f"{read}.bin"))
        fresh = write(d, ev, "fresh", 300)
        assert ev.evict_unused(older_than_s=1800) == (1, 100)
        assert sorted(os.listdir(d)) == sorted(f"{k}.bin" for k in (read, fresh))


def test_the_file_tier_drops_its_least_recently_used_share_of_bytes():
    wall = Wall()
    with mock.patch("sglang.srt.mem_cache.storage.file.lru_file_evictor.time.time", wall):
        d, ev = files()
        for key in ("a", "b", "c", "d"):
            write(d, ev, key, 100)
            wall.now += 1
        assert ev.evict_unused(share=0.5) == (2, 200)
        assert sorted(os.listdir(d)) == ["c_m_0_1.bin", "d_m_0_1.bin"]


def test_a_file_tier_with_no_lru_index_is_refused_by_name():
    d, ev = files(capped=False)
    assert "no LRU index" in ev.evict_unused_refused
    with pytest.raises(ValueError, match="no LRU index"):
        ev.evict_unused(older_than_s=60)


# ── the route ───────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_scheduler_answers_with_what_went_or_why_not(clock):
    cache, insert, _ = build()
    insert(A)
    clock.now += 3600
    ok = Scheduler.evict_unused_cache_wrapped(SimpleNamespace(tree_cache=cache),
                                             EvictUnusedCacheReqInput(older_than_s=60))
    assert ok.success and ok.evicted["device_tokens"] == len(A)
    bad = Scheduler.evict_unused_cache_wrapped(SimpleNamespace(tree_cache=cache),
                                              EvictUnusedCacheReqInput(share=2.0))
    assert not bad.success and "share" in bad.message
    none = Scheduler.evict_unused_cache_wrapped(SimpleNamespace(tree_cache=object()),
                                               EvictUnusedCacheReqInput(share=0.5))
    assert not none.success and "cannot drop by last use" in none.message


class Body:
    def __init__(self, raw):
        self.raw = raw

    async def json(self):
        return json.loads(self.raw)


@pytest.mark.parametrize("raw, status", [
    ('{"older_than_s": 1800}', 200), ('{"share": 0.25}', 200), ("{}", 400), ('{"share": "half"}', 400),
    ('{"share": true}', 400), ('{"share": 0.5, "older_than_s": 60}', 400), ('{"tokens": 5}', 400), ("[]", 400),
    ("not json", 400)])
def test_the_http_route_takes_one_number_and_answers_json(raw, status):
    from sglang.srt.entrypoints import http_server
    from sglang.srt.managers.io_struct import EvictUnusedCacheReqOutput

    asked = []

    async def evict(share=None, older_than_s=None):
        asked.append((share, older_than_s))
        return EvictUnusedCacheReqOutput(success=True, evicted={"device_tokens": 3})
    state = SimpleNamespace(tokenizer_manager=SimpleNamespace(evict_unused_cache=evict))
    with mock.patch.object(http_server, "_global_state", state):
        got = asyncio.run(http_server.evict_unused_cache(Body(raw)))
    assert got.status_code == status, got.body
    assert bool(asked) == (status == 200)
    if status == 200:
        assert json.loads(got.body) == {"evicted": {"device_tokens": 3}}
