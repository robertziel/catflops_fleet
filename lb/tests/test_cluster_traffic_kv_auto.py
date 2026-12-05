"""A vLLM generation's KV dtype `auto` never reaches the KV re-pricing (2026-12-05: gui, a vLLM node, came up with
`kv_cache_dtype: auto` and every /lb/status raised KeyError 'auto' — the whole panel went blank). `_cluster_traffic`
re-prices at the run's dtype only for an engine whose traffic the LB models (ENGINE_MODELED_PERF); for any other it is
None without touching the dtype."""
from types import SimpleNamespace

from vllm_lb.catalog import CLUSTER_MODE
from vllm_lb.catalog import TENSORFOLD
from vllm_lb.proxy import Proxy


class _Spec:
    traffic = "traffic"

    def __init__(self, engine):
        self.engine = engine

    def profile(self, mode):
        assert mode == CLUSTER_MODE
        return SimpleNamespace(engine=self.engine)

    def at_kv_cache_dtype(self, dtype):
        if dtype == "auto":
            raise KeyError("auto")
        return self


def _traffic(engine, dtype):
    me = SimpleNamespace(catalog=SimpleNamespace(get=lambda _id: _Spec(engine)))
    return Proxy._cluster_traffic(me, {"effective": {"model_choice": "m", "kv_cache_dtype": dtype}})


def test_a_vllm_generation_at_kv_auto_has_no_modeled_traffic_and_does_not_raise():
    assert _traffic("vllm", "auto") is None


def test_a_modeled_engine_is_still_repriced_at_its_dtype():
    assert _traffic(TENSORFOLD, "fp8") == "traffic"
