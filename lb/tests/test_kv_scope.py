"""A SCOPED CLEAR (vllm_lb/kv_scope.py, kv_engines.py, kv_retention.py): all of a server's cached KV, the least recently
used share of it, or what was not used for some minutes — always by LAST USE, never by age of creation.

Operator, 2026-12-02: "Clear KV button should allow clear all, 25%, 50%, or older than 15min, 30min etc." and "ensure
KV garbage collection removes based no last time used, so cached context that last for 1h but is used frequently is not
removed". An engine (or a build of one) that cannot drop by last use REFUSES the partial scopes by name — never a full
clear in their place."""
from __future__ import annotations

import pytest

from tests.test_cluster_api import call, served                       # noqa: F401  (fixture)
from tests.test_kv_retention import DISK, FLUSH, SGLANG, URL, VLLM, Engine, retention
from vllm_lb import kv_scope
from vllm_lb.kv_retention import SWEEP_PERIOD_S, KvRefused
from vllm_lb.kv_scope import ALL, MENU, KvScope

EVICT = f"{URL}/cache/evict"
LAST_USE = ("sglang", "fleet.5")


def sglang(kv, build="fleet.5"):
    """The retention `kv`, its server's build named: the catalog's SGLang rows name builds without the patch today."""
    kv.build = lambda name, view: build
    return kv


# ── the scope ───────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("body, want", [
    ({"scope": "all"}, ALL), ({"scope": {"share": 0.25}}, KvScope(share=0.25)),
    ({"scope": {"share": 0.5}}, KvScope(share=0.5)), ({"scope": {"idle_min": 30}}, KvScope(idle_min=30)),
    ({"scope": {"idle_min": 1440}}, KvScope(idle_min=1440))])
def test_a_scope_is_all_a_share_or_minutes_unused(body, want):
    assert kv_scope.parse(body) == want


@pytest.mark.parametrize("body, says", [
    ({}, "one scope"), (None, "one scope"), ({"scope": "all", "x": 1}, "one scope"),
    ({"scope": "everything"}, "scope is"), ({"scope": {"share": 1}}, "share"), ({"scope": {"share": 0}}, "share"),
    ({"scope": {"share": True}}, "share"), ({"scope": {"share": "half"}}, "share"),
    ({"scope": {"idle_min": 0}}, "idle_min"), ({"scope": {"idle_min": 1441}}, "idle_min"),
    ({"scope": {"idle_min": 1.5}}, "idle_min"), ({"scope": {"share": 0.2, "idle_min": 5}}, "scope is"),
    ({"scope": {"tokens": 5}}, "scope is")])
def test_anything_else_is_refused_saying_what_a_scope_is(body, says):
    with pytest.raises(ValueError, match=says):
        kv_scope.parse(body)


def test_the_menu_is_all_two_shares_and_three_idle_spans_each_with_its_engine_body():
    assert [s.key for s in MENU] == ["all", "share:0.25", "share:0.5", "idle:15", "idle:30", "idle:60"]
    assert [s.label for s in MENU] == ["all", "least used 25 %", "least used 50 %", "unused 15 min", "unused 30 min",
                                       "unused 60 min"]
    assert KvScope(share=0.25).engine_body() == {"share": 0.25}
    assert KvScope(idle_min=30).engine_body() == {"older_than_s": 1800}
    assert all(kv_scope.parse({"scope": s.view()}) == s for s in MENU), "a menu entry posts as itself"
    with pytest.raises(ValueError):
        ALL.engine_body()


# ── what each engine can do ─────────────────────────────────────────────────────────────────────────────────────────

def scopes(kv, model=SGLANG):
    return {s["key"]: s["refused"] for s in kv.view("pair", {"effective": {"model_choice": model}})["scopes"]}


def test_a_build_that_drops_by_last_use_offers_every_scope():
    kv, _ = retention(Engine())
    assert set(scopes(sglang(kv)).values()) == {""}
    assert [s["label"] for s in kv.view("pair", {"effective": {"model_choice": SGLANG}})["scopes"]] == \
        [s.label for s in MENU]


def test_a_build_without_the_patch_offers_all_and_refuses_the_rest_naming_the_build_that_has_it():
    kv, _ = retention(Engine())
    got = scopes(sglang(kv, "fleet.4"))
    assert got.pop("all") == ""
    assert len(set(got.values())) == 1
    why = next(iter(got.values()))
    assert "fleet.4" in why and "fleet.5" in why and "last use" in why


def test_a_server_whose_image_names_no_build_refuses_the_partial_scopes():
    kv, _ = retention(Engine())
    got = scopes(sglang(kv, None))
    assert got.pop("all") == "" and all("no build" in w for w in got.values())


@pytest.mark.parametrize("model", [VLLM, "qwen3.8-flash-next-tensorfold-nvfp4"])
def test_an_engine_that_takes_no_clear_refuses_every_scope_in_its_words(model):
    kv, _ = retention(Engine(), model=model)
    got = scopes(kv, model)
    assert len(set(got.values())) == 1 and next(iter(got.values())) == kv.view(
        "pair", {"effective": {"model_choice": model}})["refused"]


# ── dropping by last use ────────────────────────────────────────────────────────────────────────────────────────────

class Evicting(Engine):
    """A stand-in SGLang that serves /cache/evict and records the body it was sent."""

    def __init__(self, answer=(200, '{"evicted": {"device_tokens": 4096, "host_tokens": 4096, "disk_files": 12, '
                                     '"disk_bytes": 9000}}'), **answers):
        super().__init__(**answers)
        self.answer, self.bodies = answer, []

    def __call__(self, url, timeout_s, body=None):
        if url != EVICT:
            return super().__call__(url, timeout_s, body)
        self.asked.append(url)
        self.bodies.append(body)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.mark.parametrize("scope, body", [(KvScope(share=0.25), {"share": 0.25}),
                                         (KvScope(idle_min=30), {"older_than_s": 1800})])
def test_a_partial_scope_is_one_last_use_evict_and_says_what_went(scope, body):
    kv, _ = retention(e := Evicting(), tier=64)
    done = sglang(kv).clear("pair", "someone", scope)
    assert e.asked == [EVICT] and e.bodies == [body], "never the flush, never the tier's clear"
    assert done["scope"] == scope.label and done["by"] == "someone"
    assert done["evicted"] == {"device_tokens": 4096, "host_tokens": 4096, "disk_files": 12, "disk_bytes": 9000}
    assert kv.view("pair", {})["last"] == done


@pytest.mark.parametrize("busy", [{"inflight": 2}, {"running": 1}, {"waiting": 3}])
def test_a_partial_scope_runs_while_the_server_serves(busy):
    """The engine's walk never takes what a request holds, so it asks nobody to be idle — unlike the flush."""
    kv, _ = retention(e := Evicting(), **busy)
    sglang(kv).clear("pair", "x", KvScope(idle_min=15))
    assert e.asked == [EVICT]
    # The contract itself, not only its effect here: an evict is a step the gateway never holds back for traffic
    # (flipping it passed the suite, because this path does not look).
    from vllm_lb.kv_engines import SglangKv
    assert SglangKv().evict(KvScope(idle_min=15)).gateway_looks is False


def test_all_is_still_the_flush_and_the_tier():
    kv, _ = retention(e := Evicting(), tier=64)
    assert sglang(kv).clear("pair", "x", ALL)["dropped"] == ["memory", "disk"]
    assert e.asked == [FLUSH, DISK]


def test_a_refused_scope_never_reaches_the_engine_and_is_never_a_full_clear():
    kv, _ = retention(e := Evicting())
    with pytest.raises(KvRefused) as exc:
        sglang(kv, "fleet.4").clear("pair", "x", KvScope(share=0.5))
    assert (exc.value.status, exc.value.kind) == (409, "kv_scope_refused") and "fleet.4" in str(exc.value)
    assert e.asked == [] and kv.view("pair", {})["last"] is None


@pytest.mark.parametrize("answer, status, kind, says", [
    ((400, '{"error": "the eviction policy is LFUStrategy, not lru"}'), 409, "kv_scope_refused", "not lru"),
    ((500, "boom"), 502, "kv_evict_failed", "boom"),
    ((200, "not json"), 502, "kv_evict_failed", "not json"),
    (OSError("timed out"), 502, "kv_no_answer", "no answer")])
def test_an_evict_the_engine_did_not_do_is_said_in_its_words(answer, status, kind, says):
    kv, _ = retention(Evicting(answer))
    with pytest.raises(KvRefused, match=says) as exc:
        sglang(kv).clear("pair", "x", KvScope(idle_min=30))
    assert (exc.value.status, exc.value.kind) == (status, kind)
    assert kv.view("pair", {})["last"] is None


# ── the route ───────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_route_takes_the_scope_and_refuses_a_body_without_one(served):              # noqa: F811
    _, proxy = served()
    proxy.kv_retention = sglang(retention(e := Evicting())[0])
    status, body = call(proxy, "POST", "/lb/clusters/pair/kv/clear", {"scope": {"idle_min": 30}})
    assert status == 200 and body["cleared"]["scope"] == "unused 30 min" and e.bodies == [{"older_than_s": 1800}]
    for bad in ({}, {"scope": {"share": 2}}, {"scope": "everything"}):
        status, body = call(proxy, "POST", "/lb/clusters/pair/kv/clear", bad)
        assert status == 400 and body["error"]["type"] == "kv_bad_scope", bad
    assert len(e.asked) == 1


def test_the_status_carries_the_menu_with_each_scopes_refusal(served):                  # noqa: F811
    _, proxy = served()
    clusters = call(proxy, "GET", "/lb/status")[1]["clusters"]
    for c in clusters.values():
        got = c["kv_retention"]["scopes"]
        assert [s["key"] for s in got] == [s.key for s in MENU]
        assert all(set(s) == {"key", "scope", "label", "refused"} for s in got)


# ── the idle clock: garbage collection by last use ─────────────────────────────────────────────────────────────────

def test_the_idle_clock_drops_what_was_unused_for_its_hours_even_while_the_server_serves():
    """A context used every few minutes for an hour is never unused for an hour: it survives."""
    t = [10_000.0]
    kv, b = retention(e := Evicting(), hours=2, now=lambda: t[0], inflight=1, last_used_at=10_000.0)
    sglang(kv)
    kv.idle_tick()
    assert e.bodies == [{"older_than_s": 7200}], "busy or not: the engine walks only what nobody used for 2 h"
    t[0] += 60
    kv.idle_tick()
    assert len(e.bodies) == 1, "once a sweep period, not every tick"
    t[0] += SWEEP_PERIOD_S
    kv.idle_tick()
    assert len(e.bodies) == 2 and e.asked == [EVICT, EVICT], "never the flush"


def test_the_idle_clock_on_a_build_that_drops_only_all_waits_for_the_whole_server_to_be_unused():
    """Without last use per entry, "unused for N h" holds of everything only when the server was: then the flush."""
    t = [10_000.0]
    kv, b = retention(e := Evicting(), hours=1, now=lambda: t[0], last_used_at=10_000.0)
    sglang(kv, "fleet.4")
    t[0] += 3600
    kv.idle_tick()
    assert e.asked == [FLUSH]


def test_the_fleets_hours_reach_back_a_day_at_most():
    from tests.fleet_files import PAIR
    from tests.test_fleet import _fleet as parse
    line = "    control: ssh\n"
    assert parse(PAIR.replace(line, line + "    kv_idle_clear_hours: 24\n", 1)).clusters["pair"].kv_idle_clear_hours == 24
    with pytest.raises(ValueError, match="kv_idle_clear_hours.*24"):
        parse(PAIR.replace(line, line + "    kv_idle_clear_hours: 25\n", 1))
    # just past a day: rounds to 1440 minutes, still refused (the clause beside the rounding)
    with pytest.raises(ValueError, match="kv_idle_clear_hours.*24"):
        parse(PAIR.replace(line, line + "    kv_idle_clear_hours: 24.005\n", 1))
