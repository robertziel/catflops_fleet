"""KV RETENTION (vllm_lb/kv_retention.py): dropping what a server caches, by hand and after an idle stretch.

Each engine's own calls in its own order (SGLang: the flush, which it refuses unless idle, THEN the tier, whose clear
asks nobody), an engine that cannot be cleared refused in words, and never a step after one that was refused."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.fleet_files import PAIR
from tests.test_cluster_api import call, served                       # noqa: F401  (fixture)
from tests.test_fleet import _fleet as parse
from vllm_lb import events
from vllm_lb.catalog import ModelCatalog, document
from vllm_lb.kv_engines import ENGINES
from vllm_lb.kv_retention import KvRefused, KvRetention
from vllm_lb.state import CLUSTER, Backend

SGLANG, VLLM = "qwen3.8-27b-sglang-dflash2", "qwen3.8-flash-next-hibrid48"
URL = "http://192.0.2.10:8100"
FLUSH, DISK = f"{URL}/flush_cache", f"{URL}/hicache/storage-backend/clear"


class Engine:
    """A stand-in server: answers each path as told and records the order it was asked in."""

    def __init__(self, **answers):
        self.answers, self.asked = answers, []

    def __call__(self, url, timeout_s, body=None):
        self.asked.append(url)
        got = self.answers.get("disk" if url == DISK else "flush", (200, "ok"))
        if isinstance(got, Exception):
            raise got
        return got


def retention(engine, *, model=SGLANG, tier=0, live=True, hours=None, now=None, **backend):
    b = Backend(CLUSTER, URL, cluster="pair", live=live, **backend)
    view = {"effective": {"model_choice": model, "kv_offload_gib": tier}}
    snap = SimpleNamespace(backends=[b], cluster_views=lambda: {"pair": view})
    hub = SimpleNamespace(snapshot=lambda: snap,
                          throughput=lambda b, now: {"kv_cache": {"used": 0, "cached": 1251177, "free": 10}})
    fleet = parse(PAIR)
    fleet = replace(fleet, clusters={"pair": replace(fleet.clusters["pair"], kv_idle_clear_hours=hours)})
    kv = KvRetention(SimpleNamespace(fleet=fleet), hub, ModelCatalog.from_dict(document()), call=engine,
                     clock=now or (lambda: 1000.0))
    return kv, b


def test_a_clear_drops_the_memory_and_says_what_was_cached():
    kv, _ = retention(e := Engine())
    done = kv.clear("pair", "someone")
    assert e.asked == [FLUSH], "no tier runs: its route is never called"
    assert done == {"at": 1000.0, "by": "someone", "dropped": ["memory"], "cached_tokens": 1251177}
    assert kv.view("pair", {"effective": {"model_choice": SGLANG}})["last"] == done


def test_a_running_tier_is_cleared_after_the_memory():
    kv, _ = retention(e := Engine(), tier=64)
    assert kv.clear("pair", "x")["dropped"] == ["memory", "disk"]
    assert e.asked == [FLUSH, DISK], "the tier's clear does not ask whether requests run; the flush does"


def test_a_busy_engine_refuses_and_the_tier_is_not_touched():
    kv, _ = retention(e := Engine(flush=(400, "Flush cache failed.\n")), tier=64)
    with pytest.raises(KvRefused, match="only while it is idle.*Flush cache failed") as exc:
        kv.clear("pair", "x")
    assert (exc.value.status, exc.value.kind) == (409, "kv_busy")
    assert e.asked == [FLUSH]
    assert kv.view("pair", {})["last"] is None, "nothing was dropped"


@pytest.mark.parametrize("arrived", [{"inflight": 1}, {"running": 1}, {"waiting": 1}])
def test_a_request_that_arrived_after_the_flush_keeps_the_tier(arrived):
    """The tier's clear asks nobody: what was true at the flush is read again before it."""
    kv, b = retention(None, tier=64)
    asked = []

    def call(url, timeout_s):
        asked.append(url)
        for key, value in arrived.items():
            setattr(b, key, value)
        return 200, "ok"
    kv._call = call
    with pytest.raises(KvRefused, match="memory is dropped.*requests arrived") as exc:
        kv.clear("pair", "x")
    assert (exc.value.status, exc.value.kind) == (409, "kv_disk_kept") and asked == [FLUSH]
    assert kv.view("pair", {})["last"]["dropped"] == ["memory"]


@pytest.mark.parametrize("answer, kind", [((400, "no"), "kv_disk_kept"), (OSError("timed out"), "kv_no_answer")])
def test_a_tier_that_was_not_cleared_is_said_with_what_was(answer, kind):
    kv, _ = retention(Engine(disk=answer), tier=64)
    with pytest.raises(KvRefused, match="memory") as exc:
        kv.clear("pair", "x")
    assert (exc.value.status, exc.value.kind) == (502, kind)
    assert kv.view("pair", {})["last"]["dropped"] == ["memory"]


def test_a_server_that_does_not_answer_is_said_and_nothing_is_claimed():
    kv, _ = retention(Engine(flush=OSError("refused")))
    with pytest.raises(KvRefused, match="no answer") as exc:
        kv.clear("pair", "x")
    assert exc.value.kind == "kv_no_answer" and kv.view("pair", {})["last"] is None


def test_an_answer_that_is_not_http_is_no_answer():
    import socket
    import threading
    from vllm_lb.kv_retention import post
    srv = socket.create_server(("127.0.0.1", 0))

    def garble():
        conn, _ = srv.accept()
        conn.recv(4096)
        conn.sendall(b"not http at all\r\n\r\n")
        conn.close()
    threading.Thread(target=garble, daemon=True).start()
    with pytest.raises(OSError, match="not http"):
        post(f"http://127.0.0.1:{srv.getsockname()[1]}/flush_cache", 5)
    srv.close()


def test_one_servers_failed_tick_does_not_keep_the_others_from_theirs(caplog):
    kv, b = retention(Engine(), hours=1, now=lambda: 1e9, last_used_at=1.0)
    kv._call = lambda *_: 1 / 0
    kv.idle_tick()
    assert "pair" in caplog.text and "division by zero" in caplog.text


@pytest.mark.parametrize("model", [VLLM, "qwen3.8-flash-next-tensorfold-nvfp4"])
def test_an_engine_that_takes_no_clear_is_refused_in_words_and_never_called(model):
    kv, _ = retention(e := Engine(), model=model)
    with pytest.raises(KvRefused) as exc:
        kv.clear("pair", "x")
    assert exc.value.kind == "kv_not_clearable" and e.asked == []
    assert kv.view("pair", {"effective": {"model_choice": model}})["refused"]


def test_every_engine_the_library_names_says_either_its_steps_or_why_not():
    """An engine the fleet can run but nobody described is a mistake, never "keeps nothing"."""
    from vllm_lb.engine_library import engines
    from vllm_lb.kv_engines import kv_cache
    assert set(ENGINES) == set(engines())
    for word, cache in ENGINES.items():
        assert cache.refused or cache.steps(True), word
    assert kv_cache(None).refused == "no engine is known for this server"
    with pytest.raises(ValueError, match="no KV clear is known for engine 'mystery'.*sglang"):
        kv_cache("mystery")


def test_a_server_that_is_not_serving_has_nothing_to_drop():
    kv, _ = retention(e := Engine(), live=False)
    with pytest.raises(KvRefused, match="not serving"):
        kv.clear("pair", "x")
    assert e.asked == []


def test_a_second_clear_while_one_runs_is_refused():
    kv, _ = retention(None)

    def call(url, timeout_s):
        with pytest.raises(KvRefused, match="already"):
            kv.clear("pair", "second")
        assert kv.view("pair", {})["clearing"] is True
        return 200, "ok"
    kv._call = call
    kv.clear("pair", "first")
    assert kv.view("pair", {})["clearing"] is False


# ── the idle clock ──────────────────────────────────────────────────────────────────────────────────────

def test_an_idle_server_is_cleared_once_per_idle_stretch():
    t = [10_000.0]
    kv, b = retention(e := Engine(), hours=2, now=lambda: t[0], last_used_at=10_000.0)
    t[0] += 2 * 3600 - 1
    kv.idle_tick()
    assert e.asked == []
    t[0] += 1
    kv.idle_tick()
    kv.idle_tick()
    assert e.asked == [FLUSH], "once, not at every tick after"
    b.last_used_at = t[0]
    t[0] += 2 * 3600
    kv.idle_tick()
    assert e.asked == [FLUSH, FLUSH], "a new idle stretch"


def test_a_server_never_used_through_this_gateway_is_idle_since_the_gateway_started():
    t = [10_000.0]
    kv, _ = retention(e := Engine(), hours=1, now=lambda: t[0])
    kv.idle_tick()
    assert e.asked == []
    t[0] += 3600
    kv.idle_tick()
    assert e.asked == [FLUSH]


@pytest.mark.parametrize("busy", [{"inflight": 1}, {"running": 1}, {"waiting": 1}, {"live": False}])
def test_a_busy_or_absent_server_is_not_cleared(busy):
    kv, _ = retention(e := Engine(), **{"hours": 1, "now": lambda: 1e9, "last_used_at": 1.0, **busy})
    kv.idle_tick()
    assert e.asked == []


def test_no_hours_stated_never_clears_and_starts_no_clock():
    kv, _ = retention(e := Engine(), hours=None, now=lambda: 1e9, last_used_at=1.0)
    kv.idle_tick()
    assert e.asked == [] and kv.watch(None) is None


def test_an_idle_clear_the_engine_refused_is_asked_again():
    kv, _ = retention(e := Engine(flush=(400, "busy")), hours=1, now=lambda: 1e9, last_used_at=1.0)
    kv.idle_tick()
    e.answers["flush"] = (200, "ok")
    kv.idle_tick()
    assert e.asked == [FLUSH, FLUSH]


@pytest.mark.parametrize("value", ["0", "-1", "true", "soon"])
def test_the_fleets_hours_are_a_positive_number(value):
    assert parse(PAIR).clusters["pair"].kv_idle_clear_hours is None
    line = "    control: ssh\n"
    stated = parse(PAIR.replace(line, line + "    kv_idle_clear_hours: 1.5\n", 1))
    assert stated.clusters["pair"].kv_idle_clear_hours == 1.5
    with pytest.raises(ValueError, match="kv_idle_clear_hours"):
        parse(PAIR.replace(line, line + f"    kv_idle_clear_hours: {value}\n", 1))


@pytest.mark.parametrize("engine", ["vllm", "tensorfold", "faster-whisper"])
def test_hours_on_a_node_whose_engine_cannot_be_cleared_are_refused_at_load(engine):
    """A node's engines are in the fleet file; a pair's is chosen at each Start, so its hours stand."""
    from vllm_lb.fleet import _idle_clear
    with pytest.raises(ValueError, match=f"clusters.n.kv_idle_clear_hours.*{engine}"):
        _idle_clear("clusters.n", {"kv_idle_clear_hours": 2}, [engine])
    assert _idle_clear("clusters.n", {"kv_idle_clear_hours": 2}, [engine, "sglang"]) == 2.0
    assert _idle_clear("clusters.n", {"kv_idle_clear_hours": 2}, []) == 2.0
    assert _idle_clear("clusters.n", {}, [engine]) is None


def test_the_loader_refuses_hours_on_a_node_whose_one_engine_keeps_no_kv():
    from tests.fleet_files import LOCAL_ON_PAIR_BOX
    line = "    control: local\n"
    assert line in LOCAL_ON_PAIR_BOX
    with pytest.raises(ValueError, match="clusters.speech.kv_idle_clear_hours: nemo: "):
        parse(LOCAL_ON_PAIR_BOX.replace(line, line + "    kv_idle_clear_hours: 2\n", 1))


def test_the_clock_runs_where_hours_are_stated_and_stops_when_told(monkeypatch):
    import threading
    from vllm_lb import kv_retention
    monkeypatch.setattr(kv_retention, "IDLE_PERIOD_S", 0.01)
    kv, _ = retention(Engine(), hours=1)
    ticked, stop = threading.Event(), threading.Event()
    kv.idle_tick = ticked.set
    thread = kv.watch(stop)
    assert ticked.wait(5)
    stop.set()
    thread.join(5)
    assert not thread.is_alive()


# ── the route ───────────────────────────────────────────────────────────────────────────────────────────

def test_the_route_clears_and_records_who_and_the_status_says_it(served, monkeypatch):      # noqa: F811
    got = []
    monkeypatch.setattr(events, "record", lambda kind, *a, **k: got.append((kind, k.get("by"))))
    _, proxy = served()
    kv, _ = retention(Engine())
    proxy.kv_retention = kv
    status, body = call(proxy, "POST", "/lb/clusters/pair/kv/clear", {"scope": "all"})
    assert status == 200 and body["cleared"]["dropped"] == ["memory"]
    assert got == [("kv.cleared", "an unnamed caller")] and "kv.cleared" in events.KINDS


def test_the_route_refuses_in_the_retentions_words(served):                                 # noqa: F811
    _, proxy = served()
    proxy.kv_retention, _ = retention(Engine(flush=(400, "busy")))
    status, body = call(proxy, "POST", "/lb/clusters/pair/kv/clear", {"scope": "all"})
    assert status == 409 and body["error"]["type"] == "kv_busy" and "idle" in body["error"]["message"]


def test_the_route_takes_json_only_and_no_get(served):                                      # noqa: F811
    import http.client
    _, proxy = served()
    proxy.kv_retention, _ = retention(e := Engine())
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
    conn.request("POST", "/lb/clusters/pair/kv/clear", body=b'{"scope": "all"}', headers={"Content-Type": "text/plain"})
    assert conn.getresponse().status == 415
    assert call(proxy, "GET", "/lb/clusters/pair/kv/clear")[0] != 200
    assert call(proxy, "POST", "/lb/clusters/nowhere/kv/clear", {"scope": "all"})[0] == 404
    assert e.asked == []


def test_a_member_may_not_clear(served):                                                    # noqa: F811
    import http.client
    _, proxy = served()
    proxy.kv_retention, _ = retention(e := Engine())
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
    conn.request("POST", "/lb/clusters/pair/kv/clear", body=b'{"scope": "all"}',
                 headers={"Content-Type": "application/json", "X-Vllm-Role": "member", "X-Vllm-Models": "m"})
    assert conn.getresponse().status == 403 and e.asked == []


def test_the_status_carries_each_clusters_retention(served):                                # noqa: F811
    _, proxy = served()
    clusters = call(proxy, "GET", "/lb/status")[1]["clusters"]
    assert clusters and all(set(c["kv_retention"]) == {"refused", "last", "clearing", "idle_clear_hours", "scopes"}
                            for c in clusters.values())


def test_a_member_is_not_told_who_cleared_what():
    from vllm_lb.roles import Member, member_status
    status = {"clusters": {"pair": {"serves": {"served_name": "m"}, "kv_retention": {"last": {"by": "someone"}}}}}
    got = member_status(status, Member(frozenset({"m"})), None)
    assert "pair" in got["clusters"] and "someone" not in str(got)


def test_one_engine_the_library_does_not_know_does_not_take_the_status_page_down():
    """/lb/status calls view() for every cluster: an unlisted engine is that cluster's refusal, never a 500."""
    kv, _ = retention(Engine())
    kv.engine = lambda name, view: "mystery"
    got = kv.view("pair", {"effective": {"model_choice": SGLANG}})
    assert "mystery" in got["refused"]
    with pytest.raises(KvRefused, match="mystery") as exc:
        kv.clear("pair", "x")
    assert exc.value.kind == "kv_not_clearable"
