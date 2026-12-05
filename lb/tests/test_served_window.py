"""THE WINDOW A SERVER SERVES (vllm_lb/served_window.py, hub.py, models_view.py).

2026-11: while the TP=2 pair ran TensorFold (`qwen3.8-flash-next-tensorfold-nvfp4`), the gateway's /v1/models said
`"max_model_len": null` — TensorFold's own listing carries ids only, and the probe read the window nowhere else — so
fullclaudevllm, which sizes Claude Code from `data[0].max_model_len` and refuses without a number, blocked every
session. The window such an engine serves is the one it was LAUNCHED with (the pair's launch record, `tp-rank up`'s
`<max_model_len>` = TensorFold's `--context`); nothing determinable is a null WITH its reason, never a stand-in number.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from vllm_lb.config import Config, parse_hosts
from vllm_lb.hub import Hub
from vllm_lb.models_view import models_payload
from vllm_lb.served_window import ENGINE, LAUNCH, served_window

URL = "http://head:8100"
TF = "Qwen/Qwen3.8-Flash-Next-TensorFold"


# ── the rule, pure ───────────────────────────────────────────────────────────────────────────────

def test_an_engine_that_lists_no_window_serves_the_one_it_was_launched_with():
    w = served_window(stated=None, engine_key="tensorfold", launch_window=131072, build="native")
    assert (w.value, w.source, w.why) == (131072, LAUNCH, "")


def test_a_window_the_engine_states_is_its_own_whatever_the_launch_says():
    w = served_window(stated=65536, engine_key="tensorfold", launch_window=131072, build="native")
    assert (w.value, w.source) == (65536, ENGINE)


def test_where_a_window_is_stated_is_the_launched_builds_and_unrecorded_it_is_told_only_when_every_build_agrees():
    """`window_in_models` is a BUILD's fact (library/images/<engine>.yml, capabilities.py): TensorFold's native server
    lists no window, its other builds' listings were never read — so a TensorFold head with no recorded build is null,
    naming the builds that differ; a vLLM head with none is read as every vLLM build states (its own listing)."""
    w = served_window(stated=None, engine_key="tensorfold", launch_window=131072)
    assert w.value is None and "native: False" in w.why and "launch_build" in w.why, w.why
    w = served_window(stated=None, engine_key="tensorfold", launch_window=131072, build="py066")
    assert w.value is None and "not established" in w.why and "build py066" in w.why, w.why
    w = served_window(stated=None, engine_key="tensorfold", launch_window=131072, build="nope")
    assert w.value is None and "does not have" in w.why, w.why
    w = served_window(stated=None, engine_key="vllm", launch_window=131072)
    assert w.value is None and "every build" in w.why and "nothing is put in its place" in w.why, w.why


@pytest.mark.parametrize("kwargs, says", [
    ({"engine_key": "tensorfold", "launch_window": None, "build": "native"}, "no launch of it is recorded"),
    ({"engine_key": "tensorfold", "launch_window": "131072", "build": "native"}, "not a token count"),
    ({"engine_key": "tensorfold", "launch_window": 0, "build": "native"}, "not a token count"),
    # vLLM and SGLang list the window: one that lists none is broken, and its launch is NOT put in its place.
    ({"engine_key": "vllm", "launch_window": 131072}, "nothing is put in its place"),
    ({"engine_key": "sglang", "launch_window": 131072}, "nothing is put in its place"),
    ({"engine_key": None, "launch_window": 131072}, "names no engine"),
    ({"engine_key": "llama.cpp", "launch_window": 131072}, "does not know"),
    ({"engine_key": "nemo", "launch_window": 131072}, "not established"),
])
def test_nothing_determinable_is_null_and_says_why_never_a_number(kwargs, says):
    w = served_window(stated=None, **kwargs)
    assert w.value is None and w.source is None
    assert says in w.why and "max_model_len" in w.why


# ── the gateway: probe → hub → /v1/models ────────────────────────────────────────────────────────

def _hub() -> Hub:
    cfg = Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="", cluster_name="pair", cluster_url=URL, broker_enabled=False,
                 cluster_hosts=parse_hosts("a-gpu=a=user@10.0.0.1=10.9.0.1,b-gpu=b=user@10.0.0.2=10.9.0.2"))
    return Hub(cfg)


def _probe_tensorfold(hub: Hub, *, at: float = 1.0) -> None:
    """What probe.py returns for a live TensorFold head: its /v1/models names an id and NO window, its /metrics speaks
    the `tensorfold:` vocabulary (engine_metrics.parse_tensorfold_metrics sets `engine`)."""
    hub.update_backend(URL, live=True, served_models=(TF,), model_roots=(), max_model_len=None, waiting=0,
                       running=0, depth_known=True, last_probe_at=at, last_error="",
                       scrape={"engine": "tensorfold"})


def _held(launch_window) -> dict:
    return {"configured": True, "held": True, "max_depth": 16, "desired": {"mode": "cluster"},
            "effective": {"model_choice": "qwen3.8-flash-next-tensorfold-nvfp4", "generation": 7,
                          "max_model_len": launch_window} if launch_window else None,
            "launch_window": launch_window, "launch_build": "native" if launch_window else None}


def _listed(hub: Hub) -> dict:
    return models_payload(hub.snapshot(), hub.cfg)["data"][0]


def test_a_tensorfold_head_reports_the_window_its_launch_was_started_with():
    hub = _hub()
    hub.set_cluster(_held(131072), "pair")
    _probe_tensorfold(hub)
    m = _listed(hub)
    # the load balancer's established window (lb_window.py), READ from this head's launch
    assert (m["id"], m["max_model_len"], m["max_model_len_source"]) == (TF, 131072, "load_balancer")
    assert m["max_model_len_read_from"] == {"server": "pair", "source": LAUNCH}
    assert "max_model_len_why" not in m
    # The window the rest of the LB reads is the same one (cluster_loop's loaded_model, the chat's budget).
    assert hub.backend_for(URL).max_model_len == 131072


def test_a_view_published_after_the_probe_resolves_the_window_without_waiting_a_probe():
    hub = _hub()
    hub.set_cluster(_held(None), "pair")
    _probe_tensorfold(hub)
    assert _listed(hub)["max_model_len"] is None
    hub.set_cluster(_held(131072), "pair")
    assert _listed(hub)["max_model_len"] == 131072


def test_a_tensorfold_head_with_no_recorded_launch_is_null_with_the_reason_logged_and_listed(caplog):
    hub = _hub()
    hub.set_cluster(_held(None), "pair")
    with caplog.at_level(logging.WARNING, logger="vllm_lb.hub"):
        _probe_tensorfold(hub)
        _probe_tensorfold(hub, at=2.0)
    m = _listed(hub)
    assert m["max_model_len"] is None and m["max_model_len_source"] is None
    assert "TensorFold" in m["max_model_len_why"] and "no launch of it is recorded" in m["max_model_len_why"]
    said = [r for r in caplog.records if "[window]" in r.getMessage()]
    assert len(said) == 1, "logged loudly — once per reason, not once per probe"
    assert URL in said[0].getMessage() and "no launch of it is recorded" in said[0].getMessage()


def test_a_vllm_head_keeps_the_window_it_states_and_no_launch_replaces_one_it_omits():
    hub = _hub()
    hub.set_cluster({**_held(131072), "launch_build": "fleet.5"}, "pair")     # an SGLang launch: its build's fact
    hub.update_backend(URL, live=True, served_models=("Qwen/Qwen3.8-27B",), max_model_len=262144,
                       last_probe_at=1.0, scrape={"engine": "sglang"})
    m = _listed(hub)
    assert (m["max_model_len"], m["max_model_len_source"], m["max_model_len_read_from"]["source"]) == (
        262144, "load_balancer", ENGINE)
    hub.update_backend(URL, live=True, served_models=("Qwen/Qwen3.8-27B",), max_model_len=None,
                       last_probe_at=2.0, scrape={"engine": "sglang"})
    m = _listed(hub)
    assert m["max_model_len"] is None and "nothing is put in its place" in m["max_model_len_why"]


def test_the_pair_loop_publishes_the_window_its_launch_was_started_with(broker_db, tmp_path):
    """End to end through the pair's own loop: a Start at 131,072 tokens, a TensorFold head whose /v1/models lists no
    window — the gateway lists the launch's 131,072."""
    from tests.test_cluster_loop import LIVE_TP, TP, World, Writes
    world = World(tmp_path, Writes())
    tf = "qwen3.8-flash-next-tensorfold-nvfp4"
    served = world.store.catalog.get(tf).served_name
    world.run_to_running(model_choice=tf, serves=served, max_model_len=131072, max_num_seqs=12)
    world.prober.table[TP] = {**LIVE_TP, "served_models": (served,), "max_model_len": None,
                              "scrape": {"engine": "tensorfold"}}
    v = world.tick()
    assert v["launch_window"] == v["effective"]["max_model_len"] == 131072
    assert v["launch_build"] == world.store.catalog.get(tf).profile("cluster").build == "native", \
        "the build the launch ran: where its window is stated (library/images/tensorfold.yml)"
    m = models_payload(world.hub.snapshot(), world.cfg)["data"][0]
    assert (m["max_model_len"], m["max_model_len_source"], m["max_model_len_read_from"]["source"]) == (
        131072, "load_balancer", LAUNCH)


# ── a ONE-BOX node its host's applier started (control local) ────────────────────────────────────

def _tf_node(tmp_path):
    """A node as the board starts it: a one-box TensorFold 27B node this LB REQUESTS and its host's applier applies, its
    launch block at 131,072 tokens (what `node_env` renders as EDGE_NODE_MAX_MODEL_LEN, the engine's `--context`)."""
    from tests.test_cluster_local import Local
    from tests.test_cluster_one_host import DOWN
    from tests.test_tensorfold_node import fleet
    from vllm_lb import node_control as nc
    node = Local(tmp_path, DOWN, fleet=fleet().replace("box-a", "node-a"))
    node.tick()
    nc.IntentStore(node.cfg.cluster_state_path).write(
        "up", {"model": "qwen3.8-27b-tensorfold-nvfp4@uncensored", "max_num_seqs": 8, "max_model_len": 131072,
               "kv_cache_memory": 60 * 2**30}, now=node.clock.t)
    node.tick()                                                             # released
    return node


def _tf_serving(node, applied: bool = True):
    from tests.test_cluster_one_host import NODE, scrape
    served = "Qwen/Qwen3.8-27B-TensorFold-NVFP4"
    if applied:
        node.beat(applied=node.applied(), container={"status": "running", "exit_code": 0, "restarts": 0})
    node.prober.table[NODE] = {"live": True, "served_models": (served,), "max_model_len": None, "waiting": 0,
                               "running": 0, "depth_known": True, "last_error": "",
                               "scrape": {**scrape(), "engine": "tensorfold"}}
    node.tick()
    return node.tick()


def test_a_node_its_applier_started_serves_the_window_its_applied_launch_set(tmp_path):
    """Live 2026-12-04: two one-box TensorFold 27B nodes started from the board listed `max_model_len:
    null` — the window was read only from the PAIR's launch record. A node's launch is the intent its host APPLIED: its
    `max_model_len` is the `--context` the engine runs with, published as the pair's is (`launch_window`), with the build
    that serves the model (`launch_build`: the one TensorFold build whose capabilities serve the 27B)."""
    from vllm_lb.models_view import models_payload
    node = _tf_node(tmp_path)
    v = _tf_serving(node)
    assert (v["launch_window"], v["launch_build"]) == (131072, "mia27b")
    m = models_payload(node.hub.snapshot(), node.cfg)["data"][0]
    assert (m["max_model_len"], m["max_model_len_source"], m["max_model_len_read_from"]["source"]) == (
        131072, "load_balancer", LAUNCH), m


def test_a_node_whose_launch_no_applier_reported_stays_null_and_says_why(tmp_path):
    """Serving, but no applied intent in the report (the host applied nothing this LB released): nothing records the
    window it runs, so its window stays null with the reason — never the launch block's figure as a guess."""
    node = _tf_node(tmp_path)
    v = _tf_serving(node, applied=False)
    assert (v["launch_window"], v["launch_build"]) == (None, None)
    from tests.test_cluster_one_host import NODE
    b = node.hub.backend_for(NODE)
    assert b.max_model_len is None and "no launch of it is recorded" in b.window_why, b.window_why


def test_the_build_a_node_launch_runs_is_the_one_build_of_its_engine_that_serves_the_model():
    """No node launch names its build (its image is pinned by id): the build is the ONE build of its engine whose
    capabilities (library/images/<engine>.yml) serve the checkpoint — none or several: None, with why."""
    from vllm_lb.catalog import ModelCatalog
    from vllm_lb.topology import node_build
    cat = ModelCatalog.load()
    assert node_build("tensorfold", cat.get("qwen3.8-27b-tensorfold-nvfp4")) == ("mia27b", "")
    build, why = node_build("vllm", cat.get("qwen3.8-27b-tensorfold-nvfp4"))
    assert build is None and why, why
    build, why = node_build("nope", cat.get("qwen3.8-27b-tensorfold-nvfp4"))
    assert build is None and "nope" in why


def test_the_mia27b_builds_listing_states_no_window_as_read_off_a_live_node():
    """library/images/tensorfold.yml builds.mia27b.window_in_models: false, sourced by the live probe of its /v1/models."""
    from vllm_lb.images import build_of
    f = build_of("tensorfold", "mia27b").capabilities.window_in_models
    assert f.value is False and "/v1/models" in f.source and "2026-12-04" in f.source, f


# ── a server that stops answering, and a launch that picked another choice ───────────────────────────

def _probe_dead(hub: Hub, *, at: float) -> None:
    """What probe.py returns for a server that answers nothing: not live, no listing, no scrape."""
    hub.update_backend(URL, live=False, served_models=(), model_roots=(), max_model_len=None, waiting=0, running=0,
                       depth_known=False, last_probe_at=at, last_error="connection refused", scrape=None)


def test_a_head_that_stops_answering_serves_no_window_and_is_not_explained(caplog):
    """A dead head after its launch window resolved: it serves nothing, so no window, no source — and no reason logged
    or listed (nothing is wrong with what the window would be: the server is down, which the board says elsewhere)."""
    hub = _hub()
    hub.set_cluster(_held(131072), "pair")
    _probe_tensorfold(hub)
    assert hub.backend_for(URL).window_source == LAUNCH
    with caplog.at_level(logging.WARNING, logger="vllm_lb.hub"):
        _probe_dead(hub, at=2.0)
    b = hub.backend_for(URL)
    assert (b.max_model_len, b.window_source, b.window_why) == (None, None, "")
    assert not [r for r in caplog.records if "[window]" in r.getMessage()]


def test_a_head_that_stops_answering_forgets_the_engine_that_answered_before():
    """The engine is what the LAST listing's scrape said: a dead probe names none, so the one a live probe read is
    dropped — a server that comes back as another engine is never resolved by the old one's rule."""
    hub = _hub()
    hub.set_cluster(_held(131072), "pair")
    _probe_tensorfold(hub)
    assert hub.backend_for(URL).engine == "tensorfold"
    _probe_dead(hub, at=2.0)
    assert hub.backend_for(URL).engine is None


def test_a_node_launch_that_selected_another_choice_publishes_that_choices_window_and_build():
    """Two choices on one node, run from different builds (the 27B on mia27b, Inkling on inkling2): an applied launch
    that picked Inkling publishes ITS build and the window it was applied with — never the boot default's."""
    from tests.test_image_per_model import INK, parsed
    from vllm_lb.topology import _launch_record, applied_launch, fleet_cluster
    cfg = SimpleNamespace(fleet=parsed(), cluster_name="node-a")
    cluster = fleet_cluster(cfg)
    assert cluster.model.ref != INK and node_build_of(cluster.model) == "mia27b", "the boot default is the 27B"
    launch = applied_launch(cluster, {"model": INK, "max_model_len": 262144})
    assert _launch_record(cfg, launch) == {"launch_window": 262144, "launch_build": "inkling2"}


def node_build_of(model) -> str | None:
    from vllm_lb.topology import node_build
    return node_build("tensorfold", model.spec)[0]
