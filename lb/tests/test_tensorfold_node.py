"""TENSORFOLD ON A ONE-HOST NODE, AND TWO NODES AS ONE MODEL.

The recipe (github.com/MiaAI-Lab/Qwen3.8-27B-DGX-Spark-TensorFold @ c11ff13: TensorFold v0.6.0 + five patches) serves the
27B from ONE GB10: the engine refuses NVFP4 weights across two. So each box runs its own node, and the gateway balances.

It PINS a KV pool at start and holds it (patch 0005), so a launch names the pool — the recipe's `auto` sizes it from what
happens to be free — and its fit is the pool plus what the engine holds beside it.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from vllm_lb.catalog import ModelCatalog, document
from vllm_lb.config import ClusterConfig, Config
from vllm_lb.fleet import ENGINES, node_env, parse_fleet, validate_launch
from tests.routing import serving
from vllm_lb.router import choose
from vllm_lb.state import CLUSTER, VLLM, Backend, Snapshot
from tests.fakes import HUNG_S

NVFP4 = "qwen3.8-27b-tensorfold-nvfp4"
MLX = "qwen3.8-27b-tensorfold-mlx"
IMAGE = "sha256:" + "3" * 64
GIB = 2**30
#: A GB10's RAM in GiB (its type's 128 GB): a test box's pool `bound` is had by keeping the rest free (memory_free).
GB10_GIB = 128e9 / GIB


def fleet(pool_gib=60, seats=8, bound=110, extra="", second=False, second_model=None,
          choices=f"[{NVFP4}@uncensored, {MLX}]"):
    pin = f"      kv_cache_memory: {pool_gib * GIB}\n" if pool_gib else ""

    def cluster(name, box, model=None):
        model = model or f"{NVFP4}@uncensored"
        return f"""  {name}:
    load_balancer: chat
    control: local
    protocols: [anthropic_messages, openai_chat]
    model: {model}
    url: http://{box}:8000
    launch:
      image: "{IMAGE}"
      max_model_len: 131072
      max_num_seqs: {seats}
      gpu_memory_utilization: 0.9
{pin}      tool_call_parser: unused
      choices: {choices}
{extra}    boxes: [{box}]
"""

    def box(name):
        return f"""  {name}:
    hostname: {name}-host
    label: {name}-gpu
    platform: linux/arm64
    node_limits: {{memory_gib: 110, cpus: 16, pids: 4096, nice: 10, crash_restarts: 5}}
    cards:
      - {{index: 0, type: gb10, serves: true}}
"""
    groups = "box_groups:\n  box-a: {boxes: [box-a]}\n" + ("  box-b: {boxes: [box-b]}\n" if second else "")
    return ("gateway: {box: box-a}\n"
            + f"memory_free: {{ram_gib: {GB10_GIB - bound!r}, vram_gib: 0.5}}\n" + groups + "boxes:\n" + box("box-a")
            + (box("box-b") if second else "") + "servers:\n"
            + cluster("node-a", "box-a") + (cluster("node-b", "box-b", second_model) if second else "") + "load_balancers:\n  chat: {port: none, task: chat, default: true, names: [], loose: [node-a]}\n")


def stated(gib=34.0):
    """The shipped catalog with what the engine holds beside its pool STATED: nobody has measured it yet."""
    raw = document()
    for row in raw["models"]:
        if row["id"] in (NVFP4, MLX):
            row["engine_memory"] = {"gib": gib, "max_num_seqs": 8, "source": "test: a measured figure"}
    return ModelCatalog.from_dict(raw)


def parsed(**kw):
    return parse_fleet(fleet(**kw), "fleet.yml", catalog=stated())


def test_the_mlx_row_starts_only_once_its_memory_is_measured_on_a_box():
    """The recipe's README figures are another machine's: on unified memory a wrong one freezes the box. Refused for
    that choice alone: the NVFP4 boot default, measured, still launches."""
    assert ModelCatalog.load().get(MLX).engine_memory is None
    node = parse_fleet(fleet(), "fleet.yml").servers["node-a"]
    assert "states no engine_memory" in node.refused[MLX] and node.unlaunchable == ""
    with pytest.raises(ValueError, match="states no engine_memory"):
        validate_launch(node, {"model": MLX})


def test_the_nvfp4_row_states_what_the_engine_asks_beside_its_pool():
    """Measured 2026-12-01 on both boxes: the engine's own start estimate less the pool it was given, the same 28.0."""
    memory = ModelCatalog.load().get(NVFP4).engine_memory
    assert memory.gib == 28.0 and memory.max_num_seqs == 8
    assert 89.99 - 62 == pytest.approx(28, abs=0.02) and 83.99 - 56 == pytest.approx(28, abs=0.02)
    node = parse_fleet(fleet(choices=f"[{NVFP4}@uncensored]"), "fleet.yml").servers["node-a"]
    assert node.unlaunchable == ""


def env(f, overrides=None):
    return dict(line.split("=", 1) for line in node_env(f, "node-a", overrides or {}))


def test_both_rows_run_on_the_tensorfold_node_engine_and_name_what_the_panel_can_turn():
    for row in (NVFP4, MLX):
        assert ModelCatalog.load().get(row).node_engine == "tensorfold"
    tf = ENGINES["tensorfold"]
    assert tf.vocabulary == "tensorfold"
    assert [s.key for s in tf.settings("chat")] == ["model", "max_num_seqs", "max_model_len", "kv_cache_memory"]


def test_the_two_rows_are_two_names_so_different_weights_are_never_balanced_as_one():
    names = {ModelCatalog.load().get(r).served_name for r in (NVFP4, MLX)}
    assert len(names) == 2


def test_the_node_is_told_its_checkpoint_its_drafter_and_its_pool():
    e = env(parsed())
    assert (e["EDGE_NODE_ENGINE"], e["EDGE_NODE_IMAGE"]) == ("tensorfold", IMAGE)
    assert e["EDGE_NODE_MODEL"] == "Qwen3.8-27B-NVFP4_uncensored" and e["EDGE_NODE_DRAFT"] == "Qwen3.8-27B-DFlash2"
    assert e["EDGE_NODE_KV_POOL_GIB"] == "60"
    assert (e["EDGE_NODE_MAX_NUM_SEQS"], e["EDGE_NODE_MAX_MODEL_LEN"]) == ("8", "131072")
    assert e["EDGE_NODE_VISION"] == "", "the engine refuses images on an NVFP4 checkpoint"
    assert e["EDGE_NODE_MFU_PATCH"] == "off"
    for other in ("EDGE_NODE_GPU_MEM_UTIL", "EDGE_NODE_TOOL_CALL_PARSER", "EDGE_NODE_KV_CACHE_MEMORY"):
        assert other not in e, f"{other} is another engine's"


def test_the_mlx_row_takes_images():
    assert env(parsed(), {"model": MLX})["EDGE_NODE_VISION"] == "1"


def test_a_launch_with_no_pool_is_refused_never_sized_from_what_is_free():
    assert "kv_cache_memory" in parsed(pool_gib=0).servers["node-a"].unlaunchable, "declared, not run"


def test_a_pool_that_is_no_whole_gib_is_refused():
    with pytest.raises(ValueError, match="whole GiB"):
        validate_launch(parsed().servers["node-a"], {"kv_cache_memory": 60 * GIB + 1})


def test_the_fit_is_the_pool_plus_what_the_engine_holds_beside_it():
    c = parsed(pool_gib=60).servers["node-a"]
    beside = c.model.spec.engine_memory.gib
    assert ENGINES["tensorfold"].pool_gib(c.model, c.serving_cards[0].type, c.launch) == pytest.approx(60 + beside)
    with pytest.raises(ValueError, match="kept free"):
        validate_launch(c, {"kv_cache_memory": 80 * GIB})


def test_more_streams_than_the_figure_was_stated_at_are_refused():
    with pytest.raises(ValueError, match=r"1\.\.8, got 9"):
        validate_launch(parsed().servers["node-a"], {"max_num_seqs": 9})


@pytest.mark.parametrize("key, value", [("max_num_batched_tokens", 2048), ("kv_offload_ram_gib", 8)])
def test_a_setting_tensorfold_does_not_read_is_refused(key, value):
    with pytest.raises(ValueError, match=f"tensorfold, which takes no {key}"):
        validate_launch(parsed().servers["node-a"], {key: value})


# ── two nodes, one model ────────────────────────────────────────────────────────────────────────────────

NAME = "Qwen/Qwen3.8-27B-TensorFold-NVFP4"


def config(**kw):
    f = parsed(second=True, **kw)
    from vllm_lb.config import topology_of
    return Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="", fleet=f, **topology_of(f))


def node(cluster, url, *, live=True, names=(NAME,), **kw):
    # serving its load balancer's window (lb_window.py: a live node off it is not routed to)
    return Backend(url=url, kind=CLUSTER, live=live, cluster=cluster, served_models=names if live else (),
                   depth_known=True, **{"max_model_len": 131072, **kw})


def snap(*backends):
    return Snapshot(now=100.0, backends=list(backends), leases=[], last_request_at=None, last_pressure_at=None,
                    db_ok=True, extra={"clusters": {b.cluster: {"held": True, "max_depth": 8}
                                                    for b in backends if b.cluster}})


A, B = node("node-a", "http://a:8000"), node("node-b", "http://b:8000")


@pytest.mark.parametrize("model", [None, "qwen3.8:latest", NAME])
def test_a_request_reaches_both_nodes_whatever_it_calls_the_model(model):
    """A loose name went to the default cluster ALONE: one of two nodes serving the same model."""
    assert {b.cluster for b in serving(snap(A, B), config(), model)} == {"node-a", "node-b"}


def test_the_shallower_node_takes_the_next_request():
    cfg = config()
    assert choose(snap(node("node-a", "http://a:8000", running=3), B), cfg).cluster == "node-b"
    assert choose(snap(A, node("node-b", "http://b:8000", running=3)), cfg).cluster == "node-a"


def test_the_default_node_down_leaves_its_replica_serving():
    """The same model on another box is no substitute: it is what the request asked for. Its name is the fleet's, for a
    server that is down says none."""
    s = snap(node("node-a", "http://a:8000", live=False), B)
    assert choose(s, config()).cluster == "node-b"


def test_a_cluster_serving_another_model_is_never_a_replica():
    other = node("node-b", "http://b:8000", names=("Qwen/Qwen3.8-27B-TensorFold-MLX",))
    cfg = config(second_model=MLX)
    assert {b.cluster for b in serving(snap(A, other), cfg, "qwen3.8:latest")} == {"node-a"}


def test_a_cluster_sharing_only_part_of_the_defaults_names_is_not_a_replica():
    """Any-overlap on SELF-REPORTED names reopens AUDIT-FINAL P1-3 by a data string:
    node-b is declared the MLX row yet its engine also answers to the NVFP4 name — it is not the default's model, and
    the fleet's own declaration, not its name list, keeps the default's loose requests with the default."""
    cfg = config(second_model=MLX)
    multi = node("node-b", "http://b:8000", names=(NAME, "Qwen/Qwen3.8-27B-TensorFold-MLX"))
    assert {b.cluster for b in serving(snap(A, multi), cfg, None)} == {"node-a"}


def test_the_uncensored_twin_never_takes_the_originals_loose_traffic():
    """Both checkpoints of one row serve the same name, so name overlap alone would let the twin answer the
    original's unnamed traffic. The fleet's OWN launch decides: node-a launched from the
    original, node-b from its twin — two variants, two servers, no shared pool."""
    twin = node("node-b", "http://b:8000")                          # same served name, the row's twin
    cfg = config(second_model=NVFP4, choices=f"[{NVFP4}, {NVFP4}@uncensored, {MLX}]")   # node-a twin, node-b original
    assert {b.cluster for b in serving(snap(A, twin), cfg, None)} == {"node-a"}


def test_a_classic_server_is_still_offered_beside_them():
    """A classic server its load balancer walks AS ONE with the node (`loose: [[node-a, box-c-classic]]`) is offered
    beside it — and beside the node's replica."""
    from vllm_lb.config import topology_of
    text = fleet(second=True).replace("servers:\n", """  box-c:
    hostname: box-c-host
    label: box-c-gpu
    platform: linux/arm64
    cards:
      - {index: 0, type: gb10, serves: true}
servers:
  box-c-classic: {load_balancer: chat, control: broker, url: http://c:8000, boxes: [box-c]}
""").replace("loose: [node-a]", "loose: [[node-a, box-c-classic]]").replace(
        "  box-b: {boxes: [box-b]}\n", "  box-b: {boxes: [box-b]}\n  box-c: {boxes: [box-c]}\n", 1)
    f = parse_fleet(text, "fleet.yml", catalog=stated())
    cfg = Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="", fleet=f, **topology_of(f))
    classic = Backend(url="http://c:8000", kind=VLLM, live=True, host_label="box-c-gpu", served_models=("x",),
                      max_model_len=131072)
    assert {b.url for b in serving(snap(A, B, classic), cfg, None)} == {"http://a:8000", "http://b:8000",
                                                                        "http://c:8000"}


def test_a_classic_server_no_load_balancer_lists_is_offered_no_loose_request():
    """A backend the fleet file does not name is in no route: it is offered nothing."""
    stray = Backend(url="http://c:8000", kind=VLLM, live=True, host_label="box-z-gpu", served_models=("x",))
    assert {b.url for b in serving(snap(A, B, stray), config(), None)} == {"http://a:8000", "http://b:8000"}


# ── a chosen request counts from the moment it is chosen ────────────────────────────────────────────────
#
# Found on a live preview, 2026-11-30: 8 requests at once, two idle nodes, all 8 on one. A turn was counted only when its
# engine's HEADERS came back, so a server was empty to the router until then, or until the next probe.

def hub_of_two():
    from vllm_lb.hub import Hub
    cfg = config()
    hub = Hub(cfg)
    for b in hub._backends:
        b.live, b.served_models, b.depth_known, b.max_model_len = True, (NAME,), True, 131072
        hub.set_cluster({"configured": True, "state": "running", "held": True, "max_depth": 8}, name=b.cluster)
    return hub, cfg


def test_requests_chosen_before_any_engine_answers_are_split():
    hub, cfg = hub_of_two()
    pick = lambda snap: choose(snap, cfg)                                          # noqa: E731
    took = [hub.route(object(), pick)[1].cluster for _ in range(8)]
    assert sorted(took) == ["node-a"] * 4 + ["node-b"] * 4


def test_a_request_is_counted_once_whether_chosen_or_started_and_not_after_it_ends():
    hub, cfg = hub_of_two()
    turn = object()
    _, b = hub.route(turn, lambda snap: choose(snap, cfg))

    def load():
        seen = next(x for x in hub.snapshot().backends if x.url == b.url)
        return seen.inflight + seen.routed
    assert load() == 1
    hub.note_request_start(b.url, turn)
    assert load() == 1
    hub.unroute(turn)                                      # every way out of a request calls it: once is enough
    assert load() == 1
    hub.note_request_end(b.url)
    assert load() == 0


def test_a_request_that_moves_to_another_server_leaves_the_first():
    hub, cfg = hub_of_two()
    turn = object()
    _, first = hub.route(turn, lambda snap: choose(snap, cfg))
    _, second = hub.route(turn, lambda snap: choose(snap, cfg, exclude=frozenset({first.url})))
    assert {b.url: b.routed for b in hub.snapshot().backends} == {first.url: 0, second.url: 1}
    hub.unroute(turn)
    assert [b.routed for b in hub.snapshot().backends] == [0, 0]


def test_a_cluster_that_leaves_the_run_takes_its_chosen_requests_count_with_it():
    """Deactivated between the choice and the engine's answer: the request ends on its own error, never on a KeyError."""
    hub, cfg = hub_of_two()
    turn = object()
    _, b = hub.route(turn, lambda snap: choose(snap, cfg))
    hub.remove_cluster(b.cluster)
    hub.unroute(turn)
    assert [x.routed for x in hub.snapshot().backends] == [0]


def test_a_turn_in_flight_on_a_cluster_that_left_the_run_ends_without_an_error():
    hub, cfg = hub_of_two()
    turn = object()
    _, b = hub.route(turn, lambda snap: choose(snap, cfg))
    hub.note_request_start(b.url, turn)
    hub.remove_cluster(b.cluster)
    hub.note_usage(b.url, None)
    assert hub.note_response(b.url, 500) == 0
    hub.penalise(b.url, 5, "gone")
    hub.note_request_end(b.url)
    hub.note_request_start(b.url)                          # its headers came back after the cluster had left
    assert [x.inflight for x in hub.snapshot().backends] == [0]


@pytest.mark.parametrize("bad", ["../../etc", "/abs", "a b", "a\nEDGE_NODE_IMAGE=x"])
def test_a_drafter_folder_outside_the_models_directory_is_refused_and_never_reaches_the_node(bad):
    """It becomes a line of node.env and a path under /models: held to what every checkpoint's path is."""
    raw = document()
    next(r for r in raw["models"] if r["id"] == NVFP4)["node_draft"] = bad
    with pytest.raises(ValueError, match="node_draft"):
        ModelCatalog.from_dict(raw)


def test_what_is_dropped_for_a_cluster_that_left_the_run_is_said(caplog):
    hub, cfg = hub_of_two()
    hub.remove_cluster("node-a")
    with caplog.at_level("WARNING", logger="vllm_lb.hub"):
        hub.note_usage("http://box-a:8000", None)
    assert "http://box-a:8000" in caplog.text and "left the run" in caplog.text


def test_depth_counts_what_is_chosen_not_only_the_tie_break():
    a, b = node("node-a", "http://a:8000", routed=3), node("node-b", "http://b:8000", waiting=1)
    assert choose(snap(a, b), config()).cluster == "node-b"
    a, b = node("node-a", "http://a:8000", running=3, routed=3), node("node-b", "http://b:8000", waiting=5)
    assert choose(snap(a, b), config()).cluster == "node-a", "an engine already running them is not counted twice"


@pytest.mark.parametrize("ends", ["hangs up", "refuses", "answers"])
def test_a_request_however_it_ends_counts_against_no_server_afterwards(ends):
    import http.client
    import json
    import time

    from tests.fakes import FakeBackend
    from vllm_lb.config import VllmBox
    from vllm_lb.hub import Hub
    from vllm_lb.proxy import Proxy
    from vllm_lb.state import LEASE_RUNNING, Lease
    b = FakeBackend()
    b.drop_before_headers = ends == "hangs up"
    cfg = Config(endpoint_bind="", vllm_boxes=(VllmBox("box-a-gpu", "box-a", b.url),), listen_host="127.0.0.1", listen_port=0,
                 connect_timeout_s=2.0, cluster_hold_s=0)
    hub = Hub(cfg)
    back = hub.backend_for(b.url)
    back.live, back.served_models = True, ("qwen3.8:latest",)
    hub.set_leases([Lease(lease_id="r", job_id="j", created_at=0, status=LEASE_RUNNING, host_label="box-a-gpu",
                          box="box-a")])
    if ends == "refuses":
        b.close()
    proxy = Proxy(cfg, hub)
    proxy.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=30)
        conn.request("POST", "/v1/messages", body=json.dumps({"model": "qwen3.8:latest"}).encode(),
                     headers={"Content-Type": "application/json"})
        status = conn.getresponse().status
        assert (status == 200) == (ends == "answers"), status
        deadline = time.monotonic() + HUNG_S
        while (seen := hub.snapshot().backends[0]).routed or seen.inflight:
            assert time.monotonic() < deadline, f"{ends}: routed {seen.routed}, inflight {seen.inflight} for good"
            time.sleep(0.005)
    finally:
        proxy.stop()
        if ends != "refuses":
            b.close()


def test_the_boot_launch_of_the_mlx_row_takes_images_too():
    f = parse_fleet(fleet().replace(f"model: {NVFP4}@uncensored", f"model: {MLX}"), "fleet.yml", catalog=stated())
    assert f.servers["node-a"].launch.vision is True
    assert f.servers["node-a"].launch.draft == "Qwen3.8-27B-DFlash2"


@pytest.mark.parametrize("pin", [0, -1, True, "60", 1.5])
def test_the_fit_line_says_nothing_for_a_pool_that_is_no_number_of_bytes(pin):
    c = parsed().servers["node-a"]
    assert ENGINES["tensorfold"].fit_view(c.model, c, {"kv_cache_memory": pin}) is None
    assert "60 pool + 34 engine" in ENGINES["tensorfold"].fit_view(c.model, c, {})["text"]


# ── Inkling 2 Mini (the inkling2-loop family) on the same engine ─────────────────────────────────────────
#
# github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold @ 3c1c460c (recipe v3.5: TensorFold's inkling2-mini-c4
# dc2ca8a + its 50 patches): a looped MoE (26.4B total, 3.4B active) that ONE box serves with a DFlash2 drafter and
# the checkpoint's own native vision tower. Its image pins no KV pool (the engine sizes the streams' windows from
# --parallel x --context and gives the rest to the prompt cache past its reserve) — the launch still NAMES that KV,
# whole GiB, and the fit gate charges it, the same as the 27B rows.

INK = "inkling-2-mini-tensorfold-nvfp4"
INK_UNC = "inkling-2-mini-derisked-tensorfold-nvfp4"      # its Uncensored VERSION (recipe.yml versions), no variant


def ink_fleet(pool_gib=37, seats=8, bound=114, uncensored=False, context=262144):
    pin = f"      kv_cache_memory: {pool_gib * GIB}\n" if pool_gib else ""
    model = INK_UNC if uncensored else INK
    return f"""gateway: {{box: box-a}}
memory_free: {{ram_gib: {GB10_GIB - bound!r}, vram_gib: 0.5}}
box_groups:
  box-a: {{boxes: [box-a]}}
boxes:
  box-a:
    hostname: box-a-host
    label: box-a-gpu
    platform: linux/arm64
    node_limits: {{memory_gib: 110, cpus: 16, pids: 4096, nice: 10, crash_restarts: 5}}
    cards:
      - {{index: 0, type: gb10, serves: true}}
servers:
  node-a:
    load_balancer: chat
    control: local
    protocols: [anthropic_messages, openai_chat]
    model: {model}
    url: http://box-a:8000
    launch:
      image: "{IMAGE}"
      max_model_len: {context}
      max_num_seqs: {seats}
      gpu_memory_utilization: 0.9
{pin}      tool_call_parser: unused
      choices: [{INK}, {INK_UNC}]
    boxes: [box-a]
load_balancers:
  chat: {{port: none, task: chat, default: true, names: [], loose: [node-a]}}
"""


def ink_parsed(gib=23.0, **kw):
    raw = document()
    for row in raw["models"]:
        if row["id"] == INK:
            row["engine_memory"] = {"gib": gib, "max_num_seqs": 8, "source": "test: a measured figure"}
    return parse_fleet(ink_fleet(**kw), "fleet.yml", catalog=ModelCatalog.from_dict(raw))


def ink_env(f, overrides=None):
    return dict(line.split("=", 1) for line in node_env(f, "node-a", overrides or {}))


def test_the_inkling_row_runs_on_the_tensorfold_node_engine_with_the_memory_measured_on_this_fleet():
    """The recipe's README figures are another box's: on unified memory a wrong one freezes the box. Measured
    2026-12-04 on one GB10 at the recipe's own settings: 65.23 GiB peak, 8 x 4.91 GiB of streams — 25.95 beside them."""
    row = ModelCatalog.load().get(INK)
    assert row.node_engine == "tensorfold"
    assert row.engine_memory is not None and row.engine_memory.gib == 26.0 and row.engine_memory.max_num_seqs == 8
    assert "measured 2026-12-04" in row.engine_memory.source
    assert row.vision is True, "the checkpoint's own inkling2_vision tower is on by the recipe's default"
    assert row.uncensored is None, "the Derisked weights are the recipe's Uncensored VERSION: never the original's default"
    assert row.served_name == "thinkingmachines/Inkling-2-Mini"


def test_the_inkling_node_is_told_its_upstream_checkpoint_its_drafter_and_its_images():
    e = ink_env(ink_parsed())
    assert (e["EDGE_NODE_ENGINE"], e["EDGE_NODE_IMAGE"]) == ("tensorfold", IMAGE)
    assert e["EDGE_NODE_MODEL"] == "Inkling-2-Mini" and e["EDGE_NODE_DRAFT"] == "Inkling-2-Mini-DFlash2"
    assert e["EDGE_NODE_KV_POOL_GIB"] == "37"
    assert e["EDGE_NODE_VISION"] == "1"
    assert (e["EDGE_NODE_MAX_NUM_SEQS"], e["EDGE_NODE_MAX_MODEL_LEN"]) == ("8", "262144")


def test_the_inkling_uncensored_version_is_the_derisked_folder():
    assert ink_env(ink_parsed(uncensored=True))["EDGE_NODE_MODEL"] == "Inkling-2-Mini-Derisked"


def test_the_inkling_fit_is_the_streams_kV_plus_what_the_engine_holds_beside_it():
    c = ink_parsed().servers["node-a"]
    beside = c.model.spec.engine_memory.gib
    assert ENGINES["tensorfold"].pool_gib(c.model, c.serving_cards[0].type, c.launch) == pytest.approx(37 + beside)
    with pytest.raises(ValueError, match="kept free"):
        validate_launch(c, {"kv_cache_memory": 120 * GIB})


def test_more_streams_than_the_inkling_figure_allows_are_refused():
    with pytest.raises(ValueError, match=r"1\.\.8, got 9"):
        validate_launch(ink_parsed().servers["node-a"], {"max_num_seqs": 9})


def test_an_inkling_context_above_the_model_serving_limit_is_refused():
    with pytest.raises(ValueError, match=r"262,144"):
        validate_launch(ink_parsed().servers["node-a"], {"max_model_len": 262145})


def test_the_inkling_row_is_not_on_any_published_price_list():
    import json

    pricing = json.loads((Path(__file__).resolve().parents[1] / "vllm_lb" / "pricing.json").read_text())
    assert "unpriced" in pricing["own"][INK], "a price nobody published would be a number with no source"


# ── a declared ref WITH its variant is a name of the server declaring it (one resolution) ─────────────

def test_a_request_naming_the_declared_ref_with_its_variant_reaches_the_server_declaring_it():
    """`<id>@uncensored` — what the fleet file declares — is that server's name like its served name and its catalog
    id: never a loose name moved onto the default's model."""
    from vllm_lb.load_balancers import NAMED
    from vllm_lb.router import cluster_models, fleet_models, route
    both = f"[{NVFP4}, {NVFP4}@uncensored, {MLX}]"
    cfg, catalog = config(second_model=NVFP4, choices=both), ModelCatalog.load()     # node-a the twin, node-b the original
    ref = f"{NVFP4}@uncensored"
    s = snap(A, B)
    for name, twin in (("node-a", True), ("node-b", False)):                 # what each node's launch named
        s.extra["clusters"][name]["effective"] = {"model_choice": NVFP4, "uncensored": twin}
    found = route(s, cfg, model=ref, protocol="openai_chat", catalog=catalog)
    assert (found.kind, found.servers) == (NAMED, ("node-a",)), found
    assert route(s, cfg, model=NVFP4, protocol="openai_chat", catalog=catalog).servers == ("node-b",), "the base"
    # down, it is still a model of this fleet — one node-a can run — never a name nobody knows
    solo = config()                                                       # node-b declares the twin too; a plain id none
    assert ref in cluster_models(solo, catalog, "node-a") and ref in fleet_models(solo, catalog)


def test_an_anthropic_turn_naming_the_declared_ref_of_an_openai_only_server_is_refused_400():
    from dataclasses import replace
    from vllm_lb.router import route
    cfg, ref = config(), f"{NVFP4}@uncensored"
    only = {row: ("openai_chat",) for row in cfg.fleet.servers["node-a"].protocols}
    object.__setattr__(cfg.fleet, "servers", {n: replace(c, protocols=only) for n, c in cfg.fleet.servers.items()})
    for path in ("/v1/messages", "/v1/messages/count_tokens"):
        refused = route(snap(A, B), cfg, model=ref, protocol="anthropic_messages", path=path)
        assert refused.error == "protocol_not_served" and f"({path})" in refused.message, refused


# ── the startup reserve (2026-12-04: a one-box 27B node crash-looped "CUDA startup memory budget … 0 tokens") ──────
#
# TensorFold's start keeps a RESERVE free beside what it loads: max(4 GiB, a tenth of the memory's total) — or the
# image's TENSORFOLD_MEMORY_RESERVE_GIB (tensorfold/cuda/capacity.py reserve_bytes, in every TensorFold image of the
# matrix; the inkling2 image sets 9). On a unified box the start needs pool + engine + reserve FREE, so the fit holds
# all three against the box's bound: the node's 62 GiB pool + 28 GiB engine passed a 95 GiB bound and then refused itself
# every restart for want of the reserve on top.

from vllm_lb.images import startup_reserve_gib  # noqa: E402


def test_the_27b_reserve_is_a_tenth_of_the_gb10s_128_gib_and_the_inkling_image_states_9():
    gb10 = parsed().servers["node-a"].serving_cards[0].type
    assert startup_reserve_gib("tensorfold", ("Qwen3_5ForConditionalGeneration",), gb10)[0] == pytest.approx(12.8)
    assert startup_reserve_gib("tensorfold", ("Inkling2LoopForConditionalGeneration",), gb10)[0] == pytest.approx(9)


def test_the_reserve_counts_only_builds_with_an_image_for_the_cards_accelerator():
    """2026-12-09: the GB10-only Qwen4 NVFP4 build (qwen4nv12, stock reserve) also serves Qwen4MoeForConditionalGeneration,
    and the reserve took the largest over EVERY build of that architecture — so the Radeon 8060S MLX server (hip141,
    which states 12.5 GiB) was refused for want of the Radeon's memory_gb, the GB10 build's rule, and left the gateway
    "declared, not run". A build with no image for the card's accelerator cannot run there: it bounds nothing."""
    from vllm_lb.hardware.profiles import profile
    radeon, gb10 = profile("radeon8060s"), profile("gb10")
    assert startup_reserve_gib("tensorfold", ("Qwen4MoeForConditionalGeneration",), radeon) == \
        (12.5, "hip141: its image's TENSORFOLD_MEMORY_RESERVE_GIB 12.5")
    assert startup_reserve_gib("tensorfold", ("Qwen4MoeForConditionalGeneration",), gb10)[0] == pytest.approx(12.8)
    with pytest.raises(ValueError, match=r"no tensorfold build serves Qwen4MoeForConditionalGeneration on "
                                         r"rtx5090's accelerator"):
        startup_reserve_gib("tensorfold", ("Qwen4MoeForConditionalGeneration",), profile("rtx5090"))


def test_a_pool_whose_reserve_does_not_fit_beside_it_is_refused_in_numbers():
    """That node's own launch: 62 GiB pool + 28 GiB engine + 12.8 reserve = 102.8 > its box's 95."""
    with pytest.raises(ValueError, match=r"62 GiB pool \+ 28 GiB engine \+ 12\.8 GiB startup reserve = 102\.8 GiB > "
                                         r"box box-a's 95 GiB"):
        validate_launch(parse_fleet(fleet(pool_gib=62, bound=95), "fleet.yml", catalog=stated(28.0)).servers["node-a"], {})


def test_the_operators_54_gib_pool_fits_beside_the_reserve():
    """The operator, 2026-12-04: a 54 GiB pool, which fits beside the box's other workers."""
    c = parse_fleet(fleet(pool_gib=54, bound=95), "fleet.yml", catalog=stated(28.0)).servers["node-a"]
    assert ENGINES["tensorfold"].fit_view(c.model, c, {})["text"] == (
        "94.8 GiB = 54 pool + 28 engine + 12.8 startup reserve ≤ 95 GiB")


def test_the_inkling_reserve_is_its_images_9_gib():
    with pytest.raises(ValueError, match=r"37 GiB pool \+ 23 GiB engine \+ 9 GiB startup reserve = 69 GiB > box "
                                         r"box-a's 68 GiB"):
        validate_launch(ink_parsed(bound=68).servers["node-a"], {})
    validate_launch(ink_parsed(bound=69).servers["node-a"], {})


def test_every_tensorfold_build_states_its_startup_reserve_with_a_source():
    from vllm_lb.images import images
    for name, b in images()["tensorfold"].builds.items():
        assert b.startup_reserve is not None and b.startup_reserve.known, name
        assert "capacity.py" in b.startup_reserve.source or "TENSORFOLD_MEMORY_RESERVE_GIB" in b.startup_reserve.source


def test_a_boot_launch_whose_reserve_does_not_fit_is_declared_unlaunchable_saying_the_numbers():
    """The fleet file still loads (one server's refusal blocks only itself): a 62 GiB boot block reads unlaunchable."""
    c = parse_fleet(fleet(pool_gib=62, bound=95, choices=f"[{NVFP4}@uncensored]"), "fleet.yml",
                    catalog=stated(28.0)).servers["node-a"]
    assert "12.8 GiB startup reserve = 102.8 GiB > box box-a's 95 GiB" in c.unlaunchable
    assert "at most 54.2 GiB" in c.unlaunchable


# ── the recipes' one-box targets (2026-12-04) ───────────────────────────────────────────────────────

def _recipe(mid):
    from vllm_lb import recipes
    return recipes.load(Path(__file__).resolve().parents[1] / "vllm_lb/library/recipes")[mid]


def test_the_27b_target_pins_the_operators_54_gib_pool():
    t = _recipe(NVFP4).targets["1x-gb10"]
    assert t.settings["kv_cache_memory"] == 54 * GIB == 57982058496
    assert "54 GiB" in t.source_of("kv_cache_memory") and "startup reserve" in t.source_of("kv_cache_memory")


# The published recipe's own memory budget (https://mia-ai.net/models/Inkling-2-Mini-DGX-Spark-TensorFold, "KV cache &
# memory budget"; the same text in its repository's README @ 3c1c460c): active KV 36.7 GiB = 4.59 GiB a stream x 8 at
# 262,144 tokens, fp8 target KV plus DFlash2's 40 MiB ring a stream. The recipe's pin is that figure in whole GiB
# (TensorfoldEngine refuses a part GiB), rounded UP: a pin below what the engine allocates would let the fit pass a
# start that then runs short on unified memory.

def test_inkling_has_a_one_box_gb10_target_measured_at_the_recipes_own_settings():
    r = _recipe(INK)
    assert r.node_build == "inkling2"
    t = r.targets["1x-gb10"]
    assert t.estimated is False, "measured on a GB10 of this fleet at these settings (2026-12-04)"
    s = t.settings
    assert (s["max_num_seqs"], s["max_model_len"]) == (8, 262144)
    assert s["kv_cache_memory"] == math.ceil(4.91 * 8) * GIB == 40 * GIB, "the engine's own 4.91 GiB a stream, whole GiB, up"
    assert "4.91 GiB" in t.source_of("kv_cache_memory"), "the engine's start line on this fleet, not the page's 4.59"
    assert "mia-ai.net/models/Inkling-2-Mini-DGX-Spark-TensorFold" in t.source_of("kv_cache_memory")
    assert any("TENSORFOLD_KV_POOL_GIB" in v for v in t.source.values()), "the source says the native engine ignores it"
