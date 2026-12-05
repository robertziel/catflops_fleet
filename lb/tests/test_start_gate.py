"""THE START GATE ON A BOX'S LIVE MEMORY (2026-12-04): a TensorFold node's start keeps its startup reserve FREE beside
what it loads and refuses itself without it — under docker's restart policy, a crash loop (two one-box 27B nodes
refused 56 and 53 times while their boxes lacked ~7 GiB). The static fit (`TensorfoldEngine._fit`) holds the launch
against the box's bound; it cannot see the box's other workers. So a START is also held against the box's MemAvailable
as its hardware sender last reported it — and a report that is missing or stale refuses, naming why: never "fits"."""
from __future__ import annotations

import pytest

from vllm_lb.fleet import parse_fleet, start_memory_problem
from tests.test_tensorfold_node import GIB, fleet, stated

MIB = 2**20


def node(pool_gib=54, bound=95):
    return parse_fleet(fleet(pool_gib=pool_gib, bound=bound), "fleet.yml", catalog=stated(28.0)).servers["node-a"]


def sample(available_gib, total_gib=121.7):
    total = int(total_gib * GIB / MIB)
    return {"ram_total_mb": total, "ram_used_mb": total - int(available_gib * GIB / MIB), "age_s": 3.0}


def test_a_start_the_box_cannot_hold_now_is_refused_in_numbers():
    why = start_memory_problem(node(), {}, sample(90.0))
    assert "box box-a has 90.0 GiB available" in why
    assert "54 GiB pool + 28 GiB engine + 12.8 GiB startup reserve = 94.8 GiB" in why


def test_a_start_the_box_holds_passes():
    assert start_memory_problem(node(), {}, sample(95.0)) == ""


def test_the_start_is_judged_at_what_it_asks():
    assert start_memory_problem(node(), {"kv_cache_memory": 40 * GIB}, sample(90.0)) == ""


def test_no_report_from_the_box_refuses_naming_why():
    why = start_memory_problem(node(), {}, None)
    assert "box box-a" in why and "no hardware report" in why


def test_a_stale_report_refuses_naming_why():
    stale = {"ram_total_mb": None, "ram_used_mb": None, "age_s": 95.0}
    why = start_memory_problem(node(), {}, stale)
    assert "95 s old" in why and "box box-a" in why


def test_an_engine_whose_start_keeps_no_reserve_is_not_gated():
    from vllm_lb.fleet import ENGINES
    assert ENGINES["vllm"].start_need_gib(None, None, None) is None
    assert ENGINES["sglang"].start_need_gib(None, None, None) is None


# ── through the switch: POST /lb/servers/<name> {"enabled": true} ──────────────────────────────────────────────────

from tests.test_cluster_local import Local, post  # noqa: E402
from tests.test_cluster_one_host import DOWN, NODE  # noqa: E402

TF_FLEET = f"""
panel:
  style: vibe
gateway: {{box: node-a}}
memory_free: {{ram_gib: 5, vram_gib: 0.5}}
box_groups:
  node-a: {{boxes: [node-a]}}
boxes:
  node-a:
    hostname: node-a-host
    label: node-a-gpu
    platform: linux/arm64
    node_limits: {{memory_gib: 110, cpus: 16, pids: 4096, nice: 10, crash_restarts: 5}}
    cards:
      - {{index: 0, type: gb10, serves: true}}
servers:
  node:
    load_balancer: chat
    control: local
    protocols: [openai_chat]
    model: qwen3.8-27b-tensorfold-nvfp4@uncensored
    url: {NODE}
    launch:
      image: "sha256:{'3' * 64}"
      max_model_len: 131072
      max_num_seqs: 8
      gpu_memory_utilization: 0.9
      kv_cache_memory: {54 * GIB}
      tool_call_parser: unused
      choices: [qwen3.8-27b-tensorfold-nvfp4@uncensored]
    boxes: [node-a]
load_balancers:
  chat: {{task: chat, default: true, names: [], loose: [node], port: none}}
"""


class Hw:
    def __init__(self, boxes, dropped=None):
        self.boxes, self.dropped = boxes, dropped or {}

    def snapshot(self, now=None):
        return self.boxes

    def dropped_why(self, box):
        return self.dropped.get(box, "")


@pytest.fixture
def switch(tmp_path):
    from vllm_lb.proxy import Proxy
    started = []

    def make(hw):
        node = Local(tmp_path, DOWN, fleet=TF_FLEET)
        node.tick()
        proxy = Proxy(node.cfg, node.hub, hw=hw, cluster_switch=None)
        proxy.start()
        started.append(proxy)
        return node, proxy
    yield make
    for p in started:
        p.stop()


def test_a_start_on_a_box_short_of_memory_is_refused_409_in_numbers_and_nothing_is_written(switch):
    from vllm_lb import node_control as nc
    node, proxy = switch(Hw({"node-a": sample(90.0)}))
    status, out = post(proxy, {"enabled": True})
    assert status == 409 and out["error"]["type"] == "box_memory_short", out
    assert "90.0 GiB available" in out["error"]["message"] and "= 94.8 GiB" in out["error"]["message"]
    assert nc.IntentStore(node.cfg.cluster_state_path).read() is None


def test_a_start_with_no_hardware_listener_is_refused_naming_why(switch):
    node, proxy = switch(None)
    status, out = post(proxy, {"enabled": True})
    assert status == 409 and "no hardware report" in out["error"]["message"], out


def test_a_start_the_box_holds_is_written(switch):
    node, proxy = switch(Hw({"node-a": sample(100.0)}))
    status, out = post(proxy, {"enabled": True})
    assert status == 200 and out["desired"]["state"] == "up", out


def test_a_stop_is_never_gated(switch):
    node, proxy = switch(Hw({}))
    status, out = post(proxy, {"enabled": False})
    assert status == 200, out


def test_a_relaunch_counts_what_the_running_node_frees():
    """The security review of 2026-12-04: a switch on a RUNNING node is gated too — the box's MemAvailable plus what its
    own engine holds now (its pool need at the launch it runs: 54 + 28 = 82 GiB)."""
    why = start_memory_problem(node(), {"kv_cache_memory": 50 * GIB}, sample(5.0), held_gib=82.0)
    assert "87.0 GiB available, 82 GiB of it what the running node frees" in why and "= 90.8 GiB" in why
    assert start_memory_problem(node(), {}, sample(13.0), held_gib=82.0) == ""


def test_a_switch_on_a_running_node_is_gated_with_its_own_memory_added_back(switch):
    from vllm_lb import node_control as nc
    node_, proxy = switch(Hw({"node-a": sample(5.0)}))
    nc.IntentStore(node_.cfg.cluster_state_path).write(nc.UP, {}, now=node_.clock.t)
    node_.hub.set_cluster({"state": "running"}, "node")
    status, out = post(proxy, {"enabled": True, "kv_cache_memory": 50 * GIB})
    assert status == 409 and "what the running node frees" in out["error"]["message"], out


def test_a_running_node_relaunched_at_its_own_launch_is_not_blocked_by_the_memory_it_holds(switch):
    """(a) The box reports 13 GiB free while the node's own engine holds 82 (54 pool + 28): its relaunch frees that
    first, so 13 + 82 = 95 >= 94.8 — written, never refused for memory it is about to give back."""
    from vllm_lb import node_control as nc
    node_, proxy = switch(Hw({"node-a": sample(13.0)}))
    nc.IntentStore(node_.cfg.cluster_state_path).write(nc.UP, {}, now=node_.clock.t)
    node_.hub.set_cluster({"state": "running"}, "node")
    status, out = post(proxy, {"enabled": True, "force": True})
    assert status == 200, out


def test_a_failed_node_is_gated_on_the_box_alone(switch):
    """(b) A failed node's container refused itself before it loaded: it holds nothing, so nothing is added back."""
    from vllm_lb import node_control as nc
    node_, proxy = switch(Hw({"node-a": sample(13.0)}))
    nc.IntentStore(node_.cfg.cluster_state_path).write(nc.UP, {}, now=node_.clock.t)
    node_.hub.set_cluster({"state": "failed"}, "node")
    status, out = post(proxy, {"enabled": True})
    assert status == 409 and "13.0 GiB available" in out["error"]["message"], out
    assert "what the running node frees" not in out["error"]["message"]


def test_a_build_that_states_no_startup_reserve_refuses_never_reads_as_zero(tmp_path):
    """The review of 2026-12-04: a TensorFold build serving the model with no startup_reserve stated (or stated null) makes
    the reserve unknown — refused, never 0."""
    import shutil
    import yaml
    from vllm_lb import images as images_mod
    from vllm_lb.hardware import types
    src = images_mod.IMAGES_DIR
    d = tmp_path / "images"
    shutil.copytree(src, d)
    gb10 = types()["gb10"]
    for edit in ("drop", "null"):
        raw = (src / "tensorfold.yml").read_text()
        doc = yaml.safe_load(raw)
        if edit == "drop":
            doc["builds"]["mia27b"].pop("startup_reserve")
        else:
            doc["builds"]["mia27b"]["startup_reserve"]["value"] = None
        (d / "tensorfold.yml").write_text(yaml.safe_dump(doc, sort_keys=False, width=10_000))
        lib = images_mod.load_images(d)
        with pytest.raises(ValueError, match="mia27b states no startup_reserve"):
            images_mod.startup_reserve_gib("tensorfold", ("Qwen3_5ForConditionalGeneration",), gb10, lib)


def test_a_starting_node_gets_no_credit_for_memory_it_does_not_hold_yet(switch):
    """A node still loading (or crash-looping between attempts) holds nothing it would free: gated on the box alone."""
    from vllm_lb import node_control as nc
    node_, proxy = switch(Hw({"node-a": sample(13.0)}))
    nc.IntentStore(node_.cfg.cluster_state_path).write(nc.UP, {}, now=node_.clock.t)
    node_.hub.set_cluster({"state": "starting"}, "node")
    status, out = post(proxy, {"enabled": True, "force": True})
    assert status == 409 and "what the running node frees" not in out["error"]["message"], out


def test_a_start_on_a_box_whose_clock_is_off_says_the_clock(switch):
    said = "box node-a's reports are dropped: its clock is 95 s off the gateway's (limit LB_HW_MAX_AGE_S 30 s)"
    node_, proxy = switch(Hw({}, {"node-a": said}))
    status, out = post(proxy, {"enabled": True})
    assert status == 409 and said in out["error"]["message"] and "not reporting" not in out["error"]["message"], out


def test_a_start_short_of_memory_says_it_may_be_overridden_and_anyway_writes_it_with_the_warning(switch):
    """INFORM, NEVER REFUSE (operator 2026-12-05): the 409 is overridable, and `anyway: true` — the operator's own
    click past the warning — writes the wish, the warning said in the answer."""
    from vllm_lb import node_control as nc
    node, proxy = switch(Hw({"node-a": sample(90.0)}))
    status, out = post(proxy, {"enabled": True})
    assert status == 409 and out["error"]["overridable"] is True, out
    assert out["error"]["warnings"] == [out["error"]["message"]]
    status, out = post(proxy, {"enabled": True, "anyway": True})
    assert status == 200 and out["desired"]["state"] == "up", out
    assert any("90.0 GiB available" in w for w in out["warnings"]), out
    assert nc.IntentStore(node.cfg.cluster_state_path).read()["state"] == "up"
    assert "anyway" not in out["desired"]["launch"], "anyway is the request's, never a launch key"


def test_anyway_must_be_a_boolean(switch):
    node, proxy = switch(Hw({"node-a": sample(100.0)}))
    status, out = post(proxy, {"enabled": True, "anyway": "yes"})
    assert status == 400 and "`anyway` must be true or false" in out["error"]["message"], out
