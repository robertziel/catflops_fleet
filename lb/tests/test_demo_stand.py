"""THE README DEMO'S PURE PARTS (tests/demo/stand.py, tests/demo/stage.py): the simulated boxes behind the demo's ssh and
the stage that drops the scene's servers — tested here because the README's pictures are only as honest as these are.

WHY THESE TESTS. A simulated engine whose /metrics the gateway reads differently from a real one would put figures on
the README that the panel never shows for a real fleet; a stage that called a half-started fleet READY would photograph
an empty state. So the engine's counters are read back through the gateway's own parser (engine_metrics), the bundle
through node_remote's own `bundle`, and the stage's rules on hand-made board and status documents.
"""
from __future__ import annotations

import base64
import random
import sys
from pathlib import Path

import pytest

DEMO = Path(__file__).parent / "demo"
sys.path.insert(0, str(DEMO))

import stage  # noqa: E402
import stand  # noqa: E402

from vllm_lb import engine_metrics, node_remote  # noqa: E402

WIRING = ["EDGE_NODE_NAME=catflops-node-m1", "EDGE_NODE_PUBLISH=127.0.0.1:8300", "EDGE_NODE_SERVED_NAME=m1",
          "EDGE_NODE_MAX_MODEL_LEN=131072", "EDGE_NODE_MAX_NUM_SEQS=8"]


def _script(wiring: list[str], node_env: list[str]) -> str:
    payload = base64.b64encode(node_remote.bundle(wiring, node_env)).decode()
    return node_remote.SCRIPT.format(payload=payload)


def test_bundle_env_reads_node_remotes_own_script():
    env = stand.bundle_env(_script(WIRING, ["EDGE_NODE_ENGINE=tensorfold"]))
    assert env["EDGE_NODE_PUBLISH"] == "127.0.0.1:8300" and env["EDGE_NODE_ENGINE"] == "tensorfold"


def test_bundle_env_refuses_a_script_without_bundle_or_settings():
    with pytest.raises(ValueError, match="no bundle"):
        stand.bundle_env("bash -s -- m1 node")
    with pytest.raises(ValueError, match="EDGE_NODE_ENGINE"):
        stand.bundle_env(_script(WIRING, ["EDGE_NODE_GPU=all"]))


def _env(engine: str = "tensorfold") -> dict:
    return {**dict(line.split("=", 1) for line in WIRING), "EDGE_NODE_ENGINE": engine}


def test_boxes_record_inspect_stop(tmp_path):
    boxes = stand.Boxes(tmp_path)
    node = boxes.record_up("demo@192.0.2.10", "m1", _env(), now=1000.0)
    assert boxes.read("catflops-node-m1", "demo@192.0.2.10") == node
    assert stand.inspect_line(node).startswith("running|0|0|1970-01-01T00:16:40")
    assert stand.inspect_line(None) is None
    assert boxes.serving(1000.0 + stand.LOAD_S - 1) == [] and len(boxes.serving(1000.0 + stand.LOAD_S)) == 1
    assert boxes.stop("catflops-node-m1", "demo@192.0.2.10", now=1100.0)
    assert boxes.serving(2000.0) == [] and not boxes.stop("nothing", "demo@192.0.2.10", now=1.0)


def test_an_unknown_engine_is_simulated_as_vllm(tmp_path):
    assert stand.Boxes(tmp_path).record_up("t", "m1", _env("sglang"), now=0.0)["engine"] == "vllm"


def test_startup_log_steps_then_requests(tmp_path):
    node = stand.Boxes(tmp_path).record_up("t", "m1", _env(), now=0.0)
    early = stand.startup_log(node, now=4.0)
    assert "loading m1" in early and "serving m1" not in early
    late = stand.startup_log(node, now=stand.LOAD_S + 1, served_requests=9)
    assert "serving m1" in late and late.count("[tensorfold] done req-") == 5
    assert stand.startup_log({**node, "status": "exited"}, now=99.0) == ""


def _engine(kind: str) -> stand.Engine:
    e = stand.Engine("m1", seats=2, window=131072, kind=kind)
    for _ in range(3):
        e.admit(stand.Request(prompt=4000, out=300, tok_s=40.0, arrived=0.0), 0.0)
    for r in list(e.running):
        e.step(r, 5.0)
    return e


@pytest.mark.parametrize("kind", ["tensorfold", "vllm"])
def test_engine_metrics_read_by_the_gateways_parser(kind):
    e = _engine(kind)
    scrape = engine_metrics.with_health(engine_metrics.parse_metrics(e.metrics()), e.health())
    assert scrape["engine"] == kind
    assert (scrape["running"], scrape["waiting"]) == (2, 1), "two seats, the third waits"
    assert scrape["prompt_tokens_total"] == 8000 and scrape["prompt_cached_total"] == 4800
    assert 0 < scrape["kv_cache_usage"] < 1
    if kind == "tensorfold":
        assert scrape["seats"] == 2, "the seats come from /health streams.max"


def test_engine_finish_frees_a_seat():
    e = _engine("tensorfold")
    e.finish(e.running[0], 6.0)
    assert len(e.running) == 2 and not e.waiting
    assert e.health() and stand.Engine("m", 1, 1, kind="vllm").health() == b""


def test_box_load_by_ssh_target():
    boxes = {"box-a": {"ssh": "demo@192.0.2.10"}, "box-b": {"ssh": "demo@192.0.2.11"}}
    nodes = [{"target": "demo@192.0.2.10", "status": "running", "publish": "127.0.0.1:8300", "seats": 8,
              "container": "catflops-node-m1"},
             {"target": "demo@192.0.2.11", "status": "exited", "publish": "127.0.0.2:8300", "seats": 8,
              "container": "catflops-node-m2"}]
    load = stand.box_load(boxes, nodes, {"127.0.0.1:8300": {"running": 4, "waiting": 8}})
    assert load["box-a"] == {"loaded": True, "busy": 1.0, "containers": ["catflops-node-m1"]}
    assert load["box-b"] == {"loaded": False, "busy": 0.0, "containers": []}


def test_stage_checkpoints_only_under_the_scratch_root(tmp_path):
    fleet = tmp_path / "fleet.yml"
    fleet.write_text("boxes:\n  box-a:\n    storage: {models: /srv/models}\ncheckpoints:\n  m: {path: M}\n")
    with pytest.raises(ValueError, match="/tmp/demo-store/"):
        stand.stage_checkpoints(str(fleet))


def test_the_readme_fleet_stages_its_checkpoints_under_the_scratch_root():
    import yaml
    fleet = yaml.safe_load((DEMO / "fleet.readme.demo.yml").read_text())
    assert all(b["storage"]["models"].startswith(stand.STORE_ROOT) for b in fleet["boxes"].values())


def test_request_plan_and_pace():
    rnd = random.Random(1)
    plans = [stand.request_plan(rnd) for _ in range(200)]
    assert all(p["prompt"] in stand.PROMPTS and p["prompt_tokens"] >= 200 for p in plans)
    assert sum(p["stream"] for p in plans) > 150, "most requests stream"
    assert 30 < stand.pace("tensorfold", rnd) < 55


# ── the stage ───────────────────────────────────────────────────────────────────────────────────────────────────────

SCENE = {"fleet": "f.yml", "traffic": 4, "drops": [{"recipe": "r1", "box": "box-a"}],
         "default": {"load_balancer": "chat", "recipe": "r1"}, "scale": {"recipe": "r1", "box": "box-b"}, "ready_s": 9,
         "recorder_s": 3600}


def test_validate_names_what_is_missing():
    assert stage.validate(dict(SCENE)) == SCENE
    with pytest.raises(stage.StageError, match="ready_s"):
        stage.validate({k: v for k, v in SCENE.items() if k != "ready_s"})
    with pytest.raises(stage.StageError, match="recorder_s"):
        stage.validate({k: v for k, v in SCENE.items() if k != "recorder_s"})
    with pytest.raises(stage.StageError, match="drops nothing"):
        stage.validate({**SCENE, "drops": []})
    with pytest.raises(stage.StageError, match=r"drops\[0\]"):
        stage.validate({**SCENE, "drops": [{"recipe": "r1"}]})


BOARD = {"recipes": [{"id": "r1", "task": "chat",
                      "placements": [{"span": 1, "boxes": ["box-a"], "group": "box-a", "target": "box-a"}],
                      "blocked": [{"boxes": ["box-c"], "reason": "not enough memory"}]}],
         "load_balancers": [{"name": "agents", "task": "chat"}, {"name": "chat", "task": "chat", "default": True}]}


def test_drop_body_is_the_grids_start_body():
    assert stage.drop_body(BOARD, "r1", "box-a") == {
        "recipe": "r1", "load_balancer": "chat",
        "placements": [{"group": "box-a", "box": "box-a", "target": "box-a"}]}


def test_drop_body_says_why_there_is_no_place():
    with pytest.raises(stage.StageError, match="not enough memory"):
        stage.drop_body(BOARD, "r1", "box-c")
    with pytest.raises(stage.StageError, match="no recipe r9"):
        stage.drop_body(BOARD, "r9", "box-a")
    with pytest.raises(stage.StageError, match="no default load balancer"):
        stage.drop_body({**BOARD, "load_balancers": []}, "r1", "box-a")


def test_not_ready_until_running_live_and_streaming():
    board = {"servers": [{"name": "s1", "phase": {"name": "running"}}, {"name": "s2", "phase": {"name": "starting"}}]}
    live = {"server": "s1", "live": True, "inflight": 2, "throughput": {"generated": {"tok_s": 80.0}}}
    assert stage.not_ready(board, {"backends": [live]}, ["s1"]) == []
    assert stage.not_ready(board, {"backends": [live]}, ["s2"]) == ["s2: phase starting"]
    assert stage.not_ready(board, {"backends": []}, ["s1"]) == ["s1: not in /lb/status backends"]
    assert stage.not_ready(board, {"backends": [{**live, "inflight": 0}]}, ["s1"]) == ["s1: nothing in flight"]
    idle = {**live, "throughput": {"generated": {"tok_s": 0}}}
    assert stage.not_ready(board, {"backends": [idle]}, ["s1"]) == ["s1: no generated tokens/s measured yet"]


def test_recorder_short_until_every_box_holds_the_hour():
    """The recorder is in the gateway's memory and fills only as the boxes send: a picture of it is taken once every
    box's recorder holds `recorder_s` (its /lb/hardware/<box>/recorder held_s), never a chart still filling."""
    full = {"window_s": 3600, "held_s": 3600.0}
    assert stage.recorder_short({"box-a": full, "box-b": full}, 3600) == []
    assert stage.recorder_short({"box-a": full, "box-b": {"window_s": 3600, "held_s": 120.4}}, 3600) == [
        "box-b: its recorder holds 120 of 3600 s"]
    assert stage.recorder_short({"box-a": None}, 3600) == ["box-a: no recorder"]
