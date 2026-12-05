"""THE RUN IS EVERY LAUNCHABLE SERVER (vllm_lb/cluster_run.py, 2026-12-03).

Until this slice the run was a chosen subset — the fleet's `run_at_boot`, then the panel's activate / deactivate for
one run. Now every declared server whose launch the fleet takes is in the run from boot, each with its loop; being in
the run starts nothing (only a stored wish does). Pinned here:

  * every launchable server is in the run at boot, each with its loop; one the fleet cannot launch is DECLARED, NOT
    RUN — the boot succeeds, only it is refused, with its reason;
  * two ssh servers on the same boxes share their group's one address: both are in the run over ONE backend, owned by
    the one that holds; with one up, the other's loop issues no Down for three ticks and its Start is blocked naming
    the first;
  * `blockers_for(Server, launch)` is the one definition of "this box is taken" — for a declared server and for a
    candidate the fleet file does not declare yet; the share / measured-beside answers are unchanged;
  * a Start records the boxes it takes (servers/<n>/boxes.json) before its wish; an UNDECLARED state directory whose
    wish is up holds the boxes its boxes.json names — a new ClusterRun keeps every hold — and without one the boot is
    refused naming it.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace

import pytest

from tests.fakes import FakeClusterExecutor
from tests.test_cluster_loop import world, writes  # noqa: F401 — the loop harness and its fixtures
from tests.fleet_files import PARALLEL, write
from tests.test_parallel_clusters import AMD_NODE, LOCAL_ALT, SHARED
from vllm_lb.catalog import CLUSTER_MODE
from vllm_lb.cluster_run import BOXES_FILE, ClusterRun, read_orphans
from vllm_lb.config import Config
from vllm_lb.hub import Hub
from vllm_lb.state import CLUSTER
from tests.wiring import WIRING

BOXES = ("node-1", "node-2")
URL = "http://192.0.2.10:8100"


def _cfg(tmp_path, text=SHARED) -> Config:
    return replace(Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, text),
                                    "LB_SERVER_STATE": str(tmp_path / "cluster.json")}),
                   listen_host="127.0.0.1", listen_port=0)


def _run(cfg) -> tuple[Hub, ClusterRun]:
    hub = Hub(cfg)
    run = ClusterRun(cfg, hub, None)
    run.start(None)
    return hub, run


@pytest.fixture
def gateway():
    """gateway(cfg) → (hub, run, call): a listening gateway over `cfg` with its run started (no broker)."""
    import http.client
    from vllm_lb.proxy import Proxy
    started = []

    def make(cfg: Config):
        hub, run = _run(cfg)
        proxy = Proxy(cfg, hub, cluster_switch=None, run=run)
        proxy.start()
        started.append(proxy)

        def call(method, path, body=None):
            conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
            conn.request(method, path, body=None if body is None else json.dumps(body),
                         headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        return hub, run, call
    yield make
    for p in started:
        p.stop()


def _switch(tmp_path, name: str, mode: str) -> None:
    path = tmp_path / "servers" / name / "cluster.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mode": mode}))


def _ghost(tmp_path, name: str, *, mode: str = CLUSTER_MODE, boxes=None) -> str:
    """A state directory of server `name`, which the fleet file does not declare: its switch in `mode`, and the boxes
    its last Start recorded (none: no boxes.json)."""
    _switch(tmp_path, name, mode)
    if boxes is not None:
        (tmp_path / "servers" / name / BOXES_FILE).write_text(json.dumps({"server": name, "boxes": list(boxes)}))
    return str(tmp_path / "servers" / name)


# ── every launchable server is in the run ────────────────────────────────────────────────────────────────────────────

def test_every_launchable_declared_server_is_in_the_run_from_boot_each_with_its_loop(tmp_path):
    hub, run = _run(_cfg(tmp_path))
    assert list(hub.cluster_cfgs) == ["pair", "gui", "alt"] and list(run.loops.loops) == ["pair", "gui", "alt"]
    assert set(hub.snapshot().extra["clusters"]) == {"pair", "gui", "alt"}
    assert all(d["active"] for d in run.declared())
    assert not any("boot" in d or "available" in d for d in run.declared()), "no boot word, nothing to activate"


def test_being_in_the_run_starts_nothing_no_wish_is_written(tmp_path):
    cfg = _cfg(tmp_path)
    hub, run = _run(cfg)
    run.loops.tick(1.0)
    for name in ("pair", "gui", "alt"):
        assert not run.wants_up(name), name
    assert not (tmp_path / "servers" / "gui" / "cluster.json").exists(), "a local node's loop wrote no wish"


def test_a_server_the_fleet_cannot_launch_is_declared_not_run_the_boot_succeeds_and_only_it_is_refused(tmp_path,
                                                                                                       gateway):
    """The AMD iGPU node whose box states no ram_gib (its RAM): its fit refuses it. Before 2026-12-03 a boot server with
    such a refusal refused the whole fleet file; now it is declared, not run — no loop, no backend — and its Start is
    refused saying why, while the pair beside it runs."""
    cfg = _cfg(tmp_path, AMD_NODE)
    hub, _, call = gateway(cfg)
    assert list(hub.cluster_cfgs) == ["pair"], "the boot succeeds without it"
    gui = {d["name"]: d for d in call("GET", "/lb/status")[1]["declared"]}["gui"]
    assert gui["active"] is False and "ram_gib" in gui["unlaunchable"]
    status, body = call("POST", "/lb/servers/gui", {"enabled": True})
    assert status == 409 and body["error"]["type"] == "server_inactive", body
    assert "declared, not run" in body["error"]["message"] and "ram_gib" in body["error"]["message"]
    assert call("GET", "/lb/status")[1]["declared"][0]["blocked_by"] == [], "it blocks nothing but itself"


# ── two ssh servers on one box group: one address, one up at a time ──────────────────────────────────────────────────

def test_two_ssh_servers_on_the_same_boxes_share_one_backend_owned_by_the_one_that_holds(tmp_path):
    cfg = _cfg(tmp_path)
    hub, run = _run(cfg)
    assert cfg.for_cluster("alt").cluster_url == cfg.for_cluster("pair").cluster_url == URL
    heads = [b for b in hub.backends() if b.url == URL]
    assert len(heads) == 1 and heads[0].kind == CLUSTER and heads[0].cluster == "pair", "first declared, nothing up"
    assert hub.sharing(URL) == ["pair", "alt"]
    for name in ("pair", "alt"):                       # both observed off: neither holds
        hub.set_cluster({**hub.cluster_views[name], "state": "off"}, name)
    _switch(tmp_path, "alt", CLUSTER_MODE)
    run.publish_wanted()
    assert hub.address_owner(URL) == "alt", "the server whose wish is up owns the address"
    _switch(tmp_path, "alt", "classic")
    hub.set_cluster({**hub.cluster_views["alt"], "state": "off"}, "alt")
    run.publish_wanted()
    assert hub.address_owner(URL) == "alt", "nothing holds: the owner stays"


def test_an_off_siblings_loop_never_reads_the_holders_engine_as_its_own_head(tmp_path):
    from vllm_lb.hub import head_of
    cfg = _cfg(tmp_path)
    hub, _ = _run(cfg)
    snap = hub.snapshot()
    assert head_of(snap.backends, cfg.for_cluster("pair")).url == URL
    assert head_of(snap.backends, cfg.for_cluster("alt")) is None


def test_with_one_up_the_others_loop_issues_no_down_for_three_ticks_and_its_start_is_blocked_naming_the_first(
        tmp_path, gateway):
    cfg = _cfg(tmp_path)
    _switch(tmp_path, "pair", CLUSTER_MODE)
    hub, run, call = gateway(cfg)
    # Both loops on the same two boxes, whose ranks pair launched (labelled pair) and run.
    ranks = {b: {"running": True, "gen": 1, "exit_code": None, "server": "pair"} for b in BOXES}
    fakes = {}
    for name in ("pair", "alt"):
        fakes[name] = FakeClusterExecutor(boxes=BOXES, server=name)
        fakes[name].ranks = ranks
        run.loops.loops[name].executor = fakes[name]
    for i in range(3):
        run.loops.tick(1000.0 + 100 * i)
    assert [c for c in fakes["alt"].calls if c[0] in ("down", "halt")] == [], fakes["alt"].calls
    assert hub.cluster_views["alt"]["state"] == "off", hub.cluster_views["alt"]["detail"]
    assert hub.address_owner(URL) == "pair"
    status, body = call("POST", "/lb/servers/alt", {"enabled": True, "model": "qwen3.8-27b-nvidia-nvfp4"})
    assert status == 409 and body["error"]["type"] == "server_blocked", body
    assert "pair" in body["error"]["message"] and "node-1" in body["error"]["message"]


# ── blockers_for: the one definition, for a declared server and a candidate ──────────────────────────────────────────

def test_blockers_for_a_candidate_server_the_fleet_does_not_declare_reads_the_same_holds(tmp_path):
    """A placement asks before it writes the fleet file (S13): the candidate is a fleet Server parsed from a file that
    names it; the run over the file without it answers it by the same rule as a declared one."""
    from vllm_lb.fleet import parse_fleet
    cfg = _cfg(tmp_path, SHARED)
    hub, run = _run(cfg)
    _switch(tmp_path, "pair", CLUSTER_MODE)
    candidate = parse_fleet(SHARED.replace("  alt:\n", "  cand:\n"), "fleet.yml").servers["cand"]
    found = run.blockers_for(candidate)
    assert [(b["box"], b["server"]) for b in found] == [("node-1", "pair"), ("node-2", "pair")], found
    assert [(b["box"], b["server"]) for b in run.blockers("alt")] == [(b["box"], b["server"]) for b in found]


def test_share_and_measured_beside_answers_are_unchanged(tmp_path):
    """A local node beside a running pair is judged on the pair's measured MemAvailable (an alert, not a block); two
    local nodes on one box by their stated needs."""
    from vllm_lb import node_control as nc
    cfg = _cfg(tmp_path, LOCAL_ALT)
    hub, run = _run(cfg)
    nc.IntentStore(cfg.for_cluster("gui").cluster_state_path).write(nc.UP, {}, now=1.0)
    assert [(b["box"], b["server"]) for b in run.blockers("gui-alt")] == [("solo", "gui")]
    nc.IntentStore(cfg.for_cluster("gui").cluster_state_path).write(nc.DOWN, {}, now=2.0)
    hub.set_cluster({**hub.cluster_views["gui"], "state": "off"}, "gui")
    assert run.blockers("gui-alt") == []


# ── a Start records its boxes; an orphan holds them ──────────────────────────────────────────────────────────────────

def test_a_start_records_the_boxes_it_takes_beside_its_wish(tmp_path, gateway):
    from tests.node_applier import applier_listens
    cfg = _cfg(tmp_path)
    hub, _, call = gateway(cfg)
    hub.set_cluster({**hub.cluster_views["gui"], "state": "off"}, "gui")
    applier_listens(cfg, "gui")
    status, body = call("POST", "/lb/servers/gui", {"enabled": True})
    assert status in (200, 202), body
    recorded = json.loads((tmp_path / "servers" / "gui" / BOXES_FILE).read_text())
    assert recorded["server"] == "gui" and recorded["boxes"] == ["solo"]


def test_a_refused_start_records_nothing(tmp_path, gateway):
    cfg = _cfg(tmp_path)
    _switch(tmp_path, "pair", CLUSTER_MODE)
    _, _, call = gateway(cfg)
    status, _ = call("POST", "/lb/servers/alt", {"enabled": True, "model": "qwen3.8-27b-nvidia-nvfp4"})
    assert status == 409
    assert not (tmp_path / "servers" / "alt" / BOXES_FILE).exists()


def test_a_start_its_switch_refuses_leaves_no_boxes_behind_and_the_node_free(tmp_path, gateway):
    """A local node with no applier: the box check passes, its boxes are recorded, then the switch refuses (503). A
    Start that wrote no wish recorded nothing — else boxes.json would make the never-started node hold its box while
    its view is `unknown`."""
    cfg = _cfg(tmp_path, LOCAL_ALT)
    hub, run, call = gateway(cfg)
    status, body = call("POST", "/lb/servers/gui", {"enabled": True})
    assert status == 503 and body["error"]["type"] == "node_applier_not_listening", body
    with run._lock:                      # the Start's handler takes them back under the run's lock, after its answer
        assert not (tmp_path / "servers" / "gui" / BOXES_FILE).exists()
    assert hub.cluster_views["gui"]["state"] == "unknown" and run.holding("gui") is False


def test_a_refused_start_keeps_the_boxes_an_earlier_start_recorded(tmp_path, gateway):
    """An earlier Start's boxes.json is the record that keeps an `unknown`, never-seen server holding its boxes (a
    gateway restart, its wish down, its ranks maybe still up). A later Start its switch refuses takes back only what
    IT recorded: the earlier record stays and the server still holds (review r4790389991, mutant H7)."""
    cfg = _cfg(tmp_path, LOCAL_ALT)
    hub, run, call = gateway(cfg)
    with run._lock:                                      # the earlier Start's record; no wish is up
        run.record_boxes("gui")
    assert not run.wants_up("gui") and hub.cluster_views["gui"]["state"] == "unknown"
    status, body = call("POST", "/lb/servers/gui", {"enabled": True})
    assert status == 503 and body["error"]["type"] == "node_applier_not_listening", body
    with run._lock:
        assert (tmp_path / "servers" / "gui" / BOXES_FILE).exists()
    assert run.holding("gui") is True


def test_an_undeclared_up_dir_holds_the_boxes_its_boxes_json_names_and_a_start_there_is_refused_naming_it(
        tmp_path, gateway):
    cfg = _cfg(tmp_path, PARALLEL)
    where = _ghost(tmp_path, "ghost", boxes=["node-1"])
    hub, run, call = gateway(cfg)
    hub.set_cluster({**hub.cluster_views["pair"], "state": "off"}, "pair")
    status, body = call("POST", "/lb/servers/pair", {"enabled": True, "model": "qwen3.8-27b-nvidia-nvfp4"})
    assert status == 409 and body["error"]["type"] == "server_blocked", body
    message = body["error"]["message"]
    assert "node-1" in message and "'ghost'" in message and where in message and "node-2" not in message, message
    assert run.wanted_off_run() == ["ghost"], "an engine wanted up with no loop driving it"


def test_an_off_undeclared_dir_holds_nothing(tmp_path):
    cfg = _cfg(tmp_path, PARALLEL)
    _ghost(tmp_path, "ghost", mode="classic")
    hub, run = _run(cfg)
    hub.set_cluster({**hub.cluster_views["pair"], "state": "off"}, "pair")
    assert run.blockers("pair") == []


def test_an_undeclared_up_dir_without_boxes_json_refuses_the_boot_naming_it(tmp_path):
    cfg = _cfg(tmp_path, PARALLEL)
    where = _ghost(tmp_path, "ghost")
    with pytest.raises(ValueError) as e:
        ClusterRun(cfg, Hub(cfg), None)
    for part in (where, "'ghost'", "does not declare", BOXES_FILE, "mv "):
        assert part in str(e.value), (part, str(e.value))


def test_an_unreadable_undeclared_wish_counts_as_up(tmp_path):
    cfg = _cfg(tmp_path, PARALLEL)
    (tmp_path / "servers" / "ghost").mkdir(parents=True)
    (tmp_path / "servers" / "ghost" / "cluster.json").write_text("{not json")
    with pytest.raises(ValueError, match="cannot be read"):
        ClusterRun(cfg, Hub(cfg), None)


def test_a_new_cluster_run_keeps_every_hold(tmp_path):
    """An LB restart: a declared server's up wish and an orphan's are both read off disk again."""
    cfg = _cfg(tmp_path)
    _switch(tmp_path, "pair", CLUSTER_MODE)
    _ghost(tmp_path, "ghost", boxes=["node-2"])
    for _ in range(2):
        hub, run = _run(cfg)
        found = [(b["box"], b["server"]) for b in run.blockers("alt") if not b.get("alert")]
        assert ("node-1", "pair") in found and ("node-2", "pair") in found and ("node-2", "ghost") in found, found
        assert "ghost" in run.wanted_off_run()


def test_the_boot_refuses_the_retired_run_at_boot_key_naming_migrate(tmp_path):
    with pytest.raises(ValueError) as e:
        Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_SERVER_STATE": str(tmp_path / "cluster.json"),
                         "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, SHARED.replace("  alt:\n", "  alt:\n    run_at_boot: false\n"))})
    assert "servers.alt.run_at_boot is retired" in str(e.value) and "migrate" in str(e.value)


def test_state_dirs_of_declared_servers_are_never_orphans(tmp_path):
    cfg = _cfg(tmp_path)
    _switch(tmp_path, "alt", CLUSTER_MODE)                   # declared: its own hold, never an orphan's
    hub, run = _run(cfg)
    assert read_orphans(cfg) == [] and not os.path.exists(tmp_path / "servers" / "alt" / BOXES_FILE)


# ── who holds a box: ONE definition (holding) ──────────────────────────────────────────────────────────────────────

def test_a_never_started_server_whose_view_is_unknown_holds_nothing(tmp_path):
    """A node that never started and does not answer (its view `unknown`, no wish) holds no box: it takes a plain Start,
    and it blocks no other server's Start on a shared box."""
    from vllm_lb import node_control as nc
    cfg = _cfg(tmp_path, LOCAL_ALT)
    hub, run = _run(cfg)
    assert hub.cluster_views["gui"]["state"] == "unknown" and not run.wants_up("gui")
    assert run.holding("gui") is False
    assert {d["name"]: d["holding"] for d in run.declared()}["gui"] is False
    hub.set_cluster({**hub.cluster_views["gui-alt"], "state": "off"}, "gui-alt")
    assert run.blockers("gui-alt") == [], "an unknown server with no wish never blocks a Start beside it"
    nc.IntentStore(cfg.for_cluster("gui").cluster_state_path).write(nc.UP, {}, now=1.0)
    assert run.holding("gui") is True, "its wish up: it holds, whatever its view says"
    assert [(b["box"], b["server"]) for b in run.blockers("gui-alt")] == [("solo", "gui")]


@pytest.mark.parametrize("state", ["starting", "running", "finishing", "freeing", "failed", "checking"])
def test_a_server_whose_observed_view_may_have_an_engine_holds_its_boxes(tmp_path, state):
    cfg = _cfg(tmp_path, LOCAL_ALT)
    hub, run = _run(cfg)
    hub.set_cluster({**hub.cluster_views["gui"], "state": state}, "gui")
    assert run.holding("gui") is True
    hub.set_cluster({**hub.cluster_views["gui"], "state": "off"}, "gui")
    assert run.holding("gui") is False


def test_the_entrypoint_refuses_an_unplaced_dir_in_one_config_line_never_a_traceback(tmp_path, monkeypatch, caplog):
    """The boot's refusal of an undeclared up dir without boxes.json is like every other configuration refusal of
    `python -m vllm_lb`: ONE `[config] refused:` line naming it, and EX_CONFIG (78) — never a traceback."""
    import logging
    from vllm_lb.__main__ import main
    _ghost(tmp_path, "ghost")
    for key, value in {"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, SHARED),
                       "LB_SERVER_STATE": str(tmp_path / "cluster.json")}.items():
        monkeypatch.setenv(key, value)
    with caplog.at_level(logging.ERROR):
        assert main() == 78
    (line,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert line.startswith("[config] refused: ") and "ghost" in line and BOXES_FILE in line, line


# ── unknown: never seen holds nothing; unread after being seen keeps holding ──────────────────────────────────────

def test_a_stopping_pair_whose_rank_on_an_unread_box_still_runs_keeps_holding(world):
    """A Stop with box-b unreachable: the planner publishes `unknown` (it cannot read box-b), and box-b's rank still
    runs. Its boxes are not free: a second engine never lands on an unread box (review r4789497196)."""
    run = ClusterRun(world.cfg, world.hub, None)
    world.run_to_running()
    world.executor.reachable["box-b"] = False
    world.store.set(enabled=False)
    v = world.tick()
    assert v["state"] == "unknown" and world.executor.ranks["box-b"]["running"] and not run.wants_up("pair")
    assert run.holding("pair") is True, "seen running, now unread: it holds until it is seen off"


def test_unknown_holds_only_what_was_seen_or_recorded(tmp_path):
    """`unknown` after a view that held keeps holding; after `off` it does not; never observed it holds only when
    the server recorded the boxes a Start took (boxes.json) — the QA case, a node never started, holds nothing."""
    cfg = _cfg(tmp_path, LOCAL_ALT)
    hub, run = _run(cfg)
    unknown = lambda n: hub.set_cluster({**hub.cluster_views[n], "state": "unknown"}, n)  # noqa: E731
    assert run.holding("gui") is False, "never observed, nothing recorded: holds nothing"
    hub.set_cluster({**hub.cluster_views["gui"], "state": "running"}, "gui")
    unknown("gui")
    assert run.holding("gui") is True, "seen running, now unread: holds"
    hub.set_cluster({**hub.cluster_views["gui"], "state": "off"}, "gui")
    unknown("gui")
    assert run.holding("gui") is False, "seen off, now unread: holds nothing"
    with run._lock:
        run.record_boxes("gui")
    hub2, run2 = _run(cfg)
    assert hub2.cluster_views["gui"]["state"] == "unknown"
    assert run2.holding("gui") is True, "a Start recorded its boxes: unread at boot, it holds until seen off"
    hub2.set_cluster({**hub2.cluster_views["gui-alt"], "state": "off"}, "gui-alt")
    assert [(b["box"], b["server"]) for b in run2.blockers("gui-alt")] == [("solo", "gui")]
    hub2.set_cluster({**hub2.cluster_views["gui"], "state": "off"}, "gui")
    assert run2.holding("gui") is False, "seen off: free, boxes.json or not"
