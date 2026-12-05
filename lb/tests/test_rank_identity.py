"""EACH SSH RANK CARRIES ITS SERVER — and a server acts only on its own ranks.

tp-rank runs every rank under ONE container name (`qwen38-cluster-vllm`): the boxes' GPU-container guard allows only
that name, so it cannot change. Until 2026-12-03 its labels were the generation, the model choice and the rank — none
said WHICH declared server launched it — and every ssh server's loop read "a rank is present" as its own. Two servers
declared on the same boxes (the fleet file is a catalog of alternatives) meant the OFF one's loop planned a Down of
the other's serving ranks on its next tick (`_plan_stop` downs any present rank).

Pinned here:
  * `tp_rank_env` sends CLUSTER_SERVER, the server's fleet name; tp-rank labels the rank `catflops.server=<name>` (S9's `lb.cluster.server` is not read)
    and `status` reports it (tests/test_tp_rank.py pins the script's side);
  * observation per server (`cluster.owned_rank`): a rank labelled with ANOTHER server's name is foreign — not present
    for this server, never downed or halted by it, and a holder that blocks its Start;
  * an UNLABELED rank (launched before the label existed) belongs to the one server whose switch holds those boxes in
    mode cluster — with none, the one whose view still holds them (a stopping server keeps its ranks until they are
    down); with several, or none either way, it is foreign to all, with the reason
    "unlabeled rank: restart it from its server".
"""
from __future__ import annotations

import json
import os

import pytest

from tests.fleet_files import PAIR, write
from tests.test_cluster_loop import World, writes  # noqa: F401 — the loop harness and its fixture
from tests.test_parallel_clusters import SHARED
from vllm_lb.catalog import CLUSTER_MODE
from vllm_lb.cluster import (UNLABELED_RANK, BoxObs, Desired, Down, Halt, Observed, RankObs, Up, owned_rank,
                             plan)
from vllm_lb.config import Config
from tests.wiring import WIRING

BOXES = ("box-a", "box-b")


def rank(server: str | None, *, gen: int = 3, running: bool = True) -> RankObs:
    return RankObs(present=True, running=running, gen=gen, exit_code=None, server=server)


# ── tp_rank_env ──────────────────────────────────────────────────────────────────────────────────────────────────────

def test_every_tp_rank_call_carries_its_servers_name(tmp_path):
    from vllm_lb.cluster_run import tp_rank_env
    cfg = Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PAIR)})
    assert tp_rank_env(cfg)["CLUSTER_SERVER"] == "pair"


# ── whose rank is it ─────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_rank_labelled_with_this_server_is_its_own_unchanged():
    r = rank("pair")
    assert owned_rank(r, "pair", unlabeled_owner=None) == r


def test_a_rank_labelled_with_another_server_is_foreign_and_not_present():
    got = owned_rank(rank("alt"), "pair", unlabeled_owner="pair")
    assert got.present is False and got.running is False and got.gen is None
    assert got.server == "alt" and "alt" in got.foreign


def test_an_unlabeled_rank_belongs_to_the_one_server_whose_switch_holds_the_boxes():
    r = rank(None)
    assert owned_rank(r, "pair", unlabeled_owner="pair") == r
    got = owned_rank(r, "alt", unlabeled_owner="pair")
    assert got.present is False and got.foreign == UNLABELED_RANK


def test_an_unlabeled_rank_no_switch_holds_is_foreign_to_every_server():
    for name in ("pair", "alt"):
        got = owned_rank(rank(None), name, unlabeled_owner=None)
        assert got.present is False and got.foreign == UNLABELED_RANK
    assert UNLABELED_RANK == "unlabeled rank: restart it from its server"


def test_no_rank_and_an_unobserved_box_are_left_as_they_are():
    empty = RankObs(present=False, running=False, gen=None, exit_code=None)
    assert owned_rank(empty, "pair", unlabeled_owner=None) == empty
    assert owned_rank(None, "pair", unlabeled_owner=None) is None


# ── the plan never touches a foreign rank ───────────────────────────────────────────────────────────────────────────

def _observed(r: RankObs | None) -> Observed:
    return Observed(boxes={b: BoxObs(rank=r, reservation_known=True, mem_available_gib=100.0, mem_stable_gib=100.0)
                           for b in BOXES})


def test_a_stopped_server_downs_none_of_another_servers_ranks():
    foreign = owned_rank(rank("alt"), "pair", unlabeled_owner=None)
    p = plan(Desired(mode="classic"), _observed(foreign), boxes=BOXES, labels=("a", "b"), broker=False)
    assert not [a for a in p.actions if isinstance(a, (Down, Halt))], p.actions
    assert p.state == "off" and "alt" in p.detail, p.detail


def test_a_started_server_launches_nothing_over_a_foreign_rank_and_says_whose_it_is():
    foreign = owned_rank(rank(None), "pair", unlabeled_owner=None)
    p = plan(Desired(mode=CLUSTER_MODE, generation=4, model_choice="qwen3.8-flash-next-hibrid48"),
             _observed(foreign), boxes=BOXES, labels=("a", "b"), broker=False)
    assert not [a for a in p.actions if isinstance(a, (Down, Halt, Up))], p.actions
    assert p.state == "waiting" and UNLABELED_RANK in p.detail, p.detail


# ── the loop: a tick of the OFF server ───────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def world(broker_db, writes, tmp_path) -> World:  # noqa: F811
    return World(tmp_path, writes)


def test_a_tick_of_an_off_server_issues_no_down_of_another_servers_ranks(world):
    """`pair` is off; both boxes run ranks another server (`alt`) launched and labelled."""
    world.executor.ranks = {b: {"running": True, "gen": 9, "exit_code": None, "server": "alt"} for b in BOXES}
    for _ in range(3):
        v = world.tick()
    assert world.calls("down") == [] and world.calls("halt") == []
    assert v["state"] == "off", v["detail"]
    assert all(v["boxes"][b]["rank"]["foreign"] and v["boxes"][b]["rank"]["server"] == "alt" for b in BOXES)


@pytest.mark.parametrize("through", ["run", "loop"])
def test_an_unlabeled_rank_with_no_switch_holding_it_is_never_downed_and_says_why(world, through):
    """Every switch classic and the view never observed (`unknown`): nobody owns the rank — asked of the run as it
    wires every loop, and of a loop outside a run. `unknown` claims nothing (cluster_run.view_holds)."""
    from vllm_lb.cluster_run import ClusterRun
    if through == "run":
        run = ClusterRun(world.cfg, world.hub, None)
        world.loop.unlabeled_owner = lambda: run.unlabeled_owner("pair")
    world.executor.ranks = {b: {"running": True, "gen": 9, "exit_code": None} for b in BOXES}
    for _ in range(3):
        v = world.tick()
    assert world.calls("down") == []
    assert UNLABELED_RANK in v["detail"], v["detail"]


def test_an_unlabeled_rank_is_the_started_servers_own(world):
    """The switch of the one server on these boxes says cluster: its pre-label ranks are its own, judged as before."""
    world.executor.ranks = {b: {"running": True, "gen": 1, "exit_code": None} for b in BOXES}
    world.store.set(enabled=True)
    v = world.tick()
    assert not any(v["boxes"][b]["rank"]["foreign"] for b in BOXES), v["boxes"]


def test_the_ranks_a_server_launches_carry_its_name(world):
    world.run_to_running()
    assert {r["server"] for r in world.executor.ranks.values()} == {"pair"}


# ── the run: Start blockers, and who owns an unlabeled rank ─────────────────────────────────────────────────────────

def _run(tmp_path):
    from vllm_lb.cluster_run import ClusterRun
    from vllm_lb.hub import Hub
    cfg = Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, SHARED),
                           "LB_SERVER_STATE": str(tmp_path / "cluster.json")})
    hub = Hub(cfg)
    run = ClusterRun(cfg, hub, None)
    run.start(None)
    return cfg, hub, run


def _switch(cfg, name: str, mode: str) -> None:
    path = cfg.for_cluster(name).cluster_state_path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"mode": mode}, f)


def _seen(hub, name: str, foreign_rank: RankObs) -> None:
    """`name`'s loop observed `foreign_rank` on both boxes (what its view publishes)."""
    from dataclasses import asdict
    view = hub.cluster_views[name]
    boxes = {b: {**(view.get("boxes") or {}).get(b, {}), "rank": asdict(foreign_rank)} for b in ("node-1", "node-2")}
    hub.set_cluster({**view, "state": "off", "boxes": boxes, "desired": {"mode": "classic"}}, name)


def _off(hub, name: str) -> None:
    """`name` is in the run (every launchable server is) and observed off: it holds nothing by its view."""
    hub.set_cluster({**hub.cluster_views[name], "state": "off", "desired": {"mode": "classic"}}, name)


def test_a_start_is_refused_naming_the_server_whose_rank_stands_on_the_box(tmp_path):
    """alt's switch is OFF (nothing holds by wish) but its labelled ranks still run: pair's own observation blocks."""
    cfg, hub, run = _run(tmp_path)
    _off(hub, "alt")
    _seen(hub, "pair", owned_rank(rank("alt"), "pair", unlabeled_owner=None))
    found = [b for b in run.blockers("pair") if not b.get("alert")]
    assert [(b["box"], b["server"]) for b in found] == [("node-1", "alt"), ("node-2", "alt")], found
    assert all("alt" in b["reason"] for b in found)


def test_a_holder_by_switch_whose_rank_is_also_seen_is_named_once_per_box(tmp_path):
    """alt holds the boxes by its switch (mode cluster) AND pair's loop observes alt's labelled ranks there: one
    blocker per box, naming alt — the observed rank adds nothing the switch did not already say."""
    cfg, hub, run = _run(tmp_path)
    _switch(cfg, "alt", CLUSTER_MODE)
    _seen(hub, "pair", owned_rank(rank("alt"), "pair", unlabeled_owner="alt"))
    found = [b for b in run.blockers("pair") if not b.get("alert")]
    assert [(b["box"], b["server"]) for b in found] == [("node-1", "alt"), ("node-2", "alt")], found


def test_a_start_over_an_unlabeled_rank_nobody_holds_is_refused_saying_so(tmp_path):
    cfg, hub, run = _run(tmp_path)
    _off(hub, "alt")
    _seen(hub, "pair", owned_rank(rank(None), "pair", unlabeled_owner=None))
    found = [b for b in run.blockers("pair") if not b.get("alert")]
    assert [b["box"] for b in found] == ["node-1", "node-2"] and all(UNLABELED_RANK in b["reason"] for b in found)


def test_the_owner_of_an_unlabeled_rank_is_the_one_switch_in_mode_cluster(tmp_path):
    cfg, hub, run = _run(tmp_path)
    assert run.unlabeled_owner("pair") is None and run.unlabeled_owner("alt") is None
    _switch(cfg, "alt", CLUSTER_MODE)
    assert run.unlabeled_owner("pair") == run.unlabeled_owner("alt") == "alt"
    _switch(cfg, "pair", CLUSTER_MODE)
    assert run.unlabeled_owner("pair") is None and run.unlabeled_owner("alt") is None, "two hold: foreign to all"


def test_with_every_switch_classic_an_unknown_view_owns_no_unlabeled_rank_and_an_observed_holder_does(tmp_path):
    cfg, hub, run = _run(tmp_path)
    assert {hub.cluster_views[n]["state"] for n in ("pair", "alt")} == {"unknown"}
    assert run.unlabeled_owner("pair") is None and run.unlabeled_owner("alt") is None, "unknown claims nothing"
    hub.set_cluster({**hub.cluster_views["pair"], "state": "finishing"}, "pair")
    assert run.unlabeled_owner("pair") == run.unlabeled_owner("alt") == "pair", "the one observed holder owns it"
    hub.set_cluster({**hub.cluster_views["alt"], "state": "running"}, "alt")
    assert run.unlabeled_owner("pair") is None, "two hold: foreign to all"


def test_one_unknown_view_beside_one_seen_off_owns_no_unlabeled_rank(tmp_path):
    """The run's own owner rule, alone: pair never observed (`unknown`), alt seen off, every switch classic. Counting
    `unknown` as a holder would hand pair the rank on a guess; nobody owns it."""
    cfg, hub, run = _run(tmp_path)
    _off(hub, "alt")
    assert hub.cluster_views["pair"]["state"] == "unknown"
    assert run.unlabeled_owner("pair") is None and run.unlabeled_owner("alt") is None
    hub.set_cluster({**hub.cluster_views["pair"], "state": "running"}, "pair")
    hub.set_cluster({**hub.cluster_views["pair"], "state": "unknown"}, "pair")
    assert run.unlabeled_owner("pair") is None, "unread now: still claims nothing (it holds its boxes, it owns no rank)"


def test_the_runs_loops_ask_the_run_who_owns_an_unlabeled_rank(tmp_path):
    cfg, hub, run = _run(tmp_path)
    _switch(cfg, "alt", CLUSTER_MODE)
    assert run.loops.loops["pair"].unlabeled_owner() == "alt"


@pytest.mark.parametrize("through", ["run", "loop"])
def test_a_stop_takes_down_the_servers_own_pre_label_ranks_and_its_next_start_is_taken(world, through):
    """Ranks with no server label (no `catflops.server`) are the pair's own. A
    Stop writes mode classic, so "the one switch in mode cluster" named no owner and the ranks went foreign — never downed, the broker
    reservations released under them, the next Start refused. The owner is the one server that HOLDS the boxes (its
    wish up, or its view not off): a stopping pair is `finishing`/`releasing` while its ranks run, so it keeps them
    until they are down. Asked through ClusterRun, as the run wires every loop (`_with_peers`) — and by a loop outside
    a run (`ClusterLoop._unlabeled_owner`), by the same rule."""
    from vllm_lb.cluster_run import ClusterRun
    run = ClusterRun(world.cfg, world.hub, None)
    if through == "run":
        world.loop.unlabeled_owner = lambda: run.unlabeled_owner("pair")
    world.run_to_running()
    for b in BOXES:                                         # launched before the label: tp-rank reports no server
        world.executor.ranks[b] = {**world.executor.ranks[b], "server": None}
    assert world.tick()["state"] == "running", "its own unlabeled ranks: still serving"
    world.store.set(enabled=False)
    released_while_up = []
    for _ in range(6):
        world.tick()
        world.bodies_return()
        up = any(world.executor.ranks[b] for b in BOXES)
        jobs = world.reservation_jobs()
        if up and any(j["status"] in ("cancelled", "completed") for j in jobs):
            released_while_up.append([j["status"] for j in jobs])
    assert [c[1] for c in world.calls("down")] and all(world.executor.ranks[b] is None for b in BOXES), \
        (world.calls("down"), world.executor.ranks)
    assert released_while_up == [], "a reservation was released while its ranks still held the boxes"
    assert world.view()["state"] == "off", world.view()["detail"]
    assert run.blockers("pair") == [], "its next Start is taken: nothing foreign stands on its boxes"
