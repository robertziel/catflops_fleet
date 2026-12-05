"""THE LIVE FLEET SWAP (vllm_lb/proxy.py `swap_fleet`, vllm_lb/cluster_run.py `ClusterRun.plan_swap` / `apply_swap`;
2026-12-03).

A fleet file the gateway did not write — the operator's hand edit — is taken WITHOUT A RESTART: POST /lb/fleet/reload,
or the next write the gateway makes over it. The swap diffs the servers by name: an added one that runs at boot JOINS
the run (its view, backend, switch and loop), a removed one LEAVES it (only while off), a server whose load balancer
alone changed is updated in place, and one whose launch changed is rebuilt while off and REFUSED while it is not. A
refused swap changes nothing — neither the gateway nor the file — and says why. The swapped gateway is what a fresh
process over the same files builds.

Every writer holds ClusterRun.lock, then the store's: fifty writers at once, Starts among them, all finish.
"""
from __future__ import annotations

import http.client
import json
import os
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from tests.fleet_files import PARALLEL, write
from tests.test_parallel_clusters import SHARED
from vllm_lb.config import Config
from vllm_lb.hub import Hub
from vllm_lb.state import CLUSTER
from tests.wiring import WIRING

#: SHARED with a second local server on box solo, at its own address — gui beside it holds nothing (off), so it joins
#: free.
GUI_BLOCK = SHARED[SHARED.index("  gui:\n"):SHARED.index("  alt:\n")]
GUI2 = GUI_BLOCK.replace("  gui:\n", "  gui2:\n").replace(
    "http://198.51.100.20:8000", "http://198.51.100.22:8000")
WITH_GUI2 = SHARED.replace("  alt:\n", GUI2 + "  alt:\n")


def _env(tmp_path) -> dict:
    # LB_FLEET_BACKUPS_KEEP above the most writes one test makes (the fifty below): every backup stays, so "one
    # backup per write made" is counted, not pruned away (the pruning is tests/test_fleet_store.py's).
    return {"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "100", "LB_FLEET": str(tmp_path / "fleet.yml"),
            "LB_SERVER_STATE": str(tmp_path / "cluster.json")}


@pytest.fixture
def gateway(tmp_path):
    """boot(text) → (proxy, hub, run, call): a gateway over the fleet file `text` in tmp_path, listening."""
    from vllm_lb.cluster_run import ClusterRun
    from vllm_lb.proxy import Proxy
    started = []

    def boot(text=SHARED):
        write(tmp_path, text)
        cfg = replace(Config.from_env(_env(tmp_path)), listen_host="127.0.0.1", listen_port=0)
        hub = Hub(cfg)
        run = ClusterRun(cfg, hub, None)
        run.start(None)
        proxy = Proxy(cfg, hub, cluster_switch=None, run=run)
        proxy.start()
        started.append(proxy)

        def call(method, path, body=None, ctype="application/json"):
            conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
            conn.request(method, path, body=None if body is None else json.dumps(body),
                         headers={"Content-Type": ctype} if ctype else {})
            r = conn.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        return proxy, hub, run, call
    yield boot
    for p in started:
        p.stop()


def _edit(tmp_path, old: str, new: str) -> str:
    path = tmp_path / "fleet.yml"
    text = path.read_text()
    assert old in text, old
    path.write_text(text.replace(old, new, 1))
    return path.read_text()


def _off(hub, name):
    hub.set_cluster({**hub.cluster_views[name], "state": "off", "held": False, "desired": {"mode": "classic"}}, name)


def _fresh(tmp_path):
    """What a restarted gateway builds over the same files: its Config and its hub's run."""
    cfg = replace(Config.from_env(_env(tmp_path)), listen_host="127.0.0.1", listen_port=0)
    return cfg, Hub(cfg)


def _same_as_a_fresh_process(tmp_path, proxy, hub, run):
    cfg, fresh = _fresh(tmp_path)
    assert proxy.cfg.clusters == run.cfg.clusters == hub.cfg.clusters == cfg.clusters
    assert list(hub.cluster_cfgs) == list(fresh.cluster_cfgs)
    for name, one in fresh.cluster_cfgs.items():
        assert hub.cluster_cfgs[name].clusters == one.clusters, name
        assert hub.cluster_cfgs[name].cluster_state_path == one.cluster_state_path, name
        assert hub.cluster_cfgs[name].fleet.servers[name] == one.fleet.servers[name], name
    assert sorted(b.url for b in hub.backends()) == sorted(b.url for b in fresh.backends())


# ── adding ────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_server_added_by_hand_joins_the_run_on_reload_with_no_restart(tmp_path, gateway):
    proxy, hub, run, call = gateway(SHARED)
    assert list(hub.cluster_cfgs) == ["pair", "gui", "alt"]
    _edit(tmp_path, "  alt:\n", GUI2 + "  alt:\n")
    assert call("POST", "/lb/fleet/reload", {}) == (200, {"changed": True})
    assert "gui2" in hub.cluster_cfgs and "gui2" in run.loops.loops, "its loop runs from the next tick"
    assert list(hub.cluster_cfgs) == list(run.loops.loops) == ["pair", "gui", "gui2", "alt"], "where the file puts it"
    assert {b.cluster for b in hub.backends() if b.kind == CLUSTER} == {"pair", "gui", "gui2"}
    _, status = call("GET", "/lb/status")
    assert "gui2" in status["servers"] and "gui2" in {d["name"] for d in status["declared"]}
    _same_as_a_fresh_process(tmp_path, proxy, hub, run)


def test_a_reload_of_an_unchanged_file_changes_nothing(tmp_path, gateway):
    proxy, hub, run, call = gateway(SHARED)
    loop = run.loops.loops["pair"]
    assert call("POST", "/lb/fleet/reload", {}) == (200, {"changed": False})
    assert run.loops.loops["pair"] is loop


def test_a_reload_of_a_file_the_loader_refuses_answers_in_its_words_and_changes_nothing(tmp_path, gateway):
    proxy, hub, run, call = gateway(SHARED)
    before = proxy.cfg
    broken = _edit(tmp_path, "  alt:\n", GUI2.replace("load_balancer: chat", "load_balancer: ghost") + "  alt:\n")
    status, body = call("POST", "/lb/fleet/reload", {})
    assert status == 409 and body["error"]["type"] == "fleet_invalid_on_disk", body
    assert "ghost" in body["error"]["message"]
    assert proxy.cfg is before and list(hub.cluster_cfgs) == ["pair", "gui", "alt"]
    assert (tmp_path / "fleet.yml").read_text() == broken, "the operator's file is theirs to fix"


def test_a_reload_is_a_json_post_alone(tmp_path, gateway):
    _, _, _, call = gateway(SHARED)
    assert call("POST", "/lb/fleet/reload", {}, ctype="text/plain")[0] == 415
    assert call("GET", "/lb/fleet/reload")[0] == 405


# ── removing ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def _without_gui(tmp_path):
    """PARALLEL with gui gone — and box solo's card no longer serving, since nothing runs on it."""
    text = (tmp_path / "fleet.yml").read_text()
    start = text.index("  gui:\n")
    text = text[:start] + text[text.index("load_balancers:"):]
    text = text.replace("      - {index: 0, type: rtx5090, serves: true}", "      - {index: 0, type: rtx5090, serves: false}")
    (tmp_path / "fleet.yml").write_text(text)


def test_removing_a_server_whose_view_is_up_is_refused_and_taken_once_it_is_off(tmp_path, gateway):
    proxy, hub, run, call = gateway(PARALLEL)
    hub.set_cluster({**hub.cluster_views["gui"], "state": "running"}, "gui")
    _without_gui(tmp_path)
    status, body = call("POST", "/lb/fleet/reload", {})
    assert status == 409 and body["error"]["type"] == "server_not_off", body
    assert "gui" in body["error"]["message"] and "stop it first" in body["error"]["message"]
    assert "gui" in hub.cluster_cfgs and "gui" in run.loops.loops, "never dropped while its engine may run"
    _off(hub, "gui")
    assert call("POST", "/lb/fleet/reload", {}) == (200, {"changed": True})
    assert "gui" not in hub.cluster_cfgs and "gui" not in run.loops.loops
    assert "gui" not in {c.name for c in proxy.cfg.clusters} and "gui" not in proxy.routes.attachments
    _same_as_a_fresh_process(tmp_path, proxy, hub, run)


def test_removing_a_declared_server_whose_stored_wish_is_up_is_refused(tmp_path, gateway):
    """Its view says off, but its stored wish says up: an engine may run that nothing would watch any more."""
    from tests.node_applier import applier_listens
    proxy, hub, run, call = gateway(SHARED)
    applier_listens(proxy.cfg, "gui")
    hub.set_cluster({**hub.cluster_views["gui"], "state": "off"}, "gui")
    assert call("POST", "/lb/servers/gui", {"enabled": True})[0] == 200, "its intent says up"
    _off(hub, "gui")
    assert run.wants_up("gui")
    text = (tmp_path / "fleet.yml").read_text()
    text = text[:text.index("  gui:\n")] + text[text.index("  alt:\n"):]
    (tmp_path / "fleet.yml").write_text(text.replace("      - {index: 0, type: rtx5090, serves: true}",
                                                     "      - {index: 0, type: rtx5090, serves: false}"))
    status, body = call("POST", "/lb/fleet/reload", {})
    assert status == 409 and body["error"]["type"] == "server_wanted_up", body
    assert "gui" in body["error"]["message"]
    assert "gui" in {c.name for c in proxy.cfg.clusters}


# ── changing ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_changing_a_running_servers_boxes_is_refused_and_rebuilt_once_it_is_off(tmp_path, gateway):
    proxy, hub, run, call = gateway(SHARED)
    old_loop = run.loops.loops["pair"]
    assert old_loop.executor.env["CLUSTER_MASTER_ADDR"] == "198.51.100.1"
    _edit(tmp_path, "interconnect: 198.51.100.1", "interconnect: 198.51.100.9")
    status, body = call("POST", "/lb/fleet/reload", {})
    assert status == 409 and body["error"]["type"] == "server_not_off", body
    message = body["error"]["message"]
    assert "pair" in message and "boxes" in message and "stop it first" in message, message
    assert run.loops.loops["pair"] is old_loop
    _off(hub, "pair")
    _off(hub, "alt")                        # alt is in the run on the same box group: its launch changes too
    assert call("POST", "/lb/fleet/reload", {}) == (200, {"changed": True})
    assert run.loops.loops["pair"] is not old_loop, "rebuilt from the new file"
    assert run.loops.loops["pair"].executor.env["CLUSTER_MASTER_ADDR"] == "198.51.100.9"
    _same_as_a_fresh_process(tmp_path, proxy, hub, run)


def test_a_load_balancer_change_on_a_running_server_is_taken_in_place(tmp_path, gateway):
    proxy, hub, run, call = gateway(PARALLEL)
    hub.set_cluster({**hub.cluster_views["gui"], "state": "running"}, "gui")
    loop = run.loops.loops["gui"]
    text = (tmp_path / "fleet.yml").read_text()
    gui = text.index("  gui:\n")
    (tmp_path / "fleet.yml").write_text(text[:gui] + text[gui:].replace("load_balancer: chat", "load_balancer: none", 1))
    assert call("POST", "/lb/fleet/reload", {}) == (200, {"changed": True})
    assert run.loops.loops["gui"] is loop and hub.cluster_views["gui"]["state"] == "running", "nothing restarted"
    assert proxy.routes.attachments["gui"] is None
    assert hub.cluster_cfgs["gui"].fleet.servers["gui"].load_balancer is None
    _same_as_a_fresh_process(tmp_path, proxy, hub, run)


def test_a_change_the_running_gateway_cannot_take_live_is_refused_naming_the_restart(tmp_path, gateway):
    """The model catalog is assembled for the fleet's checkpoints and targets when the gateway starts: a change to
    them is a restart's, said — never half taken."""
    proxy, hub, run, call = gateway(SHARED)
    before = proxy.cfg
    _edit(tmp_path, "{path: base.qwen3.8-dense-nvfp4-vllm}", "{path: base.qwen3.8-dense-nvfp4-vllm-restaged}")
    status, body = call("POST", "/lb/fleet/reload", {})
    assert status == 409 and body["error"]["type"] == "fleet_needs_restart", body
    assert "checkpoints" in body["error"]["message"] and "restart" in body["error"]["message"]
    assert proxy.cfg is before


def test_a_route_write_over_a_hand_edit_swaps_the_edit_in_first(tmp_path, gateway):
    proxy, hub, run, call = gateway(SHARED)
    _edit(tmp_path, "  alt:\n", GUI2 + "  alt:\n")
    assert call("POST", "/lb/servers/gui/detach", {})[0] == 200
    assert "gui2" in hub.cluster_cfgs and "gui2" in run.loops.loops
    text = (tmp_path / "fleet.yml").read_text()
    assert "  gui2:\n" in text, "the hand edit is kept under the gateway's write"
    _same_as_a_fresh_process(tmp_path, proxy, hub, run)


# ── the lock order ────────────────────────────────────────────────────────────────────────────────────────────────────

#: The native id of the thread WATCHING the writers (the test's own): left out of the process's account — it is the
#: test, not the gateway, and on a loaded host its polling wake-ups sit queued for a CPU for much of every hold
#: (counted, they hid half of a convoy's idle time: 1.2 s of a 5 s convoy).
_WATCHER: list[int] = []


def _busy() -> dict[str, int]:
    """Each thread of this process but the watcher → ns it has spent on a CPU or runnable but queued for one — the
    kernel's own account (/proc/self/task/<tid>/schedstat). A thread gone between two reads is skipped."""
    out = {}
    for tid in os.listdir("/proc/self/task"):
        if int(tid) in _WATCHER:
            continue
        try:
            cpu, queued, _ = Path(f"/proc/self/task/{tid}/schedstat").read_text().split()
        except (OSError, ValueError):
            continue
        out[tid] = int(cpu) + int(queued)
    return out


def _idle(at: float, busy: dict[str, int]) -> float:
    """Seconds since (`at`, `busy`) the WHOLE PROCESS sat idle — wall time less what its threads spent on a CPU or
    queued for one (a thread born since counts from zero), never below zero.

    WHY THE PROCESS, NOT THE HOLDER: a holder that waits for the GIL is off its CPU (a futex sleep) exactly as one that
    sleeps or waits on a socket — its own account cannot tell them apart. Fifty writers and their handler threads
    contend for the GIL, and on a loaded host its holder is itself preempted, so the lock holder's own "blocked" time
    grows with host load (a CI run read 0.096 s at most, 1.9 s in all — nothing waited). But while the holder waits
    for the GIL, ANOTHER thread of this process holds it and is on a CPU or queued for one: the process is busy. A
    convoy is the opposite — the holder sleeps and every other writer waits behind the lock: the process is idle."""
    now = _busy()
    spent = sum(ns - busy.get(tid, 0) for tid, ns in now.items())
    return max(0.0, time.monotonic() - at - spent / 1e9)


#: Seconds the process sat idle while one of its threads was inside the gateway's disk I/O (`_disk_io`): the fleet file
#: read, the atomic writes (the file, its backup, a state file — fsynced). Waiting on the disk under the lock is the
#: write's own work, and on a shared, loaded disk it spikes; it is told apart from a convoy by where it happens, not by
#: a larger bound.
_DISK = threading.local()


def _disk_io(fn):
    """`fn`, with the process's idle time while its caller is inside it (`_idle`) added to `_DISK.blocked`."""
    def timed(*args, **kwargs):
        at, busy = time.monotonic(), _busy()
        try:
            return fn(*args, **kwargs)
        finally:
            _DISK.blocked = getattr(_DISK, "blocked", 0.0) + _idle(at, busy)
    return timed


class _HoldClock:
    """ClusterRun.lock (a re-entrant lock), measuring each OUTERMOST hold: (seconds the process sat idle while it was
    held, outside the disk; seconds idle inside the gateway's disk I/O, `_disk_io`; seconds held)."""

    def __init__(self, inner) -> None:
        self.inner, self._local, self.holds = inner, threading.local(), []
        self._mine = threading.Lock()

    def acquire(self, *args, **kwargs) -> bool:
        took = self.inner.acquire(*args, **kwargs)
        if took:
            depth = getattr(self._local, "depth", 0)
            if depth == 0:
                self._local.at = (time.monotonic(), _busy(), getattr(_DISK, "blocked", 0.0))
            self._local.depth = depth + 1
        return took

    def release(self) -> None:
        self._local.depth -= 1
        if self._local.depth == 0:
            at, busy, disk = self._local.at
            idle = _idle(at, busy)
            wall = time.monotonic() - at
            on_disk = getattr(_DISK, "blocked", 0.0) - disk
            with self._mine:
                self.holds.append((max(0.0, idle - on_disk), on_disk, wall))
        self.inner.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()

    def _is_owned(self) -> bool:
        return self.inner._is_owned()


#: Seconds with no hold of the run's lock ended and no writer answered after which fifty writers are stuck. A deadlock
#: never ends a hold again, so any bound finds it; this one sits far above the longest gap measured between two holds
#: ending under the heaviest load tried (32 CPU hogs beside 32 copies of the test on 32 CPUs: 4.5 s at most, 2.1 s
#: typical, over 64 runs) — a wall bound on the whole burst would instead grow with the queue (that load: 13-31 s).
STALL_S = 30.0


def test_fifty_concurrent_writes_starts_and_reloads_all_finish_each_doing_its_own_work_once(tmp_path, gateway,
                                                                                             monkeypatch):
    """WHAT FIFTY WRITERS AT ONCE MUST NOT DO, each proved by a count no host load can move:

      * DEADLOCK — every writer holds ClusterRun.lock, then the store's, a Start the run's alone: every thread
        finishes. The watchdog is PROGRESS, not a wall clock: the writers are served one at a time under the lock, so
        the last waits for all forty-nine before it — a per-request timeout measured its place in the queue, and on a
        loaded host (32 CPU hogs beside 32 copies of this test) the queue's tail passed 10 s while the lock's holder
        was parsing and dumping YAML — every thread's stack, dumped at 7 s, showed the holder in ruamel and the rest
        waiting on the lock, nothing stuck. So each writer waits as long as the lock keeps changing hands, and the test
        fails when no hold has ended and no writer been answered for `STALL_S`;
      * DO MORE THAN ITS OWN WORK under the lock — the cost of the burst is counted, not timed: each route write that
        changes the file parses the fleet once (the loader) and plans the swap once, and makes one backup; a reload
        of the file as this gateway left it parses and plans nothing; a Start touches the fleet file not at all. A
        write re-reading or re-planning per waiter (work growing with the queue) breaks the equalities;
      * CONVOY — the run's lock held while its holder WAITS (a sleep, a network call, a box over ssh) stalls every
        writer behind it. Each hold is measured from the PROCESS's scheduler account (`_idle`: every thread's
        /proc/self/task/<tid>/schedstat): its wall time, less what all its threads spent on a CPU or queued for one, is
        the time the whole process sat IDLE holding the lock (the test's own watching thread left out). Host load lands
        in the queued share; a holder waiting for the GIL is waiting on another thread that runs, so the process is
        busy — while a convoy idles it. The holder's own account counted its GIL waits as blocked: a CI run read 1.9 s
        in all with nothing waiting, and the 64-run load above read up to 5.4 s.
        The disk is the write's own work — the file read, the file and its backup written and fsynced — and on a
        shared, loaded disk its wait spikes (a full run on a busy host: 1.87 s blocked in all, nearly all of it
        fsync), so the blocked time INSIDE the gateway's disk I/O (`_disk_io`: atomic.write_bytes, the store's read)
        is counted apart and the bounds judge the rest. Measured over 64 runs each, idle under the lock outside the disk,
        one hold at most / all fifty: 4 copies at once, no hog, 0.078 / 0.114; 32 copies beside 32 CPU hogs on 32 CPUs
        0.184 / 0.618; a 0.2 s sleep under the lock in every route write (Proxy.save_fleet) 0.20-0.22 / 4.4-4.8, and
        under the hogs 0.20-0.28 / 3.5-4.5. The bounds (0.5 s for one hold, 1.5 s for all) sit far above load and far
        below a convoy. No kernel delay accounting is needed (task_delayacct is off on the reference host and in its
        containers: /proc/<pid>/stat's blkio ticks read 0);
      * FAIL QUIETLY — a call that raised (a reset connection) is a failure, never a status that passes.
    """
    from tests.node_applier import applier_listens
    proxy, hub, run, _ = gateway(PARALLEL)
    monkeypatch.setattr(sys.modules[__name__], "_WATCHER", [threading.get_native_id()])

    def call(method, path, body):
        """One writer's request, waiting as long as it takes to be served: the watchdog below is progress."""
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=None)
        conn.request(method, path, body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"{}")
    applier_listens(proxy.cfg, "gui")
    results: list = []
    parses: list = []
    plans: list = []
    loader, plan_swap = proxy.fleet_store.loader, run.plan_swap
    proxy.fleet_store.loader = lambda text, source: (parses.append(1), loader(text, source))[1]
    run.plan_swap = lambda cfg: (plans.append(1), plan_swap(cfg))[1]
    backups = tmp_path / "backups"
    before = len(list(backups.iterdir())) if backups.exists() else 0
    clock = _HoldClock(run._lock)
    run._lock = run.lock = proxy.fleet_store.run_lock = clock
    from vllm_lb import atomic
    monkeypatch.setattr(atomic, "write_bytes", _disk_io(atomic.write_bytes))
    proxy.fleet_store._read = _disk_io(proxy.fleet_store._read)

    def one(i: int) -> None:
        try:
            many(i)
        except Exception as exc:  # noqa: BLE001 — every thread's end is recorded, its failure too
            results.append(("raised", (0, repr(exc))))

    def many(i: int) -> None:
        kind = i % 4
        if kind == 0:
            results.append(("reload", call("POST", "/lb/fleet/reload", {})))
        elif kind == 1:
            results.append(("start", call("POST", "/lb/servers/gui", {"enabled": True})))
        elif kind == 2:
            results.append(("detach", call("POST", "/lb/servers/gui/detach", {})))
        else:
            results.append(("attach", call("POST", "/lb/servers/gui/attach", {"load_balancer": "chat"})))
    threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(50)]
    for t in threads:
        t.start()
    served, served_at = 0, time.monotonic()
    while any(t.is_alive() for t in threads) and time.monotonic() - served_at < STALL_S:
        time.sleep(0.05)
        now = len(clock.holds) + len(results)
        if now != served:
            served, served_at = now, time.monotonic()
    alive = sum(1 for t in threads if t.is_alive())
    assert not alive, (f"{alive} writers unanswered and no hold of the run's lock ended for {STALL_S:g} s: "
                       f"a lock-order deadlock")
    assert [r for r in results if r[0] == "raised"] == [], results
    assert len(results) == 50 and all(status < 500 for _, (status, _) in results), results
    blocked = [b for b, _, _ in clock.holds]
    assert len(blocked) >= sum(1 for kind, _ in results if kind != "start"), "every fleet writer took the run's lock"
    assert max(blocked) < 0.5 and sum(blocked) < 1.5, (
        f"the run's lock was held while its holder waited: {max(blocked):.3f} s at most, {sum(blocked):.3f} s in all "
        f"over {len(blocked)} holds, besides {sum(d for _, d, _ in clock.holds):.3f} s on the disk — a convoy")
    assert {(status, body.get("changed")) for kind, (status, body) in results if kind == "reload"} == {(200, False)}
    # A drag over a drag the other thread already made is the routes' own answer, never the lock's or the store's.
    assert [r for r in results if r[0] in ("detach", "attach") and r[1][0] != 200
            and r[1][1]["error"]["type"] not in ("already_attached", "already_detached")] == []
    made = sum(1 for kind, (status, _) in results if kind in ("detach", "attach") and status == 200)
    assert made > 0
    assert (len(parses), len(plans)) == (made, made), "one parse and one plan per write made, none per reload or Start"
    assert len(list(backups.iterdir())) - before == made, "one backup per write made"
    _same_as_a_fresh_process(tmp_path, proxy, hub, run)


def test_a_reload_without_the_run_lock_is_an_assertion_error(tmp_path, gateway):
    proxy, _, _, _ = gateway(SHARED)
    with pytest.raises(AssertionError, match="ClusterRun.lock"):
        proxy.fleet_store.reload(lambda fleet, text: None)


def test_a_swap_without_the_run_lock_is_an_assertion_error(tmp_path, gateway):
    proxy, _, _, _ = gateway(SHARED)
    with pytest.raises(AssertionError, match="ClusterRun.lock"):
        proxy.swap_fleet(proxy.cfg.fleet, Path(proxy.cfg.fleet_path).read_text())


def test_a_start_read_before_a_swap_goes_on_only_if_the_swap_left_its_server_as_it_was(tmp_path, gateway):
    """A Start reads its server's config, then takes the run's lock (`start_guard`); a swap may land between. Routes
    alone changed: it goes on. Rebuilt with another launch, or gone: refused, saying so (proxy.py `_redescribed`)."""
    proxy, hub, run, call = gateway(SHARED)
    read = hub.cluster_cfgs["pair"]
    _edit(tmp_path, "  alt:\n", GUI2 + "  alt:\n")
    assert call("POST", "/lb/fleet/reload", {})[0] == 200
    assert hub.cluster_cfgs["pair"] is not read and proxy._redescribed("pair", read) == "", "kept as it runs"
    _off(hub, "pair")
    _off(hub, "alt")                        # alt is in the run on the same box group: its launch changes too
    _edit(tmp_path, "interconnect: 198.51.100.1", "interconnect: 198.51.100.9")
    assert call("POST", "/lb/fleet/reload", {})[0] == 200
    assert "re-described" in proxy._redescribed("pair", read)
    hub.set_cluster({**hub.cluster_views["gui2"], "state": "off"}, "gui2")
    _edit(tmp_path, GUI2, "")
    assert call("POST", "/lb/fleet/reload", {})[0] == 200
    assert "left this run" in proxy._redescribed("gui2", read)


# ── the guards each pinned ────────────────────────────────────────────────────────────────────────────────────────────

def test_a_classic_server_removed_by_hand_is_a_restart(tmp_path, gateway):
    proxy, hub, run, call = gateway(SHARED)
    before = proxy.cfg
    text = (tmp_path / "fleet.yml").read_text()
    text = text.replace("  node-2-classic: {load_balancer: chat, control: broker, url: http://192.0.2.11:8000, "
                        "boxes: [node-2]}\n", "").replace("[[pair, node-1-classic, node-2-classic]]",
                                                          "[[pair, node-1-classic]]")
    (tmp_path / "fleet.yml").write_text(text)
    status, body = call("POST", "/lb/fleet/reload", {})
    assert status == 409 and body["error"]["type"] == "fleet_needs_restart", body
    assert "classic servers" in body["error"]["message"]
    assert proxy.cfg is before


def test_a_route_only_swap_hands_the_new_fleet_to_the_kept_loop(tmp_path, gateway):
    proxy, hub, run, call = gateway(PARALLEL)
    text = (tmp_path / "fleet.yml").read_text()
    gui = text.index("  gui:\n")
    (tmp_path / "fleet.yml").write_text(text[:gui] + text[gui:].replace("load_balancer: chat", "load_balancer: none", 1))
    assert call("POST", "/lb/fleet/reload", {}) == (200, {"changed": True})
    assert run.loops.loops["gui"].cfg.fleet is proxy.cfg.fleet, "the kept loop reads the new fleet"
    assert proxy.cfg.fleet.servers["gui"].load_balancer is None


def test_the_hardware_listener_and_the_health_monitor_follow_a_swap(tmp_path, gateway):
    from vllm_lb.health import HealthEvaluator, HealthMonitor
    from vllm_lb.hw import HwCollector
    proxy, hub, run, call = gateway(SHARED)
    hw = HwCollector(proxy.cfg)
    monitor = HealthMonitor(HealthEvaluator(proxy.cfg.fleet.health, proxy.cfg.fleet), hardware=dict,
                            backends=list, broker_enabled=False, period_s=1)
    proxy.fleet_followers += [hw.follow, monitor.follow]          # as __main__ registers them
    _edit(tmp_path, "  alt:\n", GUI2 + "  alt:\n")
    assert call("POST", "/lb/fleet/reload", {}) == (200, {"changed": True})
    assert hw._cfg.fleet is proxy.cfg.fleet and monitor.evaluator.fleet is proxy.cfg.fleet


def test_the_followers_are_registered_at_boot():
    """__main__ hands the swap its two followers — the hardware listener's and the health monitor's."""
    main = (Path(__file__).resolve().parents[1] / "vllm_lb" / "__main__.py").read_text()
    assert "proxy.fleet_followers += [hw.follow, monitor.follow]" in main


def test_a_storage_edit_under_a_running_server_is_taken_in_place(tmp_path, gateway):
    """A box's store is where recipe models and images are provisioned, never what a running engine was launched
    with (cluster_run.launch_changes): it is taken under the running pair, which keeps running."""
    proxy, hub, run, call = gateway(SHARED)
    hub.set_cluster({**hub.cluster_views["pair"], "state": "running"}, "pair")
    loop = run.loops.loops["pair"]
    _edit(tmp_path, "    interconnect: 198.51.100.1\n",
          "    interconnect: 198.51.100.1\n    storage: {models: /srv/models, images: /srv/images}\n")
    assert call("POST", "/lb/fleet/reload", {}) == (200, {"changed": True})
    assert run.loops.loops["pair"] is loop and hub.cluster_views["pair"]["state"] == "running"
    assert proxy.cfg.fleet.boxes["node-1"].storage.models == "/srv/models"


def test_a_start_for_a_server_a_swap_removed_is_refused_as_not_in_the_run(tmp_path, gateway):
    """The Start read its server before the swap took it out (proxy.py `_switch_body`): 409 server_inactive, never a
    KeyError."""
    proxy, hub, run, call = gateway(SHARED)
    _edit(tmp_path, "  alt:\n", GUI2 + "  alt:\n")
    assert call("POST", "/lb/fleet/reload", {})[0] == 200
    hub.set_cluster({**hub.cluster_views["gui2"], "state": "off"}, "gui2")
    _edit(tmp_path, GUI2, "")
    assert call("POST", "/lb/fleet/reload", {})[0] == 200
    sent = []

    class _Answer:
        def send_json(self, status, body):
            sent.append((status, body))
    proxy._switch_body(_Answer(), {"enabled": True}, "gui2")
    assert sent and sent[0][0] == 409 and sent[0][1]["error"]["type"] == "server_inactive", sent
