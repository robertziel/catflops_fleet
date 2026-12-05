"""The one shared, lock-guarded state between the proxy threads and the control loop.

Everything a decision needs is read through `snapshot()` — a consistent copy — so the
router and scaler stay pure. Mutation goes through the few verbs below; the `Backend`
objects handed out by `backend_for` are the live ones (the prober and the tests set fields
on them), the ones inside a snapshot are copies.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import replace
from typing import Callable

from vllm_lb import topology
from vllm_lb.config import Config
from vllm_lb.cluster import CLASSIC, CLUSTER_MODE, limits_view
from vllm_lb.cluster_defaults import recommended_for
from vllm_lb.cores import READ_KEYS
from vllm_lb.served_window import served_window
from vllm_lb.state import CLUSTER, LEASE_RUNNING, VLLM, Backend, Lease, Snapshot
from vllm_lb.throughput import Throughput

log = logging.getLogger(__name__)

#: A backend's history, one entry per probe the meters took, oldest first. `at` is the LB's clock, so
#: the page can place each sample in a fixed time bucket; `live` says whether a missing rate is a
#: server that was down or one that was not measured; `tok_s` is the old name of `gen_tok_s`, kept
#: until the page has migrated.
HISTORY_RINGS = ("at", "live", "depth", "running", "gen_tok_s", "prompt_tok_s", "tok_s", "kv_pct",
                 "hit_pct", "prefill_tok_s", "computed_tok_s", "steps_s", "tokens_step",
                 "kv_reload_bytes_s", "kv_store_bytes_s", "kv_ram_pct", "kv_cached_pct")
#: The engine's own counters, as read, kept per server for the modeled FLOPs (cores.py `modeled_flops`, which
#: proxy.py takes over the CUDA CORES tile's window). Server-side only: the page never receives them.
ENGINE_READS_KEPT = 32


def switch_route(name: str, one: Config) -> str:
    """WHERE a cluster's Start/Stop is POSTed (`servers[name].switch`): its own route for a cluster this LB drives
    (fleet.CONTROLS `drives`), "" for one it only observes — the panel offers a switch only where this names one."""
    from vllm_lb.fleet import CONTROLS
    return f"/lb/servers/{name}" if CONTROLS[one.cluster_control].drives else ""


def _desired_mode(view: dict) -> str | None:
    """The operator's desired cluster mode in a published view: `desired.mode`, or None without one."""
    return (view.get("desired") or {}).get("mode")


log = logging.getLogger(__name__)


def head_of(backends, cfg: Config):
    """SERVER `cfg`'s head backend among `backends` (its one-server Config): the cluster backend at its URL that it
    OWNS — None while another server sharing that address owns it (`Hub.set_address_owner`), so an OFF server of a box
    group never reads its sibling's engine as its own head (a live head, a loaded model, a KV pool)."""
    return next((b for b in backends if b.url == cfg.cluster_url and b.cluster == cfg.cluster_name), None)


class Hub:
    def __init__(self, cfg: Config, *, clock: Callable[[], float] = time.time, cluster_spec=None) -> None:
        #: `cluster_spec`: the ModelSpec the cluster switch holds when this process starts — whose pool and
        #: cost per token the pre-tick `recommended` below is worked out for. None: the configured pool.
        self.cfg = cfg
        self.clock = clock
        self._lock = threading.RLock()
        #: turn → the backend it was routed to (`route`).
        self._routed: dict = {}
        #: WHAT A HELD TURN WAITS ON (proxy `_hold_for_cluster`): bumped and broadcast by every write that can
        #: make a backend routable — a probe result, the cluster loop's view, the leases. A turn holding for
        #: a cluster that is starting sleeps here until the pair is published as held, instead of polling a
        #: snapshot; `_changes` is how a waiter tells a change it already saw from one it has not.
        self._changed = threading.Condition(self._lock)
        self._changes = 0
        #: THE TICKS the control loop finished (`note_tick`), counted under `_ticked` — what /lb/stream waits on, so
        #: each event it sends carries the tick's fresh probe and not a status read halfway through one.
        self._ticked = threading.Condition(self._lock)
        self._ticks = 0
        #: EVERY server in the run's one-server Config, by its fleet name (worklog/parallel-clusters.md) — the context
        #: each one's loop, view and backend are built from. The run is every declared server whose launch the fleet
        #: takes (`ClusterConfig.runs`, 2026-12-03 — nothing chosen to boot); one the fleet names but does not complete
        #: (a pair of one host) is not configured: no backend, no view, as before.
        self.cluster_cfgs: dict[str, Config] = {c.name: cfg.for_cluster(c.name) for c in cfg.clusters if c.runs}
        self.cluster_cfgs = {n: c for n, c in self.cluster_cfgs.items() if c.cluster_configured}
        configured = (
            [Backend(kind=VLLM, url=b.url, host_label=b.host_label, box=b.box)
             for b in cfg.vllm_boxes]
            + [Backend(kind=CLUSTER, url=c.cluster_url, cluster=name) for name, c in self.cluster_cfgs.items()]
        )
        #: ONE backend per URL, as first configured. The same URL listed twice used to make two
        #: backends, one of them never probed: two cards, and a server counted twice. SERVERS SHARING AN ADDRESS
        #: (the ssh servers of one box group: the head's api_address on the group's one api_port) share its one
        #: backend, whose `cluster` is the address's OWNER — the one of them that may have an engine there
        #: (`set_address_owner`, ClusterRun.publish_wanted); each keeps its own view and loop.
        self._by_url: dict[str, Backend] = {}
        for configured_backend in configured:
            self._by_url.setdefault(configured_backend.url, configured_backend)
        self._backends: list[Backend] = list(self._by_url.values())
        #: Per-backend rings, oldest first, appended once per PROBE. The page's own sparkline
        #: history died on every reload; this one outlives the tab.
        self._rings: dict[str, dict[str, deque]] = {
            b.url: {name: deque(maxlen=max(1, cfg.stat_history)) for name in HISTORY_RINGS}
            for b in self._backends}
        #: What each server generates and loads, measured (vllm_lb/throughput.py).
        self._throughput = {b.url: Throughput(b.kind, cfg.probe_interval_s) for b in self._backends}
        #: Per backend: (monotonic read time, the engine's counters or None for a probe that read nothing), one
        #: per probe the meters took, oldest first (`engine_reads`).
        self._engine_reads: dict[str, deque] = {b.url: deque(maxlen=ENGINE_READS_KEPT) for b in self._backends}
        self._leases: list[Lease] = []
        #: DEMAND: when a client request last ARRIVED. Only `note_request` writes it.
        self.last_request_at: float | None = None
        #: RETENTION: when this process adopted running leases from the one before it, and which.
        #: Only `note_recovered` writes them; they keep those leases and ask for nothing.
        self.adopted_at: float | None = None
        self.adopted_lease_ids: frozenset[str] = frozenset()
        #: The Stop: when the cluster's desired mode last went `cluster` → `classic` (`set_cluster`).
        self.cluster_stopped_at: float | None = None
        #: Declared clusters NOT in this run whose stored wish wants them up (`set_wanted_off_run`).
        self.wanted_off_run: list[str] = []
        #: THE TAGGED DEFAULT MODELS (default_model.py): load balancer -> its tagged model, set by the proxy at boot and
        #: on every tag write — in each snapshot (`extra["default_tags"]`), so every routing question reads the same.
        self.default_tags: dict[str, str] = {}
        self.default_tags_error = ""
        #: THE RECORDED CONTEXT WINDOWS (lb_window.WindowRecords): (load balancer, model) -> Window, set by the proxy on
        #: every record write — in each snapshot (`extra["window_records"]`), so every routing question reads the same.
        self.window_records: dict = {}
        #: Per server: was its view last SEEN holding (observed, not off) — kept across a later `unknown`, cleared by
        #: `off` (`set_cluster`). An `unknown` that hides what was seen holding still holds (ClusterRun.holding).
        self.seen_holding: dict[str, bool] = {}
        self.last_pressure_at: float | None = None
        #: Timestamps of admissions that could not get an unsaturated leased vLLM while
        #: a capable box was idle. Our own queueing, made visible to the scaler.
        self._starved: list[float] = []
        self.db_ok = True
        self.db_error = ""
        self.requests_total = 0
        self.started_at = clock()
        self.last_tick_at: float | None = None
        self.last_tick_error = ""
        self.context_state = ""
        self.vllm_capacity = None
        self.vllm_capacity_detail = ""
        self.run_next_state = ""
        self.gpu_slots_state = ""
        self.boxes_on = True
        self.boxes_detail = ""
        #: Each cluster as ITS loop last published it, by name. Until its first tick: configured, not observed — and
        #: never held. A node this LB only observes gets the observed view's own shape (vllm_lb/topology.py).
        self.cluster_views: dict[str, dict] = {name: self._initial_view(c, cluster_spec)
                                               for name, c in self.cluster_cfgs.items()}

    @staticmethod
    def _initial_view(cfg: Config, cluster_spec=None) -> dict:
        if cfg.cluster_control in topology.ONE_HOST:
            return topology.observed_view(cfg, state="unknown", detail="not observed yet", held=False,
                                          since=time.time())
        return {"configured": True, "topology": topology.view(cfg),
                "desired": None, "state": "unknown",
                "detail": "not observed yet", "held": False, "loading": {},
                "boxes": {}, "url": cfg.cluster_url,
                "limits": limits_view(),
                # No pair has been SEEN running yet, so none is claimed; and the
                # defaults are resolved by the loop (the box's settings, the catalog).
                "effective": None, "defaults": None,
                # The window the running launch was started with, and its build (served_window.py): none seen yet.
                "launch_window": None, "launch_build": None,
                "since": time.time(),
                # The stored model's OWN tuned seats, not a hardcoded 16: a page loaded in the
                # ~2 s before the loop's first tick must already be offered — and
                # the router must already admit — the depth that model is offered. No model
                # (the catalog did not load): no seats, so the router admits nothing there.
                "max_depth": (cluster_spec.profile(CLUSTER_MODE).tuned.max_num_seqs
                              if cluster_spec is not None and cluster_spec.profile(CLUSTER_MODE) is not None else None),
                "recommended": (rec.view() if cluster_spec is not None and (rec := recommended_for(cluster_spec)) is not None
                                else None),
                "clamp": "",
                "declared": None, "applier": None}

    @property
    def cluster_view(self) -> dict:
        """THE cluster's view — the one-cluster alias of `cluster_views` (worklog/parallel-clusters.md): the view when
        exactly one cluster is configured, `{"configured": False}` when none, and `{"configured": False, "servers":
        [names]}` when several — so no reader of the singular can mistake one of several for the whole."""
        if len(self.cluster_views) == 1:
            return next(iter(self.cluster_views.values()))
        if not self.cluster_views:
            return {"configured": False}
        return {"configured": False, "servers": list(self.cluster_views)}

    # ── reads ──────────────────────────────────────────────────────────────

    def backends(self) -> list[Backend]:
        with self._lock:
            return list(self._backends)

    def cluster_state(self) -> dict:
        """The cluster view as the cluster loop last published it (`set_cluster` replaces it whole, so
        the dict handed out is never mutated under the reader)."""
        with self._lock:
            return self.cluster_view

    def backend_for(self, url: str) -> Backend:
        return self._by_url[url.rstrip("/")]

    def leases(self) -> list[Lease]:
        with self._lock:
            return list(self._leases)

    def snapshot(self, now: float | None = None) -> Snapshot:
        with self._lock:
            return Snapshot(
                now=self.clock() if now is None else now,
                backends=[replace(b) for b in self._backends],
                leases=list(self._leases),
                last_request_at=self.last_request_at,
                last_pressure_at=self.last_pressure_at,
                adopted_at=self.adopted_at,
                adopted_lease_ids=self.adopted_lease_ids,
                cluster_stopped_at=self.cluster_stopped_at,
                db_ok=self.db_ok,
                db_error=self.db_error,
                boxes_on=self.boxes_on,
                vllm_capacity=self.vllm_capacity,
                extra={"requests_total": self.requests_total,
                       "started_at": self.started_at,
                       "last_tick_at": self.last_tick_at,
                       "last_tick_error": self.last_tick_error,
                       "context_state": self.context_state,
                       "vllm_capacity_detail": self.vllm_capacity_detail,
                       "run_next_state": self.run_next_state,
                       "gpu_slots_state": self.gpu_slots_state,
                       "starved_recent": self._starved_count(
                           self.cfg.scale_up_sustain_s, self.clock() if now is None else now),
                       "boxes_detail": self.boxes_detail,
                       "cluster": dict(self.cluster_view),
                       # EVERY active cluster by name, each carrying it and WHERE its switch is posted (its own route
                       # for a cluster this LB drives; "" for one it only observes): what /lb/status.servers and the
                       # panel's cards read.
                       "clusters": {n: {**v, "name": n,
                                        "switch": switch_route(n, self.cluster_cfgs[n]) if n in self.cluster_cfgs else "",
                                        # THE DEFAULT CLUSTER (fleet `default`): where a request naming no model goes
                                        "default": any(c.name == n and c.default for c in self.cfg.clusters)}
                                    for n, v in self.cluster_views.items()},
                       # Declared clusters NOT in this run whose stored wish wants them up (cluster_run.publish_wanted):
                       # their engines may run, so "a cluster is wanted" counts them (Snapshot.cluster_wanted).
                       "wanted_off_run": list(self.wanted_off_run),
                       "default_tags": dict(self.default_tags),
                       "default_tags_error": self.default_tags_error,
                       "window_records": dict(self.window_records)},
            )

    # ── writes ─────────────────────────────────────────────────────────────

    def set_window_records(self, records: dict) -> None:
        """The recorded windows routing holds each (load balancer, model) to (lb_window.WindowRecords)."""
        with self._lock:
            self.window_records = dict(records)

    def set_default_tags(self, tags: dict[str, str], error: str = "") -> None:
        """The tagged default models now (default_model.DefaultTags.tags) and why the tag file could not be read
        ("" when it could) — a held turn may now be routable."""
        with self._lock:
            self.default_tags = dict(tags)
            self.default_tags_error = error
            self._changed_now()

    def set_leases(self, leases: list[Lease]) -> None:
        with self._lock:
            self._leases = list(leases)
            self._changed_now()

    # ── change notification (held turns) ───────────────────────────────────

    def _changed_now(self) -> None:
        """Called with the lock held by every write a held turn may be waiting for."""
        self._changes += 1
        self._changed.notify_all()

    def change_version(self) -> int:
        """Read BEFORE the snapshot a waiter decides on, so a change between the two is never slept through."""
        with self._lock:
            return self._changes

    def notify_change(self) -> None:
        """Wake every waiter to look again — the proxy's drain uses it: a turn held for the cluster must
        stop waiting for a pair this process will no longer serve."""
        with self._lock:
            self._changed_now()

    def wait_for_change(self, seen: int, timeout: float) -> int:
        """Sleep until something changed since `seen` (a `change_version`), or `timeout` passed. Returns
        the version now."""
        with self._lock:
            if self._changes == seen and timeout > 0:
                self._changed.wait(timeout)
            return self._changes

    def note_starved(self, at: float | None = None) -> None:
        """One admission of ours settled for worse — or for nothing — while a box that could
        take a vLLM lease sat idle. That is demand for another server, and the only place it is
        visible is here, because the router sends such a turn to the fallback before the vLLM's
        own `waiting` counter ever moves."""
        with self._lock:
            self._starved.append(self.clock() if at is None else at)
            del self._starved[:-200]

    def _starved_count(self, window_s: float, now: float) -> int:
        return sum(1 for t in self._starved if now - t <= window_s)

    def starved_in(self, window_s: float, now: float | None = None) -> int:
        with self._lock:
            return self._starved_count(window_s, self.clock() if now is None else now)

    def note_recovered(self, leases: list) -> None:
        """RETENTION, not demand: the running leases a restart adopts are kept through their idle
        window, counted from now (`scaler.retained_leases`).

        A fresh process has no request on record and nothing in flight — the exact shape of "idle
        past the window" — so its first tick released every lease it had just recovered and
        re-asked two seconds later; under leased-only routing that gap is a 503. The first fix
        stamped `last_request_at` and each adopted box's `last_used_at`, and the scaler read that
        stamp as DEMAND: on 2026-09-15 an adopted fallback lease became a vLLM lease nine minutes
        later, when the GB10 boxes came back, with no client request at all. So adoption records only
        what it is — which leases, and when — and a lease that then goes unused is still released
        once the window has passed.
        """
        with self._lock:
            running = frozenset(l.lease_id for l in leases if l.status == LEASE_RUNNING)
            if running:
                self.adopted_at, self.adopted_lease_ids = self.clock(), running

    def note_request(self) -> None:
        """An inference request ARRIVED (served or not — demand is demand)."""
        with self._lock:
            self.last_request_at = self.clock()
            self.requests_total += 1

    def route(self, turn, pick):
        """`(snapshot, pick(snapshot))`, the choice COUNTED against its backend in the same step (`Backend.routed`)
        until the request starts there (`note_request_start`), is routed again, or ends (`unroute`). Apart from the
        choice, a burst saw one server empty until its engine's first headers, and all of it went there."""
        with self._lock:
            self.unroute(turn)
            snap = self.snapshot()
            backend = pick(snap)
            if backend is not None:
                # The BACKEND, not its URL: a cluster that leaves the run takes its URL with it (`remove_cluster`).
                self._routed[turn] = counted = self._by_url[backend.url]
                counted.routed += 1
            return snap, backend

    def _still_here(self, url: str) -> Backend | None:
        """`url`'s backend — or None, SAID: a request may outlive its cluster's place in the run (`remove_cluster`), and
        what it would have recorded has nowhere to go."""
        b = self._by_url.get(url)
        if b is None:
            log.warning("[hub] %s left the run with a request in flight: its accounting is not kept", url)
        return b

    def unroute(self, turn) -> None:
        with self._lock:
            counted = self._routed.pop(turn, None)
            if counted is not None:
                counted.routed -= 1

    def note_request_start(self, url: str, turn=None) -> None:
        """Also stamps `last_used_at`: idleness is judged per BOX, not per fleet. `turn`: no longer only `routed`."""
        with self._lock:
            self.unroute(turn)
            b = self._still_here(url)
            if b is None:
                return
            if b.waiting + max(b.running, b.inflight) == 0:
                b.progress_at = self.clock()        # the stall clock starts when work arrives
            b.inflight += 1
            b.last_used_at = self.clock()

    def note_request_end(self, url: str) -> None:
        with self._lock:
            b = self._still_here(url)
            if b is None:
                return
            b.inflight = max(0, b.inflight - 1)
            self._throughput[b.url].request_ended(self.clock())

    def note_usage(self, url: str, verdict) -> None:
        """What UsageTap made of one response the LB relayed to `url` (exactly once per response): a
        Usage is counted, a reason tallied, None — not an accounted shape — changes nothing.

        A server's history stays its own counters' — every client's tokens, never ours laid over them."""
        with self._lock:
            b = self._still_here(url.rstrip("/"))
            if b is None:
                return
            now = self.clock()
            throughput = self._throughput[b.url]
            throughput.note_usage(verdict, now)

    def note_response(self, url: str, status: int) -> int:
        """Record a DELIVERED response's status; returns the backend's 5xx streak.

        Only a 5xx counts: a 4xx is the client's fault and says nothing about the backend. Any
        non-5xx clears the streak, so this only ever fires on a backend that is failing
        consistently — not one having a bad minute.
        """
        with self._lock:
            b = self._still_here(url)
            if b is None:
                return 0
            b.failure_streak = b.failure_streak + 1 if status >= 500 else 0
            return b.failure_streak

    def penalise(self, url: str, seconds: float, error: str) -> None:
        with self._lock:
            b = self._still_here(url)
            if b is None:
                return
            b.penalty_until = self.clock() + seconds
            b.last_error = error[:200]

    def history(self, url: str) -> dict[str, list]:
        """This backend's recent past, oldest first. Server-side on purpose: the page used to
        accumulate its own sparkline, so a reload erased every stat's history."""
        with self._lock:
            ring = self._rings.get(url.rstrip("/"))
            return ({k: list(v) for k, v in ring.items()} if ring
                    else {name: [] for name in HISTORY_RINGS})

    def engine_reads(self, url: str) -> list[tuple[float, dict | None]]:
        """The engine's own counters at each probe the meters took, oldest first (`ENGINE_READS_KEPT`)."""
        with self._lock:
            return list(self._engine_reads.get(url.rstrip("/"), ()))

    def engine_gauges(self, url: str, keys) -> dict | None:
        """`keys` of the last scrape the meters took for `url`, all from that ONE read — or None when the last probe
        read nothing (a server down, /metrics not answering): never an older read's figures."""
        with self._lock:
            meter = self._throughput.get(url)
            scrape = meter.last_scrape() if meter is not None else None
            return {k: scrape.get(k) for k in keys} if scrape is not None else None

    def generated_window(self, url: str) -> dict | None:
        """`url`'s GENERATED tok/s and the window it ends at (Throughput `generated_window`); None for a server
        this hub does not know."""
        with self._lock:
            meter = self._throughput.get(url)
            return meter.generated_window() if meter is not None else None

    def throughput(self, backend: Backend, now: float, traffic=None) -> dict:
        """The `throughput` block of /lb/status for `backend` (a snapshot's copy of it). `traffic`: the
        catalog's `StepTraffic` when the LB models this server's bandwidth (throughput.py `bandwidth_model`)."""
        with self._lock:
            return self._throughput[backend.url].view(backend, now, self.started_at, traffic=traffic)

    def loaded(self, backend: Backend, now: float) -> dict:
        """The `loaded` block of /lb/status: the model `backend` holds, in its own words."""
        with self._lock:
            return self._throughput[backend.url].loaded(backend, now)

    def update_backend(self, url: str, **fields) -> None:
        """Apply a probe result, and MEASURE throughput across successive probes.

        A server reports monotonic counters, never a rate, so tok/s is a delta — and the hub is the
        only place that sees both samples. Each server's `Throughput` holds one `RateMeter` per
        series and decides what a delta may say: a first sample, a counter reset (a sidecar restarts
        every time a lease is released and re-taken), a probe gap, or a probe that read nothing —
        server down, scrape failed — gives no rate and says why, and 0 is a measurement. A delta's
        time is `mono_at`, when the probe READ the counters; `last_probe_at` is the tick's wall clock.
        """
        scrape = fields.pop("scrape", None)
        mono_at = fields.pop("mono_at", None)
        with self._lock:
            b = self._by_url[url]
            prev_depth = b.waiting + max(b.running, b.inflight)
            new_at = fields.get("last_probe_at")
            started = scrape.get("process_start_time") if isinstance(scrape, dict) else None
            if isinstance(started, (int, float)) and not isinstance(started, bool):
                # WHEN ITS ENGINE STARTED (Backend.engine_started_at), off its own /metrics: a fact of the process
                fields["engine_started_at"] = float(started)
            elif isinstance(scrape, dict) or fields.get("live") is False:
                # a /metrics READ that states no process start, or the server down: the old process's start is
                # nobody's now — never carried onto whatever answers next. A probe whose /metrics was not read
                # (scrape None while live) keeps it: a missed scrape is not a new process.
                fields["engine_started_at"] = None
            for k, v in fields.items():
                setattr(b, k, v)
            if "max_model_len" in fields:                   # a /v1/models read: the window it STATED
                b.stated_window = fields["max_model_len"]
                if scrape and scrape.get("engine"):         # ...and which engine answered, in its own words
                    b.engine = scrape["engine"]
                elif not b.live:
                    b.engine = None
                self._resolve_window(b)
            if new_at is not None or "live" in fields:      # a probe result: routability may have moved
                self._changed_now()
            # A PROBE result carries `last_probe_at`; the proxy's inflight bookkeeping does not.
            sample = None
            if new_at is not None:
                read_at = time.monotonic() if mono_at is None else mono_at
                sample = self._throughput[b.url].observe(
                    live=b.live, scrape=scrape, at=new_at, inflight=b.inflight, mono_at=read_at)
                if sample is not None:
                    b.tokens_per_s = sample.gen_tok_s
                    # A probe that read nothing is kept as a None, so no interval is taken across it.
                    self._engine_reads[b.url].append(
                        (read_at, {k: scrape.get(k) for k in READ_KEYS} if b.live and scrape else None))
            # PROGRESS, for `stalled_s`: work MOVED (Throughput `moved`) — a generated or credited
            # prompt token, or KV usage changing, which is all a long prefill shows for minutes — and
            # work arriving at an idle backend starts the clock rather than inheriting an old one.
            if b.waiting + max(b.running, b.inflight) == 0:
                b.progress_at = None
            elif ((sample is not None and sample.moved)
                  or prev_depth == 0 or b.progress_at is None):
                b.progress_at = new_at if new_at is not None else self.clock()
            # Sample the ring on PROBE results only — and only on a probe the meters took. The
            # proxy adjusts `inflight` through here around each request; counting those would
            # sample the same instant many times over and draw the shape of our traffic instead
            # of the backend's load.
            if sample is not None:
                # KV OCCUPANCY and the PREFIX HIT RATE, per probe, so the card can draw the pool filling
                # and the cache it evicts on one history. `kv_cache_usage` is the engine's gauge (a
                # fraction); the hit rate is over THIS interval's prompt tokens — cached against computed
                # — never cumulative, so a cache that just started evicting shows it on the next dot.
                kv = scrape.get("kv_cache_usage") if scrape else None
                kv_pct = None if kv is None else round(float(kv) * 100.0, 1)
                # THE PREFIX CACHE beside it: the pool's share held for prefixes no running request holds
                # (`kv_cached_tokens`), over the same scrape's pool. A gap where the engine publishes no such count
                # (vLLM, TensorFold) or no pool — never an estimate, never a 0.
                held = scrape.get("kv_cached_tokens") if scrape else None
                pool = scrape.get("kv_pool_tokens") if scrape else None
                kv_cached_pct = round(100.0 * held / pool, 1) if held is not None and pool else None
                cached = scrape.get("prompt_cached_total") if scrape else None
                computed = scrape.get("prompt_computed_total") if scrape else None
                last = getattr(self, "_prompt_last", None)
                if last is None:
                    last = self._prompt_last = {}
                hit_pct = None
                prev = last.get(b.url)
                if prev is not None and cached is not None and computed is not None:
                    dc, dk = cached - prev[0], computed - prev[1]
                    if dc >= 0 and dk >= 0 and dc + dk > 0:
                        hit_pct = round(100.0 * dc / (dc + dk), 1)
                if cached is not None and computed is not None:
                    last[b.url] = (cached, computed)
                # PREFILL SPEED, per probe, so the saturation row's PREFILL has its own past under it:
                # the same `prefill_speed` /lb/status heads it with (Throughput `prefill_speed`) —
                # computed prefill tokens over prefill seconds, from the requests that FINISHED in the
                # last PREFILL_WINDOW_S. It moves only when a request finishes its prefill or leaves the
                # window, so its line is a staircase; an empty window is a gap, never a 0. The billed
                # `prompt_tok_s` is another quantity, with its own ring under PROMPT.
                prefill = self._throughput[b.url].prefill_speed()["tok_s"]
                # ENGINE STEPS a second and tokens a step, over THIS interval (cores.py reads them):
                # a gap when the engine restarted or completed no step between the two probes.
                steps_s = tokens_step = None
                steps = scrape.get("steps_total") if scrape else None
                stoks = scrape.get("step_tokens_sum") if scrape else None
                slast = getattr(self, "_steps_last", None)
                if slast is None:
                    slast = self._steps_last = {}
                sprev = slast.get(b.url)
                if sprev is not None and steps is not None and stoks is not None:
                    dt, dn, dk = new_at - sprev[0], steps - sprev[1], stoks - sprev[2]
                    if dt > 0 and dn > 0 and dk >= 0:
                        steps_s, tokens_step = round(dn / dt, 3), round(dk / dn, 1)
                if steps is not None and stoks is not None:
                    slast[b.url] = (new_at, steps, stoks)
                else:
                    slast.pop(b.url, None)
                ring = self._rings[b.url]
                for name, value in (("at", new_at), ("live", b.live),
                                    # WHAT THE CARD HEADS, so the dots under a number are that
                                    # number's own past: the engine's running + waiting (gateway.js
                                    # `onServer`), and a GAP when /metrics did not answer — the card
                                    # then heads "—", and the zeros probe.py leaves in running and
                                    # waiting are placeholders, not a queue measured empty. Requests
                                    # this LB forwarded that the engine has not admitted are not in
                                    # it: the card stopped heading them (5660b68, "there's no ours
                                    # that is not running nor waiting"). The ROUTER's depth
                                    # (router.py `depth`) stays `waiting + max(running, inflight)` —
                                    # deliberately pessimistic, right for admission control and
                                    # wrong for a drawn history.
                                    ("depth", (b.running + b.waiting) if b.depth_known else None),
                                    # RUNNING ALONE, beside the depth that adds the queue to it: the
                                    # card divides a rate by this to draw what ONE request was getting
                                    # (gateway.js `perRequestOf`). Dividing by the depth would charge a
                                    # queued request for tokens it was not being given.
                                    ("running", b.running if b.depth_known else None),
                                    ("gen_tok_s", sample.gen_tok_s),
                                    ("prompt_tok_s", sample.prompt_tok_s),
                                    ("tok_s", sample.gen_tok_s),
                                    ("kv_pct", kv_pct), ("kv_cached_pct", kv_cached_pct),
                                    ("hit_pct", hit_pct),
                                    ("prefill_tok_s", prefill),
                                    # PREFILL on the card: the prompt tokens the engine COMPUTED per
                                    # second of wall clock — `prompt.computed_tok_s`, PROMPT's own
                                    # window with the cache hits left out. Not `prefill_tok_s`, which
                                    # is one request's pace per second it spent prefilling.
                                    ("computed_tok_s", sample.computed_tok_s),
                                    ("steps_s", steps_s), ("tokens_step", tokens_step),
                                    # THE KV TIER IN THE HOST'S RAM, reloaded and stored, bytes a second: the
                                    # `kv_offload` block's own rates, so the line under it is their past. A
                                    # server without the tier exposes no counter, and its samples are gaps.
                                    ("kv_reload_bytes_s", sample.kv_reload_bytes_s),
                                    ("kv_store_bytes_s", sample.kv_store_bytes_s),
                                    # …and how full it is (`kv_offload.occupancy_pct`, derived), the tile's top graph.
                                    ("kv_ram_pct", sample.kv_ram_pct)):
                    ring[name].append(value)

    def set_db_state(self, ok: bool, error: str = "") -> None:
        with self._lock:
            self.db_ok, self.db_error = ok, error

    def set_pressure(self, at: float | None) -> None:
        with self._lock:
            self.last_pressure_at = at

    def set_live_boxes(self, labels: set[str]) -> None:
        """Which gpu workers are heartbeating, by host_label. Maps onto each backend's box so
        the UI can say "no server here" instead of "down" for a box that is plainly working."""
        boxes = {b.box for b in self.cfg.vllm_boxes if b.host_label in labels}
        with self._lock:
            for b in self._backends:
                b.box_alive = (b.box in boxes) if b.box else None

    def set_parked_boxes(self, labels: set[str]) -> None:
        """Which gpu lanes the operator has PARKED, by host_label.

        Parked is a decision, not a fault: the broker starts nothing on that box, the LB will
        not lease it, and the card must say so in its own words rather than borrowing the red
        one that means "this machine is not answering"."""
        boxes = {b.box for b in self.cfg.vllm_boxes if b.host_label in labels}
        with self._lock:
            for b in self._backends:
                b.parked = (b.box in boxes) if b.box else None

    def set_vllm_capacity(self, count: int | None, detail: str = "") -> None:
        with self._lock:
            self.vllm_capacity, self.vllm_capacity_detail = count, detail

    def set_context_state(self, state: str) -> None:
        with self._lock:
            self.context_state = state

    def set_run_next_state(self, state: str) -> None:
        with self._lock:
            self.run_next_state = state

    def set_gpu_slots_state(self, state: str) -> None:
        with self._lock:
            self.gpu_slots_state = state

    def add_cluster(self, one: Config, cluster_spec=None) -> None:
        """A server JOINS the run (cluster_run.ClusterRun `_add`): its one-server Config, its initial view, and its
        backend (probed from the next tick on, with its own rings and meters) — or, where another server in the run
        already answers on its URL (the ssh servers of one box group), that backend, SHARED: the address keeps its
        owner (`set_address_owner`). ValueError for a name already here or a URL a classic server has."""
        name = one.cluster_name
        with self._lock:
            if name in self.cluster_cfgs:
                raise ValueError(f"server {name!r} is already in this run")
            shared = self._by_url.get(one.cluster_url)
            if shared is not None and shared.kind != CLUSTER:
                raise ValueError(f"server {name!r}: {one.cluster_url} is already a backend of this LB")
            if shared is None:
                b = Backend(kind=CLUSTER, url=one.cluster_url, cluster=name)
                self._by_url[b.url] = b
                self._backends.append(b)
                self._rings[b.url] = {k: deque(maxlen=max(1, self.cfg.stat_history)) for k in HISTORY_RINGS}
                self._throughput[b.url] = Throughput(b.kind, self.cfg.probe_interval_s)
                self._engine_reads[b.url] = deque(maxlen=ENGINE_READS_KEPT)
            self.cluster_cfgs[name] = one
            self.cluster_views[name] = self._initial_view(one, cluster_spec)
            self._changed_now()

    def order_clusters(self, names: list[str]) -> None:
        """The run's servers in `names`' order — the fleet file's, as a fresh boot builds them (cluster_run.ClusterRun
        `apply_swap`): a server a swap brings in sits where the file puts it, never appended. In place: every holder of
        these maps sees the one order."""
        with self._lock:
            for table in (self.cluster_cfgs, self.cluster_views):
                kept = [(n, table[n]) for n in names if n in table] + [(n, v) for n, v in table.items() if n not in names]
                table.clear()
                table.update(kept)
            self._changed_now()

    def set_config(self, cfg: Config) -> None:
        """THE LIVE FLEET SWAP's root Config (cluster_run.ClusterRun.apply_swap): what `snapshot` reads each server's
        `default` and the classic boxes off. The servers' own configs, views and backends change through
        `add_cluster` / `remove_cluster` / `replace_cluster`."""
        with self._lock:
            self.cfg = cfg
            self._changed_now()

    def replace_cluster(self, one: Config) -> None:
        """A server IN the run takes its one-server Config from a swapped fleet in place (ClusterRun.apply_swap): its
        view, backend and meters are kept — only what the swap may change under a running server (its routes) differs.
        ValueError for a server not here or one whose address moved: that is a leave and a join, never an update."""
        name = one.cluster_name
        with self._lock:
            old = self.cluster_cfgs.get(name)
            if old is None:
                raise ValueError(f"server {name!r} is not in this run")
            if old.cluster_url != one.cluster_url:
                raise ValueError(f"server {name!r} moved from {old.cluster_url} to {one.cluster_url}: it leaves the run "
                                 f"and joins again, never updated in place")
            self.cluster_cfgs[name] = one
            self._changed_now()

    def remove_cluster(self, name: str) -> None:
        """A server LEAVES the run (cluster_run.ClusterRun `_drop`, once nothing it started may run): its view and
        config go, and its backend — unless another server in the run shares its address, which then keeps it (and
        owns it, if the leaver did)."""
        with self._lock:
            one = self.cluster_cfgs.pop(name)
            self.cluster_views.pop(name, None)
            self.seen_holding.pop(name, None)
            rest = self.sharing(one.cluster_url)
            b = self._by_url.get(one.cluster_url)
            if b is not None and rest:
                if b.cluster == name:
                    b.cluster = rest[0]
            elif b is not None:
                del self._by_url[one.cluster_url]
                self._backends = [x for x in self._backends if x.url != b.url]
                for table in (self._rings, self._throughput, self._engine_reads):
                    table.pop(b.url, None)
            self._changed_now()

    def sharing(self, url: str) -> list[str]:
        """The servers in the run answering on `url`, in the run's order — two or more only for the ssh servers of one
        box group (one head address, one api_port)."""
        with self._lock:
            return [n for n, c in self.cluster_cfgs.items() if c.cluster_url == url]

    def address_owner(self, url: str) -> str | None:
        """The server whose engine the backend at `url` is read as (`set_address_owner`) — None for no cluster backend
        there."""
        with self._lock:
            b = self._by_url.get(url)
            return b.cluster if b is not None and b.kind == CLUSTER else None

    def set_address_owner(self, url: str, name: str) -> None:
        """Server `name` OWNS the backend at `url` it shares (`sharing`): what is probed there is ITS engine — the
        router reads that backend under its view, and only its loop sees the head as its own. Asked by the run
        (ClusterRun.publish_wanted): the one of them that may have an engine there. ValueError for a server that does
        not answer there."""
        with self._lock:
            if name not in self.sharing(url):
                raise ValueError(f"server {name!r} does not answer on {url} in this run")
            b = self._by_url[url]
            if b.cluster != name:
                log.info("[hub] %s now answers for server %s (was %s)", url, name, b.cluster)
                b.cluster = name
                self._changed_now()

    def set_cluster(self, view: dict, name: str | None = None) -> None:
        """Publish cluster `name`'s loop view (`name` may be left out while ONE cluster is configured). The router
        reads `held`, `desired` and `max_depth`. ValueError for a name among several that is not one of them.

        Also notes the STOP — the desired mode going from `cluster` to `classic` — because classic
        demand counts from there (`scaler.classic_demand_at`)."""
        with self._lock:
            if name is None:
                if len(self.cluster_views) != 1:
                    raise ValueError(f"set_cluster: {len(self.cluster_views)} servers "
                                     f"({', '.join(self.cluster_views) or 'none configured'}) — name one")
                name = next(iter(self.cluster_views))
            if self.cluster_views and name not in self.cluster_views:
                raise ValueError(f"set_cluster: no server {name!r}; the servers are {', '.join(self.cluster_views)}")
            if _desired_mode(self.cluster_views.get(name) or {}) == CLUSTER_MODE and _desired_mode(view) == CLASSIC:
                self.cluster_stopped_at = self.clock()
            self.cluster_views[name] = dict(view)
            state = view.get("state")
            if state == "off":
                self.seen_holding[name] = False
            elif state not in (None, "unknown"):
                self.seen_holding[name] = True
            # A NEW VIEW may carry the launch the head's window is (`launch_window`, `launch_build`): re-read every
            # head of this cluster that a probe already resolved, so a window never waits a probe interval for it.
            for b in self._backends:
                if b.kind == CLUSTER and b.cluster == name and (b.window_source is not None or b.window_why):
                    self._resolve_window(b)
            self._changed_now()

    def _resolve_window(self, b: Backend) -> None:
        """`b.max_model_len` = the window it serves (served_window.py): what its /v1/models stated, or — for an engine
        whose listing never states one — its cluster's `launch_window`; else None, with `window_why` LOGGED once per
        change of reason. A server that is not live serves no window and is not explained. Under the lock."""
        if not b.live:
            b.max_model_len, b.window_source, b.window_why = b.stated_window, None, ""
            return
        view = (self.cluster_views.get(b.cluster) or {}) if b.kind == CLUSTER else {}
        w = served_window(stated=b.stated_window, engine_key=b.engine, launch_window=view.get("launch_window"),
                          build=view.get("launch_build"))
        if w.why and w.why != b.window_why:
            log.warning("[window] %s serves no known context window (/v1/models max_model_len stays null): %s",
                        b.url, w.why)
        elif w.source != b.window_source and w.value is not None:
            log.info("[window] %s serves a %d-token window (from its %s)", b.url, w.value,
                     "own /v1/models" if w.source == "engine" else "launch record")
        b.max_model_len, b.window_source, b.window_why = w.value, w.source, w.why

    def set_wanted_off_run(self, names: list[str]) -> None:
        """The declared clusters outside this run whose stored wish wants them up (cluster_run.ClusterRun)."""
        with self._lock:
            self.wanted_off_run = list(names)

    def set_boxes_on(self, on: bool, detail: str = "") -> None:
        with self._lock:
            self.boxes_on, self.boxes_detail = on, detail

    def note_tick(self, error: str = "") -> None:
        with self._lock:
            self.last_tick_at = self.clock()
            self.last_tick_error = error
            self._ticks += 1
            self._ticked.notify_all()

    def tick_count(self) -> int:
        """How many ticks have finished — read BEFORE the status a stream sends, so a tick that ends while it is
        being built is never slept through."""
        with self._lock:
            return self._ticks

    def wait_for_tick(self, seen: int, timeout: float, stop: threading.Event | None = None) -> int:
        """Sleep until a tick finished after `seen` (a `tick_count`), `timeout` passed or `wake_tick_waiters` was
        called. Returns the count now; the caller tells a tick from a timeout by comparing it with `seen`.

        `stop` (the proxy's end-of-streams flag) is checked UNDER THE LOCK `wake_tick_waiters` notifies under: the
        drain sets it, then wakes. A stream still sending its event when that wake-up lands would otherwise wait out
        its whole idle bound — it sees the flag here instead and does not wait at all."""
        with self._lock:
            if self._ticks == seen and timeout > 0 and not (stop is not None and stop.is_set()):
                self._ticked.wait(timeout)
            return self._ticks

    def wake_tick_waiters(self) -> None:
        """Wake every stream to look again without a tick — the proxy's drain ends them this way."""
        with self._lock:
            self._ticked.notify_all()
