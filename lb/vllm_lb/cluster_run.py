"""THE RUN — every declared server this LB can launch, each with its loop (worklog/parallel-clusters.md; operator,
2026-10-17 and 2026-12-03).

The fleet file is a CATALOG: every server this fleet CAN run, alternatives included (two may share a box). THE RUN IS
EVERY LAUNCHABLE ONE (`ClusterConfig.runs`): from boot each has its view, its backend, its loop and, for a pair, its
switch. BEING IN THE RUN STARTS NOTHING — a loop observes; only a server's STORED WISH (its switch: a pair's `mode:
cluster`, a node's intent `state: up`) starts it, and nothing here or in a loop writes one by itself. A server whose
launch the fleet refuses (`unlaunchable`, e.g. a card with no measured start memory) is DECLARED, NOT RUN: no loop, no
backend, its reason in `/lb/status.declared` — it blocks only itself. Until 2026-12-03 the run was a chosen subset (the
fleet's `run_at_boot`, then the panel's activate / deactivate for one run): both are retired — the key is refused at
load naming `migrate`, the routes answer 410.

THE LIVE FLEET SWAP (`plan_swap`, `apply_swap`; proxy.py `swap_fleet`) is the one way a server enters or leaves the run
after boot, through `_add` / `_drop`: it takes a fleet file the gateway did not write — the operator's hand edit, read
on POST /lb/fleet/reload or before the gateway's next write — WITHOUT A RESTART: by server name, a removed server
leaves, an added launchable one joins, one whose routes alone changed is kept as it runs, and one whose launch changed
is rebuilt while it is off and refused while it is not. A refused swap changes nothing. Its lock order is the one of
every fleet write: this run's lock, then the store's (fleet_store.py).

SERVERS SHARING AN ADDRESS — the ssh servers of one box group answer on the head box's api_address and the GROUP's one
api_port (one rank container per box, so one port) — are all in the run, each with its loop and view, over the ONE
backend at that address (hub.py). Its OWNER is the one of them that HOLDS (`holding`; `publish_wanted` names it each
tick and after every Start): what is probed there is that server's engine, and only its loop reads the head as its own
(`hub.head_of`). At most one of them is up at a time — that is the box rule below: a sibling holding the boxes blocks
the other's Start, naming it, and an off sibling's loop never downs the holder's ranks (they carry the holder's
`catflops.server` label — foreign to it).

A server may be started only while every box it names is FREE — or SHARED: the servers holding it and this one all
state their memory need and the sum fits the box's one pool (`fleet.share_problem`: a unified-memory box's
the box's memory less the fleet's memory_free; each need is `fleet.pool_need` at its stored wish, the Start's at what it asks). Anything else — an
unknown need, a discrete box, a sum over the bound — is refused naming the box, its holders and the GiB. THE ONE
DEFINITION OF "THIS BOX IS TAKEN" is `blockers_for(server, launch)`: it takes a fleet Server, declared or a candidate
not yet in the file (a placement asks for one before it writes it), and a box is HELD by
  * any DECLARED server — in the run or not — that WANTS to be up: its stored wish says so. Read off disk, so it holds
    from the moment a Start is written, before any tick observes it (AUDIT-FINAL P1-1: two Starts with no tick between
    were both taken), and across an LB restart (P1-2). An unreadable wish holds too: it cannot be proven free;
  * any server in the run whose view is OBSERVED and not `off` — starting, running, finishing, freeing, failed: it
    may still have an engine on the box (`view_holds`) — or whose view is `unknown` after it was seen holding, or with
    boxes a Start recorded and not seen `off` since: an unread box is never offered to a second engine. `unknown` for a
    server never seen holding and never started here (a node that never started and does not answer) holds nothing —
    except an OBSERVED node (control `none`), which has no wish: it holds until seen `off`;
  * a rank another server launched, as this server's own loop observed it (S9, `_foreign_ranks`);
  * AN ORPHAN — a state directory under lb/state/servers/ whose server the fleet file no longer declares, and whose
    stored wish is still up: an engine may run there with no loop watching it. EVERY START WRITES THE BOXES IT TAKES
    beside its wish (`record_boxes`: servers/<name>/boxes.json, before the wish), so such a directory still says which
    boxes it holds; one that says none (written before this rule) cannot be placed, and the LB REFUSES TO BOOT naming
    it (`refuse_unplaced`) rather than guess — found at run time it holds every box.
An OBSERVED node (control `none`) starts nothing, so it needs no free box; and a one-host node (`none` or `local`)
holds no box against a pair (`fleet.measured_beside`): the memory it uses is the box's, which the pair's own start
check measures (tp-rank's gate on MemAvailable) — never a need it would have to state. A node starting beside a running
pair is not measured, so the pair holds the box against it. A second engine on one GPU beyond what its pool holds is
the one thing this must never allow. A Start's check and its write are ONE step under `lock` (`start_guard`), so there
is no window between asking it and taking the box.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path
from urllib.parse import urlsplit

from vllm_lb import topology, version_switch
from vllm_lb.catalog import CLUSTER_MODE
from vllm_lb.cluster_defaults import desired_store
from vllm_lb.config import Config
from vllm_lb.fleet import measured_beside
from vllm_lb.hub import Hub
from vllm_lb.perflog import BootRecorder

log = logging.getLogger("vllm_lb.cluster_run")

#: tp-rank launch settings the LB passes through from its own environment, when set. (The pair's RoCE ports,
#: CLUSTER_IB_HCA / CLUSTER_IB_GID_INDEX, were here until 2026-12-03: they are its box group's `roce` now —
#: `tp_rank_env` sends them from the fleet, and the env names are refused at boot, config.RETIRED_KEYS.)
#: CLUSTER_WORKER_UNIT is the broker worker's boot backstop `heal` restarts on a box — this deployment's unit name,
#: tp-rank defaults none (unset: heal remounts and says no backstop was named).
TP_RANK_SETTINGS = ("CLUSTER_CACHE_DIR", "CLUSTER_GPU_TELEMETRY", "CLUSTER_WORKER_UNIT")


def tp_rank_env(cfg: Config) -> dict[str, str]:
    """The settings EVERY tp-rank call carries for `cfg`'s one cluster: what only the fleet file holds — the port the
    head is probed on, the head's interconnect, the NIC the ranks bind, the RAM share a start may take and the
    cluster's prefill budget (`max_num_batched_tokens`: vLLM's --max-num-batched-tokens when neither the operator's
    knob nor the model's own says; CLUSTER_MAX_NUM_BATCHED_TOKENS is retired from the LB's own environment and
    tp-rank defaults none), its box group's RoCE ports where its link is roce (CLUSTER_IB_HCA / CLUSTER_IB_GID_INDEX:
    what an engine that opens them itself needs — TensorFold's one-shot all-gather; tp-rank `tensorfold_cmd` refuses a
    RoCE launch without them) — plus whichever launch settings the operator set (`TP_RANK_SETTINGS`). A cluster that
    states no budget is refused here, naming the key, never launched at a number nobody chose.

    A PREFILL BUDGET THE ENGINE REFUSES IS NOT SENT (2026-12-03): a server whose every offered row runs an engine that
    chooses its own prompt chunk (`catalog.ENGINE_REFUSES` — TensorFold) states none in the fleet file (the loader
    refuses the key there, `fleet._prefill_budget`), and its env carries no CLUSTER_MAX_NUM_BATCHED_TOKENS; tp-rank
    asks none of such an engine. Whether the budget is taken is the fleet's to say (`Server.takes_prefill_budget`), read
    here — never inferred from the number being absent."""
    (cluster,) = cfg.clusters
    takes = _takes_prefill_budget(cfg, cluster.name)
    if takes and cluster.max_num_batched_tokens is None:
        raise ValueError(f"the fleet file states no prefill budget for server {cluster.name!r}: set "
                         f"servers.{cluster.name}.max_num_batched_tokens (vLLM --max-num-batched-tokens, e.g. 8192)")
    env = {"CLUSTER_PORT": str(urlsplit(cfg.cluster_url).port or 80),
           # WHICH SERVER every call is for: tp-rank labels the ranks it launches `catflops.server=<name>` and refuses
           # to replace, stop or remove one labelled with another's — one container name serves every ssh server.
           "CLUSTER_SERVER": cluster.name,
           "CLUSTER_MASTER_ADDR": cfg.cluster_hosts[0].interconnect,
           # The NIC NCCL and Gloo bind on each rank (the fleet's `iface`): the deployment's link, never the script's guess.
           "CLUSTER_IFACE": cluster.iface or "",     # none named: tp-rank refuses the launch, naming it
           # The fleet's share of each box's MemTotal a start may take: tp-rank's memory guard kills under the rest.
           "CLUSTER_RAM_USABLE_FRACTION": str(cluster.ram_usable_fraction)}
    if takes:
        env["CLUSTER_MAX_NUM_BATCHED_TOKENS"] = str(cluster.max_num_batched_tokens)
    env.update(topology_facts(cfg, cluster.name))
    roce = cfg.fleet.servers[cluster.name].roce
    if roce is not None:
        env.update(roce.env())
    env.update((key, os.environ[key]) for key in TP_RANK_SETTINGS if key in os.environ)
    return env


def _takes_prefill_budget(cfg: Config, name: str) -> bool:
    """Does server `name` launch an engine that takes a prefill budget (`fleet.Server.takes_prefill_budget`)? Read off
    its fleet entry; a server with none to read from is refused, naming it — tp_rank_env serves a fleet's ssh server."""
    if cfg.fleet is None or name not in cfg.fleet.servers:
        raise ValueError(f"server {name!r} has no fleet file entry to read its prefill budget from (LB_FLEET)")
    return cfg.fleet.servers[name].takes_prefill_budget


def topology_facts(cfg: Config, name: str) -> dict[str, str]:
    """THE TOPOLOGY tp-rank is told (vllm_lb/executors.py `Topology.facts`): the TP size, the node count, the GPUs a
    rank sees, the link, the cards' memory family, the box's platform — from the fleet file, never tp-rank's own
    assumption (it has none since 2026-10-30). One env serves every rank (SshExecutor adds only the box's address), so
    the facts must be the same on every rank box; a fleet whose boxes differ is refused naming the first difference
    (docs/design/engines.md, Open items: per-rank facts)."""
    from vllm_lb.executors import topology_of
    if cfg.fleet is None or name not in cfg.fleet.servers:
        raise ValueError(f"server {name!r} has no fleet file entry to read its topology from (LB_FLEET)")
    fc = cfg.fleet.servers[name]
    topo = topology_of(fc, cfg.fleet.boxes)
    per_box = {b.name: topo.facts(b) for b in topo.boxes}
    first = next(iter(per_box.values()))
    for box, facts in per_box.items():
        differs = {k: (first[k], v) for k, v in facts.items() if first[k] != v}
        if differs:
            raise ValueError(f"server {name!r}: box {box!r} differs from the head in {differs}: one tp-rank env serves "
                             f"every rank")
    return first


def model_row(spec, variant: str | None) -> dict:
    """A model's catalog row as the board names it — of `/lb/status` `declared[].model_row` (what a fleet entry
    declares) and `servers.<name>.serves.row` (what a server runs): the ref (`<id>` or `<id>@<variant>`), the row's
    label with the variant said, and the served name a twin shares."""
    return {"id": f"{spec.id}@{variant}" if variant else spec.id, "served_name": spec.served_name,
            "label": f"{spec.label} · {variant}" if variant else spec.label}


class RunRefused(ValueError):
    """A join, a leave or a fleet swap the run refuses, with the HTTP status the API answers it with."""

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(message)
        self.status, self.kind = status, kind


class ClusterLoops:
    """EVERY loop of the run, by its server's fleet name, ticked in the run's order — the one object the Controller's
    cluster phase holds. Each loop was built from its own one-server Config (`Config.for_cluster`) and publishes under
    its own name (`Hub.set_cluster`). Ticks copy the dict: a fleet swap from the proxy thread may land mid-tick."""

    def __init__(self, loops: dict | None = None, after_tick=None) -> None:
        self.loops: dict = dict(loops or {})
        #: Called after every tick (`ClusterRun.publish_wanted`): the holds and what is wanted outside the run, re-read.
        self.after_tick = after_tick
        #: Called after that: what acts on what the loops just observed — the board's removal deadlines (servers_api.py
        #: `ServersApi.tick`, on its own clock: a binned server stopped, then removed once its view is off).
        self.followers: list = []

    def tick(self, now: float) -> None:
        for loop in list(self.loops.values()):
            loop.tick(now)
        if self.after_tick is not None:
            self.after_tick()
        for follow in list(self.followers):
            follow()


def build_cluster_loop(cfg: Config, hub: Hub, leases, switch, catalog=None, identity=None):
    """ONE cluster's loop (`cfg` its one-cluster Config), or None. Built only AFTER the proxy listens: nothing the
    cluster needs (the SSH executor, its key) may cost the gateway its port. `leases` is None with the broker off.

    A ONE-HOST node (vllm_lb/topology.py) gets the same loop with no executor and no pair switch: it reads the node's
    HTTP API through the probe and publishes the cluster view — and, for a node the LB requests (control `local`),
    releases the operator's wish as the intent its host applies (node_control.py): a file, never a channel."""
    from vllm_lb.cluster_loop import ClusterLoop

    if cfg.cluster_configured and cfg.cluster_control in topology.ONE_HOST:
        # A node the LB requests records its starts in the pair's boot log (one line per up intent released); one it
        # only observes started nothing here, so it records none.
        boots = BootRecorder.from_config(cfg) if cfg.cluster_control == topology.LOCAL else None
        return ClusterLoop(cfg, hub, leases, executor=None, store=None, catalog=catalog, boots=boots)
    if switch is None:
        return None
    from vllm_lb.executors import executor_class

    # The executor its control runs it by (executors.py; the ssh pair: tp-rank over SSH). tp-rank ships next to this
    # package and is fed to each box on every call. It is told what only this LB's configuration holds: the port the
    # head is probed on, the head's interconnect, and the TOPOLOGY (TP, nodes, GPUs, link, memory, platform) — plus
    # whichever launch settings the operator set.
    env = tp_rank_env(cfg)
    executor_cls = executor_class(cfg.cluster_control)
    if executor_cls is None:
        raise ValueError(f"server {cfg.cluster_name!r}: control {cfg.cluster_control!r} is run by no executor here")
    # `identity`: box setup's answer of which fleet and box id a rank on each box is labelled with (box_setup.py).
    executor = executor_cls(
        key_path=cfg.cluster_ssh_key, known_hosts=cfg.cluster_known_hosts,
        script_path=str(Path(__file__).resolve().parent.parent / "cluster" / "tp-rank"), env=env, identity=identity)
    # The cluster boot log lives beside the perf windows and is switched off with them (LB_PERF=0).
    return ClusterLoop(cfg, hub, leases, executor=executor, store=switch, boots=BootRecorder.from_config(cfg))


def build_cluster_loops(cfg: Config, hub: Hub, leases, switches: dict, catalog=None, identity=None) -> ClusterLoops:
    """One loop per server the hub holds a view for (`Hub.cluster_cfgs`: the run);
    `switches`: each ssh cluster's switch by name — a driven pair without one gets no loop, as before."""
    loops = {}
    for name, one in hub.cluster_cfgs.items():
        loop = build_cluster_loop(one, hub, leases, switches.get(name), catalog=catalog, identity=identity)
        if loop is not None:
            loops[name] = loop
    return ClusterLoops(loops)


#: The file every Start writes beside its server's wish (`ClusterRun.record_boxes`): the boxes that wish takes — what
#: still says them once the fleet file no longer declares the server (an ORPHAN, see the module).
BOXES_FILE = "boxes.json"


@dataclass(frozen=True)
class Orphan:
    """A state directory under lb/state/servers/ whose server the fleet file does not declare and whose stored wish is
    up (`read_orphans`): its name, its directory, the boxes its last Start took (None: it recorded none) and how its
    wish reads (`why`)."""

    name: str
    dir: str
    boxes: tuple[str, ...] | None
    why: str


def view_holds(view: dict | None) -> bool:
    """Does a server's published view say an engine may be on its boxes: OBSERVED (not `unknown`) and not `off` —
    starting, running, finishing, freeing, failed. One that was never observed claims and holds nothing by its view."""
    return view is not None and view.get("state") not in (None, "off", "unknown")


def _servers_dir(cfg: Config) -> str:
    """lb/state/servers/ — where every server's state directory is (node_control.state_path_for); "" with no state."""
    from vllm_lb.node_control import SERVERS_DIR
    root = cfg.state_root or cfg.cluster_state_path
    return os.path.join(os.path.dirname(root), SERVERS_DIR) if root else ""


def _wish_up(path: str) -> str:
    """How the wish at `path` (a pair's switch or a node's intent: one file name for both, node_control.state_path_for)
    says UP — "" when it does not, or there is none. One that cannot be read says up: never free on a file nobody
    could read."""
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError:
        return ""
    except (OSError, ValueError) as exc:
        return f"its wish {path} cannot be read ({exc})"
    if not isinstance(raw, dict):
        return f"its wish {path} is no JSON object"
    if raw.get("mode") == CLUSTER_MODE:
        return f"its switch says mode {CLUSTER_MODE}"
    if raw.get("state") == "up":
        return "its intent says up"
    return ""


def read_orphans(cfg: Config) -> list[Orphan]:
    """EVERY ORPHAN of `cfg`'s state directory (see the module), by name: an undeclared server's directory whose wish
    is up, with the boxes its `boxes.json` names (None when it has none, or it cannot be read as a list of boxes)."""
    base = _servers_dir(cfg)
    if not base or not os.path.isdir(base):
        return []
    declared = {c.name for c in cfg.clusters}
    wish_file = os.path.basename(cfg.state_root or cfg.cluster_state_path)
    out = []
    for name in sorted(os.listdir(base)):
        directory = os.path.join(base, name)
        if name in declared or not os.path.isdir(directory):
            continue
        why = _wish_up(os.path.join(directory, wish_file))
        if not why:
            continue
        try:
            with open(os.path.join(directory, BOXES_FILE), encoding="utf-8") as f:
                listed = json.load(f).get("boxes")
        except (OSError, ValueError, AttributeError):
            listed = None
        boxes = tuple(listed) if isinstance(listed, list) and listed and all(isinstance(b, str) for b in listed) else None
        out.append(Orphan(name, directory, boxes, why))
    return out


def refuse_unplaced(orphans: list[Orphan]) -> None:
    """THE BOOT REFUSAL (ValueError) for an orphan that recorded no boxes: an engine may run on boxes nobody can name,
    so no box can be called free — refused naming the directory and the two ways out, never a guess."""
    for o in orphans:
        if o.boxes is None:
            removed = os.path.join(os.path.dirname(os.path.dirname(o.dir)), "removed")
            raise ValueError(
                f"{o.dir} is the state of server {o.name!r}, which the fleet file does not declare, and {o.why} — but "
                f"it records no boxes ({BOXES_FILE}, written beside the wish by every Start since 2026-12-03), so the "
                f"boxes its engine may hold cannot be known: declare {o.name!r} in the fleet file again and stop it "
                f"from its switch, or — once its engine is gone — move the directory out of the run's way "
                f"(mv {o.dir} {removed}/{o.name}.<UTC>)")


def _box_names(server) -> list[str]:
    """The boxes `server` names, head first: a fleet Server's `boxes`, or a ClusterConfig's hosts (a Config built from
    the singular cluster_* fields, with no fleet file)."""
    from vllm_lb.fleet import Server
    if isinstance(server, Server):
        return [b.name for b in server.boxes]
    return [h.box for h in server.hosts]


class ClusterRun:
    """The run (see the module). `hub.cluster_cfgs` IS the set — the hub holds each server's config, view and backend;
    this object adds the loops and the pair switches, the holds, and the rules for a swap."""

    def __init__(self, cfg: Config, hub: Hub, catalog=None, *, orphans: list[Orphan] | None = None) -> None:
        """ValueError — the boot refused (`refuse_unplaced`) — for an orphan that recorded no boxes. `orphans`: the
        holds as already read (the swap's run over a new fleet takes this run's), never refused again."""
        self.cfg, self.hub, self.catalog = cfg, hub, catalog
        self.leases = None
        self.switches: dict = {}
        #: Stores of the ssh servers NOT in this run, kept only to read their switch file (`wants_up`).
        self._stores: dict = {}
        self.loops = ClusterLoops(after_tick=self.publish_wanted)
        #: THE RUN'S ONE LOCK: fleet swaps and a Start's check-and-write (`start_guard`). Re-entrant: a holder of it
        #: asks `blockers`, which reads the switches it guards.
        self._lock = threading.RLock()
        self.lock = self._lock
        if orphans is None:
            orphans = read_orphans(cfg)
            refuse_unplaced(orphans)
        #: The orphans' holds (see the module), read at boot and again every tick (`publish_wanted`).
        self._orphans: list[Orphan] = list(orphans)
        #: THE GATEWAY'S BOX SETUP (box_setup.BoxSetup), set by __main__ before `start`: which identity each rank is
        #: labelled with, and why a box may not take one yet. None in a run built without one (the tests' runs).
        self.box_setup = None
        #: SERVERS BEING PROVISIONED (vllm_lb/provision.py): written to the fleet file, not switched up yet, a job
        #: fetching what they need — each HOLDS its boxes (`holding`) until its job ends.
        self.preparing: set[str] = set()

    def _identity(self):
        return self.box_setup.identity if self.box_setup is not None else None

    def unset_boxes(self, name: str) -> list[dict]:
        """`[{box, server: None, reason}]`: the boxes of ssh server `name` that have not passed box setup over the
        connection its ranks are reached at — a Start of it would launch a rank the gateway cannot label (tp-rank's
        catflops.box). [] for a server of any other control, or with no box setup wired."""
        cluster = self._declared(name)
        if cluster.control != topology.SSH:
            return []
        return self.unset_on(tuple((h.box, h.ssh_target) for h in cluster.hosts))

    def unset_on(self, hosts) -> list[dict]:
        """`unset_boxes` for boxes given as `(box, ssh target)` — a declared server's hosts, or a candidate's boxes not
        in the fleet file yet (placement.py prices a drop by it before writing it). [] with no box setup wired."""
        if self.box_setup is None:
            return []
        return [{"box": box, "server": None, "reason": f"box {box}: {why}"}
                for box, ssh in hosts for why in [self.box_setup.problem(box, ssh)] if why]

    # ── boot ────────────────────────────────────────────────────────────────────────────────────

    def boot_switches(self) -> dict:
        """One switch per ssh server in the run, by name — built before the hub's first view so the pre-tick
        `recommended` is the switch's model's (`__main__`)."""
        with self._lock:
            for name, one in self.hub.cluster_cfgs.items():
                if one.cluster_control == topology.SSH and name not in self.switches:
                    self.switches[name] = desired_store(one, catalog=self.catalog)
            return dict(self.switches)

    def start(self, leases) -> ClusterLoops:
        """The loops of every server the hub holds (the run), once the proxy listens and the broker adapter — if any —
        exists. `leases` is kept for the servers a fleet swap adds later."""
        self.leases = leases
        self.boot_switches()
        with self._lock:
            loops = build_cluster_loops(self.cfg, self.hub, leases, self.switches, catalog=self.catalog,
                                        identity=self._identity()).loops
            self.loops.loops.update({n: self._with_peers(n, loop) for n, loop in loops.items()})
        self.publish_wanted()
        return self.loops

    # ── what each declared server's stored wish says ────────────────────────────────────────────

    def _one(self, name: str) -> Config | None:
        """Server `name`'s one-server Config — the run's for one in it, else derived — or None when incomplete."""
        one = self.hub.cluster_cfgs.get(name) or self.cfg.for_cluster(name)
        return one if one.cluster_configured else None

    def wants_up(self, name: str) -> bool:
        """Does server `name`'s STORED wish say it is wanted up — in this run or not? A pair's switch file (`mode:
        cluster`, its switch in the run or a fresh read of the same file), a node's intent (`state: up`). An observed
        node stores none. An unreadable intent is True: a box is never called free on a file nobody could read."""
        one = self._one(name)
        if one is None:
            return False
        if one.cluster_control == topology.SSH:
            switch = self.switches.get(name)
            if switch is None:                 # not in this run: its switch file, read through a store kept per name
                switch = self._stores.get(name)
                if switch is None:
                    switch = self._stores[name] = desired_store(one, catalog=self.catalog)
            # A switch it could not read is reported as its DEFAULT (classic) with `last_error` set — never free on that.
            return switch.load().mode == CLUSTER_MODE or bool(switch.last_error)
        if one.cluster_control == topology.LOCAL:
            from vllm_lb import node_control as nc
            try:
                intent = nc.IntentStore(one.cluster_state_path).read()
            except ValueError:
                return True
            return intent is not None and intent["state"] == nc.UP
        return False

    def wanted_off_run(self) -> list[str]:
        """What is wanted up that no view of this run says yet: a declared server whose stored wish wants it up and
        that is NOT in the run (unlaunchable or incomplete) or whose loop has not read that wish yet (its view has no
        `desired` — the first tick after a restart: the classic planner never acts on its boxes in between), and every
        orphan — an engine this run did not start."""
        views = self.hub.cluster_views
        return [c.name for c in self.cfg.clusters if self.wants_up(c.name) and (
            c.name not in self.hub.cluster_cfgs or not (views.get(c.name) or {}).get("desired"))] + [
            o.name for o in self._orphans]

    def publish_wanted(self) -> None:
        """Every tick, once at start and after every Start (`start_guard`): the orphans read again, each shared
        address's owner named (`_own_addresses`), and the hub handed what is wanted outside this run, so
        `Snapshot.cluster_wanted` — the classic planner's and the router's "a server is wanted" — counts it too."""
        self._orphans = read_orphans(self.cfg)
        self._own_addresses()
        self.hub.set_wanted_off_run(self.wanted_off_run())

    def _own_addresses(self) -> None:
        """EACH SHARED ADDRESS'S OWNER (see the module): of the servers in the run answering there, the one that holds
        (`holding`) — kept while it still does; none holding, the owner stays as it is (nothing is up there)."""
        for url in dict.fromkeys(c.cluster_url for c in self.hub.cluster_cfgs.values()):
            names = self.hub.sharing(url)
            if len(names) < 2:
                continue
            holding = [n for n in names if self.holding(n)]
            if holding and self.hub.address_owner(url) not in holding:
                self.hub.set_address_owner(url, holding[0])

    # ── the one definition of "this box is taken" ───────────────────────────────────────────────

    def holding(self, name: str) -> bool:
        """THE ONE ANSWER to "does declared server `name` hold its boxes" (see the module): its stored wish wants it up,
        or — in the run — its view says an engine may be there (`view_holds`), or it is being provisioned (`preparing`:
        written, its job fetching what it needs before its switch goes up), or it is between the unload and the load of a
        version switch (version_switch.py: nothing else takes the room it comes back to), or its view is `unknown` and hides what
        may still be there: it was last SEEN holding (`Hub.seen_holding`: a Stop with an unread box publishes `unknown`
        while that box's rank runs) or a Start recorded its boxes (boxes.json) and it has not been seen `off` since.
        `unknown` holds nothing only for a server never seen holding and never started here — a node that never started
        and does not answer gets a plain Start. The box check, placement, the peers and each
        shared address's owner all read it. An OBSERVED node (control `none`) has no wish — its own deployment runs
        it — so it holds until its view is seen `off`, `unknown` included (its loop settles a node whose host refuses it
        to `off` after cluster.OBSERVED_SETTLE_S; an unreachable one stays `unknown`: Phase A F3)."""
        view = self.hub.cluster_views.get(name)
        if self._declared(name).control == topology.NONE:
            return view is not None and view.get("state") != "off"
        if view_holds(view) or self.wants_up(name) or name in self.preparing:
            return True
        if version_switch.under_way(os.path.dirname(self.cfg.for_cluster(name).cluster_state_path), name):
            return True
        if view is None or view.get("state") != "unknown":
            return False
        seen = self.hub.seen_holding.get(name)
        return bool(seen) or (seen is None and self.recorded_boxes(name))

    def _boxes_path(self, name: str) -> str:
        return os.path.join(os.path.dirname(self.cfg.for_cluster(name).cluster_state_path), BOXES_FILE)

    def recorded_boxes(self, name: str) -> bool:
        """Did a Start of server `name` record the boxes it took (servers/<name>/boxes.json, `record_boxes`)?"""
        return os.path.exists(self._boxes_path(name))

    def forget_boxes(self, name: str) -> None:
        """Take back the boxes a Start recorded and then did not take (its switch refused it: no wish written) — under
        the run's lock, as `record_boxes`. A file already gone is nothing to take back."""
        from vllm_lb.fleet_store import held
        if not held(self._lock):
            raise AssertionError("forget_boxes without ClusterRun.lock held by this thread (vllm_lb/cluster_run.py)")
        try:
            os.remove(self._boxes_path(name))
        except FileNotFoundError:
            pass

    def blockers(self, name: str, launch: dict | None = None) -> list[dict]:
        """`blockers_for` DECLARED server `name` (RunRefused 404 for a name the fleet lacks)."""
        return self.blockers_for(self._server(name), launch)

    def blockers_for(self, server, launch: dict | None = None) -> list[dict]:
        """THE ONE DEFINITION OF "THIS BOX IS TAKEN" (see the module): `[{box, server, reason[, alert]}]` — which of
        `server`'s boxes others hold and it may not share (`server`: the first holder; `reason` names every holder and
        the GiB) — [] when it may start. `server`: a fleet Server, declared or a candidate not yet in the file (or, with
        no fleet file, a ClusterConfig). `launch`: the launch keys a Start asks for (a local node's wish as it would be
        written); None = its stored wish's. An `alert` entry is said, never a block."""
        name, control = server.name, server.control
        if control == topology.NONE:
            return []  # it starts nothing: it routes to what its own deployment already runs
        boxes = _box_names(server)
        # A node UP already (its view not off) relaunches in the place it holds: a pair beside it started measuring it.
        up = (self.hub.cluster_views.get(name) or {}).get("state") not in (None, "off")
        out = []
        for box in boxes:
            held = [c.name for c in self.cfg.clusters
                    if c.name != name and any(x.box == box for x in c.hosts) and self.holding(c.name)
                    and not measured_beside(control, c.control)
                    and not (up and measured_beside(c.control, control))]
            # BESIDE A PAIR (ssh) that measures the box: judged on its rank's MemAvailable, never on stated needs.
            measured = [n for n in held if measured_beside(self._declared(n).control, control)]
            for n in measured:
                why = self._beside_problem(n, box, self._need(name, launch, server), name)
                if why:
                    # AN ALERT, NOT A BLOCK (operator 2026-10-24: "just estimate ram usage and show alert, but allow
                    # proceeding"): the Start goes through and the panel says the estimate.
                    out.append({"box": box, "server": n, "reason": f"box {box} is held by server {n}: {why}",
                                "alert": True})
            held = [n for n in held if n not in measured]
            if held:
                why = self._share_problem(box, {name: self._need(name, launch, server),
                                                **{n: self._need(n) for n in held}})
                if why:
                    out.append({"box": box, "server": held[0],
                                "reason": f"box {box} is held by server {', '.join(held)}: {why}"})
            for o in self._orphans:
                if o.name != name and (o.boxes is None or box in o.boxes):
                    out.append({"box": box, "server": o.name, "reason": (
                        f"box {box} is held by {o.name!r}, which the fleet file no longer declares: {o.why} "
                        f"({o.dir}) and its engine may still run there with nothing watching it — declare it again to "
                        f"stop it from its switch, or move its directory away once its engine is gone")})
        return self._foreign_ranks(name, boxes, out)

    def _foreign_ranks(self, name: str, boxes: list[str], found: list[dict]) -> list[dict]:
        """`found` plus a blocker for every box where server `name`'s own loop OBSERVED a rank that is not its own
        (`cluster.owned_rank`: another server's label, or an unlabeled rank nobody's switch holds) — a holder whatever
        the other server's wish says: its switch may be off while its ranks still run. `server` is the label (None for
        an unlabeled rank). A box already blocked by that same server is not named twice."""
        seen = (self.hub.cluster_views.get(name) or {}).get("boxes") or {}
        out = list(found)
        for box in boxes:
            rank = (seen.get(box) or {}).get("rank") or {}
            if not rank.get("foreign"):
                continue
            holder = rank.get("server")
            if any(b["box"] == box and b["server"] == holder and not b.get("alert") for b in out):
                continue
            out.append({"box": box, "server": holder, "reason": f"box {box} runs {rank['foreign']}"
                        if holder is not None else f"box {box}: {rank['foreign']}"})
        return out

    def holders(self, box: str) -> list[str]:
        """EVERYTHING THAT HOLDS `box` WHOLE — what a build or a fetch on it must wait for (operator, 2026-12-03: a
        docker build on a unified-memory box under a running engine crashed it): every declared server on it that
        holds (`holding`), every orphan whose recorded boxes include it, and the broker's own engine there — a classic
        server whose backend is live (broker_parrot started it; this gateway only leases it). Names, in that order."""
        with self._lock:
            out = [c.name for c in self.cfg.clusters if any(h.box == box for h in c.hosts) and self.holding(c.name)]
            out += [o.name for o in self._orphans if o.boxes is None or box in o.boxes]
            classic = self.cfg.fleet.backends.get(box) if self.cfg.fleet is not None else None
            if classic is not None and any(b.live and b.url == classic.url for b in self.hub.backends()):
                out.append(classic.name)
            return out

    def prepare_problem(self, box: str, name: str, server=None) -> str:
        """MAY server `name` BE PREPARED ON `box` NOW — a checkpoint fetched onto it or verified there — "" when it may,
        else why. Beside the servers holding the box it goes on while their stated needs and `name`'s own fit the box's
        one pool (`share_problem`, the rule its Start is judged by): a model that fits beside them is never refused for
        their presence (operator 2026-12-04). A holder whose need is not stated — the broker's own engine, an orphan —
        holds the box whole (fail closed). A BUILD is not asked here: it needs the box whole (`holders`). `server`: the
        fleet Server when it is a candidate the file does not declare yet."""
        held = [h for h in self.holders(box) if h != name]
        if not held:
            return ""
        declared = {c.name for c in self.cfg.clusters}
        needs = {name: self._need(name, None, server)}
        for h in held:
            needs[h] = (self._need(h) if h in declared
                        else f"{h} is not a server this gateway starts: its memory is not stated")
        why = self._share_problem(box, needs)
        return f"{box} is busy with {', '.join(held)} and is needed to prepare this recipe: {why}" if why else ""

    def _beside_problem(self, holder: str, box: str, need: float | str, name: str) -> str:
        """May node `name` (`need` GiB, or why unknown) start on `box` beside pair `holder` — "" when the box's
        MemAvailable, as the pair's rank measures it, less the need leaves the danger floor (`cluster_floor_gib`)."""
        view = self.hub.cluster_views.get(holder) or {}
        if view.get("state") != "running":
            return f"it is {view.get('state') or 'not observed'}: its use of the box is not settled"
        avail = ((view.get("boxes") or {}).get(box) or {}).get("mem_available_gib")
        if not isinstance(avail, (int, float)):
            return "the box's free memory is not measured"
        if isinstance(need, str):
            return f"{name}'s memory need is unknown ({need})"
        floor = self.cfg.cluster_floor_gib
        if avail - need < floor:
            return (f"{avail:.1f} GiB available, {name} needs {need:.2f} GiB: it would leave {avail - need:.1f} GiB, "
                    f"under the {floor:g} GiB floor")
        return ""

    def _need(self, name: str, launch: dict | None = None, server=None) -> float | str:
        """Server `name`'s GiB of its box's pool (`fleet.pool_need`) at `launch`, else at its stored wish — or why it
        cannot be said. `server`: the fleet Server asked about when it is a candidate the file does not declare yet."""
        from vllm_lb.fleet import Server, pool_need
        if self.cfg.fleet is None:
            return "no fleet file states it"
        if launch is None and any(c.name == name for c in self.cfg.clusters):
            one = self._one(name)
            if one is not None and one.cluster_control == topology.LOCAL:
                from vllm_lb import node_control as nc
                try:
                    wish = nc.IntentStore(one.cluster_state_path).read()
                except ValueError as exc:
                    return str(exc)
                launch = wish["launch"] if wish is not None else {}
        fleet_server = server if isinstance(server, Server) else self.cfg.fleet.servers.get(name)
        if fleet_server is None:
            return f"server {name!r} is in no fleet file"
        try:
            return pool_need(fleet_server, launch)
        except ValueError as exc:
            return str(exc)

    def _share_problem(self, box: str, needs: dict) -> str:
        from vllm_lb.fleet import share_problem
        if self.cfg.fleet is None:
            return f"no fleet file states box {box}'s memory: one server holds it whole"
        return share_problem(self.cfg.fleet.boxes[box], needs)

    def peers(self, name: str) -> dict[str, bool]:
        """The other declared servers on server `name`'s boxes → whether each holds its box now (`holding`): whose
        broker reservation a node of `name` may share, and for whom it keeps its own (cluster.plan_node_hold)."""
        boxes = {h.box for h in self._declared(name).hosts}
        with self._lock:
            return {c.name: self.holding(c.name) for c in self.cfg.clusters
                    if c.name != name and boxes & {h.box for h in c.hosts}}

    def start_guard(self, name: str, launch: dict | None = None):
        """The lock a Start of `name` (asking for `launch`, `blockers`) holds from its check to its write (proxy.py), and
        its blockers under it: the caller records the boxes (`record_boxes`) and writes the wish only while `blockers`
        is [] — one step, so two Starts cannot both pass the check. On leaving it the run re-reads who holds what
        (`publish_wanted`): a shared address passes to the server just started."""
        return _Guard(self, name, launch)

    def record_boxes(self, name: str) -> None:
        """THE BOXES A START TAKES, written beside server `name`'s wish (servers/<name>/boxes.json) BEFORE the wish: so
        every up wish on disk says its boxes — and still does once the fleet file stops declaring the server (an orphan,
        see the module). Called under the run's lock (`start_guard`). OSError propagates: a Start whose boxes cannot be
        recorded is not written."""
        from vllm_lb.atomic import write_json
        from vllm_lb.fleet_store import held
        if not held(self._lock):
            raise AssertionError("record_boxes without ClusterRun.lock held by this thread (vllm_lb/cluster_run.py)")
        one = self.cfg.for_cluster(name)
        write_json(os.path.join(os.path.dirname(one.cluster_state_path), BOXES_FILE),
                   {"server": name, "boxes": [h.box for h in self._declared(name).hosts], "at": time.time()})

    def _with_peers(self, name: str, loop):
        """`loop`, told its peers on the box (`peers`) and who owns an unlabeled rank there (`unlabeled_owner`) — or
        None."""
        if loop is not None:
            loop.peers = lambda: self.peers(name)
            loop.unlabeled_owner = lambda: self.unlabeled_owner(name)
        return loop

    def unlabeled_owner(self, name: str) -> str | None:
        """THE SERVER THAT OWNS AN UNLABELED RANK on server `name`'s boxes — one launched before tp-rank labelled each
        rank with its server (no `catflops.server`; S9's `lb.cluster.server` is not read, so a rank carrying only it is one): of the declared
        ssh servers on those boxes (`name` included), the ONE whose switch says mode cluster; with none saying so, the
        ONE that still HOLDS by its view (observed and not `off` — `unknown` claims nothing on a guess): a Stop writes
        mode classic, and the stopping server stays `finishing`/`releasing` while its ranks run, so it keeps them until
        they are down. None when several switches say cluster, or none does and several or none hold: then the rank is
        foreign to every server (`cluster.owned_rank`, UNLABELED_RANK) — never claimed on a guess, never downed."""
        boxes = {h.box for h in self._declared(name).hosts}
        beside = [c.name for c in self.cfg.clusters if c.control == topology.SSH and boxes & {h.box for h in c.hosts}]
        wanted = [n for n in beside if self._switch_says_cluster(n)]
        if wanted:
            return wanted[0] if len(wanted) == 1 else None
        holding = [n for n in beside if view_holds(self.hub.cluster_views.get(n))]
        return holding[0] if len(holding) == 1 else None

    def _switch_says_cluster(self, name: str) -> bool:
        """Does ssh server `name`'s switch file say mode cluster — its active switch, or a store kept to read it."""
        one = self._one(name)
        if one is None:
            return False
        switch = self.switches.get(name) or self._stores.get(name)
        if switch is None:
            switch = self._stores[name] = desired_store(one, catalog=self.catalog)
        return switch.load().mode == CLUSTER_MODE

    # ── the panel's words ───────────────────────────────────────────────────────────────────────

    def declared(self) -> list[dict]:
        """`/lb/status.declared`: every server the fleet declares (its name, control, boxes, TP, model), in the fleet's
        order — whether it is in the run (`active`; one that is not says why: `unlaunchable`), whether it holds its
        boxes, and which box blocks its Start and who holds that box."""
        out = []
        for c in self.cfg.clusters:
            fleet_cluster = self.cfg.fleet.servers.get(c.name) if self.cfg.fleet is not None else None
            found = self.blockers(c.name)
            # ITS MODEL'S CATALOG ROW, as the board names it (`model_row`): the ref it declares, the row's label (its
            # variant said) and served name — for every declared server, whatever its task, so a page never has only
            # a raw id to draw (`/lb/status.models` lists just the rows a Start may choose).
            model = fleet_cluster.model if fleet_cluster is not None else None
            row = None if model is None else model_row(model.spec, model.variant)
            # `tp`: the fleet's DERIVED tensor-parallel size (its serving cards) — None where no fleet file says it.
            out.append({"name": c.name, "control": c.control, "boxes": [h.box for h in c.hosts],
                        "tp": fleet_cluster.tp if fleet_cluster is not None else None,
                        "default": c.default,
                        "model": model.ref if model is not None else None, "model_row": row,
                        "active": c.name in self.hub.cluster_cfgs,
                        "blocked_by": [b for b in found if not b.get("alert")], "holding": self.holding(c.name),
                        "alerts": [b["reason"] for b in found if b.get("alert")],
                        "unlaunchable": c.unlaunchable})
        return out

    # ── who is in the run ───────────────────────────────────────────────────────────────────────

    def _declared(self, name: str):
        cluster = next((c for c in self.cfg.clusters if c.name == name), None)
        if cluster is None:
            raise RunRefused(404, "server_unknown",
                             f"no server {name!r}: the fleet declares {', '.join(c.name for c in self.cfg.clusters)}")
        return cluster

    def _server(self, name: str):
        """Declared server `name` as `blockers_for` takes it: its fleet Server — its ClusterConfig where a Config was
        built with no fleet file. RunRefused 404 for a name the fleet lacks."""
        declared = self._declared(name)
        if self.cfg.fleet is not None and name in self.cfg.fleet.servers:
            return self.cfg.fleet.servers[name]
        return declared

    @staticmethod
    def runs(cfg: Config, name: str) -> bool:
        """Is declared server `name` of `cfg` IN THE RUN: its launch is the fleet's to take (`ClusterConfig.runs`) and
        it is completely configured — the rule the hub's boot set follows (Hub.cluster_cfgs), asked again of a swapped
        fleet (`plan_swap`)."""
        declared = next(c for c in cfg.clusters if c.name == name)
        return declared.runs and cfg.for_cluster(name).cluster_configured

    def _add(self, name: str, one: Config) -> None:
        """Server `name` (its one-server Config `one`) into the run: its view and backend (the hub), its switch (an
        ssh server) and its loop. The one way a server joins after boot — `apply_swap`."""
        self.hub.add_cluster(one)
        switch = None
        if one.cluster_control == topology.SSH:
            switch = self.switches[name] = desired_store(one, catalog=self.catalog)
        loop = self._with_peers(name, build_cluster_loop(one, self.hub, self.leases, switch, catalog=self.catalog,
                                                         identity=self._identity()))
        if loop is not None:
            self.loops.loops[name] = loop

    def _drop(self, name: str) -> None:
        """Server `name` out of the run: its loop, its switch, its view and backend. The one way a server leaves —
        `apply_swap`, after `_may_go` checked that nothing it started may still run."""
        self.loops.loops.pop(name, None)
        self.switches.pop(name, None)
        self.hub.remove_cluster(name)

    # ── the live fleet swap ─────────────────────────────────────────────────────────────────────

    def _may_go(self, name: str, why: str) -> None:
        """May server `name` — removed from the fleet file, or its launch changed there (`why`) — be dropped or
        rebuilt now? Only while nothing it started may still run: in the run, its view `off`; in the run or not, its
        stored wish not up (`wants_up`, read through THIS run's — the old fleet's — config). RunRefused otherwise."""
        if name in self.hub.cluster_cfgs:
            state = self.hub.cluster_views.get(name, {}).get("state")
            if state != "off":
                raise RunRefused(409, "server_not_off", (
                    f"server {name!r} is {state or 'unknown'}: {why}, which is taken only while it is off — stop it "
                    f"first (POST /lb/servers/{name} {{\"enabled\": false}}), then reload the fleet file "
                    f"(POST /lb/fleet/reload)"))
        if self.wants_up(name):
            raise RunRefused(409, "server_wanted_up", (
                f"server {name!r}'s stored wish says up: {why}, and an engine it started may still run with nothing "
                f"watching it — stop it first (POST /lb/servers/{name} {{\"enabled\": false}}), then reload the "
                f"fleet file (POST /lb/fleet/reload)"))

    def plan_swap(self, new: Config) -> "Swap":
        """WHAT TAKING FLEET `new` (its root Config, `Config.with_fleet`) DOES TO THE RUN — or RunRefused, with
        nothing changed. By server name:

          removed   leaves the run (`_may_go`: off, not wanted up); a declared one not in the run is forgotten
          launch changed (`launch_changes`)  rebuilt — leaves and joins again over the new fleet — while off, and
                    REFUSED while not: a running engine is never re-described under itself
          routes changed, or nothing  kept as it runs, its one-server Config replaced in place
          added     joins — as every server of the new fleet not staying in the run does, when it RUNS there (`runs`:
                    its launch taken, completely configured) — what a fresh process over the same file would run; one
                    the new fleet cannot launch is declared, not run, never a refusal of the swap

        Joining starts nothing (its loop observes; only its stored wish starts it), so a join is never refused for a
        held box or a shared address. Called under the run's lock, and `apply_swap` under the same hold, so nothing is
        decided between the plan and its application."""
        from vllm_lb.fleet_store import held
        if not held(self._lock):
            raise AssertionError("plan_swap without ClusterRun.lock held by this thread (vllm_lb/cluster_run.py)")
        old_fleet, new_fleet = self.cfg.fleet, new.fleet
        if old_fleet is None or new_fleet is None:
            raise RunRefused(503, "no_fleet", "this gateway has no fleet file to swap (LB_FLEET names none)")
        active = set(self.hub.cluster_cfgs)
        leave: list[str] = []
        keep: list[str] = []
        forget: list[str] = []
        for c in self.cfg.clusters:
            name = c.name
            if name not in new_fleet.servers:
                self._may_go(name, "it is removed from the fleet file")
                forget.append(name)
                leave += [name] if name in active else []
                continue
            changed = launch_changes(old_fleet.servers[name], new_fleet.servers[name])
            if changed:
                self._may_go(name, f"its {', '.join(changed)} changed in the fleet file")
                forget.append(name)
                leave += [name] if name in active else []
            elif name in active:
                keep.append(name)
        join = [c.name for c in new.clusters if c.name not in keep and self.runs(new, c.name)]
        return Swap(new, tuple(leave), tuple(join), tuple(keep), tuple(forget))

    def apply_swap(self, swap: "Swap") -> None:
        """Take a planned swap (`plan_swap`, under the same hold of the run's lock): the leaving servers go, the run
        and the hub take the new fleet's Config, each kept server its new one-server Config (its loop too: only its
        routes differ), and the joining servers join."""
        from vllm_lb.fleet_store import held
        if not held(self._lock):
            raise AssertionError("apply_swap without ClusterRun.lock held by this thread (vllm_lb/cluster_run.py)")
        for name in swap.leave:
            self._drop(name)
        self.cfg = swap.cfg
        self.hub.set_config(swap.cfg)
        for name in swap.forget:
            self._stores.pop(name, None)
        for name in swap.keep:
            one = swap.cfg.for_cluster(name)
            self.hub.replace_cluster(one)
            loop = self.loops.loops.get(name)
            if loop is not None:
                loop.cfg = one
        for name in swap.join:
            self._add(name, swap.cfg.for_cluster(name))
        order = [c.name for c in swap.cfg.clusters]
        self.hub.order_clusters(order)
        loops = self.loops.loops
        kept = [(n, loops[n]) for n in order if n in loops] + [(n, v) for n, v in loops.items() if n not in order]
        loops.clear()
        loops.update(kept)
        log.info("[run] fleet swapped: left %s, joined %s, kept %s", list(swap.leave) or "none",
                 list(swap.join) or "none", list(swap.keep) or "none")
        self.publish_wanted()


@dataclass(frozen=True)
class Swap:
    """A planned live fleet swap (`ClusterRun.plan_swap`): the new root Config; the servers that leave the run, join
    it (a rebuilt server is in both, leaving first) and stay in it as they run; and the declared servers whose kept
    switch stores go with their old description."""

    cfg: Config
    leave: tuple[str, ...]
    join: tuple[str, ...]
    keep: tuple[str, ...]
    forget: tuple[str, ...]


#: The Server fields a running server may change under itself: its routes (its load balancer, and `default`, which
#: the load balancers derive) and what the board says of it — `label` (display only). Every other field says how it
#: is launched or reached.
IN_PLACE = ("load_balancer", "default", "label")


def launch_changes(old, new) -> list[str]:
    """The fields of fleet.Server that differ between `old` and `new` beyond `IN_PLACE` — [] when the server may be
    kept as it runs. A box's `storage` is left out of its boxes: it says where recipe models and images are provisioned
    (docs/design/box-groups.md), never anything a running engine was launched with."""
    def bare(s):
        return replace(s, boxes=tuple(replace(b, storage=None) for b in s.boxes))
    a, b = bare(old), bare(new)
    return [f.name for f in fields(a) if f.name not in IN_PLACE and getattr(a, f.name) != getattr(b, f.name)]


class _Guard:
    """`ClusterRun.start_guard`: holds the run's lock; `blockers` asked under it; the holds re-read on leaving."""

    def __init__(self, run: ClusterRun, name: str, launch: dict | None) -> None:
        self.run, self.name, self.launch = run, name, launch

    def __enter__(self) -> list[dict]:
        self.run.lock.acquire()
        try:
            # A box box setup has not passed blocks a START only — never a join or a live swap, which may add a box and
            # its server in one fleet file, before that box's first contact has run.
            return ([b for b in self.run.blockers(self.name, self.launch) if not b.get("alert")]
                    + self.run.unset_boxes(self.name))
        except BaseException:
            self.run.lock.release()
            raise

    def __exit__(self, *exc) -> None:
        try:
            self.run.publish_wanted()
        finally:
            self.run.lock.release()
