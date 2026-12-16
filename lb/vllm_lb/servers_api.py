"""SERVERS FROM RECIPES — the Fleet board's writes (operator, 2026-12-03).

  POST   /lb/servers {recipe, group, box?,   a recipe placed on a lane (or a box of it): 201 {server, target, boxes,
                    target?, load_balancer?} load_balancer, routed, alerts}
  POST   /lb/servers {recipe, placements:    several places in one step, all or nothing: 201 {servers: [each as
          [{group, box?, target?}…],         above]}; any refused → none written, 409 naming each refusal
          load_balancer?}
  DELETE /lb/servers/<n>                     Remove: 202 {server, removing_at, then} — a pending removal
  POST   /lb/servers/<n>/keep                Undo inside the window: 200 {server, removing_at: null}
  POST   /lb/servers/<n>/retry               a failed (or stalled) server asked up again: 202 {desired}
  POST   /lb/servers/<n>/label {label}       its board name, display only: 200 {server, label}
  POST   /lb/servers/<n>/move {group, box?}  a recipe server moved to another lane: 202 {server, moved_to, removing_at}
  POST   /lb/servers/<n>/version {model,     a recipe server's other weights: 200 {server, recipe, version}; `restart`:
                    restart?}                unloaded first, then loaded as that version: 202 {…, switching: true}

A DROP (`create`) is one step under the run's lock (ClusterRun.lock, then the fleet store's — the one lock order of every
fleet write): placed (placement.py: the target that fits the lane, the candidate priced by `ClusterRun.blockers_for`),
named (the recipe's `name`, `-2`, `-3` when taken), written to the fleet file as an ssh server with `recipe` and
`target` (fleet.py `_recipe`: the loader is the one validator), joined to the run by the live swap (proxy.py
`swap_fleet`: its view, backend, switch and loop, no restart), and switched up at the target's settings through the
switch's own path (proxy.py `_switch_body`: the box check, `record_boxes` before the wish, the switch's validator). A
refused switch takes the entry back out: nothing half-made stays in the file. Two drops at once: the second waits for
the lock and is refused naming the first, which holds its boxes from the moment its wish is written — across a restart
too (its wish is on disk).

ROUTING ON A DROP: the POST may NAME the load balancer (`load_balancer`: a name — one of the recipe's task, else 404 /
409 before anything is written — or null, the user's "nothing yet": left unrouted). Not named: exactly one load
balancer of the recipe's task → the drop also attaches it there (it joins that one's `loose` order, as an attach does);
none or several → it is left unrouted, and the answer says so (`NOT_ROUTED`). A drop never creates a load balancer: a
new one is made only by its own explicit POST /lb/load-balancers.

A TARGET MAY BE NAMED (`target`): the board's "across 2 boxes | 1 box each" choice; not named, the largest target that
fits the lane (placement.py).

"START 2" IS ONE STEP (operator, 2026-12-03: the board's "two boxes chosen = two servers"): `placements` lists the
places; every one is priced first, under the run's lock — each a placement of its own, named past the ones before it,
and refused when it shares a box with an earlier one — and only when NONE is refused are they written and switched up,
in order. A refused one refuses the POST with every refusal named (`refusals`: placement number, place, status, words);
nothing is written. A switch refused after the pricing (its validator) takes back every server this POST started: each
is stopped at once and given a pending removal due now (`taken_back`), so its entry leaves once it is off.

PROVISIONING (provision.py): a drop first ASKS its boxes what they hold of its image (inventory.Prober: one read-only
ssh each, recorded) — a box that does not answer refuses the drop 503 naming it, never read as "absent". Then a drop
whose checkpoint is in no box's store yet (`download`) or whose image is not in every box's docker yet (`build` on a
free head, `store` of the head's archive, `load` from it, `send` to each other box) is written at once and handed to a
provisioning JOB instead of being switched up — 201 with `provisioning` (the steps); the job runs them, saying each
phase on the board, and only then switches the server up (`switch_up`). Its Retry runs a failed job again; binning it (or an
all-or-nothing POST taking it back) cancels the job. A step the job will not run (`refused`: a write past the disk threshold, no images store on the head,
no pin) refuses the drop 409 naming it, and nothing is written.

STOP AND REMOVE ARE TWO ACTIONS (operator, 2026-12-03, the accepted board). Stop is the switch's off (POST
/lb/servers/<n> {enabled: false}): the server stops and its entry stays — the board draws it as a stopped pill — and its
next Start runs it again. Remove is DELETE, the same for every server the gateway starts, from a recipe or written by
hand; there is no "parked" state.

REMOVE (`remove`): a pending removal is written beside its switch (servers/<n>/removing.json)
with a deadline `UNDO_S` from now — every client reads it (GET /lb/board `removing_at`), and a closed tab still removes
it: the deadline is kept by the gateway's own tick (`tick`, called after every cluster tick). Keep before the deadline
cancels it. At the deadline it is STOPPED (its switch off — the switch's path); once its view is off and its wish says
so, its entry leaves the fleet file (and every load balancer's order) and its state directory is ARCHIVED in the same
step (lb/state/servers/<n>/ → lb/state/removed/<n>.<UTC>Z/), so a new server of that name starts clean. A server the
broker starts (control broker) or one this gateway only watches (control none) cannot be stopped or removed from here:
409, saying which.

A START DISARMS A PENDING REMOVAL (`disarm`, from the switch's own Start path; review r22): only the Remove flow
deletes. A Start inside the Undo window is that Remove's Keep; past the deadline (stopped, not yet off) it drops the
pending removal too — otherwise the server would run again with its removal still armed, and the next ordinary Stop,
any time later, would take its entry out.

MOVING: a recipe server dropped on another lane is placed there afresh (same recipe), written and started with
the settings its switch holds now, behind the load balancer it is behind now, and the old one gets a pending removal
that names the new one (`moved_to`): Keep on the old one is the Undo — it cancels the removal and removes the new one
at once.

SWITCHING VERSION (`version`; recipes.py VERSIONS): a STOPPED one-box recipe server takes another version of its recipe
(the original, an uncensored edit) in place — its name, box, port and load balancer stay, and so do the settings its
last Start ran at: every version launches alike. Nothing is stopped or started by it (the Start is the operator's), and
a version whose files are not on the box is refused naming what is missing: "+ Run recipe" fetches them.

WITH `restart` (operator, 2026-12-16: "change should unload other type model and load new one, not load on top of running
current model") the RUNNING server is unloaded, takes the version once it is off, and is started at the same settings:
one server, its model file swapped. What could refuse its start as that version (proxy.py `relaunch_refusal`: the Start's
own checks) is asked before anything is unloaded, and it keeps its box until it is back (cluster_run.py `holding`). The switch is a
file beside the server's wish (servers/<n>/switching.json) carried on by the gateway's tick, so a closed tab or a gateway
restart never leaves it half done; the requests in flight finish first (the switch's own Stop). A start refused after the
unload is shown on the server with its reason; the operator's own Start or Stop ends a switch under way.
"""
from __future__ import annotations

import json
import logging
import os
import time

from vllm_lb import inventory as inv
from vllm_lb import inform, placement, topology, version_switch
from vllm_lb.causes import Why, joined, kind_of
from vllm_lb.fleet_store import FleetRefused
from vllm_lb.version_switch import START, UNLOAD

log = logging.getLogger("vllm_lb.servers_api")

#: The pending removal written beside a server's switch.
REMOVING_FILE = "removing.json"
#: The refusals of a start whose box may have room in a moment: the memory its engine just freed is not reported yet.
NO_ROOM_YET = ("box_memory_short", "server_blocked")
#: How long such a start is asked again after the unload (several hardware reports of the box), in seconds.
START_WITHIN_S = 120.0
#: How long one the operator starts `anyway` waits for that report first: the room may be there after all.
ANYWAY_AFTER_S = 30.0
#: Where a removed server's state directory goes, beside lb/state/servers/.
REMOVED_DIR = "removed"
#: What a Remove does at its deadline (`then`, said on the pending removal and its 202).
REMOVE = "remove"
#: A drop that names no load balancer: routed by the rule (exactly one of its task), never by a name.
BY_RULE = object()
#: What a drop left behind no load balancer answers (the board's words: it is picked in the server's details).
NOT_ROUTED = "not routed — pick a load balancer in its details"


class _Kept:
    """A handler stand-in that keeps what a proxy method answers instead of sending it (`_switch_body`), so a drop can
    answer once, in its own shape. With no request behind it (`h` None: the gateway's own tick acting on a deadline),
    it says so where the switch's log line names its caller."""

    def __init__(self, h) -> None:
        self._h, self.status, self.body = h, None, None
        if h is None:
            self.client_address = ("the gateway's removal deadline", 0)
            self.headers = {}

    def send_json(self, status: int, obj: dict) -> None:
        self.status, self.body = status, obj

    def __getattr__(self, name):
        return getattr(self._h, name)


def _model_ref(recipe, target) -> str:
    """The model a one-box launch of `recipe` on `target` names: the recipe's, at the target's variant."""
    return recipe.model + (f"@{target.variant}" if target.variant else "")


def _refuse(h, status: int, kind: str, message: str) -> None:
    return h.send_json(status, {"error": {"type": kind, "message": message}})


def _phases(name: str, steps: list[dict]) -> str:
    """What a drop still needs that no job runs, in words: each step's refusal (or why it is not known)."""
    words = [s.get("refused") or f"{s.get('what')} {s['phase']} on {s['box']}: {s.get('why')}" for s in steps]
    return f"{name} needs {'; '.join(words)} first — nothing was written or started"


class ServersApi:
    """The board's server writes (see the module) over one gateway (`proxy`: its run, fleet store, routes, catalog)."""

    #: The Undo window of a bin, seconds.
    UNDO_S = 10.0

    def __init__(self, proxy, clock=time.time, pins_dir=None) -> None:
        from vllm_lb import recipes
        from vllm_lb.provision import Provisioner
        self.proxy, self.clock = proxy, clock
        #: The image pins `recipes.unlit` judges a target by (deploy/images in the gateway image).
        self.pins_dir = recipes.PINS_DIR if pins_dir is None else pins_dir
        #: Every dropped server's provisioning job (provision.py).
        self.provisioner = Provisioner(self)
        #: What a drop asks its boxes about its image first (inventory.Prober, over the provisioner's ssh).
        self._prober = None

    @property
    def prober(self):
        if self._prober is None:
            self._prober = inv.Prober(self.provisioner.remote, clock=lambda: self.clock())
        return self._prober

    @prober.setter
    def prober(self, value) -> None:
        self._prober = value

    # ── reading the body ───────────────────────────────────────────────────────────────────────

    def _body(self, h, shape: str, required: tuple[str, ...], optional: tuple[str, ...] = (),
              nullable: tuple[str, ...] = (), lists: tuple[str, ...] = (), flags: tuple[str, ...] = ()) -> dict | None:
        """The POST's JSON object with exactly these keys — or None once refused (415 not JSON, 400 a key missing,
        unknown or not a string; a `nullable` key may also be null, a `lists` key is a list instead, a `flags` key a
        JSON boolean)."""
        from vllm_lb.proxy import _as_json, _is_json_type
        raw, ctype = h.read_body(), h.headers.get("Content-Type")
        if not _is_json_type(ctype):
            _refuse(h, 415, "unsupported_media_type", f"{shape} is a POST with `Content-Type: application/json`; any "
                                                      f"other type is one a cross-site page could send")
            return None
        body = _as_json(raw or b"{}", ctype)
        if body is None:
            _refuse(h, 400, "invalid_request", f"{shape}: a JSON object is required")
            return None
        unknown = sorted(set(body) - set(required) - set(optional) - set(flags))
        bad_flags = [k for k in flags if k in body and not isinstance(body[k], bool)]
        if bad_flags:
            _refuse(h, 400, "invalid_request", f"{shape}: {', '.join(f'`{k}` must be true or false' for k in bad_flags)}")
            return None
        missing = [k for k in required if k not in body]
        wrong = [k for k in (*required, *optional) if k in body
                 and not (isinstance(body[k], list) if k in lists else isinstance(body[k], str))
                 and not (k in nullable and body[k] is None)]
        if unknown and not required and not optional:
            _refuse(h, 400, "invalid_request", f"{shape} takes no keys (an empty JSON object, or no body); unknown: "
                                               f"{', '.join(unknown)}")
            return None
        if unknown or missing or wrong:
            _refuse(h, 400, "invalid_request", f"{shape} takes {', '.join(required)}"
                    + (f" and optionally {', '.join(optional)}" if optional else "") + " (each a string"
                    + (f"; {', '.join(nullable)} may be null" if nullable else "")
                    + (f"; {', '.join(lists)} a list" if lists else "") + ")"
                    + (f"; unknown: {', '.join(unknown)}" if unknown else "")
                    + (f"; missing: {', '.join(missing)}" if missing else "")
                    + (f"; not of its type: {', '.join(wrong)}" if wrong else ""))
            return None
        return body

    # ── where things are ───────────────────────────────────────────────────────────────────────

    @property
    def run(self):
        return self.proxy.run

    def _state_dir(self, name: str) -> str:
        """Server `name`'s state directory (lb/state/servers/<n>/), where its switch lives."""
        return os.path.dirname(self.run.cfg.for_cluster(name).cluster_state_path)

    def _servers_dir(self) -> str:
        from vllm_lb.cluster_run import _servers_dir
        return _servers_dir(self.run.cfg)

    def _pending_path(self, name: str) -> str:
        return os.path.join(self._state_dir(name), REMOVING_FILE)

    def pending(self, name: str) -> dict | None:
        """Server `name`'s pending removal, or None. One that cannot be read is said as `error`, never dropped."""
        if self.run is None or name not in {c.name for c in self.run.cfg.clusters}:
            return None
        try:
            with open(self._pending_path(name), encoding="utf-8") as f:
                raw = json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            return {"server": name, "then": REMOVE, "removing_at": 0.0, "stopped": False,
                    "error": f"{self._pending_path(name)} cannot be read ({exc})"}
        return raw if isinstance(raw, dict) else None

    def removing_at(self, name: str) -> float | None:
        p = self.pending(name)
        return p.get("removing_at") if p is not None else None

    def _write_pending(self, name: str, pending: dict) -> None:
        from vllm_lb.atomic import write_json
        write_json(self._pending_path(name), pending)

    def _drop_pending(self, name: str) -> None:
        try:
            os.unlink(self._pending_path(name))
        except FileNotFoundError:
            pass

    def can_stop(self, name: str) -> str:
        """Why server `name` cannot be stopped from here ("" when it can): the broker starts it, or this gateway only
        watches it (`_not_driven`)."""
        return self._not_driven(name, "stop")

    def can_remove(self, name: str) -> str:
        """Why server `name` cannot be removed from here ("" when it can) — the same servers as `can_stop`, said for a
        Remove (the board shows each beside its button)."""
        return self._not_driven(name, "remove")

    def _not_driven(self, name: str, action: str) -> str:
        if self.run is None or self.run.cfg.fleet is None:
            return ""
        if name in {b.name for b in self.run.cfg.fleet.backends.values()}:
            return f"{name} was started by the broker — this gateway only routes it, and cannot {action} it"
        server = self.run.cfg.fleet.servers.get(name)
        if server is not None and server.control == topology.NONE:
            return (f"{name} is started by its own deployment — this gateway only watches it, and cannot {action} "
                    f"it")
        return ""

    # ── POST /lb/servers ───────────────────────────────────────────────────────────────────────

    def create(self, h) -> None:
        """POST /lb/servers {recipe, group, box?, target?, load_balancer?} — or {recipe, placements, load_balancer?}
        (see the module)."""
        if h.command != "POST":
            h.read_body()
            return _refuse(h, 405, "method_not_allowed", f"{h.command} /lb/servers is not a route: a server is "
                                                         f"started from a recipe by POST /lb/servers; the servers are "
                                                         f"read at GET /lb/board")
        body = self._body(h, "a drop (POST /lb/servers)", ("recipe",), ("group", "box", "target", "load_balancer",
                                                                         "placements"),
                          nullable=("load_balancer",), lists=("placements",), flags=(inform.ANYWAY, inform.WAIT))
        if body is None:
            return None
        places = self._places(h, body)
        if places is None:
            return None
        if self.proxy.fleet_store is None or self.run is None:
            return _refuse(h, 503, "no_fleet_file", "this gateway has no fleet file it writes (LB_FLEET names none, "
                                                    "or it keeps no run)")
        # THE LOOK FIRST, before the run's lock (one ssh per box): what the boxes hold of the image now.
        why = joined([self.look(body["recipe"], q["group"], q.get("box"), q.get("target")) for q in places])
        if why:
            return h.send_json(503, {"error": {"type": "box_unreachable", "kind": kind_of(why),
                                               "box": getattr(why, "box", None), "message": why}})
        if body.get(inform.ANYWAY) and body.get(inform.WAIT):
            return _refuse(h, 400, "invalid_request", f"`{inform.ANYWAY}` starts it now, `{inform.WAIT}` once the box is "
                                                      f"free: not both")
        with self.run.lock:
            status, answer = self._start_asked(h, body, places)
            if body.get(inform.WAIT) and status == 409 and answer.get("error", {}).get("overridable"):
                status, answer = self._queue(body, places, answer["error"])
        return h.send_json(status, answer)

    def _start_asked(self, h, body: dict, places: list[dict]) -> tuple[int, dict]:
        """A drop's places started (see the module) — under the run's lock; `h` None for the tick's own start of a
        waiting one."""
        if "placements" in body:
            return self._start_many(h, body["recipe"], places, body.get("load_balancer", BY_RULE),
                                    anyway=body.get(inform.ANYWAY, False))
        return self._start_from_recipe(h, body["recipe"], places[0]["group"], places[0].get("box"),
                                       load_balancer=body.get("load_balancer", BY_RULE),
                                       target=places[0].get("target"), anyway=body.get(inform.ANYWAY, False))

    # ── waiting starts (inform.WAIT) ──────────────────────────────────────────────────────────────

    def _waiting_dir(self) -> str:
        return os.path.join(os.path.dirname(self._servers_dir()), "waiting_starts")

    def _queue(self, body: dict, places: list[dict], error: dict) -> tuple[int, dict]:
        """A Start a guard warns about, queued until its place is free (202): the request as asked (without `wait`),
        and the warning it waits on."""
        from vllm_lb.atomic import write_json
        os.makedirs(self._waiting_dir(), exist_ok=True)
        wid = f"{int(self.clock() * 1000)}-{body['recipe']}"
        asked = {k: v for k, v in body.items() if k != inform.WAIT}
        item = {"id": wid, "recipe": body["recipe"], "body": asked, "places": places, "asked_at": self.clock(),
                "waits_on": error.get("warnings") or [error.get("message", "")], "error": ""}
        write_json(os.path.join(self._waiting_dir(), wid + ".json"), item)
        log.info("[servers] start of %s queued until its place is free: %s", body["recipe"], "; ".join(item["waits_on"]))
        self.proxy.hub.notify_change()
        return 202, {"waiting": item}

    def waiting(self) -> list[dict]:
        """Every queued Start, oldest first — the board's `waiting` (one that cannot be read is said as `error`)."""
        out = []
        d = self._waiting_dir() if self.run is not None else None
        if d is None or not os.path.isdir(d):
            return out
        for f in sorted(os.listdir(d)):
            if not f.endswith(".json"):
                continue
            try:
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    out.append(json.load(fh))
            except (OSError, ValueError) as exc:
                out.append({"id": f[:-5], "recipe": None, "error": f"{f} cannot be read ({exc})", "waits_on": []})
        return out

    def cancel_waiting(self, h, wid: str) -> None:
        """DELETE /lb/waiting-starts/<id>: a queued Start dropped — 404 when there is none."""
        h.read_body()
        if h.command != "DELETE":
            return _refuse(h, 405, "method_not_allowed", f"{h.command} /lb/waiting-starts/{wid}: only DELETE drops a "
                                                         f"queued start")
        path = os.path.join(self._waiting_dir(), os.path.basename(wid) + ".json")
        try:
            os.unlink(path)
        except FileNotFoundError:
            return _refuse(h, 404, "not_found", f"no queued start {wid!r}")
        log.info("[servers] queued start %s dropped", wid)
        self.proxy.hub.notify_change()
        return h.send_json(200, {"dropped": wid})

    def _start_waiting(self) -> None:
        """The tick's turn for every queued Start: tried as asked; started → dropped from the queue; a guard still
        warning → kept, its warning refreshed; any other refusal → kept with its `error`, never retried blindly."""
        from vllm_lb.atomic import write_json
        for item in self.waiting():
            if item.get("recipe") is None or item.get("error"):
                continue
            path = os.path.join(self._waiting_dir(), item["id"] + ".json")
            with self.run.lock:
                status, answer = self._start_asked(None, item["body"], item["places"])
            err = answer.get("error", {}) if isinstance(answer, dict) else {}
            if status in (200, 201, 202) and not err:
                os.unlink(path)
                log.info("[servers] queued start %s started: its place is free", item["id"])
            elif err.get("overridable"):
                waits = err.get("warnings") or [err.get("message", "")]
                if waits != item.get("waits_on"):
                    write_json(path, {**item, "waits_on": waits})
                continue
            else:
                write_json(path, {**item, "error": err.get("message") or f"HTTP {status}"})
                log.error("[servers] queued start %s refused: %s", item["id"], err.get("message"))
            self.proxy.hub.notify_change()

    #: The keys of one place in `placements`.
    PLACE_KEYS = ("group", "box", "target")
    #: A place's own yes: `share: true` — it may share its box with the broker's classic lane, written reserve: false
    #: (placement.place `share`). Only in `placements`, only JSON true.
    SHARE = "share"

    def _places(self, h, body: dict) -> list[dict] | None:
        """The places a POST asks for — `placements`, else its own group / box / target as one — or None once refused
        (400: both forms, neither, an empty list or not a list, more places than the fleet has boxes, a place not an
        object of PLACE_KEYS strings with a group)."""
        shape = ("a drop (POST /lb/servers) takes a group (with box?, target?) or placements: a list of "
                 "{group, box?, target?, share?: true}")
        if "placements" not in body:
            if "group" not in body:
                _refuse(h, 400, "invalid_request", f"{shape}; missing: group")
                return None
            return [{k: body[k] for k in self.PLACE_KEYS if k in body}]
        given = [k for k in self.PLACE_KEYS if k in body]
        if given:
            _refuse(h, 400, "invalid_request", f"{shape} — not both: {', '.join(given)} beside placements")
            return None
        raw = body["placements"]
        if not isinstance(raw, list):
            _refuse(h, 400, "invalid_request", f"{shape}; placements is not a list")
            return None
        # Each place costs an ssh look per box (`look`, before the lock): more places than the fleet has boxes cannot
        # all land, and would be that many sshes on one request — refused before any box is asked.
        fleet = self.run.cfg.fleet if self.run is not None else None
        if fleet is not None and len(raw) > len(fleet.boxes):
            _refuse(h, 400, "invalid_request", f"{len(raw)} placements in one drop, and the fleet has {len(fleet.boxes)} "
                                               f"boxes: at most one place per box")
            return None
        bad = [i + 1 for i, p in enumerate(raw)
               if not isinstance(p, dict) or "group" not in p or set(p) - set(self.PLACE_KEYS) - {self.SHARE}
               or not all(isinstance(v, str) for k, v in p.items() if k != self.SHARE)
               or (self.SHARE in p and p[self.SHARE] is not True)]
        if not raw or bad:
            _refuse(h, 400, "invalid_request", f"{shape}; " + (f"not such a place: {', '.join(map(str, bad))}" if bad
                                                              else "the list is empty"))
            return None
        return [dict(p) for p in raw]

    def look(self, recipe_id: str, group: str, box: str | None, target: str | None = None) -> str:
        """Ask the boxes a drop of `recipe_id` on `group` (at `target`, when named) lands on what they hold of its
        image (`look_at`) — "" when every box answered or there is nothing to ask (no placement, no target: the drop's
        own path refuses it)."""
        from vllm_lb import recipes
        recipe = recipes.library().get(recipe_id) if isinstance(recipe_id, str) else None
        if recipe is None or not recipe.startable:
            return ""
        try:
            p = placement.place(self.run, recipe_id, group, box, catalog=self.proxy.catalog,
                                inventory=inv.inventory_of(self.run.cfg), pins_dir=self.pins_dir, target=target,
                                seen=self.provisioner.seen, share=True)   # what the boxes HOLD: sharing changes none
        except placement.PlacementRefused:
            return ""
        if not p.lit or p.target is None:
            return ""
        return self.look_at(recipe, recipe.targets[p.target], p.boxes)

    def look_at(self, recipe, target, boxes) -> str:
        """Ask each of `boxes` what it holds of `recipe`'s image at `target` — its archive at the standard path in its
        images store, its docker's id of the tag, its disks — and record it (inventory.Inventory). "" when every box
        answered, else why not, naming each box that did not. provision.py's `ImageStep` asks the same way. A store
        model's checkpoints are asked of the HEAD's models store too (inventory.probe_models: at the standard path,
        stamped, unstamped or another's), so the plan says "verify" for a copy already there (Phase A F2)."""
        record = inv.inventory_of(self.run.cfg)
        unanswered = []
        models = self._model_items(recipe, target)
        if models and boxes:
            report = inv.probe_models(self.provisioner.remote, self.run.cfg.fleet, boxes[0], models,
                                      clock=lambda: self.clock())
            record.record(report)
            if report.why:
                unanswered.append((boxes[0], report.why))
        try:
            tag, item, _ = placement.image_of(recipe, target, self.pins_dir)
        except ValueError:
            tag, item = None, None                  # no image for it: the placement refuses it, naming why
        for b in (boxes if tag is not None else ()):
            report = self.prober.probe(self.run.cfg.fleet, b, [item] if item else [], docker_tags=[tag])
            record.record(report)
            if report.why:
                unanswered.append((b, report.why))
        # THE FLEET'S OTHER BOXES OF THIS CARD TYPE, asked too (placement.source_boxes): one holding the image is where
        # it is sent from, never built. One that does not answer is no source — it refuses nothing here.
        for b in (placement.source_boxes(self.run.cfg.fleet, target, boxes) if tag is not None else ()):
            record.record(self.prober.probe(self.run.cfg.fleet, b, [item] if item else [], docker_tags=[tag]))
        # a causes.Why of kind unreachable, about the first box that did not answer (the board names it in one line)
        return (Why("; ".join(w for _, w in unanswered) + " — what it holds is not known, so nothing was written or "
                    "started", "unreachable", unanswered[0][0]) if unanswered else "")

    def _model_items(self, recipe, target) -> list:
        """The checkpoints `target` needs, as its head's models store holds them: a store model's (provision.items, at
        their standard paths); a one-box node of a hand-staged model's folders (provision.staged) — [] for a pair of a
        hand-staged model (its ranks search the models roots) or a role that has no source (the placement refuses it)."""
        from vllm_lb.catalog import library_sources
        from vllm_lb.provision import StepFailed, items
        from vllm_lb.provision import staged
        spec = self.proxy.catalog.get(recipe.model) if self.proxy.catalog is not None else None
        if spec is not None and not spec.in_store:
            # a ONE-BOX node of a hand-staged model: the folders it mounts from its box's store (placement.staged_steps)
            return [inv.staged_item(rel) for _, rel, _ in staged(recipe, target, spec)]
        if spec is None:
            return []
        try:
            return [inv.model_item(i.source) for i in items(recipe, target, library_sources()[recipe.model])]
        except (StepFailed, KeyError):
            return []

    def _start_from_recipe(self, h, recipe_id: str, group: str, box: str | None, settings: dict | None = None,
                           label: str | None = None, load_balancer=BY_RULE, target: str | None = None
                           , anyway: bool = False) -> tuple[int, dict]:
        """Place, write, join and switch up one recipe server (see the module) — (status, body). Under the run's
        lock. `settings`: the switch selection to start with (a move carries its server's), else the target's.
        `load_balancer`: the one to attach it to, None for none, BY_RULE for the one of its task when only one is.
        `target`: the target to place, None for the largest that fits."""
        plan = self._plan(recipe_id, {"group": group, "box": box, "target": target}, anyway=anyway)
        if not isinstance(plan, dict):
            return plan
        route = self._route(plan["recipe"], load_balancer)
        if not isinstance(route, (str, type(None))):
            return route
        with self.proxy._window_lock:
            refused, settings, _ = self._window_settings([plan], route, settings)
            if refused is not None:
                return refused
            # its start is on its way up from here: its job file (provisioning) or its switch's stored wish holds the
            # window for the next start (Proxy._pending_by_model)
            out = self._launch(h, plan, route, settings[0], label)
            if out[0] == 201:
                self.proxy._reconcile()         # a drop onto a model with nothing live records its window now
            return out

    def _window_settings(self, plans: list[dict], route: str | None, settings: dict | None
                         ) -> tuple[tuple[int, dict] | None, list[dict | None], int | None]:
        """THE WINDOW A DROP RUNS AT (lb_window.py), asked under the proxy's `_window_lock` BEFORE anything is written —
        (refusal or None, each plan's switch settings, the window). The load balancer it joins (`route`) holds one: the
        established window of its live servers (or a start still booting); else the first place's own (its recipe
        target's — or the `settings` a move carries). Each place is asked whether it can hold it (the model's max, the
        recipe's tested max, the engine's fit) and starts AT it — the drop is the operator's scale onto that load
        balancer, so the window is stated in its switch settings, never put in later. Refused 409: a place that cannot
        hold it (`context_window_unfit`, naming server, box, window, who established it, what fits), a move whose own
        settings name another (`context_window_fixed`), nothing established while a live server's window cannot be
        known (`context_window_unknown`)."""
        from vllm_lb import lb_window
        a = (self.proxy._assess_lb(route, plans[0]["recipe"].model) if route
             else lb_window.Assessment(None))
        if not a.holds:
            return None, [settings] * len(plans), None
        first = plans[0]
        own = (settings or {}).get("max_model_len")
        refused = lb_window.start_refusal(first["name"], route, a, own, "the settings this move carries")
        if refused is not None:
            return (409, {"error": {"type": refused[0], "message": refused[1], "server": first["name"],
                                    "load_balancer": route,
                                    **({"context_length": a.window.tokens, "established_by": a.window.server}
                                       if a.window else {"unknown": [list(u) for u in a.unknown]})}}), [], None
        tokens = a.window.tokens if a.window is not None else (
            own or lb_window.recipe_ceiling(first["recipe"].model, first["target"].key))
        if tokens is None:
            return None, [settings] * len(plans), None
        fleet = self.run.cfg.fleet
        for plan in plans:
            try:
                server = placement.candidate(fleet, plan["name"], plan["recipe"], plan["target"], plan["boxes"],
                                             fleet.box_groups[plan["p"].group], load_balancer=route,
                                             catalog=self.proxy.catalog)
            except ValueError as exc:
                return (409, {"error": {"type": "placement_refused", "message": str(exc)}}), [], None
            why = lb_window.recipe_problem(server, route, tokens)
            if why:
                by = a.window.server if a.window is not None else plans[0]["name"]
                return (409, {"error": {"type": lb_window.UNFIT, "message": why, "server": plan["name"],
                                        "box": "+".join(plan["boxes"]), "load_balancer": route,
                                        "context_length": tokens, "established_by": by,
                                        "placement": plan.get("index")}}), [], None
        return None, [{**(settings or {}), "max_model_len": tokens} for _ in plans], tokens

    def _start_many(self, h, recipe_id: str, places: list[dict], load_balancer, *, anyway: bool = False
                    ) -> tuple[int, dict]:
        """"Start 2" (see the module): every place priced first, then all launched — or none, every refusal named."""
        plans, refusals = [], []
        for i, place in enumerate(places, 1):
            plan = self._plan(recipe_id, place, taken=[q["name"] for q in plans], anyway=anyway)
            if isinstance(plan, dict):
                shared = next((q for q in plans if set(q["boxes"]) & set(plan["boxes"])), None)
                if shared is not None:
                    both = ", ".join(b for b in plan["boxes"] if b in shared["boxes"])
                    plan = (409, {"error": {"type": "server_blocked", "message": (
                        f"box {both} is taken by placement {shared['index']} ({shared['name']}) of this start")}})
            if isinstance(plan, dict):
                plans.append({**plan, "index": i})
            else:
                status, body = plan
                refusals.append({"placement": i, "group": place["group"], "box": place.get("box"),
                                 "status": status, "type": body["error"]["type"],
                                 "kind": body["error"].get("kind"), "cause_box": body["error"].get("box"),
                                 "message": body["error"]["message"],
                                 "overridable": body["error"].get("overridable", False),
                                 "warnings": body["error"].get("warnings", [])})
        route = self._route(plans[0]["recipe"], load_balancer) if plans else None
        if not isinstance(route, (str, type(None))):
            return route
        if refusals:
            statuses = {r["status"] for r in refusals}
            soft = all(r["overridable"] for r in refusals)
            return (statuses.pop() if len(statuses) == 1 else 409), {"error": {
                "type": "placements_refused", "refusals": refusals,
                **({"overridable": True, "warnings": [w for r in refusals for w in r["warnings"]]} if soft else {}),
                # the first refusal's cause, for the board's one line (each refusal keeps its own)
                "kind": refusals[0]["kind"], "box": refusals[0]["cause_box"],
                "message": "nothing started: " + "; ".join(f"placement {r['placement']} ({r['group']}"
                                                           + (f"/{r['box']}" if r["box"] else "") + f"): {r['message']}"
                                                           for r in refusals)}}
        with self.proxy._window_lock:
            # EVERY PLACE HOLDS THE LOAD BALANCER'S WINDOW, or none is started (all or nothing, as the pricing)
            refused, each, _ = self._window_settings(plans, route, None)
            if refused is not None:
                return refused
            out = self._launch_all(h, plans, route, each)
            if out[0] == 201:
                self.proxy._reconcile()
            return out

    def _launch_all(self, h, plans: list[dict], route, each: list) -> tuple[int, dict]:
        """Start 2's launches, all or nothing (see `_start_many`)."""
        started = []
        for plan, settings in zip(plans, each):
            status, answer = self._launch(h, plan, route, settings, None)
            if status != 201:
                for name in started:            # ALL OR NOTHING: what this POST started is taken back
                    self._take_back(name)
                return status, {"error": {**answer.get("error", {}), "taken_back": started, "message": (
                    f"nothing kept: placement {plan['index']} ({plan['name']}) was refused at its switch — "
                    f"{answer.get('error', {}).get('message', answer)}"
                    + (f"; {', '.join(started)} stopped and removed once off" if started else ""))}}
            started.append(answer["server"])
            plan["answer"] = answer
        return 201, {"servers": [p["answer"] for p in plans],
                     **({"warnings": [w for p in plans for w in p["warnings"]]} if any(p["warnings"] for p in plans)
                        else {})}

    def _take_back(self, name: str) -> None:
        """A server this POST started, taken back: its switch off now, and a pending removal due now — the tick removes
        its entry and archives its state once its view is off (`_carry_on`), as any Remove: a rank its wish may have
        launched is never left running with no entry watching it."""
        self.provisioner.cancel(name)
        try:
            self._stop(name)
        except OSError as exc:
            log.error("[servers] %s: started by a refused all-or-nothing POST and its stop was refused: %s", name, exc)
        now = self.clock()
        self._write_pending(name, {"server": name, "then": REMOVE, "removing_at": now, "asked_at": now,
                                   "stopped": True, "error": "", "taken_back": True})

    def _plan(self, recipe_id: str, place: dict, taken=(), *, anyway: bool = False) -> dict | tuple[int, dict]:
        """One place priced (see the module): {name, recipe, target, boxes, p, anyway, warnings} — or (status, body)
        refusing it. `taken`: names of servers this POST already plans. `anyway`: the operator's own "start it anyway"
        (inform.py): a box another server holds, or a pool past its sum, is then a warning carried with the plan."""
        from vllm_lb import recipes
        fleet = self.run.cfg.fleet
        taken_dirs = (os.listdir(self._servers_dir()) if os.path.isdir(self._servers_dir()) else []) + list(taken)
        lib = recipes.library()
        recipe = lib.get(recipe_id)
        # NAMED BY ITS RECIPE, never by a version: a server keeps its name across every version it is switched to
        stem = lib[recipe.base].name if recipe is not None and recipe.base in lib else (recipe.name if recipe else str(recipe_id))
        name = placement.free_name(fleet, stem, taken_dirs)
        try:
            p = placement.place(self.run, recipe_id, place["group"], place.get("box"), catalog=self.proxy.catalog,
                                inventory=inv.inventory_of(self.run.cfg), pins_dir=self.pins_dir, name=name,
                                target=place.get("target"), seen=self.provisioner.seen,
                                share=place.get(self.SHARE) is True)
        except placement.PlacementRefused as exc:
            return exc.status, {"error": {"type": exc.kind, "message": str(exc)}}
        # ANOTHER VERSION OF A RECIPE ON ITS BOX IS THAT SERVER'S (operator, 2026-12-16: "settings should be unified, we
        # just swap model file"): switched in place (POST …/version), never a second server beside it with its own
        # settings. A second server of the SAME version is a replica, as before.
        if recipe is not None and len(p.boxes) == 1:
            from vllm_lb.load_balancers import model_key
            there = [n for n, s in fleet.servers.items() if n not in taken and s.recipe and len(s.boxes) == 1
                     and s.boxes[0].name == p.boxes[0] and s.recipe != recipe.model
                     and model_key(s.recipe) == model_key(recipe.model)
                     and self.pending(n) is None]
            if there:
                return 409, {"error": {"type": "recipe_on_box", "server": there[0], "box": p.boxes[0], "message": (
                    f"{there[0]} runs {lib[recipe.base].name if recipe.base in lib else recipe.model} on {p.boxes[0]}"
                    f" already: switch its version (POST /lb/servers/{there[0]}/version) — a version is the same server, its model file swapped")}}
        # each refusal states its machine `kind` (causes.py) and the `box` it is about, beside its sentence: the board
        # labels the cause in one line and links a box's missing folders to where they are set — never parsing words
        box = p.blockers[0]["box"] if p.blockers else p.boxes[0] if p.boxes else None
        if not p.lit:
            return 409, {"error": {"type": "recipe_unplaceable", "kind": p.kind, "box": box, "message": (
                f"{recipe_id} cannot be started on {p.group}: {p.reason}")}}
        warnings: list[str] = []
        if p.reason and not p.overridable and not p.blockers:
            return 409, {"error": {"type": "box_busy" if p.kind == "box_busy" else (p.kind or "server_blocked"),
                                   "kind": p.kind, "box": box, "message": p.reason}}
        if p.blockers:
            # the board's one sentence (who holds the box), and each blocker's full sentence beside it — a box shared
            # past its memory names the GiB it would need against its box's pool (fleet.share_problem). INFORM, NEVER
            # REFUSE (inform.py): blockers other servers cause are overridable; a box not set up is not.
            soft, hard = inform.by_server(p.blockers)
            reasons = [b["reason"] for b in p.blockers]
            if hard:
                return 409, {"error": {"type": "server_blocked", "kind": p.kind, "box": box,
                                       "message": f"{name} cannot start: {p.reason}", "blockers": reasons}}
            if not anyway:
                return inform.overridable(409, "server_blocked", f"{name} cannot start: {p.reason}", reasons,
                                          kind=p.kind, box=box, blockers=reasons)
            warnings += reasons
        elif p.reason:
            # a build or a fetch beside a running server (placement: the head held) — the operator's to override
            # (p.overridable: anything else returned above)
            if not anyway:
                return inform.overridable(409, "box_busy", p.reason, [p.reason], kind=p.kind, box=box)
            warnings.append(p.reason)
        later = [s for s in p.provision if s.get("refused") or s["phase"] not in placement.RUNNABLE]
        if later:
            first = later[0]
            kind = first.get("refused_kind") or ("unreachable" if first["phase"] == placement.INVENTORY else None)
            return 409, {"error": {"type": "needs_provisioning", "kind": kind, "box": first["box"],
                                   "message": _phases(name, later), "provision": [dict(s) for s in later]}}
        if warnings:
            log.warning("[servers] %s placed anyway (the operator's choice): %s", name, "; ".join(warnings))
        return {"name": name, "recipe": recipe, "target": recipe.targets[p.target], "boxes": list(p.boxes), "p": p,
                "anyway": anyway, "warnings": warnings}


    def _route(self, recipe, load_balancer):
        """The load balancer a drop of `recipe` joins (see the module) — a name, None — or (status, body) refusing
        the one named."""
        task = self._task(recipe)
        if load_balancer is BY_RULE:
            # THE ONE ITS RECIPE ANSWERS BEHIND already (load_balancers.check: one recipe, one load balancer), else the
            # task's only one
            from vllm_lb.load_balancers import model_key
            fleet, at = self.run.cfg.fleet, self.proxy.routes.attachments
            mine = {at.get(n) for n, s in fleet.servers.items() if s.recipe and model_key(s.recipe) == model_key(recipe.model)} - {None}
            if mine:
                return next(iter(mine))
            lbs = [n for n, lb in self.proxy.routes.load_balancers.items() if lb.task == task]
            return lbs[0] if len(lbs) == 1 else None
        return self._route_problem(load_balancer, recipe, task) or load_balancer

    def _launch(self, h, plan: dict, route: str | None, settings: dict | None, label: str | None
                ) -> tuple[int, dict]:
        """A priced place written, joined and switched up (see the module) — (201, its answer) or the refusal."""
        name, recipe, target, p = plan["name"], plan["recipe"], plan["target"], plan["p"]
        # One box runs a local node of the recipe's node build, two an ssh pair (fleet CONTROLS `recipes`).
        control = topology.LOCAL if target.boxes == 1 else topology.SSH
        entry = {"load_balancer": "none", "control": control, "boxes": list(p.boxes), "recipe": recipe.model,
                 "target": target.key, **({"label": label} if label else {}),
                 # the place the user ticked SAYING it shares the broker's lane: held by nobody (fleet `reserve: false`)
                 **({"reserve": False} if p.shares else {})}
        if control == topology.LOCAL:
            # ITS OWN PORT (fleet.py `_node_port`): the lowest of its box's node_ports no server holds — refused naming
            # the key when the box states none or every one is taken; never one outside the range.
            from vllm_lb.fleet import PORT, lowest_unheld_node_port
            try:
                entry[PORT] = lowest_unheld_node_port(self.run.cfg.fleet, p.boxes[0])
            except ValueError as exc:
                return 409, {"error": {"type": "no_node_port", "message": str(exc)}}
        try:
            self._write_entry(name, entry, route)
        except FleetRefused as exc:
            return exc.status, {"error": {"type": exc.kind, "message": str(exc)}}
        answer = {"server": name, "recipe": recipe.model, "target": target.key, "boxes": list(p.boxes),
                  "load_balancer": route, "routed": f"→ {route}" if route else NOT_ROUTED, "alerts": list(p.alerts),
                  **({"warnings": list(plan["warnings"])} if plan.get("warnings") else {})}
        if p.provision:
            # PROVISIONED FIRST (provision.py): the job switches it up once every checkpoint and the image are on its boxes.
            self.provisioner.start(name, recipe=recipe.model, target=target.key, boxes=list(p.boxes),
                                   settings=settings, anyway=plan.get("anyway", False))
            log.info("[servers] %s written from recipe %s on %s (%s): provisioning first", name, recipe.model,
                     ", ".join(p.boxes), target.key)
            self.proxy.hub.notify_change()
            return 201, {**answer, "provisioning": [dict(s) for s in p.provision], "desired": None}
        status, said = self.switch_up(name, {"recipe": recipe.model, "target": target.key, "settings": settings,
                                             "anyway": plan.get("anyway", False)}, h)
        if status != 202:
            # A REFUSED SWITCH TAKES THE ENTRY BACK OUT — its wish was never written and its name had no state before
            # this step (`free_name`), so nothing of it ever ran: its view, still `unknown` (never observed), is said
            # `off`, which is what the swap requires before it drops a server (ClusterRun._may_go), and it goes now.
            hub = self.proxy.hub
            if name in hub.cluster_cfgs:
                hub.set_cluster({**(hub.cluster_views.get(name) or {}), "state": "off", "held": False,
                                 "detail": "its first switch was refused: nothing was started"}, name)
            try:
                self._remove_entry(name)
                self._archive(name)
            except (FleetRefused, OSError) as exc:
                log.error("[servers] %s: its first switch was refused and its entry could not be taken out: %s",
                          name, exc)
                return 500, {"error": {"type": "entry_left_behind", "message": (
                    f"{name}'s first switch was refused ({(said or {}).get('error', {}).get('message', '')}) "
                    f"and its fleet entry could not be taken back out: {exc}")}}
            return status, said
        log.info("[servers] %s started from recipe %s on %s (%s)%s", name, recipe.model, ", ".join(p.boxes),
                 target.key, f" → {route}" if route else " (not routed)")
        return 201, {**answer, "desired": said.get("desired"),
                     **({"warnings": answer.get("warnings", []) + [w for w in said.get("warnings", [])
                                                                   if w not in answer.get("warnings", [])]}
                        if said.get("warnings") else {})}

    def switch_up(self, name: str, job: dict, h=None) -> tuple[int, dict]:
        """Recipe server `name`'s first switch, up at its target's settings (or the `settings` a move carried) through
        the switch's own path — (status, body). Under the run's lock. `job`: {recipe, target, settings}."""
        from vllm_lb import recipes
        recipe = recipes.library()[job["recipe"]]
        target = recipe.targets[job["target"]]
        kept = _Kept(h)
        body = (self._node_body(recipe, target, job.get("settings")) if target.boxes == 1
                else self._start_body(recipe, target, job.get("settings")))
        if job.get("anyway"):
            body[inform.ANYWAY] = True          # the operator's "start it anyway", carried to the switch (inform.py)
        self.proxy._switch_body(kept, body, name)
        if target.boxes == 1 and kept.status == 200:
            # A local node's switch answers 200 with the wish it wrote (proxy `_local_switch`); a pair's 202. Either
            # is the switch taking it: said as 202, the one word the drop and the provisioning job read.
            return 202, kept.body
        return kept.status, kept.body

    def image_id(self, server) -> tuple[str | None, str]:
        """THE IMAGE A ONE-BOX RECIPE SERVER RUNS, resolved at its Start: the docker id its box holds its node build's
        tag under, by the box's last look (inventory.py — every drop and every image step asks the box first) —
        (id, "") or (None, why). The intent carries that bare id, so the box runs exactly the bits the look found —
        bare, never `<tag>@<id>`: that form does not resolve for a loaded image, which has no repo digest
        (fleet.py `_IMAGE_ID`)."""
        from vllm_lb import recipes
        recipe = recipes.library()[server.recipe]
        tag = recipes.image_tag(recipe, recipe.targets[server.target])
        box = server.boxes[0].name
        held, why = inv.inventory_of(self.run.cfg).docker(box, tag)
        if held is None or not held.get("id"):
            return None, (f"{server.name} runs {tag}, which {box}'s docker "
                          + (f"is not known to hold ({why})" if why else "does not hold by its last look")
                          + " — drop the recipe again to provision it")
        return held["id"], ""

    def _node_body(self, recipe, target, settings: dict | None) -> dict:
        """The first switch of a ONE-BOX recipe server (a local node): its model — every figure its launch's, which IS
        its target's (fleet `recipe_launch`), so nothing is restated — or `settings` (a move's: the wish it held)."""
        body = {"enabled": True, "model": _model_ref(recipe, target)}
        body.update(settings or {})
        return body

    def _route_problem(self, route: str | None, recipe, task: str) -> tuple[int, dict] | None:
        """Why a drop may not be attached to the load balancer it names — (status, body), None when it may (or names
        none): 404 a name the fleet lacks, 409 one of another task."""
        if route is None:
            return None
        lbs = self.proxy.routes.load_balancers
        lb = lbs.get(route)
        if lb is None:
            return 404, {"error": {"type": "load_balancer_unknown", "message": (
                f"no load balancer {route!r}: the fleet has {', '.join(lbs) or 'none'} — a new one is made by "
                f"POST /lb/load-balancers, never by a drop")}}
        if lb.task != task:
            return 409, {"error": {"type": "load_balancer_task", "message": (
                f"{route} routes {lb.task}; {recipe.model} answers {task}")}}
        return None

    def _task(self, recipe) -> str:
        """The API family the recipe's model answers (models.json `task`) — which load balancers may route it."""
        from vllm_lb.catalog import CHAT, _library
        from vllm_lb.recipes import _value
        row = next((m for m in _library("models.json", "models") if m.get("id") == recipe.model), {})
        return _value(row.get("task", CHAT))

    def _start_body(self, recipe, target, settings: dict | None) -> dict:
        """The first switch of a recipe server: its model (and variant), every knob left to the switch — whose defaults
        ARE the target's settings (the catalog assembles the cluster profile from the target that matches the cards:
        recipes.profile_settings, DesiredStore.defaults_for), so the target stays their one home and a value the
        target pins outside the operator's knob range (a pool below the panel's floor) is still what runs — or at
        `settings` (a move's: what its switch held)."""
        spec = self.proxy.catalog.get(recipe.model)
        body = {"enabled": True, "model_choice": recipe.model}
        if target.variant is not None:
            body["uncensored"] = True
        elif spec is not None and spec.uncensored is not None:
            body["uncensored"] = False
        body.update(settings or {})
        return body

    def _write_entry(self, name: str, entry: dict, route: str | None) -> None:
        """Server `name`'s entry into the fleet file — attached to `route` (joining its `loose` order, as an attach
        does: routes.py) when one is named — and taken live (proxy `save_fleet`)."""
        from vllm_lb.load_balancers import Server as RoutedServer, model_key
        from vllm_lb.routes import Routes
        from vllm_lb.fleet_store import put
        made = []

        def edit(doc) -> None:
            routes = self.proxy.routes
            routes = Routes(routes.load_balancers, {**routes.attachments, name: None},
                            {**routes.servers, name: RoutedServer(name, self._task_of_entry(entry), None, None,
                                                                  frozenset(), model_key(entry["recipe"])
                                                                  if entry.get("recipe") else None)},
                            routes.parked)
            if route is not None:
                routes = routes.attach(name, {"load_balancer": route})
            put(doc["servers"], name, entry)
            routes.apply_to(doc)
            made.append(routes)
        self.proxy.save_fleet(edit, parked=lambda: made[-1].parked)

    def _task_of_entry(self, entry: dict) -> str:
        from vllm_lb import recipes
        return self._task(recipes.library()[entry["recipe"]])

    def _remove_entry(self, name: str) -> None:
        """Server `name`'s entry out of the fleet file — and out of every load balancer's order — taken live (the swap
        drops it from the run: only while it is off and its wish says so, `ClusterRun.plan_swap`)."""
        from vllm_lb.routes import Routes

        def edit(doc) -> None:
            routes = self.proxy.routes
            gone = Routes(routes._unlisted(name), {s: a for s, a in routes.attachments.items() if s != name},
                          {s: v for s, v in routes.servers.items() if s != name},
                          {s: p for s, p in routes.parked.items() if s != name})
            del doc["servers"][name]
            gone.apply_to(doc)
        self.proxy.save_fleet(edit)

    def _put(self, name: str, key: str, value) -> None:
        """One key of server `name`'s entry set (`value`), or removed (None) — taken live, in place."""
        from vllm_lb.fleet_store import put

        def edit(doc) -> None:
            entry = doc["servers"][name]
            if value is None:
                if key in entry:
                    del entry[key]
            else:
                put(entry, key, value)
        self.proxy.save_fleet(edit)

    # ── DELETE, keep ───────────────────────────────────────────────────────────────────────────

    def remove(self, h, name: str) -> None:
        """DELETE /lb/servers/<n> (see the module)."""
        h.read_body()
        why = self.can_remove(name)
        if why:
            return _refuse(h, 409, "server_not_removable", why)
        server = self.run.cfg.fleet.servers[name] if self.run.cfg.fleet is not None else None
        if server is None:
            return _refuse(h, 503, "no_fleet_file", "this gateway has no fleet file it writes")
        with self.run.lock:
            now = self.clock()
            current = self.pending(name)
            if current is not None:
                return h.send_json(202, {"server": name, "removing_at": current.get("removing_at"),
                                         "then": current.get("then")})
            pending = {"server": name, "then": REMOVE,
                       "removing_at": now + self.UNDO_S, "asked_at": now, "stopped": False, "error": ""}
            self._write_pending(name, pending)
        log.info("[servers] %s binned: %s at %.0f unless kept", name, pending["then"], pending["removing_at"])
        self.proxy.hub.notify_change()
        return h.send_json(202, {"server": name, "removing_at": pending["removing_at"], "then": pending["then"]})

    def keep(self, h, name: str) -> None:
        """POST /lb/servers/<n>/keep — the Undo of a bin, before its deadline. A JSON POST with no keys, like every
        write here (`_body`: a `text/plain` POST is one a cross-site page sends with no preflight)."""
        if self._body(h, f"a keep (POST /lb/servers/{name}/keep)", ()) is None:
            return None
        with self.run.lock:
            p = self.pending(name)
            if p is None:
                return _refuse(h, 409, "no_pending_removal", f"{name} has no removal pending: nothing to keep")
            if p.get("stopped") or self.clock() >= p.get("removing_at", 0):
                return _refuse(h, 409, "removal_under_way", f"too late: {name}'s Undo window ended and it is being "
                                                            f"removed — Start it to keep it")
            self._cancel(name, p)
        self.proxy.hub.notify_change()
        return h.send_json(200, {"server": name, "removing_at": None})

    def disarm(self, name: str) -> None:
        """A START OF `name` (the switch's path, under the run's lock) CANCELS ITS PENDING REMOVAL, in the Undo window
        or past it (see the module). Nothing pending: nothing done."""
        p = self.pending(name)
        if p is None:
            return
        self._cancel(name, p)
        log.info("[servers] %s started: its pending removal is cancelled", name)
        self.proxy.hub.notify_change()

    def _cancel(self, name: str, p: dict) -> None:
        """Pending removal `p` of `name` dropped — and, the Undo of a move, the server it moved to removed at once."""
        self._drop_pending(name)
        moved = p.get("moved_to")
        if moved and moved in self.run.cfg.fleet.servers and self.pending(moved) is None:
            self._write_pending(moved, {"server": moved, "then": REMOVE, "removing_at": self.clock(),
                                        "asked_at": self.clock(), "stopped": False, "error": "",
                                        "undo_of_move": name})

    # ── retry, label, move ─────────────────────────────────────────────────────────────────────

    def retry(self, h, name: str) -> None:
        """POST /lb/servers/<n>/retry — a failed (or stalled) server asked up again at the selection it holds: a
        restart, the generation bumped (the switch's own `restart`)."""
        from vllm_lb.cluster_loop import TERMINAL
        if self._body(h, f"a retry (POST /lb/servers/{name}/retry)", ()) is None:   # JSON, no keys: see `keep`
            return None
        if self.provisioner.retry(name):
            # ITS PROVISIONING FAILED: run again — a token file written meanwhile is read now, no restart.
            return h.send_json(202, {"server": name, "provisioning": True})
        view = self.proxy.hub.cluster_views.get(name) or {}
        if view.get("state") not in TERMINAL:
            return _refuse(h, 409, "server_not_failed", f"{name} is {view.get('state') or 'not observed'}: only a "
                                                        f"failed or stalled server is retried")
        return self.proxy._switch_body(h, {"enabled": True, "restart": True}, name)

    def box_booted(self, box: str) -> list[str]:
        """BOX `box` BOOTED (box_power.py: a new boot id, or back after the panel switched it off): every server on it
        whose stored wish is still up is asked up again — the switch's own restart, as a retry is — so a server the
        shutdown killed comes back with no Start. One being provisioned is its job's; one whose restart is refused
        says so in the log. The servers asked."""
        from vllm_lb.cluster_run import _box_names
        asked = []
        if self.run is None:
            return asked
        for c in list(self.run.cfg.clusters):
            name = c.name
            server = self.run.cfg.fleet.servers.get(name) if self.run.cfg.fleet is not None else None
            if server is None or box not in _box_names(server) or not self.run.wants_up(name):
                continue
            if self.provisioner.phase(name) is not None:
                continue
            kept = _Kept(None)
            self.proxy._switch_body(kept, {"enabled": True, "restart": True}, name)
            if kept.status in (200, 202):
                asked.append(name)
                log.info("[servers] %s started again: %s booted", name, box)
            else:
                log.warning("[servers] %s not started again after %s booted: %s", name, box,
                            (kept.body or {}).get("error", {}).get("message", kept.body))
        return asked

    def label(self, h, name: str) -> None:
        """POST /lb/servers/<n>/label {label} — its board name, saved to the fleet file; in place, no restart."""
        body = self._body(h, f"a label (POST /lb/servers/{name}/label)", ("label",))
        if body is None:
            return None
        try:
            with self.run.lock:
                self._put(name, "label", body["label"].strip() or None)
        except FleetRefused as exc:
            return _refuse(h, exc.status, exc.kind, str(exc))
        return h.send_json(200, {"server": name, "label": self.run.cfg.fleet.servers[name].label})

    def rename(self, h, name: str) -> None:
        """POST /lb/servers/<n>/rename {name} — a STOPPED server called `name` from now on (operator, 2026-12-16: a
        server keeps its name across versions, so one named after a version it no longer runs says what is not so).
        Its entry keeps its place in the fleet file, its load balancer's order and its stored settings (its state
        directory moves with it); the window it established is credited to the new name. Refused while it is up, on
        its way, being switched, prepared or removed — its engine runs labelled with the old name."""
        from vllm_lb.fleet import _NAME
        body = self._body(h, f"a rename (POST /lb/servers/{name}/rename)", ("name",))
        if body is None:
            return None
        new = body["name"].strip()
        fleet = self.run.cfg.fleet
        if not _NAME.fullmatch(new):
            return _refuse(h, 400, "invalid_request", f"{new!r} is no server name: letters, digits, '.', '_' or '-'")
        if fleet is None or name not in fleet.servers:
            return _refuse(h, 409, "server_not_renamable", f"{name} is no server of the fleet file this gateway writes")
        taken = set(fleet.servers) | {b.name for b in fleet.backends.values()}
        if new in taken or os.path.exists(os.path.join(self._servers_dir(), new)):
            return _refuse(h, 409, "name_taken", f"{new} names a server already (or its state directory under "
                                                 f"lb/state/servers/): pick another")
        with self.run.lock:
            busy = ("being removed" if self.pending(name) is not None else
                    "switching version" if self.switching(name) is not None else
                    "being prepared" if self.provisioner.phase(name) is not None else
                    "not off" if not self._off(name) else "")
            if busy:
                return _refuse(h, 409, "server_not_off", f"{name} is {busy}: a server is renamed only while it is off "
                                                         f"(its engine runs labelled with its name)")
            src, dst = os.path.join(self._servers_dir(), name), os.path.join(self._servers_dir(), new)
            moved = os.path.isdir(src)
            if moved:
                os.rename(src, dst)
            try:
                self.proxy.save_fleet(lambda doc: self._renamed_in(doc, name, new))
            except FleetRefused as exc:
                if moved:
                    os.rename(dst, src)
                return _refuse(h, exc.status, exc.kind, str(exc))
            self._credit(name, new, dst)
        log.info("[servers] %s renamed %s", name, new)
        self.proxy.hub.notify_change()
        return h.send_json(200, {"server": new, "was": name})

    def _renamed_in(self, doc, old: str, new: str) -> None:
        """The fleet document with server `old` called `new`, where it stood (its entry and every order naming it)."""
        servers = doc["servers"]
        at, entry = list(servers).index(old), servers[old]
        del servers[old]
        servers.insert(at, new, entry)
        self.proxy.routes.renamed(old, new).apply_to(doc)

    def _credit(self, old: str, new: str, directory: str) -> None:
        """What names the server by its old name, besides the fleet file: the boxes its Start recorded, the window
        records it established."""
        from vllm_lb.atomic import write_json
        boxes = os.path.join(directory, "boxes.json")
        if os.path.exists(boxes):
            with open(boxes, encoding="utf-8") as f:
                write_json(boxes, {**json.load(f), "server": new})
        records = self.proxy.window_records
        if not records.error and any(w.server == old for w in records.records.values()):
            from dataclasses import replace
            records.replace({k: replace(w, server=new) if w.server == old else w for k, w in records.records.items()})

    def move(self, h, name: str) -> None:
        """POST /lb/servers/<n>/move {group, box?} — a recipe server onto another lane (see the module)."""
        body = self._body(h, f"a move (POST /lb/servers/{name}/move)", ("group",), ("box",))
        if body is None:
            return None
        server = self.run.cfg.fleet.servers.get(name)
        if server is None or server.recipe is None:
            return _refuse(h, 409, "server_not_movable", f"{name} was written by hand, not dropped from a recipe: it "
                                                         f"is stopped and started where it is, never moved")
        if body["group"] == server.group and body.get("box") in (None, server.boxes[0].name):
            return _refuse(h, 409, "server_not_moved", f"{name} already runs on {server.group}")
        with self.run.lock:
            switch = self.run.switches.get(name)
            d = switch.load() if switch is not None else None
            settings = None if d is None else {k: getattr(d, k) for k in self._knobs() if hasattr(d, k)}
            status, answer = self._start_from_recipe(h, server.recipe, body["group"], body.get("box"), settings,
                                                     server.label, self.proxy.routes.attachments.get(name))
            if status != 201:
                return h.send_json(status, answer)
            now = self.clock()
            pending = {"server": name, "then": REMOVE, "removing_at": now + self.UNDO_S, "asked_at": now,
                       "stopped": False, "error": "", "moved_to": answer["server"]}
            self._write_pending(name, pending)
        self.proxy.hub.notify_change()
        return h.send_json(202, {"server": name, "moved_to": answer["server"], "removing_at": pending["removing_at"],
                                 "boxes": answer["boxes"], "load_balancer": answer["load_balancer"]})

    def version(self, h, name: str) -> None:
        """POST /lb/servers/<n>/version {model, restart?, anyway?} — another version of its recipe, in place (see the
        module). `anyway`: the operator's "start it anyway" (inform.py), for a `restart`."""
        from vllm_lb import recipes
        body = self._body(h, f"a version switch (POST /lb/servers/{name}/version)", ("model",),
                          flags=("restart", inform.ANYWAY))
        if body is None:
            return None
        restart, anyway = body.get("restart", False), body.get(inform.ANYWAY, False)
        server = self.run.cfg.fleet.servers.get(name) if self.run.cfg.fleet is not None else None
        if server is None or server.recipe is None:
            return _refuse(h, 409, "server_has_no_recipe", f"{name} was not started from a recipe: it has no versions")
        lib = recipes.library()
        now, new = lib[server.recipe], lib.get(body["model"])
        if new is None or new.base != now.base:
            have = ", ".join(f"{r.model} ({r.version})" for r in lib.values() if r.base == now.base and r.version)
            return _refuse(h, 409, "not_a_version", f"{body['model']!r} is no version of {name}'s recipe {now.base}: "
                                                    f"its versions are {have or 'none but its own model'}")
        if new.model == now.model and self.switching(name) is None:
            return _refuse(h, 409, "version_unchanged", f"{name} already runs {new.version}")
        if new.targets[server.target].boxes != 1:
            return _refuse(h, 409, "version_not_switchable", f"{name} runs across {len(server.boxes)} boxes: only a "
                                                             f"one-box server switches version in place")
        if self.provisioner.phase(name) is not None:
            return _refuse(h, 409, "server_not_off", f"{name} is being prepared: stop it first")
        box = server.boxes[0].name
        why = self.look(new.model, server.group, box, server.target)       # what its box holds, asked now
        if why:
            return _refuse(h, 503, "box_not_ready", why)
        with self.run.lock:
            off, under = self._off(name), self.switching(name)
            if not restart and under is not None and not under["error"]:
                return _refuse(h, 409, "version_switching", f"{name} is switching to {under['version']}: ask for "
                                                            f"`restart` to switch it to {new.version} instead, or stop it")
            if under is not None and not under["error"] and under["model"] == new.model:
                return _refuse(h, 409, "version_switching", f"{name} is already switching to {new.version}")
            if not off and not restart:
                return _refuse(h, 409, "server_not_off", f"{name} is not off: stop it first, or ask for `restart` (it is "
                                                         f"unloaded, then loaded as {new.version})")
            if self.pending(name) is not None:
                return _refuse(h, 409, "server_being_removed", f"{name} is being removed: keep it first")
            # EVERYTHING THAT COULD REFUSE THE NEW VERSION IS ASKED BEFORE ANYTHING IS UNLOADED
            p = placement.place(self.run, new.model, server.group, box, catalog=self.proxy.catalog,
                                inventory=inv.inventory_of(self.run.cfg), pins_dir=self.pins_dir, name=name,
                                target=server.target, seen=self.provisioner.seen, share=True)
            if not p.lit:
                return _refuse(h, 409, "recipe_unplaceable", f"{new.model} cannot run on {box}: {p.reason}")
            fetch = bool(p.provision)
            if fetch and not restart:
                return _refuse(h, 409, "version_not_on_box", (
                    f"{new.version} is not ready on {box} ({', '.join(str(s['phase']) for s in p.provision)} first): "
                    f"ask for `restart`, which fetches it, then starts {name} as {new.version}"))
            try:
                if not restart:
                    self._take_version(name, new)
                    self._drop_switching(name)          # one that failed: this is what the operator asked instead
                else:
                    wish = self._wish(name)             # a wish nobody can read is refused now, not once it is unloaded
                    refused = self.proxy.relaunch_refusal(
                        self._as_version(server, new), self._version_launch(server, new, wish), wish, anyway=anyway,
                        unloading=under is not None and not under["error"], fetching=fetch)
                    if refused is not None:
                        return h.send_json(*refused)
                    self._write_switching(name, {
                        "server": name, "model": new.model, "version": new.version, "step": UNLOAD,
                        "asked_at": self.clock(), "anyway": anyway, "short_since": None, "waiting": "", "error": "",
                        "fetch": fetch})
                    if not off:
                        self._stop(name)
            except FleetRefused as exc:
                return _refuse(h, exc.status, exc.kind, str(exc))
            except OSError as exc:
                self._drop_switching(name)
                return _refuse(h, 409, "server_not_stopped", f"{name} was not unloaded: {exc}")
        log.info("[servers] %s %s from %s to %s (%s)%s", name, "switching" if restart else "switched", now.model,
                 new.model, new.version, " anyway (the operator's choice)" if anyway else "")
        self.proxy.hub.notify_change()
        if restart:
            return h.send_json(202, {"server": name, "recipe": new.model, "version": new.version, "switching": True})
        return h.send_json(200, {"server": name, "recipe": new.model, "version": new.version})

    def _as_version(self, server, new):
        """Fleet server `server` as its entry would read naming version `new` — nothing written."""
        return placement.candidate(self.run.cfg.fleet, server.name, new, new.targets[server.target],
                                   [b.name for b in server.boxes], self.run.cfg.fleet.box_groups[server.group],
                                   server.load_balancer, catalog=self.proxy.catalog)

    @staticmethod
    def _version_launch(server, new, wish: dict | None) -> dict:
        """THE SETTINGS ITS LAST START RAN AT, STAY (seats, window, KV pool …: a version is other weights, nothing else);
        the model they name moves, and the image is the recipe's build, the same for every version."""
        return {**(wish["launch"] if wish is not None else {}), "model": _model_ref(new, new.targets[server.target])}

    def _wish(self, name: str) -> dict | None:
        """Server `name`'s stored wish (None: never started) — FleetRefused when it cannot be read."""
        from vllm_lb import node_control as nc
        try:
            return nc.IntentStore(self.proxy.hub.cluster_cfgs[name].cluster_state_path).read()
        except ValueError as exc:
            raise FleetRefused(409, "intent_unreadable", f"{name}'s stored wish cannot be read: {exc}") from None

    def _take_version(self, name: str, new) -> None:
        """Stopped server `name`'s entry and its stored settings name version `new` (recipes.Recipe), under the run's
        lock. TWO FILES, EACH WRITTEN ONLY IF IT DOES NOT SAY SO YET: a crash between them is mended by asking again.
        FleetRefused: nothing changed."""
        from vllm_lb import node_control as nc
        wish, server = self._wish(name), self.run.cfg.fleet.servers[name]
        if server.recipe != new.model:
            self._put(name, "recipe", new.model)
        launch = self._version_launch(server, new, wish)
        if wish is not None and wish["launch"] != launch:
            nc.IntentStore(self.proxy.hub.cluster_cfgs[name].cluster_state_path).write(
                nc.DOWN, launch, now=self.proxy.hub.clock())

    # ── a switch under way (`version` with `restart`) ──────────────────────────────────────────

    def switching(self, name: str) -> dict | None:
        """Server `name`'s version switch under way, or that failed (version_switch.py `read`) — None: none."""
        if self.run is None or name not in {c.name for c in self.run.cfg.clusters}:
            return None
        return version_switch.read(self._state_dir(name), name)

    def _write_switching(self, name: str, switching: dict) -> None:
        from vllm_lb.atomic import write_json
        write_json(version_switch.path_of(self._state_dir(name)), switching)

    def _drop_switching(self, name: str) -> None:
        try:
            os.unlink(version_switch.path_of(self._state_dir(name)))
        except FileNotFoundError:
            pass

    def cancel_switching(self, h, name: str) -> None:
        """THE OPERATOR'S OWN Start or Stop of `name` (the switch's path) ends a version switch under way, or clears one
        that failed. The gateway's own steps of it (`_Kept`) do not. One ended between its two files (`_take_version`)
        leaves the settings naming the entry's version, so the server can start."""
        if isinstance(h, _Kept) or self.switching(name) is None:
            return
        from vllm_lb import recipes
        server = self.run.cfg.fleet.servers[name]
        try:
            if server.recipe is not None and not self.run.wants_up(name):
                self._take_version(name, recipes.library()[server.recipe])
        except (FleetRefused, OSError) as exc:
            log.error("[servers] %s: its settings were not moved to its version: %s", name, exc)
        self._drop_switching(name)
        log.info("[servers] %s: its version switch is cancelled by a Start or Stop", name)

    def _carry_switching(self, name: str, s: dict, now: float) -> None:
        """One tick of a version switch, under the run's lock: once `name` is off it takes the version, then starts at
        the settings it had. NOT YET is no failure: a box not set up yet (its first contact after a gateway restart) is
        waited for, and a start without room (the memory just freed is not in the box's next report) is asked again for
        START_WITHIN_S — or, the operator having said `anyway`, for ANYWAY_AFTER_S, then started as they said. What it
        waits for is its `waiting`; any other refusal, or that time over, is kept as `error` and shown."""
        from vllm_lb import recipes
        if s["step"] == UNLOAD:
            if not self._off(name):
                return
            new = recipes.library().get(s["model"])
            if new is None:
                raise FleetRefused(409, "not_a_version", f"the library has no {s['model']} any more")
            self._take_version(name, new)
            s = {**s, "step": START, "waiting": ""}
            self._write_switching(name, s)
            log.info("[servers] %s unloaded: it takes %s (%s)", name, new.model, new.version)
        server = self.run.cfg.fleet.servers[name]
        if s.get("fetch"):
            # ITS FILES FETCHED FIRST: the provisioning job (provision.py) fetches what the box lacks, then starts it —
            # the same server, at the settings it ran (its image the job's to resolve)
            wish = self._wish(name)
            settings = {k: v for k, v in ((wish or {}).get("launch") or {}).items() if k not in ("model", "image")}
            self.provisioner.start(name, recipe=s["model"], target=server.target, boxes=[b.name for b in server.boxes],
                                   settings=settings or None, anyway=s["anyway"])
            self._drop_switching(name)
            log.info("[servers] %s unloaded: fetching %s, then it starts", name, s["version"])
            return self.proxy.hub.notify_change()
        unready = self.proxy._recipe_box_problem(server) or "; ".join(b["reason"] for b in self.run.unset_boxes(name))
        if unready:
            return self._say_switching(name, s, waiting=unready, short_since=None)
        short = now - s["short_since"] if s["short_since"] is not None else 0.0
        kept = _Kept(None)
        self.proxy._switch_body(kept, {"enabled": True, inform.ANYWAY: s["anyway"] and short >= ANYWAY_AFTER_S}, name)
        err = (kept.body or {}).get("error", {}) if isinstance(kept.body, dict) else {}
        why = err.get("message") or f"HTTP {kept.status}"
        if kept.status in (200, 202):
            self._drop_switching(name)
            log.info("[servers] %s starting as %s", name, s["version"])
        elif err.get("type") in NO_ROOM_YET and short < START_WITHIN_S:
            self._say_switching(name, s, waiting=why, short_since=now if s["short_since"] is None else s["short_since"])
        else:
            self._say_switching(name, s, error=f"unloaded, and not started as {s['version']}: {why}")
            log.error("[servers] %s not started as %s: %s", name, s["version"], why)
        self.proxy.hub.notify_change()

    def _say_switching(self, name: str, s: dict, **said) -> None:
        """`s` with `said` in it, written only when that changes it."""
        if {**s, **said} != s:
            self._write_switching(name, {**s, **said})

    def _tick_switching(self, name: str, now: float) -> None:
        """Carry server `name`'s version switch on, if one is under way. A write the disk refuses is asked again next
        tick (said as its `waiting`); what the fleet refuses ends it (`error`)."""
        s = self.switching(name)
        if s is None or s["error"]:
            return
        with self.run.lock:
            s = self.switching(name)            # as it stands now: the operator may have ended it, or binned the server
            if s is None or s["error"] or self.pending(name) is not None:
                return
            try:
                self._carry_switching(name, s, now)
            except (FleetRefused, OSError) as exc:
                held = isinstance(exc, OSError)
                if s["waiting"] != str(exc):
                    log.error("[servers] %s: its version switch %s: %s", name, "is held up" if held else "failed", exc)
                try:
                    self._say_switching(name, self.switching(name) or s, **{"waiting" if held else "error": str(exc)})
                except OSError:
                    pass                        # the same disk: logged above, and asked again next tick

    @staticmethod
    def _knobs() -> tuple[str, ...]:
        from vllm_lb.recipes import CLUSTER_KNOBS
        return CLUSTER_KNOBS

    # ── the deadline ───────────────────────────────────────────────────────────────────────────

    def tick(self, now: float | None = None) -> None:
        """After every cluster tick: every pending removal past its deadline is carried on — stopped, then once off
        removed and archived. A step the fleet store refuses is recorded on the pending removal (`error`)
        and tried again next tick, never dropped."""
        if self.run is None or self.proxy.fleet_store is None:
            return
        self.provisioner.tick()
        self._start_waiting()
        now = self.clock() if now is None else now
        for name in [c.name for c in self.run.cfg.clusters]:
            self._tick_switching(name, now)
            p = self.pending(name)
            if p is None or now < p.get("removing_at", 0):
                continue
            try:
                with self.run.lock:
                    self._carry_on(name, p)
            except (FleetRefused, OSError) as exc:
                log.error("[servers] %s: its %s is held up: %s", name, p.get("then"), exc)
                if self.pending(name) is not None:
                    self._write_pending(name, {**p, "error": str(exc)})

    def _carry_on(self, name: str, p: dict) -> None:
        if name not in {c.name for c in self.run.cfg.clusters}:
            return
        if not p.get("stopped"):
            self.provisioner.cancel(name)
            self._stop(name)
            p = {**p, "stopped": True, "error": ""}
            self._write_pending(name, p)
            log.info("[servers] %s stopped at its deadline (%s next)", name, p["then"])
        if p["then"] == REMOVE and self._off(name):
            self._remove_entry(name)
            self._archive(name)
            log.info("[servers] %s removed from the fleet file; its state archived", name)
        self.proxy.hub.notify_change()

    def _stop(self, name: str) -> None:
        """Server `name`'s switch off, through the switch's own path (a pair's mode, a node's intent)."""
        if name not in self.proxy.hub.cluster_cfgs:
            return
        kept = _Kept(None)
        self.proxy._switch_body(kept, {"enabled": False}, name)
        if kept.status not in (200, 202):
            raise OSError(f"its stop was refused: {(kept.body or {}).get('error', {}).get('message', kept.body)}")

    def _off(self, name: str) -> bool:
        """Is server `name` off — its view (if it is in the run) and its stored wish?"""
        if name in self.proxy.hub.cluster_cfgs and (self.proxy.hub.cluster_views.get(name) or {}).get("state") != "off":
            return False
        return not self.run.wants_up(name)

    def _archive(self, name: str) -> None:
        """Archived: lb/state/servers/<n>/ → lb/state/removed/<n>.<UTC>Z/ (its pending removal goes with it)."""
        src = os.path.join(self._servers_dir(), name)
        if not os.path.isdir(src):
            return
        now = self.clock()
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now)) + f".{int(now * 1e6) % 1_000_000:06d}Z"
        dst_dir = os.path.join(os.path.dirname(self._servers_dir()), REMOVED_DIR)
        os.makedirs(dst_dir, exist_ok=True)
        os.rename(src, os.path.join(dst_dir, f"{name}.{stamp}"))
