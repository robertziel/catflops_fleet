"""GET /lb/board — THE FLEET BOARD'S ONE DOCUMENT (2026-12-03): everything the board draws, read from the live run, the
recipe library and the routes, with nothing the page has to work out for itself.

  gateway         the box the load balancers run on (`fleet.gateway`); its group is the root lane
  groups          each box group (a lane): its name, its link, whether it is the root, and its boxes head first, each
                  with its facts — label, `kind_label` (its cards' hardware type names, read from the type files),
                  cards, `memory_gib` / `used_gib` (its GPU pool as its hardware sender last said it: the hardware
                  domain reads the right figure per memory family, hw.py), `reachable` (a fresh sample heard, else
                  `reachable_reason`), `setup` (box setup's state for it, box_setup.py, with `setup_reason`) and
                  `storage` (its models / images dirs, or None). A figure the box did not send is None, never a
                  spec number standing in for it
  recipes         each recipe a server can be started from (a cluster launch): its model's family, task and size on
                  disk, its `model` (the models.json label, the picker's words), `targets` (each target by key: span,
                  tp, engine, its tested `settings` or null, `estimated` — the Recipe runner's summary), LIT when some lane can place it
                  (placement.py: a target fits, tested settings, a complete image pin, a source for every
                  checkpoint), else grey with ONE reason — the reason of a lane that has a target (its "not
                  available to install yet: …"), else what it needs ("needs 2 linked … boxes"); `placements`: every
                  place it can start now (boxes, target, port, alerts, provision with bytes, `memory_gib` per box,
                  `span`); `blocked`: every other place, per target, `{target, boxes, span, reason}` — the grey
                  reason the board writes on that box (a one-box target is asked of each box, a wider one of the
                  group, head first). `span` is how many boxes one server of that target runs on (the board's
                  "across 2 boxes | 1 box each": a two-box target on a one-box group lists one box and spans 2).
                  Every reason (the recipe's, each blocked place's) comes with its machine `kind` (causes.py, a
                  closed set; null for none): the board labels it short and keeps the sentence behind a "why"
  load_balancers  each load balancer as GET /lb/load-balancers says it, with the servers attached to it and its
                  `endpoint` (endpoints.view: its port, the base URLs per network, or why it has none)
  endpoints       the range a load balancer's port is chosen from, where it is published, and its lowest free port
                  (null: no range — no port can be set)
  servers         every server — engines and the broker's — with its label, recipe and target (None for one written by
                  hand), boxes, group, load balancer, phase (its view's state and reason; a starting one's `step`
                  and `percent`), pending removal (`removing_at`, servers_api.py), its model (`model_id` and its
                  display `model`), `task`, `memory_gib` per box (the run's own estimate for what it runs, None until
                  there is one), `busy` (requests on it now — None while no engine answers) of `seats` (how many it
                  takes at once), the API families it answers (`protocols`, router.protocols_of; None where nothing
                  states them), and whether the board may stop and bin it (`can_stop` / `can_remove`, else
                  `stop_reason` / `remove_reason`)

A held box or a missing image never greys a tile: they are the place's reason (`blocked`), not the recipe's.

WRITTEN ELSEWHERE: a box's folders by POST /lb/boxes/<box>/storage (box_storage.py), a load balancer's order by its
edit (POST /lb/load-balancers/<name> {loose}); the board reads both here.
"""
from __future__ import annotations

import time
import urllib.parse

from vllm_lb import inventory as inv
from vllm_lb import lb_window, placement, router
from vllm_lb.causes import kind_of


def request(proxy, h) -> None:
    """GET /lb/board (HEAD too); any other method 405, naming the routes that write."""
    if h.command not in ("GET", "HEAD"):
        h.read_body()
        return h.send_json(405, {"error": {"type": "method_not_allowed", "message": (
            f"{h.command} /lb/board is not a route: the board is read by GET /lb/board and written through "
            f"POST /lb/servers, DELETE /lb/servers/<name> and the load balancer routes")}})
    if proxy.run is None or proxy.run.cfg.fleet is None:
        return h.send_json(503, {"error": {"type": "no_fleet", "message": (
            "this gateway has no fleet file (LB_FLEET names none): there is no board to draw")}})
    return h.send_json(200, document(proxy))


def _rows() -> dict:
    from vllm_lb.catalog import _library
    return {m["id"]: m for m in _library("models.json", "models") if isinstance(m, dict) and "id" in m}


def document(proxy) -> dict:
    """The board's document (see the module)."""
    from vllm_lb import recipes
    from vllm_lb.recipes import _value
    run = proxy.run
    fleet = run.cfg.fleet
    rows = _rows()
    out_recipes = []
    for rid, recipe in recipes.library().items():
        if not recipe.startable:
            continue
        row = rows.get(rid, {})
        targets, unknown = _targets(recipe)
        if unknown:
            # ITS ROW fails, never the document: a target whose engine the library lacks (see `_targets`).
            out_recipes.append({
                "id": rid, **_version(recipe, row), "name": recipe.name, "model": _value(row.get("label")) if row.get("label") else None,
                "family": _value(row.get("family", "")), "task": _value(row.get("task")),
                "size_gib": _value(row.get("size_gib")), "lit": False, "reason": unknown, "kind": None,
                "targets": {}, "placements": [], "blocked": []})
            continue
        places = _places(proxy, rid, recipe)
        lit = any(p.lit for p in places)
        # a place a Start may go past (inform.py: a box other servers hold) is offered too, its `warning` said
        open_ = [p for p in places if p.lit and (not p.reason or p.overridable)]
        # A PLACE THAT CANNOT HOLD THE WINDOW of the load balancer a drop joins (lb_window.py) is greyed with why —
        # said in the run / scale modal before anyone presses it (the drop itself is refused 409 the same way)
        unfit = _window_unfit(proxy, recipe, open_)
        open_ = [p for p in open_ if id(p) not in unfit]
        fitting = [p for p in places if p.fits and p.target is not None and p.reason]
        # grey: a fitting place's reason; else the first place's true misfit (placement.why_not), else what it needs
        reason = "" if lit else (fitting[0].reason if fitting
                                 else next((p.reason for p in places if p.reason), placement.needs(recipe)))
        out_recipes.append({
            "id": rid, **_version(recipe, row), "name": recipe.name, "model": _value(row.get("label")) if row.get("label") else None,
            "family": _value(row.get("family", "")), "task": _value(row.get("task")),
            "size_gib": _value(row.get("size_gib")), "lit": lit,
            "reason": reason, "kind": kind_of(reason), "targets": targets,
            "placements": [{**p.view(), "span": _span(recipe, p)} for p in open_],
            "blocked": [{"target": p.target, "boxes": list(p.boxes), "span": _span(recipe, p),
                         "reason": unfit.get(id(p), p.reason), "kind": lb_window.UNFIT if id(p) in unfit else p.kind}
                        for p in places if p not in open_]})
    return {"gateway": fleet.gateway,
            "groups": [{"name": g.name, "link": g.link, "root": g.name == fleet.root_group,
                        "boxes": [_box(proxy, fleet.boxes[b]) for b in g.boxes]}
                       for g in fleet.box_groups.values()],
            "recipes": out_recipes,
            "load_balancers": proxy._load_balancers_view(),
            # THE RANGE A LOAD BALANCER'S PORT IS CHOSEN FROM (endpoints.py), and the lowest free port in it.
            "endpoints": proxy.endpoints_view(),
            "servers": _servers(proxy),
            # STARTS QUEUED UNTIL THEIR PLACE IS FREE (inform.WAIT): what each waits on, or why it was refused
            "waiting": proxy.servers_api.waiting()}


def _version(recipe, row: dict) -> dict:
    """What tells a recipe's versions apart (recipes.py VERSIONS): `recipe`, the one id they share — the runner shows one
    recipe for it and switches between them — `version`, this one's label (None: the recipe has one model), and `file`,
    its weights as their publisher names them."""
    from vllm_lb.recipes import weights_file
    return {"recipe": recipe.base, "version": recipe.version, "file": weights_file(row)}


def _targets(recipe) -> tuple[dict, str]:
    """Every target of `recipe` by key — the Recipe runner's "tested settings" line and a two-box option's TP: its
    `settings` and `estimated` as the recipe file states them (Target.view; null settings: nothing tested on that
    shape), `span` (its box count), `tp` and the `engine` it runs (the engine library's name) and "" — or ({}, why)
    when a target runs an engine the engine library lacks: that recipe's row is refused with the sentence, never the
    board, and never a stand-in name."""
    from vllm_lb import engine_library
    lib = engine_library.engines()
    missing = sorted({str(recipe.engine_of(t)) for t in recipe.targets.values() if recipe.engine_of(t) not in lib})
    if missing:
        return {}, (f"{recipe.model} runs {', '.join(missing)}, which the engine library does not have "
                    f"(library/engines/*.yml has {', '.join(sorted(lib))})")
    return {k: {"span": t.boxes, "tp": t.tp, "engine": lib[recipe.engine_of(t)].name,
                "settings": t.view()["settings"], "estimated": t.estimated} for k, t in recipe.targets.items()}, ""


def _span(recipe, p) -> int | None:
    """How many boxes ONE server of place `p`'s target runs on — the target's own box count, never `len(p.boxes)`: a
    two-box target asked of a one-box group lists that one box and is still a two-box place. The board's "across 2
    boxes | 1 box each" switch groups places by it. None for a place with no target (nothing to count)."""
    t = recipe.targets.get(p.target) if p.target is not None else None
    return None if t is None else t.boxes


def _window_unfit(proxy, recipe, places) -> dict:
    """{id(place): why} for each of `places` that cannot hold the established window of the load balancer a drop of
    `recipe` joins — its task's default (what the board's "+" sends) — at its target (lb_window.recipe_problem, the
    drop's own check); {} when that load balancer holds none. Remembered by every input: `_UNFIT`."""
    if proxy.routes is None or not places:
        return {}
    task = proxy.servers_api._task(recipe)
    lb = next((n for n, x in proxy.routes.load_balancers.items() if x.task == task and x.default), None)
    a = proxy._assess_lb(lb, recipe.model) if lb is not None else None
    if a is None or a.window is None:
        return {}
    fleet, out = proxy.run.cfg.fleet, {}
    for p in places:
        def judge(p=p):
            try:
                server = placement.candidate(fleet, f"{recipe.name}-new", recipe, recipe.targets[p.target],
                                             list(p.boxes), fleet.box_groups[p.group], load_balancer=lb,
                                             catalog=proxy.catalog)
            except ValueError as exc:
                return str(exc)                 # the drop is refused the same way: said here, never passed
            return lb_window.recipe_problem(server, lb, a.window.tokens)
        group = fleet.box_groups.get(p.group)
        # keyed by everything judged — the recipe's and its catalog row's CONTENTS too (an edited recipe or row is a
        # new verdict; a name alone would serve the old one)
        why = _UNFIT.get(lb_window.Verdicts.key(recipe.model, p.target, tuple(p.boxes), a.window.tokens, lb, group,
                                                [fleet.boxes.get(b) for b in p.boxes], recipe,
                                                proxy.catalog.get(recipe.model) if proxy.catalog else None), judge)
        if why:
            out[id(p)] = why + f" (established by {a.window.server})"
    return out


#: why a drop cannot hold a window, by everything judged (recipe, target, boxes and their facts, window) — bounded
_UNFIT = lb_window.Verdicts()


def _places(proxy, rid: str, recipe) -> list:
    """Every place recipe `rid` is asked of (see the module): each target on each group — a one-box target on each of
    the group's boxes, a wider one on the group head first."""
    run, api = proxy.run, proxy.servers_api
    inventory = inv.inventory_of(run.cfg)
    out = []
    fleet = run.cfg.fleet
    for g in fleet.box_groups.values():
        # the gateway's lane with no card that serves runs the load balancers only: no place for a recipe (Phase A F10)
        if g.name == fleet.root_group and not any(fleet.boxes[b].serving_cards for b in g.boxes):
            continue
        for t in recipe.targets.values():
            for box in (g.boxes if t.boxes == 1 else (None,)):
                # share=True: a box with the broker's lane is OFFERED, saying it shares (`shares`) — the user ticks it
                out.append(placement.place(run, rid, g.name, box, catalog=proxy.catalog, inventory=inventory,
                                           pins_dir=api.pins_dir, target=t.key, seen=api.provisioner.seen, share=True))
    return out


def _box(proxy, b) -> dict:
    """One box's facts (see the module)."""
    hw = proxy.hw.snapshot() if proxy.hw is not None else {}
    seen = hw.get(b.name)
    fresh = seen is not None and not seen.get("stale")
    used, total = ((seen.get("mem_used_mb"), seen.get("mem_total_mb")) if fresh else (None, None))
    setup = (proxy.box_setup.view().get("boxes", {}).get(b.name, {}) if proxy.box_setup is not None
             else {"state": "not configured"})
    failed = next((st for st in setup.get("steps", []) if not st.get("ok")), None)
    kinds = list(dict.fromkeys(c.type.name for c in b.cards))
    return {"name": b.name, "label": b.label, "kind_label": ", ".join(kinds),
            "cards": [{"type": c.type.key, "name": c.type.name, "serves": c.serves} for c in b.cards],
            "memory_gib": None if total is None else round(total / 1024, 1),
            "used_gib": None if used is None else round(used / 1024, 1),
            "reachable": fresh,
            **({} if fresh else {"reachable_reason": (
                f"no hardware sample heard from {b.name}" if seen is None
                else f"no hardware sample from {b.name} for {seen.get('age_s')} s")}),
            "setup": setup.get("state"),
            "setup_reason": setup.get("detail") or (f"{failed['step']}: {failed['detail']}" if failed else ""),
            "storage": None if b.storage is None else {"models": b.storage.models, "images": b.storage.images}}


def _servers(proxy) -> list[dict]:
    run, api, hub = proxy.run, proxy.servers_api, proxy.hub
    fleet = run.cfg.fleet
    attached = proxy.routes.attachments if proxy.routes is not None else {}
    routed = proxy.routes.servers if proxy.routes is not None else {}
    rows = _rows()
    backends = hub.backends()
    snap = hub.snapshot()
    # the router's own table and candidates: each load balancer's established window is read from them (lb_window.py)
    table, cands = router.table_of(run.cfg, proxy.catalog, snap.backends), router.candidates(snap, run.cfg, proxy.catalog)
    memo: dict = {}                                     # one board read: each load balancer's pending, once

    def spoken(b) -> list[str] | None:
        """The API families a server answers (router.protocols_of) — what a load balancer's endpoint can relay to it;
        None where nothing states them (and no backend is known yet)."""
        ps = router.protocols_of(b, snap, run.cfg, proxy.catalog) if b is not None else None
        return None if ps is None else list(ps)
    out = []
    for s in fleet.servers.values():
        view = hub.cluster_views.get(s.name) or {}
        switch = run.switches.get(s.name)
        wish = switch.load() if switch is not None else None
        head = next((b for b in backends if b.cluster == s.name), None)
        # A SERVER BEING PROVISIONED speaks through its job (provision.py: "downloading N%", "copying to <box> N%",
        # failed and why) until it is switched up; then its view does.
        provisioning = api.provisioner.phase(s.name) if s.recipe is not None else None
        out.append({"name": s.name, "label": s.label, "recipe": s.recipe, "target": s.target,
                    "control": s.control, "boxes": [b.name for b in s.boxes], "group": s.group,
                    "port": _port(s.url), "load_balancer": attached.get(s.name, s.load_balancer),
                    "phase": provisioning or _box_off(proxy, s, view, wish) or {
                        "name": view.get("state") or ("declared, not run" if s.unlaunchable else "unknown"),
                        "reason": view.get("reason") or s.unlaunchable or _failed_why(view), **_start(view)},
                    **_model(rows, (wish.model_choice if wish is not None and wish.model_choice
                                    else getattr(routed.get(s.name), "ref", None))),
                    "task": getattr(routed.get(s.name), "task", None),
                    "memory_gib": _memory(view, s), "busy": _busy(head), "seats": view.get("max_depth"),
                    "removing_at": api.removing_at(s.name), "protocols": spoken(head),
                    # A VERSION SWITCH UNDER WAY (servers_api.py `version`, restart): the version it becomes, its step
                    # (unload | start), or why it stopped half way; null otherwise
                    "switching": api.switching(s.name),
                    # ITS LOAD BALANCER'S ESTABLISHED WINDOW, who holds it, the one it serves (lb_window.py): a live
                    # server off it is not routed to — `problem` says both numbers, the grid draws it in its cell
                    "window": proxy._server_window(s.name, attached.get(s.name, s.load_balancer), snap, table, cands, memo),
                    **_may(api, s.name)})
    for b in fleet.backends.values():
        live = next((x for x in backends if x.url == b.url), None)
        out.append({"name": b.name, "label": None, "recipe": None, "target": None, "control": "broker",
                    "boxes": [b.box], "group": fleet.group_of(b.box).name, "port": _port(b.url),
                    "load_balancer": attached.get(b.name, b.load_balancer),
                    "phase": {"name": "serving" if live is not None and live.live else "idle", "reason": "",
                              "step": None, "percent": None},
                    **_model(rows, getattr(routed.get(b.name), "ref", None)),
                    "task": getattr(routed.get(b.name), "task", None), "memory_gib": None, "busy": _busy(live),
                    "seats": run.cfg.vllm_max_depth, "removing_at": None, "protocols": spoken(live), "switching": None,
                    "window": proxy._server_window(b.name, attached.get(b.name, b.load_balancer), snap, table, cands, memo),
                    **_may(api, b.name)})
    return out


def _box_off(proxy, server, view: dict, wish) -> dict | None:
    """A server on a box the power panel switched off (box_power.py) and not serving: `box off`, who and when, and
    whether it comes back by itself — never `failed` for a node the shutdown killed. None otherwise."""
    power = getattr(proxy, "box_power", None)
    if power is None or view.get("state") == "running":
        return None
    for b in server.boxes:
        off = power.off(b.name)
        if off is not None:
            when = time.strftime("%H:%M", time.localtime(off["at"]))
            back = "starts again when it boots" if wish is not None and _wished_up(proxy, server.name) else "stays off"
            return {"name": "box off", "reason": f"{b.name} {off['action']} from the power panel at {when}"
                                                 f"{' by ' + off['by'] if off.get('by') else ''} — {back}",
                    "step": None, "percent": None}
    return None


def _wished_up(proxy, name: str) -> bool:
    run = getattr(proxy, "run", None)
    return bool(run is not None and run.wants_up(name))


#: The states a server has FAILED in (fleet_board.js FB_BAD): its loop's detail is then its reason on the board.
FAILED = ("failed", "stalled")
#: The most of a failed server's detail the board carries (it reads the node's own log, up to its 64 KiB tail): the
#: sentence and the line that matters fit; the rest is cut with an ellipsis, never sent.
REASON_MAX_CHARS = 300


def clamp(text: str, n: int = REASON_MAX_CHARS) -> str:
    """`text` at most `n` characters, an ellipsis where it was cut."""
    return text if len(text) <= n else text[:n] + "…"


def _failed_why(view: dict) -> str:
    """Why a failed server failed — its loop's detail (cluster.plan_local: the restart count, exit code and the node's
    own last error line); "" in any other state, whose state word is the whole story."""
    return clamp(str(view.get("detail") or "")) if view.get("state") in FAILED else ""


def _port(url: str) -> int | None:
    """The port of the url the gateway routes a server's requests to — a replica's details name it beside its box. None
    for a url that states none (its scheme's own)."""
    return urllib.parse.urlsplit(url).port


def _start(view: dict) -> dict:
    """A STARTING server's progress, as its loop reads the head's log (`loading`, cluster_startup.StartupProgress): the
    step in its words and, while a weight pass is counted, its percent — the board's pill reads "loading 25%". Any
    other state has no step: None, never the last start's leftovers."""
    loading = (view.get("loading") or {}) if view.get("state") == "starting" else {}
    return {"step": loading.get("phase") or None, "percent": loading.get("percent")}


def _may(api, name: str) -> dict:
    """`can_stop` / `can_remove`, each with its own reason when it cannot (servers_api `can_stop`, `can_remove`)."""
    out = {}
    for action, why in (("stop", api.can_stop(name)), ("remove", api.can_remove(name))):
        out[f"can_{action}"] = not why
        if why:
            out[f"{action}_reason"] = why
    return out


def _model(rows: dict, ref: str | None) -> dict:
    """`model_id` (its catalog ref, `<id>[@variant]`) and `model`, its display name (models.json `label`) — None where
    there is no ref or no row names it."""
    from vllm_lb.recipes import _value
    row = rows.get(ref.split("@")[0]) if ref else None
    return {"model_id": ref, "model": _value(row.get("label")) if row else None}


def _memory(view: dict, s) -> dict | None:
    """Box → GiB the run's own estimate says server `s` holds there (its loop's `memory` per box); None until every box
    has one."""
    boxes = view.get("boxes") or {}
    got = {b.name: ((boxes.get(b.name) or {}).get("memory") or {}).get("total_gib") for b in s.boxes}
    return got if all(v is not None for v in got.values()) else None


def _busy(backend) -> int | None:
    """Requests on a server now — the router's own measure (the engine's running, or what this gateway proxies to it,
    the larger) — None while no engine answers."""
    if backend is None or not backend.live:
        return None
    return max(backend.running, backend.inflight)
