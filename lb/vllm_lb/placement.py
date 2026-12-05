"""PLACEMENT — where a recipe dropped on a box group would run, and why it would not (the Fleet board, 2026-12-03).

A drop names a RECIPE (library/recipes/<model-id>/recipe.yml) and a GROUP (a lane: the boxes connected together), and may
name the BOX it landed on. Placement answers, without writing anything:

  target     the recipe target that fits the group (`fleet.target_fits`: its box count, each box's serving cards, the
             group's link among the links the target runs over) — the largest that fits; none → the tile's reason,
             "needs 2 linked <hardware type name> boxes", read from the target's hardware type file (no hardware name
             is written here)
  boxes      head first: the box it landed on leads, the group's others follow in the group's order; the head is where
             its API answers (its api_address on the group's api_port), where a checkpoint is fetched and where an
             image is built
  lit        whether the target can be placed at all (`recipes.unlit`: tested settings, a complete image pin, a source
             for every checkpoint role — "not available to install yet: …" otherwise) — a runtime state, never a refusal
  blockers   the candidate server priced by the run's ONE definition of a taken box (`ClusterRun.blockers_for`): who
             holds which box and why it may not be shared
  alerts     said, never a block: a one-host node measured beside it (tp-rank's start gate reads the box's free memory,
             the node's use in it — `fleet.measured_beside`), and the run's own alerts
  provision  what must reach the boxes before it can start, each with its bytes: each checkpoint of a store model
             not seen in the head's store yet (`download` onto the head, its size on disk; provision.py fetches it),
             and the image, PER BOX (`image_steps`; operator ruling 2026-12-03): every box runs it from its own docker,
             judged by the docker id of its tag, all holding the same id (a TP pair runs the same bits on each rank).
             The head: its docker holds it → nothing (a `store` of its archive into its images store when another box
             must be sent it); else its images store holds the archive → `load` from it; else `build` on the head
             (saved into its store after). Every other box whose docker lacks that id → `send` (the head's stored
             archive into its docker). A box never probed is `inventory` — never assumed to have it or to lack it. A
             step that would write past the fleet's `health.disk_full_pct` is `refused` naming the box, the dir and
             the percent.
  memory_gib what the server would hold on each of its boxes, GiB (memory_estimate.estimate_memory at the target's
             settings: weights, drafter, KV, overhead, budget, seats) — the board's "needs 28 GB"; None with
             `memory_reason` where the catalog cannot estimate it (never a guessed figure)
  reason     the one line the board shows on the lane and a POST answers 409 with — "" when it may start now (provision
             aside: a POST refuses that naming the phase until provisioning is built)

A TARGET MAY BE NAMED (`place(target=…)`): the board asks every target of a recipe on every place so it can grey each
box with that box's own reason (GET /lb/board `blocked`). A named target that is not the shape of the boxes is a
placement with `fits` false and the target's needs as its reason, never a refusal; a key the recipe lacks is a 404.

A BOX BOX SETUP HAS NOT PASSED is a blocker like a held one (`ClusterRun.unset_on`, box_setup.py): a Start would launch
a rank the gateway cannot label there, and the switch refuses it on the same gate — the board says it before the drop.

A STEP THAT NEEDS A HELD BOX IS REFUSED IN PLAIN WORDS (operator, 2026-12-03): a build runs on the head only while
nothing holds it — no declared server wanting it, no orphan, no broker engine running there (`ClusterRun.holders`) —
because a docker build on a unified-memory box under a running engine crashed that engine. A fetch or a verify goes on
beside the holders while their stated needs and the recipe's fit the box (`ClusterRun.prepare_problem`, operator
2026-12-04: a model that fits beside the others is never blocked). Otherwise: "<box> is busy with <holder> and is needed
to prepare this recipe" (and, for a fetch, the GiB that do not fit).

THE INVENTORY is inventory.py's (per box: the docker id of each tag, the image archive at its standard path in the
box's images store); this module only reads its record.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping

from vllm_lb import inventory as inv
from vllm_lb import topology
from vllm_lb.causes import Why, kind_of

#: The phases a provisioning step is said in (`Placement.provision[].phase`).
DOWNLOAD, BUILD, STORE, LOAD, SEND, INVENTORY = "download", "build", "store", "load", "send", "inventory"
#: A checkpoint found at its standard path in the head's store without its `.verified`: checked in place against its
#: revision's manifest and stamped — nothing downloaded (Phase A F2, 2026-12-04).
VERIFY = "verify"
#: The steps that touch the head (R7): a build, a fetch staged onto it, and a verify. A BUILD needs it WHOLE (a docker
#: build under a running engine crashed one, 2026-12-03): any holder refuses it. A fetch or a verify goes on beside the
#: holders while their stated needs and the recipe's fit the box (ClusterRun.prepare_problem; operator 2026-12-04).
HOLDS_HEAD = (DOWNLOAD, BUILD, VERIFY)
#: The phases the provisioning job carries out (provision.py); a step with `refused` never runs.
RUNNABLE = (VERIFY, DOWNLOAD, BUILD, STORE, LOAD, SEND)
GIB = 2 ** 30


class PlacementRefused(ValueError):
    """A placement asked of something that is not there (an unknown recipe, group or box), with its HTTP status."""

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(message)
        self.status, self.kind = status, kind


@dataclass(frozen=True)
class Placement:
    """Where recipe `recipe` dropped on group `group` would run (see the module)."""

    recipe: str
    group: str
    boxes: tuple[str, ...]
    target: str | None
    port: int | None
    reason: str
    lit: bool = False
    blockers: tuple[dict, ...] = ()
    alerts: tuple[str, ...] = ()
    provision: tuple[dict, ...] = field(default=())
    #: Whether the target is the shape of these boxes (`fleet.target_fits`); False only for a NAMED target that is not.
    fits: bool = True
    #: box → GiB the server would hold there (see the module); None with `memory_reason` where it cannot be said.
    memory_gib: Mapping[str, float] | None = None
    memory_reason: str = ""
    #: A SHARED place (explicit share, 2026-12-04): the box carries the broker's classic lane — {server, reason}: the
    #: classic server and the sentence the option says before its tick. Its Start writes `reserve: false`. None: not shared.
    shares: Mapping[str, str] | None = None

    @property
    def kind(self) -> str | None:
        """The machine kind of `reason` (causes.py) — None when it may start ("" reason)."""
        return kind_of(self.reason)

    @property
    def overridable(self) -> bool:
        """INFORM, NEVER REFUSE (inform.py): `reason` is one the operator may start past with `anyway` — a box other
        servers hold (each blocker names its server), or a build or fetch beside them — never a box not set up, a
        misfit, or a checkpoint that cannot be had."""
        return bool(self.lit and self.reason and self.kind == "box_busy"
                    and all(b.get("server") is not None for b in self.blockers))

    def view(self) -> dict:
        return {"group": self.group, "boxes": list(self.boxes), "target": self.target, "port": self.port,
                "lit": self.lit, "reason": self.reason, "kind": self.kind, "blockers": [dict(b) for b in self.blockers],
                "alerts": list(self.alerts), "provision": [dict(p) for p in self.provision],
                "memory_gib": None if self.memory_gib is None else dict(self.memory_gib),
                "memory_reason": self.memory_reason, "shares": None if self.shares is None else dict(self.shares),
                # what a Start here goes past (inform.py) — "" where nothing warns
                "warning": self.reason if self.overridable else ""}


def needs(recipe) -> str:
    """WHAT A RECIPE NEEDS OF A LANE, in the board's words — the shape of its first target with tested settings (the
    largest first), the hardware type's name read from its type file: "needs 2 linked <name> boxes"."""
    tested = sorted((t for t in recipe.targets.values() if t.settings is not None), key=lambda t: -t.boxes)
    if not tested:
        return Why("no tested settings for any hardware", "untested")
    return needs_target(tested[0])


def needs_target(t) -> str:
    """What one target needs of the boxes it is placed on, in the board's words (`needs`)."""
    from vllm_lb.hardware import types
    name = types()[t.type].name
    if t.boxes > 1:
        return Why(f"needs {t.boxes} linked {name} boxes", "no_fit")
    return Why(f"needs one {name} box" if t.cards_per_box == 1 else f"needs one box of {t.cards_per_box} {name} cards",
               "no_fit")


def why_not(t, boxes, group) -> str:
    """WHY TARGET `t` CANNOT RUN ON THESE BOXES (fleet Boxes, head first) of `group`, in the board's words — what
    ACTUALLY fails (Phase A F4/F1, 2026-12-04): a lane that has the boxes and cards the target needs, but whose cards
    are set not to serve, says that, naming them; one whose link the target does not run over says that
    (`target_fits`); only a lane that lacks the boxes or cards says what the target needs (`needs_target`)."""
    from vllm_lb.fleet import target_fits
    from vllm_lb.hardware import types
    carded = [b for b in boxes if sum(1 for c in b.cards if c.type.key == t.type) >= t.cards_per_box]
    if len(carded) < t.boxes:
        return needs_target(t)
    chosen = carded[:t.boxes]
    quiet = [b.name for b in chosen
             if sum(1 for c in b.serving_cards if c.type.key == t.type) < t.cards_per_box]
    if quiet:
        return Why(f"the {types()[t.type].name} card{'s' if len(quiet) > 1 or t.cards_per_box > 1 else ''} of "
                   f"{', '.join(quiet)} {'are' if len(quiet) > 1 else 'is'} set serves: false — set serves: true "
                   f"(boxes.<box>.cards in the fleet file) to run servers there", "no_fit")
    problem = target_fits(t, chosen, group)
    return Why(problem, "no_fit") if problem else needs_target(t)


def free_name(fleet, stem: str, taken_dirs=()) -> str:
    """The first of `stem`, `stem-2`, `stem-3`, … that names no server of `fleet` (engines and classic) and no state
    directory still under lb/state/servers/ (`taken_dirs`: an orphan's, or one a removal has not archived yet)."""
    taken = set(fleet.servers) | {b.name for b in fleet.backends.values()} | set(taken_dirs)
    n, name = 1, stem
    while name in taken:
        n += 1
        name = f"{stem}-{n}"
    return name


def candidate(fleet, name: str, recipe, target, boxes, group, load_balancer: str | None = None, *, catalog=None):
    """THE SERVER THE DROP WOULD WRITE, as the loader would read its entry — enough of a `fleet.Server` for the run to
    price (`ClusterRun.blockers_for`: its name, control, boxes, and a one-box node's launch, whose memory need decides
    whether it may share its box) before anything is written. A one-box target is a local node (control local) whose
    launch is its target's (fleet `recipe_launch`, the loader's own reading); two boxes are an ssh pair. The fleet
    write itself is read by the loader, the one validator. `catalog`: the model catalog (a one-box node's model)."""
    from vllm_lb.fleet import Rank, Server, _model, recipe_launch
    bs = tuple(fleet.boxes[b] for b in boxes)
    head = bs[0]
    ref = recipe.model + (f"@{target.variant}" if target.variant else "")
    common = dict(name=name, url=f"http://{head.api_address}:{group.api_port}",
                  ranks=tuple(Rank(box=b.name, interconnect=b.interconnect if target.boxes > 1 else None) for b in bs),
                  serving_cards=tuple(c for b in bs for c in b.serving_cards), boxes=bs, group=group.name,
                  load_balancer=load_balancer, recipe=recipe.model, target=target.key)
    if target.boxes > 1:
        return Server(control=topology.SSH, offers=(ref,), **common)
    model = _model(f"the drop of {recipe.model}", ref, catalog, store=True)
    launch, images, task, spoken = recipe_launch(f"the drop of {recipe.model}", recipe, target.key, model)
    return Server(control=topology.LOCAL, model=model, launch=launch, choices=(model,), images=images, task=task,
                  protocols=spoken, **common)


def _head_problem(fleet, group, boxes) -> str:
    """Why these boxes cannot carry an ssh server headed on the first — "" when they can: the fleet states what the
    gateway dials (the head's api_address, the group's api_port) and how it reaches each box (ssh)."""
    head = fleet.boxes[boxes[0]]
    if head.api_address is None:
        return Why(f"{head.name} cannot head a server: the fleet file states no api_address for it "
                   f"(boxes.{head.name}.api_address)", "box_unwired")
    if group.api_port is None:
        return Why(f"box_groups.{group.name} states no api_port, the port a server across it answers on", "box_unwired")
    for b in boxes:
        if fleet.boxes[b].ssh is None:
            return Why(f"{b} names no ssh: the gateway cannot reach it to start a rank there (boxes.{b}.ssh)",
                       "box_unwired")
    return ""


def image_of(recipe, target, pins_dir) -> tuple[str, inv.Item | None, str]:
    """The image tag the target runs (the image matrix: engine × build × the type's accelerator and platform), the item
    its archive is kept as (inventory.image_item: <engine>/<build>/<pin ref>/) and "" — or None and why when the build
    has no pin (every box's docker holding the tag needs none; building, storing or sending it does). ValueError when
    the matrix names no image for it (nothing to look for)."""
    from vllm_lb.hardware import types
    from vllm_lb.recipes import image_tag
    hw = types()[target.type]
    engine, build = recipe.engine_of(target), recipe.build_of(target)
    tag = image_tag(recipe, target)
    try:
        return tag, inv.image_item(engine, build, hw.accelerator.key, tag=tag, pins_dir=pins_dir), ""
    except ValueError as exc:
        return tag, None, Why(str(exc), "image_pin")


def _gib(n) -> str:
    return f"{n / GIB:.1f} GiB" if isinstance(n, int) else "size not known yet"


def _disk_refusal(fleet, inventory: inv.Inventory, box: str, directory: str | None, what: str) -> str:
    """Why writing `what` under `directory` on `box` is refused ("" when it may go): the fleet's one definition of a
    full disk (health.disk_full_pct, health.py) against the percent the box's last probe read there."""
    policy = fleet.health
    if policy is None:
        return Why(f"{what} writes to {box}'s disk, and the fleet file states no health.disk_full_pct — the bound "
                   f"such a write may fill it to", "no_disk_bound")
    if directory is None:
        return Why(f"{what} writes to {box}'s docker storage, whose dir its probe did not report", "disk_unmeasured")
    pct = inventory.disk(box, directory)
    if pct is None:
        return Why(f"{what} writes under {directory} on {box}, whose disk its probe did not measure", "disk_unmeasured")
    if pct >= policy.disk_full_pct:
        return Why(f"{box}'s disk under {directory} is {pct}% full (health.disk_full_pct {policy.disk_full_pct:g}): "
                   f"{what} is refused there", "disk_full")
    return ""


def image_steps(recipe, target, boxes, *, fleet, inventory: inv.Inventory, pins_dir) -> list[dict]:
    """THE IMAGE, PER BOX (see the module), head first — [] when every box's docker holds the same id. Read from the
    recorded inventory; provision.py's `ImageStep` probes, records and calls this again after every step."""
    head = boxes[0]
    try:
        tag, item, no_pin = image_of(recipe, target, pins_dir)
    except ValueError as exc:
        return [{"what": "image", "phase": BUILD, "box": head, "image": None, "item": None, "path": None,
                 "bytes": None, "why": str(exc), "refused": str(exc), "refused_kind": "no_image"}]

    def step(phase: str, box: str, bytes_=None, path=None, why="", refused="", source=None) -> dict:
        # `refused_kind`: the refusal's machine kind (causes.py), stated beside its sentence for the board's label;
        # `from`: the box whose images store a send reads (absent: the head's)
        refused = no_pin or refused
        return {"what": "image", "phase": phase, "box": box, "image": tag, "item": item.key if item else None,
                "path": path, "bytes": bytes_, "why": why, **({"from": source} if source else {}),
                **({"refused": refused, "refused_kind": kind_of(refused)} if refused else {})}

    def docker_root(b: str):
        report = inventory.report(b)[0]
        return report.docker_root if report is not None else None

    looks = {}
    for b in boxes:
        d, why = inventory.docker(b, tag)
        if why:
            return [step(INVENTORY, b, why=why)]
        looks[b] = d
    hd = looks[head]
    if hd is not None and all(looks[b] is not None and looks[b]["id"] == hd["id"] for b in boxes[1:]):
        return []                            # every docker holds the head's id: the archive is not asked about
    try:
        store = inv.store_dir(fleet, head, "images")
    except ValueError as exc:
        store = None
        no_store = exc.args[0] if isinstance(exc, inv.StoreMissing) else str(exc)
    if item is None:
        archive = inv.Presence(head, "", inv.ABSENT, None, why=no_pin)
    else:
        archive = inventory.presence(head, item)
    if store is not None and archive.state == inv.UNKNOWN:
        return [step(INVENTORY, head, why=archive.why)]
    stored = archive.held if archive.state == inv.PRESENT else None
    path = f"{store.rstrip('/')}/{item.rel}" if store is not None and item is not None else None
    out: list[dict] = []
    if hd is not None:
        want, size = hd["id"], hd.get("bytes")
    elif stored is not None:
        want, size = stored.get("id"), stored.get("bytes")
        out.append(step(LOAD, head, size, path, f"{head}'s docker lacks it; its images store keeps the archive",
                        _disk_refusal(fleet, inventory, head, docker_root(head),
                                      f"loading {tag} into {head}'s docker ({_gib(size)})")))
    else:
        source = _fleet_source(fleet, inventory, target, boxes, tag, item)
        if source is not None:
            # THE IMAGE COMES FROM THE FLEET (operator 2026-12-05): another box of this card type holds these bits —
            # its archive is sent to every box here (stored there first from its docker when it keeps none). Nothing
            # is built while a box has them, so nothing here is needed whole.
            src, held, archived, src_path = source
            want, size = held["id"], held.get("bytes")
            if not archived:
                try:
                    src_store = inv.store_dir(fleet, src, "images")
                except ValueError as exc:
                    src_store, why_store = None, str(exc)
                out.append(step(STORE, src, size, src_path, f"{src}'s docker holds it, its images store keeps no "
                                                            f"archive to send",
                                why_store if src_store is None else
                                _disk_refusal(fleet, inventory, src, src_store, f"storing {tag} in {src}'s images "
                                                                                f"store ({_gib(size)})")))
            for b in boxes:
                if looks[b] is None or looks[b]["id"] != want:
                    out.append(step(SEND, b, size, src_path, f"{b}'s docker lacks it; {src} holds it",
                                    _disk_refusal(fleet, inventory, b, docker_root(b),
                                                  f"sending {tag} into {b}'s docker ({_gib(size)})"), source=src))
            return out
        want, size = None, None
        refused = (no_store if store is None else
                   _disk_refusal(fleet, inventory, head, docker_root(head), f"a build of {tag} on {head}")
                   or _disk_refusal(fleet, inventory, head, store, f"storing {tag} in {head}'s images store"))
        out.append(step(BUILD, head, None, path, f"no box of the fleet holds it", refused))
    others = [b for b in boxes[1:] if looks[b] is None or want is None or looks[b]["id"] != want]
    if others and hd is not None and stored is None:
        out.append(step(STORE, head, size, path, f"{head}'s docker holds it, its images store keeps no archive to "
                                                 f"send the other boxes",
                        no_store if store is None else
                        _disk_refusal(fleet, inventory, head, store, f"storing {tag} in {head}'s images store "
                                                                     f"({_gib(size)})")))
    for b in others:
        why = (f"{b}'s docker lacks it" if looks[b] is None else f"{b}'s docker holds another id under the tag "
               f"({looks[b]['id'][:19]}, not {want[:19] if want else 'the one built'})")
        s = step(SEND, b, size, path, why, _disk_refusal(fleet, inventory, b, docker_root(b),
                                                         f"sending {tag} into {b}'s docker ({_gib(size)})"))
        if looks[b] is not None and want:
            # the same tag built on that box too is another image: the send REPLACES it — said before the drop (F5)
            s["replaces"] = looks[b]["id"]
            s["replaces_said"] = (f"{b} holds another build of {tag} ({_short(looks[b]['id'])}) — replaced by "
                                  f"{head}'s ({_short(want)})")
        out.append(s)
    return out


def source_boxes(fleet, target, boxes) -> list[str]:
    """The fleet's OTHER boxes a recipe's image may come from: those with a serving card of the target's type (the
    same accelerator, so the same bits run there), in the fleet's order."""
    return [b for b, box in fleet.boxes.items() if b not in boxes
            and any(c.type.key == target.type for c in box.serving_cards)]


def _fleet_source(fleet, inventory: inv.Inventory, target, boxes, tag: str, item):
    """(box, {id, bytes}, archived, archive path) — the first other box (`source_boxes`) whose images store keeps the
    archive, else whose docker holds `tag` — or None. A box never looked at, or not answering, is no source."""
    found = None
    for b in source_boxes(fleet, target, boxes):
        d, why = inventory.docker(b, tag)
        try:
            src_store = inv.store_dir(fleet, b, "images")
        except ValueError:
            src_store = None
        path = f"{src_store.rstrip('/')}/{item.rel}" if src_store is not None and item is not None else None
        pres = inventory.presence(b, item) if item is not None else None
        if pres is not None and pres.state == inv.PRESENT and pres.held:
            return b, {"id": pres.held.get("id"), "bytes": pres.held.get("bytes")}, True, path
        if found is None and not why and d is not None:
            found = (b, d, False, path)
    return found


def _short(image_id: str) -> str:
    """A docker id as people compare them: the algorithm and its first 12 hex."""
    algo, _, hexed = image_id.partition(":")
    return f"{algo}:{hexed[:12]}" if hexed else image_id[:12]


def provision(recipe, target, boxes, *, fleet, catalog, inventory: inv.Inventory, pins_dir,
              seen=None) -> list[dict]:
    """WHAT MUST REACH THESE BOXES FIRST (see the module), head first — [] when the checkpoint is staged and every box
    holds the image. A STORE MODEL (catalog.ModelSpec.in_store) needs a `download` per checkpoint its target needs
    (provision.items) that provisioning has not seen whole in the head's store (`seen(box, hub_path)`; None: nothing
    seen yet — the job asks the box first, and fetches only what is missing). A model staged by hand needs none."""
    from vllm_lb.catalog import _library, library_sources
    from vllm_lb.provision import StepFailed, items
    from vllm_lb.recipes import _value
    head = boxes[0]
    out: list[dict] = []
    spec = catalog.get(recipe.model)
    if spec is not None and spec.in_store:
        row = next((m for m in _library("models.json", "models") if m.get("id") == recipe.model), {})
        size = _value(row.get("size_gib"))
        try:
            needed = items(recipe, target, library_sources()[recipe.model])
        except StepFailed:
            needed = []
        for item in needed:
            if seen is not None and seen(head, item.source.hub_path):
                continue
            # what the head's store was last seen holding at the standard path (servers_api.look_at asks it)
            held = inventory.presence(head, inv.model_item(item.source))
            if held.state == inv.PRESENT:
                continue
            if held.state == inv.UNSTAMPED:
                out.append({"what": item.role, "phase": VERIFY, "box": head, "source": item.source.key,
                            "bytes": None, "path": held.path,
                            "why": f"{held.path} on {head} is there without .verified — checked in place against "
                                   f"{item.source.key}'s manifest and stamped; nothing is downloaded"})
                continue
            if held.state == inv.FOREIGN:
                refused = Why(f"{held.why} — move it away (or point boxes.{head}.storage.models at a store that holds "
                              f"{item.source.key})", "store_foreign")
                out.append({"what": item.role, "phase": VERIFY, "box": head, "source": item.source.key,
                            "bytes": None, "path": held.path, "why": held.why,
                            "refused": refused, "refused_kind": "store_foreign"})
                continue
            out.append({"what": item.role, "phase": DOWNLOAD, "box": head, "source": item.source.key,
                        "bytes": (int(size * GIB) if item.role == "weights" and isinstance(size, (int, float))
                                  else None),
                        "why": f"not seen in {head}'s store yet — the drop checks there first, and fetches "
                               f"{item.source.key} only if it is missing"})
    else:
        out += staged_steps(recipe, target, head, fleet=fleet, spec=spec, inventory=inventory)
    return out + image_steps(recipe, target, boxes, fleet=fleet, inventory=inventory, pins_dir=pins_dir)


def staged_steps(recipe, target, head: str, *, fleet, spec, inventory: inv.Inventory) -> list[dict]:
    """A ONE-BOX NODE OF A HAND-STAGED MODEL mounts its box's models store at the folders the fleet names
    (`checkpoints.<id>`): each is looked for there (the probe's record, servers_api.look_at) before the place says
    nothing is needed first (the live run, 2026-12-04: no steps were said, and the node found no weights).

      seen there (any stamp, or none)        nothing — never written into
      never asked about                      an `inventory` step: the Start asks the box first (look_at)
      missing, its source pinned             a `download` from that source INTO that folder (provision.ModelStep)
      missing, nothing pinned to fetch       refused, naming checkpoints.<id>.<key> and the box — never a substitute
      the box could not be asked             refused, naming the box — never "fits"

    Each step carries `staged` (its folder); `place` turns a refused one into the place's reason."""
    from vllm_lb.catalog import _library, library_sources
    from vllm_lb.provision import pinned_source, staged
    from vllm_lb.recipes import _value
    rels = staged(recipe, target, spec)
    if not rels:
        return []
    mid = recipe.model
    try:
        root = inv.store_dir(fleet, head, inv.MODEL).rstrip("/")
    except ValueError as exc:
        return [{"what": "weights", "phase": INVENTORY, "box": head, "path": None, "bytes": None, "staged": rels[0][1],
                 "why": str(exc), "refused": exc.args[0] if exc.args else str(exc),
                 "refused_kind": kind_of(exc.args[0]) if exc.args else None}]
    report, _ = inventory.report(head)
    row = next((m for m in _library("models.json", "models") if m.get("id") == mid), {})
    size = _value(row.get("size_gib"))
    out = []
    for role, rel, key in rels:
        item = inv.staged_item(rel)
        path = f"{root}/{rel}"
        named = f"checkpoints.{mid}.{key} ({rel})"
        rec = report.items.get(item.key) if report is not None else None
        base = {"what": role, "box": head, "path": path, "staged": rel, "bytes": None}
        if rec is None:
            out.append({**base, "phase": INVENTORY, "why": f"{head} was never asked whether it holds {named} at {path} "
                                                           f"— the Start asks it first"})
        elif rec.state in (inv.PRESENT, inv.UNSTAMPED, inv.FOREIGN):
            continue        # there: a hand-staged folder is the operator's — its stamp, if any, is not ours to judge
        elif rec.state == inv.UNKNOWN:
            refused = Why(f"{head} could not be asked whether it holds {named} at {path}: {rec.why}", "unreachable",
                          head)
            out.append({**base, "phase": INVENTORY, "why": str(refused), "refused": refused,
                        "refused_kind": "unreachable"})
        else:
            src = pinned_source(library_sources().get(mid), role)
            if src is None:
                refused = Why(f"{named} is not on {head} at {path}, and the library pins no source to fetch it from "
                              f"— stage it there, then start again", "no_source", head)
                out.append({**base, "phase": DOWNLOAD, "why": str(refused), "refused": refused,
                            "refused_kind": "no_source"})
            else:
                out.append({**base, "phase": DOWNLOAD, "source": src.key,
                            "bytes": int(size * GIB) if role == "weights" and isinstance(size, (int, float)) else None,
                            "why": f"{named} is not on {head} at {path}: fetched from {src.key} into that folder"})
    return out


def memory(server, recipe, target, catalog) -> tuple[dict[str, float] | None, str]:
    """WHAT `server` WOULD HOLD ON EACH OF ITS BOXES at `target`'s settings, GiB (head first) — or (None, why). The
    estimate the switch's own gate is written from (memory_estimate.estimate_memory) over the catalog's launch profile
    of the model (which the catalog assembles from the target: recipes.profile_settings); the prefill budget the launch
    resolves — the profile's, else the target's, none where the engine refuses it. What the box has free is not asked:
    `total_gib` does not depend on it."""
    from vllm_lb.catalog import CLUSTER_MODE, RANK_ROLES
    from vllm_lb.memory_estimate import estimate_memory
    if server.control == topology.LOCAL:
        # A ONE-BOX NODE holds what its engine's own memory model says of its launch (fleet.NodeEngine.pool_gib: a
        # TensorFold node its pinned pool plus its measured engine memory) — the figure its box's share is judged by.
        from vllm_lb.fleet import ENGINES
        try:
            gib = ENGINES[server.launch.engine].pool_gib(server.model, server.serving_cards[0].type, server.launch)
        except ValueError as exc:
            return None, str(exc)
        return {server.boxes[0].name: round(gib, 1)}, ""
    s = target.settings or {}
    spec = catalog.get(server.offers[0])
    profile = spec.profile(CLUSTER_MODE) if spec is not None else None
    if profile is None:
        return None, (f"{server.offers[0]} is not staged here: its memory cannot be estimated"
                      if spec is None else f"{server.offers[0]} has no cluster launch profile to estimate")
    budget = (None if "max_num_batched_tokens" in profile.refuses
              else profile.prefill_budget if profile.prefill_budget is not None else s.get("max_num_batched_tokens"))
    out = {}
    for i, b in enumerate(server.boxes):
        try:
            est = estimate_memory(spec, box=b.name, role=RANK_ROLES[min(i, len(RANK_ROLES) - 1)],
                                  max_num_seqs=s["max_num_seqs"], max_model_len=s["max_model_len"], tp=target.tp,
                                  available_gib=None, floor_gib=0.0, margin_gib=0.0, max_num_batched_tokens=budget,
                                  kv_cache_memory=s.get("kv_cache_memory"), kv_cache_dtype=s.get("kv_cache_dtype"))
        except (ValueError, KeyError) as exc:
            return None, str(exc)
        out[b.name] = round(est.total_gib, 1)
    return out, ""


def place(run, recipe_id: str, group: str, box: str | None = None, *, catalog, inventory: inv.Inventory,
          pins_dir, name: str | None = None, target: str | None = None, seen=None, share: bool = False) -> Placement:
    """WHERE `recipe_id` DROPPED ON `group` (on `box`, when named) WOULD RUN (see the module), priced against `run`
    (cluster_run.ClusterRun). `name`: the name the candidate would be written under (a free one when None). `target`:
    the target to place (see the module); None = the largest that fits. `share`: the place may share a box with the
    broker's classic lane there, the server written `reserve: false` (the board offers it saying so; a Start carries it
    only from such a row) — without it such a box is refused (config.lane_clash).
    PlacementRefused 404 for an unknown recipe, group, box or target; 503 for a gateway with no fleet file."""
    from vllm_lb import recipes
    from vllm_lb.catalog import library_sources
    from vllm_lb.fleet import measured_beside, target_fits
    fleet = run.cfg.fleet
    if fleet is None:
        raise PlacementRefused(503, "no_fleet", "this gateway has no fleet file (LB_FLEET names none)")
    lib = recipes.library()
    recipe = lib.get(recipe_id) if isinstance(recipe_id, str) else None
    if recipe is None or not recipe.startable:
        raise PlacementRefused(404, "recipe_unknown", f"no recipe {recipe_id!r} a server can be started from: the "
                                                      f"library has {', '.join(n for n, r in lib.items() if r.startable)}")
    g = fleet.box_groups.get(group) if isinstance(group, str) else None
    if g is None:
        raise PlacementRefused(404, "group_unknown", f"no box group {group!r}: the fleet has "
                                                     f"{', '.join(fleet.box_groups)}")
    if box is not None and box not in g.boxes:
        raise PlacementRefused(404, "box_unknown", f"box {box!r} is not in box group {g.name} "
                                                   f"({', '.join(g.boxes)})")
    order = ((box,) + tuple(b for b in g.boxes if b != box)) if box is not None else tuple(g.boxes)
    if target is not None:
        if target not in recipe.targets:
            raise PlacementRefused(404, "target_unknown", f"{recipe.model} has no target {target!r}: its targets are "
                                                          f"{', '.join(recipe.targets)}")
        named = recipe.targets[target]
        if named.boxes > len(order) or target_fits(named, [fleet.boxes[b] for b in order[:named.boxes]], g):
            return Placement(recipe.model, g.name, order[:named.boxes], named.key, None,
                             why_not(named, [fleet.boxes[b] for b in order], g),
                             fits=False)
        fitting = [named]
    else:
        fitting = sorted((t for t in recipe.targets.values() if t.boxes <= len(order)
                          and not target_fits(t, [fleet.boxes[b] for b in order[:t.boxes]], g)),
                         key=lambda t: -t.boxes)
    if not fitting:
        tested = sorted((t for t in recipe.targets.values() if t.settings is not None), key=lambda t: -t.boxes)
        return Placement(recipe.model, g.name, order, None, None,
                         why_not(tested[0], [fleet.boxes[b] for b in order], g) if tested else needs(recipe),
                         fits=False)
    target = fitting[0]
    boxes = order[:target.boxes]
    port = g.api_port
    why = (recipes.unlit(recipe, target, sources=library_sources()[recipe.model], pins_dir=str(pins_dir))
           or _head_problem(fleet, g, boxes))
    if why:
        return Placement(recipe.model, g.name, boxes, target.key, port, why)
    taken_dirs = os.listdir(_servers_dir(run)) if os.path.isdir(_servers_dir(run)) else ()
    try:
        server = candidate(fleet, name or free_name(fleet, recipe.name, taken_dirs), recipe, target, boxes, g,
                           catalog=catalog)
    except ValueError as exc:
        # The loader's own reading of the server it would write refuses it (a one-box node's launch: its model not
        # launchable here, a figure past the model's limits): said on the tile, never a 500.
        return Placement(recipe.model, g.name, boxes, target.key, port, str(exc))
    # The broker's lane on a box (config.lane_clash): a classic server there leaves no room for a node that reserves it —
    # the loader would refuse the fleet the Start writes. Said on the tile and at the Start, never as a 500.
    from vllm_lb.config import lane_clash
    from vllm_lb.fleet import CONTROLS
    clash = lane_clash(fleet, server.name, server.control, CONTROLS[server.control].reserves, boxes)
    if clash and not share:
        return Placement(recipe.model, g.name, boxes, target.key, port, Why(
            f"{clash.text} — remove servers.{clash.server} to start a recipe here", "box_busy", clash.box))
    shares = None if not clash else {"server": clash.server, "reason": (
        f"{clash.box} shares the box with {clash.server} (control: broker): this server is written with reserve: false, "
        f"so the broker is not asked for {clash.box} — {clash.server} may take requests on it beside this server")}
    gib, gib_why = memory(server, recipe, target, catalog)
    with run.lock:
        unset = run.unset_on(tuple((b.name, b.ssh or "") for b in server.boxes))
        found = run.blockers_for(server) + unset
        beside = [f"box {b} runs {c.name} beside it — its start measures the box's free memory (tp-rank's gate), "
                  f"{c.name}'s use in it" for c in run.cfg.clusters for b in boxes
                  if any(h.box == b for h in c.hosts) and measured_beside(server.control, c.control)
                  and run.holding(c.name)]
        steps = provision(recipe, target, boxes, fleet=fleet, catalog=catalog, inventory=inventory, pins_dir=pins_dir,
                          seen=seen)
        # A BUILD needs the head whole (`holders`); a fetch or verify only room beside its holders (prepare_problem)
        busy = run.holders(boxes[0]) if any(s["phase"] == BUILD for s in steps) else []
        prep_why = ("" if busy or not any(s["phase"] in HOLDS_HEAD for s in steps)
                    else run.prepare_problem(boxes[0], server.name, server))
    # a hand-staged checkpoint that cannot be had (nothing pinned to fetch it, or its box not answering): the place's
    # reason, on its row — never a place that says it fits
    no_stage = next((s["refused"] for s in steps if s.get("staged") is not None and s.get("refused")), None)
    if no_stage:
        return Placement(recipe.model, g.name, boxes, target.key, port, no_stage, True, (), (), tuple(steps),
                         memory_gib=gib, memory_reason=gib_why, shares=shares)
    blockers = tuple(b for b in found if not b.get("alert"))
    alerts = tuple(b["reason"] for b in found if b.get("alert")) + tuple(beside)
    # the first blocker's kind: a box box setup has not passed (unset_on) is box_setup, one held by anything is box_busy
    first_setup = any(blockers[0] is u for u in unset) if blockers else False
    reason = (Why(_held_words(blockers), "box_setup" if first_setup else "box_busy")
              if blockers
              else Why(build_held(boxes[0], busy), "box_busy")
              if busy else Why(prep_why, "box_busy") if prep_why else "")
    return Placement(recipe.model, g.name, boxes, target.key, port, reason, True, blockers, alerts, tuple(steps),
                     memory_gib=gib, memory_reason=gib_why, shares=shares)


def build_held(box: str, held) -> str:
    """WHY A BUILD CANNOT RUN: the box lacks the recipe's image, a build makes it there and needs the box whole, and a
    server holds it — said in those words, so the board never blames the holder alone for a missing image (2026-12-05)."""
    return (f"{box} has no image for this recipe: it is built there, which needs the box whole — it is busy with "
            f"{', '.join(held)}")


def _held_words(blockers) -> str:
    """THE BOARD'S SENTENCE FOR A HELD PLACE (Phase A F4, 2026-12-04): the boxes a server holds, named with it and what
    to do — "node-1 and node-2 run pair — stop it or move it to start here" — one clause per holder, in the order met;
    a blocker that names no server (box setup, an unlabeled rank) keeps its own sentence. Each blocker's full sentence
    stays in `blockers`."""
    order: list = []
    boxes: dict = {}
    whys: dict = {}
    for b in blockers:
        key = b.get("server") or ("", b["reason"])
        if key not in boxes:
            order.append(key)
            boxes[key] = []
            # the memory that does not fit (ClusterRun.blockers_for: "box X is held by server Y: <why>"), said with it
            head, sep, why = b["reason"].partition(": ")
            whys[key] = why if sep and head.startswith(f"box {b['box']} is held by") else ""
        if b["box"] not in boxes[key]:
            boxes[key].append(b["box"])
    said = []
    for key in order:
        if isinstance(key, tuple):
            said.append(key[1])
            continue
        on = boxes[key]
        said.append(f"{', '.join(on[:-1]) + ' and ' + on[-1] if len(on) > 1 else on[0]} "
                    f"run{'' if len(on) > 1 else 's'} {key} — stop it or move it to start here"
                    + (f" ({whys[key]})" if whys[key] else ""))
    return "; ".join(said)


def _servers_dir(run) -> str:
    from vllm_lb.cluster_run import _servers_dir as servers_dir
    return servers_dir(run.cfg)
