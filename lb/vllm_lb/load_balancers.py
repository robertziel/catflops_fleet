"""LOAD BALANCERS — the gateway's routes, and the ONE resolver of "who may answer this request"
(docs/design/load-balancers.md).

The gateway is one port. Behind it:

  LoadBalancer   a named ROUTE of one task (chat | transcription): the `names` it claims beyond what its servers
                 serve (exact, or `prefix*`), whether it is its task's `default` (takes a request naming no model, or
                 a name nothing claims), and `loose` — the ORDER such a request walks its servers in, or None: refuse.
                 An entry is one server, or SEVERAL walked as one (`[[a, b], c]`: a and b beside each other — depth
                 decides between them — then c).
  Server         one engine behind one URL, attached to ONE load balancer or to none (declared, started, benchmarked,
                 never routed). What routing knows of it: its task, its declared model (`ref`, `<id>[@variant]` — two
                 servers declaring the same one answer as one) and the names it CAN run (`can_run`).
  Table          every load balancer and server of a deployment, and every model it declares (`models`). `check`
                 holds its invariants — at load and on every edit, one validator.

A request is NAMED — its model is served live by an attached server of its task — or LOOSE: everything else.
`resolve` is pure (a table and what each server serves now → a `Route`), in this order:

  1  a served name            exactly the servers serving it, whatever their load balancers; none answering the
                              request's protocol → `protocol_not_served`, naming the path that works
                              (a live server running an unknown variant of it, or an `exact` turn nobody serves →
                              `model_not_served`)
  2  a claimed name           LOOSE on the load balancer claiming it
  3  a name the fleet KNOWS,  REFUSED `model_not_served`, naming each server that knows it and what would make it
     unserved                 answer (start it; attach it), or that no server can run it, or that the row has no such
                              variant. Never walked loose: another model answering under that name is a substitution
  4  anything else            LOOSE on the task's default load balancer; load balancers but no default →
                              `model_required`; no load balancer of the task → nobody (the caller says so)
  5  LOOSE on L               `loose: refuse` → `model_required`. Else L's TAGGED DEFAULT MODEL (default_model.py, the
                              operator's runtime tag, `tags`) where an attached server serving it is READY and answers
                              the protocol (`default: tagged`); else the FIRST listed server that is READY takes it,
                              with every server of L declaring the same model (`default: substitute` under a tag,
                              `rule` with none — the substitution the operator chose, said on every answer). None
                              ready → the tagged model's servers, then every listed one, are offered to WAIT for. A
                              server not answering the protocol is skipped, and said.

THE `default` ALIAS (default_model.ALIAS) is a request naming no model: a strict client that validates `model` against
/v1/models names it (it is listed there) and reaches exactly what an unnamed request reaches.

NO FALLBACK: a server outside the list is never used and the gateway reorders nothing. A list of one is the single
default of before; a longer one is the operator's own order, written down.

This module knows no Backend, no Config and no engine: `router.py` builds the `Candidate`s from a snapshot and maps a
Route's server names back; `fleet.py` builds the Table.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from vllm_lb import protocols as protocol_words

NAMED, LOOSE = "named", "loose"
#: The tasks a load balancer may route (catalog.TASKS, by their protocols).
TASKS = tuple(protocol_words.OF_TASK)
#: The tasks whose requests carry a `model` that is only a LABEL: OpenAI's audio clients send a fixed `whisper-1`, so a
#: name no transcription server serves goes loose to the load balancer's default, even a chat model's. Every other task
#: names a model it means (a probability from THAT decision model, a chat model's answer): a name of another task's is
#: refused, 400 (`Route.wrong_task`).
NAME_IS_A_LABEL = frozenset({"transcription"})
#: The task whose servers hold one context window per load balancer (lb_window.py): a conversation is spread over them.
CHAT = "chat"
#: A claimed name: an exact model name, or a prefix ending in ONE trailing `*`.
_NAME = re.compile(r"[^\s*]+\*?")
#: THE DEFAULT ALIAS: the model id a client names for "this gateway's default" (default_model.py) — listed in /v1/models
#: as its own entry so a client validating `model` against the listing may send it; resolved as a request naming no
#: model. A model id, so a server serving a model literally named `default` is shadowed by it (reserved).
ALIAS = "default"
#: The model every classic server of a deployment declares: they answer as one (`derived`).
CLASSIC_REF = "classic"


@dataclass(frozen=True)
class LoadBalancer:
    name: str
    task: str
    default: bool
    #: Names it claims beyond what its servers serve: exact, or `prefix*`.
    names: tuple[str, ...] = ()
    #: The order a loose request walks its servers in — each entry the servers walked AS ONE (a 1-tuple for one
    #: server; a bare name is taken as one); None = refuse (`loose: refuse`).
    loose: tuple[tuple[str, ...], ...] | None = ()
    #: ITS OWN ENDPOINT: the TCP port the gateway listens on for this load balancer alone — a request
    #: arriving there is routed through it and nothing else (`resolve(..., lb=)`). None = no endpoint (`port: none`):
    #: it is reached only through the gateway's main port, by the model a request names.
    port: int | None = None

    def __post_init__(self) -> None:
        if self.loose is not None:
            object.__setattr__(self, "loose", tuple((e,) if isinstance(e, str) else tuple(e) for e in self.loose))

    @property
    def listed(self) -> tuple[str, ...]:
        """Every server `loose` lists, in order."""
        return tuple(n for entry in self.loose or () for n in entry)

    def claims(self, model: str | None) -> bool:
        return model is not None and any(
            model.startswith(n[:-1]) if n.endswith("*") else model == n for n in self.names)

    def view(self) -> dict:
        return {"name": self.name, "task": self.task, "default": self.default, "names": list(self.names),
                "loose": None if self.loose is None else [e[0] if len(e) == 1 else list(e) for e in self.loose],
                "port": self.port}


@dataclass(frozen=True)
class Server:
    """What routing knows of one server."""

    name: str
    task: str
    #: The load balancer it is attached to; None = detached: no request reaches it.
    load_balancer: str | None
    #: Its declared model (`<catalog id>[@variant]`); None = its Start names it (it is nobody's replica).
    ref: str | None = None
    #: Every name it can run, by id and served name.
    can_run: frozenset[str] = frozenset()
    #: The recipe it runs, by its base (every version of a recipe is one: `model_key`); None for a server written by hand.
    recipe: str | None = None


@dataclass(frozen=True)
class Table:
    load_balancers: Mapping[str, LoadBalancer]
    servers: Mapping[str, Server]
    #: Every model name this deployment declares — the servers' and the catalog's launchable rows.
    models: frozenset[str] = frozenset()

    def of_task(self, task: str) -> list[LoadBalancer]:
        return [lb for lb in self.load_balancers.values() if lb.task == task]

    def default_for(self, task: str) -> LoadBalancer | None:
        return next((lb for lb in self.of_task(task) if lb.default), None)

    def attached(self, lb: str) -> list[Server]:
        return [s for s in self.servers.values() if s.load_balancer == lb]

    def group(self, lb: LoadBalancer, entry: tuple[str, ...]) -> tuple[str, ...]:
        """The servers of one `loose` entry and every server attached to `lb` declaring the same model as one of
        them: they answer as one."""
        refs = {self.servers[n].ref for n in entry if n in self.servers} - {None}
        return (*entry, *(s.name for s in self.attached(lb.name) if s.ref in refs and s.name not in entry))


@dataclass(frozen=True)
class Candidate:
    """One server as a request finds it: what it serves now (its /v1/models), whether it is `live`, whether it is
    READY to take a request (live, and held where something holds it), and the protocols it states (None: none
    stated — never filtered; (): stated per model, and none for the model it serves now — it answers no protocol)."""

    server: str
    served: tuple[str, ...]
    live: bool
    ready: bool
    protocols: tuple[str, ...] | None = None
    #: What it serves now AS THE FLEET NAMES IT: the catalog row's ref with the variant it runs — `<id>` is the base
    #: weights, `<id>@uncensored` the twin; a request naming one names what it serves (`serves`).
    rows: tuple[str, ...] = ()
    #: The build it runs (an image, a build of the image matrix) — for a refusal's words; None: nothing states it.
    build: str | None = None
    #: The catalog rows (by id) it serves an UNKNOWN VARIANT of: neither `<id>` nor `<id>@<variant>` is its name —
    #: a request naming one is refused saying so, never routed on a guess.
    unknown: tuple[str, ...] = ()
    #: A LAUNCH IN FLIGHT on a server that is down: the names of the model being brought up (its ref, its served
    #: name). While there is one, THOSE are its names — a turn naming that model waits for it, and the names it
    #: listed before (another model's) are nobody's.
    coming: tuple[str, ...] = ()
    #: THE WINDOW IT SERVES NOW (its /v1/models `max_model_len`, served_window.py): None = not determinable. A live
    #: server whose window is not its load balancer's ESTABLISHED one (`established`) is not routed to by it.
    window: int | None = None
    #: WHEN ITS ENGINE STARTED (epoch s): its own process start off /metrics (`process_start_time_seconds`), else the
    #: start its server's view records (the pair's head container, an observed node's engine) — a fact of the server,
    #: so a probe that misses once or a gateway restart never reorders it; None = no start known (sorted after every
    #: known one, then by name). Lower = longer serving: what makes a (load balancer, model)'s window the incumbents'.
    since: float | None = None
    #: WHY ITS WINDOW IS UNKNOWN (served_window.py `window_why`) — said wherever the unknown window holds it out.
    window_why: str = ""
    #: A CLASSIC SERVER (control: broker): its window is its external owner's — it never establishes a load
    #: balancer's window (an owner relaunching it at another size must not move the window under every replica).
    broker: bool = False
    #: THE MODEL IT SERVES, canonical (router: its catalog row's id, else the catalog row its served name is, else that
    #: name) — the key its (load balancer, model) window is recorded under; None = nothing served.
    model: str | None = None
    #: OBSERVED by this gateway's run — probed at least once (Backend.last_probe_at). False right after a boot: what it
    #: serves is not known yet, so the window keeper never reads its silence as "gone" (lb_window.reconcile).
    probed: bool = True

    def serves(self, model: str | None) -> bool:
        """THE ONE NAME RESOLUTION: is `model` this server's — one of the names its /v1/models lists (its last word,
        where it is down: a turn naming it waits for it), or the ref (`<id>[@variant]`) of the row it serves, exactly
        as it runs it? Down with a launch in flight: the model that launch brings up, and no other."""
        if model is None:
            return False
        if self.coming and not self.live:
            return model in self.coming
        return model in self.served or model in self.rows or model in self.coming

    def awaits(self, model: str | None) -> bool:
        """Is `model` this server's only as THE LAUNCH IN FLIGHT while it still answers as another model (a
        switch's drain)? Then a turn naming it waits for that launch — it is never sent here now."""
        return self.live and model in self.coming and not (model in self.served or model in self.rows)

    @property
    def names(self) -> frozenset[str]:
        """Every name of the model this server holds now: what it answers as while live (a launch in flight is not
        yet its model), the launch's while down with one."""
        return frozenset(self.coming if self.coming and not self.live else (*self.served, *self.rows))


@dataclass(frozen=True)
class Route:
    """`resolve`'s answer: the servers the request may go to, or why none (`error`: "" | `protocol_not_served` |
    `model_not_served` | `model_required` | — on a load balancer's own port (`resolve(..., lb=)`) —
    `task_not_served` | `load_balancer_unknown`, with its `message`)."""

    kind: str
    load_balancer: str | None
    servers: tuple[str, ...] = ()
    error: str = ""
    message: str = ""
    #: LOOSE with nobody ready: `servers` are the listed ones a request may wait for. NAMED: the model is being
    #: launched on `servers`, which still answer as another — the turn waits, nothing is sent now.
    waiting: bool = False
    #: Listed servers left out because they do not answer the request's protocol.
    skipped: tuple[str, ...] = field(default=())
    #: A LOOSE route that found a server: WHICH DEFAULT took it — `tagged` (its load balancer's tagged model),
    #: `substitute` (tagged, and that model offline: the first ready server of the loose order), `rule` (no tag: the
    #: loose order) or `tag_unreadable` (the tag file could not be read: the loose order, said). "" for a named route, a refusal and a wait. The response says it (default_model.header).
    default: str = ""
    #: The load balancer's tagged default model on a LOOSE route (None: no tag) — what a substitute stands in for.
    tagged: str | None = None
    #: A `model_not_served` refusal of a model that IS served — by servers of ANOTHER task (a chat model named on
    #: /v1/systemone): the tasks it answers. The request is malformed for that model, not early for it, so the gateway
    #: answers 400 (`task_not_served`), where a model nobody serves yet is a 503 that may be retried. Empty elsewhere;
    #: never set on a load balancer's own port, which tells a client nothing of what else the gateway serves.
    wrong_task: tuple[str, ...] = ()


def _overlap(a: str, b: str) -> bool:
    """Do two claimed names claim a common model name?"""
    pa, pb = a.rstrip("*"), b.rstrip("*")
    if a.endswith("*") and b.endswith("*"):
        return pa.startswith(pb) or pb.startswith(pa)
    if a.endswith("*"):
        return pb.startswith(pa)
    if b.endswith("*"):
        return pa.startswith(pb)
    return a == b


def check(table: Table, source: str = "load balancers") -> Table:
    """`table`, or ValueError naming the first invariant it breaks (docs/design/load-balancers.md §2)."""
    lbs = table.load_balancers
    for lb in lbs.values():
        if lb.task not in TASKS:
            raise ValueError(f"{source}: load_balancers.{lb.name}.task {lb.task!r} is no task: {', '.join(TASKS)}")
    for s in table.servers.values():
        w = f"{source}: servers.{s.name}"
        if s.load_balancer is None:
            continue
        lb = lbs.get(s.load_balancer)
        if lb is None:
            raise ValueError(f"{w}.load_balancer {s.load_balancer!r} is no load balancer of this fleet: "
                             f"{', '.join(lbs) or 'it declares none'} — or `none` for a server no request reaches")
        if lb.task != s.task:
            raise ValueError(f"{w} serves {s.task}, and load balancer {lb.name} routes {lb.task}: a load balancer "
                             f"routes one task")
    for lb in lbs.values():
        w = f"{source}: load_balancers.{lb.name}"
        for n in lb.names:
            if not isinstance(n, str) or not _NAME.fullmatch(n) or n == "*":
                raise ValueError(f"{w}.names: {n!r} is no claimed name — an exact model name, or `prefix*` (one "
                                 f"trailing star after at least one character)")
        if len(set(lb.names)) != len(lb.names):
            raise ValueError(f"{w}.names lists a name twice")
        for entry in lb.listed:
            s = table.servers.get(entry)
            if s is None:
                raise ValueError(f"{w}.loose: {entry!r} is no server of this fleet")
            if s.load_balancer != lb.name:
                raise ValueError(f"{w}.loose lists {entry}, which is attached to "
                                 f"{s.load_balancer or 'no load balancer'}: a load balancer walks its own servers")
        if len(set(lb.listed)) != len(lb.listed) or any(not e for e in lb.loose or ()):
            raise ValueError(f"{w}.loose lists a server twice, or an entry with no server")
    held: dict[int, str] = {}
    for lb in lbs.values():
        if lb.port is None:
            continue
        w = f"{source}: load_balancers.{lb.name}.port"
        if isinstance(lb.port, bool) or not isinstance(lb.port, int) or not 0 < lb.port < 65536:
            raise ValueError(f"{w} must be a TCP port (1-65535) or `none` for no endpoint, got {lb.port!r}")
        if lb.port in held:
            raise ValueError(f"{w} {lb.port} is load balancer {held[lb.port]}'s: one port routes one load balancer")
        held[lb.port] = lb.name
    for task in TASKS:
        group = table.of_task(task)
        defaults = [lb.name for lb in group if lb.default]
        if len(defaults) > 1:
            raise ValueError(f"{source}: {', '.join(defaults)} all say default: true for {task}; at most one load "
                             f"balancer a task takes its requests naming no model")
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                clash = next(((x, y) for x in a.names for y in b.names if _overlap(x, y)), None)
                if clash:
                    raise ValueError(f"{source}: load balancers {a.name} and {b.name} both claim a name "
                                     f"({clash[0]} / {clash[1]}): a name belongs to one")
    return table


@dataclass(frozen=True)
class Window:
    """A (load balancer, model)'s WINDOW (lb_window.py): `tokens`, established by `server`."""

    tokens: int
    server: str
    #: its holder's place in the order (`order_key`) — carried, so a comparison never looks the holder up again by
    #: name (classic servers share host labels; ssh servers can share a URL). Not part of equality.
    rank: tuple | None = field(default=None, compare=False)
    #: HOW IT WAS SET, for a RECORDED window (lb_window.WindowRecords): `served` (its first server served it), `start`
    #: (a start onto a model with none live set it), `operator` (the explicit "Set window"); None = derived, not
    #: recorded. `at`: when (epoch s). Not part of equality.
    how: str | None = field(default=None, compare=False)
    at: float | None = field(default=None, compare=False)


def model_key(name: str) -> str:
    """THE MODEL a name stands for, as the window and the default tag group servers: a catalog ref without its variant
    (`<id>@uncensored` and `<id>` are the same model — the same weights family, one window), a recipe VERSION as its
    recipe's base (recipes.py VERSIONS: other weights of one model, the same chat), a served name as it is."""
    ref = name.split("@", 1)[0]
    return _version_bases().get(ref, ref)


#: Each recipe version's model id → its recipe's base, read again at most every VERSIONS_TTL_S (the library re-reads
#: its files when they change; this asks it no more often than that, since every route asks this).
VERSIONS_TTL_S = 5.0
_BASES: dict = {"at": None, "map": {}}


def _version_bases() -> Mapping[str, str]:
    import time
    now = time.monotonic()
    if _BASES["at"] is None or now - _BASES["at"] >= VERSIONS_TTL_S:
        from vllm_lb import recipes
        _BASES["map"] = {r.model: r.base for r in recipes.library().values() if r.version_of}
        _BASES["at"] = now
    return _BASES["map"]


def serves_family(c: "Candidate", model: str) -> bool:
    """Does `c` serve `model` or another version of its recipe (`model_key`) — what a default TAG names: the recipe a
    request naming no model reaches. A request NAMING a model is resolved by `Candidate.serves` alone."""
    return c.serves(model) or model_key(model) in models_of(c)


def models_of(c: Candidate) -> frozenset[str]:
    """Every model `c` serves now, by `model_key`: its canonical model, the catalog rows it runs, the names it lists."""
    return frozenset(model_key(n) for n in (*((c.model,) if c.model else ()), *c.rows, *c.served))


def primary_model(c: Candidate) -> str | None:
    """THE ONE MODEL `c` is shown and recorded under: its canonical model, else its first row, else its first name."""
    first = c.model or (c.rows[0] if c.rows else (c.served[0] if c.served else None))
    return model_key(first) if first else None


def order_key(c: Candidate) -> tuple:
    """THE ONE ORDER of a (load balancer, model)'s live servers — longest-serving first: the engine's own start
    (`Candidate.since`; none known last), then the name. Every window rule ranks by this, and only this."""
    return (c.since is None, c.since or 0.0, c.server)


def _ranked(table, lb, candidates, model, without) -> list[Candidate]:
    return sorted(_own_live(table, lb, candidates, without, model), key=order_key)


def established(table: "Table", lb: str | None, candidates: Iterable[Candidate], model: str | None, *,
                without: str | None = None) -> Window | None:
    """THE WINDOW LOAD BALANCER `lb` HOLDS ITS SERVERS OF `model` TO — derived, never configured (operator 2026-12-05:
    "load balancer model has always same context"; "Can't we use context from API based on model loaded?"). PER
    (LOAD BALANCER, MODEL): a request naming a model reaches only that model's servers, so two models on one load
    balancer never share a conversation, and each holds its own window (the default model's is what unnamed traffic
    gets). The window of its LONGEST-SERVING live server of that model (`order_key`: the engine's own start, then the
    name — a probe blip or a gateway restart never reorders it), as served_window.py resolves it (its /v1/models
    `max_model_len`; TensorFold, which lists none, its launch's). Never a broker's server (`Candidate.broker`: fleet
    `control: broker`) — an observed one (`control: none`) counts: this gateway routes it as its own. THE SENIOR'S
    WINDOW OR NONE: while the longest-serving one's window cannot be known, the window IS unknown — a junior never
    takes it over; `unknown` names it. None also for a load balancer of another task, no model, or nothing live.
    WHAT THE KEEPER RECORDS when none is recorded (lb_window.reconcile) — the record, not this, holds the servers once
    set (`held`). `without`: that server left out."""
    up = _ranked(table, lb, candidates, model, without)
    if not up or up[0].window is None:
        return None
    return Window(up[0].window, up[0].server, order_key(up[0]))


def held(table: "Table", lb: str | None, candidates: Iterable[Candidate], model: str | None,
         records: Mapping | None = None, *, without: str | None = None) -> Window | None:
    """THE WINDOW (load balancer `lb`, `model`) HOLDS ITS SERVERS TO: its RECORD (lb_window.WindowRecords — sticky: a
    holder's restart, crash, probe blip or this gateway's restart never moves it), else — none recorded yet — the
    window its longest-serving live server serves (`established`), which the keeper records next."""
    rec = (records or {}).get((lb, model_key(model))) if model else None
    return rec if rec is not None else established(table, lb, candidates, model, without=without)


def held_like(table: "Table", lb: str | None, candidates: Iterable[Candidate], c: Candidate,
              records: Mapping | None = None) -> list[Window]:
    """The windows candidate `c` is held to: one per model it serves (a server listing two names shares a
    conversation with each's servers) — it must serve EACH (`off_window` against every one)."""
    return [w for m in sorted(models_of(c)) if (w := held(table, lb, candidates, m, records)) is not None]


def disagreement(table: "Table", lb: str | None, candidates: Iterable[Candidate], model: str | None,
                 records: Mapping | None = None) -> str:
    """Why the known-window servers of (`lb`, `model`) are held out while none is recorded and the longest-serving
    one's window cannot be known: they disagree with each other — routing one of them would pick a window no rule
    chose. "" when a window is recorded or established, nothing is unknown, or they all agree."""
    if held(table, lb, candidates, model, records) is not None or not unknown(table, lb, candidates, model):
        return ""
    known = [c for c in _own_live(table, lb, candidates, None, model) if c.window is not None]
    if len({c.window for c in known}) < 2:
        return ""
    blind = ", ".join(n for n, _ in unknown(table, lb, candidates, model))
    return (f"load balancer {lb}'s window for {model_key(model)} cannot be known ({blind}, serving longest, states "
            f"none) and its other servers disagree ({', '.join(f'{c.server} {c.window:,}' for c in known)}): none of "
            f"them routed until it is known, or a window is set")


def unknown(table: "Table", lb: str | None, candidates: Iterable[Candidate], model: str | None, *,
            without: str | None = None) -> tuple[tuple[str, str], ...]:
    """(server, why) of the live servers of (`lb`, `model`) this gateway starts whose window cannot be known (served_window
    .py's own why) and that rank BEFORE the first known one — they keep the window unknown (`established` is None), so
    nothing of that model may start onto `lb` until they are readable or stopped. () when the senior's is known."""
    out = []
    for c in _ranked(table, lb, candidates, model, without):
        if c.window is not None:
            break
        out.append((c.server, c.window_why or "its window is not known"))
    return tuple(out)


def _own_live(table: "Table", lb: str | None, candidates: Iterable[Candidate], without: str | None,
              model: str | None) -> list[Candidate]:
    rule = table.load_balancers.get(lb) if lb is not None else None
    if rule is None or rule.task != CHAT or model is None:
        return []
    key = model_key(model)
    return [c for c in candidates if c.live and not c.broker and c.server != without and key in models_of(c)
            and (s := table.servers.get(c.server)) is not None and s.load_balancer == lb]


def off_window(lb: str | None, held: Window | None, c: Candidate, task: str = CHAT) -> str:
    """Why live candidate `c` is not routed to by its load balancer `lb` (of `task`), whose established window is
    `held` — it serves another window, or one that cannot be known while the others' is established — "" when it is
    routed to (or is down: a server not answering serves no window yet; or nothing is established: no window to hold
    it to). NEVER "route anyway": a conversation sized to the load balancer's window fails on a smaller one. The way
    back is said for who owns the server: this gateway (start it again) or the broker (change it there, or detach)."""
    if lb is None or task != CHAT or not c.live or held is None:
        return ""
    if c.window == held.tokens:
        return ""
    said = (f"a {c.window:,}-token window" if c.window is not None
            else f"a window that cannot be known ({c.window_why or 'served_window states none'})")
    back = (f"its window is the broker's (control: broker) — relaunch it at {held.tokens:,} there, or detach it from "
            f"{lb}" if c.broker else f"start it at {held.tokens:,} (the grid's \"Start at {held.tokens:,}\", or the settings "
            f"editor)")
    return (f"{c.server} serves {said}, and load balancer {lb}'s is {held.tokens:,} (established by {held.server}): "
            f"not routed to — {back}")


def _live_names(cands: Iterable[Candidate]) -> str:
    live = sorted({m for c in cands if c.live for m in c.served})
    return ", ".join(live) if live else "nothing"


def resolve(table: Table, candidates: Iterable[Candidate], *, task: str, model: str | None,
            protocol: str | None = None, exact: bool = False, path: str | None = None,
            lb: str | None = None, tags: Mapping[str, str] | None = None, tag_error: bool = False,
            records: Mapping | None = None) -> Route:
    """Who may answer a request of `task` naming `model` over `protocol` (None: a path of none), given what each
    server serves now (`candidates`). `exact`: served as named or not at all (a member's turn). `path`: the path
    asked, for a refusal's words (None: the protocol's first).

    `lb`: the request arrived on THAT load balancer's own port — it is routed through it alone: its task
    (another task's path → `task_not_served`), its attached servers for a served name, its `loose` order for
    everything else (no claim and no default moves it elsewhere). A model only ANOTHER load balancer serves is
    refused `model_not_served` in exactly the words a model nobody serves gets, naming no other load balancer and no
    port — never relayed across (a server the client did not choose answering is a substitution nobody asked for),
    and never told (security review 2026-12-04: a LAN client probing an endpoint must not learn the others; this
    replaces the first draft's `model_on_other_load_balancer`, which named them).

    `tags`: load balancer name -> its TAGGED DEFAULT MODEL (default_model.DefaultTags) — step 5's first choice.
    `tag_error`: the tag file could not be read — no tag is known, and a loose answer says so (`tag_unreadable`), never
    `rule` (the operator may have tagged something this gateway cannot see)."""
    if model == ALIAS:
        model = None                    # the alias IS a request naming no model (module docstring)
    tags = tags or {}
    candidates = list(candidates)
    lb_of = lambda c: table.servers[c.server].load_balancer                                  # noqa: E731
    scope = None
    if lb is not None:
        scope = table.load_balancers.get(lb)
        if scope is None:
            return Route(LOOSE, None, error="load_balancer_unknown", message=(
                f"load balancer {lb!r} is no load balancer of this gateway any more, so its port routes nothing — "
                f"see GET /lb/load-balancers"))
        if scope.task != task:
            return Route(LOOSE, lb, error="task_not_served", message=(
                f"load balancer {lb} routes {scope.task}, and this path asks for {task}: send it to a {task} load "
                f"balancer's port, or to the gateway's main port"))
    everyone = [c for c in candidates
                if (s := table.servers.get(c.server)) is not None and s.task == task and s.load_balancer is not None]
    # OFF ITS LOAD BALANCER'S WINDOW (`off_window`): out of every route, said in each refusal — never routed anyway.
    # EACH SERVER IS HELD TO ITS (load balancer, model)'s window — the RECORD (`records`, lb_window.py), else the
    # longest-serving's — for each model it serves; and while none can be known and its servers disagree, none of them
    def off(c) -> str:
        if task != CHAT:
            return ""
        lb_ = lb_of(c)
        for w in held_like(table, lb_, everyone, c, records):
            if (why := off_window(lb_, w, c, task)):
                return why
        if c.live and c.window is not None:
            return next((d for m in sorted(models_of(c)) if (d := disagreement(table, lb_, everyone, m, records))), "")
        return ""
    unfit = {c.server: why for c in everyone if (why := off(c))}
    everyone = [c for c in everyone if c.server not in unfit]
    unfit_said = "".join(f"; {why}" for why in unfit.values())
    cands = everyone if scope is None else [c for c in everyone if lb_of(c) == scope.name]
    speaks = lambda c: protocol_words.speaks(c.protocols, protocol)                           # noqa: E731

    # 1 — a served name
    hits = [c for c in cands if c.serves(model)]
    able = [c for c in hits if speaks(c)]
    if able:
        # A server still answering as another model while this one's launch is in flight (`awaits`) takes it only
        # when no server serves it now — and then the turn WAITS for the launch.
        now = [c for c in able if not c.awaits(model)]
        return Route(NAMED, lb_of((now or able)[0]), tuple(c.server for c in now or able), waiting=not now)
    mute = [c for c in hits if c.live]
    if mute:
        # LIVE, and none answers this protocol: refused. A server that is DOWN refuses nothing — the name it last
        # listed is nobody's now, so the request goes on as one naming a model nobody serves.
        return Route(NAMED, lb_of(mute[0]), error="protocol_not_served", message=protocol_words.refusal(
            model, protocol, {c.server: (c.protocols or (), c.build) for c in mute}, path))
    vague = [(c.server, row) for c in cands if c.live for row in c.unknown
             if model is not None and (model == row or model.startswith(row + "@"))]
    if vague:
        # A VARIANT NOBODY CAN VOUCH FOR: the server runs this row, as the base weights or as a variant — unknown —
        # so it is no hit for either ref, and the request is not sent on to anyone else's model either.
        return Route(NAMED, None, error="model_not_served", message=(
            f"model {model!r} is not served as named: "
            + "; ".join(f"{server} runs an unknown variant of {row}" for server, row in vague)
            + " — a ref names exact weights (no variant: the base), so name the server's served name, or start it "
              "from this gateway so its variant is known"))
    unserved = (f"model {model!r} is not served by any server on this gateway right now; "
                f"live: {_live_names(cands)}") if scope is None else (
        f"model {model!r} is not served on this endpoint right now; live here: {_live_names(cands)}")
    unserved += unfit_said
    if exact:
        return Route(NAMED, None, error="model_not_served", message=unserved)
    if scope is not None and model is not None and any(
            c not in cands and c.live and c.serves(model) for c in everyone):
        # SERVED BY ANOTHER LOAD BALANCER ONLY: refused in the words a fleet model nobody here runs gets (step 3) —
        # never walked loose onto this one's servers (a substitution), and naming no other load balancer or port.
        return Route(NAMED, scope.name, error="model_not_served", message=(
            unserved + f"; no server of load balancer {scope.name} can run it"))

    def loose(lb: LoadBalancer) -> Route:
        # 5 — LOOSE on `lb`: the first listed server that is ready, with the servers declaring its model
        if lb.loose is None:
            return Route(LOOSE, lb.name, error="model_required", message=(
                f"load balancer {lb.name} takes only a model one of its servers serves (loose: refuse); "
                f"live: {_live_names(c for c in cands if lb_of(c) == lb.name)}"))
        tagged = tags.get(lb.name)
        offered: list[str] = []
        skipped: list[str] = []
        if tagged is not None:
            # THE TAG FIRST — any server attached to `lb` serving the tagged model (in the loose order or not). OFFLINE
            # = none of them READY (live; a cluster head, held) and answering this protocol, as itself (not a
            # switch's drain still answering as another model).
            mine_t = [c for c in cands if lb_of(c) == lb.name and serves_family(c, tagged)]
            up = [c for c in mine_t if c.ready and speaks(c) and not c.awaits(tagged)]
            if up:
                return Route(LOOSE, lb.name, tuple(c.server for c in up), default="tagged", tagged=tagged)
            offered += [c.server for c in mine_t if speaks(c)]
        for entry in lb.loose:
            group = table.group(lb, entry)
            here = [c for c in cands if c.server in group]
            skipped += [c.server for c in here if not speaks(c) and c.server not in skipped]
            here = [c for c in here if speaks(c)]
            if any(c.ready for c in here):
                return Route(LOOSE, lb.name, tuple(c.server for c in here), skipped=tuple(skipped),
                             default="substitute" if tagged is not None else (
                                 "tag_unreadable" if tag_error else "rule"), tagged=tagged)
            offered += [c.server for c in here if c.server not in offered]
        return Route(LOOSE, lb.name, tuple(offered), waiting=True, skipped=tuple(skipped), tagged=tagged,
                     message=unfit_said[2:] if not offered else "")

    of_task = table.of_task(task)
    # 2 — a claimed name (on a load balancer's own port: no claim moves it — it is that one's)
    claiming = next((lb for lb in of_task if lb.claims(model)), None) if scope is None else None
    if claiming is not None:
        return loose(claiming)
    mine = (lambda n: True) if scope is None else (lambda n: table.servers[n].load_balancer == scope.name)  # noqa: E731
    # 3 — a name the CATALOG or a server of this fleet KNOWS (a row's id, served name or `<id>@<variant>`; a name a
    # server can run, or lists now) that nobody attached serves: REFUSED, naming each server that knows it and what
    # would make it answer (start it; attach it) — or that no server of this fleet can run it, or that the row has
    # no such variant. Never walked loose: the
    # client named exact weights, and a server running something else answering under that name is a substitution
    # nobody chose. Step 4 is for a name NOTHING knows.
    knowing = dict.fromkeys(
        [s.name for s in table.servers.values() if s.task == task and model is not None and model in s.can_run
         and mine(s.name)]
        + [c.server for c in candidates if c.serves(model) and c.server in table.servers
           and table.servers[c.server].task == task and mine(c.server)])
    base, _, variant = (model or "").partition("@")
    # A MODEL ONLY SERVERS OF ANOTHER TASK KNOW (a chat model named on /v1/systemone; the speech model on a chat path):
    # the same refusal, flagged `wrong_task` so the gateway answers 400 — never moved onto this task's model. Not on an
    # UPLOAD (`NAME_IS_A_LABEL`): OpenAI clients send a fixed `whisper-1`, so a name of another task is loose there.
    other = sorted({table.servers[n].task for n in table.servers if table.servers[n].task != task
                    and model is not None and model in table.servers[n].can_run}
                   | {table.servers[c.server].task for c in candidates if c.serves(model)
                      and c.server in table.servers and table.servers[c.server].task != task}
                   ) if scope is None and task not in NAME_IS_A_LABEL else []
    if other and not knowing and model is not None:
        return Route(NAMED, None, error="model_not_served", wrong_task=tuple(other), message=(
            unserved + f"; it answers {' and '.join(other)} requests, and this path asks for {task}: name a {task} model"))
    if model is not None and (model in table.models or knowing or (variant and base in table.models)):
        def how(n: str) -> str:
            # WHAT WOULD MAKE IT ANSWER, in that server's own terms — never an action its routes refuse.
            if table.servers[n].load_balancer is None:
                return f"{n} serves it but is attached to no load balancer (attach it to route its model)"
            if table.servers[n].ref == CLASSIC_REF:
                return (f"{n} serves it once it is up (a classic server: no switch on this gateway — the "
                        f"broker's lease, or its operator, starts it)")
            return f"{n} can run it; start it"
        why = [how(n) for n in sorted(knowing)]
        if model not in table.models and not knowing:
            why = [f"{base} has no {variant} checkpoint (the catalog knows no such weights)"]
        why = why or ["no server of this fleet can run it" if scope is None
                      else f"no server of load balancer {scope.name} can run it"]
        return Route(NAMED, None, error="model_not_served", message=unserved + "".join(f"; {w}" for w in why))
    # 4 — no model, or a name nothing claims (on a load balancer's own port: that one's loose order)
    if scope is not None:
        return loose(scope)
    default = table.default_for(task)
    if default is not None:
        return loose(default)
    if of_task:
        return Route(LOOSE, None, error="model_required", message=(
            f"this request names no model a server serves, and no {task} load balancer is the default: name one "
            f"of the live models — {_live_names(cands)}"))
    return Route(LOOSE, None)


def derived(clusters: Iterable[tuple], classic: Iterable[str] = (), models: Iterable[str] = (),
            classic_models: Iterable[str] = ()) -> Table:
    """TODAY'S FLEET AS LOAD BALANCERS — the table a fleet that states none amounts to: per task ONE load balancer,
    named by the task and its default, whose `loose` is ONE entry — that task's default cluster and (chat) the classic
    servers, beside each other as they always were; every cluster attached to its task's. `clusters`: (name, task, default, ref, can_run) each; `classic`: the classic
    servers' names — they declare one model (`CLASSIC_REF`), so they answer as one."""
    clusters, classic = list(clusters), tuple(classic)
    servers = {name: Server(name, task, task, ref, frozenset(can_run)) for name, task, _, ref, can_run in clusters}
    servers.update({n: Server(n, "chat", "chat", CLASSIC_REF, frozenset(classic_models)) for n in classic})
    lbs = {}
    for task in dict.fromkeys([t for _, t, *_ in clusters] + (["chat"] if classic else [])):
        first = tuple(name for name, t, default, *_ in clusters if t == task and default)
        beside = first + (classic if task == "chat" else ())
        lbs[task] = LoadBalancer(task, task, True, (), (beside,) if beside else ())
    return Table(lbs, servers, frozenset(models) | frozenset(m for s in servers.values() for m in s.can_run))
