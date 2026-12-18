"""Which backend gets this request — a pure function of the snapshot.

Tiers, in order: a LEASED live vLLM or a HELD cluster (ours to use) → any other live vLLM (the fleet's own, if
allowed) → a demoted one (deep queue) → nothing. Within a tier the backend with the fewest of OUR in-flight requests
wins; ties break on URL so the choice is stable. THERE IS NO FALLBACK TIER (operator, 2026-10-17: "If can't run then
can't run, no fallback box"): a request no server can take waits for one on its way, or is refused naming why and
what is live — the LB's ollama fallback, its leases and its keep-loaded are retired (config.RETIRED_KEYS).

WHO MAY ANSWER is `route` — `load_balancers.resolve` over this Config's routing table (`table_of`) and the snapshot's
servers (`candidates`); `choose` picks among the servers it offers. There is no second rule of who is a candidate.

With the broker OFF (`Config.broker_enabled`) there is no lease to hold: every configured vLLM sits in the first tier.
"""
from __future__ import annotations

import re

from vllm_lb import protocols
from vllm_lb.catalog import CHAT, CLASSIC, CLUSTER_MODE, EFFORT_OFF, ENGINE_DROPS_PRIORITY, ENGINE_PRIORITY_WORDS
from vllm_lb.config import Config
from vllm_lb.fleet import routing_servers, variant_refs
from vllm_lb.images import ImageMissing, build_of
from vllm_lb.load_balancers import NAMED, Candidate, Route, Table, derived, resolve
from vllm_lb.state import CLUSTER, VLLM, Backend, Snapshot


def _usable(b: Backend, now: float) -> bool:
    return b.live and b.penalty_until <= now


def task_of_path(path: str) -> str:
    """The task a request to `path` asks of a model, read through the path's protocol (protocols.PATHS, OF_TASK): an
    audio upload is transcription, POST /v1/systemone is decision, everything else — a chat path, and a path of no
    protocol (/v1/completions, /v1/embeddings) — is chat. One table, so a new task's paths are stated once."""
    return protocols.task_of_protocol(protocols.of_path(path))


def task_of(b: Backend, cfg: Config) -> str:
    """The task backend `b` serves: its cluster's (fleet `Server.task`, its models' catalog task). A classic server and
    a cluster no fleet declares run the LB's own launch profiles, which the catalog holds to chat."""
    fleet = cfg.fleet
    c = fleet.servers.get(b.cluster) if fleet is not None and b.kind == CLUSTER and b.cluster else None
    return c.task if c is not None else CHAT


def _declared(b: Backend, cfg: Config):
    """The fleet's cluster backend `b` heads — None for a classic server and a cluster no fleet declares."""
    fleet = cfg.fleet
    return fleet.servers.get(b.cluster) if fleet is not None and b.kind == CLUSTER and b.cluster else None


def _choice(b: Backend, snap: Snapshot) -> str | None:
    """The catalog row the LB's own launch of cluster head `b` named (its view's effective choice) — None: none."""
    return (snap.cluster_view_of(b).get("effective") or {}).get("model_choice") if b.kind == CLUSTER else None


def _running(b: Backend, snap: Snapshot, cfg: Config, catalog) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(the refs backend `b` SERVES NOW, the row ids it serves an unknown variant of) — `rows_of`, `Candidate`.

    A REF NAMES EXACT WEIGHTS: `<id>` is the row's base weights, `<id>@uncensored` its twin — never each other.
    Which one a server runs is, in this order: THE ONE REF its fleet cluster declares (a node given one model can
    run nothing else, whatever name its engine lists); the launch this gateway made (its view's choice and the
    variant that launch named); else the rows of its cluster whose served name or id its /v1/models lists — each by
    the one variant the cluster declares of it. A row it declares SEVERAL variants of, with no launch known, is an
    UNKNOWN VARIANT: no ref of it is this server's name (a guess could serve the wrong weights). A cluster whose
    Start names its model (the pair): the launched choice, where its /v1/models lists that row. A CLASSIC server: the
    library's classic rows whose tag (their served name) its /v1/models lists, by id. Nothing for a backend listing
    nothing, and for a name no row of it has."""
    served = b.served_models
    if not served:
        return (), ()
    if b.kind == VLLM:
        # A CLASSIC SERVER runs the library's classic row under its tag: that row's id is its name too (one model,
        # two names) — whatever this deployment stages.
        return (tuple(row for row, tag in catalog.names_of(CLASSIC) if tag in served) if catalog is not None else ()), ()
    c, choice = _declared(b, cfg), _choice(b, snap)
    effective = (snap.cluster_view_of(b).get("effective") or {}) if b.kind == CLUSTER else {}

    def launched(spec) -> str | None:
        if "uncensored" in effective:
            return f"{spec.id}@uncensored" if effective["uncensored"] is True else spec.id
        return None if variant_refs(spec) else spec.id            # a row with one set of weights has no variant to know
    if c is not None and c.model is not None:
        declared = list({m.ref: m for m in (c.model, *(c.choices or ()))}.values())
        if len(declared) == 1:
            return (declared[0].ref,), ()

        def of(row: str) -> list[str]:
            return [m.ref for m in declared if m.spec.id == row]
        if choice is not None and of(choice):
            ref = launched(next(m.spec for m in declared if m.spec.id == choice))
            ref = ref or (of(choice)[0] if len(of(choice)) == 1 else None)
            return ((ref,), ()) if ref is not None else ((), (choice,))
        listed = list(dict.fromkeys(m.spec.id for m in declared
                                    if m.spec.served_name in served or m.spec.id in served))
        return (tuple(of(row)[0] for row in listed if len(of(row)) == 1),
                tuple(row for row in listed if len(of(row)) > 1))
    spec = catalog.get(choice) if catalog is not None and choice and b.kind == CLUSTER else None
    if spec is None or not (spec.served_name in served or spec.id in served):
        return (), ()
    ref = launched(spec)
    return ((ref,), ()) if ref is not None else ((), (choice,))


def _launching(b: Backend, snap: Snapshot, cfg: Config, catalog) -> tuple[str, ...]:
    """THE LAUNCH IN FLIGHT on cluster head `b`, as the names of the model it brings up (`Candidate.coming`): `b` is
    DOWN — or still serving the model a switch is taking it off — and its view says which model its Start is launching — what the operator wants on (`desired`, mode
    cluster), or, a view with no wish in it, what the engine was launched with (`effective`). Its ref
    (`<id>[@uncensored]`, the variant that launch names) and the row's served name — only a model this server can
    run. Nothing for a live server no switch is wanted of (it says what it serves), a classic one, and a server
    wanted off."""
    if b.kind != CLUSTER or catalog is None:
        return ()
    view = snap.cluster_view_of(b)
    desired, effective = view.get("desired") or {}, view.get("effective") or {}
    if b.live:
        # STILL SERVING (a switch's drain): a launch is in flight where the wish names OTHER weights than the
        # engine was launched with — both known. Its own names stay its own until it stops (`Candidate.awaits`).
        same = (desired.get("model_choice"), desired.get("uncensored") is True) == (
            effective.get("model_choice"), effective.get("uncensored") is True)
        wish = desired if desired.get("mode") == CLUSTER_MODE and effective.get("model_choice") and not same else {}
    elif desired.get("mode"):
        wish = desired if desired["mode"] == CLUSTER_MODE else {}
    else:
        wish = effective
    spec = catalog.get(wish.get("model_choice"))
    if spec is None:
        return ()
    ref = f"{spec.id}@uncensored" if wish.get("uncensored") is True else spec.id
    return (ref, spec.served_name) if ref in cluster_models(cfg, catalog, b.cluster) else ()


def rows_of(b: Backend, snap: Snapshot, cfg: Config, catalog) -> tuple[str, ...]:
    """THE REFS backend `b` SERVES NOW (`_running`) — the one place a served name, a catalog id and a declared ref
    meet (`Candidate.serves`, `protocols_of`)."""
    return _running(b, snap, cfg, catalog)[0]


def ref_of(b: Backend, snap: Snapshot, cfg: Config, catalog) -> str | None:
    """THE ONE REF server head `b` is — what the board names it by: the ref it serves now (`_running`), else the one
    its launch in flight brings up (`_launching`). None where it serves several rows, a variant nobody stated, or
    nothing and no launch says what is coming: never its declaration in place of what it runs."""
    rows, unknown = _running(b, snap, cfg, catalog)
    if rows or unknown:
        return rows[0] if len(rows) == 1 and not unknown else None
    coming = _launching(b, snap, cfg, catalog)
    return coming[0] if coming else None


def _stated(b: Backend, snap: Snapshot, cfg: Config, catalog) -> tuple[tuple[str, ...] | None, str | None]:
    """(the protocols backend `b` answers, the build it runs) — `protocols_of`, `build_of_backend`."""
    c, choice = _declared(b, cfg), _choice(b, snap)
    if c is not None and c.protocols is not None:
        if b.served_models:
            # SERVING: the row it serves — recognised by what it lists, else the LB's own launch. No stand-in: a
            # running model that is neither is not held to answer what the declared model would.
            running, unknown = _running(b, snap, cfg, catalog)          # a ref's row, whatever its variant
            row = (next((r.split("@", 1)[0] for r in running), None) or next(iter(unknown), None)
                   or (choice if choice in c.protocols else None))
        else:
            # DOWN: what its Start launches — the launched choice, else its declared (boot) model.
            row = choice if choice in c.protocols else (c.model.spec.id if c.model is not None else None)
        every, images = set(c.protocols.values()), set(c.images.values())
        spoken = c.protocols[row] if row in c.protocols else (next(iter(every)) if len(every) == 1 else ())
        # the fleet's opt-in (`translate`): the families the gateway translates for it join its facts here, so a
        # named and a loose request alike may take it (protocols.effective)
        return protocols.effective(spoken, c.translate), c.images.get(row) or (next(iter(images)) if len(images) == 1 else None)
    if catalog is None:
        return None, None
    if b.kind == CLUSTER:
        spec = catalog.get(choice) if choice else None
        profile = spec.profile(CLUSTER_MODE) if spec is not None else None
    else:
        spec = catalog.default(CLASSIC)
        profile = spec.profile(CLASSIC) if spec is not None else None
    if profile is None or not profile.build:
        return None, None
    try:
        return build_of(profile.engine, profile.build).protocols.value, f"{profile.engine} {profile.build}"
    except ImageMissing:
        return None, None


def protocols_of(b: Backend, snap: Snapshot, cfg: Config, catalog) -> tuple[str, ...] | None:
    """The API families backend `b` answers (protocols.py) — None where nothing states them (never filtered).

    A server whose image is the FLEET's own (a one-host node: fleet `protocols`, per catalog row): the row it serves
    NOW (`rows_of`), else the choice the LB launched on it; a server that is down answers what its Start launches
    (that choice, else its declared model). Where every row states the same, that — whatever it runs. Where they
    differ and what it serves is none of them: `()` — NO STAND-IN (the declared model's protocols are not an
    unrecognised model's), so it is no candidate on a protocol's path and a request naming its model is refused
    saying so. A server the LB launches from the image matrix — the pair's Start, a classic server — answers what
    its running profile's BUILD states (images.py): the view's launched choice's cluster profile, the catalog's
    classic default's. Nothing launched, no catalog, a build the matrix lacks: nothing states it."""
    return _stated(b, snap, cfg, catalog)[0]


def build_of_backend(b: Backend, snap: Snapshot, cfg: Config, catalog) -> str | None:
    """The build backend `b` runs, for a refusal's words: a one-host node's pinned image (fleet `launch.image`, the
    running row's), a launched server's `<engine> <build>` of the image matrix — None where nothing states it."""
    return _stated(b, snap, cfg, catalog)[1]


def server_name(b: Backend, cfg: Config) -> str:
    """The routing name of backend `b` (load_balancers.Server): its name in the fleet's `servers:` — a cluster head's
    cluster, a classic server's own (`Config.vllm_boxes`, found by its box's label); a classic server the Config does
    not name goes by its label (its URL where it has none)."""
    if b.kind == CLUSTER and b.cluster:
        return b.cluster
    return next((v.name for v in cfg.vllm_boxes if v.name and v.host_label == b.host_label), b.host_label or b.url)


#: THE CONFIG'S PART OF THE ROUTING TABLE, built once per (Config, catalog) — both immutable, so held by identity:
#: every routing question (the first choice, each claim-wait poll, the hold, the 503's words) asks `route`, and none
#: rebuilds it. A few entries: the gateway's Config, and a counterfactual's beside it.
_TABLES: list[tuple] = []
_TABLES_KEPT = 4


def _config_table(cfg: Config, catalog) -> tuple:
    """(`cfg`'s routing table with no backend of a snapshot, the cluster facts it was derived from — None for a
    fleet file's — and its classic names), built once (`_TABLES`)."""
    for held_cfg, held_catalog, built in _TABLES:
        if held_cfg is cfg and held_catalog is catalog:
            return built
    fleet = cfg.fleet
    models = fleet_models(cfg, catalog) if catalog is not None else ()
    # WHAT A CLASSIC SERVER CAN RUN: the catalog's classic rows (by id and served name) — theirs to serve, or refused.
    # Asked of the LIBRARY, not of what this fleet stages: a classic server needs no checkpoint folder.
    classic_models = frozenset(n for row in catalog.names_of(CLASSIC) for n in row) \
        if catalog is not None else frozenset()
    if cfg.load_balancers is not None:
        built = (routing_servers(
            cfg.load_balancers, fleet.servers, fleet.backends, models=models, attachments=cfg.attachments,
            can_run=lambda name: cluster_models(cfg, catalog, name) if catalog is not None else frozenset(),
            classic_models=classic_models), None, (), models, classic_models)
    else:
        def facts(c):
            declared = fleet.servers.get(c.name) if fleet is not None else None
            ref = declared.model.ref if declared is not None and declared.model is not None else None
            return (c.name, c.task, c.default, ref,
                    cluster_models(cfg, catalog, c.name) if catalog is not None else frozenset())
        clusters = [facts(c) for c in cfg.clusters]
        classic = tuple(v.name or v.host_label for v in cfg.vllm_boxes)
        built = (derived(clusters, classic=classic, models=models, classic_models=classic_models),
                 clusters, classic, models, classic_models)
    _TABLES.insert(0, (cfg, catalog, built))
    del _TABLES[_TABLES_KEPT:]
    return built


def table_of(cfg: Config, catalog=None, backends=()) -> Table:
    """THE ROUTING TABLE of this Config (load_balancers.Table) — its own part built once (`_config_table`).

    A Config read from a fleet file routes by THE FILE'S load balancers and attachments (`Config.load_balancers`,
    fleet.routing_servers): a server attached to none, and a backend the file does not name, is in no route — no
    request reaches it. A Config built by hand with no load balancers (a test's; the scaler's counterfactual) is
    routed as its clusters' `default` flags say (`load_balancers.derived`): per task one load balancer walking the
    task's default cluster beside the classic servers, every cluster attached to its task's, and a backend the
    Config does not name beside them — only such STRAY backends of `backends` make a table of their own.

    A server's `ref` is its fleet cluster's declared model; what it CAN RUN is `cluster_models`. `catalog` None (a
    caller with no catalog): no model is known as the fleet's, so no name is held to "served as named or refused" —
    as `choose` always answered without one."""
    table, clusters, classic, models, classic_models = _config_table(cfg, catalog)
    if clusters is None:
        return table
    known = {name for name, *_ in clusters}
    stray = [(n, CHAT, False, None, frozenset()) for n in dict.fromkeys(
        server_name(b, cfg) for b in backends if b.kind == CLUSTER) if n not in known]
    more = tuple(n for n in dict.fromkeys(server_name(b, cfg) for b in backends if b.kind != CLUSTER)
                 if n not in classic)
    if not stray and not more:
        return table
    return derived([*clusters, *stray], classic=(*classic, *more), models=models, classic_models=classic_models)


def takes_loose(cfg: Config, catalog=None) -> frozenset[str]:
    """THE SERVERS A REQUEST NAMING NO MODEL MAY GO TO — every server listed in the `loose` order of a default load
    balancer of this Config's table, as it routes NOW (a run's changes included): what `/lb/status` calls a server's
    `default`. Which of them takes a given request is that request's Route."""
    table = table_of(cfg, catalog)
    return frozenset(n for lb in table.load_balancers.values() if lb.default for n in lb.listed
                     if n in table.servers and table.servers[n].load_balancer == lb.name)


def candidates(snap: Snapshot, cfg: Config, catalog=None) -> list[Candidate]:
    """Every backend of `snap` as the resolver sees it: what it serves now, whether it is live, whether it is READY
    (live — and, a cluster head, HELD: its loop's word), and the protocols it states (`protocols_of`), the catalog rows it serves (`rows_of`) and its build (`build_of_backend`)."""
    def one(b: Backend) -> Candidate:
        spoken, build = _stated(b, snap, cfg, catalog)
        rows, unknown = _running(b, snap, cfg, catalog)
        return Candidate(server_name(b, cfg), tuple(b.served_models), b.live,
                         b.live and (b.kind != CLUSTER or bool(snap.cluster_view_of(b).get("held"))),
                         spoken, rows, build, unknown, _launching(b, snap, cfg, catalog),
                         # THE WINDOW IT SERVES (the hub's resolved one, served_window.py) and when it came up: a live
                         # server off its load balancer's established window is not routed to (load_balancers.off_window)
                         window=b.max_model_len, since=_started(b, snap), window_why=b.window_why,
                         broker=_broker_owned(b, cfg), model=_canonical(rows, b.served_models, catalog),
                         probed=bool(b.last_probe_at))
    return [one(b) for b in snap.backends]


def _canonical(rows, served, catalog) -> str | None:
    """THE MODEL a backend serves, as its window is recorded (load_balancers.Candidate.model): its catalog row's id,
    else the catalog row whose served name its /v1/models lists — so a server the catalog knows only by its served
    name and a start naming the row's id are the same model — else the first name it lists."""
    from vllm_lb.load_balancers import model_key
    if rows:
        return model_key(rows[0])
    by_served = {s.served_name: s.id for s in (catalog.specs if catalog is not None else ())}
    for n in served:
        if n in by_served:
            return by_served[n]
    return model_key(served[0]) if served else None


def _started(b: Backend, snap: Snapshot) -> float | None:
    """WHEN BACKEND `b`'s ENGINE STARTED, the order a (load balancer, model)'s incumbents hold its window by
    (load_balancers.established): its own process start off /metrics (`Backend.engine_started_at`), else the start its
    server's view records (`up_since`: the pair's head container, an observed node's engine process) — each a fact of
    the server, so neither a missed probe nor this gateway's restart reorders it. None: no start known."""
    if b.engine_started_at is not None:
        return b.engine_started_at
    up = snap.cluster_view_of(b).get("up_since") if b.kind == CLUSTER else None
    return float(up) if isinstance(up, (int, float)) and not isinstance(up, bool) else None


def _broker_owned(b: Backend, cfg: Config) -> bool:
    """Is backend `b` a server its broker starts (fleet `control: broker`: a classic backend, or the url of a fleet
    `backends` entry) — whose window is the broker's, never one that establishes a load balancer's
    (load_balancers.established)?"""
    if b.kind != CLUSTER:
        return True
    fleet = getattr(cfg, "fleet", None)
    return fleet is not None and any(getattr(x, "url", None) == b.url for x in fleet.backends.values())


def serving_now(snap: Snapshot, cfg: Config, model: str | None, catalog=None, backend: Backend | None = None) -> bool:
    """Does a LIVE server (`backend`: that one) serve `model` as named — by the ONE name resolution routing asks
    (`Candidate.serves`: a name it lists, or the ref of the exact weights it runs)? A member's turn asks this, so a
    grant naming a ref is the model an admin naming that ref reaches."""
    return any(c.live and c.serves(model)
               for b, c in zip(snap.backends, candidates(snap, cfg, catalog)) if backend is None or b.url == backend.url)


def weights_of(catalog):
    """`name -> the refs it names` by THE CATALOG alone (roles.coverage, where no server says): a row's id names its
    base weights, `<id>@<variant>` that variant, and a served name EVERY variant that is served under it — a row
    with a twin serves both under one name, so that name is both. Nothing for a name the catalog does not know."""
    known: dict[str, frozenset[str]] = {}
    for spec in (catalog.specs if catalog is not None else ()):
        refs = (spec.id, *variant_refs(spec))
        known.update({ref: frozenset({ref}) for ref in refs})
        known[spec.served_name] = known.get(spec.served_name, frozenset()) | frozenset(refs)
    return lambda name: known.get(name, frozenset())


def names_now(snap: Snapshot, cfg: Config, catalog=None, backend: Backend | None = None) -> list[frozenset[str]]:
    """Per server (`backend`: that one alone), EVERY NAME THAT IS ITS MODEL'S NOW (`Candidate.names`) — the names of
    one set of exact weights: what a grant naming one of them covers (roles.covers). Never base ↔ twin: a server
    runs one of them, and only that one's ref is among its names."""
    return [c.names for b, c in zip(snap.backends, candidates(snap, cfg, catalog))
            if backend is None or b.url == backend.url]


def route(snap: Snapshot, cfg: Config, *, model: str | None = None, task: str = CHAT, protocol: str | None = None,
          exact: bool = False, path: str | None = None, catalog=None, lb: str | None = None) -> Route:
    """WHO MAY ANSWER a request of `task` naming `model` over `protocol` — `load_balancers.resolve` over this
    Config's table and this snapshot: the one definition every routing question asks (the first choice, the claim
    wait, the hold, the 503's words, /v1/models). `exact`: served as named or not at all (a member's turn). `path`:
    the path asked, for a refusal's words. `lb`: the request arrived on that load balancer's own port — routed
    through it alone (load_balancers.resolve). The tagged default models are the snapshot's (`extra["default_tags"]`,
    Hub.set_default_tags): one set of tags for every question asked of one snapshot."""
    return resolve(table_of(cfg, catalog, snap.backends), candidates(snap, cfg, catalog), task=task, model=model,
                   records=snap.extra.get("window_records"),
                   protocol=protocol, exact=exact, path=path, lb=lb, tags=snap.extra.get("default_tags"),
                   tag_error=bool(snap.extra.get("default_tags_error")))


def default_of(snap: Snapshot, cfg: Config, *, task: str = CHAT, protocol: str | None = None, catalog=None,
               lb: str | None = None) -> tuple[str | None, Route]:
    """WHAT THE DEFAULT IS NOW for a request of `task` over `protocol` (on load balancer `lb`'s own port, or the main
    port's default load balancer): (the served model a request naming no model reaches now — None when nothing ready
    takes it —, its Route: `default` tagged | substitute | rule, `tagged` the tag). The one answer the `default`
    alias's listing, a member's alias turn and /lb/status ask: `choose` with no model, as a request asks it."""
    found = route(snap, cfg, task=task, protocol=protocol, catalog=catalog, lb=lb)
    if found.error or found.waiting or not found.default:
        return None, found
    b = choose(snap, cfg, task=task, protocol=protocol, catalog=catalog, lb=lb)
    served = served_by(b, cfg) if b is not None else ()
    return (served[0] if served else None), found


def offered(snap: Snapshot, cfg: Config, found: Route) -> list[Backend]:
    """The backends of `snap` a Route offers."""
    return [b for b in snap.backends if server_name(b, cfg) in found.servers]


def elsewhere(snap: Snapshot, cfg: Config, found: Route, task: str = CHAT, *, protocol: str | None = None,
              catalog=None) -> list[tuple[str, str | None]]:
    """What is LIVE but not offered to this request (`found` left it out) — (`<served name> (server <name>)`, the
    load balancer that server is attached to) each — for the 503's words: the client learns what it may name instead of being moved onto it. Only its own task's: another
    task's model is nothing it could name, and neither is a server's that does not answer the request's `protocol`
    (naming it would be refused 400)."""
    servers = table_of(cfg, catalog, snap.backends).servers
    return [(f"{m} (server {b.cluster})", s.load_balancer if (s := servers.get(b.cluster)) is not None else None)
            for b in snap.backends
            if b.live and server_name(b, cfg) not in found.servers and b.kind == CLUSTER and task_of(b, cfg) == task
            and protocols.speaks(protocols_of(b, snap, cfg, catalog), protocol)
            for m in served_by(b, cfg)]


def fleet_models(cfg: Config, catalog) -> frozenset[str]:
    """Every name THE CATALOG AND THE FLEET KNOW — a name held to "served as named or refused" (`resolve`, step 3):
    every catalog row by id and served name, whether or not a server of this fleet can launch it (a request naming
    it asked for THOSE weights: answered by a server running them, or refused saying who can run them, or that
    nobody here can), each row's `<id>@<variant>` it has a checkpoint for, and each ref a declared server names."""
    rows, refs = list(catalog.specs), []
    for c in (cfg.fleet.servers.values() if cfg.fleet is not None else ()):
        declared = ((c.model,) if c.model is not None else ()) + tuple(c.choices or ())
        rows += [m.spec for m in declared]
        refs += [m.ref for m in declared]                    # `<id>@<variant>`: a name of the fleet's, as declared
    # … and every row of the LIBRARY, staged in this deployment or not: known = in the catalog, whatever
    # `checkpoints` holds.
    return (frozenset(n for s in rows for n in (s.id, s.served_name, *variant_refs(s))) | frozenset(refs)
            | catalog.names())


def cluster_models(cfg: Config, catalog, name: str | None) -> frozenset[str]:
    """The names cluster `name` may serve, by id and served name: its declared `model` and `choices` (a one-host
    node's), or — a cluster whose Start names its model (the pair: no `model` declared) — every catalog row a cluster
    can launch. Empty for no such cluster."""
    from vllm_lb.catalog import CLUSTER_MODE
    c = cfg.fleet.servers.get(name) if cfg.fleet is not None and name else None
    if c is None:
        return frozenset()
    declared = ((c.model,) if c.model is not None else ()) + tuple(c.choices or ())
    refs = frozenset(m.ref for m in declared)
    if c.model is not None:
        # A NODE runs exactly the refs its fleet cluster declares — `<id>` the base weights, `<id>@<variant>` that
        # variant, never each other — under those rows' served names.
        return refs | frozenset(m.spec.served_name for m in declared)
    # THE PAIR's Start names its model AND its variant: every row a cluster can launch, as either.
    return refs | frozenset(n for s in catalog.for_mode(CLUSTER_MODE) for n in (s.id, s.served_name, *variant_refs(s)))


def choose_routed(snap: Snapshot, cfg: Config, exclude: frozenset[str] = frozenset(),
           *, require_lease: bool = True, model: str | None = None, exact: bool = False,
           task: str = CHAT, protocol: str | None = None, path: str | None = None, catalog=None,
           lb: str | None = None, prefer: str | None = None) -> tuple[Backend | None, Route]:
    """`exclude` = backends already tried for THIS request (failover walks the tiers).

    `prefer`: the url that last served this request's conversation (affinity.py) — taken first WITHIN the tier it is
    in, so a box holding the conversation's prompt cache gets the turn while it has room; full (a lower tier), gone or
    excluded, it is no preference and the ordinary choice stands.

    `require_lease=False` answers the SCALER's counterfactual — "would this be chosen if we
    held it?" — and is never passed by the proxy.

    `model`, `task`, `protocol`, `exact`, `catalog`, `lb`: what `route` is asked with — it says who may answer.

    Returns (the backend, THE ROUTE IT WAS CHOSEN FROM): what a turn keeps, so what it says of its choice (the
    X-Fleet-Default header: tagged | substitute | rule) is the choice made, never one recomputed later."""
    found = route(snap, cfg, model=model, task=task, protocol=protocol, exact=exact, path=path, catalog=catalog, lb=lb)
    if found.kind == NAMED and found.waiting:
        return None, found          # its model is being launched on a server still answering as another: waited for
    pool = offered(snap, cfg, found)
    # EACH CLUSTER BACKEND ANSWERS TO ITS OWN CLUSTER'S VIEW (`Snapshot.cluster_view_of`, keyed by `Backend.cluster`):
    # HELD is that cluster loop's word — its ranks up on boxes it holds and the head answering
    # (worklog/vllm-cluster-control-plane.md); its SEATS are its own `max_depth` (the pair's concurrency, a node's
    # declared seats — the classic boxes' `vllm_max_depth` never caps it; a cluster whose seats nobody declared has
    # none to be within, `busy`). One view for every cluster backend sent a held pair's traffic to an off node.
    # While the operator WANTS any cluster, no new request goes to classic vLLM: a claimed reservation makes
    # broker_parrot stop those servers, and a turn started on one would be cut off; the turn waits for the cluster.
    classic_allowed = not snap.cluster_wanted()

    def routable(b: Backend) -> bool:
        return b.kind != VLLM or classic_allowed

    leased = snap.leased_labels()
    # BROKER OFF (`LB_BROKER_ENABLED` unset): there is no broker to hold a lease from, so every configured
    # backend is the operator's own and a live one is routable as it stands — the cluster still answers to
    # its loop. The tiers are unchanged: a deep one is demoted.
    broker = cfg.broker_enabled
    if not broker:
        leased = {b.host_label for b in snap.backends if b.kind == VLLM and b.host_label}
    if not require_lease:
        # The counterfactual pretends every vLLM is held, tiers included.
        leased = {b.host_label for b in snap.backends if b.kind == VLLM and b.host_label}

    def held(b: Backend) -> bool:
        """Do we hold a broker lease on this server? NO LEASE, NO TRAFFIC.

        Every backend here is a broker_parrot service, but owning one is not holding it:
        serving from a sidecar the fleet did not give us is capacity taken without telling it.
        The gate lives in `choose` rather than in a tier so that the two tiers which BYPASS
        ordinary tiering — the deep-demotion tier and the penalised retry — cannot become
        exceptions to it.
        """
        if b.kind == CLUSTER:
            # Not a lease the scaler could ask for — held is the loop's word, in the counterfactual too.
            return bool(snap.cluster_view_of(b).get("held"))
        if not broker:
            return True                    # no broker, no lease to hold: the server is ours
        if not require_lease:
            # The COUNTERFACTUAL: "would this be chosen if we held it?" (the claim wait asks it).
            return True
        return b.host_label in leased or cfg.use_unleased_vllm

    def depth(b: Backend) -> int:
        """How many requests are ahead of us on this backend.

        `inflight` is OURS and is counted because the probe is up to `probe_interval_s` stale:
        without it, every turn arriving inside one interval reads the same pre-admission depth
        and they all pile onto the same backend (measured: 8 concurrent picks, one 2-slot box).
        """
        # max(), NOT sum: vLLM's `running` ALREADY counts the request we sent, so adding our
        # own `inflight` counted it twice and one of our turns demoted an idle two-slot box —
        # capping effective concurrency at 1 per box. `inflight` still carries the request in
        # the stale window before the next probe sees it, which is why it is not simply dropped.
        return b.waiting + max(b.running, b.inflight + b.routed)

    def busy(b: Backend) -> bool:
        # DEPTH, not waiting: a vLLM at its --max-num-seqs reports waiting=0 until someone is
        # actually behind, so a waiting-only test reads a completely full server as idle.
        # UNKNOWN depth counts as busy: a vLLM whose /metrics did not answer has no measured
        # pressure, and guessing "idle" hands it every request precisely when it is loaded.
        if b.kind == CLUSTER:
            # No seats known is no room known: busy, as an unknown depth is — demoted, never banned.
            seats = snap.cluster_view_of(b).get("max_depth")
            return not b.depth_known or not isinstance(seats, int) or depth(b) > seats
        return not b.depth_known or depth(b) > cfg.vllm_max_depth

    def tiers_over(pool: list[Backend]) -> list[list[Backend]]:
        # A vLLM queued deeper than the threshold drops below every server that has room: waiting an hour and
        # then 504ing is not fine. It stays in the list, last, so it is still chosen when nothing else is live
        # (demoted, not banned).
        ok = [b for b in pool if not busy(b)]
        deep = [b for b in pool if busy(b)]
        # `deep` is a DEMOTION, not an escape hatch: it is drawn from the same policy-filtered
        # field as every other tier. Built from the raw pool it did the opposite — a vLLM
        # excluded by `use_unleased_vllm` became reachable exactly when it was overloaded.
        allowed = (lambda b: True) if cfg.use_unleased_vllm else (
            lambda b: b.kind != VLLM or b.host_label in leased)
        return [
            [b for b in ok if b.kind == CLUSTER or (b.kind == VLLM and b.host_label in leased)],
            [b for b in ok if b.kind == VLLM] if cfg.use_unleased_vllm else [],
            [b for b in deep if allowed(b)],
        ]

    def pick(tiers: list[list[Backend]]) -> Backend | None:
        for tier in tiers:
            if tier:
                # The conversation's own box first (its prompt cache), then the shallowest queue; inflight and url
                # keep it deterministic.
                own = next((b for b in tier if prefer is not None and b.url == prefer), None)
                return own or min(tier, key=lambda b: (depth(b), b.inflight + b.routed, b.url))
        return None

    cands = [b for b in pool
             if _usable(b, snap.now) and b.url not in exclude and held(b) and routable(b)]
    chosen = pick(tiers_over(cands))
    if chosen is not None:
        return chosen, found
    # Nothing unpenalised is left. A penalty is a PREFERENCE ("try anyone else first"), never
    # a ban: a backend that is merely failing still beats no backend at all, and refusing the
    # turn outright would be the worse of the two outcomes. Only `exclude` — this request has
    # already tried it — is absolute.
    penalised = [b for b in pool
                 if b.live and b.penalty_until > snap.now and b.url not in exclude and held(b)
                 and routable(b)]
    return pick(tiers_over(penalised)), found


def choose(snap: Snapshot, cfg: Config, exclude: frozenset[str] = frozenset(), **kw) -> Backend | None:
    """`choose_routed`'s backend alone."""
    return choose_routed(snap, cfg, exclude, **kw)[0]


def served_by(backend: Backend, cfg: Config) -> tuple[str, ...]:
    """The model ids this backend answers to: exactly what its /v1/models said (nothing known ⇒ leave requests
    alone)."""
    return tuple(backend.served_models)


def rewrite_effort(body: dict, backend: Backend, cfg: Config) -> dict:
    """Map the client's reasoning-effort word onto one the backend's chat template knows.

    Claude Code sends `output_config: {"effort": "high"}` (captured from the wire); vLLM serves
    the Anthropic Messages API natively and hands that straight to the template. qwen3.8's
    template accepts `low`/`medium`/`xhigh` and raises on anything else — so `high` and `max`,
    which ARE Claude Code's own ladder, made EVERY real session 500 in ~4 ms while a loaded
    model sat at 0% GPU. Hand-written probes carry no `output_config`, which is why three
    deploys looked green.

    Config-driven rather than hardcoded here: the next model will have a different ladder.
    Returns the same dict when nothing changes.
    """
    out = body
    for field, key in (("output_config", "effort"), ("chat_template_kwargs", "reasoning_effort")):
        section = body.get(field)
        if not isinstance(section, dict):
            continue
        have = section.get(key)
        want = cfg.effort_map.get(have) if isinstance(have, str) else None
        if have == EFFORT_OFF:
            # "off" is no effort word: the backend gets thinking DISABLED in the form its API reads —
            # Anthropic's `thinking` block, or the template's own `enable_thinking` switch.
            if out is body:
                out = dict(body)
            rest = {k: v for k, v in section.items() if k != key}
            if field == "chat_template_kwargs":
                out[field] = {**rest, "enable_thinking": False}
            else:
                out["thinking"] = {"type": "disabled"}
                if rest:
                    out[field] = rest
                else:
                    del out[field]
            continue
        if want is None or want == have:
            continue
        if out is body:
            out = dict(body)
        out[field] = {**section, key: want}
    return out


#: THE CALLER'S PRIORITY (operator 2026-10-28): an integer, LOWER = SOONER — vLLM's own direction (config/scheduler.py
#: "lower value means earlier handling", ties by arrival) and SGLang's under --schedule-low-priority-values-first. Every
#: launch turns priority scheduling on (tp-rank, the node's compose), with no header the engine's default 0.
PRIORITY_HEADER = "X-Priority"
#: The paths whose JSON body the engines read `priority` from — their OpenAI request models (vLLM chat_completion/
#: completion protocol, SGLang openai/protocol.py) and the Anthropic /v1/messages adapter of the fleet's patched images
#: (deploy/images/vllm/priority/priority.patch; upstream's adapter drops the field), and POST /v1/systemone: vLLM's
#: decision request carries the same integer `priority`. An engine whose decision server has none (llama.cpp
#: refuses an unknown field) is in catalog.ENGINE_DROPS_PRIORITY and the header is refused for it. Anything else — an
#: upload, an embedding — would drop it: refused.
PRIORITY_PATHS = ("/v1/chat/completions", "/v1/completions", "/v1/messages", *protocols.PATHS[protocols.SYSTEMONE])
_PRIORITY = re.compile(r"-?\d{1,9}")


def priority_of(raw: str | None, path: str, body) -> int | None:
    """The priority `X-Priority` asks for — None with no header — or ValueError: a value that is no integer, a path whose
    engine would DROP it (both engines ignore a field their request model lacks), or a body naming another one."""
    if raw is None:
        return None
    value = raw.strip()
    if not _PRIORITY.fullmatch(value):
        raise ValueError(f"{PRIORITY_HEADER} must be an integer of up to 9 digits (lower = sooner), got {raw!r}")
    if path not in PRIORITY_PATHS:
        raise ValueError(f"{PRIORITY_HEADER} reaches the engine as the body's `priority`, which only "
                         f"{' and '.join(PRIORITY_PATHS)} read — {path} would drop it")
    if not isinstance(body, dict):
        raise ValueError(f"{PRIORITY_HEADER} rides a JSON body's `priority`; this body is not a JSON object")
    if "priority" in body and body["priority"] != int(value):
        raise ValueError(f"{PRIORITY_HEADER} {value} and the body's priority {body['priority']!r} disagree: send one")
    return int(value)


def priority_refusal(engine: str | None) -> str:
    """Why `engine` would DROP an integer priority — "" where it schedules by one (vLLM, SGLang: every launch turns it
    on) or where no engine is known. The proxy refuses the header (400) for a backend running such an engine, once the
    backend is chosen (`proxy.engine_of_backend`), exactly as it refuses a path that would drop it."""
    why = ENGINE_DROPS_PRIORITY.get(engine or "", "")
    return f"{PRIORITY_HEADER} reaches the engine as the body's `priority`, and {why}" if why else ""


def body_priority_refusal(engine: str | None, value) -> str:
    """Why `engine` would DROP the `priority` the caller put in its own body — "" where it reads that value: an engine
    outside ENGINE_DROPS_PRIORITY reads any, and one inside it reads only the values ENGINE_PRIORITY_WORDS lists for it
    (TensorFold: "background"; llama.cpp: none). The same 400 as the header's, once the backend is chosen."""
    why = ENGINE_DROPS_PRIORITY.get(engine or "", "")
    if not why or (isinstance(value, str) and value in ENGINE_PRIORITY_WORDS.get(engine or "", frozenset())):
        return ""
    return f"a body `priority` of {value!r} is dropped by the engine: {why}"


#: The page's toggle (the REQUESTS card's square, POST /lb/requests/<id>/priority): one step sooner than a request
#: naming none (0). Under SGLang's own preemption threshold (10), so it orders the queue and never evicts a running turn.
PRIORITY_GUI = -1


def priority_lock(path: str, committed: bool) -> str | None:
    """Why a turn's priority can no longer move — None while it can: the engine would drop the field on its path, or
    the client has its answer's first byte (the engine admitted it into its batch, where neither engine changes it)."""
    if path not in PRIORITY_PATHS:
        return f"{path}: the engine's adapter carries no priority field — it would be dropped"
    if committed:
        return "streaming: the engine is answering it; a running request's priority is fixed"
    return None


def rewrite_priority(body: dict, priority: int | None) -> dict:
    """The body with the caller's `priority` set; the same dict when there is none."""
    return body if priority is None else {**body, "priority": priority}


def rewrite_model(body: dict, backend: Backend, cfg: Config) -> dict:
    """The request's `model` becomes what the backend actually serves. Clients name the
    fleet's model loosely (`qwen3.6`, `qwen3.8:latest`, whatever their config says) and the
    served id changes when the operator reseeds a sidecar; the LB absorbs that here so no
    client needs a config change. Returns the same dict when nothing changes."""
    served = served_by(backend, cfg)
    if not served or body.get("model") in served:
        return body
    out = dict(body)
    out["model"] = served[0]
    return out
