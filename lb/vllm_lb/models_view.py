"""`GET /v1/models`, synthesized: EVERY model a request naming it would be routed to right now, each once, with the
server it would reach (`server`: its name in the fleet's `servers:`), the load balancer that server is attached to
(`load_balancer`), that server's context window (`max_model_len`), the API families it answers (`protocols`,
protocols.py) and `default`: is it what a request of its task naming NO model reaches right now. THE DEFAULT ROUTE'S MODELS COME FIRST — what a request naming no model reaches: fullclaudevllm sizes
Claude Code's context from `data[0]`, and the chat budgets an unnamed turn to the first entry. "Would be routed" is the
router's own rule (`choose`: held, its own cluster view, leases), never a second definition of what is running.
Nothing a request would reach: no model is listed — never a stand-in (the fallback is retired). Live 2026-10-17: the
list was the default route's alone, so a client discovering models never saw the gui node's MAI-UI.
The window is the LOAD BALANCER'S ESTABLISHED one for a server attached to a load balancer with one (lb_window.py:
what its longest-serving live server reports; every server it routes to serves exactly that, `max_model_len_source:
load_balancer`); else the hub's resolved one (served_window.py) —
for TensorFold, which lists none, the launch's.

STANDARD SHAPES, extras additive only (operator 2026-12-05: "Ensure we follow openai and anthropic API standards"):
  * OpenAI `GET /v1/models` (API reference, Models → List): `{"object": "list", "data": [{"id", "object": "model",
    "created": <unix seconds>, "owned_by"}]}`; `GET /v1/models/{model}` (Retrieve) is one such object. `created` is
    0 (the epoch) for every model: no model's release date is known here, and a value that moved on every call
    (vLLM's own listing time) would tell a client caching the list that every model changed.
  * Anthropic `GET /v1/models` (API reference, Models → List; a request carrying `anthropic-version`):
    `{"data": [{"type": "model", "id", "display_name", "created_at": <RFC 3339>}], "has_more", "first_id",
    "last_id"}` with `limit` (default 20, 1-1000), `before_id`, `after_id`; `GET /v1/models/{model_id}` is one
    ModelInfo (`anthropic_models`, `anthropic_model`) — and, as Anthropic's Retrieve resolves an alias to the model ID,
    `GET /v1/models/default` there is THE REAL MODEL's ModelInfo (`retrieve(..., resolve_alias=True)`). `created_at`
    is the epoch (the reference: "may be an epoch value if the release date is unknown"); `max_input_tokens` is the
    server's context window where known.
THE PROTOCOL: the alias is what a request of the client's API reaches — an Anthropic listing asks for a server
answering `anthropic_messages` (`models_payload(..., protocol=)`), an OpenAI one for any.
THE DEFAULT ALIAS (default_model.py): one more entry, `id: "default"`, LAST (data[0] stays the default route's real
model: fullclaudevllm and the chat read it), listed only while the default reaches a ready server, carrying the real
model it reaches (`default_of`), `alias: true` and `default: false` (ONE entry has `default: true`, the real model —
clients pick by that flag), why (`default_reason`: tagged | substitute | rule) and the tag (`default_tag`: the tagged model, null for none).
Each real entry says whether it is its load balancer's tagged model (`default_tagged`: true/false)."""
from __future__ import annotations

import datetime

from vllm_lb import lb_window
from vllm_lb.config import Config
from vllm_lb.catalog import CHAT, TASKS
from vllm_lb.load_balancers import ALIAS, held_like
from vllm_lb.router import candidates, choose, default_of, protocols_of, server_name, table_of, task_of
from vllm_lb.state import CLUSTER, VLLM, Snapshot

#: Who owns a listed model, in OpenAI's `owned_by`: this gateway.
OWNED_BY = "vllm-lb"
#: Anthropic's list page size: default and bounds (API reference, Models → List `limit`).
ANTHROPIC_LIMIT, ANTHROPIC_LIMIT_MAX = 20, 1000


def models_payload(snap: Snapshot, cfg: Config, catalog=None, lb: str | None = None,
                   protocol: str | None = None) -> dict:
    """GET /v1/models: every model a request may name, each with the backend a request naming it reaches now.
    `lb`: asked on that load balancer's OWN PORT — only what a request there reaches (its servers, its task)."""
    listed: dict[str, object] = {}                  # model id -> the backend a request naming it reaches
    servers = table_of(cfg, catalog, snap.backends).servers
    scope = cfg.load_balancers.get(lb) if lb is not None and cfg.load_balancers is not None else None
    tasks = TASKS if lb is None else ((scope.task,) if scope is not None else ())

    def mine(b) -> bool:
        s = servers.get(server_name(b, cfg))
        return lb is None or (s is not None and s.load_balancer == lb)

    def add(ids, backend) -> None:
        for i in ids:
            listed.setdefault(i, backend)

    default = choose(snap, cfg, lb=lb, **({"task": tasks[0]} if lb is not None and tasks else {})) if tasks else None
    if default is not None and default.kind in (VLLM, CLUSTER):
        add(default.served_models, default)
    for b in snap.backends:
        if b.kind in (VLLM, CLUSTER) and mine(b) and task_of(b, cfg) in tasks:
            for m in b.served_models:
                if m not in listed and (reached := choose(snap, cfg, model=m, task=task_of(b, cfg), lb=lb)) is not None:
                    add((m,), reached)
    # WHAT AN UNNAMED REQUEST REACHES, per task: the served names of the backend `choose` gives it now.
    unnamed = {m for task in tasks if (b := choose(snap, cfg, task=task, lb=lb)) is not None for m in b.served_models}
    held = {}                                    # server -> the (load balancer, model) window it is held to, read once
    table, everyone = table_of(cfg, catalog, snap.backends), candidates(snap, cfg, catalog)
    by_name = {c.server: c for c in everyone}

    def _held(b):
        n = server_name(b, cfg)
        if n not in held:
            s, c = servers.get(n), by_name.get(n)
            ws = (held_like(table, s.load_balancer, everyone, c, snap.extra.get("window_records"))
                  if s is not None and s.load_balancer is not None and c is not None else [])
            held[n] = ws[0] if ws else None             # a server routed is on every one of them: they are equal
        return held[n]

    def window(b) -> tuple[int | None, str | None]:
        """THE WINDOW A CLIENT SIZES ITSELF BY: its (load balancer, model)'s window (lb_window.py: its RECORD, else what
        the longest-serving live server of that model there serves — routing holds every server of it to exactly that,
        load_balancers.off_window, so it is the number every turn of the conversation gets, whichever replica takes
        it); a server on none, or with none established, its own resolved one."""
        w = _held(b)
        return (w.tokens, lb_window.SOURCE) if w is not None else (b.max_model_len, b.window_source)

    def read_from(b) -> dict:
        """WHO the established window was READ from and how (served_window.py: its own listing, or its launch) — the
        provenance a (load balancer, model)'s window keeps: {"max_model_len_read_from": {server, source}}, {} for none."""
        w = _held(b)
        if w is None:
            return {}
        src = next((x.window_source for x in snap.backends if server_name(x, cfg) == w.server), None)
        return {"max_model_len_read_from": {"server": w.server, "source": src}}
    # EACH ENTRY'S TAG: is it the tagged default model of the load balancer its server is attached to (the tag may name
    # the ref, the listing shows the served name — `Candidate.serves` is the one name resolution)?
    tags = snap.extra.get("default_tags") or {}
    cands = {c.server: c for c in candidates(snap, cfg, catalog)}

    def tagged(i: str, b) -> bool:
        s = servers.get(server_name(b, cfg))
        tag = tags.get(s.load_balancer) if s is not None and s.load_balancer else None
        c = cands.get(server_name(b, cfg))
        return tag is not None and (tag == i or (c is not None and c.serves(tag) and i in c.served))
    created = 0                      # the epoch: no release date is known here (module docstring)
    data = [{"id": i, "object": "model", "created": created, "owned_by": OWNED_BY, "max_model_len": window(b)[0],
                  # WHERE the window came from (the load balancer's; else served_window.py: its own listing, or its
                  # launch) — and, when it is null, WHY: a client refusing to start can say what the gateway could
                  # not determine.
                  "max_model_len_source": window(b)[1], **read_from(b),
                  **({"max_model_len_why": b.window_why} if window(b)[0] is None and b.window_why else {}),
                  "server": server_name(b, cfg),
                  "load_balancer": (lambda s: s.load_balancer if s is not None else None)(servers.get(server_name(b, cfg))),
                  "default": i in unnamed, "alias": False,
                  "default_tagged": tagged(i, b),
                  # the API families that server answers (protocols.py); null = nothing states them
                  "protocols": (lambda ps: None if ps is None else list(ps))(protocols_of(b, snap, cfg, catalog))}
                 for i, b in listed.items()]
    # THE ALIAS: what a request naming `default` (or no model) on this port reaches now — the chat task's on the main
    # port, the load balancer's own task on its port. Nothing ready: no alias (never a stand-in).
    if tasks:
        real, found = default_of(snap, cfg, task=CHAT if CHAT in tasks else tasks[0], protocol=protocol,
                                 catalog=catalog, lb=lb)
        entry = next((d for d in data if d["id"] == real), None) if real is not None else None
        if entry is not None:
            # `default: False` + `alias: True`: exactly one entry carries the default flag — the real model — because
            # clients pick the default by it (two flagged entries made fullclaudevllm refuse to start, 2026-12-05).
            data.append({**entry, "id": ALIAS, "default": False, "alias": True, "default_tag": found.tagged,
                         "default_of": real, "default_reason": found.default})
    return {"object": "list", "data": data}


def retrieve(payload: dict, model_id: str, *, resolve_alias: bool = False) -> dict | None:
    """`GET /v1/models/{id}`: the listed object, or None when the listing has no such id. `resolve_alias`
    (Anthropic's Retrieve: "Model identifier or alias") — the alias answers as the real model it reaches now."""
    found = next((d for d in payload.get("data", []) if d.get("id") == model_id), None)
    if resolve_alias and found is not None and "default_of" in found:
        return next((d for d in payload.get("data", []) if d.get("id") == found["default_of"]), found)
    return found


def _rfc3339(seconds: int) -> str:
    return datetime.datetime.fromtimestamp(seconds, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def anthropic_model(entry: dict) -> dict:
    """One listed model as Anthropic's ModelInfo: `type`, `id`, `display_name` (the id: no other name is known),
    `created_at` (RFC 3339) — then the listing's own fields, additive."""
    extra = {k: v for k, v in entry.items() if k not in ("id", "object", "created", "owned_by")}
    return {"type": "model", "id": entry["id"], "display_name": entry["id"],
            "created_at": _rfc3339(entry.get("created") or 0), "max_input_tokens": entry.get("max_model_len"),
            **extra}


def anthropic_models(payload: dict, query: dict[str, list[str]]) -> tuple[int, dict]:
    """Anthropic `GET /v1/models` from the listing: (status, body) — a page of `limit` after `after_id` / before
    `before_id`, with `has_more`, `first_id`, `last_id`; 400 `invalid_request_error` for a bad `limit` or both
    cursors, in Anthropic's error shape."""
    def bad(message: str) -> tuple[int, dict]:
        return 400, {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    raw = (query.get("limit") or [str(ANTHROPIC_LIMIT)])[-1]
    try:
        limit = int(raw)
    except ValueError:
        return bad(f"limit must be an integer from 1 to {ANTHROPIC_LIMIT_MAX}, got {raw!r}")
    if not 1 <= limit <= ANTHROPIC_LIMIT_MAX:
        return bad(f"limit must be from 1 to {ANTHROPIC_LIMIT_MAX}, got {limit}")
    after, before = (query.get("after_id") or [None])[-1], (query.get("before_id") or [None])[-1]
    if after is not None and before is not None:
        return bad("give after_id or before_id, not both")
    items = [anthropic_model(d) for d in payload.get("data", [])]
    ids = [m["id"] for m in items]
    if after is not None or before is not None:
        cursor = after if after is not None else before
        if cursor not in ids:
            return bad(f"{'after_id' if after is not None else 'before_id'} {cursor!r} is no listed model")
    if before is not None:
        end = ids.index(before)
        page, more = items[max(0, end - limit):end], end - limit > 0
    else:
        start = ids.index(after) + 1 if after is not None else 0
        page, more = items[start:start + limit], start + limit < len(items)
    return 200, {"data": page, "has_more": more, "first_id": page[0]["id"] if page else None,
                 "last_id": page[-1]["id"] if page else None}
