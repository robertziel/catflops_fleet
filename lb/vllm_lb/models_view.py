"""`GET /v1/models`, synthesized: EVERY model a request naming it would be routed to right now, each once, with the
server it would reach (`server`: its name in the fleet's `servers:`), the load balancer that server is attached to
(`load_balancer`), that server's context window (`max_model_len`), the API families it answers (`protocols`,
protocols.py) and `default`: is it what a request of its task naming NO model reaches right now. THE DEFAULT ROUTE'S MODELS COME FIRST — what a request naming no model reaches: fullclaudevllm sizes
Claude Code's context from `data[0]`, and the chat budgets an unnamed turn to the first entry. "Would be routed" is the
router's own rule (`choose`: held, its own cluster view, leases), never a second definition of what is running.
Nothing a request would reach: no model is listed — never a stand-in (the fallback is retired). Live 2026-10-17: the
list was the default route's alone, so a client discovering models never saw the gui node's MAI-UI.
The window is the hub's resolved one (served_window.py) — for TensorFold, which lists none, the launch's."""
from __future__ import annotations

from vllm_lb.config import Config
from vllm_lb.catalog import TASKS
from vllm_lb.router import choose, protocols_of, server_name, table_of, task_of
from vllm_lb.state import CLUSTER, VLLM, Snapshot


def models_payload(snap: Snapshot, cfg: Config, catalog=None, lb: str | None = None) -> dict:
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
    return {
        "object": "list",
        "data": [{"id": i, "object": "model", "owned_by": "vllm-lb", "max_model_len": b.max_model_len,
                  # WHERE the window came from (served_window.py: its own listing, or its launch) — and, when it is
                  # null, WHY: a client refusing to start can say what the gateway could not determine.
                  "max_model_len_source": b.window_source,
                  **({"max_model_len_why": b.window_why} if b.max_model_len is None and b.window_why else {}),
                  "server": server_name(b, cfg),
                  "load_balancer": (lambda s: s.load_balancer if s is not None else None)(servers.get(server_name(b, cfg))),
                  "default": i in unnamed,
                  # the API families that server answers (protocols.py); null = nothing states them
                  "protocols": (lambda ps: None if ps is None else list(ps))(protocols_of(b, snap, cfg, catalog))}
                 for i, b in listed.items()],
    }
