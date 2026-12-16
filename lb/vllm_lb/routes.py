"""THE GATEWAY'S ROUTES — the load balancers and each server's attachment, read from the fleet file at boot and
changed from the panel, every change SAVED to the fleet file (docs/design/load-balancers.md §6; operator
2026-12-03: "a drag saves to the fleet file").

Every change is a whole new state, held to the same invariants as the file (`load_balancers.check`) and refused in its
words; the proxy then writes it into the fleet file (`apply_to`, through vllm_lb/fleet_store.py — the loader reads the
result before it is written) and swaps it in only once it is written. So the routes a gateway routes by are always the
ones its fleet file states: a restart reads back what the panel last did. (Until 2026-12-03 a change lived for the run only
and the panel offered the YAML to paste; that view is gone — the file IS the record.)

  attach / detach     move one server's attachment (a classic server's too); in-flight turns finish where they are.
                      An attached server JOINS the load balancer's `loose` order: back in its parked place when a
                      detach from that load balancer left one, else at the end — dragged onto a load balancer, it
                      takes that load balancer's requests that name no model.
  create / edit       a load balancer; `edit` changes default, names and loose — its task is what it IS
  delete              only one no server is attached to

`parked` (the place a detached server left) is kept IN MEMORY only: the fleet file states where servers are, not
where they were. After a restart, a server attached back joins at the end.

`Routes` is immutable: each change returns the next one, and the proxy swaps it into its Config
(`Config.load_balancers`, `Config.attachments`) — what `router.table_of` reads on the next request.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Mapping

from vllm_lb.load_balancers import LoadBalancer, Server, Table, check

#: A load balancer's name: what a fleet key may be (fleet._NAME); `none` is the word for no attachment.
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
DETACHED = "none"
REFUSE = "refuse"
KEYS = ("task", "default", "names", "loose", "port")
#: `port`: the load balancer's own endpoint — a TCP port, or null for none (the fleet file writes `none`).
EDITABLE = ("default", "names", "loose", "port")
#: How the fleet file says "no endpoint of its own" (fleet.NO_PORT).
NO_PORT = "none"


class RouteRefused(ValueError):
    """A change to the routes that is refused, with the HTTP status and error type the API answers it with."""

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(message)
        self.status, self.kind = status, kind


def _loose(where: str, raw: Any) -> tuple[tuple[str, ...], ...] | None:
    """A `loose` value as the API and the fleet file state it: `refuse`, or a list whose entries are a server or a
    list of servers."""
    if raw == REFUSE:
        return None
    if not isinstance(raw, list) or any(
            not (isinstance(e, str) or (isinstance(e, list) and e and all(isinstance(n, str) for n in e)))
            for e in raw):
        raise RouteRefused(400, "bad_request", f"{where}.loose must be `{REFUSE}`, or a list whose entries are a "
                                               f"server or a list of servers walked as one, got {raw!r}")
    return tuple((e,) if isinstance(e, str) else tuple(e) for e in raw)


def _fields(where: str, body: Any, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> dict:
    if not isinstance(body, dict):
        raise RouteRefused(400, "bad_request", f"{where}: the body is a JSON object of {', '.join(required + optional)}")
    unknown = sorted(set(body) - set(required) - set(optional))
    missing = [k for k in required if k not in body]
    if unknown or missing:
        raise RouteRefused(400, "bad_request", f"{where} takes {', '.join(required + optional)}"
                           + (f"; missing {', '.join(missing)}" if missing else "")
                           + (f"; unknown {', '.join(unknown)}" if unknown else ""))
    if "default" in body and not isinstance(body["default"], bool):
        raise RouteRefused(400, "bad_request", f"{where}.default must be true or false, got {body['default']!r}")
    if "names" in body and (not isinstance(body["names"], list) or any(not isinstance(n, str) for n in body["names"])):
        raise RouteRefused(400, "bad_request", f"{where}.names must be a list of names (exact, or prefix*)")
    if "port" in body and body["port"] is not None and (
            isinstance(body["port"], bool) or not isinstance(body["port"], int) or not 0 < body["port"] < 65536):
        raise RouteRefused(400, "bad_request", f"{where}.port must be a TCP port (1-65535) inside the gateway's "
                                               f"LB_ENDPOINT_PORTS, or null for no endpoint of its own; got "
                                               f"{body['port']!r}")
    if "task" in body and not isinstance(body["task"], str):
        raise RouteRefused(400, "bad_request", f"{where}.task must be a task's name, got {body['task']!r}")
    return body


def _restored(now: tuple, before: tuple, server: str) -> tuple:
    """The `loose` order `now` with `server` back where it stood in `before`: beside the servers of its old entry
    that are still walked together — the entry keeps the order it has NOW (an edit may have restated it), and the
    server goes in ahead of the first of them that stood after it then — else as an entry of its own before the
    first entry that came after it then."""
    at = next(i for i, entry in enumerate(before) if server in entry)
    mates = [s for s in before[at] if s != server]
    after = set(before[at][before[at].index(server) + 1:])
    for i, entry in enumerate(now):
        if any(m in entry for m in mates):
            k = next((k for k, s in enumerate(entry) if s in after), len(entry))
            return (*now[:i], (*entry[:k], server, *entry[k:]), *now[i + 1:])
    later = {s for entry in before[at + 1:] for s in entry}
    i = next((i for i, entry in enumerate(now) if later & set(entry)), len(now))
    return (*now[:i], (server,), *now[i:])


@dataclass(frozen=True)
class Routes:
    """The load balancers and every server's attachment (None = detached). `servers`: every server as routing knows
    it, attachment aside."""

    load_balancers: Mapping[str, LoadBalancer]
    attachments: Mapping[str, str | None]
    servers: Mapping[str, Server]
    #: A detached server's PLACE: server → (the load balancer it was detached from, that one's `loose` order then,
    #: with every server parked before it still in place: `_whole`) —
    #: so attaching it back there returns it to where it stood (`attach`). Detach and attach are each other's inverse.
    parked: Mapping[str, tuple] = MappingProxyType({})

    @classmethod
    def of_fleet(cls, fleet, parked: Mapping[str, tuple] = MappingProxyType({})) -> "Routes":
        """The routes the fleet file states (fleet.Fleet) — with the `parked` places of servers it leaves detached
        from a load balancer it still has (a place kept from before a write or a hand edit; any other is dropped)."""
        from vllm_lb.fleet import routing_servers
        table = routing_servers(fleet.load_balancers, fleet.servers, fleet.backends)
        attached = {n: s.load_balancer for n, s in table.servers.items()}
        kept = {s: p for s, p in parked.items()
                if s in attached and attached[s] is None and p[0] in fleet.load_balancers}
        return cls(MappingProxyType(dict(fleet.load_balancers)), MappingProxyType(attached),
                   MappingProxyType(dict(table.servers)), MappingProxyType(kept))

    # ── the next state ──────────────────────────────────────────────────────────

    def _next(self, load_balancers: Mapping[str, LoadBalancer], attachments: Mapping[str, str | None],
              parked: Mapping[str, tuple] | None = None) -> "Routes":
        """The state with these load balancers and attachments (and `parked` places; None: as they are) — or
        RouteRefused 409 in `check`'s words."""
        servers = {n: Server(s.name, s.task, attachments.get(n), s.ref, s.can_run, s.recipe) for n, s in self.servers.items()}
        try:
            check(Table(dict(load_balancers), servers), "this run")
        except ValueError as exc:
            raise RouteRefused(409, "routes_refused", str(exc)) from None
        return Routes(MappingProxyType(dict(load_balancers)), MappingProxyType(dict(attachments)), self.servers,
                      MappingProxyType(dict(self.parked if parked is None else parked)))

    def _server(self, name: str) -> Server:
        if name not in self.servers:
            raise RouteRefused(404, "server_unknown",
                               f"no server {name!r}: the fleet declares {', '.join(self.servers) or 'none'}")
        return self.servers[name]

    def _lb(self, name: str) -> LoadBalancer:
        if name not in self.load_balancers:
            raise RouteRefused(404, "load_balancer_unknown", f"no load balancer {name!r}: there are "
                                                             f"{', '.join(self.load_balancers) or 'none'}")
        return self.load_balancers[name]

    def _unlisted(self, server: str) -> dict[str, LoadBalancer]:
        """The load balancers with `server` taken out of every `loose` order (an entry left empty goes with it)."""
        out = {}
        for n, lb in self.load_balancers.items():
            loose = lb.loose if lb.loose is None else tuple(
                e for e in (tuple(s for s in entry if s != server) for entry in lb.loose) if e)
            out[n] = replace(lb, loose=loose)
        return out

    def _whole(self, name: str) -> tuple:
        """Load balancer `name`'s `loose` order with EVERY server parked from it back in its place — the order a
        detach records. Every place parked from one load balancer holds this SAME order (a detach records it, an
        edit re-bases them on it: `_rebased`), so any number of parked servers return to it whichever is attached
        back first; places that each remembered their own moment disagreed once the order was edited between two
        detaches."""
        for home, before in self.parked.values():
            if home == name:
                return before
        return self.load_balancers[name].loose

    def _rebased(self, name: str, loose) -> dict:
        """The parked places after load balancer `name`'s order was edited to `loose`: those parked from it all
        keep ONE order — the edited one with each parked server put back where it stood (in the order they left) —
        or, when the edit states no order (`refuse`), none: there is no place to come back to."""
        mine = [(s, before) for s, (home, before) in self.parked.items() if home == name]
        others = {s: p for s, p in self.parked.items() if p[0] != name}
        if not mine or not isinstance(loose, tuple):
            return others
        whole = loose
        for server, before in mine:
            whole = _restored(whole, before, server)
        return {**others, **{server: (name, whole) for server, _ in mine}}

    def attach(self, server: str, body: Any) -> "Routes":
        """`server` attached to the load balancer `body` names — moved from the one it was on, and so out of that
        one's `loose` order — and JOINED to the new one's: BACK where a detach took it from, its place in the order
        (`parked`), so detach then attach changes nothing; else as an entry of its own at the end. A load balancer
        that takes served names only (`loose: refuse`) has no order to join."""
        self._server(server)
        body = _fields(f"attach {server}", body, ("load_balancer",))
        name = body["load_balancer"]
        if not isinstance(name, str) or name == DETACHED:
            raise RouteRefused(400, "bad_request", f"attach {server}: load_balancer names a load balancer "
                                                   f"({', '.join(self.load_balancers) or 'there are none'}); "
                                                   f"to attach it to none, POST …/detach")
        self._lb(name)
        if self.attachments.get(server) == name:
            raise RouteRefused(409, "already_attached", f"server {server!r} is already attached to {name}")
        lbs = self._unlisted(server)
        place = self.parked.get(server)
        lb = lbs[name]
        if lb.loose is not None:
            joined = (_restored(lb.loose, place[1], server) if place is not None and place[0] == name
                      else (*lb.loose, (server,)))
            lbs[name] = replace(lb, loose=joined)
        return self._next(lbs, {**self.attachments, server: name},
                          {s: p for s, p in self.parked.items() if s != server})

    def renamed(self, old: str, new: str) -> "Routes":
        """Server `old` called `new` — in its load balancer's `loose` order, its attachment and its parked place, each
        where it was."""
        def swap(n):
            return new if n == old else n
        lbs = {n: replace(lb, loose=lb.loose if lb.loose is None else tuple(tuple(swap(s) for s in e) for e in lb.loose))
               for n, lb in self.load_balancers.items()}
        servers = {swap(n): (replace(s, name=new) if n == old else s) for n, s in self.servers.items()}
        return Routes(MappingProxyType(lbs), MappingProxyType({swap(n): a for n, a in self.attachments.items()}),
                      MappingProxyType(servers), MappingProxyType({swap(n): p for n, p in self.parked.items()}))

    def detach(self, server: str) -> "Routes":
        """`server` attached to nothing: no request reaches it. It leaves its load balancer's `loose` order."""
        self._server(server)
        if self.attachments.get(server) is None:
            raise RouteRefused(409, "already_detached", f"server {server!r} is attached to no load balancer")
        was = self.load_balancers[self.attachments[server]]
        parked = {s: p for s, p in self.parked.items() if s != server}
        if server in was.listed:
            parked[server] = (was.name, self._whole(was.name))
        return self._next(self._unlisted(server), {**self.attachments, server: None}, parked)

    def create(self, body: Any) -> "Routes":
        """A new load balancer, from `{task, name}` (the panel prefills the name from the task) and, optionally, its
        `default`, `names`, `loose` and `port` (its own endpoint: a port inside LB_ENDPOINT_PORTS, or null). Unstated:
        no names, an empty order, no endpoint (the runner's "+ New" offers the lowest free port, so a port is the
        operator's choice, written), and `default` true exactly when no load balancer of its task is the default
        already — the first of a task takes the requests that name no model."""
        body = _fields("a new load balancer", body, ("name", "task"), ("default", "names", "loose", "port"))
        name = body["name"]
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name == DETACHED:
            raise RouteRefused(400, "bad_request", f"a load balancer's name is letters, digits, '.', '_' or '-' "
                                                   f"(and never `{DETACHED}`), got {name!r}")
        if name in self.load_balancers:
            raise RouteRefused(409, "load_balancer_exists", f"load balancer {name} exists: choose another name, or "
                                                            f"edit it (POST /lb/load-balancers/{name})")
        default = body.get("default", not any(lb.default for lb in self.load_balancers.values()
                                              if lb.task == body["task"]))
        lb = LoadBalancer(name, body["task"], default, tuple(body.get("names", ())),
                          _loose(f"load balancer {name}", body.get("loose", [])), port=body.get("port"))
        return self._next({**self.load_balancers, name: lb}, self.attachments)

    def edit(self, name: str, body: Any) -> "Routes":
        was = self._lb(name)
        if isinstance(body, dict) and "task" in body:
            raise RouteRefused(400, "bad_request", (
                f"load balancer {name}: its task cannot be changed (it routes {was.task}, and so do the servers "
                f"attached to it) — create a load balancer of the other task (POST /lb/load-balancers) and attach "
                f"servers to that; what an edit takes: {', '.join(EDITABLE)}"))
        body = _fields(f"load balancer {name}", body, (), EDITABLE)
        if not body:
            raise RouteRefused(400, "bad_request", f"load balancer {name}: name what to change — "
                                                   f"{', '.join(EDITABLE)} (its task is what it is)")
        lb = LoadBalancer(name, was.task, body.get("default", was.default),
                          tuple(body["names"]) if "names" in body else was.names,
                          _loose(f"load balancer {name}", body["loose"]) if "loose" in body else was.loose,
                          port=body["port"] if "port" in body else was.port)
        return self._next({**self.load_balancers, name: lb}, self.attachments,
                          self._rebased(name, lb.loose) if "loose" in body else None)

    def delete(self, name: str) -> "Routes":
        self._lb(name)
        held = [s for s, lb in self.attachments.items() if lb == name]
        if held:
            raise RouteRefused(409, "load_balancer_in_use", f"load balancer {name!r} still has {', '.join(held)} "
                                                            f"attached: detach or move them first")
        return self._next({n: lb for n, lb in self.load_balancers.items() if n != name}, self.attachments)

    # ── what the panel reads ────────────────────────────────────────────────────

    def view(self, routed: Mapping[str, int] = MappingProxyType({}),
             refused: Mapping[str, int] = MappingProxyType({})) -> list[dict]:
        """`/lb/status.load_balancers`: each as `LoadBalancer.view` states it, the servers attached to it, and how many
        requests it routed and refused in this run."""
        return [{**lb.view(), "servers": [s for s, to in self.attachments.items() if to == n],
                 "routed": int(routed.get(n, 0)), "refused": int(refused.get(n, 0))}
                for n, lb in self.load_balancers.items()]

    # ── the fleet file ──────────────────────────────────────────────────────────

    def apply_to(self, doc) -> None:
        """Write these routes into the fleet file's round-trip document `doc` (fleet_store.edit_text): the
        `load_balancers:` block — each one's task, default, names and loose; a new one at the end, a deleted one gone —
        and each server's `load_balancer:` line (`none` when detached). A value that already says the same is left as
        the operator wrote it (`fleet_store.put`)."""
        from vllm_lb.fleet_store import put
        lbs = doc["load_balancers"]
        for gone in [n for n in lbs if n not in self.load_balancers]:
            del lbs[gone]
        for name, lb in self.load_balancers.items():
            want = {k: v for k, v in lb.view().items() if k != "name"}
            if want["loose"] is None:
                want["loose"] = REFUSE
            if want["port"] is None:
                want["port"] = NO_PORT
            if name not in lbs:
                put(lbs, name, want)
            else:
                for key, value in want.items():
                    put(lbs[name], key, value)
        for server, to in self.attachments.items():
            put(doc["servers"][server], "load_balancer", to if to is not None else DETACHED)
