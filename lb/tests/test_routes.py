"""THE GATEWAY'S ROUTES (vllm_lb/routes.py): the load balancers and each server's attachment, every change held to the
fleet file's own invariants (`load_balancers.check`) and written into the fleet file (`apply_to`; the write itself is
tests/test_routes_persist.py)."""
from __future__ import annotations

import pytest

from tests.fleet_files import PARALLEL
from vllm_lb.fleet import parse_fleet
from vllm_lb.routes import RouteRefused, Routes


def routes() -> Routes:
    return Routes.of_fleet(parse_fleet(PARALLEL, "fleet.yml"))


def refused(fn, *args) -> RouteRefused:
    with pytest.raises(RouteRefused) as e:
        fn(*args)
    return e.value


def test_the_routes_start_as_the_fleet_file_states_them():
    r = routes()
    assert dict(r.attachments) == {"pair": "chat", "gui": "chat", "node-1-classic": "chat", "node-2-classic": "chat"}
    (chat,) = r.view({"chat": 3}, {"chat": 1})
    assert chat == {"name": "chat", "task": "chat", "default": True, "names": [],
                    "loose": [["pair", "node-1-classic", "node-2-classic"]], "port": None,
                    "servers": ["pair", "gui", "node-1-classic", "node-2-classic"], "routed": 3, "refused": 1}


def test_detaching_a_server_takes_it_out_of_the_loose_order_and_changes_nothing_else():
    was = routes()
    now = was.detach("pair")
    assert now.attachments["pair"] is None and now.load_balancers["chat"].loose == (("node-1-classic", "node-2-classic"),)
    assert was.attachments["pair"] == "chat", "a change is a new state"
    assert refused(now.detach, "pair").kind == "already_detached"
    assert refused(was.detach, "ghost").status == 404


def test_attaching_moves_a_server_and_it_joins_the_new_load_balancers_order_at_the_end():
    """Dragged onto a load balancer, a server takes that load balancer's requests that name no model: it
    joins `loose` — at the end, as an entry of its own, when no detach from there left it a place."""
    r = routes().create({"name": "small", "task": "chat", "default": False, "names": ["small-*"], "loose": []})
    r = r.attach("gui", {"load_balancer": "small"})
    assert r.attachments["gui"] == "small" and r.load_balancers["small"].loose == (("gui",),)
    r = r.attach("pair", {"load_balancer": "small"})
    assert r.load_balancers["small"].loose == (("gui",), ("pair",))
    assert r.load_balancers["chat"].loose == (("node-1-classic", "node-2-classic"),), "and leaves the old one's"
    strict = routes().edit("chat", {"loose": "refuse"}).create(
        {"name": "small", "task": "chat", "default": False, "names": ["small-*"], "loose": "refuse"})
    assert strict.attach("gui", {"load_balancer": "small"}).load_balancers["small"].loose is None, \
        "served names only: no order to join"
    assert refused(r.attach, "gui", {"load_balancer": "small"}).kind == "already_attached"
    assert refused(r.attach, "gui", {"load_balancer": "ghost"}).status == 404
    assert refused(r.attach, "gui", {"load_balancer": "none"}).status == 400
    assert refused(r.attach, "gui", {}).status == 400


def test_a_server_attaches_only_to_a_load_balancer_of_its_task():
    r = routes().create({"name": "speech", "task": "transcription", "default": True, "names": [], "loose": []})
    e = refused(r.attach, "gui", {"load_balancer": "speech"})
    assert (e.status, e.kind) == (409, "routes_refused") and "serves chat" in str(e)


@pytest.mark.parametrize("body, status, says", [
    ({"name": "chat", "task": "chat", "default": False, "names": [], "loose": []}, 409, "chat exists"),
    ({"name": "chat", "task": "chat"}, 409, "load balancer chat exists"),
    ({"name": "b", "task": "chat", "default": True, "names": [], "loose": []}, 409, "default: true"),
    ({"name": "b", "task": "poetry", "default": False, "names": [], "loose": []}, 409, "poetry"),
    ({"name": "b", "task": "chat", "default": False, "names": [], "loose": ["pair"]}, 409, "attached to chat"),
    ({"name": "none", "task": "chat", "default": False, "names": [], "loose": []}, 400, "none"),
    ({"name": "b", "default": False, "names": []}, 400, "missing task"),
    ({"name": "b", "task": "chat", "default": "yes", "names": [], "loose": []}, 400, "true or false"),
    ({"name": "b", "task": "chat", "default": False, "names": [], "loose": "maybe"}, 400, "refuse"),
    ({"name": "b", "task": "chat", "default": False, "names": [], "loose": [], "colour": 1}, 400, "colour"),
    ([], 400, "JSON object"),
])
def test_a_load_balancer_that_breaks_an_invariant_is_refused_in_its_words(body, status, says):
    e = refused(routes().create, body)
    assert e.status == status and says in str(e), str(e)


def test_an_edit_changes_default_names_and_loose_and_never_the_task():
    r = routes().edit("chat", {"names": ["claude-*"], "loose": ["gui", "pair"]})
    lb = r.load_balancers["chat"]
    assert (lb.names, lb.loose, lb.default, lb.task) == (("claude-*",), (("gui",), ("pair",)), True, "chat")
    assert r.edit("chat", {"loose": "refuse"}).load_balancers["chat"].loose is None
    assert refused(r.edit, "chat", {"task": "transcription"}).status == 400
    assert refused(r.edit, "chat", {}).status == 400
    assert refused(r.edit, "chat", {"loose": ["ghost"]}).status == 409
    assert refused(r.edit, "ghost", {"default": False}).status == 404


def test_a_load_balancer_is_deleted_only_with_no_server_attached():
    r = routes()
    e = refused(r.delete, "chat")
    assert (e.status, e.kind) == (409, "load_balancer_in_use") and "pair" in str(e)
    r = r.create({"name": "spare", "task": "chat", "default": False, "names": [], "loose": []})
    assert "spare" not in r.delete("spare").load_balancers
    assert refused(r.delete, "ghost").status == 404


def test_a_load_balancer_is_created_from_its_task_and_name():
    """POST /lb/load-balancers {task, name}: no names, an empty order, and the default of its task only when
    that task has none."""
    r = routes().create({"name": "speech", "task": "transcription"})
    assert r.load_balancers["speech"] == __import__("vllm_lb.load_balancers", fromlist=["x"]).LoadBalancer(
        "speech", "transcription", True, (), ())
    r = r.create({"name": "more", "task": "chat"})
    assert r.load_balancers["more"].default is False, "chat has its default already"


def test_the_routes_written_into_the_fleet_document_read_back_as_the_same_routes():
    """`apply_to` on the round-trip document: what the loader reads back is the routes this gateway routes by — every
    load balancer (a new one, an edited one, a deleted one) and every server's attachment."""
    from vllm_lb.fleet_store import edit_text
    r = (routes().detach("gui").edit("chat", {"loose": "refuse", "names": ["claude-*"]})
         .create({"name": "speech", "task": "transcription"}).create({"name": "spare", "task": "chat"}).delete("spare"))
    text = edit_text(PARALLEL, r.apply_to, "fleet.yml")
    again = Routes.of_fleet(parse_fleet(text, "fleet.yml"))
    assert (dict(again.load_balancers), dict(again.attachments)) == (dict(r.load_balancers), dict(r.attachments))
    assert "  speech: {task: transcription, default: true, names: [], loose: [], port: none}\n" in text
    assert "    load_balancer: none\n" in text


# ── detach and attach are each other's inverse ─────────────────────────────────

@pytest.mark.parametrize("loose, gone", [
    ((("pair", "gui"),), "gui"), ((("pair", "gui"),), "pair"), ((("gui",), ("pair",)), "gui"),
    ((("pair",), ("gui",)), "gui"), ((("pair",),), "pair"),
])
def test_detach_then_attach_restores_the_loose_order(loose, gone):
    """Detach takes it out of `loose` (a load balancer walks its own servers); attaching it back to THAT load
    balancer puts it back where it stood — beside the servers it was walked with, in its old order."""
    from vllm_lb.load_balancers import LoadBalancer, Server
    from vllm_lb.routes import Routes
    from types import MappingProxyType as M
    lbs = M({"chat": LoadBalancer("chat", "chat", True, (), loose)})
    servers = M({n: Server(n, "chat", "chat", None) for n in ("pair", "gui")})
    attached = M({"pair": "chat", "gui": "chat"})
    start = Routes(lbs, attached, servers)
    away = start.detach(gone)
    assert gone not in away.load_balancers["chat"].listed
    back = away.attach(gone, {"load_balancer": "chat"})
    assert back.load_balancers["chat"].loose == loose 


@pytest.mark.parametrize("loose", [
    (("plain", "unc", "pair"),), (("plain",), ("unc",), ("pair",)), (("pair", "plain"), ("unc",)),
    (("unc",), ("pair", "plain", "extra")), (("plain", "unc", "pair", "extra"),),
])
def test_any_number_of_detached_servers_come_back_to_their_places_in_any_order(loose):
    """Several servers parked at once: each returns to where it stood whichever is attached back first — the place
    kept is the order with EVERY parked server in it, never the order as the earlier detaches left it."""
    from itertools import permutations
    from vllm_lb.load_balancers import LoadBalancer, Server
    from vllm_lb.routes import Routes
    from types import MappingProxyType as M
    names = ("plain", "unc", "pair", "extra")
    lbs = M({"chat": LoadBalancer("chat", "chat", True, (), loose)})
    servers = M({n: Server(n, "chat", "chat", None) for n in names})
    attached = M({n: "chat" for n in names})
    start = Routes(lbs, attached, servers)
    for count in (2, 3):
        for gone in permutations(("plain", "unc", "pair"), count):
            away = start
            for n in gone:
                away = away.detach(n)
            for back in permutations(gone):
                r = away
                for n in back:
                    r = r.attach(n, {"load_balancer": "chat"})
                assert r.load_balancers["chat"].loose == loose, (gone, back, r.load_balancers["chat"].loose)


def _groupings(items):
    items = list(items)
    if not items:
        yield ()
        return
    for k in range(1, len(items) + 1):
        for rest in _groupings(items[k:]):
            yield (tuple(items[:k]),) + rest


@pytest.mark.parametrize("loose", [(("a", "b", "c", "d"),), (("a",), ("b",), ("c",), ("d",)), (("a", "b"), ("c", "d"))])
def test_parked_servers_come_back_the_same_whichever_is_attached_first_after_an_edit_too(loose):
    """The order is EDITED while servers are parked (the list reordered, split or joined), then more are detached.
    Each parked server kept the order of the moment it left, and those orders no longer agreed: where a server came
    back to depended on which was attached back first. An edit re-bases every place parked from that load balancer
    on the order it states, so they all keep ONE order again: attached back in any order, the result is the same —
    every server once, and the servers the edit listed in the order it gave them."""
    from itertools import permutations
    from vllm_lb.load_balancers import LoadBalancer, Server
    from vllm_lb.routes import Routes
    from types import MappingProxyType as M
    names = ("a", "b", "c", "d")
    lbs = M({"chat": LoadBalancer("chat", "chat", True, (), loose)})
    servers = M({n: Server(n, "chat", "chat", None) for n in names})
    attached = M({n: "chat" for n in names})
    start = Routes(lbs, attached, servers)
    for gone in permutations(names, 3):
        for cut in (1, 2):
            first = start
            for n in gone[:cut]:
                first = first.detach(n)
            left = [n for n in names if n not in gone[:cut]]
            for perm in permutations(left):
                for edited in _groupings(perm):
                    away = first.edit("chat", {"loose": [list(e) for e in edited]})
                    for n in gone[cut:]:
                        away = away.detach(n)
                    ends = set()
                    for back in permutations(gone):
                        r = away
                        for n in back:
                            r = r.attach(n, {"load_balancer": "chat"})
                        ends.add(r.load_balancers["chat"].loose)
                    assert len(ends) == 1, (gone, cut, edited, ends)
                    end = [s for e in next(iter(ends)) for s in e]
                    assert sorted(end) == list(names), end
                    assert [s for s in end if s in perm] == list(perm), "the edit's own order is kept"


def test_an_edit_that_states_no_order_forgets_the_places_parked_from_it():
    """`loose: refuse` (served names only) states no order to come back to: a server attached back after it is
    attached, and joins at the end — as any newly attached server."""
    from vllm_lb.load_balancers import LoadBalancer, Server
    from vllm_lb.routes import Routes
    from types import MappingProxyType as M
    lbs = M({"chat": LoadBalancer("chat", "chat", True, (), (("a", "b"),))})
    servers = M({n: Server(n, "chat", "chat", None) for n in ("a", "b")})
    attached = M({"a": "chat", "b": "chat"})
    r = Routes(lbs, attached, servers).detach("a").edit("chat", {"loose": "refuse"})
    assert dict(r.parked) == {}
    r = r.edit("chat", {"loose": [["b"]]}).attach("a", {"load_balancer": "chat"})
    assert r.load_balancers["chat"].loose == (("b",), ("a",)) and r.attachments["a"] == "chat"
