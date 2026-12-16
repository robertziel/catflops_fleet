"""LOAD BALANCERS — the one resolver (docs/design/load-balancers.md §2, §3; vllm_lb/load_balancers.py).

A request is NAMED (its model is served live) or LOOSE (everything else). `resolve` is a pure function of the
routing table and what each server serves now; these pin its steps as a table, and `check`'s invariants.
"""
from __future__ import annotations

import pytest

from vllm_lb.load_balancers import (CLASSIC_REF, LOOSE, NAMED, Candidate, LoadBalancer, Server, Table, check, derived, resolve)
from tests.wiring import WIRING

CHAT, STT = "chat", "transcription"
A, O = "anthropic_messages", "openai_chat"


def table(*lbs: LoadBalancer, servers=(), models=()) -> Table:
    return Table({lb.name: lb for lb in lbs}, {s.name: s for s in servers}, frozenset(models))


def cand(server, *served, ready=True, live=None, protocols=None) -> Candidate:
    return Candidate(server, tuple(served), ready if live is None else live, ready, protocols)


MAIN = LoadBalancer("main", CHAT, True, (), ("pair", "node-a"))
SMALL = LoadBalancer("small", CHAT, False, ("claude-haiku-*", "small"), ("node-b",))
PAIR = Server("pair", CHAT, "main", None, frozenset({"big", "Big/Served", "flash"}))
NODE_A = Server("node-a", CHAT, "main", "flash", frozenset({"flash", "Flash/Served"}))
NODE_B = Server("node-b", CHAT, "small", "tiny", frozenset({"tiny"}))
GUI = Server("gui", CHAT, "main", "ui", frozenset({"ui"}))                 # attached, in no loose list
T = table(MAIN, SMALL, servers=(PAIR, NODE_A, NODE_B, GUI), models={"big", "Big/Served", "flash", "Flash/Served", "tiny", "ui"})
UP = [cand("pair", "Big/Served"), cand("node-a", "Flash/Served"), cand("node-b", "tiny"), cand("gui", "ui")]


def names(route):
    return (route.kind, route.load_balancer, route.servers, route.error)


# ── step 1: a served name ────────────────────────────────────────────────────

def test_a_served_name_goes_to_exactly_the_servers_serving_it():
    assert names(resolve(T, UP, task=CHAT, model="ui")) == (NAMED, "main", ("gui",), "")
    assert names(resolve(T, UP, task=CHAT, model="tiny")) == (NAMED, "small", ("node-b",), "")


def test_the_same_model_on_two_servers_is_both_whatever_their_load_balancers():
    both = [cand("pair", "X"), cand("node-b", "X")]
    assert resolve(T, both, task=CHAT, model="X").servers == ("pair", "node-b")


def test_a_served_name_no_server_answers_on_this_protocol_is_refused_naming_the_path_that_works():
    route = resolve(T, [cand("gui", "ui", protocols=(O,))], task=CHAT, model="ui", protocol=A)
    assert (route.error, route.servers) == ("protocol_not_served", ())
    assert "gui" in route.message and "/v1/chat/completions" in route.message
    assert resolve(T, [cand("gui", "ui", protocols=(O,))], task=CHAT, model="ui", protocol=O).servers == ("gui",)


def test_exact_is_served_as_named_or_not_at_all():
    route = resolve(T, UP, task=CHAT, model="qwen3.8:latest", exact=True)
    assert (route.servers, route.error) == ((), "model_not_served")


# ── step 2: a claimed name ───────────────────────────────────────────────────

@pytest.mark.parametrize("model", ["small", "claude-haiku-4-5", "claude-haiku-"])
def test_a_claimed_name_is_loose_on_the_load_balancer_claiming_it(model):
    assert names(resolve(T, UP, task=CHAT, model=model)) == (LOOSE, "small", ("node-b",), "")


def test_a_glob_claims_by_prefix_only():
    assert not SMALL.claims("claude-opus-5") and not SMALL.claims("smaller") and SMALL.claims("claude-haiku-x")


# ── step 3: a fleet model nobody serves now ──────────────────────────────────

def test_a_model_a_loose_server_can_run_and_does_not_serve_is_refused_never_answered_by_what_it_runs():
    """A client names one profile of the pair while it runs another: refused naming the pair — the pair answering
    under the model it runs now would be another model's answer under the name asked."""
    route = resolve(T, UP, task=CHAT, model="big")
    assert (route.kind, route.error, route.servers) == (NAMED, "model_not_served", ()), route
    assert "pair can run it; start it" in route.message, route.message


def test_the_refusal_names_every_server_that_can_run_it_whichever_load_balancer_lists_it():
    """`flash` is the pair's and node-a's; `tiny` is node-b's on the other load balancer — none walked, each named."""
    down = [c for c in UP if c.server != "pair"]
    route = resolve(T, down, task=CHAT, model="flash")
    assert (route.error, route.servers) == ("model_not_served", ()), route
    assert "node-a can run it; start it" in route.message and "pair can run it; start it" in route.message
    route = resolve(T, [c for c in UP if c.server != "node-b"], task=CHAT, model="tiny")
    assert (route.error, route.servers) == ("model_not_served", ()), route
    assert "node-b can run it; start it" in route.message, route.message


def test_a_model_only_a_server_outside_every_loose_list_runs_is_refused_never_moved():
    route = resolve(T, [c for c in UP if c.server != "gui"], task=CHAT, model="ui")
    assert (route.servers, route.error) == ((), "model_not_served")
    assert "gui" in route.message and "Big/Served" in route.message, route.message


# ── step 4, 5: no model, or a name nothing claims ────────────────────────────

@pytest.mark.parametrize("model", [None, "qwen3.8:latest", "claude-opus-5"])
def test_a_loose_request_goes_to_the_default_load_balancers_first_ready_server(model):
    assert names(resolve(T, UP, task=CHAT, model=model)) == (LOOSE, "main", ("pair",), "")


def test_the_next_listed_server_takes_it_when_the_first_is_not_ready():
    starting = [cand("pair", ready=False, live=True), *UP[1:]]
    assert resolve(T, starting, task=CHAT, model=None).servers == ("node-a",)
    assert resolve(T, UP[1:], task=CHAT, model=None).servers == ("node-a",), "the pair is not in this run at all"


def test_a_server_outside_the_list_is_never_used():
    only_others = [cand("gui", "ui"), cand("node-b", "tiny")]
    route = resolve(T, only_others, task=CHAT, model=None)
    assert (route.kind, route.servers, route.error) == (LOOSE, (), "")


def test_nothing_ready_offers_every_listed_server_to_wait_for():
    route = resolve(T, [cand("pair", ready=False, live=False), cand("node-a", ready=False, live=True)], task=CHAT,
                    model=None)
    assert route.servers == ("pair", "node-a") and route.waiting


def test_servers_running_the_same_model_answer_as_one_even_with_the_listed_one_down():
    """Two one-box nodes of one model: the replica serves while the listed one is down — by what the fleet DECLARES
    (`ref`), never by a name an engine reports."""
    twin = Server("node-c", CHAT, "main", "flash", frozenset({"flash"}))
    t = table(LoadBalancer("main", CHAT, True, (), ("node-a",)), servers=(NODE_A, twin, GUI))
    both = [cand("node-a", "Flash/Served"), cand("node-c", "Flash/Served"), cand("gui", "ui")]
    assert resolve(t, both, task=CHAT, model=None).servers == ("node-a", "node-c")
    assert resolve(t, both[1:], task=CHAT, model=None).servers == ("node-c",)


def test_servers_listed_as_one_entry_are_walked_as_one():
    """`loose: [[pair, node-a]]`: both are offered while either is ready — depth decides between them."""
    t = table(LoadBalancer("main", CHAT, True, (), (("pair", "node-a"),)), servers=(PAIR, NODE_A))
    assert resolve(t, UP[:2], task=CHAT, model=None).servers == ("pair", "node-a")
    assert resolve(t, [cand("pair", ready=False, live=True), UP[1]], task=CHAT, model=None).servers == ("pair", "node-a")
    assert t.load_balancers["main"].view()["loose"] == [["pair", "node-a"]] and MAIN.view()["loose"] == ["pair", "node-a"]


def test_a_loose_request_skips_a_server_that_does_not_answer_its_protocol():
    mixed = [cand("pair", "Big/Served", protocols=(O,)), cand("node-a", "Flash/Served", protocols=(A, O))]
    assert resolve(T, mixed, task=CHAT, model=None, protocol=A).servers == ("node-a",)
    route = resolve(T, mixed[:1], task=CHAT, model=None, protocol=A)
    assert route.servers == () and route.skipped == ("pair",)


def test_loose_refuse_demands_a_served_name():
    strict = table(LoadBalancer("main", CHAT, True, (), None), servers=(PAIR,))
    route = resolve(strict, UP[:1], task=CHAT, model=None)
    assert route.error == "model_required" and "Big/Served" in route.message
    assert resolve(strict, UP[:1], task=CHAT, model="Big/Served").servers == ("pair",)


def test_a_task_with_load_balancers_and_no_default_refuses_a_loose_request():
    none_default = table(LoadBalancer("main", CHAT, False, ("x",), ("pair",)), servers=(PAIR,))
    assert resolve(none_default, UP[:1], task=CHAT, model=None).error == "model_required"
    assert resolve(none_default, UP[:1], task=CHAT, model="x").servers == ("pair",)


def test_a_task_no_load_balancer_serves_has_nobody_to_go_to():
    route = resolve(T, UP, task=STT, model="whisper-1")
    assert (route.servers, route.error, route.load_balancer) == ((), "", None)


def test_a_request_never_crosses_tasks():
    speech = Server("stt", STT, "speech", "whisper", frozenset({"whisper"}))
    t = table(MAIN, LoadBalancer("speech", STT, True, (), ("stt",)), servers=(PAIR, NODE_A, speech),
              models={"whisper", "big"})
    live = [*UP[:2], cand("stt", "whisper")]
    assert resolve(t, live, task=STT, model="Big/Served").servers == ("stt",), "a chat name on an upload is loose"
    assert resolve(t, live, task=CHAT, model="whisper").error == "model_not_served"


def test_a_detached_server_gets_no_request():
    bench = Server("bench", CHAT, None, None, frozenset({"big"}))
    t = table(MAIN, servers=(PAIR, bench))
    assert resolve(t, [cand("bench", "Big/Served")], task=CHAT, model="Big/Served").servers == ()


# ── the invariants ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("lbs, servers, says", [
    ((MAIN, LoadBalancer("b", CHAT, True, (), ("node-b",))), (PAIR, NODE_A, Server("node-b", CHAT, "b")), "at most one"),
    ((MAIN,), (PAIR, NODE_A, Server("x", CHAT, "nope")), "no load balancer"),
    ((MAIN,), (PAIR, NODE_A, Server("x", STT, "main")), "transcription"),
    ((LoadBalancer("main", CHAT, True, (), ("pair", "ghost")),), (PAIR,), "ghost"),
    ((LoadBalancer("main", CHAT, True, (), ("pair", "node-b")), SMALL), (PAIR, NODE_B), "node-b"),
    ((LoadBalancer("main", CHAT, True, (), ("pair", "pair")),), (PAIR,), "twice"),
    ((MAIN, LoadBalancer("b", CHAT, False, ("small",), ("node-b",)), SMALL), (PAIR, NODE_A, NODE_B), "small"),
    ((MAIN, LoadBalancer("b", CHAT, False, ("claude-*",), ()), SMALL), (PAIR, NODE_A, NODE_B), "claude-"),
    ((LoadBalancer("main", CHAT, True, ("*ha",), ("pair",)),), (PAIR,), "prefix*"),
    ((LoadBalancer("main", "poetry", True, (), ()),), (), "poetry"),
])
def test_a_table_that_breaks_an_invariant_is_refused_naming_it(lbs, servers, says):
    with pytest.raises(ValueError, match=says.replace("*", r"\*")):
        check(table(*lbs, servers=servers))


def test_a_sound_table_passes():
    check(T)


# ── today's fleets, as load balancers (the `default` flag, until the fleet file states them) ──────────────────

def test_todays_default_flags_are_one_load_balancer_a_task_walking_the_default_and_the_classic_servers_as_one():
    t = derived([("pair", CHAT, True, None, frozenset({"big"})), ("gui", CHAT, False, "ui", frozenset({"ui"})),
                 ("stt", STT, True, "whisper", frozenset({"whisper"}))], classic=("box-a-gpu", "box-b-gpu"),
                models={"big", "ui", "whisper", "catalog-row"})
    assert {n: (lb.task, lb.default, lb.loose) for n, lb in t.load_balancers.items()} == {
        CHAT: (CHAT, True, (("pair", "box-a-gpu", "box-b-gpu"),)), STT: (STT, True, (("stt",),))}
    assert t.servers["gui"].load_balancer == CHAT and t.servers["box-a-gpu"].ref == t.servers["box-b-gpu"].ref
    assert "catalog-row" in t.models
    check(t)


def test_classic_servers_alone_are_the_chat_load_balancer():
    t = derived([], classic=("box-a-gpu",), models=())
    assert t.load_balancers[CHAT].loose == (("box-a-gpu",),) and t.load_balancers[CHAT].default


def test_a_fleets_routing_table_is_built_from_its_clusters_and_classic_servers(tmp_path):
    from tests.fleet_files import PARALLEL, write
    from vllm_lb.catalog import ModelCatalog
    from vllm_lb.config import Config
    from vllm_lb.router import table_of
    cfg = Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PARALLEL)})
    t = table_of(cfg, ModelCatalog.load())
    assert t.load_balancers[CHAT].loose == (("pair", "node-1-classic", "node-2-classic"),)
    assert (t.servers["gui"].load_balancer, t.servers["gui"].ref) == (CHAT, "qwen3.8-27b-nvidia-nvfp4")
    assert t.servers["pair"].ref is None and "qwen3.8-27b-nvidia-nvfp4" in t.servers["pair"].can_run
    assert table_of(cfg, None).models == frozenset(), "no catalog: no name is held to served-as-named"
    check(t)


# ── review fixes: a hit is live; an id is its row; a classic server beside the able ones ──────────────

def test_a_server_that_is_down_still_listing_a_name_is_no_hit():
    """A down openai-only node that last served `ui` must not turn `/v1/messages model=ui` into a 400: nobody serves
    it NOW, so it is a fleet model nobody serves (step 3) — its load balancer's walk, waiting."""
    stale = [cand("pair", "Big/Served"), cand("gui", "ui", ready=False, protocols=(O,))]
    route = resolve(T, stale, task=CHAT, model="ui", protocol=A)
    assert route.error != "protocol_not_served", route
    assert names(resolve(T, stale, task=CHAT, model="ui", protocol=A, exact=True))[3] == "model_not_served"
    waited = resolve(T, [cand("gui", "ui", ready=False, protocols=(O,))], task=CHAT, model="ui", protocol=O)
    assert names(waited) == (NAMED, "main", ("gui",), ""), "down but answering this protocol: the turn waits for it"


def test_the_catalog_id_of_a_served_row_is_that_served_name():
    """ONE name resolution: a request naming the row's catalog id finds the servers serving that row."""
    up = [cand("pair", "Big/Served"), Candidate("gui", ("Ui/Served",), True, True, (O,), ("ui",))]
    assert names(resolve(T, up, task=CHAT, model="ui", protocol=O)) == (NAMED, "main", ("gui",), "")
    for name in ("ui", "Ui/Served"):
        refused = resolve(T, up, task=CHAT, model=name, protocol=A)
        assert (refused.error, refused.servers) == ("protocol_not_served", ()), name


def test_the_refusal_names_the_build_and_the_path_asked():
    up = [Candidate("gui", ("ui",), True, True, (O,), (), "vllm/vllm-openai@sha256:abc")]
    said = resolve(T, up, task=CHAT, model="ui", protocol=A, path="/v1/messages/count_tokens").message
    assert "gui (build vllm/vllm-openai@sha256:abc)" in said and "/v1/chat/completions" in said, said
    assert "(/v1/messages/count_tokens)" in said and "has no /v1/messages/count_tokens" in said, said


def test_a_server_whose_running_model_states_no_protocol_is_refused_saying_so():
    said = resolve(T, [cand("gui", "ui", protocols=())], task=CHAT, model="ui", protocol=A).message
    assert "gui" in said and "states no protocol for the model it serves now" in said, said


def test_a_named_model_a_server_can_run_but_none_runs_is_refused_naming_who_can_start_it():
    """The pair live on another model, a classic server live beside it, the request names a model the pair CAN launch:
    refused naming the pair — never answered by the pair under the model it runs now, nor by the classic server (the
    client asked for `flash`; another model's answer under that name is a silent substitution)."""
    main = LoadBalancer("main", CHAT, True, (), (("pair", "box-classic"),))
    classic = Server("box-classic", CHAT, "main", CLASSIC_REF)
    t = table(main, servers=(PAIR, classic), models={"big", "flash"})
    up = [cand("pair", "Big/Served"), cand("box-classic", "tag:latest")]
    route = resolve(t, up, task=CHAT, model="flash")
    assert (route.kind, route.error, route.servers, route.waiting) == (NAMED, "model_not_served", (), False), route
    assert "pair can run it; start it" in route.message, route.message
    assert "box-classic" not in route.message.split("live:")[0], route.message


def test_a_named_model_the_fleet_declares_and_no_server_can_run_is_refused_too():
    t = table(MAIN, servers=(PAIR,), models={"big", "flash", "orphan"})
    route = resolve(t, [cand("pair", "Big/Served")], task=CHAT, model="orphan")
    assert (route.error, route.servers) == ("model_not_served", ()), route


# ── a name a server knows is never the default's: detached, it is refused naming the server ──────────

DETACHED = Server("lab", CHAT, None, "lab-model", frozenset({"lab-model", "Lab/Served"}))
TD = table(MAIN, SMALL, servers=(PAIR, NODE_A, NODE_B, GUI, DETACHED),
           models={"big", "Big/Served", "flash", "Flash/Served", "tiny", "ui", "lab-model", "Lab/Served"})


@pytest.mark.parametrize("model, lab", [
    ("Lab/Whatever-It-Lists", cand("lab", "Lab/Whatever-It-Lists")),         # it SERVES the name
    ("lab-model", cand("lab", "Lab/Served")),                                # it DECLARES the model
    ("Lab/Served", cand("lab", ready=False)),                                # … and is down
])
def test_a_name_only_a_detached_server_knows_is_refused_naming_it_never_given_to_the_default(model, lab):
    route = resolve(TD, [*UP, lab], task=CHAT, model=model)
    assert (route.error, route.servers) == ("model_not_served", ()), route
    assert "lab" in route.message and "attached to no load balancer" in route.message, route.message


def test_a_name_no_server_knows_is_still_the_defaults():
    assert names(resolve(TD, UP, task=CHAT, model="claude-anything")) == (LOOSE, "main", ("pair",), "")


# ── a variant nobody can vouch for is refused, never guessed ─────────────────────────

def test_a_server_running_an_unknown_variant_is_refused_for_either_ref_naming_it():
    up = [cand("pair", "Big/Served"), Candidate("gui", ("Ui/Served",), True, True, None, (), None, ("ui",))]
    for model in ("ui", "ui@uncensored"):
        route = resolve(T, up, task=CHAT, model=model)
        assert (route.error, route.servers) == ("model_not_served", ()), (model, route)
        assert "gui runs an unknown variant of ui" in route.message, route.message
    assert names(resolve(T, up, task=CHAT, model="Ui/Served")) == (NAMED, "main", ("gui",), "")
    assert names(resolve(T, up, task=CHAT, model="uint8"))[0] == LOOSE, "a name that merely starts alike is not it"


def test_a_recipe_version_is_its_recipe_to_the_window_and_the_tag(monkeypatch):
    """Versions of one recipe are one model to a window and to a default tag (operator 2026-12-16: "both are same
    chat"); a request NAMING a version still reaches only that version."""
    import vllm_lb.load_balancers as lbm
    monkeypatch.setattr(lbm, "_version_bases", lambda: {"m-unc": "m"})
    assert (lbm.model_key("m-unc"), lbm.model_key("m"), lbm.model_key("m-unc@x"), lbm.model_key("other")) == (
        "m", "m", "m", "other")


def test_a_tag_naming_one_version_is_answered_by_the_other_as_tagged_and_a_named_request_never_crosses(monkeypatch):
    import vllm_lb.load_balancers as lbm
    from vllm_lb.load_balancers import Candidate, LoadBalancer, Server, Table, resolve
    o, u, os_, us = "ink", "ink-unc", "org/Ink", "org/Ink-Unc"
    monkeypatch.setattr(lbm, "_version_bases", lambda: {u: o})
    lb = LoadBalancer("chat", "chat", True, (), (("a",), ("b",)))
    t = Table({"chat": lb}, {"a": Server("a", "chat", "chat", o, frozenset({o, os_}), o),
                             "b": Server("b", "chat", "chat", u, frozenset({u, us}), o)}, frozenset({o, u, os_, us}))

    def c(name, model, served, live=True):
        return Candidate(name, (served,) if live else (), live, live, None, (model,) if live else (),
                         model=model if live else None, window=262144)
    only_u = [c("a", o, os_, live=False), c("b", u, us)]
    r = resolve(t, only_u, task="chat", model=None, tags={"chat": o})
    assert (r.servers, r.default) == (("b",), "tagged"), "the recipe is up: its tag is answered, not substituted"
    assert resolve(t, only_u, task="chat", model=os_).error == "model_not_served", "a named version never crosses"


def test_window_records_of_a_version_are_its_recipes(monkeypatch, tmp_path):
    import json
    import vllm_lb.load_balancers as lbm
    from vllm_lb.lb_window import WindowRecords
    monkeypatch.setattr(lbm, "_version_bases", lambda: {"ink-unc": "ink"})
    path = tmp_path / "w.json"
    path.write_text(json.dumps({"chat\tink-unc": {"context_length": 262144, "established_by": "b", "how": "start",
                                                  "at": 5.0},
                                "chat\tink": {"context_length": 131072, "established_by": "a", "how": "start",
                                              "at": 9.0}}))
    records = WindowRecords(str(path)).records
    assert list(records) == [("chat", "ink")] and records[("chat", "ink")].tokens == 262144, "one, the earliest"
