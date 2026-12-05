"""THE DEFAULT MODEL TAG (operator 2026-12-05: "is there default model, can we define it? … Tag would be nice, once
tagged, it should be default forever till changed or offline, then take first not offline one").

The resolver half (vllm_lb/load_balancers.py `resolve`, step 5 LOOSE): a load balancer's tag puts its model first for
every request that reaches it LOOSE (no model, the `default` alias, a claimed name, a name nothing knows); the tagged
model offline → the first READY server of the `loose` order (the existing rule, the operator's written order) — said on
the Route (`default`: tagged | substitute | rule) — and nothing ready → the waiting route of before. The store half
(vllm_lb/default_model.py) keeps the tag in the LB's state directory across restarts.
"""
from __future__ import annotations

from tests.error_word import code_of, said

import json

import pytest

from vllm_lb import default_model
from vllm_lb.load_balancers import LOOSE, NAMED, Candidate, LoadBalancer, Server, Table, resolve

CHAT = "chat"
A, O = "anthropic_messages", "openai_chat"

MAIN = LoadBalancer("main", CHAT, True, (), ("pair", "node-a"))
SIDE = LoadBalancer("side", CHAT, False, ("side*",), ("node-b",))
PAIR = Server("pair", CHAT, "main", None, frozenset({"big", "Big/Served"}))
NODE_A = Server("node-a", CHAT, "main", "flash", frozenset({"flash", "Flash/Served"}))
GUI = Server("gui", CHAT, "main", "ui", frozenset({"ui", "UI/Served"}))      # attached, in no loose list
NODE_B = Server("node-b", CHAT, "side", "tiny", frozenset({"tiny"}))
T = Table({"main": MAIN, "side": SIDE}, {s.name: s for s in (PAIR, NODE_A, GUI, NODE_B)},
          frozenset({"big", "Big/Served", "flash", "Flash/Served", "ui", "UI/Served", "tiny"}))


def cand(server, *served, ready=True, live=None, protocols=None, rows=()) -> Candidate:
    return Candidate(server, tuple(served), ready if live is None else live, ready, protocols, tuple(rows))


UP = [cand("pair", "Big/Served"), cand("node-a", "Flash/Served", rows=("flash",)), cand("gui", "UI/Served"),
      cand("node-b", "tiny")]


def said(route):
    return route.kind, route.load_balancer, route.servers, route.error, route.default, route.tagged


# ── resolution ───────────────────────────────────────────────────────────────

def test_no_tag_is_the_existing_rule_and_says_so():
    assert said(resolve(T, UP, task=CHAT, model=None)) == (LOOSE, "main", ("pair",), "", "rule", None)


def test_a_tagged_model_serving_is_the_default_even_outside_the_loose_order():
    route = resolve(T, UP, task=CHAT, model=None, tags={"main": "UI/Served"})
    assert said(route) == (LOOSE, "main", ("gui",), "", "tagged", "UI/Served")


def test_a_tag_may_name_the_ref_as_well_as_the_served_name():
    route = resolve(T, UP, task=CHAT, model=None, tags={"main": "flash"})
    assert (route.servers, route.default) == (("node-a",), "tagged")


def test_the_tagged_model_offline_is_substituted_by_the_first_ready_server_of_the_loose_order_and_said():
    down = [cand("pair", "Big/Served", ready=False), cand("node-a", "Flash/Served"), cand("gui", "UI/Served", ready=False)]
    route = resolve(T, down, task=CHAT, model=None, tags={"main": "UI/Served"})
    assert said(route) == (LOOSE, "main", ("node-a",), "", "substitute", "UI/Served")


def test_live_but_not_held_is_offline():
    """READY is the one definition: live and, a cluster, held by its loop. A live head nobody holds takes no turn."""
    unheld = [cand("pair", "Big/Served"), cand("gui", "UI/Served", live=True, ready=False)]
    route = resolve(T, unheld, task=CHAT, model=None, tags={"main": "UI/Served"})
    assert (route.servers, route.default) == (("pair",), "substitute")


def test_a_tagged_model_not_answering_the_protocol_is_offline_for_that_request():
    mute = [cand("pair", "Big/Served"), cand("gui", "UI/Served", protocols=(O,))]
    assert resolve(T, mute, task=CHAT, model=None, protocol=A, tags={"main": "UI/Served"}).default == "substitute"
    assert resolve(T, mute, task=CHAT, model=None, protocol=O, tags={"main": "UI/Served"}).default == "tagged"


def test_the_tagged_model_back_is_the_default_again():
    tags = {"main": "UI/Served"}
    assert resolve(T, [cand("pair", "Big/Served")], task=CHAT, model=None, tags=tags).default == "substitute"
    assert resolve(T, UP, task=CHAT, model=None, tags=tags).servers == ("gui",)


def test_nothing_ready_waits_for_the_tagged_model_first_then_the_loose_order():
    down = [cand("pair", "Big/Served", ready=False), cand("gui", "UI/Served", ready=False)]
    route = resolve(T, down, task=CHAT, model=None, tags={"main": "UI/Served"})
    assert (route.waiting, route.servers, route.default) == (True, ("gui", "pair"), "")


def test_the_alias_is_a_request_naming_no_model():
    for tags in (None, {"main": "UI/Served"}):
        assert said(resolve(T, UP, task=CHAT, model=default_model.ALIAS, tags=tags)) == \
            said(resolve(T, UP, task=CHAT, model=None, tags=tags))


def test_a_named_model_is_never_moved_by_a_tag():
    route = resolve(T, UP, task=CHAT, model="Flash/Served", tags={"main": "UI/Served"})
    assert (route.kind, route.servers, route.default) == (NAMED, ("node-a",), "")


def test_a_tag_is_per_load_balancer():
    """The side load balancer's own port (and its claimed names) walk ITS tag, never main's."""
    side_up = [*UP, cand("node-b2", "tiny")]
    route = resolve(T, side_up, task=CHAT, model=None, lb="side", tags={"main": "UI/Served"})
    assert (route.servers, route.default) == (("node-b",), "rule")
    assert resolve(T, UP, task=CHAT, model="side-x", tags={"main": "UI/Served"}).servers == ("node-b",)


def test_a_tag_on_a_refusing_load_balancer_changes_nothing():
    refusing = Table({"main": LoadBalancer("main", CHAT, True, (), None)}, T.servers, T.models)
    route = resolve(refusing, UP, task=CHAT, model=None, tags={"main": "UI/Served"})
    assert route.error == "model_required"


# ── the store ────────────────────────────────────────────────────────────────

def test_a_tag_survives_a_restart(tmp_path):
    path = tmp_path / default_model.FILE
    store = default_model.DefaultTags(str(path))
    store.set("main", "UI/Served", by="admin", at=1000.0)
    again = default_model.DefaultTags(str(path))
    assert again.tags() == {"main": "UI/Served"}
    assert again.view()["main"] == {"model": "UI/Served", "by": "admin", "at": 1000.0}
    assert json.loads(path.read_text())["tags"]["main"]["model"] == "UI/Served"


def test_clear_removes_the_tag_and_the_rule_stands(tmp_path):
    store = default_model.DefaultTags(str(tmp_path / default_model.FILE))
    store.set("main", "UI/Served", by="admin", at=1.0)
    assert store.clear("main") == "UI/Served"
    assert store.tags() == {} and default_model.DefaultTags(store.path).tags() == {}
    assert store.clear("main") is None


def test_an_unreadable_file_is_refused_loudly_not_read_as_no_tag(tmp_path):
    path = tmp_path / default_model.FILE
    path.write_text("{not json")
    store = default_model.DefaultTags(str(path))
    assert store.tags() == {}
    assert store.error and str(path) in store.error
    with pytest.raises(default_model.TagRefused):
        store.set("main", "x", by="admin", at=1.0)      # never overwrites what it could not read


def test_the_file_lives_in_the_lb_state_directory():
    class Cfg:
        state_root = ""
        cluster_state_path = "/data/state/cluster.json"
    assert default_model.path_for(Cfg()) == "/data/state/default-model.json"


@pytest.mark.parametrize("reason,model,tagged,want", [
    ("tagged", "UI/Served", "UI/Served", "tagged; model=UI/Served"),
    ("substitute", "Big/Served", "UI/Served", "substitute; model=Big/Served; tagged=UI/Served"),
    ("rule", "Big/Served", None, "rule; model=Big/Served"),
])
def test_the_header_says_which_default_answered(reason, model, tagged, want):
    assert default_model.header(reason, model, tagged) == want


# ── the gateway: API, routing, headers, listings (two live servers behind a real Proxy) ─────────────────────────────
# tests.test_parallel_clusters.two_live: load balancer `chat` (the default) walks `pair` (serving A) first; `gui`
# (serving B) is attached to it and in no loose order — only a name, or a tag, reaches it.

import http.client  # noqa: E402

from tests.test_parallel_clusters import two_live  # noqa: E402,F401 — the fixture


def _call(proxy, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=20)
    conn.request(method, path, body=None if body is None else json.dumps(body).encode(),
                 headers={"Content-Type": "application/json", **(headers or {})})
    r = conn.getresponse()
    raw = r.read()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, (json.loads(raw) if raw.startswith((b"{", b"[")) else raw)


def _posted(head) -> list[dict]:
    return [json.loads(r["body"]) for r in head.requests if r["method"] == "POST"]


def _turn(path, model, **extra):
    body = {"max_tokens": 1, "messages": [{"role": "user", "content": "hi"}], **extra}
    return path, ({**body, "model": model} if model is not None else body)


def test_a_member_may_not_tag_and_an_admin_tags_and_clears(two_live):
    proxy, hub, a, b, _ = two_live
    member = {"X-Vllm-Role": "member", "X-Vllm-Models": "A,B"}
    status, _, body = _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"}, member)
    assert status == 403 and code_of(body) == "admin_only"
    status, _, body = _call(proxy, "POST", "/lb/load-balancers/chat/default-model/clear", {}, member)
    assert status == 403 and hub.snapshot().extra["default_tags"] == {}
    status, _, body = _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})
    assert status == 200 and body["default_model"]["tag"] == "B" and body["default_model"]["reason"] == "tagged"
    assert body["default_model"]["model"] == "B" and "asked by" in body["default_model"]["by"]
    assert hub.snapshot().extra["default_tags"] == {"chat": "B"}
    status, _, body = _call(proxy, "POST", "/lb/load-balancers/chat/default-model/clear", {})
    assert status == 200 and body["default_model"]["tag"] is None and body["default_model"]["reason"] == "rule"
    assert body["default_model"]["model"] == "A"


@pytest.mark.parametrize("body,status,kind", [
    ({"model": "nobody-runs-this"}, 400, "model_unknown_here"),
    ({"model": "default"}, 400, "bad_request"),
    ({}, 400, "bad_request"),
])
def test_a_tag_naming_what_no_attached_server_can_run_is_refused(two_live, body, status, kind):
    proxy, hub, *_ = two_live
    got, _, answer = _call(proxy, "POST", "/lb/load-balancers/chat/default-model", body)
    assert (got, code_of(answer)) == (status, kind) and hub.snapshot().extra["default_tags"] == {}
    got, _, answer = _call(proxy, "POST", "/lb/load-balancers/ghost/default-model", {"model": "B"})
    assert (got, code_of(answer)) == (404, "load_balancer_unknown")


def test_the_tag_is_written_in_the_state_directory_and_read_back_by_the_next_process(two_live):
    proxy, hub, *_ = two_live
    assert _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})[0] == 200
    path = default_model.path_for(proxy.cfg)
    assert json.loads(open(path).read())["tags"]["chat"]["model"] == "B"
    from vllm_lb.hub import Hub
    from vllm_lb.proxy import Proxy
    fresh = Hub(proxy.cfg)
    Proxy(proxy.cfg, fresh)                      # a restart: the tag is read at boot and handed to the hub
    assert fresh.snapshot().extra["default_tags"] == {"chat": "B"}


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("model", [None, "default"])
def test_an_unnamed_or_alias_request_reaches_the_tagged_model_and_the_engine_is_sent_its_real_name(two_live, path, model):
    proxy, hub, a, b, _ = two_live
    status, headers, _ = _call(proxy, "POST", *_turn(path, model))
    assert status == 200 and headers["x-fleet-default"] == "rule; model=A" and _posted(a)[-1]["model"] == "A"
    assert _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})[0] == 200
    status, headers, _ = _call(proxy, "POST", *_turn(path, model))
    assert status == 200 and headers["x-fleet-default"] == "tagged; model=B"
    assert _posted(b)[-1]["model"] == "B", "the answer's model is the engine's own name, never the alias"


def test_a_named_request_carries_no_default_header(two_live):
    proxy, _, a, b, _ = two_live
    _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})
    status, headers, _ = _call(proxy, "POST", *_turn("/v1/messages", "A"))
    assert status == 200 and "x-fleet-default" not in headers and _posted(a)[-1]["model"] == "A"


def test_a_streamed_alias_turn_reaches_the_tagged_model_with_the_header(two_live):
    proxy, _, a, b, _ = two_live
    b.stream_chunks = [b'event: message_start\ndata: {"type":"message_start","message":{"model":"B"}}\n\n',
                       b'event: message_stop\ndata: {"type":"message_stop"}\n\n']
    _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})
    status, headers, raw = _call(proxy, "POST", *_turn("/v1/messages", "default", stream=True))
    assert status == 200 and headers["x-fleet-default"] == "tagged; model=B"
    assert b'"model":"B"' in raw and _posted(b)[-1]["model"] == "B" and _posted(b)[-1]["stream"] is True


def test_the_tagged_model_offline_is_substituted_visibly_and_is_the_default_again_when_back(two_live):
    proxy, hub, a, b, _ = two_live
    _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})
    hub.update_backend(b.url, live=False)
    status, headers, _ = _call(proxy, "POST", *_turn("/v1/chat/completions", "default"))
    assert status == 200 and headers["x-fleet-default"] == "substitute; model=A; tagged=B"
    assert _posted(a)[-1]["model"] == "A"
    _, _, listed = _call(proxy, "GET", "/v1/models")
    alias = next(d for d in listed["data"] if d["id"] == "default")
    assert (alias["default_of"], alias["default_reason"], alias["default_tag"]) == ("A", "substitute", "B")
    _, _, st = _call(proxy, "GET", "/lb/status")
    assert {k: st["default_model"]["chat"][k] for k in ("tag", "model", "reason")} == \
        {"tag": "B", "model": "A", "reason": "substitute"}
    assert st["load_balancers"][0]["default_model"]["reason"] == "substitute"
    hub.update_backend(b.url, live=True)
    status, headers, _ = _call(proxy, "POST", *_turn("/v1/chat/completions", "default"))
    assert headers["x-fleet-default"] == "tagged; model=B" and _posted(b)[-1]["model"] == "B"


def _all_off(hub, *heads):
    for head in heads:
        hub.update_backend(head.url, live=False)
    for name in ("pair", "gui"):
        hub.set_cluster({**hub.cluster_views[name], "held": False, "state": "failed", "detail": "test: off"}, name)


def test_nothing_online_is_a_503_in_each_apis_own_error_shape(two_live):
    proxy, hub, a, b, _ = two_live
    _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})
    _all_off(hub, a, b)
    status, headers, body = _call(proxy, "POST", *_turn("/v1/chat/completions", "default"))
    assert status == 503 and set(body) == {"error"} and set(body["error"]) == {"message", "type", "param", "code"}
    assert body["error"]["code"] == "no_backend" and body["error"]["param"] is None
    status, headers, body = _call(proxy, "POST", *_turn("/v1/messages", "default"))
    assert status == 503 and body["type"] == "error" and body["error"]["type"] == "api_error", "nothing coming: not worth retrying"
    assert body["error"]["message"] and body["error"]["details"] == {"error_code": "no_backend"}
    _, _, listed = _call(proxy, "GET", "/v1/models")
    assert listed["data"] == [], "nothing a client could reach: no model, and no alias standing in"


# ── /v1/models in both APIs' shapes ──────────────────────────────────────────

def test_models_in_openais_shape_with_the_alias_last(two_live):
    proxy, *_ = two_live
    status, _, listed = _call(proxy, "GET", "/v1/models")
    assert status == 200 and listed["object"] == "list"
    assert [d["id"] for d in listed["data"]] == ["A", "B", "default"]
    for d in listed["data"]:
        assert d["object"] == "model" and isinstance(d["created"], int) and isinstance(d["owned_by"], str)
    alias = listed["data"][-1]
    assert (alias["default_of"], alias["default_reason"], alias["default_tag"]) == ("A", "rule", None)
    # Exactly ONE entry is `default: true` — the real model. Clients pick the default by that flag (fullclaudevllm
    # refused to start with "several chat models are marked default ('…Inkling-2-Mini', 'default')", 2026-12-05); the
    # alias says what it is with `alias: true` and `default_of`, never by claiming the flag itself.
    assert [d["id"] for d in listed["data"] if d.get("default") is True] == ["A"], "one default: the real model"
    assert alias["default"] is False and alias["alias"] is True
    assert all(d.get("alias") is False for d in listed["data"][:-1]), "real entries say they are not an alias"
    status, _, one = _call(proxy, "GET", "/v1/models/default")
    assert status == 200 and one["id"] == "default" and one["object"] == "model"
    status, _, missing = _call(proxy, "GET", "/v1/models/nope")
    assert status == 404 and missing["error"]["code"] == "model_not_found"


def test_models_in_anthropics_shape_when_the_client_speaks_anthropic(two_live):
    proxy, *_ = two_live
    hv = {"anthropic-version": "2023-06-01"}
    status, _, page = _call(proxy, "GET", "/v1/models", headers=hv)
    assert status == 200 and set(page) >= {"data", "has_more", "first_id", "last_id"} and "object" not in page
    assert [m["id"] for m in page["data"]] == ["A", "B", "default"] and page["has_more"] is False
    assert (page["first_id"], page["last_id"]) == ("A", "default")
    for m in page["data"]:
        assert m["type"] == "model" and m["display_name"] == m["id"]
        assert m["created_at"].endswith("Z") and "T" in m["created_at"]
    status, _, page = _call(proxy, "GET", "/v1/models?limit=1&after_id=A", headers=hv)
    assert [m["id"] for m in page["data"]] == ["B"] and page["has_more"] is True
    status, _, page = _call(proxy, "GET", "/v1/models?limit=1&before_id=B", headers=hv)
    assert [m["id"] for m in page["data"]] == ["A"] and page["has_more"] is False
    status, _, bad = _call(proxy, "GET", "/v1/models?limit=0", headers=hv)
    assert status == 400 and bad["type"] == "error" and bad["error"]["type"] == "invalid_request_error"
    status, _, one = _call(proxy, "GET", "/v1/models/B", headers=hv)
    assert status == 200 and one["type"] == "model" and one["id"] == "B"
    status, _, missing = _call(proxy, "GET", "/v1/models/nope", headers=hv)
    assert status == 404 and missing["error"]["type"] == "not_found_error"


def test_a_member_sees_the_alias_only_while_it_reaches_a_granted_model_and_may_send_it(two_live):
    proxy, hub, a, b, _ = two_live
    only_b = {"X-Vllm-Role": "member", "X-Vllm-Models": "B"}
    _, _, listed = _call(proxy, "GET", "/v1/models", headers=only_b)
    assert [d["id"] for d in listed["data"]] == ["B"], "the default reaches A: not theirs"
    _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})
    _, _, listed = _call(proxy, "GET", "/v1/models", headers=only_b)
    assert [d["id"] for d in listed["data"]] == ["B", "default"]
    status, headers, _ = _call(proxy, "POST", *_turn("/v1/messages", "default"), headers=only_b)
    assert status == 200 and _posted(b)[-1]["model"] == "B"
    _call(proxy, "POST", "/lb/load-balancers/chat/default-model/clear", {})
    status, _, body = _call(proxy, "POST", *_turn("/v1/messages", "default"), headers=only_b)
    assert status == 403 and code_of(body) == "model_not_granted", "the alias is held to the grant"


# ── the review's findings: the choice said as made, retrieve, protocol, write errors, unreadable file ──────────

def test_m1_a_name_nothing_knows_goes_loose_and_says_which_default_answered(two_live):
    """Claude Code names `claude-*`: LOOSE (resolve step 4) — it lands on the default, so the header says so."""
    proxy, hub, a, b, _ = two_live
    _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})
    hub.update_backend(b.url, live=False)
    status, headers, _ = _call(proxy, "POST", *_turn("/v1/messages", "claude-sonnet-9"))
    assert status == 200 and headers["x-fleet-default"] == "substitute; model=A; tagged=B"


def test_m1_the_header_is_the_choice_that_picked_the_backend_not_one_recomputed_after(two_live):
    """The tag moves while a non-streamed answer generates: the header still says what chose the server."""
    proxy, hub, a, b, _ = two_live
    _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})
    b.first_byte_delay_s = 1.0
    import threading
    threading.Timer(0.3, lambda: hub.set_default_tags({})).start()
    status, headers, _ = _call(proxy, "POST", *_turn("/v1/chat/completions", "default"))
    assert status == 200 and _posted(b)[-1]["model"] == "B"
    assert headers["x-fleet-default"] == "tagged; model=B"


def test_m1_a_members_alias_turn_carries_the_header(two_live):
    proxy, hub, a, b, _ = two_live
    _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})
    status, headers, _ = _call(proxy, "POST", *_turn("/v1/messages", "default"),
                               headers={"X-Vllm-Role": "member", "X-Vllm-Models": "B"})
    assert status == 200 and headers["x-fleet-default"] == "tagged; model=B"


def test_s8_a_members_alias_turn_waits_for_a_server_coming_like_anyones(two_live):
    proxy, hub, a, b, _ = two_live
    _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})
    for head, name in ((a, "pair"), (b, "gui")):
        hub.update_backend(head.url, live=False)
        hub.set_cluster({**hub.cluster_views[name], "held": False, "state": "starting"}, name)

    def back():
        hub.update_backend(b.url, live=True)
        hub.set_cluster({**hub.cluster_views["gui"], "held": True, "state": "running"}, "gui")
    import threading
    threading.Timer(0.5, back).start()
    status, headers, _ = _call(proxy, "POST", *_turn("/v1/messages", "default"),
                               headers={"X-Vllm-Role": "member", "X-Vllm-Models": "B"})
    assert status == 200 and _posted(b)[-1]["model"] == "B" and headers["x-fleet-default"] == "tagged; model=B"


def test_s2_retrieve_is_open_to_members_and_on_a_load_balancers_port(two_live):
    proxy, *_ = two_live
    status, _, one = _call(proxy, "GET", "/v1/models/B", headers={"X-Vllm-Role": "member", "X-Vllm-Models": "B"})
    assert status == 200 and one["id"] == "B"
    status, _, missing = _call(proxy, "GET", "/v1/models/A", headers={"X-Vllm-Role": "member", "X-Vllm-Models": "B"})
    assert status == 404, "a model outside the grant is not listed for them"


def test_s3_anthropic_retrieve_of_the_alias_is_the_real_model():
    from vllm_lb.models_view import anthropic_model
    listed = {"data": [{"id": "A", "object": "model", "created": 0, "owned_by": "x", "max_model_len": 4096},
                       {"id": "default", "object": "model", "created": 0, "owned_by": "x", "default_of": "A",
                        "max_model_len": 4096}]}
    from vllm_lb.models_view import retrieve
    got = anthropic_model(retrieve(listed, "default", resolve_alias=True))
    assert got["id"] == "A" and got["type"] == "model" and got["max_input_tokens"] == 4096
    assert retrieve(listed, "default", resolve_alias=False)["id"] == "default", "OpenAI's retrieve lists the alias"


def test_s4_the_alias_follows_the_protocol_asked(two_live, monkeypatch):
    """gui (B, tagged) answers OpenAI only: an Anthropic client's alias is the substitute, an OpenAI client's the tag."""
    proxy, hub, a, b, _ = two_live
    _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})
    from vllm_lb import router as router_mod
    stated = router_mod._stated
    monkeypatch.setattr(router_mod, "_stated", lambda bk, snap, cfg, cat: (("openai_chat",), None)
                        if bk.url == b.url else stated(bk, snap, cfg, cat))
    if True:
        _, _, page = _call(proxy, "GET", "/v1/models", headers={"anthropic-version": "2023-06-01"})
        alias = next(m for m in page["data"] if m["id"] == "default")
        assert (alias["default_of"], alias["default_reason"]) == ("A", "substitute")
        _, _, listed = _call(proxy, "GET", "/v1/models")
        alias = next(m for m in listed["data"] if m["id"] == "default")
        assert (alias["default_of"], alias["default_reason"]) == ("B", "tagged")
        _, _, st = _call(proxy, "GET", "/lb/status")
        per = st["default_model"]["chat"]["protocols"]
        assert per["anthropic_messages"] == {"model": "A", "reason": "substitute"}
        assert per["openai_chat"] == {"model": "B", "reason": "tagged"}


def test_s5_a_tag_that_cannot_be_written_is_a_500_naming_the_path_and_logged(two_live, caplog):
    proxy, hub, *_ = two_live
    import os
    os.makedirs(proxy.default_tags.path)            # a directory where the file goes: the write fails
    status, _, body = _call(proxy, "POST", "/lb/load-balancers/chat/default-model", {"model": "B"})
    assert status == 500 and body["error"]["type"] == "tag_not_written" and proxy.default_tags.path in body["error"]["message"]
    assert hub.snapshot().extra["default_tags"] == {}
    assert any("tag_not_written" in r.getMessage() or "not written" in r.getMessage() for r in caplog.records)


def test_s6_an_unreadable_tag_file_is_said_on_every_answer(tmp_path):
    path = tmp_path / default_model.FILE
    path.write_text("{bad")
    store = default_model.DefaultTags(str(path))
    T2 = Table({"main": MAIN}, T.servers, T.models)
    route = resolve(T2, UP, task=CHAT, model=None, tags=store.tags(), tag_error=bool(store.error))
    assert route.default == "tag_unreadable" and route.servers == ("pair",)
    assert default_model.header(route.default, "Big/Served", None) == "tag_unreadable; model=Big/Served"


def test_s6_the_gateway_says_an_unreadable_tag_file_in_header_listing_and_status(two_live):
    proxy, hub, a, b, _ = two_live
    with open(proxy.default_tags.path, "w") as fh:
        fh.write("{bad")
    from vllm_lb.hub import Hub
    from vllm_lb.proxy import Proxy
    p2 = Proxy(proxy.cfg, hub)                       # a boot that finds it unreadable
    assert p2.default_tags.error
    status, headers, _ = _call(proxy, "POST", *_turn("/v1/chat/completions", "default"))
    assert headers["x-fleet-default"] == "tag_unreadable; model=A"
    _, _, listed = _call(proxy, "GET", "/v1/models")
    assert next(d for d in listed["data"] if d["id"] == "default")["default_reason"] == "tag_unreadable"


def test_s9_a_members_listing_names_no_tag_outside_their_grant():
    from vllm_lb.roles import Member, member_models
    listed = {"data": [{"id": "A"}, {"id": "default", "default_of": "A", "default_tag": "B"}]}
    out = member_models(listed, Member(frozenset({"A"})))
    assert out["data"][1]["default_tag"] is None
    assert member_models(listed, Member(frozenset({"A", "B"})))["data"][1]["default_tag"] == "B"


def test_nit_a_tag_goes_with_its_load_balancer(two_live):
    proxy, hub, *_ = two_live
    _call(proxy, "POST", "/lb/load-balancers", {"name": "extra", "task": "chat", "loose": []})
    proxy.default_tags.set("extra", "B", by="t", at=1.0)
    hub.set_default_tags(proxy.default_tags.tags())
    assert _call(proxy, "DELETE", "/lb/load-balancers/extra")[0] == 200
    assert "extra" not in proxy.default_tags.tags() and "extra" not in hub.snapshot().extra["default_tags"]


@pytest.mark.parametrize("model,want", [
    ("plain/Model-1:latest", "tagged; model=plain/Model-1:latest"),
    ("odd;model=x", 'tagged; model="odd;model=x"'),
    ('with "quote" and space', 'tagged; model="with \\"quote\\" and space"'),
])
def test_nit_header_values_are_quoted_when_they_need_it(model, want):
    assert default_model.header("tagged", model, None) == want


def test_nit_created_is_stable(two_live):
    proxy, *_ = two_live
    first = _call(proxy, "GET", "/v1/models")[2]["data"]
    import time
    time.sleep(1.1)
    assert [d["created"] for d in _call(proxy, "GET", "/v1/models")[2]["data"]] == [d["created"] for d in first]
    assert all(d["created"] == 0 for d in first)


def test_s2_retrieve_paths_are_allowed_for_members_and_load_balancer_ports():
    from vllm_lb import endpoints, roles
    assert not endpoints.path_refusal("GET", "/v1/models/Qwen/Qwen3-8B")
    assert roles.member_may("GET", "/v1/models/Qwen/Qwen3-8B", lambda p: False)
    assert roles.member_may("GET", "/v1/models/Qwen%2FQwen3-8B", lambda p: False), "an SDK url-encodes the id"
    assert not roles.member_may("POST", "/v1/models/x", lambda p: False)


def test_nit_an_atomic_write_fsyncs_the_directory_after_the_rename(tmp_path, monkeypatch):
    import os
    from vllm_lb import atomic
    synced = []
    real = os.fsync
    monkeypatch.setattr(atomic.os, "fsync", lambda fd: (synced.append(os.path.isdir(f"/proc/self/fd/{fd}")), real(fd)))
    atomic.write_json(str(tmp_path / "x.json"), {"a": 1})
    assert synced == [False, True], "the file, then its directory (the rename is durable)"
