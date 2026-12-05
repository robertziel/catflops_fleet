"""THE ROUTES' API (docs/design/load-balancers.md §6; vllm_lb/proxy.py, vllm_lb/routes.py).

  POST /lb/servers/<n>[/kv/clear|/default]   a server's switch (was /lb/clusters/<n>…); /activate, /deactivate: 410
  GET  /lb/servers/<n>/estimate
  POST /lb/servers/<n>/attach {"load_balancer": "<name>"} · /detach
  GET  /lb/load-balancers                                          the routes (what the fleet file states)
  POST /lb/load-balancers {name, task[, default, names, loose]}    create
  POST /lb/load-balancers/<n> {default?, names?, loose?}           edit
  DELETE /lb/load-balancers/<n>                                    only with no server attached

Every change is SAVED to the fleet file (vllm_lb/fleet_store.py) and is an admin's — tests/test_routes_persist.py
reads the file back; the routes it replaced answer 410 naming the new one.
"""
from __future__ import annotations

from tests.error_word import code_of, said

import http.client
import json
from dataclasses import replace

import pytest

from tests.fleet_files import PARALLEL, write
from tests.test_parallel_clusters import api, two_live  # noqa: F401 — fixtures
from vllm_lb.config import Config
from tests.wiring import WIRING


def _cfg(tmp_path, text=PARALLEL) -> Config:
    return replace(Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, text),
                                    "LB_SERVER_STATE": str(tmp_path / "cluster.json")}),
                   listen_host="127.0.0.1", listen_port=0)


SMALL = {"name": "small", "task": "chat", "default": False, "names": ["small-*"], "loose": []}


# ── /lb/status ───────────────────────────────────────────────────────────────

def test_status_carries_the_load_balancers_and_each_servers_attachment(tmp_path, api):
    _, call = api(_cfg(tmp_path))
    status, body = call("GET", "/lb/status")
    assert status == 200
    assert body["load_balancers"] == [{
        "name": "chat", "task": "chat", "default": True, "names": [],
        "loose": [["pair", "node-1-classic", "node-2-classic"]], "port": None,
        "servers": ["pair", "gui", "node-1-classic", "node-2-classic"], "routed": 0, "refused": 0,
        "windows": [],                                        # none live: no model holds a window (lb_window.py)
        "endpoint": {"port": None, "bind": "127.0.0.1", "networks": [],
                     "missing": "no endpoint: set a port for chat (it is reached only through the main port, by the "
                                "model a request names)"},
        "default_model": {"tag": None, "by": None, "at": None, "model": None, "reason": None, "loose": True,
                          "error": "", "tag_servers": [],
                          "protocols": {"anthropic_messages": {"model": None, "reason": None},
                                        "openai_chat": {"model": None, "reason": None}}}}]
    assert "routes_changed" not in body, "every change is saved: the routes never differ from the file"
    assert {d["name"]: d["load_balancer"] for d in body["declared"]} == {"pair": "chat", "gui": "chat"}
    assert {b["server"]: b["load_balancer"] for b in body["backends"]} == {
        "pair": "chat", "gui": "chat", "node-1-classic": "chat", "node-2-classic": "chat"}
    assert body["servers"]["pair"]["switch"] == "/lb/servers/pair"


# ── attach / detach ──────────────────────────────────────────────────────────

def test_a_server_is_detached_and_attached(tmp_path, api):
    _, call = api(_cfg(tmp_path))
    assert call("POST", "/lb/servers/gui/detach", {}) == (200, {"server": "gui", "load_balancer": None})
    _, body = call("GET", "/lb/status")
    assert body["load_balancers"][0]["servers"] == ["pair", "node-1-classic", "node-2-classic"]
    assert {d["name"]: d["load_balancer"] for d in body["declared"]}["gui"] is None
    status, body = call("POST", "/lb/servers/gui/detach", {})
    assert status == 409 and code_of(body) == "already_detached"
    assert call("POST", "/lb/servers/gui/attach", {"load_balancer": "chat"}) == (
        200, {"server": "gui", "load_balancer": "chat"})
    status, body = call("POST", "/lb/servers/gui/attach", {"load_balancer": "ghost"})
    assert status == 404 and code_of(body) == "load_balancer_unknown"
    status, body = call("POST", "/lb/servers/ghost/attach", {"load_balancer": "chat"})
    assert status == 404 and "pair" in body["error"]["message"]


def test_a_classic_server_is_attached_and_detached_like_any_other(tmp_path, api):
    _, call = api(_cfg(tmp_path))
    assert call("POST", "/lb/servers/node-1-classic/detach", {})[0] == 200
    _, body = call("GET", "/lb/status")
    assert body["load_balancers"][0]["loose"] == [["pair", "node-2-classic"]]
    status, body = call("POST", "/lb/servers/node-1-classic", {"enabled": True})
    assert status == 409 and code_of(body) == "server_has_no_switch", "the broker starts it, not the panel"


def test_a_detached_server_is_offered_no_request_and_an_attached_one_is_again(two_live):
    proxy, _, a, b, post = two_live
    assert post("B")[0] == 200

    def call(path, body):
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
        conn.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"{}")
    assert call("/lb/servers/gui/detach", {})[0] == 200
    status, body = post("B")
    # no request reaches a detached server — and its model's name is never moved onto the default's: refused naming it
    assert status == 503 and body["error"]["details"]["error_code"] == "model_not_served", body
    assert "gui" in body["error"]["message"] and "attached to no load balancer" in body["error"]["message"], body
    assert len([r for r in b.requests if r["method"] == "POST"]) == 1 and not [r for r in a.requests if r["method"] == "POST"]
    assert call("/lb/servers/gui/attach", {"load_balancer": "chat"})[0] == 200
    assert post("B")[0] == 200


# ── load balancers ───────────────────────────────────────────────────────────

def test_a_load_balancer_is_created_edited_and_deleted(tmp_path, api):
    _, call = api(_cfg(tmp_path))
    status, body = call("POST", "/lb/load-balancers", SMALL)
    assert status == 200 and body["load_balancer"]["name"] == "small"
    assert call("POST", "/lb/servers/gui/attach", {"load_balancer": "small"})[0] == 200
    status, body = call("POST", "/lb/load-balancers/small", {"loose": ["gui"]})
    assert status == 200 and body["load_balancer"]["loose"] == ["gui"] and body["load_balancer"]["servers"] == ["gui"]
    status, body = call("DELETE", "/lb/load-balancers/small")
    assert status == 409 and code_of(body) == "load_balancer_in_use" and "gui" in body["error"]["message"]
    assert call("POST", "/lb/servers/gui/detach", {})[0] == 200
    assert call("DELETE", "/lb/load-balancers/small") == (200, {"deleted": "small"})
    status, body = call("GET", "/lb/load-balancers")
    assert status == 200 and [lb["name"] for lb in body["load_balancers"]] == ["chat"]
    assert set(body) == {"load_balancers", "servers"} and body["servers"]["gui"] is None, \
        "no `changed`, no YAML to paste: the file is the record"


@pytest.mark.parametrize("method, path, body, status, kind", [
    ("POST", "/lb/load-balancers", {**SMALL, "default": True}, 409, "routes_refused"),
    ("POST", "/lb/load-balancers", {**SMALL, "name": "chat"}, 409, "load_balancer_exists"),
    ("POST", "/lb/load-balancers", {"name": "b"}, 400, "bad_request"),
    ("POST", "/lb/load-balancers/chat", {"loose": ["ghost"]}, 409, "routes_refused"),
    ("POST", "/lb/load-balancers/ghost", {"default": False}, 404, "load_balancer_unknown"),
    ("DELETE", "/lb/load-balancers/ghost", None, 404, "load_balancer_unknown"),
    ("DELETE", "/lb/load-balancers/chat", None, 409, "load_balancer_in_use"),
])
def test_a_change_the_invariants_refuse_is_answered_in_their_words_and_changes_nothing(tmp_path, api, method, path, body,
                                                                                       status, kind):
    _, call = api(_cfg(tmp_path))
    before = open(tmp_path / "fleet.yml", "rb").read()
    got, answer = call(method, path, body)
    assert (got, code_of(answer)) == (status, kind), answer
    assert open(tmp_path / "fleet.yml", "rb").read() == before and not (tmp_path / "backups").exists()


@pytest.mark.parametrize("ctype", [None, "text/plain", "text/plain; x=json", "application/x-www-form-urlencoded"])
def test_a_route_change_a_cross_site_page_could_send_is_refused(tmp_path, api, ctype):
    _, call = api(_cfg(tmp_path))
    before = open(tmp_path / "fleet.yml", "rb").read()
    for method, path, raw in (("POST", "/lb/servers/gui/detach", b"{}"), ("POST", "/lb/load-balancers", json.dumps(SMALL).encode()),
                              ("POST", "/lb/load-balancers/chat", b'{"default": false}'),
                              ("DELETE", "/lb/load-balancers/chat", b"")):
        status, _ = call(method, path, ctype=ctype, raw=raw)
        assert status == 415, (method, path, status)
    assert open(tmp_path / "fleet.yml", "rb").read() == before


def test_the_routes_are_an_admins(tmp_path, api):
    from vllm_lb import roles
    for method, path in (("POST", "/lb/servers/gui/attach"), ("POST", "/lb/servers/gui/detach"),
                         ("POST", "/lb/load-balancers"), ("POST", "/lb/load-balancers/chat"),
                         ("DELETE", "/lb/load-balancers/chat"), ("GET", "/lb/load-balancers")):
        assert roles.member_may(method, path, lambda p: False) is False, (method, path)


# ── the routes these replaced ────────────────────────────────────────────────

@pytest.mark.parametrize("method, path, new", [
    ("POST", "/lb/cluster", "/lb/servers/<name>"),
    ("GET", "/lb/cluster/estimate", "/lb/servers/<name>/estimate"),
    ("POST", "/lb/clusters/pair", "/lb/servers/pair"),
    ("POST", "/lb/clusters/gui/activate", "GET /lb/status"),
    ("POST", "/lb/clusters/pair/kv/clear", "/lb/servers/pair/kv/clear"),
    ("GET", "/lb/clusters/pair/estimate", "/lb/servers/pair/estimate"),
    ("GET", "/lb/launcher", "GET /lb/board"),
    ("POST", "/lb/launcher/start", "POST /lb/servers"),
    ("POST", "/lb/launcher/presets", "POST /lb/servers"),
])
def test_a_retired_route_answers_410_naming_the_one_that_replaced_it(tmp_path, api, method, path, new):
    _, call = api(_cfg(tmp_path))
    status, body = call(method, path, {} if method == "POST" else None)
    assert status == 410 and code_of(body) == "route_retired" and new in body["error"]["message"], body


def test_a_servers_run_and_switch_are_under_its_own_route(tmp_path, api):
    from tests.test_parallel_clusters import SHARED
    hub, call = api(_cfg(tmp_path, SHARED))
    assert set(hub.cluster_cfgs) == {"pair", "gui", "alt"}, "every launchable server is in the run: nothing activates"
    status, body = call("POST", "/lb/servers/gui/activate")
    assert status == 410 and code_of(body) == "route_retired", body
    status, body = call("POST", "/lb/servers/nope/activate")
    assert status == 404 and code_of(body) == "server_unknown" and "gui" in body["error"]["message"]


# ── what an answer and the model list say ────────────────────────────────────

def test_an_answer_names_the_server_and_the_load_balancer_that_routed_it(two_live):
    _, _, _, _, post = two_live
    seen: dict = {}
    assert post("B", seen)[0] == 200
    assert (seen["x-lb-server"], seen["x-lb-load-balancer"]) == ("gui", "chat")
    assert post("A", seen)[0] == 200 and seen["x-lb-server"] == "pair"


def test_a_load_balancer_counts_what_it_routed_and_refused(two_live):
    proxy, _, _, _, post = two_live
    assert post("A")[0] == 200 and post("B")[0] == 200
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
    conn.request("POST", "/lb/load-balancers/chat", body=json.dumps({"loose": "refuse"}),
                 headers={"Content-Type": "application/json"})
    assert conn.getresponse().status == 200
    status, body = post("nobody-serves-this")
    assert status == 400 and code_of(body) == "model_required", body
    (chat,) = proxy.status()["load_balancers"]
    assert (chat["routed"], chat["refused"]) == (2, 1)


def test_the_model_list_says_each_models_server_load_balancer_and_the_default(two_live):
    proxy, _, _, _, _ = two_live
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
    conn.request("GET", "/v1/models")
    rows = {m["id"]: m for m in json.loads(conn.getresponse().read())["data"]}
    assert (rows["A"]["server"], rows["A"]["load_balancer"], rows["A"]["default"]) == ("pair", "chat", True)
    assert (rows["B"]["server"], rows["B"]["load_balancer"], rows["B"]["default"]) == ("gui", "chat", False)


# ── a refusal names a route that answers; one lookup of a server for every method ──────────────────

@pytest.mark.parametrize("method, path", [
    ("POST", "/lb/cluster"), ("GET", "/lb/cluster"), ("GET", "/lb/cluster/estimate"), ("POST", "/lb/cluster/estimate"),
    ("POST", "/lb/clusters/pair"), ("GET", "/lb/clusters/pair"), ("GET", "/lb/clusters"),
    ("POST", "/lb/clusters/gui/activate"), ("POST", "/lb/clusters/pair/kv/clear"),
    ("GET", "/lb/clusters/pair/estimate"), ("POST", "/lb/clusters/pair/start"), ("POST", "/lb/clusters/pair/default"),
    ("POST", "/lb/clusters/pair/stop"), ("GET", "/lb/launcher"), ("POST", "/lb/launcher/presets"),
])
def test_every_retired_route_names_a_route_that_answers(tmp_path, api, method, path):
    """The 410 says `<METHOD> <path>` of what replaced it; asked (a server's name for `<name>`), that route is not a
    404 — never a route that does not exist."""
    import re
    _, call = api(_cfg(tmp_path))
    status, body = call(method, path, {} if method == "POST" else None)
    assert status == 410 and code_of(body) == "route_retired", body
    named = re.search(r"— (GET|POST) (/lb/\S+)", body["error"]["message"])
    assert named, body
    assert body["error"]["message"].count(named.group(0)[2:]) == 1, "the route is named once: " + body["error"]["message"]
    status, out = call(named.group(1), named.group(2).replace("<name>", "pair"), {} if named.group(1) == "POST" else None)
    assert status not in (404, 405, 410), (named.group(0), status, out)
    word = path.rsplit("/", 1)[-1]
    if word in ("start", "stop"):
        # STARTING a server is its switch — never where the servers are read: the route and the body that does it.
        enabled = "true" if word == "start" else "false"
        assert named.group(0)[2:] == "POST /lb/servers/pair", body
        assert f'{{"enabled": {enabled}}}' in body["error"]["message"], body


def test_a_classic_servers_estimate_is_refused_as_its_switch_is_never_as_unknown(tmp_path, api):
    _, call = api(_cfg(tmp_path))
    for method, path in (("GET", "/lb/servers/node-1-classic/estimate"), ("POST", "/lb/servers/node-1-classic")):
        status, body = call(method, path, {} if method == "POST" else None)
        assert status == 409 and code_of(body) == "server_has_no_switch", (method, body)
    for method, path in (("GET", "/lb/servers/nope/estimate"), ("POST", "/lb/servers/nope")):
        status, body = call(method, path, {} if method == "POST" else None)
        assert status == 404 and code_of(body) == "server_unknown", (method, body)
        assert "node-1-classic" in body["error"]["message"] and "pair" in body["error"]["message"]


@pytest.mark.parametrize("method, path, right", [
    ("POST", "/lb/servers/pair/estimate", "GET"), ("GET", "/lb/servers/pair/kv/clear", "POST"),
    ("GET", "/lb/servers/pair/attach", "POST"), ("GET", "/lb/servers/pair", "POST"),
])
def test_a_servers_route_asked_with_the_wrong_method_says_which_method_it_takes(tmp_path, api, method, path, right):
    _, call = api(_cfg(tmp_path))
    status, body = call(method, path, {} if method == "POST" else None)
    assert status == 405 and code_of(body) == "method_not_allowed", body
    assert f"{right} {path}" in body["error"]["message"], body


def test_a_load_balancers_task_cannot_be_edited_and_the_refusal_says_so(tmp_path, api):
    _, call = api(_cfg(tmp_path))
    status, body = call("POST", "/lb/load-balancers/chat", {"task": "transcription"})
    said = body["error"]["message"]
    assert status == 400 and "task cannot be changed" in said and "create" in said, body
    assert "unknown task" not in said
