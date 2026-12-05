"""What the panel reads off the gateway's /lb/status: the ONE server's view, `server` (it was `cluster` until the
gateway named its unit a server). A document without it is never read as "off": an "off" lets a box go down under a
running model, so the reader raises and the app counts the state as unknown (test_api: unknown counts as running)."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from fleet_power.__main__ import cluster_reader


@pytest.fixture
def gateway():
    """A gateway answering GET /lb/status with `doc`, on a loopback port of its own."""
    servers = []

    def serve(doc: dict) -> str:
        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps(doc).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}/lb/status"
    yield serve
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def view(state, *boxes):
    return {"configured": True, "state": state, "boxes": {b: {} for b in boxes}}


def test_one_server_is_its_state_and_its_boxes(gateway):
    url = gateway({"server": view("running", "box-b", "box-a"), "servers": {"pair": view("running", "box-b", "box-a")}, "declared": []})
    assert cluster_reader(url)() == {"ok": True, "state": "running", "boxes": ["box-a", "box-b"],
                                     "servers": [{"name": "pair", "state": "running", "boxes": ["box-a", "box-b"]}]}
    none = cluster_reader(gateway({"server": {"configured": False}, "servers": {}, "declared": []}))()
    assert none == {"ok": True, "state": "off", "boxes": [], "servers": []}


def test_several_servers_are_each_read_and_a_running_one_is_never_off(gateway):
    """With several servers the gateway's one-server view names nobody (`configured: false`): read alone it said
    "off" while a server ran, and a box went down under it with no confirmation asked."""
    url = gateway({"server": {"configured": False, "servers": ["pair", "gui"]},
                   "servers": {"pair": view("off", "box-a", "box-b"), "gui": view("running", "box-c")}, "declared": []})
    got = cluster_reader(url)()
    assert got["servers"] == [{"name": "pair", "state": "off", "boxes": ["box-a", "box-b"]},
                              {"name": "gui", "state": "running", "boxes": ["box-c"]}]
    assert got["ok"] is True and got["state"] == "pair off · gui running" and got["boxes"] == ["box-c"]


def test_a_node_states_its_boxes_in_its_topology(gateway):
    url = gateway({"server": {"configured": False}, "servers": {
        "node": {"configured": True, "state": "running", "topology": {"boxes": ["box-c"]}}}, "declared": []})
    assert cluster_reader(url)()["servers"] == [{"name": "node", "state": "running", "boxes": ["box-c"]}]


def test_a_status_without_the_servers_is_unknown_and_never_off(gateway):
    url = gateway({"cluster": {"configured": True, "state": "running", "boxes": {"box-a": {}}}})
    with pytest.raises(ValueError, match="no `servers`"):
        cluster_reader(url)()


def test_a_classic_server_is_read_off_the_backends_up_when_it_answers(gateway):
    """A classic server (one engine on one box, a `backends[]` row naming its `server` and `box`) is a server too:
    running while the gateway reads it `live`, off only when the gateway STATES it off (`parked`: switched off by the
    operator), unknown when it merely did not answer the last probe — on the box its fleet entry names."""
    url = gateway({"server": view("off", "box-a"), "servers": {"pair": view("off", "box-a")}, "backends": [
        {"kind": "cluster", "server": "pair", "box": None, "live": False},
        {"kind": "vllm", "server": "classic-c", "box": "box-c", "live": True},
        {"kind": "vllm", "server": "classic-d", "box": None, "live": True},
        {"kind": "vllm", "server": "classic-e", "box": "box-e", "live": False},
        {"kind": "vllm", "server": None, "box": "box-f", "live": True},
        {"kind": "vllm", "server": "classic-g", "box": "box-g", "live": False, "parked": True}], "declared": []})
    got = cluster_reader(url)()
    assert got["servers"] == [
        {"name": "pair", "state": "off", "boxes": ["box-a"]},
        {"name": "classic-c", "state": "running", "boxes": ["box-c"], "classic": True},
        {"name": "classic-d", "state": "running", "boxes": [], "classic": True},
        {"name": "classic-e", "state": None, "boxes": ["box-e"], "classic": True},
        {"name": "classic-g", "state": "off", "boxes": ["box-g"], "classic": True}]
    assert got["boxes"] == ["box-c", "box-e"]
    assert got["state"] == "pair off · classic-c running · classic-d running · classic-e unknown · classic-g off"


def test_a_server_carries_what_the_gateway_says_of_it(gateway):
    url = gateway({"server": {"configured": False}, "servers": {
        "pair": {**view("unknown", "box-a"), "detail": "  cannot observe box-a (status: exit 255)\n"}}, "declared": []})
    assert cluster_reader(url)()["servers"] == [
        {"name": "pair", "state": "unknown", "boxes": ["box-a"], "detail": "cannot observe box-a (status: exit 255)"}]


@pytest.mark.parametrize("live", ["missing", None, False, "no"], ids=["missing", "null", "false", "not a boolean"])
def test_a_classic_server_the_gateway_does_not_state_off_counts_as_up(gateway, live):
    """`live: false` is the gateway's last probe, not a statement that the server is off: one missed probe would let
    a power-off through under a loaded model. A row with no `live`, a null, a false or anything else is UNKNOWN —
    not off — and its box is held. Only `parked` (the operator switched it off) with no live answer is off."""
    row = {"kind": "vllm", "server": "classic-c", "box": "box-c", **({} if live == "missing" else {"live": live})}
    got = cluster_reader(gateway({"server": {"configured": False}, "servers": {}, "declared": [], "backends": [row]}))()
    assert got["servers"] == [{"name": "classic-c", "state": None, "boxes": ["box-c"], "classic": True}]
    assert got["boxes"] == ["box-c"]
    parked_but_answering = {**row, "live": True, "parked": True}
    got = cluster_reader(gateway({"server": {"configured": False}, "servers": {}, "declared": [],
                                  "backends": [parked_but_answering]}))()
    assert got["servers"][0]["state"] == "running", "an answering engine is up, whatever its switch says"


def test_a_declared_server_outside_this_run_that_holds_its_boxes_is_read(gateway):
    """`servers` is this RUN's servers. A server the fleet declares, not in this run, whose stored switch is on
    (`declared[].holding`) keeps its boxes — the gateway says "its boxes stay held" — and was invisible here: its
    box could be cut with no tick. It is read as `holding` (not off) on its `boxes`; one already in the run is read
    once, by its view."""
    url = gateway({"server": view("off", "box-a"), "servers": {"pair": view("off", "box-a")}, "declared": [
        {"name": "pair", "active": True, "holding": True, "boxes": ["box-a"]},
        {"name": "gui", "active": False, "holding": True, "boxes": ["box-c"]},
        {"name": "idle", "active": False, "holding": False, "boxes": ["box-b"]},
        {"name": "strays", "active": False, "holding": True, "boxes": None}]})
    got = cluster_reader(url)()
    assert got["servers"] == [{"name": "pair", "state": "off", "boxes": ["box-a"]},
                              {"name": "gui", "state": "holding", "boxes": ["box-c"], "declared": True},
                              {"name": "strays", "state": "holding", "boxes": [], "declared": True}]
    assert got["boxes"] == ["box-c"]


@pytest.mark.parametrize("declared", ["missing", None, {"pair": {}}, "x"])
def test_a_status_without_a_readable_declared_list_is_unknown_and_never_off(gateway, declared):
    doc = {"server": view("off", "box-a"), "servers": {"pair": view("off", "box-a")}}
    if declared != "missing":
        doc["declared"] = declared
    with pytest.raises(ValueError, match="no `declared`"):
        cluster_reader(gateway(doc))()


@pytest.mark.parametrize("entry", [
    {"name": "gui", "active": False, "boxes": ["box-c"]},                        # `holding` missing
    {"name": "gui", "active": False, "holding": None, "boxes": ["box-c"]},
    {"name": "gui", "active": False, "holding": "false", "boxes": ["box-c"]},   # a word is not the plain False
    {"name": "gui", "active": False, "holding": 0, "boxes": ["box-c"]},
    {"name": "gui", "active": False, "holding": "", "boxes": ["box-c"]},
    {"name": "gui", "active": False, "holding": [], "boxes": ["box-c"]},
], ids=["missing", "null", "word", "zero", "empty", "list"])
def test_a_declared_holding_that_is_not_plainly_false_holds(gateway, entry):
    """Only `holding: false` — the gateway saying the server does not hold — frees a declared server's boxes. A
    missing, null or non-boolean `holding` says nothing of the kind: the server is read as holding (the safe side —
    its box asks for the tick), never as off."""
    url = gateway({"server": view("off", "box-a"), "servers": {"pair": view("off", "box-a")}, "declared": [entry]})
    got = cluster_reader(url)()
    assert {"name": "gui", "state": "holding", "boxes": ["box-c"], "declared": True} in got["servers"]
    assert got["boxes"] == ["box-c"]


def test_a_declared_holding_plainly_false_does_not_hold(gateway):
    url = gateway({"server": view("off", "box-a"), "servers": {"pair": view("off", "box-a")},
                   "declared": [{"name": "gui", "active": False, "holding": False, "boxes": ["box-c"]}]})
    assert [s["name"] for s in cluster_reader(url)()["servers"]] == ["pair"]
