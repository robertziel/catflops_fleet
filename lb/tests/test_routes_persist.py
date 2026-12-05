"""EVERY ROUTE CHANGE IS SAVED TO THE FLEET FILE (vllm_lb/proxy.py `save_routes`, vllm_lb/fleet_store.py;
operator 2026-12-03: "a drag saves to the fleet file").

Through the API, end to end: the change is in the file a fresh loader reads (what a restart routes by), the old file is
a dated backup beside it, and a change the file cannot take — the loader refuses it, or the operator's own edit on disk
is invalid or changed more than routes — writes nothing and says why.
"""
from __future__ import annotations

import http.client
import json
from dataclasses import replace
from pathlib import Path

from tests.fleet_files import PARALLEL, write
from tests.test_parallel_clusters import api, two_live  # noqa: F401 — fixtures
from vllm_lb.config import Config
from vllm_lb.fleet import load_fleet
from tests.wiring import WIRING


def _cfg(tmp_path, text=PARALLEL) -> Config:
    return replace(Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, text),
                                    "LB_SERVER_STATE": str(tmp_path / "cluster.json")}),
                   listen_host="127.0.0.1", listen_port=0)


def _fresh(tmp_path):
    """The fleet file as a restarted gateway reads it."""
    return load_fleet(tmp_path / "fleet.yml")


def test_an_attach_is_in_the_file_a_fresh_loader_reads_and_joins_the_loose_order(tmp_path, api):
    _, call = api(_cfg(tmp_path))
    old = (tmp_path / "fleet.yml").read_bytes()
    assert call("POST", "/lb/servers/gui/detach", {})[0] == 200
    assert _fresh(tmp_path).servers["gui"].load_balancer is None
    assert call("POST", "/lb/servers/gui/attach", {"load_balancer": "chat"}) == (
        200, {"server": "gui", "load_balancer": "chat"})
    fleet = _fresh(tmp_path)
    assert fleet.servers["gui"].load_balancer == "chat"
    assert fleet.load_balancers["chat"].loose == (("pair", "node-1-classic", "node-2-classic"), ("gui",)), \
        "attached by drag, it takes the requests that name no model — at the end of the order"
    backups = sorted((tmp_path / "backups").iterdir())
    assert len(backups) == 2 and backups[0].read_bytes() == old, "one dated backup per write, the first the old file"


def test_a_request_naming_no_model_on_the_default_load_balancer_reaches_the_attached_server(two_live):
    """gui is attached to chat by a drag and the pair is off: a request naming a model nothing claims goes to chat (the
    default) and walks its `loose` order — where the attach put gui."""
    proxy, hub, a, b, post = two_live

    def call(path, body):
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
        conn.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"{}")
    hub.update_backend(a.url, live=False)
    hub.set_cluster({**hub.cluster_views["pair"], "held": False, "state": "off", "detail": "stopped",
                     "desired": {"mode": "classic"}}, "pair")
    assert call("/lb/servers/gui/detach", {})[0] == 200
    assert post("a-name-nothing-knows")[0] == 503, "detached: no request reaches it"
    assert call("/lb/servers/gui/attach", {"load_balancer": "chat"})[0] == 200
    status, body = post("a-name-nothing-knows")
    assert status == 200, body
    assert [json.loads(r["body"])["model"] for r in b.requests if r["method"] == "POST"] == ["B"], \
        "gui took it, as the model it serves"


def test_a_load_balancer_created_twice_is_refused_the_second_time_and_the_first_is_in_the_file(tmp_path, api):
    _, call = api(_cfg(tmp_path))
    status, body = call("POST", "/lb/load-balancers", {"task": "transcription", "name": "speech"})
    assert status == 200 and body["load_balancer"]["default"] is True
    assert _fresh(tmp_path).load_balancers["speech"].task == "transcription"
    status, body = call("POST", "/lb/load-balancers", {"task": "chat", "name": "chat"})
    assert status == 409 and "chat exists" in body["error"]["message"], body


def test_a_hand_edit_of_the_routes_on_disk_is_adopted_before_the_change(tmp_path, api):
    _, call = api(_cfg(tmp_path))
    path = tmp_path / "fleet.yml"
    path.write_text(path.read_text().replace("names: []", "names: [hand-*]"))
    assert call("POST", "/lb/servers/gui/detach", {})[0] == 200
    fleet = _fresh(tmp_path)
    assert fleet.load_balancers["chat"].names == ("hand-*",) and fleet.servers["gui"].load_balancer is None
    _, body = call("GET", "/lb/load-balancers")
    assert body["load_balancers"][0]["names"] == ["hand-*"], "the gateway routes by the file it adopted"


def test_an_invalid_hand_edit_on_disk_refuses_the_change_in_the_loaders_words(tmp_path, api):
    _, call = api(_cfg(tmp_path))
    path = tmp_path / "fleet.yml"
    broken = path.read_text().replace("names: []", "names: [hand-*, hand-*]")
    path.write_text(broken)
    status, body = call("POST", "/lb/servers/gui/detach", {})
    assert status == 409 and body["error"]["type"] == "fleet_invalid_on_disk", body
    assert "names lists a name twice" in body["error"]["message"]
    assert path.read_text() == broken and not (tmp_path / "backups").exists()
    _, body = call("GET", "/lb/load-balancers")
    assert body["servers"]["gui"] == "chat", "nothing changed in the gateway either"


def test_a_hand_edit_of_a_server_that_is_not_off_refuses_the_change_naming_it(tmp_path, api):
    """The live fleet swap (proxy.py `swap_fleet`) takes a hand-edited server before the write — but never re-describes
    one that may be running (the pair is not observed yet): the write is refused, naming it, and nothing is written."""
    _, call = api(_cfg(tmp_path))
    path = tmp_path / "fleet.yml"
    edited = path.read_text().replace("max_num_batched_tokens: 8192", "max_num_batched_tokens: 4096")
    path.write_text(edited)
    status, body = call("POST", "/lb/servers/gui/detach", {})
    assert status == 409 and body["error"]["type"] == "server_not_off", body
    assert "'pair'" in body["error"]["message"] and "max_num_batched_tokens" in body["error"]["message"]
    assert path.read_text() == edited


def test_a_hand_edit_of_an_off_server_is_swapped_in_and_kept_under_the_change(tmp_path, api):
    hub, call = api(_cfg(tmp_path))
    hub.set_cluster({**hub.cluster_views["pair"], "state": "off", "desired": {"mode": "classic"}}, "pair")
    path = tmp_path / "fleet.yml"
    path.write_text(path.read_text().replace("max_num_batched_tokens: 8192", "max_num_batched_tokens: 4096"))
    assert call("POST", "/lb/servers/gui/detach", {})[0] == 200
    fleet = _fresh(tmp_path)
    assert fleet.servers["pair"].max_num_batched_tokens == 4096 and fleet.servers["gui"].load_balancer is None
    assert hub.cluster_cfgs["pair"].cluster_max_num_batched_tokens == 4096, "the gateway runs the edited server"


def test_a_change_the_loader_refuses_writes_nothing(tmp_path, api):
    """A load balancer whose order lists a server attached elsewhere: refused, and the file is byte-identical."""
    _, call = api(_cfg(tmp_path))
    before = (tmp_path / "fleet.yml").read_bytes()
    status, body = call("POST", "/lb/load-balancers", {"task": "transcription", "name": "speech", "loose": ["gui"]})
    assert status == 409, body
    assert (tmp_path / "fleet.yml").read_bytes() == before and not Path(tmp_path / "backups").exists()
