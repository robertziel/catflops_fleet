"""SERVERS FROM RECIPES (vllm_lb/servers_api.py): POST /lb/servers, DELETE /lb/servers/<n> with its server-side Undo,
…/keep, …/retry, …/label, …/move — every write saved to the fleet file under the run's lock (operator, 2026-12-03).

  POST {recipe, group, box?}   placed (placement.py), written to the fleet file, joined to the run with no restart, its
                               first switch the target's settings, mode up. Routed only when exactly ONE load balancer
                               of its task exists; never creates one. Refused naming the phase while its image or
                               checkpoint is not on the boxes yet.
  DELETE                       every server the gateway starts — from a recipe or written by hand: a pending removal
                               (10 s) — keep, or a Start, cancels; at the deadline it is stopped, and once off its entry
                               leaves the fleet file and its state is archived. A broker's server: 409 "started by the
                               broker". A plain Stop (the switch's off) keeps the entry.
"""
from __future__ import annotations

import http.client
import json
import os
import threading
from dataclasses import replace

import pytest
import yaml

from tests.fleet_files import write
from tests.test_placement import HEADS, NATIVE, STORE, RecordedProber, native_tag, pins, stock
from vllm_lb.config import Config
from vllm_lb.hub import Hub
from vllm_lb.servers_api import NOT_ROUTED
from tests.wiring import WIRING


def _env(tmp_path) -> dict:
    return {"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": str(tmp_path / "fleet.yml"),
            "LB_SERVER_STATE": str(tmp_path / "cluster.json")}


class Gateway:
    def __init__(self, tmp_path, proxy, hub, run):
        self.tmp_path, self.proxy, self.hub, self.run = tmp_path, proxy, hub, run
        self.now = [1_000_000.0]
        proxy.servers_api.clock = lambda: self.now[0]
        proxy.servers_api.pins_dir = pins(tmp_path)
        proxy.servers_api.prober = self.prober = RecordedProber(tmp_path)

    def call(self, method, path, body=None, ctype="application/json"):
        conn = http.client.HTTPConnection("127.0.0.1", self.proxy.port, timeout=30)
        conn.request(method, path, body=None if body is None else json.dumps(body),
                     headers={"Content-Type": ctype} if ctype else {})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"{}")

    def fleet(self) -> dict:
        return yaml.safe_load((self.tmp_path / "fleet.yml").read_text())

    def off(self, name):
        self.hub.set_cluster({**self.hub.cluster_views[name], "state": "off", "held": False,
                              "desired": {"mode": "classic"}}, name)

    def tick(self, later: float = 0.0):
        self.now[0] += later
        self.proxy.servers_api.tick(self.now[0])

    def desired(self, name):
        return self.run.switches[name].load()


@pytest.fixture
def gateway(tmp_path):
    """boot(text, stocked=both pair boxes) → Gateway over the fleet file `text`, listening, the declared pair off."""
    from vllm_lb.cluster_run import ClusterRun
    from vllm_lb.proxy import Proxy
    started = []

    def boot(text=HEADS, stocked=("node-1", "node-2"), off=("pair",), fresh=True):
        if fresh:
            write(tmp_path, text)
        for b in stocked:
            stock(tmp_path, b, {native_tag(): {"id": "sha256:" + "a" * 64, "bytes": 21_000_000_000}})
        cfg = replace(Config.from_env(_env(tmp_path)), listen_host="127.0.0.1", listen_port=0)
        hub = Hub(cfg)
        run = ClusterRun(cfg, hub, None)
        run.start(None)
        proxy = Proxy(cfg, hub, cluster_switch=None, run=run)
        proxy.start()
        started.append(proxy)
        g = Gateway(tmp_path, proxy, hub, run)
        for n in off:
            g.off(n)
        return g
    yield boot
    for p in started:
        p.stop()


NO_LB = HEADS.replace("load_balancer: chat", "load_balancer: none").split("load_balancers:")[0] + "load_balancers: {}\n"
TWO_LBS = HEADS + "  chat2: {port: none, task: chat, default: false, names: [], loose: []}\n"


# ── POST /lb/servers ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_recipe_drop_is_written_joined_switched_up_and_routed_to_the_one_load_balancer(gateway):
    g = gateway()
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status == 201, body
    assert body["server"] == "flash-next" and body["target"] == "2x-gb10"
    assert body["boxes"] == ["node-1", "node-2"] and body["load_balancer"] == "chat" and body["alerts"] == []
    entry = g.fleet()["servers"]["flash-next"]
    assert entry == {"load_balancer": "chat", "control": "ssh", "boxes": ["node-1", "node-2"], "recipe": NATIVE,
                     "target": "2x-gb10"}
    assert "flash-next" in g.fleet()["load_balancers"]["chat"]["loose"], "joined the load balancer's order (an attach)"
    assert "flash-next" in g.hub.cluster_cfgs and "flash-next" in g.run.loops.loops, "in the run, no restart"
    d = g.desired("flash-next")
    assert d.mode == "cluster" and d.model_choice == NATIVE
    assert (d.max_num_seqs, d.max_model_len) == (6, 262144), "the target's settings, as the switch's defaults"
    assert d.kv_cache_dtype is None, "the profile's own — the target's fp8_e4m3, its one home"
    assert os.path.exists(g.tmp_path / "servers" / "flash-next" / "boxes.json"), "its boxes recorded before its wish"


def test_with_no_load_balancer_of_its_task_it_is_left_unrouted_and_none_is_created(gateway):
    g = gateway(NO_LB)
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status == 201, body
    assert body["load_balancer"] is None and body["routed"] == "not routed — pick a load balancer in its details"
    assert g.fleet()["load_balancers"] in ({}, None) and g.fleet()["servers"]["flash-next"]["load_balancer"] == "none"


def test_with_two_load_balancers_of_its_task_it_is_left_unrouted(gateway):
    g = gateway(TWO_LBS)
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status == 201 and body["load_balancer"] is None, body
    assert g.fleet()["servers"]["flash-next"]["load_balancer"] == "none"


@pytest.mark.parametrize("extra", [{}, {"load_balancer": None}], ids=["absent", "null"])
def test_the_boards_drop_naming_no_load_balancer_beside_two_of_its_task_is_never_routed_for_it(gateway, extra):
    """A board drop beside two or more load balancers of its task names none unless one is chosen in "answers on"
    (fleet_board.js fbStartBody); the API behind it never picks one — the board's own form (placements,
    load_balancer null or absent) is left unrouted, attached later from the server's details."""
    g = gateway(TWO_LBS)
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "placements": [{"group": "pair"}], **extra})
    assert status == 201, body
    (s,) = body["servers"]
    assert s["load_balancer"] is None and s["routed"] == NOT_ROUTED, s
    assert g.fleet()["servers"][s["server"]]["load_balancer"] == "none"
    assert s["server"] not in json.dumps(g.fleet()["load_balancers"])


def test_a_name_taken_takes_the_next_number(gateway):
    g = gateway(HEADS.replace("  node-1-classic:", "  flash-next:\n    load_balancer: none\n    control: ssh\n"
                              "    max_num_batched_tokens: 8192\n    boxes: [node-1, node-2]\n  node-1-classic:"),
                off=("pair", "flash-next"))
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status == 201 and body["server"] == "flash-next-2", body


@pytest.mark.parametrize("held_by", ["seen running", "boxes recorded, not observed yet"])
def test_a_held_group_is_refused_naming_the_holder(gateway, held_by):
    g = gateway(off=())
    if held_by == "seen running":
        g.hub.set_cluster({**g.hub.cluster_views["pair"], "state": "running"}, "pair")
    else:                                            # a Start recorded its boxes; its view is still `unknown`
        with g.run._lock:
            g.run.record_boxes("pair")
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status == 409 and body["error"]["type"] == "server_blocked", body
    assert "pair" in body["error"]["message"]
    assert body["error"]["kind"] == "box_busy" and body["error"]["box"] == "node-1", "the cause's kind and its box"
    assert "flash-next" not in g.fleet()["servers"], "nothing written"


def test_two_drops_at_once_one_is_taken_the_other_refused_naming_it(gateway):
    g = gateway()
    out = []

    def post():
        out.append(g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"}))
    threads = [threading.Thread(target=post) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(s for s, _ in out) == [201, 409], out
    taken = next(b for s, b in out if s == 201)["server"]
    refused = next(b for s, b in out if s == 409)
    assert taken in refused["error"]["message"], refused
    assert [n for n in g.fleet()["servers"] if n.startswith("flash-next")] == [taken]


def test_a_new_process_refuses_a_further_drop_naming_the_first(gateway):
    g = gateway()
    assert g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})[0] == 201
    g.proxy.stop()
    again = gateway(fresh=False)
    status, body = again.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status == 409 and "flash-next" in body["error"]["message"], body


def test_a_start_of_another_model_is_refused_by_its_offers(gateway):
    g = gateway()
    assert g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})[0] == 201
    status, body = g.call("POST", "/lb/servers/flash-next",
                          {"enabled": True, "restart": True, "model_choice": "qwen3.8-flash-next-sglang"})
    assert status in (400, 409) and "qwen3.8-flash-next-sglang" in body["error"]["message"], body
    assert g.desired("flash-next").model_choice == NATIVE


def test_a_drop_whose_image_cannot_be_sent_past_the_disk_threshold_is_refused_naming_the_box(gateway):
    g = gateway(stocked=("node-1",))
    stock(g.tmp_path, "node-2", {}, disk=96)
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status == 409 and body["error"]["type"] == "needs_provisioning", body
    assert "node-2" in body["error"]["message"] and "96%" in body["error"]["message"], body
    assert (body["error"]["kind"], body["error"]["box"]) == ("disk_full", "node-2")
    assert "flash-next" not in g.fleet()["servers"]


def test_a_drop_on_a_box_that_does_not_answer_is_refused_as_unreachable_naming_the_box(gateway):
    g = gateway(stocked=("node-1",))
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status == 503 and body["error"]["type"] == "box_unreachable", body
    assert (body["error"]["kind"], body["error"]["box"]) == ("unreachable", "node-2"), body


def test_a_drop_whose_head_states_no_store_is_refused_as_no_store_naming_the_box(gateway):
    g = gateway(HEADS.replace(f"    storage: {{models: /srv/models, images: {STORE}}}\n", "", 1), stocked=())
    stock(g.tmp_path, "node-1", {})
    stock(g.tmp_path, "node-2", {})
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status == 409 and (body["error"]["kind"], body["error"]["box"]) == ("no_store", "node-1"), body


def test_a_drop_on_an_unlit_target_is_refused_with_its_reason(gateway):
    g = gateway()
    (g.tmp_path / "x").mkdir()
    g.proxy.servers_api.pins_dir = pins(g.tmp_path / "x", "incomplete: BASE registry digest unknown")
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status == 409 and "not available to install yet" in body["error"]["message"], body
    assert body["error"]["type"] == "recipe_unplaceable" and body["error"]["kind"] == "image_pin"


def test_a_post_is_json_and_names_what_it_takes(gateway):
    g = gateway()
    assert g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"}, ctype="text/plain")[0] == 415
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE})
    assert status == 400 and "group" in body["error"]["message"], body
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair", "colour": "red"})
    assert status == 400 and "colour" in body["error"]["message"], body


# ── DELETE /lb/servers/<n>, keep ──────────────────────────────────────────────────────────────────────────────────────

def _dropped(gateway):
    g = gateway()
    assert g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})[0] == 201
    return g


def test_delete_is_a_pending_removal_that_keep_cancels(gateway):
    g = _dropped(gateway)
    status, body = g.call("DELETE", "/lb/servers/flash-next")
    assert status == 202 and body["removing_at"] == g.now[0] + 10, body
    g.tick(5)
    assert g.call("POST", "/lb/servers/flash-next/keep", {}) == (200, {"server": "flash-next", "removing_at": None})
    g.tick(10)
    assert g.desired("flash-next").mode == "cluster", "still up"
    assert "flash-next" in g.fleet()["servers"]


def test_with_no_keep_it_is_stopped_then_gone_from_the_fleet_file_and_its_state_archived(gateway):
    g = _dropped(gateway)
    assert g.call("DELETE", "/lb/servers/flash-next")[0] == 202
    g.tick(9)
    assert g.desired("flash-next").mode == "cluster", "not before the deadline"
    g.tick(1)
    assert g.desired("flash-next").mode != "cluster", "stopped at the deadline"
    assert "flash-next" in g.fleet()["servers"], "its entry stays until it is off"
    status, body = g.call("POST", "/lb/servers/flash-next/keep", {})
    assert status == 409 and "too late" in body["error"]["message"], body
    g.off("flash-next")
    g.tick(1)
    assert "flash-next" not in g.fleet()["servers"]
    assert "flash-next" not in str(g.fleet()["load_balancers"]["chat"]["loose"])
    assert "flash-next" not in g.hub.cluster_cfgs and "flash-next" not in g.run.loops.loops
    assert not (g.tmp_path / "servers" / "flash-next").exists()
    (archived,) = os.listdir(g.tmp_path / "removed")
    assert archived.startswith("flash-next.") and archived.endswith("Z")
    # A new server of that name starts clean.
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status == 201 and body["server"] == "flash-next", body


def test_delete_of_a_declared_server_removes_it_the_same_way_as_a_recipe_server(gateway):
    # pair2 keeps serving the same card type, so the catalog the gateway was assembled for is unchanged by the removal
    # (dropping the last server of a card type is a catalog change, taken at a restart: fleet_store's own refusal).
    g = gateway(TWO_PAIRS, off=("pair", "pair2"))
    g.hub.set_cluster({**g.hub.cluster_views["pair"], "state": "running"}, "pair")
    status, body = g.call("DELETE", "/lb/servers/pair")
    assert status == 202 and body["then"] == "remove" and body["removing_at"] == g.now[0] + 10, body
    g.tick(10)
    assert "pair" in g.fleet()["servers"], "its entry stays until it is off"
    g.off("pair")
    g.tick(1)
    assert "pair" not in g.fleet()["servers"] and "pair" not in g.hub.cluster_cfgs
    assert "pair" not in str(g.fleet()["load_balancers"]["chat"]["loose"])
    assert any(n.startswith("pair.") for n in os.listdir(g.tmp_path / "removed")), "its state archived"


# ── a Start disarms a pending removal (review r22: only the Remove flow deletes) ──────────────────────────────────────

def test_a_start_inside_the_undo_window_cancels_the_removal(gateway):
    g = _dropped(gateway)
    assert g.call("DELETE", "/lb/servers/flash-next")[0] == 202
    assert g.call("POST", "/lb/servers/flash-next", {"enabled": True, "model_choice": NATIVE})[0] == 202
    assert g.proxy.servers_api.pending("flash-next") is None, "the Start is the Keep"
    g.tick(10)
    assert g.desired("flash-next").mode == "cluster", "never turned back off by the earlier bin"
    assert "flash-next" in g.fleet()["servers"]


def test_a_start_after_the_deadline_disarms_it_so_a_later_stop_never_deletes(gateway):
    g = _dropped(gateway)
    assert g.call("DELETE", "/lb/servers/flash-next")[0] == 202
    g.tick(10)                                                   # stopped at the deadline; not off yet
    assert g.call("POST", "/lb/servers/flash-next", {"enabled": True, "model_choice": NATIVE})[0] == 202
    assert g.proxy.servers_api.pending("flash-next") is None
    g.hub.set_cluster({**g.hub.cluster_views["flash-next"], "state": "running"}, "flash-next")
    g.tick(3600)
    assert g.call("POST", "/lb/servers/flash-next", {"enabled": False})[0] == 202   # an ordinary Stop
    g.off("flash-next")
    g.tick(1)
    assert "flash-next" in g.fleet()["servers"], "an ordinary Stop never deletes"


def test_delete_of_a_brokers_server_is_refused_saying_so(gateway):
    g = gateway()
    status, body = g.call("DELETE", "/lb/servers/node-1-classic")
    assert status == 409 and "started by the broker" in body["error"]["message"], body


def test_keep_with_nothing_pending_is_refused(gateway):
    g = _dropped(gateway)
    status, body = g.call("POST", "/lb/servers/flash-next/keep", {})
    assert status == 409 and "no removal" in body["error"]["message"], body


def test_keep_and_retry_are_json_posts_too_so_a_cross_site_form_cannot_send_them(gateway):
    """A `text/plain` POST is one a cross-site page sends with no preflight: keep (the Undo of a bin) and retry (a
    restart) are refused 415 like every other write here, and nothing is done — the removal stays pending, the
    failed server stays failed at its generation. An empty JSON POST (the board's) still works."""
    g = _dropped(gateway)
    assert g.call("DELETE", "/lb/servers/flash-next")[0] == 202
    status, body = g.call("POST", "/lb/servers/flash-next/keep", {}, ctype="text/plain")
    assert status == 415 and body["error"]["type"] == "unsupported_media_type", body
    assert g.proxy.servers_api.pending("flash-next") is not None, "the removal is still pending"
    assert g.call("POST", "/lb/servers/flash-next/keep")[0] == 200, "the board's bodiless JSON POST"
    g.hub.set_cluster({**g.hub.cluster_views["flash-next"], "state": "failed"}, "flash-next")
    before = g.desired("flash-next").generation
    status, body = g.call("POST", "/lb/servers/flash-next/retry", {}, ctype=None)
    assert status == 415 and body["error"]["type"] == "unsupported_media_type", body
    assert g.desired("flash-next").generation == before, "not restarted"
    assert g.call("POST", "/lb/servers/flash-next/retry")[0] == 202
    status, body = g.call("POST", "/lb/servers/flash-next/keep", {"why": "x"})
    assert status == 400 and "takes no keys" in body["error"]["message"] and "why" in body["error"]["message"], body


# ── retry, label, move ────────────────────────────────────────────────────────────────────────────────────────────────

def test_retry_on_a_failed_server_asks_it_up_again(gateway):
    g = _dropped(gateway)
    before = g.desired("flash-next").generation
    status, body = g.call("POST", "/lb/servers/flash-next/retry", {})
    assert status == 409 and "failed" in body["error"]["message"], "only a failed server is retried"
    g.hub.set_cluster({**g.hub.cluster_views["flash-next"], "state": "failed"}, "flash-next")
    status, body = g.call("POST", "/lb/servers/flash-next/retry", {})
    assert status == 202, body
    d = g.desired("flash-next")
    assert d.mode == "cluster" and d.generation == before + 1


def test_a_label_is_saved_with_no_restart(gateway):
    g = _dropped(gateway)
    loop = g.run.loops.loops["flash-next"]
    status, body = g.call("POST", "/lb/servers/flash-next/label", {"label": "Flash for the team"})
    assert status == 200 and body == {"server": "flash-next", "label": "Flash for the team"}, body
    assert g.fleet()["servers"]["flash-next"]["label"] == "Flash for the team"
    assert g.run.loops.loops["flash-next"] is loop, "kept as it runs"


def test_the_deactivate_route_names_delete(gateway):
    g = gateway()
    status, body = g.call("POST", "/lb/servers/pair/deactivate", {})
    assert status == 410 and "DELETE /lb/servers/pair" in body["error"]["message"], body


#: HEADS with a second pair of the same boxes (node-3, node-4: their own group, their declared server `pair2`).
TWO_PAIRS = HEADS.replace("  gateway:\n    hostname: gateway-host", """  node-3:
    hostname: node-3-host
    label: node-3-gpu
    platform: linux/arm64
    ssh: operator@192.0.2.12
    interconnect: 198.51.100.3
    api_address: 192.0.2.12
    storage: {models: /srv/models, images: /srv/images}
    cards:
      - {index: 0, type: gb10, serves: true}
  node-4:
    hostname: node-4-host
    label: node-4-gpu
    platform: linux/arm64
    ssh: operator@192.0.2.13
    interconnect: 198.51.100.4
    storage: {models: /srv/models, images: /srv/images}
    cards:
      - {index: 0, type: gb10, serves: true}
  gateway:
    hostname: gateway-host""").replace("  gateway: {boxes: [gateway]}\n", """  gateway: {boxes: [gateway]}
  pair2:
    boxes: [node-3, node-4]
    link: roce
    iface: bond0
    roce: {hcas: [mlx_a, mlx_b], gid_index: 3}
    ram_usable_fraction: 0.98
    api_port: 8100
""").replace("  node-1-classic:", """  pair2:
    load_balancer: none
    control: ssh
    max_num_batched_tokens: 8192
    boxes: [node-3, node-4]
  node-1-classic:""")


def test_a_recipe_server_moved_to_another_lane_starts_there_with_its_settings_and_keep_undoes_it(gateway):
    g = gateway(TWO_PAIRS, stocked=("node-1", "node-2", "node-3", "node-4"), off=("pair", "pair2"))
    assert g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})[0] == 201
    g.run.switches["flash-next"].set(enabled=True, restart=True, max_num_seqs=4)   # what it runs at now
    status, body = g.call("POST", "/lb/servers/flash-next/move", {"group": "pair2"})
    assert status == 202, body
    assert body["moved_to"] == "flash-next-2" and body["boxes"] == ["node-3", "node-4"]
    assert body["removing_at"] == g.now[0] + 10
    assert g.desired("flash-next-2").mode == "cluster" and g.desired("flash-next-2").max_num_seqs == 4, \
        "started there with the same settings"
    assert g.call("POST", "/lb/servers/flash-next/keep", {})[0] == 200, "Undo"
    g.tick()
    assert g.desired("flash-next").mode == "cluster", "kept where it was"
    assert g.desired("flash-next-2").mode != "cluster", "the one started there is stopped at once"
    g.off("flash-next-2")
    g.tick()
    assert "flash-next-2" not in g.fleet()["servers"] and "flash-next" in g.fleet()["servers"]


def test_a_declared_server_is_never_moved(gateway):
    g = gateway(TWO_PAIRS, off=("pair", "pair2"))
    status, body = g.call("POST", "/lb/servers/pair/move", {"group": "pair2"})
    assert status == 409 and "written by hand" in body["error"]["message"], body


def test_the_removal_deadline_is_kept_by_the_cluster_tick(gateway):
    g = gateway()
    assert g.proxy.servers_api.tick in g.run.loops.followers


# ── the fleet file's recipe servers (fleet.py `_recipe`, `_parked`) ───────────────────────────────────────────────────

GLM = "glm-5.3-flash-nvfp4"


def _with_server(entry: str) -> str:
    return HEADS.replace("  node-1-classic:", entry + "  node-1-classic:")


def _parse(text):
    from vllm_lb.fleet import parse_fleet
    return parse_fleet(text, "fleet.yml")


def test_a_recipe_server_offers_its_model_and_runs_its_targets_prefill_budget():
    from vllm_lb import recipes
    fleet = _parse(_with_server(f"  glm:\n    load_balancer: none\n    control: ssh\n    boxes: [node-1, node-2]\n"
                                f"    recipe: {GLM}\n    target: 2x-gb10\n"))
    s = fleet.servers["glm"]
    assert (s.recipe, s.target, s.offers) == (GLM, "2x-gb10", (GLM,))
    want = recipes.library()[GLM].targets["2x-gb10"].settings["max_num_batched_tokens"]
    assert s.max_num_batched_tokens == want and s.takes_prefill_budget, "the target's budget: one home"
    native = _parse(_with_server(f"  fn:\n    load_balancer: none\n    control: ssh\n    boxes: [node-1, node-2]\n"
                                 f"    recipe: {NATIVE}\n    target: 2x-gb10\n")).servers["fn"]
    assert native.max_num_batched_tokens is None and not native.takes_prefill_budget, "its engine chooses its own"


@pytest.mark.parametrize("extra, said", [
    ("    max_num_batched_tokens: 8192\n", "would say it a second time"),
    ("    choices: [qwen3.8-flash-next-sglang]\n", "would say it a second time"),
])
def test_a_recipe_server_refuses_what_its_recipe_states(extra, said):
    with pytest.raises(ValueError) as exc:
        _parse(_with_server(f"  fn:\n    load_balancer: none\n    control: ssh\n    boxes: [node-1, node-2]\n"
                            f"    recipe: {NATIVE}\n    target: 2x-gb10\n" + extra))
    assert said in str(exc.value), exc.value


def test_a_recipe_server_names_a_recipe_and_a_target_of_its_boxes_shape():
    for entry, said in ((f"    recipe: {NATIVE}\n", "target is missing"),
                        ("    recipe: no-such\n    target: 2x-gb10\n", "no recipe 'no-such'"),
                        (f"    recipe: {NATIVE}\n    target: 1x-gb10\n", "has no target '1x-gb10'")):
        with pytest.raises(ValueError) as exc:
            _parse(_with_server("  fn:\n    load_balancer: none\n    control: ssh\n    boxes: [node-1, node-2]\n"
                                + entry))
        assert said in str(exc.value), exc.value


def test_label_is_display_only_and_there_is_no_parked_key():
    fleet = _parse(HEADS.replace("    max_num_batched_tokens: 8192\n",
                                 "    max_num_batched_tokens: 8192\n    label: The pair\n", 1))
    assert fleet.servers["pair"].label == "The pair" and not hasattr(fleet.servers["pair"], "parked")
    with pytest.raises(ValueError) as exc:
        _parse(HEADS.replace("    max_num_batched_tokens: 8192\n", "    max_num_batched_tokens: 8192\n    parked: true\n",
                             1))
    assert "parked" in str(exc.value)


def test_a_target_pinning_a_pool_below_the_panels_floor_still_starts_at_the_targets_settings(gateway):
    """glm's 2x-gb10 target pins a 5.4 GB pool, under the knob range the panel offers an operator: the first switch
    names no knob, and the switch's defaults are the target's — never refused, never moved into range."""
    from vllm_lb import recipes
    g = gateway()
    from vllm_lb.placement import image_of
    tag, item, _ = image_of(recipes.library()[GLM], recipes.library()[GLM].targets["2x-gb10"], pins(g.tmp_path))
    for b in ("node-1", "node-2"):
        stock(g.tmp_path, b, {tag: {"id": "sha256:" + "b" * 64, "bytes": 1}}, image=(tag, item))
    status, body = g.call("POST", "/lb/servers", {"recipe": GLM, "group": "pair"})
    assert status == 201, body
    d = g.desired(body["server"])
    assert d.model_choice == GLM and (d.max_num_seqs, d.max_model_len) == (8, 262144), d


# ── the board's choices (operator, 2026-12-03: the board design) ──────────────────────────────────────────────────────

def test_a_drop_naming_a_load_balancer_is_attached_there_beside_another_of_its_task(gateway):
    g = gateway(TWO_LBS)
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair", "load_balancer": "chat2"})
    assert status == 201 and body["load_balancer"] == "chat2" and body["routed"] == "→ chat2", body
    assert g.fleet()["servers"]["flash-next"]["load_balancer"] == "chat2"
    assert "flash-next" in g.fleet()["load_balancers"]["chat2"]["loose"]


def test_a_drop_naming_no_load_balancer_is_left_unrouted_beside_the_one_of_its_task(gateway):
    g = gateway()
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair", "load_balancer": None})
    assert status == 201 and body["load_balancer"] is None and body["routed"] == NOT_ROUTED, body
    assert g.fleet()["servers"]["flash-next"]["load_balancer"] == "none"
    assert "flash-next" not in json.dumps(g.fleet()["load_balancers"])


@pytest.mark.parametrize("lb, status, said", [
    ("nope", 404, "no load balancer 'nope'"),
    ("speech", 409, "speech routes transcription"),
    (7, 400, "load_balancer"),
])
def test_a_drop_naming_a_load_balancer_it_cannot_join_is_refused_and_nothing_written(gateway, lb, status, said):
    g = gateway(HEADS + "  speech: {port: none, task: transcription, default: true, names: [], loose: []}\n")
    got, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair", "load_balancer": lb})
    assert got == status and said in body["error"]["message"], body
    assert "flash-next" not in g.fleet()["servers"]


def test_a_plain_stop_of_a_recipe_server_keeps_its_entry_and_a_start_runs_it_again(gateway):
    g = _dropped(gateway)
    assert g.call("POST", "/lb/servers/flash-next", {"enabled": False})[0] == 202
    g.off("flash-next")
    g.tick(60)
    assert "flash-next" in g.fleet()["servers"], "a Stop is not a Remove: its entry stays"
    assert g.desired("flash-next").mode != "cluster"
    assert g.call("POST", "/lb/servers/flash-next", {"enabled": True, "model_choice": NATIVE})[0] == 202
    assert g.desired("flash-next").mode == "cluster"


def test_a_drop_on_a_box_box_setup_has_not_passed_is_refused_naming_it(gateway):
    from tests.test_placement import _Unset
    g = gateway()
    g.run.box_setup = _Unset("node-2")
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status == 409 and body["error"]["type"] == "server_blocked", body
    assert "node-2" in body["error"]["message"] and "has not been set up yet" in body["error"]["message"]
    assert "flash-next" not in g.fleet()["servers"]


def test_a_moved_server_keeps_its_load_balancer(gateway):
    g = gateway(TWO_PAIRS + "  chat2: {port: none, task: chat, default: false, names: [], loose: []}\n",
                stocked=("node-1", "node-2", "node-3", "node-4"), off=("pair", "pair2"))
    assert g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair", "load_balancer": "chat2"})[0] == 201
    status, body = g.call("POST", "/lb/servers/flash-next/move", {"group": "pair2"})
    assert status == 202 and body["load_balancer"] == "chat2", body


# ── "Start 2": several placements in one POST, all or nothing ─────────────────────────────────────────────────────────

def test_two_placements_in_one_post_start_both(gateway):
    g = gateway(TWO_PAIRS, stocked=("node-1", "node-2", "node-3", "node-4"), off=("pair", "pair2"))
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "placements": [{"group": "pair"},
                                                                                   {"group": "pair2"}]})
    assert status == 201, body
    assert [(s["server"], s["boxes"]) for s in body["servers"]] == [("flash-next", ["node-1", "node-2"]),
                                                                    ("flash-next-2", ["node-3", "node-4"])]
    assert all(s["load_balancer"] == "chat" for s in body["servers"])
    assert g.desired("flash-next").mode == "cluster" and g.desired("flash-next-2").mode == "cluster"


def test_one_refused_placement_starts_none_and_names_each_refusal(gateway):
    g = gateway(TWO_PAIRS, stocked=("node-1", "node-2", "node-3", "node-4"), off=("pair",))
    g.hub.set_cluster({**g.hub.cluster_views["pair2"], "state": "running"}, "pair2")    # pair2 holds node-3, node-4
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "placements": [
        {"group": "pair"}, {"group": "pair2"}, {"group": "nowhere"}]})
    assert status == 409, body
    refusals = body["error"]["refusals"]
    assert [r["placement"] for r in refusals] == [2, 3], refusals
    assert "pair2" in refusals[0]["message"] and "nowhere" in refusals[1]["message"]
    assert "placement 2" in body["error"]["message"] and "placement 3" in body["error"]["message"]
    assert refusals[0]["kind"] == "box_busy" and refusals[0]["cause_box"] == "node-3" and refusals[1]["kind"] is None
    assert (body["error"]["kind"], body["error"]["box"]) == ("box_busy", "node-3"), "the first refusal's cause"
    assert not {"flash-next", "flash-next-2"} & set(g.fleet()["servers"]), "none written"
    assert "flash-next" not in g.run.switches


def test_two_placements_on_the_same_boxes_are_refused_naming_the_first(gateway):
    g = gateway()
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "placements": [{"group": "pair"},
                                                                                   {"group": "pair"}]})
    assert status == 409, body
    (r,) = body["error"]["refusals"]
    assert r["placement"] == 2 and "placement 1" in r["message"] and "node-1" in r["message"], r
    assert "flash-next" not in g.fleet()["servers"]


def test_a_placements_post_takes_a_list_of_places(gateway):
    g = gateway()
    for bad in ({"recipe": NATIVE, "placements": []}, {"recipe": NATIVE, "placements": ["pair"]},
                {"recipe": NATIVE, "placements": [{"group": "pair", "colour": "red"}]},
                {"recipe": NATIVE, "group": "pair", "placements": [{"group": "pair"}]}):
        status, body = g.call("POST", "/lb/servers", bad)
        assert status == 400, (bad, body)


def test_more_placements_than_the_fleet_has_boxes_are_refused_before_any_box_is_asked(gateway, monkeypatch):
    """Security review (2026-12-04): each place costs an ssh look per box, so an unbounded `placements` list is that many
    sshes on one request. A list longer than the fleet's box count — more places than boxes to put them on — is refused
    400 naming the count and the cap, before any look; a list at the cap goes on to the look."""
    g = gateway()
    looked = []
    monkeypatch.setattr(g.proxy.servers_api, "look", lambda *a, **kw: looked.append(a) or "")
    boxes = len(g.run.cfg.fleet.boxes)
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "placements": [{"group": "pair"}] * (boxes + 1)})
    assert status == 400, body
    assert f"{boxes + 1} placements" in body["error"]["message"] and f"{boxes} boxes" in body["error"]["message"], body
    assert looked == [], "no box asked"
    g.call("POST", "/lb/servers", {"recipe": NATIVE, "placements": [{"group": "pair"}] * boxes})
    assert len(looked) == boxes, "at the cap it is looked at as ever"
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "placements": {"group": "pair"}})
    assert status == 400 and "list" in body["error"]["message"], body


# ── review r4789797493: one killing test per surviving mutant ─────────────────────────────────────────────────────────

def test_a_drop_whose_first_switch_is_refused_leaves_nothing_in_the_fleet_file(gateway, monkeypatch):
    g = gateway()
    before = g.fleet()
    real = g.proxy.servers_api._start_body
    monkeypatch.setattr(g.proxy.servers_api, "_start_body",
                        lambda *a: {**real(*a), "model_choice": "qwen3.8-flash-next-sglang"})   # a model it does not offer
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status in (400, 409) and "qwen3.8-flash-next-sglang" in body["error"]["message"], body
    assert g.fleet() == before, "nothing half-made stays"


def test_a_removal_past_its_deadline_waits_for_the_view_to_be_off_before_it_tries(gateway):
    g = _dropped(gateway)
    g.hub.set_cluster({**g.hub.cluster_views["flash-next"], "state": "running"}, "flash-next")
    assert g.call("DELETE", "/lb/servers/flash-next")[0] == 202
    g.tick(10)
    g.tick(5)
    p = g.proxy.servers_api.pending("flash-next")
    assert p["stopped"] is True and p["error"] == "", "no removal tried while it still runs"
    assert "flash-next" in g.fleet()["servers"]


def test_a_move_to_the_lane_it_is_on_is_refused(gateway):
    g = _dropped(gateway)
    status, body = g.call("POST", "/lb/servers/flash-next/move", {"group": "pair"})
    assert status == 409 and body["error"]["type"] == "server_not_moved", body


def test_a_name_whose_state_is_not_archived_yet_is_not_reused(gateway):
    g = gateway()
    (g.tmp_path / "servers" / "flash-next").mkdir(parents=True)          # a removal not archived yet
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})
    assert status == 201 and body["server"] == "flash-next-2", body


@pytest.mark.parametrize("server, text", [
    ("pair", HEADS.replace("    max_num_batched_tokens: 8192\n", "    max_num_batched_tokens: 8192\n    parked: true\n", 1)),
    ("node-1-classic", HEADS.replace("boxes: [node-1]}", "boxes: [node-1], parked: true}", 1)),
])
def test_a_parked_key_is_refused_naming_the_change_on_every_kind_of_server(server, text):
    assert "parked: true" in text
    with pytest.raises(ValueError) as exc:
        _parse(text)
    said = str(exc.value)
    assert f"servers.{server}.parked is retired (2026-12-03)" in said and "no parked state" in said, said
    assert "DELETE /lb/servers/<name>" in said, said


def test_stop_and_remove_say_their_own_reasons():
    from vllm_lb.servers_api import ServersApi

    class _P:
        run = None
    api = ServersApi(_P())
    assert api.can_stop("x") == "" and api.can_remove("x") == ""


def test_a_brokers_server_can_neither_be_stopped_nor_removed_each_said_in_its_words(gateway):
    g = gateway()
    api = g.proxy.servers_api
    assert "cannot stop it" in api.can_stop("node-1-classic") and "stop" in api.can_stop("node-1-classic")
    assert "cannot remove it" in api.can_remove("node-1-classic")
    assert api.can_stop("pair") == "" and api.can_remove("pair") == ""


def test_a_switch_refused_after_the_pricing_takes_back_what_the_post_started(gateway, monkeypatch):
    g = gateway(TWO_PAIRS, stocked=("node-1", "node-2", "node-3", "node-4"), off=("pair", "pair2"))
    real, calls = g.proxy.servers_api._start_body, []

    def second_refused(*a):
        calls.append(a)
        body = real(*a)
        return body if len(calls) == 1 else {**body, "model_choice": "qwen3.8-flash-next-sglang"}
    monkeypatch.setattr(g.proxy.servers_api, "_start_body", second_refused)
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "placements": [{"group": "pair"},
                                                                                   {"group": "pair2"}]})
    assert status in (400, 409) and body["error"]["taken_back"] == ["flash-next"], body
    assert "flash-next-2" not in g.fleet()["servers"]
    assert not g.run.wants_up("flash-next"), "stopped at once"
    assert g.proxy.servers_api.pending("flash-next")["taken_back"] is True
    g.off("flash-next")
    g.tick()
    assert "flash-next" not in g.fleet()["servers"], "gone once off"


# ── the load balancer's window (lb_window.py): a scale that cannot hold it is refused before anything is written ─────

DEEPSEEK = "deepseek-v4-flash-nvfp4"     # its 2x-gb10 target was run at 131,072 (recipe.yml targets.2x-gb10.settings)


def test_a_drop_whose_target_was_never_run_at_the_established_window_is_refused_409_writing_nothing(gateway):
    """chat's window for a model is what its live servers of that model report (lb_window.py): the pair, live serving
    that model at 262,144."""
    from vllm_lb import recipes
    from vllm_lb.placement import image_of
    g = gateway(HEADS)
    pair = next(b for b in g.hub.backends() if b.cluster == "pair")
    g.hub.update_backend(pair.url, live=True, served_models=(DEEPSEEK,), max_model_len=262144)
    tag, item, _ = image_of(recipes.library()[DEEPSEEK], recipes.library()[DEEPSEEK].targets["2x-gb10"], pins(g.tmp_path))
    for b in ("node-1", "node-2"):
        stock(g.tmp_path, b, {tag: {"id": "sha256:" + "b" * 64, "bytes": 1}}, image=(tag, item))
    before = g.fleet()
    status, body = g.call("POST", "/lb/servers", {"recipe": DEEPSEEK, "group": "pair"})
    assert status == 409, body
    err = body["error"]
    assert err["type"] == "context_window_unfit"
    assert (err["load_balancer"], err["context_length"], err["established_by"]) == ("chat", 262144, "pair")
    assert "cannot run load balancer chat's context window of 262,144 tokens" in err["message"]
    assert f"recipe {DEEPSEEK} was run at 131,072 on 2x-gb10" in err["message"] and "what fits there: 131,072" in err["message"]
    assert g.fleet() == before, "nothing written"
