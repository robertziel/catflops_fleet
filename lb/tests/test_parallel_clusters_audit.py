"""PARALLEL CLUSTERS — what the independent audit found (AUDIT-FINAL, 2026-10-17), each pinned here, most ported from
its probes (worklog/parallel-clusters.md, "Audit fixes"):

  P1-1  two Starts on shared boxes with no tick between them: the second is refused naming the holder — a cluster
        HOLDS its boxes while its stored wish wants it up, not only once its view says so; check and write are one step;
  P1-2  holders come from EVERY declared cluster's persisted wish (an LB restart forgets nothing it started);
  P1-3  ONE DEFAULT CLUSTER: with several declared, exactly one says `default: true`; a request with no model or a
        loose name goes to the default alone, under its served name — never moved to another cluster;
  P2    a ROCm node renders its runtime; the perf log never mixes two heads; no "cluster" default name; a declared
        cluster that cannot launch is declared, not run — refused for itself alone, never at boot.
"""
from __future__ import annotations

from tests.error_word import code_of, said

import json
import os
from dataclasses import replace

import pytest

from tests.fleet_files import PAIR, PARALLEL, write
from tests.test_parallel_clusters import AMD_NODE, LOCAL_ALT, SHARED, _two_on_one_box, _posts, api, two_live  # noqa: F401 (fixtures)
from vllm_lb.config import Config
from vllm_lb.fleet import parse_fleet
from vllm_lb.state import CLUSTER, VLLM, Backend, Snapshot
from tests.wiring import WIRING


def _cfg(tmp_path, text=SHARED, **over) -> Config:
    return replace(Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, text), "LB_SERVER_STATE": str(tmp_path / "c.json")}),
                   listen_host="127.0.0.1", listen_port=0, **over)


# ── P1-1: one atomic answer to "may this cluster start" ────────────────────────────────────────────────────────────

def test_two_starts_on_shared_boxes_with_no_tick_between_the_second_is_refused_naming_the_holder(tmp_path, api):
    cfg = _cfg(tmp_path, LOCAL_ALT)
    hub, call = api(cfg)
    _two_on_one_box(cfg, hub, call)
    s1, b1 = call("POST", "/lb/servers/gui", {"enabled": True})
    assert s1 in (200, 202), b1
    s2, b2 = call("POST", "/lb/servers/gui-alt", {"enabled": True})
    assert s2 == 409 and b2["error"]["type"] == "server_blocked" and "gui" in b2["error"]["message"], b2


# ── P1-2: every declared cluster's persisted wish ──────────────────────────────────────────────────────────────────

def _run(cfg):
    from vllm_lb.cluster_run import ClusterRun
    from vllm_lb.hub import Hub
    hub = Hub(cfg)
    run = ClusterRun(cfg, hub, None)
    run.start(None)
    return hub, run


def test_a_clusters_stored_start_still_holds_its_boxes_after_a_restart(tmp_path):
    """alt was Started before; the LB restarted: its stored wish holds its boxes from the first tick."""
    from vllm_lb.cluster_defaults import desired_store
    cfg = _cfg(tmp_path)
    alt = cfg.for_cluster("alt")
    os.makedirs(os.path.dirname(alt.cluster_state_path), exist_ok=True)
    desired_store(alt).set(enabled=True)
    hub, run = _run(cfg)
    hub.set_cluster({**hub.cluster_views["pair"], "state": "off", "desired": {"mode": "classic"}}, "pair")
    assert "alt" in hub.cluster_cfgs
    assert [(b["box"], b["server"]) for b in run.blockers("pair")] == [("node-1", "alt"), ("node-2", "alt")]
    assert hub.snapshot().cluster_wanted() is True, "the classic planner stands aside for alt's engine too"
    alt_row = {d["name"]: d for d in run.declared()}["alt"]
    assert alt_row["holding"] is True and alt_row["active"] is True




def test_a_local_nodes_stored_up_intent_holds_its_box_whatever_its_view_says(tmp_path):
    from vllm_lb import node_control as nc
    cfg = _cfg(tmp_path, LOCAL_ALT)
    nc.IntentStore(cfg.for_cluster("gui").cluster_state_path).write(nc.UP, {}, now=1.0)
    hub, run = _run(cfg)
    hub.set_cluster({**hub.cluster_views["gui"], "state": "off"}, "gui")
    assert [(b["box"], b["server"]) for b in run.blockers("gui-alt")] == [("solo", "gui")]
    nc.IntentStore(cfg.for_cluster("gui").cluster_state_path).write(nc.DOWN, {}, now=2.0)
    assert run.blockers("gui-alt") == []


# ── P1-3: one default cluster ──────────────────────────────────────────────────────────────────────────────────────

def test_the_servers_a_default_load_balancer_lists_are_the_ones_an_unnamed_request_reaches():
    """Which of several servers takes a request naming no model was each cluster's `default: true`; it is its load
    balancer's `loose` order now — and two default load balancers of one task are still refused, naming both."""
    f = parse_fleet(PARALLEL, "fleet.yml")
    assert [c.name for c in f.servers.values() if c.default] == ["pair"]
    both = parse_fleet(PARALLEL.replace("loose: [[pair, node-1-classic, node-2-classic]]", "loose: [gui, pair]"),
                       "fleet.yml")
    assert [c.name for c in both.servers.values() if c.default] == ["pair", "gui"]
    none = parse_fleet(PARALLEL.replace("default: true", "default: false"), "fleet.yml")
    assert [c.name for c in none.servers.values() if c.default] == []
    with pytest.raises(ValueError, match="chat, other all say default: true"):
        parse_fleet(PARALLEL + "  other: {port: none, task: chat, default: true, names: [], loose: []}\n", "fleet.yml")


def test_one_cluster_needs_no_flag_and_is_the_default(tmp_path):
    from tests.fleet_files import PAIR
    assert parse_fleet(PAIR, "fleet.yml").servers["pair"].default is True
    assert Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PAIR)}).default_clusters_for("chat") == ("pair",)
    assert Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PARALLEL, "p.yml")}).default_clusters_for("chat") == ("pair",)


def test_no_model_or_a_loose_name_goes_to_the_default_cluster_alone(two_live):
    """Ported from the audit's probe: the default (pair, serving A) is off, gui (serving B) is up — a request that
    does not name B never reaches gui: it is refused 503 naming what is live, never rewritten onto B."""
    import http.client
    proxy, hub, a, b, post = two_live
    hub.update_backend(a.url, live=False)
    hub.set_cluster({**hub.cluster_views["pair"], "held": False, "state": "off", "desired": {"mode": "classic"}}, "pair")
    status, body = post("a-name-nothing-knows")
    assert status == 503 and "B" in body["error"]["message"] and "gui" in body["error"]["message"], body
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=20)
    conn.request("POST", "/v1/messages", body=json.dumps({"max_tokens": 1}).encode(),
                 headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    assert r.status == 503, r.read()
    assert _posts(b) == [], "a request not naming B reached the B cluster"
    assert post("B")[0] == 200 and [p["model"] for p in _posts(b)] == ["B"], "an exact name still goes to its own"


def test_with_the_default_up_a_loose_name_is_served_by_it_under_its_served_name(two_live):
    _, _, a, b, post = two_live
    assert post("a-name-nothing-knows")[0] == 200
    assert [p["model"] for p in _posts(a)] == ["A"] and _posts(b) == []


def test_status_and_declared_say_which_cluster_is_the_default(tmp_path, api):
    _, call = api(_cfg(tmp_path, PARALLEL))
    _, body = call("GET", "/lb/status")
    assert body["servers"]["pair"]["default"] is True and body["servers"]["gui"]["default"] is False
    assert {d["name"]: d["default"] for d in body["declared"]} == {"pair": True, "gui": False}


# ── P2 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_rocm_node_renders_its_runtime_from_its_cards_type():
    """The data → env path for rocm (the audit's mutation hard-coding nvidia survived): the measured AMD node
    (tests/test_gui_node.py's fleet, the shipped type's measured figures) renders EDGE_NODE_GPU_RUNTIME=rocm."""
    from tests.test_gui_node import GUI
    from vllm_lb.fleet import node_env
    lines = node_env(parse_fleet(GUI, "fleet.yml"), "gui")
    assert "EDGE_NODE_GPU_RUNTIME=rocm" in lines, lines


def test_a_declared_cluster_that_cannot_launch_blocks_nothing_but_itself(tmp_path, api):
    """The AMD node: declared, not run. The LB boots its other clusters; gui's Start is refused naming the missing
    bound (the box states no ram_gib, its RAM), and the refusal says why."""
    text = AMD_NODE
    f = parse_fleet(text, "fleet.yml")
    assert "ram_gib" in f.servers["gui"].unlaunchable and f.servers["pair"].unlaunchable == ""
    hub, call = api(_cfg(tmp_path, text))
    assert list(hub.cluster_cfgs) == ["pair"], "the boot succeeds without it"
    status, body = call("POST", "/lb/servers/gui", {"enabled": True})
    assert status == 409 and code_of(body) == "server_inactive" and "ram_gib" in body["error"]["message"], body
    gui = {d["name"]: d for d in call("GET", "/lb/status")[1]["declared"]}["gui"]
    assert gui["active"] is False and "ram_gib" in gui["unlaunchable"]


def test_the_perf_log_is_shown_every_head_with_its_own_view(tmp_path):
    """Each server's head is fed with ITS view (the recorder keeps them apart by name — test_per_server_figures);
    with one cluster, its head with its own view, as before."""
    from vllm_lb.control import Controller
    from vllm_lb.hub import Hub
    from vllm_lb.state import CLUSTER

    class Rec:
        def __init__(self):
            self.seen = []

        def observe(self, **kw):
            self.seen.append(kw["cluster"].get("name"))

    for text, want in ((PARALLEL, ["pair", "gui"]), (PAIR, ["pair"])):
        hub = Hub(_cfg(tmp_path, text))
        rec = Rec()
        ctl = Controller.__new__(Controller)
        ctl.hub, ctl.recorder = hub, rec
        for b in hub.backends():
            if b.kind == CLUSTER:
                ctl._record(b.url, {"live": True, "scrape": {}}, 1.0)
        assert sorted(rec.seen) == sorted(want), (text[:0], rec.seen)


def test_a_cluster_config_names_its_cluster_or_is_refused():
    from vllm_lb.cluster import parse_hosts
    hosts = parse_hosts("a-gpu=a=operator@192.0.2.10=198.51.100.1,b-gpu=b=operator@192.0.2.11=198.51.100.2")
    with pytest.raises(ValueError, match="cluster_name"):
        Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="", cluster_hosts=hosts, cluster_url="http://192.0.2.10:8100")
    assert Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="", cluster_name="pair", cluster_hosts=hosts, cluster_url="http://192.0.2.10:8100").clusters[0].name == "pair"


# ── AUDIT-FINAL-2 (re-audit, APPROVED with three P2s) ──────────────────────────────────────────────────────────────

def test_an_unreadable_switch_of_a_cluster_outside_the_run_holds_its_boxes(tmp_path):
    """N1: `DesiredStore` reads a corrupt switch as its default (`classic`) and says so in `last_error`; the run must not
    call the boxes free on a file nobody could read."""
    cfg = _cfg(tmp_path)
    alt = cfg.for_cluster("alt")
    os.makedirs(os.path.dirname(alt.cluster_state_path), exist_ok=True)
    with open(alt.cluster_state_path, "w") as fh:
        fh.write("{not json")
    hub, run = _run(cfg)
    hub.set_cluster({**hub.cluster_views["pair"], "state": "off", "desired": {"mode": "classic"}}, "pair")
    assert run.wants_up("alt") is True
    assert [(b["box"], b["server"]) for b in run.blockers("pair")] == [("node-1", "alt"), ("node-2", "alt")]


def test_two_starts_racing_on_shared_boxes_give_exactly_one_start(tmp_path, api):
    """N2: the check and the write are ONE step under the run's lock — two threads released together by a barrier, 15
    times over: always one 2xx and one 409 `server_blocked` (red with the lock taken out: worklog)."""
    import threading
    for i in range(15):
        (tmp_path / str(i)).mkdir()
        cfg = _cfg(tmp_path / str(i), LOCAL_ALT)
        hub, call = api(cfg)
        _two_on_one_box(cfg, hub, call)
        gate, out = threading.Barrier(2), {}

        def start(name):
            gate.wait()
            out[name] = call("POST", f"/lb/servers/{name}", {"enabled": True})
        threads = [threading.Thread(target=start, args=(n,)) for n in ("gui", "gui-alt")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        codes = sorted(status for status, _ in out.values())
        assert len(codes) == 2 and codes[0] in (200, 202) and codes[1] == 409, (i, out)
        assert [b for s, b in out.values() if s == 409][0]["error"]["type"] == "server_blocked"


def test_the_503_for_an_unnamed_turn_names_the_default_clusters_state_and_what_is_live(two_live):
    """N3: never "no backend is live" while one is: the refusal says the default cluster's state and what IS live."""
    proxy, hub, a, b, post = two_live
    hub.update_backend(a.url, live=False)
    hub.set_cluster({**hub.cluster_views["pair"], "held": False, "state": "off", "detail": "stopped",
                     "desired": {"mode": "classic"}}, "pair")
    status, body = post("a-name-nothing-knows")
    message = body["error"]["message"]
    assert status == 503 and "no vLLM or ollama backend is live" not in message, message
    assert "load balancer chat" in message and "pair is off (stopped)" in message, message
    assert "live on chat by name only: B (server gui)" in message and "elsewhere" not in message, message


def test_the_503_and_the_status_agree_on_every_server_a_loose_request_goes_to(two_live):
    """Two servers in the default load balancer's `loose` order: BOTH are where a request naming no model goes —
    `/lb/status` says `default` of both, and the 503 names each one's state, never one of them as "live elsewhere"."""
    import http.client
    proxy, hub, a, b, post = two_live

    def call(method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
        conn.request(method, path, body=None if body is None else json.dumps(body),
                     headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"{}")
    assert call("POST", "/lb/load-balancers/chat", {"loose": ["pair", "gui"]})[0] == 200
    _, status = call("GET", "/lb/status")
    assert {n: c["default"] for n, c in status["servers"].items()} == {"pair": True, "gui": True}
    for head, name in ((a, "pair"), (b, "gui")):
        hub.update_backend(head.url, live=False)
        hub.set_cluster({**hub.cluster_views[name], "held": False, "state": "off", "detail": "stopped",
                         "desired": {"mode": "classic"}}, name)
    hub.update_backend(b.url, live=True, served_models=("B",), max_model_len=131072)            # gui answering, not held: live, not ready
    code, body = post("a-name-nothing-knows")
    message = body["error"]["message"]
    assert code == 503 and "pair is off (stopped)" in message and "gui is off (stopped)" in message, message
    assert "live elsewhere" not in message, message


# ── the default cluster owns what it can launch (2026-10-17) ──────────────────────────────────────────────────────
# A client names `Qwen/Qwen3.8-Flash-Next-SGLang` — a profile of the pair's own catalog — while the pair serves the 27B.
# The pair answering it under the 27B is a substitution nobody chose (the client asked for Flash-Next and would read
# the 27B's answer as Flash-Next's): a NAMED model a server can run and none runs is refused naming who can start it,
# on every fleet. Only a request naming no model, or a name no server knows, goes loose.

def test_one_cluster_refuses_a_catalog_profile_it_is_not_serving_right_now(tmp_path):
    from tests.fleet_files import PAIR
    from tests.routing import eligible
    cfg = Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PAIR), "LB_SERVER_STATE": str(tmp_path / "c.json")})
    pair = Backend(kind=CLUSTER, url=cfg.cluster_url, live=True, served_models=("Qwen/Qwen3.8-27B-SGLang",),
                   depth_known=True, cluster="pair", max_model_len=131072)
    snap = Snapshot(now=100.0, backends=[pair], leases=[], last_request_at=None, last_pressure_at=None, db_ok=True,
                    extra={"clusters": {"pair": {"configured": True, "held": True, "max_depth": 8}}})
    verdict = eligible(snap, cfg, model="Qwen/Qwen3.8-Flash-Next-SGLang")
    assert verdict.backends == [] and "pair can run it; start it" in verdict.why, verdict
    assert [b.url for b in eligible(snap, cfg, model=None).backends] == [cfg.cluster_url], "no model named: loose"


def test_a_profile_the_default_can_launch_and_does_not_run_is_refused_and_reaches_neither_cluster(two_live):
    _, _, a, b, post = two_live
    status, body = post("qwen3.8-27b-sglang-dflash2")          # a row the pair can launch and gui does not declare
    assert status == 503 and _posts(a) == [] and _posts(b) == [], (status, body)
    assert body["error"]["details"]["error_code"] == "model_not_served" and "pair can run it; start it" in body["error"]["message"], body


def test_a_model_only_another_cluster_runs_is_refused_while_it_is_not_served(tmp_path):
    """The guard R2 was for: the node's own model, unserved, is a 503 — never rewritten onto the default pair."""
    from tests.routing import eligible

    class PairLaunchesNothing:          # a catalog whose cluster profiles exclude the node's row
        specs = ()

        def for_mode(self, mode):
            return ()

        def get(self, spec_id):
            return None

        def names(self):
            return frozenset()

        def names_of(self, mode):
            return ()
    cfg = Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PARALLEL), "LB_SERVER_STATE": str(tmp_path / "c.json")})
    pair = Backend(kind=CLUSTER, url="http://pair:8100", live=True, served_models=("A",), depth_known=True,
                   cluster="pair", max_model_len=131072)
    held = {"configured": True, "held": True, "max_depth": 8}
    snap = Snapshot(now=100.0, backends=[pair], leases=[], last_request_at=None, last_pressure_at=None, db_ok=True,
                    extra={"clusters": {"pair": held, "node": {**held, "held": False}}})
    verdict = eligible(snap, cfg, model="qwen3.8-27b-nvidia-nvfp4", catalog=PairLaunchesNothing())
    assert verdict.backends == [] and "qwen3.8-27b-nvidia-nvfp4" in verdict.why, verdict


def test_the_503_never_offers_a_detached_servers_model(two_live):
    """gui detached and live, the pair off: a request naming no model is told gui is DETACHED — it takes no request,
    so its model is never "live elsewhere … name that model to use it" (naming it is refused too)."""
    import http.client
    proxy, hub, a, b, post = two_live

    def call(method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
        conn.request(method, path, body=None if body is None else json.dumps(body),
                     headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"{}")
    assert call("POST", "/lb/servers/gui/detach", {})[0] == 200
    hub.update_backend(a.url, live=False)
    hub.set_cluster({**hub.cluster_views["pair"], "held": False, "state": "off", "detail": "stopped",
                     "desired": {"mode": "classic"}}, "pair")
    code, body = post("a-name-nothing-knows")
    message = body["error"]["message"]
    assert code == 503 and "pair is off (stopped)" in message, message
    assert "live elsewhere" not in message and "name that model" not in message, message
    assert "detached (attached to no load balancer, takes no request): B (server gui)" in message, message


def test_a_member_granted_a_ref_reaches_the_server_running_it_as_an_admin_does(two_live):
    """A member's grant names a catalog ref and a live server runs exactly that ref: the turn goes there, as the
    admin's does — the member check asks the ONE name resolution routing asks, never the bare served-names list."""
    import http.client
    proxy, _, a, b, _ = two_live
    ref = "qwen3.8-27b-nvidia-nvfp4"                                       # the one model gui declares: what it runs

    def turn(model, headers):
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=20)
        conn.request("POST", "/v1/messages", body=json.dumps({"model": model, "max_tokens": 1}).encode(),
                     headers={"Content-Type": "application/json", **headers})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"{}")
    assert turn(ref, {})[0] == 200 and [p["model"] for p in _posts(b)] == ["B"]
    member = {"X-Vllm-Role": "member", "X-Vllm-Models": ref}
    status, body = turn(ref, member)
    assert status == 200 and [p["model"] for p in _posts(b)] == ["B", "B"] and _posts(a) == [], (status, body)
    status, body = turn(f"{ref}@uncensored", {"X-Vllm-Role": "member", "X-Vllm-Models": f"{ref}@uncensored"})
    assert status == 503 and code_of(body) == "model_not_loaded", (status, body)


def test_a_grant_names_a_model_by_ref_or_served_name_and_covers_exactly_what_routing_resolves_it_to(two_live):
    """One name resolution for a grant too: a member granted the ref a server runs sees that server's model in
    /v1/models and may ask for it by its served name (and the other way round); a grant of the TWIN's ref covers
    neither — never base ↔ twin."""
    import http.client
    proxy, _, a, b, _ = two_live
    ref = "qwen3.8-27b-nvidia-nvfp4"                                       # the one model gui declares: what it runs

    def call(method, path, grant, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=20)
        conn.request(method, path, body=None if body is None else json.dumps(body).encode(),
                     headers={"Content-Type": "application/json", "X-Vllm-Role": "member", "X-Vllm-Models": grant})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"{}")
    turn = lambda model: {"model": model, "max_tokens": 1}                  # noqa: E731
    assert [d["id"] for d in call("GET", "/v1/models", ref)[1]["data"]] == ["B"]
    assert call("POST", "/v1/messages", ref, turn("B"))[0] == 200, "granted the ref, asked by the served name"
    assert call("POST", "/v1/messages", "B", turn(ref))[0] == 200, "granted the served name, asked by the ref"
    assert [p["model"] for p in _posts(b)] == ["B", "B"] and _posts(a) == []
    twin = f"{ref}@uncensored"
    assert call("GET", "/v1/models", twin)[1]["data"] == []
    for asked in ("B", ref, "A"):
        status, body = call("POST", "/v1/messages", twin, turn(asked))
        assert status == 403 and code_of(body) == "model_not_granted", (asked, status, body)
    assert [p["model"] for p in _posts(b)] == ["B", "B"] and _posts(a) == []


def test_a_classic_rows_name_is_the_classic_servers_never_the_pairs(two_live):
    """`qwen3.8:latest` is the catalog's classic row: with no classic server live it is refused naming the classic
    servers that can run it — never answered by the pair under what it runs (it was, as a "loose name")."""
    _, _, a, b, post = two_live
    status, body = post("qwen3.8:latest")
    message = body["error"]["message"]
    assert status == 503 and body["error"]["details"]["error_code"] == "model_not_served" and _posts(a) == [] and _posts(b) == [], body
    assert "node-1-classic serves it once it is up" in message, message


def test_a_grant_of_one_variant_does_not_cover_a_served_name_both_variants_share_while_nothing_runs(two_live):
    """Nothing runs the row: a member granted its base ref who asks by the served name the twin shares is refused
    403 naming the grant; granted both variants (or the served name itself) the model is theirs — and not loaded."""
    import http.client
    from vllm_lb.catalog import CLUSTER_MODE
    from vllm_lb.fleet import variant_refs
    proxy, _, a, b, _ = two_live
    row = next(s for s in proxy.catalog.for_mode(CLUSTER_MODE) if variant_refs(s))

    def turn(model, grant):
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=20)
        conn.request("POST", "/v1/messages", body=json.dumps({"model": model, "max_tokens": 1}).encode(),
                     headers={"Content-Type": "application/json", "X-Vllm-Role": "member", "X-Vllm-Models": grant})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"{}")["error"]
    status, error = turn(row.served_name, row.id)
    assert status == 403 and error["details"]["error_code"] == "model_not_granted", error
    assert f"your grant ({row.id}) covers only {row.id}" in error["message"], error
    for asked, grant in ((row.served_name, f"{row.id},{row.id}@uncensored"), (row.id, row.served_name),
                         (f"{row.id}@uncensored", row.served_name)):
        status, error = turn(asked, grant)
        assert status == 503 and error["details"]["error_code"] == "model_not_loaded", (asked, grant, error)
    assert _posts(a) == [] and _posts(b) == []


# ── a classic row is one model under two names; the catalog knows every library row ──────────────────

def _classic_live(tmp_path, **env):
    """PARALLEL with its first classic server live, listing the classic row's tag."""
    cfg = replace(Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PARALLEL),
                                   "LB_SERVER_STATE": str(tmp_path / "c.json"), **env}), broker_enabled=False)
    box = cfg.vllm_boxes[0]
    classic = Backend(kind=VLLM, url=box.url, live=True, served_models=("qwen3.8:latest",), depth_known=True,
                      host_label=box.host_label, max_model_len=131072)
    snap = Snapshot(now=100.0, backends=[classic], leases=[], last_request_at=None, last_pressure_at=None, db_ok=True,
                    extra={"clusters": {}})
    return cfg, box, classic, snap


def test_a_live_classic_server_answers_its_rows_catalog_id_as_it_answers_its_tag(tmp_path):
    """The classic row's id and its tag are one model: a classic server listing the tag is the id's too — never
    "can run it" about a server that is running it."""
    from vllm_lb.catalog import CLASSIC, ModelCatalog
    from vllm_lb.router import choose, route
    cfg, box, classic, snap = _classic_live(tmp_path)
    catalog = ModelCatalog.load()
    row = catalog.default(CLASSIC)
    assert row.served_name == "qwen3.8:latest"
    for name in (row.served_name, row.id):
        found = route(snap, cfg, model=name, protocol="openai_chat", catalog=catalog)
        assert (found.error, found.servers) == ("", (box.name,)), (name, found)
        assert choose(snap, cfg, model=name, protocol="openai_chat", catalog=catalog).url == box.url


def test_a_library_rows_names_are_known_whatever_checkpoints_the_fleet_stages(tmp_path):
    """A fleet that stages NO checkpoint for a row (a classic server needs none; a row of another deployment) still
    knows its names: named and unserved it is refused — never walked loose onto the default's server."""
    import yaml
    from vllm_lb.catalog import ModelCatalog
    from vllm_lb.fleet import catalog_deployment
    from vllm_lb.hardware import types
    from vllm_lb.router import route
    from tests.fleet_files import REFERENCE_CHECKPOINTS
    fleet = yaml.safe_load(PARALLEL + "\n" + REFERENCE_CHECKPOINTS)
    gone = ("qwen3.8-27b-nvfp4", "mai-ui-2b")
    assert all(row in fleet["checkpoints"] for row in gone), "the fixture stages them; this fleet will not"
    for row in gone:
        del fleet["checkpoints"][row]
    text = yaml.safe_dump(fleet, sort_keys=False)
    cfg = replace(Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, text),
                                   "LB_SERVER_STATE": str(tmp_path / "c.json")}), broker_enabled=False)
    catalog = ModelCatalog.load(deployment=catalog_deployment(yaml.safe_load(text), "fleet.yml", types()))
    assert all((catalog.get(row) is None or catalog.get(row).in_store) and catalog.unstaged(row) for row in gone)
    pair = Backend(kind=CLUSTER, url=cfg.cluster_url, live=True, served_models=("A",), depth_known=True, cluster="pair", max_model_len=131072)
    snap = Snapshot(now=100.0, backends=[pair], leases=[], last_request_at=None, last_pressure_at=None, db_ok=True,
                    extra={"clusters": {"pair": {"configured": True, "held": True, "max_depth": 8}}})
    for name, who in (("qwen3.8:latest", "node-1-classic"), ("qwen3.8-27b-nvfp4", "node-1-classic"),
                      ("mai-ui-2b", "no server of this fleet can run it"), ("Tongyi-MAI/MAI-UI-2B", "no server of this fleet")):
        found = route(snap, cfg, model=name, protocol="openai_chat", catalog=catalog)
        assert (found.error, found.servers) == ("model_not_served", ()), (name, found)
        assert who in found.message, (name, found.message)
    assert "pair" in route(snap, cfg, model="a-name-nothing-knows", protocol="openai_chat", catalog=catalog).servers


def test_the_refusal_never_tells_a_classic_server_to_be_started_from_a_switch_it_does_not_have(two_live):
    """A classic server has no switch (409 server_has_no_switch): its line says what brings it up, never "start it"."""
    _, _, a, b, post = two_live
    _, body = post("qwen3.8:latest")
    said = body["error"]["message"]
    assert "node-1-classic serves it once it is up (a classic server: no switch on this gateway" in said, said
    assert "node-1-classic can run it; start it" not in said, said


def test_a_classic_rows_name_still_counts_as_starved_demand_before_its_503(two_live):
    """Every classic server down and never listed, the request names the classic tag (or id): refused 503 — AFTER
    it was counted as starved demand, which is what makes the scaler ask the broker for a lease (the nudge)."""
    proxy, hub, a, b, post = two_live
    assert hub.snapshot().extra.get("starved_recent", 0) == 0
    for n, name in enumerate(("qwen3.8:latest", "qwen3.8-27b-nvfp4"), start=1):
        status, body = post(name)
        assert status == 503 and body["error"]["details"]["error_code"] == "model_not_served", body
        assert hub.snapshot().extra.get("starved_recent", 0) == n, "the refusal was counted as demand first"


def test_a_live_classic_server_with_no_lease_is_what_the_claim_wait_waits_for_by_tag_and_by_id(tmp_path):
    """The claim wait holds a turn while "a claim is all that is missing" — the router's counterfactual
    (`require_lease=False`) finds a server. For a classic row's tag AND id that is the live, unleased classic server."""
    from vllm_lb.catalog import ModelCatalog
    from vllm_lb.router import choose
    cfg, box, classic, snap = _classic_live(tmp_path)
    cfg = replace(cfg, broker_enabled=True)
    catalog = ModelCatalog.load()
    for name in ("qwen3.8:latest", "qwen3.8-27b-nvfp4"):
        assert choose(snap, cfg, model=name, protocol="openai_chat", catalog=catalog) is None, "no lease, no traffic"
        waited = choose(snap, cfg, require_lease=False, model=name, protocol="openai_chat", catalog=catalog)
        assert waited is not None and waited.url == box.url, name


def _member_views(proxy, grant: str) -> tuple[dict, dict]:
    """(what GET /lb/status answers, the status the stream pushes first) for a member granted `grant`."""
    import http.client
    from tests.test_status_stream import Stream
    headers = {"X-Vllm-Role": "member", "X-Vllm-Models": grant}
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
    conn.request("GET", "/lb/status", headers=headers)
    polled = json.loads(conn.getresponse().read())
    stream = Stream(proxy.port, headers)
    try:
        name, pushed = stream.next()
    finally:
        stream.close()
    assert name == "status"
    return polled, pushed


def test_a_members_status_and_stream_show_the_server_their_grant_covers(two_live):
    """The pair runs row X under X's served name; a member granted X BY ITS REF sees the pair and X's model row —
    named by its served name, which their grant covers only through the running server (roles.coverage, the answer
    their turns get) — in /lb/status AND in the status stream; one granted the served name sees the same; a member
    granted another model sees neither. (Red with the coverage left out of either call site: the ref's row goes.)"""
    from vllm_lb.catalog import CLUSTER_MODE
    from vllm_lb.fleet import variant_refs
    proxy, hub, a, b, _ = two_live
    x = next(s for s in proxy.catalog.for_mode(CLUSTER_MODE) if not variant_refs(s))
    hub.update_backend(a.url, live=True, served_models=(x.served_name,), max_model_len=131072, depth_known=True)
    hub.set_cluster({**hub.cluster_views["pair"], "loaded_model": {"spec": x.id},
                     "effective": {"model_choice": x.id, "uncensored": False}}, "pair")
    for grant in (x.id, x.served_name):
        for doc in _member_views(proxy, grant):
            assert list(doc["servers"]) == ["pair"], (grant, doc["servers"].keys())
            assert [m["served_name"] for m in doc["models"]["cluster"]] == [x.served_name], grant
            assert [bk["server"] for bk in doc["backends"]] == ["pair"], grant
    for doc in _member_views(proxy, "some/other-model"):
        assert doc["servers"] == {} and doc["backends"] == [] and doc["models"]["cluster"] == []


def test_a_members_status_and_stream_cover_a_shared_served_name_only_with_every_variant_granted(two_live):
    """NOTHING RUNS row Y, whose served name its twin shares. A member granted BOTH of Y's refs — and not the served
    name — is shown Y's model row: its served name is theirs only through the coverage (every set of weights it names
    is granted). One granted a single variant is not shown it: a shared name is not one variant's. In /lb/status and
    in the stream alike — the argument each call site must pass."""
    from vllm_lb.catalog import CLUSTER_MODE
    from vllm_lb.fleet import variant_refs
    proxy, hub, a, b, _ = two_live
    y = next(s for s in proxy.catalog.for_mode(CLUSTER_MODE) if variant_refs(s))
    refs = (y.id, *variant_refs(y))
    assert y.served_name not in refs
    rows = lambda doc: [m["served_name"] for m in doc["models"]["cluster"]]  # noqa: E731
    for doc in _member_views(proxy, ",".join(refs)):
        assert rows(doc) == [y.served_name], "every variant granted: the name they share is covered"
    for doc in _member_views(proxy, y.id):
        assert y.served_name not in rows(doc), "one variant's grant never covers the shared served name"
