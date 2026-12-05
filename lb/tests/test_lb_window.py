"""THE CONTEXT WINDOW IS THE LOAD BALANCER'S, READ FROM ITS LIVE SERVERS (lb_window.py; operator, 2026-12-05: "ensure
load balancer model has always same context … context is per load balancer, not per server", then "Can't we use context
from API based on model loaded?").

  1  ESTABLISHED: a chat load balancer's window is what its LONGEST-SERVING live server reports on /v1/models (the
     hub's live order, then name); none live (or a transcription load balancer): none
  2  VERIFY: a live server reporting another window — a newcomer — is held out with both numbers and who established
     it; the incumbents are never the ones held out; a window nobody can read is held out
  3  LAUNCH: a start onto an established window launches at it, per engine; its own value for it is refused 409; a start
     whose box cannot hold it is refused 409 before anything is written; with nothing else live its own window applies
  4  SAY: /v1/models (source `load_balancer`), /lb/status per load balancer and per server
"""
from __future__ import annotations

import pytest

from vllm_lb.load_balancers import Candidate, LoadBalancer, Server, Table, Window, established, resolve
from tests.test_cluster_local import served  # noqa: F401 — the proxy fixture
from tests.test_parallel_clusters import api, two_live  # noqa: F401 — the gateway fixtures

CHAT, STT = "chat", "transcription"


def table(*lbs: LoadBalancer, servers=(), models=()) -> Table:
    return Table({lb.name: lb for lb in lbs}, {s.name: s for s in servers}, frozenset(models))


def cand(server, *served, ready=True, window=None, since=None, why="", broker=False) -> Candidate:
    return Candidate(server, tuple(served), ready, ready, None, window=window, since=since, window_why=why,
                     broker=broker)


MAIN = LoadBalancer("main", CHAT, True, (), (("a",), ("b",), ("c",)))
A, B, C = (Server(n, CHAT, "main", "m", frozenset({"m"})) for n in "abc")
T = table(MAIN, servers=(A, B, C), models={"m"})


# ── 1: the established window ────────────────────────────────────────────────────────────────────────────────────────

def test_the_window_is_what_the_longest_serving_live_server_reports():
    up = [cand("b", "m", window=65536, since=7), cand("a", "m", window=131072, since=3)]
    assert established(T, "main", up, "m") == Window(131072, "a"), "a came up first: it holds the window"


def test_with_no_order_recorded_the_name_decides_and_a_recorded_one_comes_first():
    assert established(T, "main", [cand("b", "m", window=1), cand("a", "m", window=2)], "m") == Window(2, "a")
    assert established(T, "main", [cand("a", "m", window=2), cand("b", "m", window=1, since=9)], "m") == Window(1, "b")


def test_nothing_live_or_nothing_readable_establishes_no_window():
    assert established(T, "main", [], "m") is None
    assert established(T, "main", [Candidate("a", (), False, False, None, window=None)], "m") is None
    assert established(T, "main", [cand("a", "m", window=None, since=1)], "m") is None


def test_a_transcription_load_balancer_holds_no_window():
    ears = LoadBalancer("ears", STT, True, (), (("s",),))
    t = table(ears, servers=(Server("s", STT, "ears", "w", frozenset({"w"})),), models={"w"})
    assert established(t, "ears", [cand("s", "w", window=448, since=1)], "w") is None
    assert resolve(t, [cand("s", "w", window=None, since=1)], task=STT, model=None).servers == ("s",), \
        "a transcription server whose listing states no window is routed: no conversation to hold"


def test_every_start_the_holders_own_included_is_judged_against_the_window():
    """Review 3 MUST 1: a restart of the holder never re-picks the window — the only live server is held to its own."""
    from vllm_lb.lb_window import assess
    up = [cand("a", "m", window=131072, since=1)]
    assert assess(T, "main", up, "m").window == Window(131072, "a"), "its own restart: judged against its window"
    rec = {("main", "m"): Window(65536, "operator", how="operator")}
    assert assess(T, "main", up, "m", records=rec).window.tokens == 65536, "the record, whoever serves what"


# ── 2: verify — a newcomer off the window is held out, never the incumbents ─────────────────────────────────────────

def test_a_newcomer_reporting_a_smaller_window_is_not_routed_to_and_the_incumbents_are():
    up = [cand("a", "m", window=131072, since=1), cand("b", "m", window=131072, since=2),
          cand("c", "m", window=65536, since=3)]
    assert resolve(T, up, task=CHAT, model="m").servers == ("a", "b")
    assert resolve(T, up, task=CHAT, model=None).servers == ("a", "b")


def test_the_incumbent_keeps_the_window_even_when_the_newcomers_outnumber_it():
    up = [cand("c", "m", window=131072, since=1), cand("a", "m", window=65536, since=2),
          cand("b", "m", window=65536, since=3)]
    assert resolve(T, up, task=CHAT, model="m").servers == ("c",)


def test_the_reason_names_both_numbers_and_who_established_the_window():
    from vllm_lb.load_balancers import off_window
    a, c = cand("a", "m", window=131072, since=1), cand("c", "m", window=65536, since=2)
    said = off_window("main", established(T, "main", [a, c], "m"), c)
    assert "c serves a 65,536-token window, and load balancer main's is 131,072 (established by a)" in said
    assert resolve(T, [c], task=CHAT, model="m").servers == ("c",), "alone, c establishes its own window"


def test_the_window_is_per_model_two_models_on_one_load_balancer_never_hold_each_other():
    """MUST 1 (operator: "load balancer model has always same context"): a named request reaches only that model's
    servers, so each model on a load balancer holds its own window — a 2B at 32,768 never holds out a 27B at 262,144."""
    n = Server("c", CHAT, "main", "n", frozenset({"n"}))
    t = table(MAIN, servers=(A, B, n), models={"m", "n"})
    up = [cand("c", "n", window=32768, since=1), cand("a", "m", window=262144, since=2),
          cand("b", "m", window=262144, since=3)]
    assert established(t, "main", up, "m") == Window(262144, "a")
    assert established(t, "main", up, "n") == Window(32768, "c")
    assert resolve(t, up, task=CHAT, model="m").servers == ("a", "b"), "the older 2B holds out neither 27B"
    assert resolve(t, up, task=CHAT, model="n").servers == ("c",)


def test_a_variant_is_the_same_model_its_base_and_twin_share_one_window():
    from vllm_lb.load_balancers import model_key, models_of
    assert model_key("q@uncensored") == "q" == model_key("q")
    twin = Candidate("b", ("served-b",), True, True, None, rows=("q@uncensored",), window=1, since=2)
    base = Candidate("a", ("served-a",), True, True, None, rows=("q",), window=2, since=1)
    assert "q" in models_of(twin) and "q" in models_of(base)
    t = table(MAIN, servers=(A, B), models={"q"})
    assert established(t, "main", [twin, base], "q@uncensored") == Window(2, "a")


def test_a_live_server_whose_window_cannot_be_read_is_held_out_while_a_window_is_established():
    up = [cand("a", "m", window=131072, since=1), cand("b", "m", window=None, since=2)]
    assert resolve(T, up, task=CHAT, model="m").servers == ("a",)
    from vllm_lb.load_balancers import off_window
    said = off_window("main", established(T, "main", up, "m"), up[1])
    assert "b serves a window that cannot be known" in said and "main's is 131,072 (established by a)" in said, said
    alone = resolve(T, [cand("b", "m", window=None, since=2)], task=CHAT, model="m")
    assert alone.servers == ("b",), "nothing established: no window to hold it to (/v1/models says why it has none)"


def test_a_server_that_is_down_is_still_waited_for():
    route = resolve(T, [Candidate("a", (), False, False, None)], task=CHAT, model=None)
    assert route.waiting and "a" in route.servers


def test_the_engines_start_is_its_own_process_fact_and_never_outlives_it(tmp_path):
    """Review 3 MUST 2: `engine_started_at` is the CURRENT process's start — cleared when the server is down and when a
    read /metrics states none (never carried onto whatever answers next); a probe whose /metrics was not read keeps it."""
    from vllm_lb.hub import Hub
    from tests.test_lb_api import _cfg
    hub = Hub(_cfg(tmp_path))
    pair = next(b for b in hub.backends() if b.cluster == "pair")
    started = lambda: next(b for b in hub.backends() if b.cluster == "pair").engine_started_at   # noqa: E731
    hub.update_backend(pair.url, live=True, scrape={"process_start_time": 1000.0})
    hub.update_backend(pair.url, live=True)                                   # /metrics not read this time
    assert started() == 1000.0
    hub.update_backend(pair.url, live=False)
    assert started() is None, "down: that process's start is nobody's now"
    hub.update_backend(pair.url, live=True, scrape={"process_start_time": 5000.0})
    assert started() == 5000.0, "a new process"
    hub.update_backend(pair.url, live=True, scrape={})                        # read, and it states none
    assert started() is None


def test_incumbency_survives_a_gateway_restart_whichever_probe_lands_first(tmp_path):
    """MUST 2: after a restart the order is the same, whatever order the probes land in."""
    from vllm_lb.hub import Hub
    from vllm_lb import router
    from tests.test_lb_api import _cfg
    cfg = _cfg(tmp_path)
    order = []
    for first, second in (("pair", "gui"), ("gui", "pair")):          # two gateway runs, opposite probe order
        hub = Hub(cfg)
        b = {x.cluster: x for x in hub.backends() if x.cluster in ("gui", "pair")}
        started = {"pair": 1000.0, "gui": 2000.0}                      # pair's engine is the older one
        for n in (first, second):
            hub.update_backend(b[n].url, live=True, served_models=("m",), max_model_len=1,
                               scrape={"process_start_time": started[n]})
        cands = {c.server: c.since for c in router.candidates(hub.snapshot(), cfg) if c.server in started}
        order.append(sorted(cands, key=cands.get))
    assert order[0] == order[1] == ["pair", "gui"]


# ── 3: launch per engine at the established window ───────────────────────────────────────────────────────────────────

def _env_of(fleet, name, window, overrides=None):
    """What node_env renders for a start AT `window`: the switch states it in the wish (never a fleet field put in)."""
    from vllm_lb.fleet import node_env
    asked = {**(overrides or {}), **({"max_model_len": window} if window is not None else {})}
    return dict(line.split("=", 1) for line in node_env(fleet, name, asked))


def _vllm_fleet():
    from vllm_lb.fleet import parse_fleet
    from tests.test_cluster_local import FLEET
    return parse_fleet(FLEET, "fleet.yml")


def test_a_vllm_node_launches_at_the_window_its_start_states():
    fleet = _vllm_fleet()
    assert fleet.servers["node"].launch.max_model_len == 131072
    assert _env_of(fleet, "node", 65536)["EDGE_NODE_MAX_MODEL_LEN"] == "65536"
    assert _env_of(fleet, "node", None)["EDGE_NODE_MAX_MODEL_LEN"] == "131072", "nothing stated: its own"


def test_an_sglang_node_launches_at_the_window_its_start_states():
    from tests.test_sglang_node import NODE, SGL_REF, _catalog
    from vllm_lb.fleet import parse_fleet
    env = _env_of(parse_fleet(NODE, "fleet.yml", catalog=_catalog(30.5, 32)), "node", 65536, {"model": SGL_REF})
    assert (env["EDGE_NODE_ENGINE"], env["EDGE_NODE_MAX_MODEL_LEN"]) == ("sglang", "65536")


def test_a_tensorfold_node_launches_at_the_window_its_start_states():
    from tests.test_tensorfold_node import ink_fleet, INK
    from vllm_lb.catalog import ModelCatalog, document
    from vllm_lb.fleet import parse_fleet
    raw = document()
    for row in raw["models"]:
        if row["id"] == INK:
            row["engine_memory"] = {"gib": 23.0, "max_num_seqs": 8, "source": "test: a measured figure"}
    env = _env_of(parse_fleet(ink_fleet(context=262144), "fleet.yml", catalog=ModelCatalog.from_dict(raw)), "node-a", 65536)
    assert (env["EDGE_NODE_ENGINE"], env["EDGE_NODE_MAX_MODEL_LEN"]) == ("tensorfold", "65536")


def test_the_fleet_carries_no_window_field_a_start_could_override_in_silence():
    from vllm_lb.fleet import Server as FleetServer
    assert "window" not in FleetServer.__dataclass_fields__, "one place per value: the start states it, or is refused"


# ── 3: the switch — refused before anything is written; nothing else live: its own window ──────────────────────────

INCUMBENT = "http://incumbent:8000"


def _node(tmp_path, incumbent_window=None, *, control="none", why="", live=True, answering=True):
    """The local node `node` behind load balancer chat, beside `twin` — a server on chat (`control`: none, observed;
    broker, its broker's) already live at `incumbent_window` (None with `why`: a window nobody can know; `live=False`:
    nothing else live)."""
    from tests.test_cluster_local import DOWN, FLEET, LIVE, TWIN, Local
    from vllm_lb.state import CLUSTER, Backend
    own = "" if control == "broker" else f"protocols: [anthropic_messages, openai_chat], model: {TWIN}, "
    text = (FLEET.replace("    load_balancer: none ", "    load_balancer: chat ", 1)
            .replace("load_balancers:\n", f"  twin: {{load_balancer: chat, control: {control}, url: {INCUMBENT}, {own}"
                                          f"boxes: [node-a]}}\nload_balancers:\n")
            .replace("default: true, names: [], loose: []", "default: true, names: [], loose: [node, twin]"))
    node = Local(tmp_path, LIVE if answering else DOWN, fleet=text, name="node")
    if live and (incumbent_window is not None or why):
        b = Backend(kind=CLUSTER, url=INCUMBENT, cluster="twin", live=True, served_models=(TWIN,),
                    max_model_len=incumbent_window, window_why=why, engine_started_at=0.0,
                    last_probe_at=1e12)                                                   # never due: as stated
        node.hub._by_url[INCUMBENT] = b
        node.hub._backends.append(b)
    node.tick()
    return node


def test_a_start_whose_box_cannot_hold_the_established_window_is_refused_409_writing_nothing(tmp_path, served):
    from tests.test_cluster_local import post
    from vllm_lb import node_control as nc
    node = _node(tmp_path, 262144)
    status, out = post(served(node), {"enabled": True, "max_model_len": 262144})
    assert status == 409, out
    err = out["error"]
    assert err["type"] == "context_window_unfit"
    assert (err["server"], err["box"], err["load_balancer"], err["context_length"], err["established_by"]) == (
        "node", "node-a", "chat", 262144, "twin")
    assert "node on node-a cannot run load balancer chat's context window of 262,144 tokens" in err["message"]
    assert "what fits there: " in err["message"]
    assert nc.IntentStore(node.cfg.cluster_state_path).read() is None, "nothing written"


def test_a_start_naming_another_window_is_refused_409(tmp_path, served):
    from tests.test_cluster_local import post
    status, out = post(served(_node(tmp_path, 65536)), {"enabled": True, "max_model_len": 32768})
    assert status == 409 and out["error"]["type"] == "context_window_fixed", out
    m = out["error"]["message"]
    assert "node would run a 32,768-token window (the max_model_len this start names)" in m
    assert "load balancer chat's for this model is 65,536 (established by twin" in m


def test_a_start_whose_own_fleet_window_differs_is_refused_naming_both_never_overwritten(tmp_path, served):
    """MUST 2: its fleet launch states 131,072 — never overwritten in silence by the load balancer's 65,536."""
    from tests.test_cluster_local import post
    from vllm_lb import node_control as nc
    node = _node(tmp_path, 65536)
    status, out = post(served(node), {"enabled": True})
    assert status == 409 and out["error"]["type"] == "context_window_fixed", out
    m = out["error"]["message"]
    assert "131,072-token window (servers.node.launch.max_model_len in the fleet file)" in m and "65,536" in m, m
    assert nc.IntentStore(node.cfg.cluster_state_path).read() is None


def test_a_scale_onto_an_established_window_is_released_at_it(tmp_path, served):
    from tests.test_cluster_local import post
    node = _node(tmp_path, 65536)
    status, out = post(served(node), {"enabled": True, "max_model_len": 65536})
    assert status == 200, out
    node.tick()
    assert node.released()["launch"]["max_model_len"] == 65536


def test_a_stop_after_the_window_moved_is_written_as_given_and_still_renders(tmp_path, served):
    """MUST 1: Start at W, the window moves to W', Stop — 200, and its stored wish still renders (no re-judging)."""
    from tests.test_cluster_local import post
    from vllm_lb import node_control as nc
    from vllm_lb.fleet import node_env
    node = _node(tmp_path, 65536)
    proxy = served(node)
    assert post(proxy, {"enabled": True, "max_model_len": 65536})[0] == 200
    node.hub._by_url[INCUMBENT].max_model_len = 32768                         # the window moved
    status, out = post(proxy, {"enabled": False})
    assert status == 200, out
    wish = nc.IntentStore(node.cfg.cluster_state_path).read()
    assert wish["launch"]["max_model_len"] == 65536, "a stop keeps its settings as they were"
    env = dict(line.split("=", 1) for line in node_env(node.cfg.fleet, "node", wish["launch"]))
    assert env["EDGE_NODE_MAX_MODEL_LEN"] == "65536"


def test_with_nothing_live_a_start_runs_its_own_window(tmp_path, served):
    from tests.test_cluster_local import post
    node = _node(tmp_path, answering=False)
    status, out = post(served(node), {"enabled": True, "max_model_len": 32768})
    assert status == 200, out
    node.tick()
    assert node.released()["launch"]["max_model_len"] == 32768, "nothing established: the start's own"


def test_a_start_onto_an_empty_load_balancer_holds_its_window_pending_for_the_next(tmp_path, served):
    """7/(d), SHOULD 3: two starts of one model never pick two windows — a start on its way up holds its window, read
    from STORED state (its up-wish), so a gateway restart keeps it; gone once it is stopped."""
    from tests.test_cluster_local import ORIGINAL, TWIN, post
    from vllm_lb.proxy import Proxy
    node = _node(tmp_path, answering=False)                  # its server not answering yet: on its way up
    proxy = served(node)
    assert post(proxy, {"enabled": True, "max_model_len": 32768})[0] == 200
    a = proxy._assess_lb("chat", TWIN)
    assert (a.window.tokens, a.window.server, a.pending) == (32768, "node", True), "held at once, before any tick"
    assert proxy.window_records.records[("chat", ORIGINAL)].how == "start", "recorded by the start"
    assert proxy._assess_lb("chat", "some-other-model").window is None, "another model: not held"
    status, out = post(proxy, {"enabled": True, "restart": True, "max_model_len": 65536})
    assert status == 409 and "stop node" not in out["error"]["message"], "its own restart: judged by the record"
    node.tick()
    again = Proxy(node.cfg, node.hub, catalog=proxy.catalog)                   # this gateway restarted
    assert again._assess_lb("chat", TWIN).window.tokens == 32768, "the record survives it"
    assert post(proxy, {"enabled": False})[0] == 200
    node.tick()
    from vllm_lb.lb_window import DROP_AFTER_S, DROP_PASSES
    t = [node.hub.clock()]
    node.hub.clock = lambda: t[0]
    for _ in range(DROP_PASSES - 1):
        proxy._reconcile()
        assert proxy._assess_lb("chat", TWIN).window is not None, "kept through the grace"
        t[0] += DROP_AFTER_S
    proxy._reconcile()
    assert proxy._assess_lb("chat", TWIN).window is None, "stopped, nothing of it left for the grace: it goes"


def test_a_stop_carries_no_window(tmp_path, served):
    from tests.test_cluster_local import post
    from vllm_lb import node_control as nc
    node = _node(tmp_path, 65536)
    assert post(served(node), {"enabled": False})[0] == 200
    assert "max_model_len" not in nc.IntentStore(node.cfg.cluster_state_path).read()["launch"]


def test_a_live_window_nobody_can_know_refuses_starts_naming_why(tmp_path, served):
    """6/(a): unknown is "cannot establish" — never established, never "nothing live" (the next would pick its own)."""
    from tests.test_cluster_local import post
    node = _node(tmp_path, None, why="its host's report is stale (written 900 s ago)")
    status, out = post(served(node), {"enabled": True, "max_model_len": 32768})
    assert status == 409 and out["error"]["type"] == "context_window_unknown", out
    assert "twin: its host's report is stale (written 900 s ago)" in out["error"]["message"]
    assert out["error"]["unknown"] == [["twin", "its host's report is stale (written 900 s ago)"]]


def test_a_broker_server_never_establishes_the_window(tmp_path, served):
    """(c): a broker's server is not this gateway's: its window never holds the gateway's own starts."""
    from tests.test_cluster_local import post
    node = _node(tmp_path, 65536, control="broker", answering=False)
    status, out = post(served(node), {"enabled": True, "max_model_len": 32768})
    assert status == 200, out


def test_a_broker_server_off_the_window_names_the_broker_as_owner():
    up = [cand("a", "m", window=131072, since=1), cand("b", "m", window=65536, since=0, broker=True)]
    assert established(T, "main", up, "m") == Window(131072, "a"), "the broker's b came up first, and establishes nothing"
    from vllm_lb.load_balancers import off_window
    said = off_window("main", Window(131072, "a"), up[1])
    assert "its window is the broker's (control: broker) — relaunch it at 131,072 there, or detach it from main" in said
    assert "start it again" not in said


def test_a_seniors_unknown_window_keeps_the_window_unknown_never_handed_to_a_junior():
    """ctx-critic2 #9 (replaces 8c856ffb's "passed over"): while the longest-serving server's window cannot be known,
    the window IS unknown — a junior never establishes another (it would change hands twice per unknown spell)."""
    from vllm_lb.load_balancers import unknown
    up = [cand("a", "m", window=None, since=1, why="engine missing from the library"),
          cand("b", "m", window=65536, since=2)]
    assert established(T, "main", up, "m") is None
    assert unknown(T, "main", up, "m") == (("a", "engine missing from the library"),)
    assert resolve(T, up, task=CHAT, model="m").servers == ("a", "b"), "nothing established: nobody held out"
    junior = [cand("a", "m", window=131072, since=1), cand("b", "m", window=None, since=2, why="stale")]
    assert established(T, "main", junior, "m") == Window(131072, "a") and unknown(T, "main", junior, "m") == ()


# ── 4: say it ────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_status_states_each_models_window_who_established_it_and_a_newcomers_mismatch(tmp_path, api):
    from tests.test_lb_api import _cfg
    Q = "qwen3.8-27b-nvidia-nvfp4"                                  # gui's model; the pair serving it too
    hub, call = api(_cfg(tmp_path))
    _, status = call("GET", "/lb/status")
    assert {lb["name"]: lb["windows"] for lb in status["load_balancers"]} == {"chat": []}, "none live: no model"
    pair = next(b for b in hub.backends() if b.cluster == "pair")
    gui = next(b for b in hub.backends() if b.cluster == "gui")
    hub.update_backend(pair.url, live=True, served_models=(Q,), max_model_len=131072,
                       scrape={"process_start_time": 100.0})
    hub.update_backend(gui.url, live=True, served_models=(Q,), max_model_len=65536,
                       scrape={"process_start_time": 200.0})
    _, status = call("GET", "/lb/status")
    assert [x for x in status["load_balancers"][0]["windows"] if x["model"] == Q] == [
        {"model": Q, "context_length": 131072, "server": "pair", "how": None, "pending": False, "pending_age_s": None,
         "why": "", "records_error": ""}]
    w = status["servers"]["gui"]["window"]
    assert (w["load_balancer"], w["model"], w["context_length"], w["established_by"], w["serves"]) == (
        "chat", Q, 131072, "pair", 65536)
    assert "gui serves a 65,536-token window, and load balancer chat's is 131,072 (established by pair)" in w["problem"]
    assert w["model_window"]["context_length"] == 131072, "its grid row: the (load balancer, model)'s window"
    assert status["servers"]["pair"]["window"]["problem"] == "", "the incumbent is never the one held out"
    assert status["servers"]["pair"]["window"]["context_length"] == 131072 and \
        status["servers"]["pair"]["window"]["established_by"] == "pair", "a restart of pair is held to its own window"


def test_v1_models_reports_the_established_window_with_its_source(tmp_path):
    from dataclasses import replace
    from vllm_lb.models_view import models_payload
    from tests.test_parallel_clusters import HELD, _cluster, _snap, _two
    gui = replace(_cluster("http://gui:8000", "gui", "Tongyi-MAI/MAI-UI-2B"), max_model_len=32768, engine_started_at=1.0)
    pair = replace(_cluster("http://pair:8100", "pair", "Qwen/Qwen3.8-27B"), max_model_len=131072, engine_started_at=2.0)
    cfg = replace(_two(tmp_path), broker_enabled=False)
    out = models_payload(_snap(gui, pair, extra={"cluster": HELD, "clusters": {"gui": HELD, "pair": HELD}}), cfg)
    listed = {m["id"]: (m["max_model_len"], m["max_model_len_source"]) for m in out["data"]}
    assert listed["Tongyi-MAI/MAI-UI-2B"] == (32768, "load_balancer"), "each model its own window on chat"
    assert listed["Qwen/Qwen3.8-27B"] == (131072, "load_balancer"), "the older 2B never holds the 27B to 32,768"


# ── 8/(e): the pair's Start — the same refusals, the same fit source ────────────────────────────────────────────────

def _pair_beside_gui(tmp_path, api, gui_window):
    from tests.test_lb_api import _cfg
    hub, call = api(_cfg(tmp_path))
    from vllm_lb.catalog import ModelCatalog
    from vllm_lb.cluster import DesiredStore
    # what the pair's Start would bring up: its switch's own selection
    choice = DesiredStore(hub.cluster_cfgs["pair"].cluster_state_path, catalog=ModelCatalog.load()).load().model_choice
    gui = next(b for b in hub.backends() if b.cluster == "gui")
    # gui serving THAT model: the same (load balancer, model), so its window is the one the pair is held to
    hub.update_backend(gui.url, live=True, served_models=(choice,), max_model_len=gui_window)
    return hub, call


def test_a_pair_start_naming_another_window_is_refused_409(tmp_path, api):
    _, call = _pair_beside_gui(tmp_path, api, 65536)
    status, out = call("POST", "/lb/servers/pair", {"enabled": True, "max_model_len": 32768})
    assert status == 409 and out["error"]["type"] == "context_window_fixed", out
    assert (out["error"]["context_length"], out["error"]["established_by"]) == (65536, "gui")


def test_a_pair_start_with_no_window_of_its_own_stores_the_established_one(tmp_path, api):
    _, call = _pair_beside_gui(tmp_path, api, 65536)
    status, out = call("POST", "/lb/servers/pair", {"enabled": True})
    assert status == 202, out
    assert out["desired"]["max_model_len"] == 65536


def test_a_pair_start_its_model_cannot_hold_is_refused_409_unfit(tmp_path, api):
    _, call = _pair_beside_gui(tmp_path, api, 4_194_304)
    status, out = call("POST", "/lb/servers/pair", {"enabled": True, "max_model_len": 4_194_304})
    assert status == 409 and out["error"]["type"] == "context_window_unfit", out
    assert "max_model_len is" in out["error"]["message"] and out["error"]["established_by"] == "gui"


def test_pair_problem_refuses_a_model_no_catalog_row_states():
    from types import SimpleNamespace
    from vllm_lb.lb_window import pair_problem
    boxes = (SimpleNamespace(name="node-1", serving_cards=()), SimpleNamespace(name="node-2", serving_cards=()))
    said = pair_problem("pair", boxes, None, "chat", 65536, "mystery-model")
    assert "cannot be checked" in said and "no catalog row for mystery-model" in said


# ── SHOULD 3: a server that cannot hold the window is said before anyone presses Start ────────────────────────────

def test_status_says_which_servers_cannot_hold_the_established_window(tmp_path, api):
    from tests.test_lb_api import _cfg
    hub, call = api(_cfg(tmp_path))
    pair = next(b for b in hub.backends() if b.cluster == "pair")
    # the pair serving gui's model: gui would join that (load balancer, model) at 4,194,304
    hub.update_backend(pair.url, live=True, served_models=("qwen3.8-27b-nvidia-nvfp4",), max_model_len=4_194_304)
    _, status = call("GET", "/lb/status")
    unfit = status["servers"]["gui"]["window"]["unfit"]
    assert "gui on solo cannot run load balancer chat's context window of 4,194,304 tokens" in unfit, unfit
    assert "pair" in status["servers"]["pair"]["window"]["unfit"] and "4,194,304" in \
        status["servers"]["pair"]["window"]["unfit"], "its own restart is held to its window too — and cannot run it"


def test_status_says_the_window_is_unknown_while_a_senior_cannot_be_read():
    from vllm_lb.lb_window import assess, lb_view
    up = [cand("a", "m", window=None, since=1, why="its host's report is stale"), cand("b", "m", window=65536, since=2)]
    (v,) = lb_view(T, "main", up)
    assert (v["model"], v["context_length"], v["server"]) == ("m", None, None)
    assert "a (serving longest): its host's report is stale" in v["why"], v["why"]
    a = assess(T, "main", up, "m", pending=[Window(65536, "z")])
    assert (a.window, a.unknown) == (None, (("a", "its host's report is stale"),)), "unknown beats a pending start"


def test_status_says_a_servers_own_window_would_be_refused_before_it_is_started(tmp_path, served):
    """SHOULD 4: the fixed conflict is said on the server before anyone presses Start (MUST 2's refusal, its words)."""
    node = _node(tmp_path, 65536)
    proxy = served(node)
    snap = node.hub.snapshot()
    from vllm_lb import router
    table, cands = router.table_of(proxy.cfg, proxy.catalog, snap.backends), router.candidates(snap, proxy.cfg, proxy.catalog)
    v = proxy._server_window("node", "chat", snap, table, cands)
    assert (v["context_length"], v["established_by"], v["own"]) == (65536, "twin", 131072)
    assert "131,072-token window (servers.node.launch.max_model_len in the fleet file)" in v["fixed"], v["fixed"]


# ── ctx-critic2 #8: the scenarios ────────────────────────────────────────────────────────────────────────────────────

def test_the_holder_survives_a_probe_blip_routing_never_flips(tmp_path):
    """#2 end to end: incumbent pair (older engine) and newcomer gui at another window; pair misses one probe and
    comes back — pair still holds the window, gui is still the one held out."""
    from vllm_lb.hub import Hub
    from vllm_lb import router
    from tests.test_lb_api import _cfg
    cfg = _cfg(tmp_path)
    hub = Hub(cfg)
    b = {x.cluster: x for x in hub.backends() if x.cluster in ("gui", "pair")}
    hub.update_backend(b["pair"].url, live=True, served_models=("A",), max_model_len=262144,
                       scrape={"process_start_time": 100.0})
    hub.update_backend(b["gui"].url, live=True, served_models=("A",), max_model_len=131072,
                       scrape={"process_start_time": 200.0})

    from vllm_lb import lb_window

    def tc():
        snap = hub.snapshot()
        return router.table_of(cfg, None, snap.backends), router.candidates(snap, cfg)

    def holder():
        return established(*tc()[:1], "chat", tc()[1], "A")
    assert holder() == Window(262144, "pair")
    records = lb_window.reconcile({}, *tc(), {}, 1.0)
    assert records[("chat", "A")] == Window(262144, "pair") and records[("chat", "A")].how == "served"
    hub.update_backend(b["pair"].url, live=False)
    records = lb_window.reconcile(records, *tc(), {}, 2.0)
    assert records[("chat", "A")] == Window(262144, "pair"), "pair down, gui still live: the record stays"
    hub.update_backend(b["pair"].url, live=True)                              # back; a NEW process, started later
    hub.update_backend(b["pair"].url, live=True, scrape={"process_start_time": 900.0})
    records = lb_window.reconcile(records, *tc(), {}, 3.0)
    assert records[("chat", "A")] == Window(262144, "pair"), "back younger than gui: the record never moved"
    off = resolve(*tc()[:1], tc()[1], task=CHAT, model="A", records=records)
    assert off.servers == ("pair",), "gui, off the record, is still the one held out"


def _view(node, name, backend=True, **desired):
    """A server's published view saying its switch wants it up (`desired`), as its loop publishes it."""
    # this gateway's hub runs `node` alone (the Local fixture); another server — not live — and its view are placed
    # as the hub and its loop would hold them
    from vllm_lb.state import CLUSTER, Backend
    url = f"http://{name}:8000"
    if backend and url not in node.hub._by_url:
        b = Backend(kind=CLUSTER, url=url, cluster=name, live=False, last_probe_at=1e12)
        node.hub._by_url[url] = b
        node.hub._backends.append(b)
    node.hub.cluster_views[name] = {"configured": True, "state": desired.pop("state", "starting"), "held": False,
                                    "desired": {"mode": "cluster", **desired}}


def test_a_start_while_another_is_on_its_way_up_is_judged_against_it_naming_how_to_free_it(tmp_path, served):
    """#3 + review 3 SHOULD 4: nothing live; twin is on its way up at 65,536 (its stored up-wish). A start of node at
    32,768 is refused — the window is the in-flight start's — and the refusal says the way out: stop twin."""
    from tests.test_cluster_local import TWIN, post
    node = _node(tmp_path, live=False, control="none", answering=False)
    proxy = served(node)
    _view(node, "twin", model=TWIN, max_model_len=65536)
    status, out = post(proxy, {"enabled": True, "max_model_len": 32768})
    assert status == 409 and out["error"]["type"] == "context_window_fixed", out
    assert "established by twin — a start still on its way up" in out["error"]["message"]
    assert "or stop twin" in out["error"]["message"]
    assert post(proxy, {"enabled": True, "max_model_len": 65536})[0] == 200


def test_the_sole_live_servers_restart_is_held_to_its_window_until_the_operator_sets_another(tmp_path, served):
    """Review 3 MUST 1: the holder's own restart never re-picks the window; the operator's explicit "Set window"
    (admin POST, `how: operator`) moves it, and then the restart at the new window goes."""
    import http.client
    import json
    from tests.test_cluster_local import ORIGINAL, post
    node = _node(tmp_path)                                                       # node live alone at 131,072
    proxy = served(node)
    proxy._reconcile()
    assert proxy.window_records.records[("chat", ORIGINAL)].tokens == 131072
    status, out = post(proxy, {"enabled": True, "restart": True, "max_model_len": 32768})
    assert status == 409 and out["error"]["type"] == "context_window_fixed", out
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
    conn.request("POST", "/lb/load-balancers/chat/window", body=json.dumps({"model": ORIGINAL, "context_length": 32768}),
                 headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    assert r.status == 200, r.read()
    rec = proxy.window_records.records[("chat", ORIGINAL)]
    assert (rec.tokens, rec.how) == (32768, "operator")
    proxy._reconcile()
    assert proxy.window_records.records[("chat", ORIGINAL)].tokens == 32768, "kept: node is still attached"
    assert post(proxy, {"enabled": True, "restart": True, "max_model_len": 32768})[0] == 200


@pytest.mark.parametrize("state", ["failed", "stalled", "off"])
def test_a_pending_window_is_dropped_once_its_start_ended(tmp_path, served, state):
    from tests.test_cluster_local import TWIN
    node = _node(tmp_path, live=False, control="none", answering=False)
    proxy = served(node)
    _view(node, "twin", model=TWIN, max_model_len=65536, state=state)
    assert proxy._assess_lb("chat", TWIN).window is None


def test_a_pending_window_of_a_server_gone_from_the_fleet_holds_nothing(tmp_path, served):
    from tests.test_cluster_local import TWIN
    node = _node(tmp_path, live=False, control="none", answering=False)
    proxy = served(node)
    _view(node, "gone", backend=False, model=TWIN, max_model_len=65536)     # removed: a view left, no server
    assert proxy._assess_lb("chat", TWIN).window is None


def test_an_unreadable_stored_wish_refuses_the_start_naming_the_file_never_the_fleets_value(tmp_path, served):
    """#7: no fallback — a corrupt wish is never read as none (the fleet's window would stand in)."""
    from tests.test_cluster_local import post
    from vllm_lb import router
    node = _node(tmp_path, 65536)
    proxy = served(node)
    import pathlib
    from vllm_lb import node_control as nc
    pathlib.Path(nc.IntentStore(node.cfg.cluster_state_path).path).write_text("{not json")
    status, out = post(proxy, {"enabled": True, "max_model_len": 65536})
    assert status == 409 and out["error"]["type"] == "intent_unreadable", out
    snap = node.hub.snapshot()
    table, cands = router.table_of(proxy.cfg, proxy.catalog, snap.backends), router.candidates(snap, proxy.cfg, proxy.catalog)
    v = proxy._server_window("node", "chat", snap, table, cands)
    assert "its stored wish cannot be read" in v["fixed"] and v["own"] is None
    assert post(proxy, {"enabled": False})[0] == 200, "a Stop writes a new wish over it"


def test_unfit_judges_what_the_next_start_would_send_not_the_fleets_boot_launch(tmp_path, served):
    """#5: the stored wish moved by a start (its model, its figures) is what is judged."""
    from tests.test_cluster_local import ORIGINAL, post
    from vllm_lb import node_control as nc
    node = _node(tmp_path, answering=False)
    proxy = served(node)
    assert post(proxy, {"enabled": True, "max_model_len": 32768, "model": ORIGINAL, "max_num_seqs": 1})[0] == 200
    launch = nc.IntentStore(node.cfg.cluster_state_path).read()["launch"]
    assert (launch["model"], launch["max_num_seqs"]) == (ORIGINAL, 1)
    seen = []
    import vllm_lb.lb_window as lw
    real = lw.node_problem
    lw.node_problem = lambda cluster, l, lb, w: seen.append(dict(l)) or ""
    try:
        proxy._unfit("node", 65536)
    finally:
        lw.node_problem = real
    assert seen and (seen[0]["model"], seen[0]["max_num_seqs"], seen[0]["max_model_len"]) == (ORIGINAL, 1, 65536)


def test_verdicts_are_keyed_by_what_was_judged_and_bounded():
    """#6: never by an object's address (reused after a swap); least recently used out first."""
    from vllm_lb.lb_window import Verdicts
    v = Verdicts(size=2)
    calls = []
    judge = lambda tag: (lambda: calls.append(tag) or tag)  # noqa: E731
    assert v.get(Verdicts.key("s", 1, {"a": 1}), judge("x")) == "x"
    assert v.get(Verdicts.key("s", 1, {"a": 1}), judge("y")) == "x", "the same inputs: remembered"
    assert v.get(Verdicts.key("s", 1, {"a": 2}), judge("z")) == "z", "another input: judged again"
    v.get(Verdicts.key("t"), judge("t"))
    assert len(v) == 2 and calls == ["x", "z", "t"]


# ── incumbency on the live fleet: engines that expose no process start (lead 2026-12-05) ──────────────────────────

def _running_node(tmp_path, served, container):
    from tests.test_cluster_local import LIVE, Local, post
    # AS THE LIVE ENGINES ANSWER (GET /metrics on the live fleet, 2026-12-05): no process_start_time_seconds
    quiet = {**LIVE, "scrape": {k: v for k, v in LIVE["scrape"].items() if k != "process_start_time"}}
    node = Local(tmp_path, quiet)
    node.tick()
    post(served(node), {"enabled": True})
    node.tick()
    node.beat(applied=node.applied(), container=container)
    return node, node.tick()


def test_a_one_box_nodes_up_since_is_its_engine_containers_start_when_the_engine_states_none(tmp_path, served):
    """The live engines (TensorFold, the 20-line /metrics) expose no process_start_time_seconds: the node's up_since
    is its engine container's docker StartedAt, as the applier reports it — a fact that survives blips and restarts."""
    from datetime import datetime, timezone
    node, view = _running_node(tmp_path, served, {"status": "running", "exit_code": 0, "restarts": 0,
                                                  "started_at": "2026-10-03T07:25:54.500000000Z"})
    assert view["state"] == "running", view["state"]
    assert view["up_since"] == datetime(2026, 10, 3, 7, 25, 54, tzinfo=timezone.utc).timestamp() + 0.5


def test_a_node_whose_start_cannot_be_known_says_so_and_is_ordered_by_name(tmp_path, served):
    node, view = _running_node(tmp_path, served, {"status": "running", "exit_code": 0, "restarts": 0,
                                                  "started_at": None})
    assert view["up_since"] is None
    assert "docker reported no StartedAt" in view["up_since_why"], view["up_since_why"]
    from vllm_lb import router
    snap = node.hub.snapshot()
    proxy = served(node)
    cands = router.candidates(snap, node.cfg, proxy.catalog)
    assert next(c for c in cands if c.server == "node").since is None
    said = proxy._order_said("node", snap, cands)
    assert said.startswith("by name: start time unknown (its engine's /metrics states no process_start_time_seconds"), said


def test_a_known_container_start_orders_the_node_and_is_said(tmp_path, served):
    from vllm_lb import router
    node, view = _running_node(tmp_path, served, {"status": "running", "exit_code": 0, "restarts": 0,
                                                  "started_at": "2026-10-03T07:25:54Z"})
    snap = node.hub.snapshot()
    proxy = served(node)
    cands = router.candidates(snap, node.cfg, proxy.catalog)
    assert next(c for c in cands if c.server == "node").since == view["up_since"]
    assert proxy._order_said("node", snap, cands) == "engine started 2026-10-03 07:25:54 UTC"


# ── review 3 MUST 1: the window is STICKY and RECORDED per (load balancer, model) ───────────────────────────────────

def _keep(records, up, pending=None, now=1.0, gone=None):
    from vllm_lb.lb_window import reconcile
    return reconcile(records, T, up, pending or {}, now, gone)


def _keep_gone(records, up):
    """Keeper passes over `up` with nothing of the model left, until the grace (DROP_PASSES and DROP_AFTER_S) is
    over — (the records after the first pass, after the last)."""
    from vllm_lb.lb_window import DROP_AFTER_S, DROP_PASSES
    gone: dict = {}
    first = _keep(records, up, now=0.0, gone=gone)
    rec = first
    for k in range(1, DROP_PASSES):
        rec = _keep(rec, up, now=DROP_AFTER_S * k / (DROP_PASSES - 1), gone=gone)
    return first, rec


def test_the_first_server_to_serve_a_readable_window_records_it():
    rec = _keep({}, [cand("a", "m", window=131072, since=5), cand("b", "m", window=65536, since=9)])
    assert rec == {("main", "m"): Window(131072, "a")} and rec[("main", "m")].how == "served", \
        "two first servers: the longest-serving one's (start time picks the first record only)"


def test_a_holder_restart_never_moves_the_record():
    rec = _keep({}, [cand("a", "m", window=131072, since=5)])
    # a restarts: down, then up again with a NEWER start — and nobody else live meanwhile but its pending wish
    rec = _keep(rec, [cand("a", "m", ready=False)], {("main", "m"): [Window(131072, "a")]})
    assert rec[("main", "m")] == Window(131072, "a"), "on its way up: kept"
    rec = _keep(rec, [cand("a", "m", window=131072, since=50)])
    assert rec[("main", "m")] == Window(131072, "a")


def test_a_holder_crash_restart_with_an_off_window_junior_live_keeps_the_record_and_holds_the_junior_out():
    up = [cand("a", "m", window=131072, since=5), cand("b", "m", window=65536, since=9)]
    rec = _keep({}, up)
    crashed = [cand("a", "m", ready=False), cand("b", "m", window=65536, since=9)]
    rec = _keep(rec, crashed)
    assert rec[("main", "m")] == Window(131072, "a"), "b still attached: the record never follows it"
    assert resolve(T, crashed, task=CHAT, model="m", records=rec).servers == ("a",), "b held out: a, down, waited for"
    back = [cand("a", "m", window=131072, since=99), cand("b", "m", window=65536, since=9)]   # a younger now
    route = resolve(T, back, task=CHAT, model="m", records=rec)
    assert route.servers == ("a",), "a back — younger than b — routed; b still the one held out"
    from vllm_lb.lb_window import assess
    assert assess(T, "main", back, "m", records=rec).window.tokens == 131072, "every start judged against it"


def test_all_servers_of_the_model_gone_the_record_moves_to_the_next_servers_window():
    rec = _keep({}, [cand("a", "m", window=131072, since=5)])
    first, rec = _keep_gone(rec, [cand("a", "m", ready=False)])
    assert first == {("main", "m"): Window(131072, "a")}, "one pass of nothing: kept (a blip, a restart)"
    assert rec == {}, "nothing live or on its way up for the grace: the record goes"
    rec = _keep(rec, [cand("b", "m", window=65536, since=9)])
    assert rec[("main", "m")] == Window(65536, "b")


def test_a_start_onto_a_model_with_nothing_live_records_its_window_pending():
    rec = _keep({}, [], {("main", "m"): [Window(32768, "c", at=3.0), Window(65536, "b", at=4.0)]})
    assert rec[("main", "m")] == Window(32768, "c") and rec[("main", "m")].how == "start"


def test_a_broker_server_neither_sets_nor_keeps_a_record():
    rec = _keep({}, [cand("a", "m", window=131072, since=5, broker=True)])
    assert rec == {}
    _, rec = _keep_gone({("main", "m"): Window(65536, "z", how="served")}, [cand("a", "m", window=131072, broker=True)])
    assert rec == {}


def test_the_records_survive_a_gateway_restart_and_an_unreadable_file_is_never_written_over(tmp_path):
    from vllm_lb.lb_window import WindowRecords, assess
    path = str(tmp_path / "context-windows.json")
    WindowRecords(path).replace({("main", "m"): Window(131072, "a", how="served", at=1.0)})
    again = WindowRecords(path)
    assert again.records == {("main", "m"): Window(131072, "a")} and again.records[("main", "m")].how == "served"
    (tmp_path / "context-windows.json").write_text("{nope")
    broken = WindowRecords(path)
    assert broken.records == {} and "cannot be read" in broken.error
    with pytest.raises(RuntimeError):
        broken.replace({})
    a = assess(T, "main", [], "m", records={}, error=broken.error)
    assert a.window is None and "cannot be read" in a.records_error, "every start refused, naming the file"
    from vllm_lb.lb_window import RECORDS_UNREADABLE, start_refusal
    assert start_refusal("s", "main", a, None, "")[0] == RECORDS_UNREADABLE


def test_the_operator_sets_a_window_admin_post_refusals(tmp_path, served):
    import http.client
    import json
    node = _node(tmp_path)
    proxy = served(node)

    def post_window(lb, body):
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
        conn.request("POST", f"/lb/load-balancers/{lb}/window", body=json.dumps(body),
                     headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"{}")
    assert post_window("nope", {"model": "m", "context_length": 1})[0] == 404
    assert post_window("chat", {"model": "m", "context_length": 0})[0] == 400
    assert post_window("chat", {"model": "m", "context_length": True})[0] == 400
    from tests.test_cluster_local import TWIN, ORIGINAL
    status, out = post_window("chat", {"model": TWIN, "context_length": 65536})
    assert status == 200 and out["model"] == ORIGINAL, out
    from vllm_lb.lb_window import WindowRecords
    assert WindowRecords(proxy.window_records.path).records[("chat", ORIGINAL)].tokens == 65536, "written to disk"
    status, out = post_window("chat", {"model": "nobody-runs-this", "context_length": 65536})
    assert status == 400 and "its models: " in out["error"]["message"], out
    status, out = post_window("chat", {"model": ORIGINAL, "context_length": 10**9})
    assert status == 400 and out["error"]["type"] == "above_model_max" and "max_model_len" in out["error"]["message"]
    status, out = post_window("chat", {"model": ORIGINAL, "context_length": 65536})
    assert [x["server"] for x in out["held_out"]] == ["node"] and out["held_out"][0]["serves"] == 131072, out
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
    conn.request("POST", "/lb/load-balancers/chat/window/clear", body=json.dumps({"model": ORIGINAL}),
                 headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    assert r.status == 200 and ("chat", ORIGINAL) not in proxy.window_records.records, r.read()


# ── review 3 SHOULD 3: no record, the senior unknown — juniors that disagree are all held out ─────────────────────

def test_with_no_record_and_an_unknown_senior_disagreeing_juniors_are_held_out_agreeing_ones_routed():
    from vllm_lb.lb_window import lb_view
    split = [cand("a", "m", window=None, since=1, why="stale"), cand("b", "m", window=65536, since=2),
             cand("c", "m", window=131072, since=3)]
    route = resolve(T, split, task=CHAT, model="m")
    assert route.servers == ("a",), route
    (v,) = lb_view(T, "main", split)
    assert "disagree (b 65,536, c 131,072)" in v["why"], v["why"]
    agree = [cand("a", "m", window=None, since=1, why="stale"), cand("b", "m", window=65536, since=2),
             cand("c", "m", window=65536, since=3)]
    assert resolve(T, agree, task=CHAT, model="m").servers == ("a", "b", "c")


# ── review 3 SHOULD 4: pending — sorted by start, its age said ───────────────────────────────────────────────────

def test_pending_is_ordered_by_start_and_its_age_is_said():
    from vllm_lb.lb_window import model_view
    rec = {("main", "m"): Window(32768, "zed", how="start", at=100.0)}
    v = model_view(T, "main", [], "m", (), rec, now=160.0)
    assert (v["pending"], v["pending_age_s"], v["server"]) == (True, 60.0, "zed")
    assert "for 60 s" in v["why"] and "stop it" in v["why"]


def test_pending_starts_are_sorted_by_their_start_not_their_name(tmp_path, served):
    from tests.test_cluster_local import ORIGINAL, TWIN
    node = _node(tmp_path, live=False, answering=False)
    proxy = served(node)
    _view(node, "aaa", model=TWIN, max_model_len=65536)
    _view(node, "zzz", model=TWIN, max_model_len=32768)
    node.hub.cluster_views["aaa"]["since"], node.hub.cluster_views["zzz"]["since"] = 200.0, 100.0
    from vllm_lb import router
    snap = node.hub.snapshot()
    table, cands = router.table_of(proxy.cfg, proxy.catalog, snap.backends), router.candidates(snap, proxy.cfg, proxy.catalog)
    by = proxy._pending_by_model("chat", snap, table, cands)
    assert [w.server for w in by[ORIGINAL] if w.server in ("aaa", "zzz")] == ["zzz", "aaa"]


# ── review 3 SHOULD 6: one model, however the server names it ───────────────────────────────────────────────────

def test_a_server_the_catalog_knows_only_by_its_served_name_is_its_rows_model():
    from vllm_lb.catalog import ModelCatalog
    from vllm_lb.router import _canonical
    cat = ModelCatalog.load()
    spec = cat.specs[0]
    assert _canonical((), (spec.served_name,), cat) == spec.id, "a start naming the row id matches it"
    assert _canonical((), ("not-in-the-catalog",), cat) == "not-in-the-catalog"


# ── review 3 nits ────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_server_serving_two_models_is_held_to_each_models_record():
    from vllm_lb.load_balancers import held_like
    t = table(MAIN, servers=(A, B, C), models={"m", "n"})
    s = cand("a", "m", "n", window=65536, since=1)
    rec = {("main", "m"): Window(65536, "x"), ("main", "n"): Window(131072, "y")}
    assert [w.tokens for w in held_like(t, "main", [s], s, rec)] == [65536, 131072]
    assert "a" not in resolve(t, [s], task=CHAT, model="m", records=rec).servers, "off n's record: held out"


def test_lb_view_lists_a_model_once_whatever_name_its_servers_carry():
    from vllm_lb.lb_window import lb_view
    up = [Candidate("a", ("Org/Served",), True, True, None, window=65536, since=1, model="row-id"),
          Candidate("b", ("row-id",), True, True, None, window=65536, since=2, model="row-id")]
    t = table(MAIN, servers=(A, B, C), models={"row-id"})
    assert [v["model"] for v in lb_view(t, "main", up)] == ["row-id"]


def test_verdicts_key_includes_the_judged_contents_not_only_names():
    from vllm_lb.lb_window import Verdicts
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Row:
        id: str
        max_model_len: int
    assert Verdicts.key("node", "n", 1, Row("r", 1)) != Verdicts.key("node", "n", 1, Row("r", 2))


def test_status_computes_each_load_balancers_pending_once_per_request(tmp_path, api):
    from tests.test_lb_api import _cfg
    from vllm_lb.proxy import Proxy
    hub, call = api(_cfg(tmp_path))
    calls = []
    real = Proxy._pending_by_model
    Proxy._pending_by_model = lambda self, lb, *a: calls.append(lb) or real(self, lb, *a)
    try:
        assert call("GET", "/lb/status")[0] == 200
    finally:
        Proxy._pending_by_model = real
    assert sorted(calls) == sorted(set(calls)), calls


# ── review 3 SHOULD 7: a pair Stop never waits on a start ────────────────────────────────────────────────────────

def test_a_pair_stop_never_takes_the_start_lock(tmp_path, api):
    import threading
    from tests.test_lb_api import _cfg
    from vllm_lb.proxy import Proxy
    took = []
    real = Proxy._pair_settle

    def spy(self, *a, **k):
        took.append(self._window_lock._is_owned())
        return real(self, *a, **k)
    Proxy._pair_settle = spy
    try:
        hub, call = api(_cfg(tmp_path))
        call("POST", "/lb/servers/pair", {"enabled": False})
    finally:
        Proxy._pair_settle = real
    assert took == [False], "a Stop launches nothing: no start lock"
    assert threading.RLock  # noqa: B018


# ── review 4: the records survive a boot and a blip; the operator's survive everything but the operator ──────────

def _booted(tmp_path, records=None):
    """A gateway just booted over `records` already on disk: its hub has probed nothing yet."""
    from vllm_lb.hub import Hub
    from vllm_lb.lb_window import WindowRecords, records_path
    from vllm_lb.proxy import Proxy
    from tests.test_lb_api import _cfg
    cfg = _cfg(tmp_path)
    if records is not None:
        WindowRecords(records_path(cfg)).replace(records)
    hub = Hub(cfg)
    return cfg, hub, Proxy(cfg, hub, cluster_switch=None)


Q = "qwen3.8-27b-nvidia-nvfp4"


def test_a_gateway_restart_keeps_every_record_while_nothing_is_probed_yet(tmp_path):
    """MUST 1: the first keeper pass after a boot sees nothing probed — it must not write {}."""
    from vllm_lb.lb_window import WindowRecords
    _, hub, proxy = _booted(tmp_path, {("chat", Q): Window(131072, "gui", how="served", at=1.0)})
    for _ in range(5):
        proxy._reconcile()
    assert proxy.window_records.records == {("chat", Q): Window(131072, "gui")}
    assert WindowRecords(proxy.window_records.path).records == {("chat", Q): Window(131072, "gui")}, "on disk too"
    assert hub.snapshot().extra["window_records"][("chat", Q)].tokens == 131072


def test_one_missed_probe_of_a_server_with_no_stored_wish_never_drops_its_record(tmp_path):
    """MUST 2: gui (no up-wish of this gateway's) misses a probe — the record stays through the grace."""
    _, hub, proxy = _booted(tmp_path)
    gui = next(b for b in hub.backends() if b.cluster == "gui")
    pair = next(b for b in hub.backends() if b.cluster == "pair")
    hub.update_backend(pair.url, live=False, last_probe_at=1.0)
    hub.update_backend(gui.url, live=True, served_models=(Q,), max_model_len=65536, last_probe_at=1.0)
    proxy._reconcile()
    assert proxy.window_records.records[("chat", Q)].tokens == 65536
    hub.update_backend(gui.url, live=False, last_probe_at=2.0)                 # one missed probe
    proxy._reconcile()
    assert proxy.window_records.records[("chat", Q)].tokens == 65536
    hub.update_backend(gui.url, live=True, served_models=(Q,), max_model_len=65536, last_probe_at=3.0)
    proxy._reconcile()
    assert proxy.window_records.records[("chat", Q)].tokens == 65536 and proxy._gone == {}, "back: the grace reset"


def test_an_operator_record_survives_every_keeper_pass_and_a_gateway_restart(tmp_path):
    from vllm_lb.lb_window import DROP_AFTER_S, DROP_PASSES
    rec = {("chat", Q): Window(32768, "operator", how="operator", at=1.0)}
    cfg, hub, proxy = _booted(tmp_path, rec)
    for b in hub.backends():
        hub.update_backend(b.url, live=False, last_probe_at=1.0)               # everything probed, nothing live
    t = [0.0]
    hub.clock = lambda: t[0]
    for _ in range(DROP_PASSES + 2):
        proxy._reconcile()
        t[0] += DROP_AFTER_S
    assert proxy.window_records.records == rec, "only the operator moves or clears it"
    _, _, again = _booted_again(cfg)
    assert again.window_records.records[("chat", Q)].how == "operator"


def _booted_again(cfg):
    from vllm_lb.hub import Hub
    from vllm_lb.proxy import Proxy
    hub = Hub(cfg)
    return cfg, hub, Proxy(cfg, hub, cluster_switch=None)


def test_the_keeper_runs_from_boot_on_its_own_thread_and_keeps_the_records(tmp_path):
    """SHOULD 9: main starts the keeper (Proxy.keep_windows) — it passes every probe interval, and a boot's passes
    (nothing probed) keep what is on disk."""
    import threading
    import time as _time
    _, hub, proxy = _booted(tmp_path, {("chat", Q): Window(131072, "gui", how="served", at=1.0)})
    passes = []
    real = proxy._reconcile
    proxy._reconcile = lambda: passes.append(1) or real()
    stop = threading.Event()
    proxy.keep_windows(stop)
    deadline = _time.time() + 10
    while not passes and _time.time() < deadline:
        _time.sleep(0.05)
    stop.set()
    assert passes and proxy.window_records.records[("chat", Q)].tokens == 131072
    import inspect
    from vllm_lb import __main__ as main_mod
    src = inspect.getsource(main_mod.main)
    assert src.index("proxy.start()") < src.index("proxy.keep_windows(stop)"), "after the gateway answers"


def test_a_member_may_not_set_a_window(two_live):
    from tests.test_default_model import _call
    from tests.error_word import code_of
    proxy, *_ = two_live
    member = {"X-Vllm-Role": "member", "X-Vllm-Models": "A,B"}
    status, _, body = _call(proxy, "POST", "/lb/load-balancers/chat/window", {"model": "A", "context_length": 1}, member)
    assert status == 403 and code_of(body) == "admin_only"
    status, _, body = _call(proxy, "POST", "/lb/load-balancers/chat/window/clear", {"model": "A"}, member)
    assert status == 403


def test_a_window_post_naming_the_served_name_records_the_catalog_row(tmp_path, served):
    import http.client
    import json
    from tests.test_cluster_local import ORIGINAL
    node = _node(tmp_path)
    proxy = served(node)
    name = proxy.catalog.get(ORIGINAL).served_name
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
    conn.request("POST", "/lb/load-balancers/chat/window", body=json.dumps({"model": name, "context_length": 65536}),
                 headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    out = json.loads(r.read())
    assert r.status == 200 and out["model"] == ORIGINAL, out
    assert list(proxy.window_records.records) == [("chat", ORIGINAL)], "never a second record"


def test_a_records_write_that_fails_after_a_committed_start_is_said_not_a_500(tmp_path, served):
    from tests.test_cluster_local import post
    node = _node(tmp_path, answering=False)
    proxy = served(node)

    def boom(records):
        raise OSError("disk full")
    proxy.window_records.replace = boom
    status, out = post(proxy, {"enabled": True, "max_model_len": 32768})
    assert status == 200, out
    assert "disk full" in proxy._records_write_error
