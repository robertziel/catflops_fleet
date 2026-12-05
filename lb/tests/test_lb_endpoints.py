"""A PORT PER LOAD BALANCER (operator, 2026-12-04: "how to setup custom port on each new load balancer loaded? It should be doable").

Each load balancer may state its own listen `port` (fleet `load_balancers.<name>.port`, an int or `none`). A request
that arrives on that port is routed through THAT load balancer only (`resolve(..., lb=<name>)`): its task, its
servers, its `loose` order — never another load balancer's server, whatever the request names. A model only another
load balancer serves is refused naming that one (no cross-LB substitution), the way a protocol nobody here speaks is.

These pin the pure parts: the table's invariant (two load balancers never share a port) and the scoped resolver.
"""
from __future__ import annotations

import pytest

from vllm_lb.load_balancers import LOOSE, NAMED, Candidate, LoadBalancer, Server, Table, check, resolve

CHAT, STT = "chat", "transcription"


def table(*lbs: LoadBalancer, servers=(), models=()) -> Table:
    return Table({lb.name: lb for lb in lbs}, {s.name: s for s in servers}, frozenset(models))


def cand(server, *served, ready=True, live=None, protocols=None) -> Candidate:
    return Candidate(server, tuple(served), ready if live is None else live, ready, protocols)


MAIN = LoadBalancer("main", CHAT, True, (), (("pair",),), port=8020)
SIDE = LoadBalancer("side", CHAT, False, ("side-*",), (("node-b",),), port=8021)
EARS = LoadBalancer("ears", STT, True, (), (("stt",),), port=None)
PAIR = Server("pair", CHAT, "main", "big", frozenset({"big"}))
NODE_B = Server("node-b", CHAT, "side", "tiny", frozenset({"tiny"}))
STT_S = Server("stt", STT, "ears", "whisper", frozenset({"whisper"}))
T = table(MAIN, SIDE, EARS, servers=(PAIR, NODE_B, STT_S), models={"big", "tiny", "whisper"})
UP = [cand("pair", "big"), cand("node-b", "tiny"), cand("stt", "whisper")]


def got(route):
    return (route.kind, route.load_balancer, route.servers, route.error)


# ── the invariant ────────────────────────────────────────────────────────────

def test_a_port_is_stated_on_the_load_balancer_and_in_its_view():
    assert MAIN.port == 8020 and EARS.port is None
    assert MAIN.view()["port"] == 8020 and EARS.view()["port"] is None


def test_two_load_balancers_on_one_port_are_refused_naming_both():
    clash = LoadBalancer("side", CHAT, False, (), (("node-b",),), port=8020)
    with pytest.raises(ValueError, match=r"load_balancers\.side\.port 8020 is load balancer main's"):
        check(table(MAIN, clash, servers=(PAIR, NODE_B)))


def test_a_port_is_a_tcp_port():
    for bad in (0, 65536, -1, True, "8020"):
        with pytest.raises(ValueError, match=r"load_balancers\.main\.port"):
            check(table(LoadBalancer("main", CHAT, True, (), (("pair",),), port=bad), servers=(PAIR,)))


def test_load_balancers_with_no_port_never_clash():
    a = LoadBalancer("a", CHAT, True, (), (), port=None)
    b = LoadBalancer("b", STT, True, (), (), port=None)
    check(table(a, b))


# ── resolve, scoped to one load balancer ─────────────────────────────────────

def test_a_request_on_a_port_naming_no_model_walks_that_load_balancers_loose_order_not_the_default():
    assert got(resolve(T, UP, task=CHAT, model=None, lb="side")) == (LOOSE, "side", ("node-b",), "")
    assert got(resolve(T, UP, task=CHAT, model=None, lb="main")) == (LOOSE, "main", ("pair",), "")


def test_a_served_name_on_its_own_load_balancers_port_goes_there():
    assert got(resolve(T, UP, task=CHAT, model="tiny", lb="side")) == (NAMED, "side", ("node-b",), "")


def test_a_model_only_another_load_balancer_serves_is_refused_as_unknown_naming_no_other_load_balancer():
    """Security review (2026-12-04): a LAN client probing a load balancer's port must not learn the other load balancers
    or their ports. A model only another one serves is answered exactly as a model nobody serves — never relayed."""
    t = table(MAIN, SIDE, EARS, servers=(PAIR, NODE_B, STT_S), models={"big", "tiny", "whisper", "huge"})
    r = resolve(t, UP, task=CHAT, model="big", lb="side")
    nobody = resolve(t, UP, task=CHAT, model="huge", lb="side")
    assert (r.kind, r.servers, r.error) == (NAMED, (), "model_not_served")
    assert "main" not in r.message and "8020" not in r.message and "pair" not in r.message
    assert r.message == nobody.message.replace("'huge'", "'big'"), "word for word what a model nobody serves gets"
    assert "this endpoint" in r.message and "tiny" in r.message, "what it CAN name here: its own live models"


def test_a_name_another_load_balancer_claims_is_not_moved_there_from_a_port():
    # `side-x` is claimed by side; on main's port it is a name nothing of main knows → main's loose order
    assert got(resolve(T, UP, task=CHAT, model="side-x", lb="main")) == (LOOSE, "main", ("pair",), "")


def test_a_request_of_another_task_on_a_port_is_refused_naming_the_task_it_routes():
    r = resolve(T, UP, task=STT, model=None, lb="main")
    assert r.error == "task_not_served" and "routes chat" in r.message


def test_a_port_of_a_load_balancer_that_is_gone_is_refused():
    r = resolve(T, UP, task=CHAT, model=None, lb="nobody")
    assert r.error == "load_balancer_unknown" and "nobody" in r.message


def test_a_known_unserved_model_on_a_port_is_refused_not_walked():
    t = table(MAIN, SIDE, servers=(PAIR, NODE_B), models={"big", "tiny", "huge"})
    r = resolve(t, UP[:2], task=CHAT, model="huge", lb="main")
    assert r.error == "model_not_served"


def test_without_lb_resolve_is_unchanged_by_ports():
    assert got(resolve(T, UP, task=CHAT, model="big")) == (NAMED, "main", ("pair",), "")
    assert got(resolve(T, UP, task=CHAT, model=None)) == (LOOSE, "main", ("pair",), "")


# ── the fleet file: load_balancers.<name>.port, REQUIRED (an int, or `none`) ───────

from tests.fleet_files import ONE_HOST  # noqa: E402
from vllm_lb.fleet import parse_fleet  # noqa: E402

def test_the_shipped_fixture_states_its_port():
    assert "chat: {port: none, task: chat" in ONE_HOST


def test_a_fleet_states_each_load_balancers_port():
    f = parse_fleet(ONE_HOST.replace("{port: none, task", "{port: 8020, task"), "fleet.yml")
    assert f.load_balancers["chat"].port == 8020


def test_port_none_is_no_endpoint():
    assert parse_fleet(ONE_HOST, "fleet.yml").load_balancers["chat"].port is None


def test_a_load_balancer_stating_no_port_is_refused_naming_the_key_and_the_migration():
    with pytest.raises(ValueError, match=r"load_balancers\.chat takes .*port.*missing port.*migrate"):
        parse_fleet(ONE_HOST.replace("{port: none, task", "{task"), "fleet.yml")


@pytest.mark.parametrize("bad", ["'8020'", "0", "70000", "yes", "[8020]"])
def test_a_port_that_is_no_tcp_port_is_refused(bad):
    with pytest.raises(ValueError, match=r"load_balancers\.chat\.port"):
        parse_fleet(ONE_HOST.replace("{port: none, task", f"{{port: {bad}, task"), "fleet.yml")


# ── the routes: a port chosen when a load balancer is created, edited later, written to the fleet file ──────────────

from tests.fleet_files import PARALLEL  # noqa: E402
from vllm_lb.routes import RouteRefused, Routes  # noqa: E402


def _routes() -> Routes:
    return Routes.of_fleet(parse_fleet(PARALLEL, "fleet.yml"))


def test_a_new_load_balancer_takes_its_port_and_one_stating_none_has_no_endpoint():
    r = _routes().create({"name": "side", "task": "chat", "port": 8021})
    assert r.load_balancers["side"].port == 8021
    assert _routes().create({"name": "side", "task": "chat"}).load_balancers["side"].port is None
    assert _routes().create({"name": "side", "task": "chat", "port": None}).load_balancers["side"].port is None


def test_an_edit_sets_changes_and_clears_a_port_and_keeps_it_through_every_other_change():
    r = _routes().edit("chat", {"port": 8020})
    assert r.load_balancers["chat"].port == 8020
    r = r.edit("chat", {"names": ["claude-*"]}).detach("gui").attach("gui", {"load_balancer": "chat"})
    assert r.load_balancers["chat"].port == 8020, "every other change keeps the port"
    assert r.edit("chat", {"port": None}).load_balancers["chat"].port is None


def test_a_port_another_load_balancer_holds_is_refused_409_naming_it():
    r = _routes().edit("chat", {"port": 8020})
    with pytest.raises(RouteRefused) as e:
        r.create({"name": "side", "task": "chat", "port": 8020})
    assert e.value.status == 409 and "load balancer chat's" in str(e.value)


@pytest.mark.parametrize("bad", ["8020", 0, 70000, True, 80.5])
def test_a_port_that_is_no_tcp_port_is_refused_400(bad):
    with pytest.raises(RouteRefused) as e:
        _routes().edit("chat", {"port": bad})
    assert e.value.status == 400 and "port" in str(e.value)


def test_the_port_is_written_into_the_fleet_file_and_read_back():
    from vllm_lb.fleet_store import edit_text
    r = _routes().edit("chat", {"port": 8020}).create({"name": "side", "task": "chat", "default": False, "port": 8021})
    text = edit_text(PARALLEL, r.apply_to, "fleet.yml")
    again = parse_fleet(text, "fleet.yml").load_balancers
    assert (again["chat"].port, again["side"].port) == (8020, 8021)
    cleared = edit_text(text, r.edit("side", {"port": None}).apply_to, "fleet.yml")
    assert "port: none" in cleared and parse_fleet(cleared, "fleet.yml").load_balancers["side"].port is None


# ── the wiring (env): LB_LISTEN required; LB_ENDPOINT_PORTS / _BIND / _URLS; each port checked against them ────────

from tests.fleet_files import write  # noqa: E402
from tests.wiring import WIRING  # noqa: E402
from vllm_lb.config import Config  # noqa: E402


def _env(tmp_path, port="none", **over):
    env = {"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET": write(
        tmp_path, ONE_HOST.replace("{port: none, task", f"{{port: {port}, task")), "LB_FLEET_BACKUPS_KEEP": "5"}
    env.update(over)
    return {k: v for k, v in env.items() if v is not None}


def test_the_wiring_is_read(tmp_path):
    cfg = Config.from_env(_env(tmp_path, 8021))
    assert (cfg.listen_host, cfg.listen_port) == ("0.0.0.0", 8010)
    assert cfg.endpoint_ports == (8020, 8029) and cfg.endpoint_bind == "127.0.0.1"
    assert cfg.endpoint_urls == (("loopback", "http://127.0.0.1"), ("docker", "http://vllm-lb"))
    assert cfg.fleet.load_balancers["chat"].port == 8021


@pytest.mark.parametrize("name", list(WIRING))
def test_each_wiring_value_is_required_and_the_refusal_names_it(tmp_path, name):
    with pytest.raises(ValueError, match=f"{name} is required"):
        Config.from_env(_env(tmp_path, **{name: None}))
    with pytest.raises(ValueError, match=f"{name}"):
        Config.from_env(_env(tmp_path, **{name: "  "}))


@pytest.mark.parametrize("name, raw", [
    ("LB_LISTEN", "8010"), ("LB_LISTEN", "0.0.0.0:http"), ("LB_LISTEN", "0.0.0.0:70000"),
    ("LB_ENDPOINT_PORTS", "8020"), ("LB_ENDPOINT_PORTS", "8029-8020"), ("LB_ENDPOINT_PORTS", "8000-8019"),
    ("LB_ENDPOINT_PORTS", "8020-70000"),
    ("LB_ENDPOINT_BIND", "localhost"), ("LB_ENDPOINT_BIND", "127.0.0.1:8020"),
    ("LB_ENDPOINT_URLS", "http://127.0.0.1"), ("LB_ENDPOINT_URLS", "lan=ftp://10.0.0.2"),
    ("LB_ENDPOINT_URLS", "lan=http://10.0.0.2:8020"), ("LB_ENDPOINT_URLS", "lan=http://10.0.0.2/v1"),
    ("LB_ENDPOINT_URLS", "lan=http://a,lan=http://b"),
])
def test_a_wiring_value_that_says_nothing_usable_is_refused_naming_it(tmp_path, name, raw):
    with pytest.raises(ValueError, match=name):
        Config.from_env(_env(tmp_path, **{name: raw}))


def test_a_range_below_1024_is_refused_naming_the_floor(tmp_path):
    with pytest.raises(ValueError, match=r"LB_ENDPOINT_PORTS='1000-1010' reaches below 1024"):
        Config.from_env(_env(tmp_path, LB_ENDPOINT_PORTS="1000-1010"))


@pytest.mark.parametrize("port, why", [
    (8030, r"load_balancers\.chat\.port 8030 is outside LB_ENDPOINT_PORTS \(8020-8029\)"),
    (8010, r"load_balancers\.chat\.port 8010 is outside"),
])
def test_a_load_balancer_port_outside_the_published_range_is_refused(tmp_path, port, why):
    with pytest.raises(ValueError, match=why):
        Config.from_env(_env(tmp_path, port))


def test_the_main_port_inside_the_range_is_refused_naming_both(tmp_path):
    with pytest.raises(ValueError, match=r"LB_ENDPOINT_PORTS 8000-8029 holds LB_LISTEN's port 8010"):
        Config.from_env(_env(tmp_path, LB_ENDPOINT_PORTS="8000-8029"))


def test_the_hardware_port_is_never_a_load_balancers(tmp_path):
    with pytest.raises(ValueError, match=r"load_balancers\.chat\.port 8021 is LB_HW_PORT's"):
        Config.from_env(_env(tmp_path, 8021, LB_HW_PORT="8021"))


def test_the_live_fleet_swap_checks_the_ports_against_the_same_wiring(tmp_path):
    cfg = Config.from_env(_env(tmp_path))
    out = parse_fleet(ONE_HOST.replace("{port: none, task", "{port: 9000, task"), "fleet.yml")
    with pytest.raises(ValueError, match=r"load_balancers\.chat\.port 9000 is outside LB_ENDPOINT_PORTS"):
        cfg.with_fleet(out)


def test_a_config_built_by_hand_states_its_listener_and_endpoint_bind():
    """No class default stands in for a deployment's main listener or its endpoint address (review 2026-12-04)."""
    with pytest.raises(TypeError, match="listen_host.*listen_port.*endpoint_bind"):
        Config()
