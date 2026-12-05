"""PROTOCOLS — a server answers the API families its BUILD implements, and is never sent another
(docs/design/load-balancers.md §5; vllm_lb/protocols.py).

Found live 2026-12-02: a one-box TensorFold node on the Python 0.6.6 build was chosen for Claude Code's `/v1/messages`
turns and answered the engine's bare 404. A build's protocols are a sourced fact of the image matrix; a one-host
server's image is the fleet's own, so its fleet entry states them; a request naming a model only servers of another
protocol serve is refused 400 naming the path that works.
"""
from __future__ import annotations

from tests.error_word import code_of, said

import http.client
import json
from dataclasses import replace

import pytest

from tests.fleet_files import PARALLEL, write
from tests.test_parallel_clusters import HELD, _posts, two_live  # noqa: F401 (fixture)
from vllm_lb import protocols
from vllm_lb.catalog import ModelCatalog
from vllm_lb.config import Config
from vllm_lb.fleet import parse_fleet
from vllm_lb.images import IMAGES_DIR, build_of, images, load_images
from vllm_lb.models_view import models_payload
from vllm_lb import router
from vllm_lb.router import candidates, choose, elsewhere, protocols_of, route
from vllm_lb.state import CLUSTER, VLLM, Backend, Snapshot
from tests.wiring import WIRING

CHAT_BOTH = ["anthropic_messages", "openai_chat"]


# ── the words ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("path, protocol", [
    ("/v1/messages", "anthropic_messages"), ("/v1/messages?beta=true", "anthropic_messages"),
    ("/v1/messages/count_tokens", "anthropic_messages"), ("/v1/chat/completions", "openai_chat"),
    ("/v1/audio/transcriptions", "openai_transcriptions"), ("/v1/audio/translations", "openai_transcriptions"),
    ("/v1/completions", None), ("/v1/embeddings", None),
])
def test_a_path_speaks_one_protocol_or_none(path, protocol):
    assert protocols.of_path(path) == protocol


def test_a_server_with_nothing_stated_and_a_path_of_no_protocol_are_not_filtered():
    assert protocols.speaks(None, "anthropic_messages") and protocols.speaks(("openai_chat",), None)
    assert protocols.speaks(("openai_chat",), "openai_chat") and not protocols.speaks(("openai_chat",), "anthropic_messages")


# ── the fact: every build of the matrix states it, sourced ─────────────────────────────

def test_every_build_states_its_protocols_with_a_source():
    for engine, matrix in images().items():
        for b in matrix.builds.values():
            assert b.protocols.known and b.protocols.value, (engine, b.name)
            assert set(b.protocols.value) <= set(protocols.PROTOCOLS), (engine, b.name)
            assert b.protocols.source.strip(), (engine, b.name)


def test_tensorfolds_python_build_answers_openai_chat_only_its_native_builds_anthropic_too():
    assert build_of("tensorfold", "py066").protocols.value == ("openai_chat",)
    for build in ("native", "inkling2"):
        assert set(build_of("tensorfold", build).protocols.value) == set(CHAT_BOTH), build


GOOD = (IMAGES_DIR / "sglang.yml").read_text()


@pytest.mark.parametrize("broken, says", [
    (GOOD.replace(", protocols: {", ", protocolz: {", 1), "protocols"),
    (GOOD.replace("value: [anthropic_messages, openai_chat]", "value: [anthropic_messages, soap]", 1), "soap"),
    (GOOD.replace("value: [anthropic_messages, openai_chat]", "value: []", 1), "protocols"),
])
def test_a_build_without_its_protocols_is_refused_naming_file_and_value(tmp_path, broken, says):
    assert broken != GOOD
    (tmp_path / "sglang.yml").write_text(broken)
    with pytest.raises(ValueError) as e:
        load_images(tmp_path)
    assert "sglang.yml" in str(e.value) and says in str(e.value)


# ── the fleet: a one-host server's image is the fleet's, so the fleet states what it answers ────────────────

def test_a_one_host_server_states_its_protocols():
    assert dict(parse_fleet(PARALLEL, "fleet.yml").servers["gui"].protocols) == {
        "qwen3.8-27b-nvidia-nvfp4": tuple(CHAT_BOTH)}


def test_a_server_the_lb_launches_from_the_matrix_states_none():
    assert parse_fleet(PARALLEL, "fleet.yml").servers["pair"].protocols is None
    with pytest.raises(ValueError, match="protocols.*image matrix"):
        parse_fleet(PARALLEL.replace("    control: ssh\n", "    control: ssh\n    protocols: [openai_chat]\n"), "fleet.yml")


def test_a_one_host_server_without_protocols_is_refused_naming_the_line_to_add():
    with pytest.raises(ValueError) as e:
        parse_fleet(PARALLEL.replace("    protocols: [anthropic_messages, openai_chat]\n", ""), "fleet.yml")
    assert "servers.gui" in str(e.value) and "protocols" in str(e.value) and "openai_chat" in str(e.value)


@pytest.mark.parametrize("value, says", [
    ("[openai_chat, openai_chat]", "each once"), ("[soap]", "soap"), ("openai_chat", "must list"),
    ("[openai_transcriptions]", "no chat protocol"), ("{mai-ui-2b: [openai_chat]}", "mai-ui-2b"),
    ("{}", "qwen3.8-27b-nvidia-nvfp4"),
])
def test_bad_protocols_are_refused_naming_the_value(value, says):
    with pytest.raises(ValueError) as e:
        parse_fleet(PARALLEL.replace("protocols: [anthropic_messages, openai_chat]", f"protocols: {value}"), "fleet.yml")
    assert "servers.gui.protocols" in str(e.value) and says in str(e.value), str(e.value)


def test_protocols_may_be_stated_per_model_where_the_images_differ():
    per_row = PARALLEL.replace("protocols: [anthropic_messages, openai_chat]",
                               "protocols: {qwen3.8-27b-nvidia-nvfp4: [openai_chat]}")
    assert dict(parse_fleet(per_row, "fleet.yml").servers["gui"].protocols) == {
        "qwen3.8-27b-nvidia-nvfp4": ("openai_chat",)}


# ── the router: what each backend answers, and who is a candidate ───────────────────────────

def _cfg(tmp_path, text=PARALLEL) -> Config:
    return replace(Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, text),
                                    "LB_SERVER_STATE": str(tmp_path / "c.json")}), broker_enabled=False)


OPENAI_ONLY = PARALLEL.replace("protocols: [anthropic_messages, openai_chat]", "protocols: [openai_chat]")
PAIR_HEAD = Backend(kind=CLUSTER, url="http://192.0.2.10:8100", live=True, served_models=("A",), depth_known=True,
                    cluster="pair", max_model_len=131072)
GUI_HEAD = Backend(kind=CLUSTER, url="http://198.51.100.20:8000", live=True, served_models=("B",), depth_known=True,
                   cluster="gui", max_model_len=131072)


def _snap(*backends, views=None) -> Snapshot:
    views = views or {b.cluster: dict(HELD) for b in backends if b.cluster}
    return Snapshot(now=100.0, backends=list(backends), leases=[], last_request_at=None, last_pressure_at=None,
                    db_ok=True, extra={"clusters": views})


def test_a_one_host_servers_protocols_are_its_fleets(tmp_path):
    cfg = _cfg(tmp_path, OPENAI_ONLY)
    assert protocols_of(GUI_HEAD, _snap(GUI_HEAD), cfg, None) == ("openai_chat",)


def test_a_launched_servers_protocols_are_its_running_builds(tmp_path):
    """The pair's Start named a catalog row; that row's recipe names the build; the build states the protocols."""
    cfg, catalog = _cfg(tmp_path), ModelCatalog.load()
    view = {**HELD, "effective": {"model_choice": "qwen3.8-flash-next-tensorfold-mlx-mtp"}}
    assert protocols_of(PAIR_HEAD, _snap(PAIR_HEAD, views={"pair": view}), cfg, catalog) == ("openai_chat",)
    view = {**HELD, "effective": {"model_choice": "qwen3.8-flash-next-tensorfold-nvfp4"}}
    assert set(protocols_of(PAIR_HEAD, _snap(PAIR_HEAD, views={"pair": view}), cfg, catalog)) == set(CHAT_BOTH)


def test_a_server_nothing_is_launched_on_or_no_fleet_names_states_nothing(tmp_path):
    cfg = _cfg(tmp_path)
    assert protocols_of(PAIR_HEAD, _snap(PAIR_HEAD), cfg, ModelCatalog.load()) is None
    assert protocols_of(replace(PAIR_HEAD, cluster=None), _snap(PAIR_HEAD), Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind=""), None) is None


def test_a_classic_servers_protocols_are_the_classic_builds(tmp_path):
    classic = Backend(kind=VLLM, url="http://192.0.2.10:8000", host_label="node-1-gpu", box="node-1", live=True, max_model_len=131072)
    assert set(protocols_of(classic, _snap(classic), _cfg(tmp_path), ModelCatalog.load())) == set(CHAT_BOTH)


def test_a_server_that_does_not_speak_the_requests_protocol_is_no_candidate(tmp_path):
    cfg = _cfg(tmp_path, OPENAI_ONLY)
    snap = _snap(PAIR_HEAD, GUI_HEAD)
    assert choose(snap, cfg, model="B", protocol="openai_chat").url == GUI_HEAD.url
    assert choose(snap, cfg, model="B", protocol="anthropic_messages", exact=True) is None
    assert choose(snap, cfg, model="B", protocol=None).url == GUI_HEAD.url, "a path of no protocol is not filtered"


# ── the gateway: refused naming the path that works; never relayed to be 404ed ──────────────────────

def _call(proxy, path, body):
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=20)
    conn.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    return r.status, json.loads(r.read() or b"{}")


@pytest.fixture
def openai_only_gui(two_live, monkeypatch):
    """`two_live` with gui (serving B) stating openai_chat alone, as the fleet file would."""
    proxy, hub, a, b, post = two_live
    fleet = proxy.cfg.fleet
    gui = replace(fleet.servers["gui"], protocols={"qwen3.8-27b-nvidia-nvfp4": ("openai_chat",)})
    object.__setattr__(fleet, "servers", {**fleet.servers, "gui": gui})
    return proxy, hub, a, b


def test_an_anthropic_turn_naming_a_model_only_an_openai_server_serves_is_refused_400(openai_only_gui):
    proxy, _, a, b = openai_only_gui
    status, body = _call(proxy, "/v1/messages", {"model": "B", "max_tokens": 1})
    assert status == 400 and code_of(body) == "protocol_not_served", body
    said = body["error"]["message"]
    assert "gui" in said and "/v1/messages" in said and "/v1/chat/completions" in said, said
    assert _posts(b) == [] and _posts(a) == [], "refused before any engine: never relayed to be 404ed, never moved"


def test_the_same_model_is_served_on_the_path_its_server_answers(openai_only_gui):
    proxy, _, _, b = openai_only_gui
    status, _ = _call(proxy, "/v1/chat/completions", {"model": "B", "messages": []})
    assert status == 200 and [p["model"] for p in _posts(b)] == ["B"]


def test_a_server_speaking_both_still_takes_the_anthropic_turn(two_live):
    _, _, _, b, post = two_live
    assert post("B")[0] == 200 and len(_posts(b)) == 1


def test_v1_models_says_what_each_model_answers(openai_only_gui):
    proxy, hub, _, _ = openai_only_gui
    listed = {m["id"]: m for m in models_payload(hub.snapshot(), proxy.cfg, proxy.catalog)["data"]}
    assert listed["B"]["protocols"] == ["openai_chat"]
    assert listed["A"]["protocols"] is None, "nothing is launched on the pair in this run: nothing states it"


def test_status_says_each_servers_protocols(openai_only_gui):
    proxy, _, _, _ = openai_only_gui
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=20)
    conn.request("GET", "/lb/status")
    status = json.loads(conn.getresponse().read())
    assert status["servers"]["gui"]["protocols"] == ["openai_chat"] and status["servers"]["pair"]["protocols"] is None


# ── review fixes: no stand-in protocol, one name resolution, the refusal's words, the 503's, one table ──────

ROW = "qwen3.8-27b-nvidia-nvfp4"
OTHER_ROW = "mai-ui-2b"


def _per_model(cfg, **stated):
    """`cfg` with gui offering TWO models and stating its protocols PER MODEL (the mapping form): `ROW`'s and the
    other row's differ."""
    from vllm_lb.fleet import ClusterModel
    fleet = cfg.fleet
    other = ClusterModel(ModelCatalog.load().get(OTHER_ROW), None)
    gui = replace(fleet.servers["gui"], choices=(fleet.servers["gui"].model, other),
                  protocols={ROW: ("openai_chat",), OTHER_ROW: tuple(CHAT_BOTH), **stated})
    object.__setattr__(fleet, "servers", {**fleet.servers, "gui": gui})
    return cfg


def test_a_server_stating_protocols_per_model_and_serving_a_name_of_none_states_no_protocol(tmp_path):
    """No stand-in: the declared model's protocols are not what an unrecognised running model answers."""
    cfg, served = _per_model(_cfg(tmp_path)), ModelCatalog.load().get(ROW).served_name
    assert protocols_of(GUI_HEAD, _snap(GUI_HEAD), cfg, None) == (), "serving `B`, which is neither row"
    assert protocols_of(replace(GUI_HEAD, served_models=(served,)), _snap(GUI_HEAD), cfg, None) == ("openai_chat",)
    down = replace(GUI_HEAD, live=False, served_models=())
    assert protocols_of(down, _snap(down), cfg, None) == ("openai_chat",), "down: what its Start launches"
    refused = route(_snap(PAIR_HEAD, GUI_HEAD), cfg, model="B", protocol="openai_chat")
    assert refused.error == "protocol_not_served" and "states no protocol for the model it serves now" in refused.message
    assert choose(_snap(PAIR_HEAD, GUI_HEAD), cfg, model="B", protocol="openai_chat") is None


def test_the_catalog_id_and_the_served_name_resolve_the_same(tmp_path):
    cfg, catalog = _cfg(tmp_path, OPENAI_ONLY), ModelCatalog.load()
    head = replace(GUI_HEAD, served_models=(catalog.get(ROW).served_name,))
    snap = _snap(PAIR_HEAD, head)
    assert [c.rows for c in candidates(snap, cfg, catalog) if c.server == "gui"] == [(ROW,)]
    for name in (ROW, head.served_models[0]):
        refused = route(snap, cfg, model=name, protocol="anthropic_messages", catalog=catalog)
        assert (refused.error, refused.servers) == ("protocol_not_served", ()), name
        assert route(snap, cfg, model=name, protocol="openai_chat", catalog=catalog).servers == ("gui",), name


def test_live_elsewhere_names_only_what_answers_the_requests_protocol(tmp_path):
    cfg = _cfg(tmp_path, OPENAI_ONLY)
    snap = _snap(GUI_HEAD)
    found = route(snap, cfg, protocol="anthropic_messages")
    assert elsewhere(snap, cfg, found, protocol="anthropic_messages") == []
    assert elsewhere(snap, cfg, found, protocol="openai_chat") == [("B (server gui)", "chat")]


def test_the_routing_table_is_built_once_per_config(tmp_path, monkeypatch):
    cfg, catalog, built = _cfg(tmp_path), ModelCatalog.load(), []
    real = router.routing_servers
    monkeypatch.setattr(router, "routing_servers", lambda *a, **k: built.append(1) or real(*a, **k))
    snap = _snap(PAIR_HEAD, GUI_HEAD)
    for model in ("A", "B", None):
        route(snap, cfg, model=model, catalog=catalog)
        choose(snap, cfg, model=model, catalog=catalog)
    assert len(built) == 1, "the config's part of the table is built once, not per routing question"
    route(snap, replace(cfg, retry_after_s=cfg.retry_after_s + 1), catalog=catalog)
    assert len(built) == 2, "another Config is another table"


def test_a_hand_built_configs_table_gains_only_the_snapshots_stray_backends(monkeypatch):
    cfg, built = Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind=""), []
    real = router.derived
    monkeypatch.setattr(router, "derived", lambda *a, **k: built.append(1) or real(*a, **k))
    stray = replace(PAIR_HEAD, cluster="stray")
    assert route(_snap(stray), cfg, model="A").servers == ("stray",)
    assert route(_snap(), cfg).servers == () and route(_snap(), cfg).servers == ()
    assert len(built) == 2, "one table of the Config alone, one more for the snapshot naming a stray backend"


@pytest.fixture
def gui_serving_its_row(openai_only_gui):
    """`openai_only_gui`, its head listing the catalog row's own served name (as a real node does)."""
    proxy, hub, a, b = openai_only_gui
    served = proxy.catalog.get(ROW).served_name
    hub.update_backend(b.url, live=True, served_models=(served,), max_model_len=131072, depth_known=True)
    return proxy, hub, a, b, served


def test_an_anthropic_turn_naming_the_catalog_id_is_refused_400_like_the_served_name(gui_serving_its_row):
    proxy, _, a, b, served = gui_serving_its_row
    for name in (ROW, served):
        status, body = _call(proxy, "/v1/messages", {"model": name, "max_tokens": 1})
        assert status == 400 and code_of(body) == "protocol_not_served", (name, status, body)
        assert "gui (build vllm/vllm-openai@sha256:" in body["error"]["message"], body
    assert _posts(b) == [] and _posts(a) == []


def test_the_refusal_quotes_the_path_that_was_refused(gui_serving_its_row):
    proxy, *_ = gui_serving_its_row
    status, body = _call(proxy, "/v1/messages/count_tokens?beta=true", {"model": ROW, "messages": []})
    assert status == 400 and "(/v1/messages/count_tokens)" in body["error"]["message"], body
    assert "has no /v1/messages/count_tokens;" in body["error"]["message"], body


def test_a_loose_anthropic_turn_with_only_an_openai_server_live_is_not_told_to_name_its_model(openai_only_gui):
    """The pair off, the OpenAI-only node live: the 503 says it is live but not over this protocol — never "live
    elsewhere: B (name that model to use it)", which would be refused 400."""
    proxy, hub, a, b = openai_only_gui
    hub.update_backend(a.url, live=False)
    hub.set_cluster({**hub.cluster_views["pair"], "held": False, "state": "off", "desired": {"mode": "classic"}}, "pair")
    status, body = _call(proxy, "/v1/messages", {"model": "claude-anything", "max_tokens": 1})
    said = body["error"]["message"]
    assert status == 503 and "live elsewhere" not in said and "name that model" not in said, body
    assert "live but not answering anthropic_messages (/v1/messages): gui" in said, body
    status, body = _call(proxy, "/v1/chat/completions", {"model": "gpt-anything", "messages": []})
    said = body["error"]["message"]
    assert status == 503 and "live on chat by name only: B (server gui)" in said and "elsewhere" not in said, body


# ── a variant ref reaches only a server running that variant ───────────────────────────

def test_a_variant_ref_is_no_name_of_a_server_running_the_base_weights(tmp_path):
    """gui declares and runs the ORIGINAL `ROW`; `ROW@uncensored` names other weights — never gui's."""
    cfg, catalog = _cfg(tmp_path), ModelCatalog.load()
    head = replace(GUI_HEAD, served_models=(catalog.get(ROW).served_name,))
    snap = _snap(PAIR_HEAD, head)
    assert [c.rows for c in candidates(snap, cfg, catalog) if c.server == "gui"] == [(ROW,)]
    found = route(snap, cfg, model=f"{ROW}@uncensored", protocol="openai_chat", catalog=catalog)
    assert "gui" not in found.servers, found
    assert (found.error, found.servers) == ("model_not_served", ()), "nobody runs that variant: refused, never relayed"
    assert choose(snap, cfg, model=f"{ROW}@uncensored", protocol="openai_chat", catalog=catalog) is None
    assert route(snap, cfg, model=ROW, protocol="openai_chat", catalog=catalog).servers == ("gui",)


def test_a_server_declaring_both_variants_answers_to_the_one_its_launch_named_and_to_neither_unknown(tmp_path):
    from vllm_lb.fleet import ClusterModel
    cfg, catalog = _cfg(tmp_path), ModelCatalog.load()
    gui = cfg.fleet.servers["gui"]
    twin = ClusterModel(gui.model.spec, "uncensored")
    object.__setattr__(cfg.fleet, "servers", {**cfg.fleet.servers, "gui": replace(gui, choices=(gui.model, twin))})
    head = replace(GUI_HEAD, served_models=(catalog.get(ROW).served_name,))
    rows = lambda view: [c.rows for c in candidates(_snap(head, views={"gui": view}), cfg, catalog)][0]  # noqa: E731
    assert rows({**HELD, "effective": {"model_choice": ROW, "uncensored": True}}) == (f"{ROW}@uncensored",)
    assert rows({**HELD, "effective": {"model_choice": ROW, "uncensored": False}}) == (ROW,), "no variant = the base"
    assert rows(dict(HELD)) == (), "which variant runs is unknown: neither ref is its name"
    snap = _snap(PAIR_HEAD, head)                                    # no launch known
    assert [c.unknown for c in candidates(snap, cfg, catalog) if c.server == "gui"] == [(ROW,)]
    for name in (ROW, f"{ROW}@uncensored"):
        refused = route(snap, cfg, model=name, protocol="openai_chat", catalog=catalog)
        assert (refused.error, refused.servers) == ("model_not_served", ()), (name, refused)
        assert f"gui runs an unknown variant of {ROW}" in refused.message, refused.message
    assert route(snap, cfg, model=head.served_models[0], protocol="openai_chat", catalog=catalog).servers == ("gui",), \
        "its served name is still its own"


def _twin_only(cfg, **over):
    """`cfg` with gui declaring ONE model, the uncensored twin of `ROW` (as a node the fleet file gives one ref)."""
    from vllm_lb.fleet import ClusterModel
    gui = cfg.fleet.servers["gui"]
    twin = ClusterModel(gui.model.spec, "uncensored")
    object.__setattr__(cfg.fleet, "servers", {**cfg.fleet.servers,
                                               "gui": replace(gui, model=twin, choices=(twin,), **over)})
    return cfg


def test_the_one_ref_a_server_declares_is_its_name_whatever_its_engine_lists(tmp_path):
    """gui declares `ROW@uncensored` alone and its engine lists a name of its own: the ref is gui's — refused 400 on
    a path gui does not answer, like its served name; never a 503 for a name nobody knows."""
    cfg, catalog = _twin_only(_cfg(tmp_path), protocols={ROW: ("openai_chat",)}), ModelCatalog.load()
    snap, ref = _snap(PAIR_HEAD, GUI_HEAD), f"{ROW}@uncensored"       # GUI_HEAD lists `B`
    assert [c.rows for c in candidates(snap, cfg, catalog) if c.server == "gui"] == [(ref,)]
    for path in ("/v1/messages", "/v1/messages/count_tokens"):
        refused = route(snap, cfg, model=ref, protocol="anthropic_messages", path=path, catalog=catalog)
        assert refused.error == "protocol_not_served" and "gui" in refused.message, refused
    assert route(snap, cfg, model=ref, protocol="openai_chat", catalog=catalog).servers == ("gui",)


def test_a_ref_with_no_variant_is_the_base_weights_never_a_server_running_the_twin(tmp_path):
    from vllm_lb.router import cluster_models
    cfg, catalog = _twin_only(_cfg(tmp_path)), ModelCatalog.load()
    head = replace(GUI_HEAD, served_models=(catalog.get(ROW).served_name,))
    found = route(_snap(PAIR_HEAD, head), cfg, model=ROW, protocol="openai_chat", catalog=catalog)
    assert "gui" not in found.servers, found
    assert ROW not in cluster_models(cfg, catalog, "gui") and f"{ROW}@uncensored" in cluster_models(cfg, catalog, "gui")


# ── a name the catalog knows is served as named or refused; a launch in flight is waited for ──────────

def test_a_name_the_catalog_knows_never_goes_loose_whoever_can_or_cannot_run_it(tmp_path):
    """The pair serves `A`, gui its declared row: every OTHER name of the catalog — a row's id, its served name, a
    variant of it, with a checkpoint or without — is refused naming who can run it, or that nobody of this fleet
    can; never answered by the default's server under what it runs. Only a name nothing knows goes loose."""
    from vllm_lb.fleet import variant_refs
    cfg, catalog = _cfg(tmp_path), ModelCatalog.load()
    row = catalog.get(ROW)
    snap = _snap(PAIR_HEAD, replace(GUI_HEAD, served_models=(row.served_name,)))
    assert len(catalog.specs) > 3 and any(not variant_refs(s) for s in catalog.specs)
    said = {}
    for spec in catalog.specs:
        for name in (spec.id, spec.served_name, f"{spec.id}@uncensored", f"{spec.id}@nope"):
            found = route(snap, cfg, model=name, protocol="openai_chat", catalog=catalog)
            if name in (ROW, row.served_name):
                assert found.servers == ("gui",), (name, found)
                continue
            assert (found.error, found.servers) == ("model_not_served", ()), (name, found)
            said[name] = found.message
            assert any(w in found.message for w in ("can run it; start it", "no server of this fleet can run it",
                                                    "serves it once it is up (a classic server",
                                                    "checkpoint (the catalog knows no such weights)")), found
    assert any("no server of this fleet can run it" in m for m in said.values()), "a row this fleet cannot launch"
    bare = next(s for s in catalog.specs if not variant_refs(s))
    assert f"{bare.id} has no uncensored checkpoint" in said[f"{bare.id}@uncensored"], said[f"{bare.id}@uncensored"]
    assert f"{bare.id} has no nope checkpoint" in said[f"{bare.id}@nope"]
    for name in ("claude-anything", "nonsense", None):
        loose = route(snap, cfg, model=name, protocol="openai_chat", catalog=catalog)
        assert (loose.error, "pair" in loose.servers) == ("", True), (name, loose)


@pytest.mark.parametrize("stale", [False, True])
@pytest.mark.parametrize("wish", ["desired", "effective"])
def test_a_server_whose_launch_of_a_model_is_in_flight_is_waited_for_by_that_model_only(tmp_path, stale, wish):
    """The pair is down and its Start is bringing up X (a model switch): a turn naming X — by id or served name —
    is the pair's and waits for it, whether the pair lists nothing or still lists the model it ran before; a turn
    naming that old model, X's twin, or another model the pair can run is refused, never waited onto X."""
    from vllm_lb.catalog import CLUSTER_MODE
    from vllm_lb.fleet import variant_refs
    cfg, catalog = _cfg(tmp_path), ModelCatalog.load()
    x, old = [s for s in catalog.for_mode(CLUSTER_MODE) if variant_refs(s)][:1] + [
        s for s in catalog.for_mode(CLUSTER_MODE) if not variant_refs(s)][:1]
    launch = {"model_choice": x.id, "uncensored": False}
    view = {"configured": True, "held": False, "state": "starting",
            **({"desired": {"mode": CLUSTER_MODE, **launch}, "effective": None} if wish == "desired"
               else {"effective": launch})}
    head = replace(PAIR_HEAD, live=False, served_models=(old.served_name,) if stale else ())
    snap = _snap(head, GUI_HEAD, views={"pair": view, "gui": dict(HELD)})
    for name in (x.id, x.served_name):
        found = route(snap, cfg, model=name, protocol="openai_chat", catalog=catalog)
        assert (found.error, found.servers) == ("", ("pair",)), (name, found)
    for name in (f"{x.id}@uncensored", old.id, old.served_name):
        found = route(snap, cfg, model=name, protocol="openai_chat", catalog=catalog)
        assert (found.error, found.servers) == ("model_not_served", ()), (name, found)
        assert "pair can run it; start it" in found.message, found
    twin = {**view, **{wish: {**(view[wish] or {}), "uncensored": True}}}
    snap = _snap(head, GUI_HEAD, views={"pair": twin, "gui": dict(HELD)})
    assert route(snap, cfg, model=f"{x.id}@uncensored", protocol="openai_chat", catalog=catalog).servers == ("pair",)
    assert route(snap, cfg, model=x.id, protocol="openai_chat", catalog=catalog).error == "model_not_served"


def test_a_switch_wanted_while_the_server_still_serves_the_old_model_is_a_launch_in_flight(tmp_path):
    """The pair still answers Y and the operator has switched it to X (the drain): a turn naming X is the pair's
    and WAITS for X — never refused, never sent to the pair while it answers as Y; Y's names go to it until it stops."""
    from vllm_lb.catalog import CLUSTER_MODE
    from vllm_lb.fleet import variant_refs
    from vllm_lb.load_balancers import NAMED
    cfg, catalog = _cfg(tmp_path), ModelCatalog.load()
    x, y = [s for s in catalog.for_mode(CLUSTER_MODE) if variant_refs(s)][:1] + [
        s for s in catalog.for_mode(CLUSTER_MODE) if not variant_refs(s)][:1]
    head = replace(PAIR_HEAD, served_models=(y.served_name,))
    view = {**HELD, "state": "draining", "effective": {"model_choice": y.id, "uncensored": False},
            "desired": {"mode": CLUSTER_MODE, "model_choice": x.id, "uncensored": False}}
    snap = _snap(head, GUI_HEAD, views={"pair": view, "gui": dict(HELD)})
    for name in (x.id, x.served_name):
        found = route(snap, cfg, model=name, protocol="openai_chat", catalog=catalog)
        assert (found.kind, found.error, found.servers, found.waiting) == (NAMED, "", ("pair",), True), (name, found)
        assert choose(snap, cfg, model=name, protocol="openai_chat", catalog=catalog) is None, "never sent to Y"
    for name in (y.id, y.served_name):
        found = route(snap, cfg, model=name, protocol="openai_chat", catalog=catalog)
        assert (found.error, found.servers, found.waiting) == ("", ("pair",), False), (name, found)
        assert choose(snap, cfg, model=name, protocol="openai_chat", catalog=catalog).cluster == "pair"
    assert route(snap, cfg, model=f"{x.id}@uncensored", protocol="openai_chat", catalog=catalog).error == "model_not_served"
    same = {**view, "desired": {"mode": CLUSTER_MODE, "model_choice": y.id, "uncensored": False}}
    snap = _snap(head, GUI_HEAD, views={"pair": same, "gui": dict(HELD)})
    assert route(snap, cfg, model=y.id, protocol="openai_chat", catalog=catalog).waiting is False, "no switch wanted"


# ── the fleet's opt-in: translate: [anthropic_messages] (messages_via_chat.py) ──────────────────────────

VIA = protocols.ANTHROPIC_MESSAGES_VIA_OPENAI_CHAT
TF_TEXT = PARALLEL.replace("protocols: [anthropic_messages, openai_chat]",
                           "protocols: [openai_chat]\n    translate: [anthropic_messages]")


def test_a_translation_is_never_a_builds_or_a_fleets_protocols_fact():
    with pytest.raises(ValueError, match="translate"):
        protocols.read("x", ["openai_chat", VIA], "chat")
    assert VIA not in protocols.OF_TASK["chat"] and protocols.TRANSLATED == ("anthropic_messages",)


def test_a_server_opted_in_by_the_fleet_translates():
    gui = parse_fleet(TF_TEXT, "fleet.yml").servers["gui"]
    assert gui.translate == ("anthropic_messages",)
    assert dict(gui.protocols) == {"qwen3.8-27b-nvidia-nvfp4": ("openai_chat",)}, "its facts are unchanged"
    assert parse_fleet(PARALLEL, "fleet.yml").servers["gui"].translate == ()


@pytest.mark.parametrize("text, says", [
    (PARALLEL.replace("protocols: [anthropic_messages, openai_chat]",
                      "protocols: [anthropic_messages]\n    translate: [anthropic_messages]"), "no openai_chat"),
    (PARALLEL.replace("protocols: [anthropic_messages, openai_chat]",
                      "protocols: [anthropic_messages, openai_chat]\n    translate: [anthropic_messages]"),
     "answers anthropic_messages itself"),
    (PARALLEL.replace("protocols: [anthropic_messages, openai_chat]",
                      "protocols: [openai_chat]\n    translate: [openai_transcriptions]"), "is not translated"),
    (PARALLEL.replace("protocols: [anthropic_messages, openai_chat]",
                      "protocols: [openai_chat]\n    translate: anthropic_messages"), "must list"),
    (PARALLEL.replace("    control: ssh\n", "    control: ssh\n    translate: [anthropic_messages]\n", 1),
     "unknown at load"),
])
def test_an_opt_in_the_servers_protocols_cannot_take_is_refused_at_load(text, says):
    assert text != PARALLEL
    with pytest.raises(ValueError) as e:
        parse_fleet(text, "fleet.yml")
    assert ".translate" in str(e.value) and says in str(e.value), str(e.value)


def test_an_opted_in_server_takes_anthropic_turns_named_and_loose(tmp_path):
    cfg = _cfg(tmp_path, TF_TEXT)
    snap = _snap(PAIR_HEAD, GUI_HEAD)
    assert protocols_of(GUI_HEAD, snap, cfg, None) == ("openai_chat", VIA)
    assert choose(snap, cfg, model="B", protocol="anthropic_messages", exact=True).url == GUI_HEAD.url
    loose = route(snap, cfg, protocol="anthropic_messages")
    assert "gui" in loose.servers or loose.error == "", loose
    cfg_off = _cfg(tmp_path, OPENAI_ONLY)
    assert choose(snap, cfg_off, model="B", protocol="anthropic_messages", exact=True) is None, "not opted in"


def test_translation_and_speaks():
    stated = ("openai_chat", VIA)
    assert protocols.speaks(stated, "anthropic_messages") and protocols.translation(stated, "anthropic_messages") == \
        "openai_chat"
    assert protocols.translation(stated, "openai_chat") is None
    assert protocols.translation(("anthropic_messages", "openai_chat"), "anthropic_messages") is None
    assert protocols.translation(None, "anthropic_messages") is None
    assert protocols.effective(("openai_chat",), ("anthropic_messages",)) == ("openai_chat", VIA)
    assert protocols.effective(("openai_chat",), ()) == ("openai_chat",)
    assert protocols.effective(None, ("anthropic_messages",)) is None


def test_the_refusal_names_a_translated_servers_paths_too():
    said = protocols.refusal("M", "openai_transcriptions", {"tf": (("openai_chat", VIA), "tensorfold mia27b")})
    assert "tf (build tensorfold mia27b) answers openai_chat (/v1/chat/completions), " \
           "anthropic_messages_via_openai_chat (/v1/messages, translated to /v1/chat/completions)" in said, said


def test_the_27b_tensorfold_build_states_its_facts_only():
    assert build_of("tensorfold", "mia27b").protocols.value == ("openai_chat",)
