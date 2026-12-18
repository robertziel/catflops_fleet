"""DECISION NODES — the third task: a model that answers POST /v1/systemone with a probability per option
and no text (NVIDIA Nemotron 3.5 Decision 8B).

  * TASK `decision` (catalog.TASKS) with ONE protocol, `systemone` (protocols.PATHS: /v1/systemone). A request's task is
    derived from its path through the protocol (path -> protocol -> task), not from a second list of paths.
  * Routing: a /v1/systemone request reaches only a server of task decision, with the body's `model` rewritten to what
    the backend serves and no other field added; with none live a 503 naming the task; naming a model of another task
    a 400; a chat request never reaches a decision server; an audio upload (multipart) is unchanged.
  * A load balancer's own port relays /v1/systemone (endpoints.LB_PORT_POSTS derives from protocols.PATHS).
  * X-Priority rides the JSON body's `priority` (vLLM's request model has the integer field).
"""
from __future__ import annotations

import http.client
import json
from dataclasses import replace

import pytest

from tests.fleet_files import head_at, write
from tests.test_stt import AUDIO, CTYPE, HELD, PAIR_STT, _form
from tests.wiring import WIRING
from vllm_lb import protocols
from vllm_lb.catalog import DECISION, TASKS, ModelCatalog
from vllm_lb.config import Config
from vllm_lb.fleet import TASK_TILES
from vllm_lb.router import choose, task_of_path
from vllm_lb.state import CLUSTER, Backend, Snapshot

SERVED = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
DECISION_SERVER = f"""  dec:
    load_balancer: decision
    control: none
    protocols: [systemone]
    model: nemotron-3.5-decision-8b-nvfp4
    url: http://192.0.2.12:18001
    boxes: [node-2]
"""
FLEET = (PAIR_STT.replace("load_balancers:", DECISION_SERVER + "load_balancers:")
         + "  decision: {port: none, task: decision, default: true, names: [], loose: [dec]}\n")
QUESTIONS = {"route": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": None, "tech": None}}}


def _cfg(tmp_path, text=FLEET) -> Config:
    return replace(Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5",
                                    "LB_FLEET": write(tmp_path, text), "LB_SERVER_STATE": str(tmp_path / "c.json")}),
                   broker_enabled=False)


# ── the words: task, protocol, path ──────────────────────────────────────────────────────────────────────────────

def test_decision_is_a_task_with_one_protocol_and_its_path():
    assert DECISION == "decision" and DECISION in TASKS
    assert protocols.SYSTEMONE == "systemone" and protocols.PATHS[protocols.SYSTEMONE] == ("/v1/systemone",)
    assert protocols.OF_TASK[DECISION] == (protocols.SYSTEMONE,) and protocols.SYSTEMONE in protocols.PROTOCOLS
    assert protocols.of_path("/v1/systemone?x=1") == protocols.SYSTEMONE
    assert "/v1/decisions" not in [p for paths in protocols.PATHS.values() for p in paths], \
        "neither build was checked to serve /v1/decisions: no path is stated for it"


def test_the_task_of_a_path_is_read_through_its_protocol():
    assert task_of_path("/v1/systemone") == DECISION and task_of_path("/v1/systemone?a=b") == DECISION
    assert task_of_path("/v1/audio/transcriptions") == "transcription"
    for path in ("/v1/chat/completions", "/v1/messages", "/v1/completions", "/v1/embeddings"):
        assert task_of_path(path) == "chat", path
    assert protocols.task_of_protocol(protocols.OPENAI_CHAT) == "chat"
    assert protocols.task_of_protocol(protocols.SYSTEMONE) == DECISION


def test_a_decision_server_states_systemone_and_nothing_else():
    assert protocols.read("w", ["systemone"], task=DECISION) == ("systemone",)
    with pytest.raises(ValueError, match="openai_chat is no decision protocol"):
        protocols.read("w", ["openai_chat"], task=DECISION)
    with pytest.raises(ValueError, match="systemone is no chat protocol"):
        protocols.read("w", ["systemone"], task="chat")


def test_the_model_row_is_a_decision_model_and_not_a_chat_one():
    row = ModelCatalog.load().get("nemotron-3.5-decision-8b-nvfp4")
    assert row.task == DECISION and row.chat is False and row.served_name == SERVED


def test_every_task_has_its_tiles_and_a_decision_one_shows_no_chat_tile():
    assert set(TASK_TILES) == set(TASKS)
    assert TASK_TILES[DECISION] == ("queue", "prompt", "requests")
    assert not set(TASK_TILES[DECISION]) & {"generated", "kv", "swarm", "speech", "saturation", "compute", "bandwidth"}


def test_the_fleet_declares_a_decision_server_and_its_load_balancer(tmp_path):
    cfg = _cfg(tmp_path)
    assert cfg.fleet.servers["dec"].task == DECISION
    assert cfg.default_clusters_for("decision") == ("dec",)
    assert cfg.default_clusters_for("chat") == ("pair",)


# ── routing by task ───────────────────────────────────────────────────────────────────────────────────────────────

def _snap(*backends) -> Snapshot:
    return Snapshot(now=100.0, backends=list(backends), leases=[], last_request_at=99.0, last_pressure_at=None,
                    db_ok=True, extra={"cluster": HELD, "clusters": {n: HELD for n in ("pair", "stt", "speech", "dec")}})


PAIR_HEAD = Backend(kind=CLUSTER, url="http://pair:8100", live=True, served_models=("Qwen/Qwen3.8-27B",),
                    depth_known=True, cluster="pair", max_model_len=131072)
DEC_HEAD = Backend(kind=CLUSTER, url="http://192.0.2.12:18001", live=True, served_models=(SERVED,),
                   depth_known=True, cluster="dec")


def test_a_decision_request_goes_to_the_decision_server_whatever_model_it_names(tmp_path):
    cfg = _cfg(tmp_path)
    s = _snap(PAIR_HEAD, DEC_HEAD)
    for model in (None, "no-such-model", SERVED):
        assert choose(s, cfg, model=model, task=DECISION).url == DEC_HEAD.url, model
    assert choose(_snap(PAIR_HEAD), cfg, task=DECISION) is None, "never a chat cluster"
    assert choose(s, cfg).url == PAIR_HEAD.url
    assert choose(_snap(DEC_HEAD), cfg) is None, "a chat request never reaches a decision server"


# ── through the proxy ───────────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def live(tmp_path):
    from tests.fakes import FakeBackend
    from vllm_lb.hub import Hub
    from vllm_lb.proxy import Proxy
    pair, stt, dec = (FakeBackend(served=("Qwen/Qwen3.8-27B",)), FakeBackend(served=("openai/whisper-large-v3-turbo",)),
                      FakeBackend(served=(SERVED,)))
    stt.reply_json = {"text": "she sells seashells"}
    dec.reply_json = {"model": SERVED, "answers": {"route": {"type": "choice", "choice": "billing"}},
                      "usage": {"input_tokens": 9, "output_tokens": 0}}
    text = (head_at(FLEET, pair.url).replace("http://stt-node:8000", stt.url)
            .replace("http://192.0.2.12:18001", dec.url))
    cfg = replace(Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5",
                                   "LB_FLEET": write(tmp_path, text), "LB_SERVER_STATE": str(tmp_path / "c.json")}),
                  listen_host="127.0.0.1", listen_port=0, connect_timeout_s=2.0, first_byte_timeout_s=10.0,
                  broker_enabled=False, cluster_hold_s=0.0)
    hub = Hub(cfg)
    for name, head in (("pair", pair), ("stt", stt), ("dec", dec)):
        hub.update_backend(head.url, live=True, served_models=tuple(head.served), max_model_len=131072,
                           depth_known=True)
        hub.set_cluster({**hub.cluster_views[name], **HELD}, name)
    proxy = Proxy(cfg, hub)
    proxy.start()

    def post(path, body, ctype="application/json", headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=20)
        conn.request("POST", path, body=body if isinstance(body, bytes) else json.dumps(body).encode(),
                     headers={"Content-Type": ctype, **(headers or {})})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"{}")
    yield hub, pair, stt, dec, post
    proxy.stop()
    for b in (pair, stt, dec):
        b.close()


def _posts(head):
    return [r for r in head.requests if r["method"] == "POST"]


def _body(model="whatever") -> dict:
    return {"model": model, "state": "I was charged twice", "questions": QUESTIONS}


def test_a_systemone_request_reaches_only_the_decision_server_with_its_model_rewritten(live):
    hub, pair, stt, dec, post = live
    status, answer = post("/v1/systemone", _body("default-decider"))
    assert status == 200 and answer["answers"]["route"]["choice"] == "billing"
    assert _posts(pair) == [] and _posts(stt) == []
    sent = _posts(dec)
    assert len(sent) == 1 and sent[0]["path"] == "/v1/systemone"
    assert json.loads(sent[0]["body"]) == {**_body(), "model": SERVED}, "the model rewritten, no field added"
    assert int(sent[0]["headers"]["content-length"]) == len(sent[0]["body"])


def test_a_decision_body_carries_no_effort_field_the_gateway_added(live):
    """rewrite_effort maps a chat template's effort word; vLLM's request model is extra=forbid, so a field the gateway
    added would be a 400. A body with an `output_config` of its own is not rewritten into `thinking`."""
    _, _, _, dec, post = live
    body = {**_body(SERVED), "chat_template_kwargs": {"reasoning_effort": "off"}}
    post("/v1/systemone", body)
    assert json.loads(_posts(dec)[0]["body"]) == body


def test_a_chat_request_never_reaches_the_decision_server(live):
    _, pair, _, dec, post = live
    status, _ = post("/v1/chat/completions", {"model": "x", "messages": []})
    assert status == 200 and len(_posts(pair)) == 1 and _posts(dec) == []


def test_a_transcription_upload_is_unchanged(live):
    _, pair, stt, dec, post = live
    body = _form(("file", AUDIO, "a.wav"), ("model", b"whisper-1", None))
    status, answer = post("/v1/audio/transcriptions", body, CTYPE)
    assert status == 200 and answer == {"text": "she sells seashells"}
    assert len(_posts(stt)) == 1 and _posts(dec) == [] and _posts(pair) == []
    assert _posts(stt)[0]["body"] == _form(("file", AUDIO, "a.wav"), ("model", b"openai/whisper-large-v3-turbo", None))


def test_none_live_is_a_503_naming_the_task(live):
    hub, pair, _, dec, post = live
    hub.update_backend(dec.url, live=False)
    status, answer = post("/v1/systemone", _body())
    assert status == 503, answer
    message = answer["error"]["message"]
    assert "no decision backend is live" in message and "/v1/systemone" in message and "dec" in message
    assert _posts(pair) == [], "never a chat cluster"


def test_naming_a_chat_model_is_a_400_never_sent(live):
    _, pair, _, dec, post = live
    status, answer = post("/v1/systemone", _body("Qwen/Qwen3.8-27B"))
    assert status == 400 and answer["error"]["type"] == "task_not_served", answer
    assert "Qwen/Qwen3.8-27B" in answer["error"]["message"] and "decision" in answer["error"]["message"]
    assert _posts(pair) == [] and _posts(dec) == []


def test_x_priority_rides_the_body_to_a_vllm_decision_server(live):
    _, _, _, dec, post = live
    status, _ = post("/v1/systemone", _body(SERVED), headers={"X-Priority": "-3"})
    assert status == 200
    assert json.loads(_posts(dec)[0]["body"]) == {**_body(SERVED), "priority": -3}


def test_a_body_priority_is_refused_where_the_engine_would_drop_it_like_the_header(live, monkeypatch):
    """llama.cpp's decision endpoint takes no `priority`; the header case is refused by `priority_refusal`, and a body
    that carries the field itself must be refused the same way (same 400, same type, same reason) — never forwarded to
    be answered 'unsupported field' by the engine."""
    from vllm_lb import proxy as proxy_module
    _, _, _, dec, post = live
    monkeypatch.setattr(proxy_module, "engine_of_backend", lambda snap, backend, catalog: "llamacpp")
    via_header = post("/v1/systemone", _body(SERVED), headers={"X-Priority": "-3"})
    via_body = post("/v1/systemone", {**_body(SERVED), "priority": -3})
    assert via_header[0] == 400 and via_header[1]["error"]["type"] == "invalid_priority"
    assert via_body[0] == 400 and via_body[1]["error"]["type"] == "invalid_priority", "the same status and type"
    assert "llama.cpp's decision endpoint takes no `priority`" in via_body[1]["error"]["message"]
    assert _posts(dec) == [], "never sent"
    status, _ = post("/v1/systemone", _body(SERVED))
    assert status == 200 and len(_posts(dec)) == 1, "no priority at all: answered"


def test_what_a_body_priority_may_be_is_the_engines_catalog_entry_not_a_branch():
    """TensorFold reads the WORD "background" (an integer is dropped); llama.cpp's decision endpoint reads no priority;
    vLLM and SGLang read an integer. One catalog table says it (catalog.ENGINE_PRIORITY_WORDS), router asks it."""
    from vllm_lb.catalog import LLAMACPP, TENSORFOLD
    from vllm_lb.router import body_priority_refusal
    assert body_priority_refusal(TENSORFOLD, "background") == ""
    assert "integer" in body_priority_refusal(TENSORFOLD, 3) and "background" in body_priority_refusal(TENSORFOLD, 3)
    assert body_priority_refusal(TENSORFOLD, "urgent") != ""
    assert body_priority_refusal(LLAMACPP, 3) != "" and body_priority_refusal(LLAMACPP, "background") != ""
    for engine in ("vllm", "sglang", None):
        assert body_priority_refusal(engine, 3) == "" and body_priority_refusal(engine, "background") == ""


def test_a_tensorfold_backend_still_gets_the_word_background_in_a_chat_body(live, monkeypatch):
    from vllm_lb import proxy as proxy_module
    _, pair, _, _, post = live
    monkeypatch.setattr(proxy_module, "engine_of_backend", lambda snap, backend, catalog: "tensorfold")
    body = {"model": "Qwen/Qwen3.8-27B", "messages": [{"role": "user", "content": "x"}], "priority": "background"}
    status, _ = post("/v1/chat/completions", body)
    assert status == 200 and json.loads(_posts(pair)[0]["body"])["priority"] == "background", "forwarded unchanged"
    status, answer = post("/v1/chat/completions", {**body, "priority": 3})
    assert status == 400 and answer["error"]["type"] == "invalid_priority" and len(_posts(pair)) == 1


def test_a_body_priority_still_reaches_an_engine_that_schedules_by_it(live):
    _, _, _, dec, post = live
    status, _ = post("/v1/systemone", {**_body(SERVED), "priority": -3})
    assert status == 200 and json.loads(_posts(dec)[0]["body"])["priority"] == -3


def test_systemone_is_the_admins_a_member_key_is_refused_and_an_admin_key_is_not(live):
    """roles.MEMBER_POSTS does not list /v1/systemone: only an admin (or a caller inside the trust boundary) posts to it."""
    _, _, _, dec, post = live
    member = {"X-Vllm-Role": "member", "X-Vllm-Models": SERVED}
    status, answer = post("/v1/systemone", _body(SERVED), headers=member)
    assert status in (401, 403) and _posts(dec) == [], (status, answer)
    status, _ = post("/v1/systemone", _body(SERVED), headers={"X-Vllm-Role": "admin"})
    assert status == 200 and len(_posts(dec)) == 1


# ── the shipped GB10 type, unstubbed ───────────────────────────────────────────────────────────────────────────────

def test_the_nvfp4_decision_recipe_is_accepted_on_the_real_gb10_type_and_refused_past_its_free_memory(tmp_path):
    """The type states what vLLM's start check needs (visible_gib, free_at_start_gib: hardware/types/gb10.yml), so the
    shipped recipe's 0.30 passes the check and the fit with NO stub figure; a fraction whose share of the visible memory
    is past what an idle box has free is refused in those numbers (never a default margin)."""
    from tests.test_placement import HEADS, _run
    from vllm_lb import placement, recipes
    from vllm_lb.fleet import _start_check, validate_launch
    from vllm_lb.hardware import types
    gb10 = types()["gb10"]
    assert gb10.visible_gib.known and gb10.free_at_start_gib.known
    _start_check("w", gb10, 0.30)
    over = gb10.free_at_start_gib.value / gb10.visible_gib.value + 0.01
    with pytest.raises(ValueError, match="vLLM refuses before loading"):
        _start_check("w", gb10, over)
    fleet = _run(tmp_path, HEADS)[2].cfg.fleet
    recipe = recipes.library()["nemotron-3.5-decision-8b-nvfp4"]
    server = placement.candidate(fleet, "nemo", recipe, recipe.targets["1x-gb10"], ["node-1"], fleet.box_groups["pair"],
                                 catalog=ModelCatalog.load())
    assert validate_launch(server, {}, image_required=False).max_num_seqs == 4, "the fit accepts the recipe's launch"


# ── a load balancer's own port ──────────────────────────────────────────────────────────────────────────────────────

def test_a_load_balancers_port_relays_systemone_as_json():
    from vllm_lb import endpoints
    assert "/v1/systemone" in endpoints.LB_PORT_POSTS
    assert "/v1/systemone" not in endpoints.LB_PORT_MULTIPART_POSTS


# ── the inference-stats check: the server's task decides what it must give ─────────────────────────────────────────

VLLM_DECISION = """# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"} 1.0
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"} 0.0
# HELP vllm:prompt_tokens_total Number of prefill tokens processed.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{engine="0",model_name="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"} 4096.0
# HELP vllm:request_success_total Count of successfully processed requests.
# TYPE vllm:request_success_total counter
vllm:request_success_total{engine="0",finished_reason="stop",model_name="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"} 7.0
"""


def _check(text, task=None):
    import io
    from vllm_lb import stats_check
    out = io.StringIO()
    return stats_check.check(text, None, out, task), out.getvalue()


def test_a_decision_server_that_gives_its_required_figures_passes():
    from vllm_lb import stats_check
    assert stats_check.REQUIRED["decision"] == ("running", "waiting", "prompt_tokens_total")
    code, said = _check(VLLM_DECISION, "decision")
    assert code == 0 and "engine: vllm (decision)" in said and "prompt_tokens_total: 4096" in said, said


def test_a_decision_server_missing_a_required_figure_fails_naming_it():
    text = "\n".join(l for l in VLLM_DECISION.splitlines() if "prompt_tokens_total" not in l)
    code, said = _check(text, "decision")
    assert code == 1 and "prompt_tokens_total: null" in said, said


def test_the_same_vllm_scrape_is_a_chat_servers_when_the_task_says_chat_and_it_lacks_the_chat_figures():
    code, said = _check(VLLM_DECISION)             # no task: vLLM's first, chat — gen tokens and KV fill are missing
    assert code == 1 and "gen_tokens_total: null" in said and "(chat)" in said, said


def test_a_task_the_engine_does_not_serve_is_refused():
    sglang = (__import__("pathlib").Path(__file__).parent / "fixtures" / "sglang-metrics-2026-12-02-hicache-gen401.txt").read_text()
    code, said = _check(sglang, "decision")
    assert code == 2 and "sglang answers chat, not decision" in said, said


# ── the decision figures the card draws ────────────────────────────────────────────────────────────────────────────

def test_the_decision_block_is_the_engines_own_counters_over_one_window():
    from vllm_lb.probe import parse_metrics
    from vllm_lb.throughput import Throughput
    first, second = parse_metrics(VLLM_DECISION), parse_metrics(VLLM_DECISION.replace("4096.0", "4596.0").replace("} 7.0", "} 9.0"))
    t = Throughput("cluster", 2.0)
    for i, scrape in enumerate((first, second)):
        t.observe(live=True, scrape=scrape, mono_at=100.0 + 2.0 * i)
    d = t.decision()
    assert d["prompt_tok_s"] == 250.0 and d["requests_per_min"] == 60.0
    assert (d["running"], d["waiting"]) == (1, 0) and d["totals"] == {"requests": 9, "prompt_tokens": 4596}


def test_before_a_second_probe_a_decision_rate_is_null_with_its_reason():
    from vllm_lb.probe import parse_metrics
    from vllm_lb.rates import FIRST_SAMPLE
    from vllm_lb.throughput import Throughput
    t = Throughput("cluster", 2.0)
    t.observe(live=True, scrape=parse_metrics(VLLM_DECISION), mono_at=100.0)
    d = t.decision()
    assert d["prompt_tok_s"] is None and d["prompt_why"] == FIRST_SAMPLE and d["requests_per_min"] is None


# ── the recipe: one GB10, vLLM, the model card's launch flags ──────────────────────────────────────────────────────────
#
# These tests fill a COPY of the recipe with a stand-in fraction and read what the gateway's own assembly writes for the box.

NEMOTRON = "nemotron-3.5-decision-8b-nvfp4"
TEST_FRACTION = 0.5          # a stand-in: the shipped recipe states none until it is measured


@pytest.fixture
def nemotron_root(tmp_path, monkeypatch):
    import shutil

    import yaml

    from vllm_lb.catalog import LIBRARY_DIR
    root = tmp_path / "recipes"
    shutil.copytree(LIBRARY_DIR / "recipes", root)
    monkeypatch.setenv("LB_RECIPES_ROOT", str(root))

    def stated(chunk=32768):
        f = root / NEMOTRON / "recipe.yml"
        doc = yaml.safe_load(f.read_text())
        t = doc["targets"]["1x-gb10"]
        t["settings"] = {"max_model_len": 32768, "max_num_seqs": 4, "gpu_memory_utilization": TEST_FRACTION,
                         "max_num_batched_tokens": chunk, "kv_cache_memory": None, "kv_offload_ram_gib": None,
                         "kv_cache_dtype": None, "max_queue": None, "compute_type": None, "reasoning_parser": None,
                         "tool_call_parser": None}
        t["source"] = {"max_model_len, max_num_batched_tokens": "test", "max_num_seqs": "test",
                       "gpu_memory_utilization": "test"}
        f.write_text(yaml.safe_dump(doc, sort_keys=False, width=10 ** 6))
        return root
    return stated


def test_the_shipped_target_states_the_tested_settings_and_the_measured_engine_memory():
    from vllm_lb import recipes
    from vllm_lb.catalog import ModelCatalog
    t = recipes.library()[NEMOTRON].targets["1x-gb10"]
    assert t.estimated is False
    assert (t.settings["max_model_len"], t.settings["max_num_batched_tokens"], t.settings["max_num_seqs"]) == (32768, 32768, 4)
    assert t.settings["gpu_memory_utilization"] == 0.3 and t.settings["kv_cache_memory"] is None
    mem = ModelCatalog.load().get(NEMOTRON).engine_memory
    assert (mem.gib, mem.max_num_seqs) == (20.4, 4) and "32,768-token prompt" in mem.source


def test_the_node_env_holds_the_model_cards_flags_and_no_chat_ones(nemotron_root):
    from vllm_lb import recipe_dirs
    root = nemotron_root()
    files = recipe_dirs.render(root, NEMOTRON)
    env = dict(ln.split("=", 1) for ln in files["targets/1x-gb10.env"].splitlines() if ln and not ln.startswith("#"))
    assert env["EDGE_NODE_MAX_MODEL_LEN"] == "32768" and env["EDGE_NODE_MAX_NUM_BATCHED_TOKENS"] == "32768"
    assert env["EDGE_NODE_MAX_NUM_SEQS"] == "4" and env["EDGE_NODE_GPU_MEM_UTIL"] == str(TEST_FRACTION)
    assert env["EDGE_NODE_SERVED_NAME"] == "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
    assert env["RECIPE_ENGINE_IMAGE"] == "vllm-fleet:nemotron-decision.1" and env["EDGE_NODE_PLATFORM"] == "linux/arm64"
    assert env["EDGE_NODE_TOOL_CALL_PARSER"] == "" and env["EDGE_NODE_REASONING_PARSER"] == "" \
        and env["EDGE_NODE_KV_CACHE_DTYPE"] == "", "a decision model has no parsers and no KV type"
    assert env["EDGE_NODE_MFU_PATCH"] == "off", "modelopt_mixed would load the chat MFU patch: a decision card draws no MFU"
    assert env["COMPOSE_FILE"] == ("compose/node.yml:compose/node-gpu.nvidia.yml:compose/node-mfu.off.yml:"
                                   "compose/node-engine.vllm.yml")


def test_the_compose_command_carries_the_flags_the_env_sets():
    from pathlib import Path

    from vllm_lb.recipe_dirs import STANDALONE_DIR
    text = (STANDALONE_DIR / "node-engine.vllm.yml").read_text()
    for flag, var in (("--max-model-len", "EDGE_NODE_MAX_MODEL_LEN"), ("--max-num-seqs", "EDGE_NODE_MAX_NUM_SEQS"),
                      ("--gpu-memory-utilization", "EDGE_NODE_GPU_MEM_UTIL"),
                      ("--max-num-batched-tokens", "EDGE_NODE_MAX_NUM_BATCHED_TOKENS")):
        assert flag in text and var in text, flag
    assert Path(STANDALONE_DIR / "node-engine.vllm.yml").is_file()


def test_a_chunk_below_the_window_is_refused_naming_both_figures(nemotron_root):
    from vllm_lb import recipe_dirs
    root = nemotron_root(chunk=16384)
    with pytest.raises(ValueError, match=r"16,384 < the window 32,768.*one batch"):
        recipe_dirs.render(root, NEMOTRON)


def test_a_decision_launch_that_leaves_the_chunk_to_the_engine_is_refused_as_a_required_knob(nemotron_root):
    import yaml

    from vllm_lb import recipe_dirs
    root = nemotron_root()
    f = root / NEMOTRON / "recipe.yml"
    doc = yaml.safe_load(f.read_text())
    doc["targets"]["1x-gb10"]["settings"]["max_num_batched_tokens"] = None
    doc["targets"]["1x-gb10"]["source"] = {"max_model_len": "test", "max_num_seqs": "test",
                                           "gpu_memory_utilization": "test"}
    f.write_text(yaml.safe_dump(doc, sort_keys=False, width=10 ** 6))
    with pytest.raises(ValueError, match="max_num_batched_tokens is null — vllm requires it"):
        recipe_dirs.render(root, NEMOTRON)


# ── the fit of a model with no KV cache: one measured engine memory, vLLM's start check on the fraction ────────────────
#
# vLLM 0.35's own start line for this checkpoint: "Disabling the extensible KV cache: the model has no KV cache"
# (tests/fixtures/vllm-decision-nvfp4-start-2026-12-17-rank0.log). So the catalog row has no `memory` (no KV blocks, no
# single-card overhead to size a pool from), and `--gpu-memory-utilization` only drives vLLM's own start check.

def _fit_parts(*, engine_memory, util=0.3, seats=4, window=32768, chunk=32768, free=100.0, visible=121.0):
    from types import SimpleNamespace as NS

    fact = lambda v: NS(known=True, value=v, source="test")      # noqa: E731
    mem = NS(gib=engine_memory[0], max_num_seqs=engine_memory[1], source="a measured start of the test") \
        if engine_memory else None
    spec = NS(task="decision", engine_memory=mem, memory=None, size_gib=6.6, id="decider")
    model = NS(spec=spec, ref="decider")
    card = NS(key="gb10", visible_gib=fact(visible), free_at_start_gib=fact(free), gpu_memory=lambda: fact(121.0),
              memory=NS(pool_problem=lambda box, gib: "" if gib <= 100 else f"{gib:g} GiB over the box's pool"))
    launch = NS(gpu_memory_utilization=util, max_num_seqs=seats, max_model_len=window,
                max_num_batched_tokens=chunk, kv_cache_memory=None, kv_offload_ram_gib=None, kv_cache_dtype=None,
                max_queue=None, compute_type=None)
    return model, card, launch


def test_a_decision_fit_needs_no_kv_figures_only_the_measured_engine_memory():
    from vllm_lb.fleet import ENGINES
    model, card, launch = _fit_parts(engine_memory=(9.5, 4))
    ENGINES["vllm"].fit("w", model, card, launch, box=None)          # no memory.single_card_* needed
    assert ENGINES["vllm"].pool_gib(model, card, launch) == 9.5


def test_a_decision_fit_without_a_measured_engine_memory_is_refused_naming_it():
    from vllm_lb.fleet import ENGINES
    model, card, launch = _fit_parts(engine_memory=None)
    with pytest.raises(ValueError, match="no engine_memory"):
        ENGINES["vllm"].fit("w", model, card, launch, box=None)


def test_a_decision_fit_refuses_more_seats_than_measured_and_more_than_the_box_holds():
    from vllm_lb.fleet import ENGINES
    model, card, launch = _fit_parts(engine_memory=(9.5, 4), seats=5)
    with pytest.raises(ValueError, match="more is not measured"):
        ENGINES["vllm"].fit("w", model, card, launch, box=None)
    model, card, launch = _fit_parts(engine_memory=(110.0, 4))
    with pytest.raises(ValueError, match="over the box's pool"):
        ENGINES["vllm"].fit("w", model, card, launch, box=None)


def test_a_decision_fit_keeps_vllms_start_check_on_the_fraction():
    from vllm_lb.fleet import ENGINES
    model, card, launch = _fit_parts(engine_memory=(9.5, 4), util=0.9, free=100.0, visible=121.0)
    with pytest.raises(ValueError, match="vLLM refuses before loading"):
        ENGINES["vllm"].fit("w", model, card, launch, box=None)


def test_a_decision_launch_has_no_pinned_pool_to_name():
    from vllm_lb.fleet import ENGINES
    assert "kv_cache_memory" not in ENGINES["vllm"].reads("decision")
    assert "gpu_memory_utilization" in ENGINES["vllm"].requires("decision")


# ── a real vLLM decision server's /metrics (one GB10, 3,187 answered requests, 2026-12-17) ───────────────────────────

def _real_scrape():
    from pathlib import Path
    return (Path(__file__).parent / "fixtures" / "vllm-decision-nvfp4-metrics-2026-12-17.txt").read_text()


def test_the_real_decision_scrape_passes_the_decision_stats_check():
    import io

    from vllm_lb import stats_check
    out = io.StringIO()
    assert stats_check.check(_real_scrape(), None, out, "decision") == 0, out.getvalue()
    assert "prompt_tokens_total: 4119008" in out.getvalue()


def test_the_real_decision_scrape_gives_the_cards_figures():
    from vllm_lb.engine_metrics import parse_metrics
    s = parse_metrics(_real_scrape())
    assert (s["running"], s["waiting"]) == (0, 0) and s["prompt_tokens_total"] == 4119008
    print({k: s[k] for k in ("requests_finished_total", "request_seconds_count", "gen_tokens_total", "kv_cache_usage")})
