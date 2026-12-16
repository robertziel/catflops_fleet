"""ONE-BOX RECIPE SERVERS (fleet.py `_cluster` / `recipe_launch`, recipes.py one-box targets).

A recipe dropped on ONE box runs as a local node (control `local`): the fleet entry names the recipe and its one-box
target instead of a model and a launch block. What a declared local node states by hand is then the library's:

  the model     the recipe's (and its target's variant) — `model` beside `recipe` is refused: a second statement
  the launch    the target's settings (the node knobs and the parsers, recipes.NODE_KNOBS) — `launch` is refused
  the protocols the node build's (library/images/<engine>.yml builds.<build>.protocols) — `protocols` is refused
  the image     resolved AT START from the build's tag and the box's inventory: the intent carries the docker id the
                box holds that tag under (`sha256:<64 hex>`: docker runs an image by its bare id, never by
                `<repo>@<image id>`), and the applier's `validate_launch` takes it only from a recipe server's intent

Provisioning reaches the box over its ssh (the model and the drafter fetched into its store, the image built or loaded
into its docker), so a box with no ssh cannot carry a recipe server — refused at load.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_placement import HEADS, STORE
from vllm_lb import catalog as catalog_mod
from vllm_lb import recipes
from vllm_lb.catalog import LIBRARY_DIR
from vllm_lb.fleet import SelectedLaunch, node_env, parse_fleet, validate_launch

TF27 = "qwen3.8-27b-tensorfold-nvfp4"
GIB = 2 ** 30
IMAGE_ID = "sha256:" + "7" * 64
LIMITS = ("    node_limits: {memory_gib: 110, cpus: 16, pids: 4096, nice: 10, crash_restarts: 5}\n"
          "    node_ports: {first: 8200, last: 8201}\n")


@pytest.fixture
def library(tmp_path, monkeypatch):
    """The shipped library, copied so a test may change it: the TensorFold 27B's one-box GB10 target as shipped."""
    lib = tmp_path / "library"
    shutil.copytree(LIBRARY_DIR, lib)
    monkeypatch.setattr(catalog_mod, "LIBRARY_DIR", lib)
    monkeypatch.setenv("LB_RECIPES_ROOT", str(lib / "recipes"))
    return lib


def test_the_shipped_27b_is_lit_on_one_gb10_box_at_8_by_131072_on_the_tighter_boxs_pool():
    r = recipes.library()[TF27]
    t = r.targets["1x-gb10"]
    assert (r.node_build, r.startable, t.boxes, t.type, t.variant, t.estimated) == \
        ("mia27b", True, 1, "gb10", None, False)
    assert (t.settings["max_num_seqs"], t.settings["max_model_len"], t.settings["kv_cache_memory"]) == \
        (8, 131072, 54 * GIB), "54 GiB: the operator's pool, the measured 56 less what the startup reserve needs"
    said = t.source_of("kv_cache_memory")
    assert "54 GiB" in said and "startup reserve" in said and "56 GiB" in said, said
    measured = t.source_of("max_num_seqs")
    assert "56 GiB" in measured and "62 GiB" in measured and "not re-measured" in measured and "scale-stripped twin" in measured
    assert "The pool is 56 GiB" not in measured, "the target pins 54 GiB: the measured run's pool is no longer called the target's"
    assert not {k for k, v in t.settings.items() if v is not None} - {"max_num_seqs", "max_model_len",
                                                                      "kv_cache_memory"}


def _room_for_two(library) -> None:
    """The copied library's 27B pinned to a 20 GiB pool (its 28 GiB engine beside it: 48 GiB a server), so a GB10's
    pool (128 GB less memory_free's 5 GiB = 114.21 GiB) holds two of them and refuses a third."""
    p = library / "recipes" / TF27 / "recipe.yml"
    t = p.read_text()
    assert f"kv_cache_memory: {54 * GIB}" in t
    p.write_text(t.replace(f"kv_cache_memory: {54 * GIB}", f"kv_cache_memory: {20 * GIB}"))


def text(entry: str = "", *, ssh: bool = True, port: str = "    port: 8200\n") -> str:
    """HEADS with node limits on node-1, no classic server there (the broker would know the box by the node's name
    too: config.py refuses both), and a local recipe server `tf` on it (plus `entry`'s extra lines)."""
    t = HEADS.replace("    api_address: 192.0.2.10\n", "    api_address: 192.0.2.10\n" + LIMITS, 1)
    t = t.replace("  node-1-classic: {load_balancer: chat, control: broker, url: http://192.0.2.10:8000, boxes: [node-1]}\n",
                  "").replace("[[pair, node-1-classic, node-2-classic]]", "[[pair, node-2-classic]]")
    if not ssh:
        t = t.replace("    ssh: operator@192.0.2.10\n", "", 1)
    server = (f"  tf:\n    load_balancer: none\n    control: local\n    boxes: [node-1]\n"
              f"    recipe: {TF27}\n    target: 1x-gb10\n{port}{entry}")
    return t.replace("  node-2-classic:", server + "  node-2-classic:")


def parsed(entry: str = "", **kw):
    return parse_fleet(text(entry, **kw), "fleet.yml")


def test_a_local_recipe_server_runs_its_targets_settings_as_its_launch(library):
    s = parsed().servers["tf"]
    assert (s.control, s.recipe, s.target, s.model.ref, [c.ref for c in s.choices]) == \
        ("local", TF27, "1x-gb10", TF27, [TF27])
    assert isinstance(s.launch, SelectedLaunch)
    assert (s.launch.engine, s.launch.max_num_seqs, s.launch.max_model_len, s.launch.kv_cache_memory) == \
        ("tensorfold", 8, 131072, 54 * GIB)
    assert (s.launch.reasoning_parser, s.launch.tool_call_parser) == (None, None), "TensorFold parses its own"
    assert s.launch.draft and s.launch.draft == s.model.spec.node_draft, "the drafter the catalog row names"
    assert s.unlaunchable == ""


def test_its_url_is_its_boxs_api_address_on_its_own_port_never_the_pairs(library):
    fleet = parsed()
    assert fleet.servers["tf"].url == "http://192.0.2.10:8200"
    assert fleet.servers["pair"].url == "http://192.0.2.10:8100", "the pair's head rank keeps its group's api_port"


def test_a_host_applier_node_may_share_the_box_whose_ssh_only_a_local_recipe_server_uses(library):
    """A gateway's own box (2026-12-09): a host-applier node (control local, its launch inline: the board's GUI model)
    and a one-box recipe server the gateway starts over that box's ssh. The recipe server USES the ssh, so the box's
    ssh is not refused as one "nothing would use" — no pair rank needs to be there for it."""
    from tests.fleet_files import REFERENCE_CHECKPOINTS
    applier = ("  speech:\n    load_balancer: transcription\n    control: local\n"
               "    protocols: [openai_transcriptions]\n    model: parakeet-tdt-0.6b-v3\n"
               "    url: http://192.0.2.10:18000\n    launch:\n      image: sha256:" + "2" * 64 + "\n"
               "      max_model_len: 1\n      max_num_seqs: 4\n      gpu_memory_utilization: 0.08\n"
               "      choices: [parakeet-tdt-0.6b-v3]\n    reserve: false\n    boxes: [node-1]\n")
    pairless = text().replace("  pair:\n    load_balancer: chat\n    control: ssh\n    max_num_batched_tokens: 8192\n"
                              "    boxes: [node-1, node-2]\n", "") \
        .replace("[[pair, node-2-classic]]", "[[node-2-classic]]").replace("  node-2-classic:", applier + "  node-2-classic:")
    pairless += "  transcription: {port: none, task: transcription, default: true, names: [], loose: [speech]}\n"
    if "\ncheckpoints:" not in pairless:
        pairless += REFERENCE_CHECKPOINTS
    f = parse_fleet(pairless, "fleet.yml")
    assert (f.servers["tf"].recipe, f.servers["speech"].control, f.boxes["node-1"].ssh) == \
        (TF27, "local", "operator@192.0.2.10")
    # ...and without the recipe server, nothing uses node-1's ssh: still refused, naming it
    with pytest.raises(ValueError, match="node-1.*nothing would use it"):
        cut = pairless.split("  tf:\n", 1)
        parse_fleet(cut[0] + "  speech:" + cut[1].split("  speech:", 1)[1], "fleet.yml")


def test_a_local_recipe_server_states_its_port(library):
    with pytest.raises(ValueError) as e:
        parsed(port="")
    assert "servers.tf" in str(e.value) and "port" in str(e.value), e.value


def test_its_port_lies_in_its_boxs_node_ports(library):
    with pytest.raises(ValueError) as e:
        parsed(port="    port: 8300\n")
    assert "8300" in str(e.value) and "node_ports" in str(e.value) and "8200-8201" in str(e.value), e.value


def test_a_box_with_no_node_ports_runs_no_local_recipe_server(library):
    with pytest.raises(ValueError) as e:
        parse_fleet(text().replace("    node_ports: {first: 8200, last: 8201}\n", ""), "fleet.yml")
    assert "boxes.node-1.node_ports" in str(e.value), e.value


def test_two_local_recipe_servers_on_one_box_never_share_a_port(library):
    twin = (f"  tf2:\n    load_balancer: none\n    control: local\n    boxes: [node-1]\n"
            f"    recipe: {TF27}\n    target: 1x-gb10\n    port: 8200\n")
    with pytest.raises(ValueError) as e:
        parse_fleet(text().replace("  node-2-classic:", twin + "  node-2-classic:"), "fleet.yml")
    assert "tf2" in str(e.value) and "192.0.2.10:8200" in str(e.value), e.value
    ok = parse_fleet(text().replace("  node-2-classic:", twin.replace("8200", "8201") + "  node-2-classic:"),
                     "fleet.yml")
    assert (ok.servers["tf"].url, ok.servers["tf2"].url) == ("http://192.0.2.10:8200", "http://192.0.2.10:8201")


def test_node_ports_never_hold_the_pairs_api_port(library):
    with pytest.raises(ValueError) as e:
        parse_fleet(text().replace("{first: 8200, last: 8201}", "{first: 8100, last: 8201}"), "fleet.yml")
    assert "api_port 8100" in str(e.value) and "node_ports" in str(e.value), e.value


def test_its_image_is_the_node_builds_tag_until_a_start_resolves_the_boxs_id(library):
    s = parsed().servers["tf"]
    assert s.images == {TF27: "tensorfold-mia27b:v0.6.0-fb91a0019fdc-fleet.1"}


def test_its_protocols_are_its_node_builds(library):
    assert parsed().servers["tf"].protocols == {TF27: ("openai_chat",)}


def test_a_local_recipe_server_without_box_ssh_is_refused(library):
    with pytest.raises(ValueError) as e:
        parsed(ssh=False)
    assert "node-1" in str(e.value) and "ssh" in str(e.value), e.value


def test_a_local_recipe_server_on_a_box_no_pair_reaches_is_kept_its_ssh_is_what_applies_it(library):
    """A one-box recipe server is applied OVER ITS BOX'S SSH (node_remote.py) and refused without one (above), so a box
    whose ssh no pair uses is not an ssh nothing uses: a recipe dropped on a free box (no pair in the fleet file) is
    written and read — it was refused naming the ssh "nothing would use", so a one-box drop on a free box could
    never be saved (found building the replicas demo, tests/demo/fleet.replicas.demo.yml)."""
    t = text().replace("  pair:\n    load_balancer: chat\n    control: ssh\n    max_num_batched_tokens: 8192\n"
                       "    boxes: [node-1, node-2]\n", "").replace("[[pair, node-2-classic]]", "[[node-2-classic]]")
    assert "control: ssh" not in t
    f = parse_fleet(t, "fleet.yml")
    assert f.servers["tf"].control == "local" and f.servers["tf"].boxes[0].ssh


@pytest.mark.parametrize("extra, said", [
    (f"    model: {TF27}\n", "model"),
    ("    launch: {image: \"sha256:" + "1" * 64 + "\"}\n", "launch"),
    ("    protocols: [openai_chat]\n", "protocols"),
    ("    url: http://192.0.2.10:8000\n", "url"),
])
def test_a_local_recipe_server_refuses_what_its_recipe_states(library, extra, said):
    with pytest.raises(ValueError) as e:
        parsed(extra)
    assert said in str(e.value) and "recipe" in str(e.value), e.value


def test_a_two_box_target_on_a_local_server_is_refused(library):
    with pytest.raises(ValueError) as e:
        parse_fleet(text().replace("target: 1x-gb10", "target: 2x-gb10"), "fleet.yml")
    assert "2x-gb10" in str(e.value), e.value


# ── the intent: the image the box holds, the target's figures ─────────────────────────────────────────────────────

def test_the_intent_carries_the_boxs_image_id_and_the_targets_figures(library):
    s = parsed().servers["tf"]
    launch = validate_launch(s, {"image": IMAGE_ID})
    assert (launch.image, launch.max_num_seqs, launch.max_model_len, launch.kv_cache_memory) == \
        (IMAGE_ID, 8, 131072, 54 * GIB)
    assert (launch.reasoning_parser, launch.tool_call_parser) == (None, None)


@pytest.mark.parametrize("image, said", [
    (None, "names no image"),
    ("tensorfold-mia27b:v0.6.0-fb91a0019fdc-fleet.1", "sha256:<64 hex>"),
    ("ghcr.io/x/y@sha256:" + "7" * 64, "sha256:<64 hex>"),
])
def test_a_recipe_servers_intent_names_the_image_by_its_bare_id(library, image, said):
    s = parsed().servers["tf"]
    with pytest.raises(ValueError) as e:
        validate_launch(s, {} if image is None else {"image": image})
    assert said in str(e.value), e.value


def test_a_declared_nodes_intent_still_may_not_name_an_image():
    from tests.test_tensorfold_node import parsed as declared
    with pytest.raises(ValueError) as e:
        validate_launch(declared().servers["node-a"], {"image": IMAGE_ID})
    assert "the fleet file's alone" in str(e.value), e.value


def test_node_env_runs_the_image_the_intent_names(library):
    fleet = parsed()
    env = dict(line.split("=", 1) for line in node_env(fleet, "tf", {"image": IMAGE_ID}))
    assert env["EDGE_NODE_IMAGE"] == IMAGE_ID and env["EDGE_NODE_ENGINE"] == "tensorfold"
    assert env["EDGE_NODE_KV_POOL_GIB"] == "54"


def test_native_still_refuses_the_27bs_architecture():
    from vllm_lb import engine_library
    from vllm_lb.images import build_of
    for build, refused in (("native", True), ("mia27b", False)):
        why = engine_library.model_problem(build_of("tensorfold", build), fmt="hf",
                                           architectures=["Qwen3_5ForConditionalGeneration"],
                                           quant_format="modelopt_mixed")
        assert bool(why) is refused, (build, why)


# ── placed on one box: what reaches it first, and its first switch ─────────────────────────────────────────────────

def mia27b_tag() -> str:
    return recipes.image_tag(recipes.library()[TF27], recipes.library()[TF27].targets["1x-gb10"])


def _placed(tmp_path, *, docker_id=None, stored=False):
    """Place the 27B on node-1 of HEADS (the reference checkpoints but its own: a store model) with node-1's docker holding the
    mia27b tag under `docker_id` (None: not at all) and its archive `stored` in node-1's images store or not."""
    from tests.test_placement import _off, _run, pins, stock
    from vllm_lb import inventory, placement
    from vllm_lb.catalog import ModelCatalog
    from vllm_lb.fleet import catalog_deployment
    from tests.fleet_files import REFERENCE_CHECKPOINTS
    staged = "\n".join(line for line in REFERENCE_CHECKPOINTS.splitlines() if f"  {TF27}:" not in line)
    fleet = text(port="").replace(f"  tf:\n    load_balancer: none\n    control: local\n    boxes: [node-1]\n"
                                  f"    recipe: {TF27}\n    target: 1x-gb10\n", "") + staged + "\n"
    cfg, hub, run = _run(tmp_path, fleet)
    _off(hub, "pair")
    pins_dir = pins(tmp_path)
    tag = mia27b_tag()
    item = inventory.image_item("tensorfold", "mia27b", "nvidia-sm121", tag=tag, pins_dir=pins_dir)
    for box in ("node-1", "node-2"):
        stock(tmp_path, box, {tag: {"id": docker_id, "bytes": 30_000_000_000}} if docker_id else {},
              stored=stored, image=(tag, item))
    catalog = ModelCatalog.load(deployment=catalog_deployment(yaml.safe_load(fleet), "fleet.yml"))
    return placement.place(run, TF27, "pair", "node-1", target="1x-gb10", catalog=catalog,
                           inventory=inventory.Inventory(str(tmp_path / "inventory")), pins_dir=pins_dir)


def test_the_27b_is_placed_on_one_gb10_box_as_a_local_node_and_its_drafter_is_fetched(library, tmp_path):
    p = _placed(tmp_path, docker_id=IMAGE_ID)
    assert (p.lit, p.reason, p.target, p.boxes) == (True, "", "1x-gb10", ("node-1",)), p
    assert [(s["what"], s["phase"], s["box"]) for s in p.provision] == [
        ("weights", "download", "node-1"), ("draft", "download", "node-1")], p.provision
    assert p.memory_gib == {"node-1": 82.0}, "the pinned 54 GiB pool + the 28.0 GiB measured beside it"


def test_a_box_lacking_the_image_loads_it_from_its_store_before_the_start(library, tmp_path):
    p = _placed(tmp_path, stored=True)
    assert [(s["phase"], s["box"]) for s in p.provision if s["phase"] not in ("download",)] == [("load", "node-1")]


def test_a_box_with_neither_builds_it_there(library, tmp_path):
    p = _placed(tmp_path)
    assert [(s["phase"], s["box"]) for s in p.provision if s["phase"] not in ("download",)] == [("build", "node-1")]


STAGED = f"checkpoints:\n  {TF27}: {{path: Qwen3.8-27B-NVFP4, draft: Qwen3.8-27B-DFlash2}}\n"
TF_ENTRY = (f"  tf:\n    load_balancer: none\n    control: local\n    boxes: [node-1]\n    recipe: {TF27}\n"
            f"    target: 1x-gb10\n")


def _gateway(tmp_path, fleet_text: str):
    """A gateway over `fleet_text` (the 27B's checkpoints staged by hand, so no fetch), box setup passed on node-1
    (`g.box_ready`: what box setup says of a box, "" = ready), node-1's docker holding the mia27b tag under IMAGE_ID.
    No host applier: the gateway applies a recipe server itself (node_remote.py)."""
    from dataclasses import replace
    from tests.test_placement import stock
    from tests.test_servers_api import Gateway, _env
    from tests.fleet_files import write
    from vllm_lb.cluster_run import ClusterRun
    from vllm_lb.config import Config
    from vllm_lb.hub import Hub
    from vllm_lb.proxy import Proxy
    write(tmp_path, fleet_text + STAGED)
    stock(tmp_path, "node-1", {mia27b_tag(): {"id": IMAGE_ID, "bytes": 30_000_000_000}}, stored=False,
          image=(mia27b_tag(), None))
    cfg = replace(Config.from_env(_env(tmp_path)), listen_host="127.0.0.1", listen_port=0)
    hub = Hub(cfg)
    run = ClusterRun(cfg, hub, None)
    run.start(None)
    from tests.fakes import RoomyHw
    proxy = Proxy(cfg, hub, cluster_switch=None, run=run, hw=RoomyHw())
    proxy.start()
    g = Gateway(tmp_path, proxy, hub, run)
    g.off("pair")
    g.box_ready = {"node-1": ""}

    class BoxSetupSaid:
        def problem(self, box, ssh):
            assert ssh == "operator@192.0.2.10", ssh
            return g.box_ready[box]

        def view(self):
            return {"boxes": {}}
    proxy.box_setup = BoxSetupSaid()

    class StagedThere:
        """node-1's models store as its ssh would answer: every staged folder the node mounts is there (STAGED), none
        stamped — the look before a Start (servers_api.look_at) asks it."""
        def probe(self, box, ssh, paths):
            return {p: True for p in paths}

        def markers(self, box, ssh, paths):
            return {p: None for p in paths}
    proxy.servers_api.provisioner._remote = StagedThere()
    return g


@pytest.fixture
def declared(library, tmp_path):
    """`_gateway` with the local recipe server `tf` declared on node-1."""
    from vllm_lb import node_control as nc
    g = _gateway(tmp_path, text())
    g.node = nc.node_dir(g.hub.cluster_cfgs["tf"].cluster_state_path)
    g.state = g.hub.cluster_cfgs["tf"].cluster_state_path
    yield g
    g.proxy.stop()


@pytest.fixture
def bare(library, tmp_path):
    """`_gateway` with no recipe server on node-1 yet (node-1's node_ports 8200-8201 free)."""
    g = _gateway(tmp_path, text(port="").replace(TF_ENTRY, ""))
    yield g
    g.proxy.stop()


def test_a_drop_on_one_box_writes_the_lowest_unheld_port_of_its_range(bare):
    drop = {"recipe": TF27, "group": "pair", "box": "node-1", "target": "1x-gb10"}
    status, body = bare.call("POST", "/lb/servers", drop)
    assert status == 201, body
    entry = bare.fleet()["servers"][body["server"]]
    assert (entry["control"], entry["boxes"], entry["port"]) == ("local", ["node-1"], 8200), entry
    assert bare.run.cfg.fleet.servers[body["server"]].url == "http://192.0.2.10:8200"


def test_a_drop_on_a_box_with_every_port_taken_is_refused_naming_node_ports(bare):
    from tests.fleet_files import write
    taken = "".join(f"  held{p}:\n    load_balancer: none\n    control: local\n    boxes: [node-1]\n"
                    f"    recipe: {TF27}\n    target: 1x-gb10\n    port: {p}\n" for p in (8200, 8201))
    write(bare.tmp_path, text(port="").replace(TF_ENTRY, taken) + STAGED)
    assert bare.call("POST", "/lb/fleet/reload")[0] == 200
    status, body = bare.call("POST", "/lb/servers", {"recipe": TF27, "group": "pair", "box": "node-1",
                                                     "target": "1x-gb10"})
    assert status == 409 and "node_ports" in body["error"]["message"], body
    assert set(bare.fleet()["servers"]) >= {"held8200", "held8201"} and len(
        [s for s in bare.fleet()["servers"].values() if s.get("recipe") == TF27]) == 2


def test_its_first_switch_writes_the_intent_with_the_boxs_image_id(declared):
    from vllm_lb import node_control as nc
    status, body = declared.proxy.servers_api.switch_up("tf", {"recipe": TF27, "target": "1x-gb10"})
    assert status == 202, body
    wish = nc.IntentStore(declared.state).read()
    assert wish["state"] == nc.UP and wish["launch"]["image"] == IMAGE_ID and wish["launch"]["model"] == TF27, wish


def test_a_start_with_no_image_on_its_box_is_refused_naming_it(declared, tmp_path):
    from tests.test_placement import stock
    stock(tmp_path, "node-1", {}, stored=False, image=(mia27b_tag(), None))
    status, body = declared.proxy.servers_api.switch_up("tf", {"recipe": TF27, "target": "1x-gb10"})
    assert status == 409 and body["error"]["type"] == "image_missing", body
    assert mia27b_tag() in body["error"]["message"] and "node-1" in body["error"]["message"], body


def test_its_start_asks_no_host_applier(declared):
    """No report.json in its node dir — nothing on node-1 reports: the gateway is its applier (node_remote.py)."""
    from vllm_lb import node_control as nc
    assert not os.path.exists(os.path.join(declared.node, nc.REPORT))
    status, body = declared.proxy.servers_api.switch_up("tf", {"recipe": TF27, "target": "1x-gb10"})
    assert status == 202, body


def test_a_start_on_a_box_box_setup_has_not_passed_is_refused_naming_the_box(declared):
    from vllm_lb import node_control as nc
    declared.box_ready["node-1"] = "box node-1 did not pass box setup: ssh: exit 255: No route to host"
    status, body = declared.proxy.servers_api.switch_up("tf", {"recipe": TF27, "target": "1x-gb10"})
    assert status == 503 and body["error"]["type"] == "box_not_ready", body
    assert "node-1" in body["error"]["message"] and "No route to host" in body["error"]["message"], body
    assert nc.IntentStore(declared.state).read() is None, "nothing written"


def test_its_stop_is_written_while_its_box_is_away(declared):
    """The gateway applies it once the box answers; a Remove waits for that (servers_api `_off`)."""
    from vllm_lb import node_control as nc
    from vllm_lb.servers_api import _Kept
    assert declared.proxy.servers_api.switch_up("tf", {"recipe": TF27, "target": "1x-gb10"})[0] == 202
    declared.box_ready["node-1"] = "box node-1 did not pass box setup: ssh: exit 255: No route to host"
    kept = _Kept(None)
    declared.proxy._switch_body(kept, {"enabled": False}, "tf")
    assert kept.status == 200, kept.body
    wish = nc.IntentStore(declared.state).read()
    assert (wish["state"], wish["launch"]["image"]) == (nc.DOWN, IMAGE_ID), "the image of the node it stops"


def test_a_stop_of_a_recipe_server_never_started_writes_nothing(declared):
    """Every Start writes the image id into the wish: none means no node was ever asked for — a Remove of a server
    whose provisioning never finished must not be held up by a stop that has nothing to stop."""
    from vllm_lb import node_control as nc
    from vllm_lb.servers_api import _Kept
    kept = _Kept(None)
    declared.proxy._switch_body(kept, {"enabled": False}, "tf")
    assert kept.status == 200 and "never started" in kept.body["detail"], kept.body
    assert nc.IntentStore(declared.state).read() is None


def test_without_box_setup_a_start_is_refused_naming_the_box(declared):
    declared.proxy.box_setup = None
    status, body = declared.proxy.servers_api.switch_up("tf", {"recipe": TF27, "target": "1x-gb10"})
    assert status == 503 and "node-1" in body["error"]["message"] and "box setup" in body["error"]["message"], body


def test_the_27bs_rows_claim_no_api_their_tensorfold_does_not_serve():
    """TensorFold v0.6.0 (c4646171) server/http.py routes chat/completions, completions and Responses only, and the
    gateway translates only for a server the fleet opts in: a row run by it says OpenAI chat, never an Anthropic API."""
    import json
    rows = {m["id"]: m for m in json.loads((LIBRARY_DIR / "models.json").read_text())["models"]}
    for rid in (TF27, "qwen3.8-27b-tensorfold-mlx"):
        said = rows[rid]["chat"]["source"] + rows[rid]["task"]["source"]
        assert "Anthropic API" not in said and "Anthropic chat API" not in said, (rid, said)
        assert "c4646171" in said and "protocol_not_served" in said, (rid, said)
    from vllm_lb.images import build_of
    assert build_of("tensorfold", "mia27b").protocols.value == ("openai_chat",), "the build it runs states the same"


# ── a second one-box server on the SAME box, and replicas across boxes ─────────────────────────────────────────

def test_two_drops_on_one_box_with_room_for_both_are_two_servers_on_two_ports_behind_one_load_balancer(library,
                                                                                                    tmp_path):
    """The board's second drop of the 27B onto node-1 (a box with room for two: `_room_for_two`): the second
    server is `<name>-2` on the next unheld port of node_ports, behind the same load balancer as the first and after it in
    its loose order — two replicas of one model on one box. A third, whose need would exceed the box's
    pool, is refused, and the refusal carries the GiB sum against the bound (the blockers' full sentences)."""
    _room_for_two(library)
    # three ports on node-1: the third drop, past the pool, starts only once the operator says anyway
    g = _gateway(tmp_path, text(port="").replace(TF_ENTRY, "").replace("last: 8201}", "last: 8202}"))
    try:
        drop = {"recipe": TF27, "group": "pair", "box": "node-1", "target": "1x-gb10", "load_balancer": "chat"}
        made = [g.call("POST", "/lb/servers", drop) for _ in range(2)]
        assert [s for s, _ in made] == [201, 201], made
        names = [b["server"] for _, b in made]
        assert names == ["qwen27b-tf", "qwen27b-tf-2"], names
        servers = g.fleet()["servers"]
        assert [(servers[n]["boxes"], servers[n]["port"], servers[n]["load_balancer"]) for n in names] == \
            [(["node-1"], 8200, "chat"), (["node-1"], 8201, "chat")]
        assert [g.run.cfg.fleet.servers[n].url for n in names] == ["http://192.0.2.10:8200", "http://192.0.2.10:8201"]
        assert g.fleet()["load_balancers"]["chat"]["loose"][-2:] == names
        status, body = g.call("POST", "/lb/servers", drop)
        assert status == 409 and body["error"]["type"] == "server_blocked" and body["error"]["kind"] == "box_busy", body
        said = " ".join(body["error"]["blockers"])
        assert "box node-1's 114.21 GiB (128 GB of RAM (gb10) less 5 GiB kept free (memory_free.ram_gib))" in said and all(n in said for n in names) and "GiB >" in said, body
        assert "qwen27b-tf-3" not in g.fleet()["servers"], "a refused drop writes nothing"
        # INFORM, NEVER REFUSE (operator 2026-12-05): the refusal says it may be overridden, and the operator's
        # `anyway: true` starts it, the warnings said beside the answer
        assert body["error"]["overridable"] is True and body["error"]["warnings"] == body["error"]["blockers"], body
        status, body = g.call("POST", "/lb/servers", {**drop, "anyway": True})
        assert status == 201 and body["server"] == "qwen27b-tf-3", body
        assert any("GiB >" in w for w in body["warnings"]), body
        assert g.fleet()["servers"]["qwen27b-tf-3"]["boxes"] == ["node-1"]
    finally:
        g.proxy.stop()


def test_the_runners_plus_is_one_more_server_of_the_same_recipe_and_target_on_the_named_load_balancer(library, tmp_path):
    """The Recipe runner's "+" on a running recipe server (recipe_runner.js `rrStartBody` from `rrMoreOptions`) posts
    the server's recipe, ONE placement of its target on a box it picked, and the server's load balancer BY NAME:
    one more replica server, behind that load balancer, after the first in its order — and the box is the one
    named, never the gateway's choice."""
    _room_for_two(library)
    g = _gateway(tmp_path, text(port="").replace(TF_ENTRY, ""))
    try:
        first = {"recipe": TF27, "placements": [{"group": "pair", "box": "node-1", "target": "1x-gb10"}],
                 "load_balancer": "chat"}
        status, body = g.call("POST", "/lb/servers", first)
        assert status == 201, body
        (a,) = body["servers"]
        status, body = g.call("POST", "/lb/servers", first)     # "+": same recipe, target and load balancer
        assert status == 201, body
        (b,) = body["servers"]
        assert (a["load_balancer"], b["load_balancer"]) == ("chat", "chat"), body
        servers = g.fleet()["servers"]
        assert servers[b["server"]]["recipe"] == TF27 and servers[b["server"]]["target"] == "1x-gb10"
        assert servers[b["server"]]["boxes"] == ["node-1"]
        assert g.fleet()["load_balancers"]["chat"]["loose"][-2:] == [a["server"], b["server"]]
    finally:
        g.proxy.stop()


def _replicas_on_two_load_balancers() -> str:
    """The 27B as two local recipe servers: `tf` on node-1 behind chat, `tf2` on node-2 behind chat2."""
    twin = (f"  tf2:\n    load_balancer: chat2\n    control: local\n    boxes: [node-2]\n"
            f"    recipe: {TF27}\n    target: 1x-gb10\n    port: 8200\n")
    t = text().replace("  tf:\n    load_balancer: none\n", "  tf:\n    load_balancer: chat\n")
    t = t.replace("    api_address: 192.0.2.11\n", "    api_address: 192.0.2.11\n" + LIMITS, 1)
    t = t.replace("  node-2-classic: {load_balancer: chat, control: broker, url: http://192.0.2.11:8000, boxes: [node-2]}\n",
                  twin).replace("loose: [[pair, node-2-classic]]}", "loose: [pair, tf]}")
    return t + "  chat2: {port: none, task: chat, default: false, names: [], loose: [tf2]}\n"


def test_a_request_naming_the_model_reaches_its_replicas_on_every_load_balancer_and_the_less_loaded_answers(library):
    """load_balancers.resolve step 1 (NAMED): a request naming a model may be answered by every server serving it that
    any load balancer routes to — so `tf` (chat) and `tf2` (chat2) are both in the Route, read from the real fleet
    file; and the router (`choose` → `pick`, shallowest queue first) sends it to the less loaded of the two."""
    from vllm_lb.config import Config, topology_of
    from vllm_lb.router import choose, route
    from vllm_lb.state import CLUSTER, Backend, Snapshot
    fleet = parse_fleet(_replicas_on_two_load_balancers(), "fleet.yml")
    cfg = Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="", fleet=fleet, **topology_of(fleet))
    name = fleet.servers["tf"].model.spec.served_name

    def snap(tf_running: int, tf2_running: int) -> Snapshot:
        bs = [Backend(url=fleet.servers[s].url, kind=CLUSTER, live=True, cluster=s, served_models=(name,), max_model_len=131072,
                      depth_known=True, running=n) for s, n in (("tf", tf_running), ("tf2", tf2_running))]
        return Snapshot(now=100.0, backends=bs, leases=[], last_request_at=None, last_pressure_at=None, db_ok=True,
                        extra={"clusters": {b.cluster: {"held": True, "max_depth": 8} for b in bs}})

    found = route(snap(0, 0), cfg, model=name)
    assert set(found.servers) == {"tf", "tf2"} and not found.error, found
    assert choose(snap(3, 0), cfg, model=name).cluster == "tf2"
    assert choose(snap(0, 3), cfg, model=name).cluster == "tf"


def test_a_box_with_a_broker_classic_server_is_refused_on_the_tile_and_at_start_never_a_500(library, tmp_path):
    """A box whose classic server the broker leases (control: broker) cannot also carry a recipe server that reserves
    it: the broker would know both by the box's label (config.topology_of refuses that fleet). The board says so on the
    place and a Start is refused naming it — the fleet write must never be what finds it out (a 500 on the live fleet,
    2026-12-04: a classic server beside the runner's 27B on its box)."""
    t = HEADS.replace("    api_address: 192.0.2.10\n", "    api_address: 192.0.2.10\n" + LIMITS, 1)
    assert "node-1-classic: {load_balancer: chat, control: broker" in t
    g = _gateway(tmp_path, t)
    try:
        status, body = g.call("POST", "/lb/servers", {"recipe": TF27, "load_balancer": "chat",
                                                      "placements": [{"group": "pair", "box": "node-1", "target": "1x-gb10"}]})
        assert status == 409 and "node-1-classic" in body["error"]["message"], (status, body)
        assert body["error"]["refusals"][0]["kind"] == "box_busy", body
        assert not [n for n, s in g.fleet()["servers"].items() if s.get("recipe")], "nothing written"
    finally:
        g.proxy.stop()


def test_the_lane_clash_names_the_box_and_classic_server_it_found_not_the_first_box():
    """config.lane_clash returns the box it found shared with a classic server and that server's name — the refusal is
    built from them (placement), never from the place's first box, which may hold no classic server at all."""
    from vllm_lb.config import lane_clash
    fleet = parse_fleet(HEADS, "fleet.yml")
    assert "node-1" in fleet.backends and "node-2" in fleet.backends
    free = next(b for b in fleet.boxes if b not in fleet.backends)
    clash = lane_clash(fleet, "x", "local", True, [free, "node-2"])
    assert (clash.box, clash.server) == ("node-2", "node-2-classic") and "node-2-classic" in clash.text, clash
    assert not lane_clash(fleet, "x", "local", True, [free])
    assert not lane_clash(fleet, "x", "local", False, ["node-1"]), "reserve: false holds no lane"
    assert not lane_clash(fleet, "x", "ssh", True, ["node-1", "node-2"]), "an ssh pair takes no broker lease"


def test_a_box_with_a_broker_lane_is_an_explicit_shared_option_written_reserve_false(library, tmp_path):
    """EXPLICIT SHARE (2026-12-04): a box carrying the broker's classic lane is an option the board offers SAYING it
    shares — `shares` names the classic server and the full sentence — and a Start that carries `share: true` for that
    place writes the server with `reserve: false` (as a hand-written node beside the broker is), which the loader
    accepts. The user chose it on the row: no substitution. Without `share` the place is refused as before."""
    t = HEADS.replace("    api_address: 192.0.2.10\n", "    api_address: 192.0.2.10\n" + LIMITS, 1)
    g = _gateway(tmp_path, t)
    try:
        status, board = g.call("GET", "/lb/board")
        assert status == 200, board
        r = next(x for x in board["recipes"] if x["id"] == TF27)
        (p,) = [x for x in r["placements"] if x["boxes"] == ["node-1"] and x["target"] == "1x-gb10"]
        assert p["shares"]["server"] == "node-1-classic" and "reserve: false" in p["shares"]["reason"], p
        assert not [b for b in r["blocked"] if b["boxes"] == ["node-1"] and b["target"] == "1x-gb10"], r["blocked"]
        status, body = g.call("POST", "/lb/servers", {"recipe": TF27, "load_balancer": "chat",
                                                      "placements": [{"group": "pair", "box": "node-1",
                                                                      "target": "1x-gb10", "share": True}]})
        assert status == 201, body
        (made,) = body["servers"]
        entry = g.fleet()["servers"][made["server"]]
        assert entry["reserve"] is False and entry["boxes"] == ["node-1"], entry
        from vllm_lb.config import topology_of
        from vllm_lb.fleet import parse_fleet as pf
        topology_of(pf(yaml.safe_dump(g.fleet()), "fleet.yml"))   # the loader takes reserve: false beside the lane
    finally:
        g.proxy.stop()


@pytest.mark.parametrize("share", ["true", False, 1])
def test_share_is_only_the_word_true(library, tmp_path, share):
    """`share` is said only as JSON true — any other value is a malformed place (400), never read as a yes."""
    t = HEADS.replace("    api_address: 192.0.2.10\n", "    api_address: 192.0.2.10\n" + LIMITS, 1)
    g = _gateway(tmp_path, t)
    try:
        status, body = g.call("POST", "/lb/servers", {"recipe": TF27, "load_balancer": "chat", "placements": [
            {"group": "pair", "box": "node-1", "target": "1x-gb10", "share": share}]})
        assert status == 400, (status, body)
    finally:
        g.proxy.stop()


def test_an_unshared_start_writes_no_reserve_and_share_without_a_lane_changes_nothing(library, tmp_path):
    """THE DANGEROUS DIRECTION: `reserve: false` only where a shared place was ticked. A recipe server on a box with no
    classic lane keeps its broker lease (no `reserve` key) — started without share, and started WITH share: true on a
    place that clashes with nothing (no lane to share, so nothing is written for it)."""
    _room_for_two(library)
    g = _gateway(tmp_path, text(port="").replace(TF_ENTRY, ""))
    try:
        assert "node-1-classic" not in yaml.safe_dump(g.fleet()), "node-1 carries no classic lane"
        made = []
        for extra in ({}, {"share": True}):
            status, body = g.call("POST", "/lb/servers", {"recipe": TF27, "load_balancer": "chat", "placements": [
                {"group": "pair", "box": "node-1", "target": "1x-gb10", **extra}]})
            assert status == 201, (extra, body)
            made.append(body["servers"][0]["server"])
        servers = g.fleet()["servers"]
        for name in made:
            assert "reserve" not in servers[name], (name, servers[name])
    finally:
        g.proxy.stop()


def test_a_one_box_recipe_server_on_a_box_with_no_models_store_is_refused_at_load():
    """Its node mounts the checkpoints from its box's models store (fleet.recipe_node_wiring EDGE_MODELS_DIR): a box
    that states none is refused when the fleet is READ, naming the key — never an AttributeError in the node loop on
    every cycle (seen on the demo gateway, 2026-12-04)."""
    t = text()
    node1 = t[t.index("  node-1:"):t.index("  node-2:")]
    bare = node1.replace(f"    storage: {{models: /srv/models, images: {STORE}}}\n", "")
    assert bare != node1
    with pytest.raises(ValueError, match=r"boxes\.node-1\.storage\.models"):
        parse_fleet(t.replace(node1, bare), "fleet.yml")
    images_only = node1.replace(f"    storage: {{models: /srv/models, images: {STORE}}}\n", f"    storage: {{images: {STORE}}}\n")
    assert images_only != node1
    # a store block naming no models folder: the storage block itself takes both (fleet.Storage), so the loader
    # refuses it there, naming models — a box's storage, when stated, always has its models folder
    with pytest.raises(ValueError, match=r"boxes\.node-1\.storage takes models, images; missing models"):
        parse_fleet(t.replace(node1, images_only), "fleet.yml")


# ── a HAND-STAGED checkpoint is probed on its box before a place says "nothing first" (live run, 2026-12-04: the
#    board offered a box with no steps, and the node found no Qwen3.8-27B-NVFP4 there) ─────────────────────────────

def _placed_staged(tmp_path, staged: dict | None, *, unreachable: str = "", monkeypatch=None, unpinned=False):
    """Place the 27B on node-1 with its checkpoints STAGED BY HAND (the reference fleet names them), node-1's docker
    holding the image, and node-1's models store recorded as holding `staged` (rel → inventory state; None: never
    probed for them). `unreachable`: the last probe of them could not reach node-1 (every one UNKNOWN, that why)."""
    from tests.test_placement import _off, _run, pins, stock
    from vllm_lb import inventory, placement, catalog as cat_mod
    from vllm_lb.catalog import ModelCatalog
    from vllm_lb.fleet import catalog_deployment
    from tests.fleet_files import REFERENCE_CHECKPOINTS
    fleet = text(port="").replace(TF_ENTRY, "") + REFERENCE_CHECKPOINTS + "\n"
    cfg, hub, run = _run(tmp_path, fleet)
    _off(hub, "pair")
    pins_dir = pins(tmp_path)
    tag = mia27b_tag()
    item = inventory.image_item("tensorfold", "mia27b", "nvidia-sm121", tag=tag, pins_dir=pins_dir)
    stock(tmp_path, "node-1", {tag: {"id": IMAGE_ID, "bytes": 30_000_000_000}}, stored=False, image=(tag, item))
    inv = inventory.Inventory(str(tmp_path / "inventory"))
    if staged is not None:
        rows = {}
        for rel, state in staged.items():
            it = inventory.staged_item(rel)
            rows[it.key] = inventory.Presence("node-1", it.key, state, f"/srv/models/{rel}",
                                              why=unreachable or f"node-1 has no {it.label} at /srv/models/{rel}")
        inv.record(inventory.BoxReport("node-1", 2.0, unreachable, rows, {}, None, {}))
    if unpinned:
        from dataclasses import replace
        real = cat_mod.library_sources()
        s = real[TF27]
        monkeypatch.setattr(cat_mod, "library_sources", lambda: {**real, TF27: replace(
            s, weights=replace(s.weights, revision="main"))})
    catalog = ModelCatalog.load(deployment=catalog_deployment(yaml.safe_load(fleet), "fleet.yml"))
    assert not catalog.get(TF27).in_store, "staged by hand"
    return placement.place(run, TF27, "pair", "node-1", target="1x-gb10", catalog=catalog, inventory=inv,
                           pins_dir=pins_dir, share=True)


WEIGHTS27, DRAFT27 = "Qwen3.8-27B-NVFP4", "Qwen3.8-27B-DFlash2"


def test_a_staged_checkpoint_seen_on_its_box_needs_nothing_first(library, tmp_path):
    from vllm_lb import inventory
    p = _placed_staged(tmp_path, {WEIGHTS27: inventory.UNSTAMPED, DRAFT27: inventory.PRESENT})
    assert (p.lit, p.reason) == (True, "") and [s for s in p.provision if s.get("staged")] == [], p.provision


def test_a_staged_checkpoint_missing_on_its_box_is_downloaded_to_that_folder_from_its_pinned_source(library, tmp_path):
    from vllm_lb import inventory
    from vllm_lb.catalog import library_sources
    p = _placed_staged(tmp_path, {WEIGHTS27: inventory.ABSENT, DRAFT27: inventory.UNSTAMPED})
    assert (p.lit, p.reason) == (True, ""), p
    (step,) = [s for s in p.provision if s.get("staged")]
    w = library_sources()[TF27].weights
    assert (step["what"], step["phase"], step["box"], step["staged"], step["source"]) == \
        ("weights", "download", "node-1", WEIGHTS27, w.key), step
    assert step["path"] == f"/srv/models/{WEIGHTS27}" and "checkpoints.qwen3.8-27b-tensorfold-nvfp4.path" in step["why"]


def test_a_staged_checkpoint_missing_with_no_pinned_source_refuses_the_place_naming_the_key_and_box(library, tmp_path,
                                                                                                   monkeypatch):
    from vllm_lb import inventory
    p = _placed_staged(tmp_path, {WEIGHTS27: inventory.ABSENT, DRAFT27: inventory.PRESENT}, monkeypatch=monkeypatch,
                       unpinned=True)
    assert p.reason and p.kind == "no_source", p
    assert "checkpoints.qwen3.8-27b-tensorfold-nvfp4.path" in p.reason and "node-1" in p.reason and WEIGHTS27 in p.reason


def test_a_staged_checkpoint_never_asked_about_is_an_inventory_step_the_start_asks_first(library, tmp_path):
    p = _placed_staged(tmp_path, None)
    assert (p.lit, p.reason) == (True, ""), p
    assert {(s["phase"], s["staged"]) for s in p.provision if s.get("staged")} == \
        {("inventory", WEIGHTS27), ("inventory", DRAFT27)}, p.provision


def test_a_box_the_probe_could_not_reach_refuses_the_place_naming_it_never_fits(library, tmp_path):
    from vllm_lb import inventory
    p = _placed_staged(tmp_path, {WEIGHTS27: inventory.UNKNOWN, DRAFT27: inventory.UNKNOWN},
                       unreachable="node-1: ssh: connect to host 192.0.2.10 port 22: Connection timed out")
    assert p.reason and p.kind == "unreachable" and "node-1" in p.reason and "Connection timed out" in p.reason, p


def test_the_start_probes_a_staged_one_box_models_folders_before_it_plans(library, tmp_path):
    """look_at asks the head's models store for each staged folder the node mounts (the same items the place reads),
    so a Start plans from what the box holds NOW."""
    from vllm_lb import inventory, recipes
    g = _gateway(tmp_path, text(port="").replace(TF_ENTRY, ""))
    try:
        r = recipes.library()[TF27]
        keys = [i.key for i in g.proxy.servers_api._model_items(r, r.targets["1x-gb10"])]
        assert keys == [inventory.staged_item("Qwen3.8-27B-NVFP4").key, inventory.staged_item("Qwen3.8-27B-DFlash2").key]
    finally:
        g.proxy.stop()


def test_a_pair_target_of_a_hand_staged_model_gets_no_staged_step(tmp_path):
    """Its ranks search the models roots (MODELS_SEARCH_DIRS), not one box's store: placement.staged_steps never
    probes or fetches for a two-box target."""
    from tests.test_placement import NATIVE, _off, _run, native_tag, pins, stock
    from tests.fleet_files import REFERENCE_CHECKPOINTS
    from vllm_lb import inventory, placement
    from vllm_lb.catalog import ModelCatalog
    from vllm_lb.fleet import catalog_deployment
    fleet = HEADS + REFERENCE_CHECKPOINTS + "\n"
    cfg, hub, run = _run(tmp_path, fleet)
    _off(hub, "pair")
    for b in ("node-1", "node-2"):
        stock(tmp_path, b, {native_tag(): {"id": "sha256:" + "a" * 64, "bytes": 21_000_000_000}})
    catalog = ModelCatalog.load(deployment=catalog_deployment(yaml.safe_load(fleet), "fleet.yml"))
    assert not catalog.get(NATIVE).in_store, "staged by hand"
    p = placement.place(run, NATIVE, "pair", target="2x-gb10", catalog=catalog,
                        inventory=inventory.Inventory(str(tmp_path / "inventory")), pins_dir=pins(tmp_path))
    assert p.target == "2x-gb10" and not [s for s in p.provision if s.get("staged") is not None], p.provision


class _StagedJob:
    """What provision.ModelStep._staged reads of its job: the fleet, the head's holders, the box's answer whether a
    folder is there (`there`), the record, the phase — and every fetch it would start (`fetched`)."""

    def __init__(self, fleet, holders=(), there=False):
        from types import SimpleNamespace
        self.name, self.said, self.fetched, self.recorded = "qwen27b-tf", [], [], []
        self.p = SimpleNamespace(fleet=lambda: fleet, holders=lambda box: list(holders),
                                 prepare_problem=lambda box, name: (
                                     f"{box} is busy with {', '.join(holders)} and is needed to prepare this recipe: "
                                     f"their memory is not stated" if holders else ""),
                                 record=lambda box, rel: self.recorded.append((box, rel)),
                                 remote=SimpleNamespace(probe=lambda box, ssh, paths: {x: there for x in paths}))

    def past(self, why):
        from vllm_lb.provision import StepFailed      # no `anyway` on this job: a guard fails the step (inform.py)
        raise StepFailed(why)

    def say(self, name, said, *a, **kw):
        self.said.append(said)


def _staged_step(monkeypatch, job):
    from tests.fleet_files import REFERENCE_CHECKPOINTS
    from vllm_lb import provision, recipes
    from vllm_lb.catalog import ModelCatalog
    from vllm_lb.fleet import catalog_deployment
    step = provision.ModelStep()
    monkeypatch.setattr(step, "_download", lambda j, item, rel: job.fetched.append(("download", rel)) or "/dl/" + rel)
    monkeypatch.setattr(step, "_stage", lambda j, head, src, dest, item: job.fetched.append(("stage", dest)))
    r = recipes.library()[TF27]
    spec = ModelCatalog.load(deployment=catalog_deployment(yaml.safe_load(text() + REFERENCE_CHECKPOINTS), "f")).get(TF27)
    return lambda: step._staged(job, r, r.targets["1x-gb10"], spec, "node-1")


def test_a_staged_fetch_waits_for_no_one_it_fails_naming_the_server_holding_the_head(library, monkeypatch):
    """The head is needed WHOLE to stage a checkpoint onto it (R7): another server holding node-1 fails the job naming
    it, and nothing is fetched."""
    from vllm_lb import provision
    job = _StagedJob(parsed(), holders=("other-node",), there=False)
    with pytest.raises(provision.StepFailed, match="node-1 is busy with other-node and is needed to prepare this recipe"):
        _staged_step(monkeypatch, job)()
    assert job.fetched == []


def test_a_staged_folder_with_no_pinned_source_fails_the_job_naming_the_key_and_the_box(library, monkeypatch):
    """The guard behind the place's refusal: a Start that got past it (the folder vanished after the look) with no
    pinned source fails naming checkpoints.<id>.<key> and the box — never a guess at what to fetch."""
    from dataclasses import replace
    from vllm_lb import catalog as cat_mod, provision
    real = cat_mod.library_sources()
    s = real[TF27]
    monkeypatch.setattr(cat_mod, "library_sources", lambda: {**real, TF27: replace(s, weights=replace(s.weights,
                                                                                                      revision="main"))})
    job = _StagedJob(parsed(), there=False)
    with pytest.raises(provision.StepFailed) as exc:
        _staged_step(monkeypatch, job)()
    assert "checkpoints.qwen3.8-27b-tensorfold-nvfp4.path" in str(exc.value) and "node-1" in str(exc.value), exc.value
    assert job.fetched == []


def test_a_staged_folder_there_is_left_as_staged_and_a_missing_one_is_fetched_into_it(library, monkeypatch):
    job = _StagedJob(parsed(), there=True)
    _staged_step(monkeypatch, job)()
    assert job.fetched == [] and [rel for _, rel in job.recorded] == ["Qwen3.8-27B-NVFP4", "Qwen3.8-27B-DFlash2"]
    job = _StagedJob(parsed(), there=False)
    _staged_step(monkeypatch, job)()
    assert ("stage", "/srv/models/Qwen3.8-27B-NVFP4") in job.fetched, job.fetched


def test_a_staged_folder_with_a_stamp_not_ours_is_there_never_downloaded_into(library, tmp_path):
    """A hand-staged folder is the operator's: whatever its .verified says (unreadable, another repo), the probe's
    FOREIGN means the folder IS there — no download is announced into it and nothing refuses it (never write into an
    existing folder)."""
    from vllm_lb import inventory
    p = _placed_staged(tmp_path, {WEIGHTS27: inventory.FOREIGN, DRAFT27: inventory.PRESENT})
    assert (p.lit, p.reason) == (True, "") and [s for s in p.provision if s.get("staged")] == [], p.provision


# ── switching version in place (servers_api `version`; operator, 2026-12-15) ─────────────────────────

TF27_UNC = f"{TF27}-unc"


def _two_versions(library) -> None:
    """The copied library's 27B with a second version: the same weights' row under another id and served name."""
    import json
    for name, key, field in (("models.json", "models", "id"), ("measurements.json", "measurements", "model")):
        doc = json.loads((library / name).read_text())
        row = json.loads(json.dumps(next(m for m in doc[key] if m[field] == TF27)))
        row[field] = TF27_UNC
        if key == "models":
            row["served_name"] = "Test/27B-Uncensored"
        doc[key].append(row)
        (library / name).write_text(json.dumps(doc))
    p = library / "recipes" / TF27 / "recipe.yml"
    t = p.read_text()
    assert "version: null\nversions: {}\n" in t
    p.write_text(t.replace("version: null\nversions: {}\n",
                           f"version: Original\nversions:\n  {TF27_UNC}: {{label: Uncensored, name: tf-unc}}\n"))


@pytest.fixture
def versioned(library, tmp_path, monkeypatch):
    """`declared`, the 27B's recipe having two versions, both staged."""
    import sys
    from vllm_lb import node_control as nc
    _two_versions(library)
    monkeypatch.setattr(sys.modules[__name__], "STAGED", STAGED + f"  {TF27_UNC}: {{path: Qwen3.8-27B-Unc, draft: Qwen3.8-27B-DFlash2}}\n")
    monkeypatch.setenv("LB_FLEET", str(tmp_path / "fleet.yml"))     # the gateway's catalog reads ITS fleet's folders
    g = _gateway(tmp_path, text())
    g.state = g.hub.cluster_cfgs["tf"].cluster_state_path
    g.nc = nc
    yield g
    g.proxy.stop()


def test_a_stopped_server_switches_version_in_place_keeping_its_settings(versioned):
    g = versioned
    g.off("tf")
    store = g.nc.IntentStore(g.state)
    store.write(g.nc.DOWN, {"model": TF27, "image": IMAGE_ID, "max_num_seqs": 2}, now=1.0)
    before = g.fleet()["servers"]["tf"]
    status, body = g.call("POST", "/lb/servers/tf/version", {"model": TF27_UNC})
    assert status == 200 and body == {"server": "tf", "recipe": TF27_UNC, "version": "Uncensored"}, body
    assert g.fleet()["servers"]["tf"] == {**before, "recipe": TF27_UNC}, "only its recipe: name, box, port stay"
    wish = store.read()
    assert (wish["state"], wish["launch"]) == (g.nc.DOWN, {"model": TF27_UNC, "image": IMAGE_ID, "max_num_seqs": 2})
    g.off("tf")
    status, body = g.call("POST", "/lb/servers/tf", {"enabled": True})
    assert status == 200, body
    assert (body["desired"]["launch"]["model"], body["desired"]["launch"]["max_num_seqs"]) == (TF27_UNC, 2)


def test_a_running_server_never_switches_version(versioned):
    g = versioned
    g.hub.set_cluster({**(g.hub.cluster_views.get("tf") or {}), "state": "running"}, "tf")
    status, body = g.call("POST", "/lb/servers/tf/version", {"model": TF27_UNC})
    assert status == 409 and body["error"]["type"] == "server_not_off", body
    assert g.fleet()["servers"]["tf"]["recipe"] == TF27


def _up(g, **launch):
    """`tf` started by the operator and serving."""
    store = g.nc.IntentStore(g.state)
    store.write(g.nc.UP, {"model": TF27, "image": IMAGE_ID, **launch}, now=1.0)
    g.hub.set_cluster({**(g.hub.cluster_views.get("tf") or {}), "state": "running"}, "tf")
    return store


def _switching(g):
    return next(s for s in g.call("GET", "/lb/board")[1]["servers"] if s["name"] == "tf")["switching"]


def test_a_running_server_is_unloaded_then_loaded_as_the_version_at_the_same_settings(versioned):
    g, api = versioned, versioned.proxy.servers_api
    store = _up(g, max_num_seqs=2, kv_cache_memory=8 * 2**30)
    entry = g.fleet()["servers"]["tf"]
    status, body = g.call("POST", "/lb/servers/tf/version", {"model": TF27_UNC, "restart": True})
    assert (status, body.get("switching"), body.get("version")) == (202, True, "Uncensored"), body
    assert store.read()["state"] == g.nc.DOWN, "unloaded first"
    assert (_switching(g)["version"], _switching(g)["step"], _switching(g)["error"]) == ("Uncensored", "unload", "")
    g.hub.set_cluster({**g.hub.cluster_views["tf"], "state": "finishing"}, "tf")
    api.tick()
    assert (g.fleet()["servers"]["tf"]["recipe"], store.read()["state"]) == (TF27, g.nc.DOWN), "never loaded on top of it"
    g.off("tf")
    api.tick()
    assert g.fleet()["servers"]["tf"] == {**entry, "recipe": TF27_UNC}, "the same server, its recipe alone changed"
    wish = store.read()
    assert wish["state"] == g.nc.UP
    assert wish["launch"] == {"model": TF27_UNC, "image": IMAGE_ID, "max_num_seqs": 2, "kv_cache_memory": 8 * 2**30}
    assert _switching(g) is None
    n = wish["id"]
    api.tick()
    assert store.read()["id"] == n, "done once"


def test_a_switch_waits_for_the_freed_memory_then_says_why_it_did_not_start(versioned, monkeypatch):
    g, api = versioned, versioned.proxy.servers_api
    store = _up(g)
    assert g.call("POST", "/lb/servers/tf/version", {"model": TF27_UNC, "restart": True})[0] == 202
    short = {"why": "node-1 has 10 GiB free"}
    monkeypatch.setattr(g.proxy, "_start_memory", lambda *a: short["why"])
    g.off("tf")
    t = api.clock()
    api.tick(t)
    assert (store.read()["state"], _switching(g)["step"], _switching(g)["error"]) == (g.nc.DOWN, "start", "")
    api.tick(t + 121)
    assert "node-1 has 10 GiB free" in _switching(g)["error"] and store.read()["state"] == g.nc.DOWN
    short["why"] = ""
    api.tick(t + 130)
    assert store.read()["state"] == g.nc.DOWN, "a switch that gave up starts nothing by itself"
    assert g.call("POST", "/lb/servers/tf", {"enabled": True})[0] == 200
    assert _switching(g) is None and store.read()["state"] == g.nc.UP


@pytest.mark.parametrize("enabled", [True, False])
def test_the_operators_own_start_or_stop_ends_a_switch(versioned, enabled):
    g, api = versioned, versioned.proxy.servers_api
    store = _up(g)
    assert g.call("POST", "/lb/servers/tf/version", {"model": TF27_UNC, "restart": True})[0] == 202
    assert g.call("POST", "/lb/servers/tf", {"enabled": enabled})[0] == 200
    assert _switching(g) is None
    g.off("tf")
    api.tick()
    assert (g.fleet()["servers"]["tf"]["recipe"], store.read()["state"]) == (TF27, g.nc.UP if enabled else g.nc.DOWN)


def test_a_version_not_on_the_box_is_fetched_once_the_server_is_unloaded_then_started_there(versioned, monkeypatch):
    g, api = versioned, versioned.proxy.servers_api
    store = _up(g, max_num_seqs=2)

    class OnlyTheOriginal:
        def probe(self, box, ssh, paths):
            return {p: "Unc" not in p for p in paths}

        def markers(self, box, ssh, paths):
            return {p: None for p in paths}
    api.provisioner._remote = OnlyTheOriginal()
    started = []
    monkeypatch.setattr(api.provisioner, "start", lambda name, **kw: started.append((name, kw)))
    status, body = g.call("POST", "/lb/servers/tf/version", {"model": TF27_UNC, "restart": True})
    assert status == 202 and store.read()["state"] == g.nc.DOWN, body
    api.tick()
    assert started == [], "nothing fetched beside it while it still runs"
    g.off("tf")
    api.tick()
    assert [(n, kw["recipe"], kw["settings"]) for n, kw in started] == [("tf", TF27_UNC, {"max_num_seqs": 2})]
    assert g.fleet()["servers"]["tf"]["recipe"] == TF27_UNC and _switching(g) is None


def test_a_drop_of_another_version_on_a_box_its_recipe_runs_on_is_refused_naming_the_server(versioned):
    g = versioned
    _up(g)
    status, body = g.call("POST", "/lb/servers", {"recipe": TF27_UNC, "group": "pair", "box": "node-1",
                                                  "target": "1x-gb10", "anyway": True})
    assert (status, body["error"]["type"], body["error"]["server"]) == (409, "recipe_on_box", "tf"), body
    assert "/lb/servers/tf/version" in body["error"]["message"]
    status, body = g.call("POST", "/lb/servers", {"recipe": TF27, "group": "pair", "box": "node-1",
                                                  "target": "1x-gb10", "anyway": True})
    assert status == 201, "the same version again is a replica"


def test_a_server_of_a_version_is_named_by_its_recipe_and_joins_its_load_balancer(versioned):
    g = versioned
    assert g.call("POST", "/lb/servers/tf/attach", {"load_balancer": "chat"})[0] == 200
    assert g.call("DELETE", "/lb/servers/tf")[0] == 202              # its box free for another server of the recipe
    status, body = g.call("POST", "/lb/servers", {"recipe": TF27_UNC, "group": "pair", "box": "node-1",
                                                  "target": "1x-gb10", "anyway": True})
    assert status == 201, body
    assert not body["server"].endswith("unc") and body["load_balancer"] == "chat", body


def test_a_switch_file_nobody_can_read_is_said_and_starts_nothing(versioned):
    import os
    g = versioned
    store = _up(g)
    with open(os.path.join(os.path.dirname(g.state), "switching.json"), "w") as f:
        f.write("{")
    g.proxy.servers_api.tick()
    assert "cannot be read" in _switching(g)["error"] and store.read()["state"] == g.nc.UP


def _switch(g, model=TF27_UNC, **more):
    return g.call("POST", "/lb/servers/tf/version", {"model": model, "restart": True, **more})


def _beside(g, **launch):
    """A second server up on `tf`'s box; its name."""
    status, body = g.call("POST", "/lb/servers", {"recipe": TF27, "group": "pair", "box": "node-1", "target": "1x-gb10",
                                                  "anyway": True})
    assert status == 201, body
    name = body["server"]
    g.nc.IntentStore(g.hub.cluster_cfgs[name].cluster_state_path).write(
        g.nc.UP, {"model": TF27, "image": IMAGE_ID, **launch}, now=2.0)
    g.hub.set_cluster({**(g.hub.cluster_views.get(name) or {}), "state": "running"}, name)
    return name


def test_a_server_sharing_its_box_switches_when_both_fit_and_is_the_operators_call_when_not(versioned):
    g, small = versioned, {"kv_cache_memory": 8 * 2**30}
    store = _up(g, **small)
    other = _beside(g, **small)
    assert _switch(g)[0] == 202, "judged at the version's own need, which fits beside the other"
    assert _switch(g, TF27)[0] == 202
    g.nc.IntentStore(g.hub.cluster_cfgs[other].cluster_state_path).write(
        g.nc.UP, {"model": TF27, "image": IMAGE_ID, "kv_cache_memory": 70 * 2**30}, now=3.0)
    g.call("POST", "/lb/servers/tf", {"enabled": False})
    store.write(g.nc.UP, {"model": TF27, "image": IMAGE_ID, **small}, now=4.0)
    status, body = _switch(g)
    assert (status, body["error"].get("overridable"), store.read()["state"]) == (409, True, g.nc.UP), body
    assert _switch(g, anyway=True)[0] == 202


def test_what_would_refuse_the_version_is_said_before_the_server_is_unloaded(versioned, monkeypatch):
    from vllm_lb.load_balancers import Window, model_key
    g = versioned
    store = _up(g, max_model_len=65536)
    assert g.call("POST", "/lb/servers/tf/attach", {"load_balancer": "chat"})[0] == 200
    g.proxy.window_records.replace({("chat", model_key(TF27_UNC)): Window(131072, "other", how="operator", at=1.0)})
    status, body = _switch(g)
    assert (status, body["error"]["type"]) == (409, "context_window_fixed"), body
    g.proxy.window_records.replace({})
    monkeypatch.setattr(g.proxy.servers_api, "image_id", lambda server: (None, "no image"))
    assert _switch(g)[1]["error"]["type"] == "image_missing"
    assert store.read()["state"] == g.nc.UP and _switching(g) is None, "still up, nothing begun"


def test_a_server_started_anyway_comes_back_anyway(versioned, monkeypatch):
    g, api = versioned, versioned.proxy.servers_api
    store = _up(g)
    monkeypatch.setattr(g.proxy, "_start_memory", lambda *a: "node-1 has 10 GiB free")
    status, body = _switch(g)
    assert (status, body["error"]["type"], body["error"]["overridable"]) == (409, "box_memory_short", True), body
    assert store.read()["state"] == g.nc.UP
    assert _switch(g, anyway=True)[0] == 202
    g.off("tf")
    t = api.clock()
    api.tick(t)
    assert store.read()["state"] == g.nc.DOWN and "10 GiB" in _switching(g)["waiting"], "the freed memory first"
    api.tick(t + 31)
    assert store.read()["state"] == g.nc.UP and _switching(g) is None


def test_a_box_not_contacted_yet_is_waited_for(versioned):
    g, api = versioned, versioned.proxy.servers_api
    store = _up(g)
    assert _switch(g)[0] == 202
    g.off("tf")
    g.box_ready["node-1"] = "its first contact is pending"
    t = api.clock()
    for dt in (0, 500, 1000):
        api.tick(t + dt)
    assert (_switching(g)["error"], store.read()["state"]) == ("", g.nc.DOWN)
    assert "first contact" in _switching(g)["waiting"]
    g.box_ready["node-1"] = ""
    api.tick(t + 1001)
    assert store.read()["state"] == g.nc.UP and _switching(g) is None


@pytest.mark.parametrize("how", ["crash", "disk full", "the operator's Start"])
def test_a_switch_cut_between_its_two_files_is_mended(versioned, monkeypatch, how):
    g, api = versioned, versioned.proxy.servers_api
    store = _up(g, max_num_seqs=2)
    assert _switch(g)[0] == 202
    g.off("tf")
    write = g.nc.IntentStore.write

    class Crash(BaseException):
        pass

    def broken(self, *a, **k):
        raise Crash() if how == "crash" else OSError("disk full")
    monkeypatch.setattr(g.nc.IntentStore, "write", broken)
    if how == "crash":
        with pytest.raises(Crash):
            api.tick()
    else:
        api.tick()
        assert (_switching(g)["error"], _switching(g)["waiting"]) == ("", "disk full")
    monkeypatch.setattr(g.nc.IntentStore, "write", write)
    assert (g.fleet()["servers"]["tf"]["recipe"], store.read()["launch"]["model"]) == (TF27_UNC, TF27)
    g.off("tf")
    if how == "the operator's Start":
        assert g.call("POST", "/lb/servers/tf", {"enabled": True})[0] == 200
    else:
        api.tick()
    wish = store.read()
    assert (wish["state"], wish["launch"]["model"], wish["launch"]["max_num_seqs"]) == (g.nc.UP, TF27_UNC, 2)
    assert _switching(g) is None


def test_a_server_being_switched_keeps_its_box(versioned):
    g = versioned
    _up(g)
    assert _switch(g)[0] == 202
    g.off("tf")
    assert g.run.holding("tf"), "off, and coming back: nothing else takes the room"
    g.call("POST", "/lb/servers/tf", {"enabled": False})
    assert not g.run.holding("tf")


def test_a_switch_under_way_can_be_turned_round(versioned):
    g, api = versioned, versioned.proxy.servers_api
    store = _up(g, max_num_seqs=2)
    assert _switch(g)[0] == 202
    assert _switch(g)[1]["error"]["type"] == "version_switching"
    assert g.call("POST", "/lb/servers/tf/version", {"model": TF27})[1]["error"]["type"] == "version_switching"
    assert _switch(g, TF27)[0] == 202
    g.off("tf")
    api.tick()
    wish = store.read()
    assert (g.fleet()["servers"]["tf"]["recipe"], wish["state"], wish["launch"]["model"]) == (TF27, g.nc.UP, TF27)
    assert wish["launch"]["max_num_seqs"] == 2 and _switching(g) is None


def test_turned_round_while_it_unloads_its_room_is_judged_at_the_start(versioned, monkeypatch):
    g = versioned
    _up(g)
    assert _switch(g)[0] == 202
    g.hub.set_cluster({**g.hub.cluster_views["tf"], "state": "unloading"}, "tf")
    monkeypatch.setattr(g.proxy, "_start_memory", lambda *a: "node-1 has 10 GiB free")
    assert _switch(g, TF27)[0] == 202, "its own memory, still counted as used"


def test_a_remove_asked_while_the_switch_is_carried_on_wins(versioned, monkeypatch):
    g, api = versioned, versioned.proxy.servers_api
    store = _up(g)
    assert _switch(g)[0] == 202
    g.off("tf")
    switching, asked = api.switching, []

    def reads(name):
        s = switching(name)
        if name == "tf" and not asked:
            asked.append(g.call("DELETE", "/lb/servers/tf")[0])
        return s
    monkeypatch.setattr(api, "switching", reads)
    api.tick()
    assert asked == [202] and api.pending("tf") is not None and store.read()["state"] == g.nc.DOWN


def test_a_switch_file_missing_a_key_is_said_and_the_tick_goes_on(versioned):
    import json
    import os
    g = versioned
    _up(g)
    with open(os.path.join(os.path.dirname(g.state), "switching.json"), "w") as f:
        json.dump({"model": TF27_UNC, "step": "unload"}, f)
    g.proxy.servers_api.tick()
    assert "not a version switch" in _switching(g)["error"]


@pytest.mark.parametrize("server, model, kind", [
    ("tf", "qwen3.8-27b-nvidia-nvfp4", "not_a_version"), ("tf", TF27, "version_unchanged"),
    ("pair", TF27, "server_has_no_recipe")])
def test_a_version_switch_refuses_what_is_no_version_of_it(versioned, server, model, kind):
    versioned.off("tf")
    status, body = versioned.call("POST", f"/lb/servers/{server}/version", {"model": model})
    assert status == 409 and body["error"]["type"] == kind, body


def test_a_version_whose_files_are_not_on_the_box_is_refused_and_nothing_written(versioned):
    g = versioned
    g.off("tf")

    class OnlyTheOriginal:
        def probe(self, box, ssh, paths):
            return {p: "Unc" not in p for p in paths}

        def markers(self, box, ssh, paths):
            return {p: None for p in paths}
    g.proxy.servers_api.provisioner._remote = OnlyTheOriginal()
    status, body = g.call("POST", "/lb/servers/tf/version", {"model": TF27_UNC})
    assert status == 409 and body["error"]["type"] in ("version_not_on_box", "recipe_unplaceable"), body
    assert "verify" not in body["error"]["message"] and "node-1" in body["error"]["message"], body
    assert g.fleet()["servers"]["tf"]["recipe"] == TF27


def test_the_board_says_each_versions_recipe_label_and_file(versioned):
    rows = {r["id"]: r for r in versioned.call("GET", "/lb/board")[1]["recipes"]}
    assert (rows[TF27]["recipe"], rows[TF27]["version"]) == (TF27, "Original")
    assert (rows[TF27_UNC]["recipe"], rows[TF27_UNC]["version"]) == (TF27, "Uncensored") and rows[TF27_UNC]["file"]


def test_a_stopped_server_is_renamed_keeping_its_place_order_and_settings(versioned):
    import os
    g = versioned
    g.off("tf")
    store = g.nc.IntentStore(g.state)
    store.write(g.nc.DOWN, {"model": TF27, "image": IMAGE_ID, "max_num_seqs": 2}, now=1.0)
    assert g.call("POST", "/lb/servers/tf/attach", {"load_balancer": "chat"})[0] == 200
    names = list(g.fleet()["servers"])
    entry = g.fleet()["servers"]["tf"]
    status, body = g.call("POST", "/lb/servers/tf/rename", {"name": "qwen27b"})
    assert (status, body) == (200, {"server": "qwen27b", "was": "tf"}), body
    assert list(g.fleet()["servers"]) == [("qwen27b" if n == "tf" else n) for n in names]
    assert g.fleet()["servers"]["qwen27b"] == entry
    assert "qwen27b" in [s for e in g.fleet()["load_balancers"]["chat"]["loose"] for s in (e if isinstance(e, list) else [e])]
    moved = g.nc.IntentStore(g.hub.cluster_cfgs["qwen27b"].cluster_state_path).read()
    assert moved["launch"]["max_num_seqs"] == 2 and not os.path.exists(os.path.dirname(g.state))


@pytest.mark.parametrize("name, kind", [("tf", "name_taken"), ("pair", "name_taken"), ("bad name!", "invalid_request")])
def test_a_rename_to_a_name_in_use_or_no_name_is_refused(versioned, name, kind):
    versioned.off("tf")
    status, body = versioned.call("POST", "/lb/servers/tf/rename", {"name": name})
    assert body["error"]["type"] == kind, body


def test_a_running_server_is_not_renamed(versioned):
    g = versioned
    _up(g)
    status, body = g.call("POST", "/lb/servers/tf/rename", {"name": "other"})
    assert (status, body["error"]["type"]) == (409, "server_not_off") and "tf" in g.fleet()["servers"], body
