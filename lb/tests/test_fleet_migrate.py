"""`python -m vllm_lb.fleet migrate <old fleet file>` — a fleet file of an older shape, rewritten
(docs/design/load-balancers.md §4; docs/design/box-groups.md, Migration). The gateway never reads an old shape; the
operator runs this once.

Step 1 (a file of `clusters:` / `backends:`): the routing the old file had — per task one load balancer, the task's
default cluster and (chat) the classic servers walked as one, every cluster attached to its task's. Step 2 (2026-12-03),
on its output or on a file of servers that state `ranks`: box groups, each server's `boxes`, interconnect on the
boxes, what it cannot derive marked REQUIRED (exit 3).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from vllm_lb.fleet import main, parse_fleet
from vllm_lb.fleet_migrate import REQUIRED_MARK, migrate, run

FIXTURES = Path(__file__).parent / "fixtures" / "fleet_migrate"


def fill(text: str, gateway: str = "node-1") -> str:
    """`text` with step 2's REQUIRED lines filled as an operator would: the gateway's box, memory_free, the RoCE ports."""
    text = re.sub(rf"^{REQUIRED_MARK}gateway: .*$", f"gateway: {{box: {gateway}}}", text, flags=re.M)
    text = re.sub(rf"^{REQUIRED_MARK}memory_free: .*$", "memory_free: {ram_gib: 5, vram_gib: 0.5}", text, flags=re.M)
    return re.sub(rf"^(\s+){REQUIRED_MARK}roce: .*$", r"\1roce: {hcas: [mlx_a, mlx_b], gid_index: 3}", text, flags=re.M)

BOXES = """
boxes:
  node-1:
    hostname: node-1-host
    label: node-1-gpu
    platform: linux/arm64
    ssh: operator@192.0.2.10
    cards: [{index: 0, type: gb10, serves: true}]
  node-2:
    hostname: node-2-host
    label: node-2-gpu
    platform: linux/arm64
    ssh: operator@192.0.2.11
    cards: [{index: 0, type: gb10, serves: true}]
"""
SOLO = """  solo:
    hostname: solo-host
    label: solo-gpu
    platform: linux/amd64
    node_limits: {memory_gib: 24, cpus: 16, pids: 4096, nice: 10, crash_restarts: 5}
    cards: [{index: 0, type: rtx5090, serves: true}]
"""
PAIR_OLD = """  pair:
    control: ssh
    iface: bond0
    link: roce
    url: http://192.0.2.10:8100
    ram_usable_fraction: 0.98
    max_num_batched_tokens: 8192
    ranks:
      - {box: node-1, interconnect: 198.51.100.1}
      - {box: node-2, interconnect: 198.51.100.2}
"""
NODE_OLD = """  gui:
    control: none
    protocols: [anthropic_messages, openai_chat]
    model: mai-ui-2b
    url: http://198.51.100.20:8000
    ranks: [{box: solo}]
"""
ONE = BOXES + "clusters:\n" + PAIR_OLD + "backends:\n  node-1: {url: http://192.0.2.10:8000}\n"
TWO = (BOXES + SOLO + "clusters:\n" + PAIR_OLD.replace("    control: ssh\n", "    control: ssh\n    run_at_boot: true\n    default: true\n")
       + NODE_OLD.replace("    control: none\n", "    control: none\n    run_at_boot: true\n") + "backends: {}\n")


def test_one_cluster_and_a_classic_server_become_one_default_load_balancer_walking_both_as_one():
    fleet = parse_fleet(fill(migrate(ONE, "old.yml")), "new.yml")
    assert {n: lb.view() for n, lb in fleet.load_balancers.items()} == {"chat": {
        "name": "chat", "task": "chat", "default": True, "names": [], "loose": [["pair", "node-1-classic"]],
        "port": None}}
    assert fleet.servers["pair"].load_balancer == "chat"
    assert [(b.name, b.box, b.url) for b in fleet.backends.values()] == [("node-1-classic", "node-1", "http://192.0.2.10:8000")]


def test_the_default_flag_becomes_the_load_balancers_loose_and_the_other_cluster_stays_named_only():
    fleet = parse_fleet(fill(migrate(TWO, "old.yml")), "new.yml")
    assert fleet.load_balancers["chat"].view()["loose"] == ["pair"]
    assert {n: c.load_balancer for n, c in fleet.servers.items()} == {"pair": "chat", "gui": "chat"}


def test_each_task_gets_its_own_load_balancer():
    speech = TWO.replace("model: mai-ui-2b", "model: parakeet-tdt-0.6b-v3").replace(
        "protocols: [anthropic_messages, openai_chat]", "protocols: [openai_transcriptions]")
    fleet = parse_fleet(fill(migrate(speech, "old.yml")), "new.yml")
    assert {n: (lb.task, lb.view()["loose"]) for n, lb in fleet.load_balancers.items()} == {
        "chat": ("chat", ["pair"]), "transcription": ("transcription", ["gui"])}
    assert fleet.servers["gui"].load_balancer == "transcription"


def test_every_other_key_is_carried_as_it_was():
    printed = migrate(TWO, "old.yml")
    assert "run_at_boot" not in printed, "retired 2026-12-03: dropped (step 3)"
    fleet = parse_fleet(fill(printed), "new.yml")
    pair = fleet.servers["pair"]
    assert (pair.iface, pair.link, pair.ram_usable_fraction, pair.max_num_batched_tokens) == (
        "bond0", "roce", 0.98, 8192)
    assert fleet.servers["gui"].model.ref == "mai-ui-2b"


def test_a_file_already_in_the_new_shape_is_refused_not_rewritten():
    with pytest.raises(ValueError, match="already states box_groups"):
        migrate(fill(migrate(ONE, "old.yml")), "new.yml")


def test_the_command_prints_the_file_and_refuses_in_one_line(tmp_path, capsys):
    old = tmp_path / "fleet.yml"
    old.write_text(ONE)
    assert main(["migrate", str(old)]) == 3          # printed; the gateway's box and the RoCE ports are REQUIRED
    out = capsys.readouterr().out
    assert parse_fleet(fill(out), "printed.yml").load_balancers["chat"].default
    old.write_text("boxes: 3\n")
    assert main(["migrate", str(old)]) == 78 and "refused" in capsys.readouterr().err


def test_the_migrated_file_routes_as_the_old_flags_did():
    """The table the old shape amounted to — per task one load balancer walking its default cluster beside the classic
    servers (`load_balancers.derived`, what the gateway routed by) — is the table the migrated file states."""
    from vllm_lb.fleet import routing_servers
    from vllm_lb.load_balancers import derived
    speech = TWO.replace("model: mai-ui-2b", "model: parakeet-tdt-0.6b-v3").replace(
        "protocols: [anthropic_messages, openai_chat]", "protocols: [openai_transcriptions]")
    for old, flags, classic in ((ONE, [("pair", "chat", True, None, ())], ("node-1-classic",)),
                                (TWO, [("pair", "chat", True, None, ()), ("gui", "chat", False, "mai-ui-2b", ())], ()),
                                (speech, [("pair", "chat", True, None, ()),
                                          ("gui", "transcription", True, "parakeet-tdt-0.6b-v3", ())], ())):
        fleet = parse_fleet(fill(migrate(old, "old.yml")), "new.yml")
        was, now = derived(flags, classic=classic), routing_servers(fleet.load_balancers, fleet.servers, fleet.backends)
        assert {n: lb.view() for n, lb in now.load_balancers.items()} == {n: lb.view() for n, lb in was.load_balancers.items()}
        assert now.servers == was.servers


def test_a_model_the_library_does_not_know_is_refused_naming_it():
    with pytest.raises(ValueError, match="clusters.gui.model 'no-such-model'"):
        migrate(TWO.replace("model: mai-ui-2b", "model: no-such-model"), "old.yml")


# ── the operator's comments survive; what the loader will still refuse is said ───────────────────────

COMMENTED = """# the lab's fleet: the pair, a GUI node, a classic server
boxes:
  node-1:
    hostname: node-1-host
    label: node-1-gpu
    platform: linux/arm64
    ssh: operator@192.0.2.10   # the head
    cards: [{index: 0, type: gb10, serves: true}]
  node-2:
    hostname: node-2-host
    label: node-2-gpu
    platform: linux/arm64
    ssh: operator@192.0.2.11
    cards: [{index: 0, type: gb10, serves: true}]
  solo:
    hostname: solo-host
    label: solo-gpu
    platform: linux/amd64
    # the node container's bounds, measured 2026-10-17
    node_limits: {memory_gib: 24, cpus: 16, pids: 4096, nice: 10, crash_restarts: 5}
    cards: [{index: 0, type: rtx5090, serves: true}]

clusters:   # every engine
  pair:   # the TP=2 pair
    control: ssh
    run_at_boot: true
    default: true   # a loose name comes here
    iface: bond0
    link: roce
    url: http://192.0.2.10:8100
    ram_usable_fraction: 0.98   # the rest is the reserve
    max_num_batched_tokens: 8192
    ranks:
      - {box: node-1, interconnect: 198.51.100.1}
      - {box: node-2, interconnect: 198.51.100.2}   # the second rank

  gui:
    # the 2B GUI agent
    control: none
    run_at_boot: true
    model: mai-ui-2b
    url: http://198.51.100.20:8000
    ranks: [{box: solo}]

backends:
  # broker_parrot's sidecar
  node-1: {url: http://192.0.2.10:8000}   # on the head

# where the checkpoints live
checkpoints:
  mai-ui-2b: {path: MAI-UI-2B}
"""


def _comments(text):
    return [ln[ln.index("#"):].strip() for ln in text.splitlines() if "#" in ln]


def test_every_comment_of_the_old_file_is_in_the_migrated_one_and_it_is_the_same_deployment():
    from vllm_lb import yamlfile
    from vllm_lb.fleet_migrate import reemit
    out = run(COMMENTED, "old.yml")
    for comment in _comments(COMMENTED):
        assert comment in out.text, comment
    assert yamlfile.parse(out.text, "new.yml") == yamlfile.parse(reemit(COMMENTED, "old.yml").text, "plain.yml")
    assert "clusters:" not in out.text and "backends:" not in out.text and "default: true   #" not in out.text
    # an untouched line is byte for byte the operator's; a moved key's comment goes with it
    for line in ("    ssh: operator@192.0.2.10   # the head", "    ram_usable_fraction: 0.98   # the rest is the reserve"):
        assert line in out.text.splitlines(), line


def test_a_server_that_must_state_its_protocols_is_named_and_marked_where_the_line_goes():
    from vllm_lb.fleet_migrate import rewrite
    out = rewrite(COMMENTED, "old.yml")
    assert out.needs_protocols == ("gui",)
    lines = out.text.splitlines()
    at = lines.index("  gui:")
    assert lines[at + 1] == "    load_balancer: chat"
    assert lines[at + 2].startswith("    # REQUIRED before this file loads — protocols: [") and "openai_chat" in lines[at + 2]
    both = run(COMMENTED, "old.yml")
    assert both.needs_protocols == ("gui",)
    with pytest.raises(ValueError, match="servers.gui: control none needs protocols"):
        parse_fleet(fill(both.text), "new.yml")
    stated = fill(both.text).replace(lines[at + 2], "    protocols: [anthropic_messages, openai_chat]")
    assert parse_fleet(stated, "new.yml").servers["gui"].protocols
    assert rewrite(ONE, "old.yml").needs_protocols == ()


def test_the_command_exits_non_zero_naming_the_servers_the_loader_will_refuse(tmp_path, capsys):
    old = tmp_path / "fleet.yml"
    old.write_text(COMMENTED)
    assert main(["migrate", str(old)]) == 3
    out, err = capsys.readouterr()
    assert "# the 2B GUI agent" in out and "load_balancers:" in out
    said = [line for line in err.strip().splitlines() if not line.startswith(("fleet: dropped ", "fleet: stated "))]
    assert len(said) == 2 and "gui" in said[0] and "protocols" in said[0] and "fleet check" in said[0]
    assert "gateway.box" in said[1] and "box_groups.pair.roce" in said[1]


def test_a_file_that_cannot_be_edited_line_by_line_is_refused_naming_the_plain_form(tmp_path, capsys):
    from vllm_lb.fleet_migrate import rewrite
    flow = ONE.replace("clusters:\n" + PAIR_OLD, "clusters: {pair: {control: ssh, iface: bond0, link: roce, "
                       "url: 'http://192.0.2.10:8100', ram_usable_fraction: 0.98, max_num_batched_tokens: 8192, "
                       "ranks: [{box: node-1, interconnect: 198.51.100.1}, {box: node-2, interconnect: 198.51.100.2}]}}\n")
    with pytest.raises(ValueError, match="--plain"):
        rewrite(flow, "old.yml")
    old = tmp_path / "fleet.yml"
    old.write_text(flow)
    assert main(["migrate", "--plain", str(old)]) == 3
    out, err = capsys.readouterr()
    assert "add them by hand" in err and "gateway.box" in err and "memory_free" in err
    out = out.replace("box_groups:", "gateway: {box: node-1}\nmemory_free: {ram_gib: 5, vram_gib: 0.5}\nbox_groups:").replace(
        "    api_port: 8100\n", "    api_port: 8100\n    roce: {hcas: [mlx_a], gid_index: 3}\n")
    assert parse_fleet(out, "printed.yml").servers["pair"].load_balancer == "chat"


# ── step 2: box groups (2026-12-03) ─────────────────────────────────────────────────────────────────────────────────

def test_step_two_prints_the_committed_v2_file_from_v1():
    """A broker, a local and a none server plus TWO ssh servers on one box pair: one `pair` group (the servers' shared
    boxes, named after the first), a one-box group for every other box, every rank → boxes, each interconnect on its
    box, the ssh servers' iface/link/ram_usable_fraction/url moved to the group (their comments with them)."""
    out = run((FIXTURES / "v1.yml").read_text(), "v1.yml")
    assert out.text == (FIXTURES / "v2.yml").read_text()
    assert out.required == ("gateway.box", "memory_free", "box_groups.pair.roce")


def test_the_v2_file_loads_once_its_required_lines_are_filled():
    v2 = (FIXTURES / "v2.yml").read_text()
    with pytest.raises(ValueError, match="memory_free"):
        parse_fleet(v2, "v2.yml")
    assert "run_at_boot" not in v2, "retired 2026-12-03: step 3 dropped every one v1 states"
    fleet = parse_fleet(fill(v2, gateway="gw"), "v2.yml")
    assert list(fleet.box_groups) == ["pair", "solo", "watch", "gw"] and fleet.root_group == "gw"
    pair, b = fleet.servers["pair"], fleet.servers["pair-b"]
    assert (pair.group, pair.url, pair.iface, pair.link, pair.ram_usable_fraction) == (
        "pair", "http://192.0.2.10:8100", "bond0", "roce", 0.98)
    assert (b.group, b.url, b.max_num_batched_tokens) == ("pair", "http://192.0.2.10:8100", 16384)
    assert [(r.box, r.interconnect) for r in pair.ranks] == [("node-1", "198.51.100.1"), ("node-2", "198.51.100.2")]
    assert pair.ranks[1].kv_offload.disk == "node-1"
    assert fleet.servers["gui"].group == "solo" and fleet.servers["observed"].group == "watch"
    assert fleet.backends["node-1"].name == "node-1-classic"


def test_the_command_exits_3_while_a_required_line_remains(tmp_path, capsys):
    old = tmp_path / "fleet.yml"
    old.write_text((FIXTURES / "v1.yml").read_text())
    assert main(["migrate", str(old)]) == 3
    out, err = capsys.readouterr()
    assert REQUIRED_MARK + "gateway: {box: <" in out and "CLUSTER_IB_HCA" in out
    assert "gateway.box" in err and "box_groups.pair.roce" in err


def test_a_pre_12_02_file_runs_step_one_then_step_two_never_reading_servers_as_groups():
    out = run(COMMENTED, "old.yml")
    from vllm_lb import yamlfile
    doc = yamlfile.parse(out.text, "new.yml")
    assert "clusters" not in doc and set(doc["box_groups"]) == {"pair", "solo"}
    assert doc["servers"]["pair"]["boxes"] == ["node-1", "node-2"] and "ranks" not in doc["servers"]["pair"]
    assert doc["servers"]["node-1-classic"]["boxes"] == ["node-1"]
    assert doc["box_groups"]["pair"] == {"boxes": ["node-1", "node-2"], "link": "roce", "iface": "bond0",
                                         "ram_usable_fraction": 0.98, "api_port": 8100}


def test_every_comment_survives_step_two():
    v1 = (FIXTURES / "v1.yml").read_text()
    out = run(v1, "v1.yml").text
    for comment in _comments(v1):
        assert comment in out, comment


def test_ssh_servers_on_one_group_that_disagree_are_refused_naming_both():
    v1 = (FIXTURES / "v1.yml").read_text().replace("    iface: bond0\n    link: roce\n    url: http://192.0.2.10:8100\n"
                                                    "    ram_usable_fraction: 0.98\n    max_num_batched_tokens: 16384",
                                                    "    iface: eth0\n    link: roce\n    url: http://192.0.2.10:8100\n"
                                                    "    ram_usable_fraction: 0.98\n    max_num_batched_tokens: 16384")
    with pytest.raises(ValueError, match="servers pair and pair-b disagree on box_groups.pair's iface"):
        run(v1, "v1.yml")


def test_a_half_migrated_file_is_refused_by_the_loader_naming_migrate():
    """servers/load balancers but no box_groups (the 2026-12-02 shape): the loader names the command."""
    with pytest.raises(ValueError, match="migrate"):
        parse_fleet((FIXTURES / "v1.yml").read_text(), "v1.yml")


# ── the command line: one migrate, whichever module is run ───────────────────────────────────────────────────────────

def _cli(*args: str, cwd: Path) -> "subprocess.CompletedProcess[str]":
    import subprocess
    import sys
    return subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True, timeout=120,
                          cwd=Path(__file__).parent.parent, env={"PYTHONPATH": str(Path(__file__).parent.parent),
                                                                "PATH": "/usr/local/bin:/usr/bin:/bin",
                                                                "MODELS_SEARCH_DIRS": str(cwd)})


def test_running_the_migrate_module_itself_migrates_exactly_as_the_fleet_command_does(tmp_path):
    """`python -m vllm_lb.fleet_migrate <file>` had no __main__: it printed nothing and exited 0 — a no-op that read as
    success. It runs the ONE migrate (`python -m vllm_lb.fleet migrate`): same stdout, stderr and exit code."""
    old = FIXTURES / "v1.yml"
    via_fleet = _cli("vllm_lb.fleet", "migrate", str(old), cwd=tmp_path)
    via_module = _cli("vllm_lb.fleet_migrate", str(old), cwd=tmp_path)
    assert via_fleet.stdout.strip(), via_fleet.stderr
    assert (via_module.returncode, via_module.stdout, via_module.stderr) == (
        via_fleet.returncode, via_fleet.stdout, via_fleet.stderr)


def test_the_migrate_module_run_without_a_file_refuses_naming_the_command(tmp_path):
    r = _cli("vllm_lb.fleet_migrate", cwd=tmp_path)
    assert r.returncode != 0 and not r.stdout
    assert "python -m vllm_lb.fleet migrate" in r.stderr, r.stderr


# ── step 3: retired server keys (2026-12-03) ─────────────────────────────────────────────────────────────────────────

def _grouped_with_boot() -> str:
    """A file already in box groups (step 2 done) that still states `run_at_boot` — block style with a comment, and a
    flow mapping on one line."""
    from tests.fleet_files import PARALLEL
    return PARALLEL.replace("    control: ssh\n", "    control: ssh\n    run_at_boot: true     # boots in 4 min, 2026-11-02\n"
                            ).replace("  node-1-classic: {load_balancer: chat, control: broker,",
                                      "  node-1-classic: {load_balancer: chat, run_at_boot: false, control: broker,")


def test_step_three_drops_run_at_boot_from_a_grouped_file_keeping_its_comment():
    from tests.fleet_files import PARALLEL
    out = run(_grouped_with_boot(), "fleet.yml")
    assert "run_at_boot" not in out.text and out.dropped == ("servers.pair.run_at_boot",
                                                             "servers.node-1-classic.run_at_boot")
    assert "    # boots in 4 min, 2026-11-02\n" in out.text, "the deployment's history stays, on a line of its own"
    assert "  node-1-classic: {load_balancer: chat, control: broker," in out.text
    assert parse_fleet(out.text, "fleet.yml") == parse_fleet(PARALLEL, "fleet.yml"), "the same deployment"
    assert out.required == () and out.needs_protocols == ()


def test_step_three_names_each_key_dropped_on_stderr_and_exits_0(tmp_path, capsys):
    old = tmp_path / "fleet.yml"
    old.write_text(_grouped_with_boot())
    assert main(["migrate", str(old)]) == 0
    err = capsys.readouterr().err.strip().splitlines()
    assert [line.split(":", 2)[1].strip() for line in err] == ["dropped servers.pair.run_at_boot",
                                                               "dropped servers.node-1-classic.run_at_boot"]
    assert all("every launchable server is in the run" in line for line in err)


def test_the_plain_form_drops_it_too(tmp_path, capsys):
    from vllm_lb.fleet_migrate import reemit
    out = reemit(_grouped_with_boot(), "fleet.yml")
    assert "run_at_boot" not in out.text and len(out.dropped) == 2


def test_a_grouped_file_with_nothing_retired_is_still_nothing_to_migrate():
    from tests.fleet_files import PARALLEL
    with pytest.raises(ValueError, match="nothing to migrate"):
        run(PARALLEL, "fleet.yml")


# ── step 5: retired top-level blocks (2026-12-05) ────────────────────────────────────────────────────────────────

def _with_panel(flow: bool = False) -> str:
    """A grouped file of before 2026-12-05: it still states the panel's default style — a block with comments, after
    the boxes and before the servers (the history above and below it is the operator's), or one flow line."""
    from tests.fleet_files import PARALLEL
    block = ("panel: {style: glass}   # 2026-10-31\n" if flow
             else "panel:                  # the look every browser opens in, 2026-10-31\n"
                  "  # glass reads best on the wall screen\n  style: glass\n")
    return PARALLEL.replace("servers:\n", "# the panel, then the servers\n" + block + "servers:\n", 1)


@pytest.mark.parametrize("flow", [False, True])
def test_step_five_drops_the_retired_panel_block_keeping_every_other_line(flow):
    from tests.fleet_files import PARALLEL
    out = run(_with_panel(flow), "fleet.yml")
    assert "panel:" not in out.text and "style: glass" not in out.text and out.dropped == ("panel",)
    assert "# the panel, then the servers\nservers:\n" in out.text, "the operator's other lines stay, byte for byte"
    assert parse_fleet(out.text, "fleet.yml") == parse_fleet(PARALLEL, "fleet.yml"), "the same deployment"
    assert out.required == () and out.needs_protocols == ()


def test_step_five_names_the_block_dropped_on_stderr_and_exits_0(tmp_path, capsys):
    old = tmp_path / "fleet.yml"
    old.write_text(_with_panel())
    assert main(["migrate", str(old)]) == 0
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("fleet: dropped panel: retired (2026-12-05) — "), err
    assert "Customize switch" in err[0] and "POST /lb/appearance" in err[0]


def test_the_plain_form_drops_the_panel_block_too():
    from tests.fleet_files import PARALLEL
    from vllm_lb.fleet_migrate import reemit
    out = reemit(_with_panel(), "fleet.yml")
    assert out.dropped == ("panel",) and "panel" not in yaml_keys(out.text)
    assert parse_fleet(out.text, "fleet.yml") == parse_fleet(PARALLEL, "fleet.yml")


def yaml_keys(text: str) -> list:
    """The top-level keys of a fleet document."""
    import yaml
    return list(yaml.safe_load(text))


def test_the_boot_refusal_of_panel_names_the_migrate_command():
    from vllm_lb.fleet import RETIRED_FLEET_KEYS
    assert "python -m vllm_lb.fleet migrate" in RETIRED_FLEET_KEYS["panel"][0]


# ── step 4: every load balancer states its port (2026-12-04) ──────────────────────────────────────────────

def _portless() -> str:
    """A grouped file of before 2026-12-04: its load balancers state no `port` — one a flow mapping on one line, one a
    block mapping with a comment."""
    from tests.fleet_files import PARALLEL
    return PARALLEL.replace("{port: none, task: chat,", "{task: chat,") + (
        "  ears:            # speech, 2026-11-20\n    task: transcription\n    default: true\n    names: []\n"
        "    loose: refuse\n")


def test_step_four_states_port_none_on_each_load_balancer_keeping_comments():
    out = run(_portless(), "fleet.yml")
    assert "{port: none, task: chat," in out.text
    assert "  ears:            # speech, 2026-11-20\n    port: none\n    task: transcription\n" in out.text
    assert out.ported == ("load_balancers.chat.port", "load_balancers.ears.port")
    fleet = parse_fleet(out.text, "fleet.yml")
    assert [lb.port for lb in fleet.load_balancers.values()] == [None, None]


def test_step_four_names_each_port_added_on_stderr_and_exits_0(tmp_path, capsys):
    old = tmp_path / "fleet.yml"
    old.write_text(_portless())
    assert main(["migrate", str(old)]) == 0
    err = capsys.readouterr().err
    assert "stated load_balancers.chat.port: none" in err and "stated load_balancers.ears.port: none" in err


def test_the_plain_form_states_the_ports_too():
    from vllm_lb.fleet_migrate import reemit
    out = reemit(_portless(), "fleet.yml")
    assert out.ported == ("load_balancers.chat.port", "load_balancers.ears.port")
    assert all(lb.port is None for lb in parse_fleet(out.text, "fleet.yml").load_balancers.values())
