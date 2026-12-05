"""THE FLEET FILE'S `servers:` AND `load_balancers:` (docs/design/load-balancers.md §4; vllm_lb/fleet.py).

One port, load balancers, servers: a fleet states its routes (`load_balancers`) and every server — the engines the
gateway starts or observes and the classic servers the broker starts (`control: broker`) — each attached to one load
balancer or to `none`. The keys before them (`clusters:`, `backends:`, a cluster's `default`) are refused naming
their replacement and the command that rewrites the file.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.fleet_files import ONE_HOST, PAIR, PARALLEL, write
from vllm_lb.catalog import ModelCatalog
from vllm_lb.config import Config
from vllm_lb.fleet import load_fleet, parse_fleet
from vllm_lb.router import table_of
from tests.wiring import WIRING

LB = Path(__file__).resolve().parent.parent


def refused(text: str) -> str:
    with pytest.raises(ValueError) as e:
        parse_fleet(text, "fleet.yml")
    return str(e.value)


# ── what a fleet states ──────────────────────────────────────────────────────

def test_a_fleet_states_its_load_balancers():
    lbs = parse_fleet(PAIR, "fleet.yml").load_balancers
    assert list(lbs) == ["chat"]
    assert lbs["chat"].view() == {"name": "chat", "task": "chat", "default": True, "names": [],
                                  "loose": [["pair", "node-1-classic", "node-2-classic"]], "port": None}


def test_every_server_is_attached_to_a_load_balancer_or_to_none():
    fleet = parse_fleet(PARALLEL, "fleet.yml")
    assert {n: c.load_balancer for n, c in fleet.servers.items()} == {"pair": "chat", "gui": "chat"}
    detached = parse_fleet(PARALLEL.replace("  gui:\n    load_balancer: chat\n", "  gui:\n    load_balancer: none\n"),
                           "fleet.yml")
    assert detached.servers["gui"].load_balancer is None


def test_a_classic_server_is_a_server_the_broker_starts():
    fleet = parse_fleet(PAIR, "fleet.yml")
    assert {b.name: (b.box, b.url, b.load_balancer) for b in fleet.backends.values()} == {
        "node-1-classic": ("node-1", "http://192.0.2.10:8000", "chat"),
        "node-2-classic": ("node-2", "http://192.0.2.11:8000", "chat")}
    assert "node-1-classic" not in fleet.servers, "it has no loop, no switch and no start of the gateway's"


def test_the_examples_load():
    for example in sorted(LB.glob("fleet*.example.yml")):
        fleet = load_fleet(example)
        assert fleet.load_balancers, example.name
        assert all(lb.default for lb in fleet.load_balancers.values()), example.name


def test_the_routing_table_is_the_fleets(tmp_path):
    cfg = Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PARALLEL)})
    t = table_of(cfg, ModelCatalog.load())
    assert t.load_balancers == cfg.fleet.load_balancers
    assert {n: s.load_balancer for n, s in t.servers.items()} == {
        "pair": "chat", "gui": "chat", "node-1-classic": "chat", "node-2-classic": "chat"}
    assert t.servers["node-1-classic"].ref == t.servers["node-2-classic"].ref is not None


def test_a_detached_server_is_offered_no_request_even_one_naming_its_model(tmp_path):
    """`load_balancer: none`: the server may run, and no request reaches it — not a loose one, not one naming the
    model it serves."""
    from tests.routing import serving
    from vllm_lb.state import CLUSTER, Backend, Snapshot
    held = {"configured": True, "held": True, "state": "running"}
    gui = Backend(kind=CLUSTER, url="http://198.51.100.20:8000", live=True, cluster="gui", depth_known=True,
                  served_models=("Qwen/Qwen3.8-27B",))
    snap = Snapshot(now=100.0, backends=[gui], leases=[], last_request_at=99.0, last_pressure_at=None, db_ok=True,
                    extra={"cluster": held, "clusters": {"gui": held}})
    catalog = ModelCatalog.load()

    def cfg(text):
        return Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, text)})
    assert serving(snap, cfg(PARALLEL), "Qwen/Qwen3.8-27B", catalog=catalog) == [gui]
    detached = PARALLEL.replace("  gui:\n    load_balancer: chat\n", "  gui:\n    load_balancer: none\n")
    for model in ("Qwen/Qwen3.8-27B", None):
        assert serving(snap, cfg(detached), model, catalog=catalog) == [], model


# ── every key of a load balancer is said ─────────────────────────────────────

LBS = PAIR.split("load_balancers:\n", 1)[1]


@pytest.mark.parametrize("old, new, says", [
    ("task: chat, ", "", "missing task"),
    ("default: true, ", "", "missing default"),
    ("names: [], ", "", "missing names"),
    (", loose: [[pair, node-1-classic, node-2-classic]]", "", "missing loose"),
    ("task: chat", "task: poetry", "poetry"),
    ("default: true", "default: yes please", "true or false"),
    ("names: []", "names: [claude-opus, claude-opus]", "twice"),
    ("names: []", "names: ['*']", "prefix*"),
    ("loose: [[pair, node-1-classic, node-2-classic]]", "loose: [ghost]", "ghost"),
    ("loose: [[pair, node-1-classic, node-2-classic]]", "loose: sometimes", "refuse"),
    ("loose: [[pair, node-1-classic, node-2-classic]]", "loose: [pair, pair]", "twice"),
])
def test_a_load_balancer_missing_or_misstating_a_key_is_refused_naming_it(old, new, says):
    assert old in LBS
    said = refused(PAIR.replace(old, new))
    assert "load_balancers" in said and says in said, said


def test_loose_refuse_is_a_load_balancer_that_takes_served_names_only():
    strict = parse_fleet(PAIR.replace("loose: [[pair, node-1-classic, node-2-classic]]", "loose: refuse"), "fleet.yml")
    assert strict.load_balancers["chat"].loose is None


def test_two_defaults_of_one_task_are_refused():
    two = PAIR + "  other: {port: none, task: chat, default: true, names: [], loose: []}\n"
    assert "at most one" in refused(two)


def test_a_task_may_have_no_default():
    none = parse_fleet(PAIR.replace("default: true", "default: false").replace("names: []", "names: [mine]"), "fleet.yml")
    assert not none.load_balancers["chat"].default


# ── a server's attachment ────────────────────────────────────────────────────

def test_a_server_naming_no_load_balancer_is_refused_naming_the_line_to_add():
    said = refused(PAIR.replace("  pair:\n    load_balancer: chat\n", "  pair:\n"))
    assert "servers.pair" in said and "load_balancer" in said and "none" in said, said


def test_a_server_naming_an_unknown_load_balancer_is_refused_naming_the_ones_there_are():
    said = refused(PAIR.replace("  pair:\n    load_balancer: chat\n", "  pair:\n    load_balancer: mian\n"))
    assert "servers.pair" in said and "mian" in said and "chat" in said, said


def test_a_server_of_another_task_than_its_load_balancer_is_refused():
    from tests.fleet_files import LOCAL_ON_PAIR_BOX
    said = refused(LOCAL_ON_PAIR_BOX.replace("  speech:\n    load_balancer: transcription\n",
                                             "  speech:\n    load_balancer: chat\n"))
    assert "servers.speech" in said and "transcription" in said, said


def test_a_classic_server_states_its_box_and_nothing_the_broker_decides():
    said = refused(PAIR.replace("control: broker, url: http://192.0.2.10:8000",
                                "control: broker, model: mai-ui-2b, url: http://192.0.2.10:8000"))
    assert "servers.node-1-classic" in said and "model" in said
    two = PAIR.replace("boxes: [node-2]", "boxes: [node-1]")
    assert "node-1" in refused(two) and "one" in refused(two)


# ── the retired shape ────────────────────────────────────────────────────────

OLD = """
panel: {style: vibe}
boxes:
  solo:
    hostname: solo-host
    label: solo-gpu
    platform: linux/amd64
    cards: [{index: 0, type: rtx5090, serves: true}]
clusters: {}
backends:
  solo: {url: http://192.0.2.20:8000}
"""


@pytest.mark.parametrize("text, key, replacement", [
    (OLD, "clusters", "servers"),
    (OLD.replace("clusters: {}\n", ""), "backends", "control: broker"),
    (PAIR.replace("    control: ssh\n", "    control: ssh\n    default: true\n"), "servers.pair.default", "load_balancers"),
])
def test_a_retired_key_is_refused_naming_its_replacement_and_the_migrate_command(text, key, replacement):
    said = refused(text)
    assert f"{key} is retired" in said and replacement in said and "vllm_lb.fleet migrate" in said, said


# ── `python -m vllm_lb.fleet check <file>`: the boot's validation, without a boot ─────────────────────

def test_check_validates_a_fleet_file_as_the_boot_would_and_refuses_in_one_line(tmp_path, capsys):
    """Run against the file a deploy is about to restart onto: 0 and one line of what it declares, or 78 and the
    loader's own refusal — here a one-host server with no `protocols`, naming the line to add."""
    from tests.fleet_files import PARALLEL
    from vllm_lb.fleet import main
    good = tmp_path / "fleet.yml"
    good.write_text(PARALLEL)
    assert main(["check", str(good)]) == 0
    out, err = capsys.readouterr()
    assert out.strip() == ("fleet: ok: fleet.yml: 4 boxes, 4 servers (pair, gui, node-1-classic, node-2-classic), "
                           "1 load balancer (chat)") and not err
    good.write_text(PARALLEL.replace("    protocols: [anthropic_messages, openai_chat]\n", ""))
    assert main(["check", str(good)]) == 78
    out, err = capsys.readouterr()
    assert not out and err.startswith("fleet: refused: fleet.yml: servers.gui") and "protocols:" in err
    assert len(err.strip().splitlines()) == 1
    assert main(["check", str(tmp_path / "missing.yml")]) == 78 and "refused" in capsys.readouterr().err
    assert main(["check"]) == 64


SHIPPED_FLEETS = sorted([*Path(__file__).parent.glob("demo/fleet*.yml"), *Path(__file__).parent.parent.glob("fleet*.example.yml")])


@pytest.mark.parametrize("path", SHIPPED_FLEETS, ids=lambda p: p.name)
def test_every_shipped_fleet_passes_check_run_as_a_deploy_runs_it(path, tmp_path):
    """Every demo fleet and example the repo ships loads — checked as a deploy checks it: `python -m vllm_lb.fleet check`
    in its own process. Run as `-m`, fleet.py is `__main__` AND `vllm_lb.fleet` (imported back by any module the load
    reaches): two copies of its classes, so an isinstance across them fails. The CLI hands
    over to the one imported module (fleet.py's last lines); an in-process `main()` call never saw the second copy."""
    import os
    import subprocess
    import sys
    env = {**os.environ, "MODELS_SEARCH_DIRS": str(tmp_path)}
    r = subprocess.run([sys.executable, "-m", "vllm_lb.fleet", "check", str(path)], capture_output=True, text=True,
                       env=env, cwd=Path(__file__).parent.parent, timeout=120)
    assert r.returncode == 0 and r.stdout.startswith(f"fleet: ok: {path.name}"), r.stderr


def test_the_shipped_fleets_found_are_the_demos_and_the_examples():
    names = {p.name for p in SHIPPED_FLEETS}
    assert {"fleet.example.yml", "fleet.board.demo.yml"} <= names and len(names) >= 8, names


def test_a_fleet_still_stating_launcher_presets_is_refused_naming_the_recipes(tmp_path):
    """The launcher window is retired (2026-12-03) and its one-click `presets:` with it: a fleet still stating the block
    is refused at boot naming what starts a server now — a recipe on the Fleet board — never silently ignored."""
    from vllm_lb.fleet import RETIRED_FLEET_KEYS
    text = (Path(__file__).resolve().parent.parent / "fleet.example.yml").read_text()
    path = write(tmp_path, text + "presets:\n  flash-next: {server: pair, model: qwen3.8-flash-next-hibrid48, settings: {}}\n")
    with pytest.raises(ValueError) as exc:
        load_fleet(path)
    assert "presets" in str(exc.value) and "recipe" in str(exc.value) and "POST /lb/servers" in str(exc.value), exc.value
    assert "presets" in RETIRED_FLEET_KEYS
