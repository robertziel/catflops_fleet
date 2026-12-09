"""A ONE-BOX RECIPE SERVER APPLIED BY THE GATEWAY OVER ITS BOX'S SSH (vllm_lb/node_remote.py), run for real: the real
deploy/standalone/up.sh, sent in the bundle and run from ~/.catflops/nodes/<server>/ under a fake `ssh` that runs the
remote command here (HOME a temp dir) and a fake `docker` that records what it was asked.

  * the intent is applied by the node applier's ONE pass (node_applier.pass_on), its launch rendered by fleet.node_env
    and its server file derived from the fleet (fleet.recipe_node_wiring): project, address, models mount, labels;
  * the node container carries the fleet's four labels (deploy/standalone/node-labels.yml), and once its server leaves
    the fleet file box setup's reconcile rule wants it gone;
  * a box that cannot be reached, or that box setup has not passed, is refused naming the box — never handed to a host
    applier, which refuses a recipe server itself;
  * the port: the lowest free one of the box's node_ports, refused naming the key when none is free.
"""
from __future__ import annotations

import json
import re
import os
import stat
from pathlib import Path

import pytest

from tests.test_local_recipe import IMAGE_ID, TF27, library, text  # noqa: F401  (fixture)
from vllm_lb import box_setup, node_control as nc
from vllm_lb.cluster import plan_local
from vllm_lb.fleet import lowest_unheld_node_port, node_env, parse_fleet, recipe_node_wiring
from vllm_lb import node_remote
from vllm_lb.node_remote import GatewayApplier

FLEET_ID, BOX_ID = "a" * 16, "b" * 16
SSH = """#!/usr/bin/env bash
if [ -n "${FAKE_SSH_DOWN:-}" ]; then echo "ssh: connect to host 10.0.0.10 port 22: No route to host" >&2; exit 255; fi
args=("$@")
for a in "$@"; do [ "$a" = "-O" ] && exit 255; done   # no master on a look (cluster_exec.SharedLinks)
echo "${args[${#args[@]}-2]}" >> "$FAKE_LOG/ssh.targets"
exec bash -c "${args[${#args[@]}-1]}"
"""
DOCKER = """#!/usr/bin/env python3
import json, os, sys
open(os.path.join(os.environ["FAKE_LOG"], "docker.calls"), "a").write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1] == "inspect":
    state = os.environ.get("FAKE_DOCKER_STATE", "")
    if not state:
        sys.exit(1)
    print(state)
elif sys.argv[1] == "logs":
    print(os.environ.get("FAKE_DOCKER_LOG", ""))
"""


def private(t: str) -> str:
    """The test fleet with node-1 at a PRIVATE address (up.sh refuses to publish a gateway-dialled node elsewhere)."""
    return t.replace("192.0.2.10", "10.0.0.10")


@pytest.fixture
def fleet(library):
    return parse_fleet(private(text()), "fleet.yml")


@pytest.fixture
def box(tmp_path, monkeypatch):
    """A fake box: `ssh` runs the remote command here with HOME = <tmp>/home, `docker` records each call."""
    bin_dir, home, logs = tmp_path / "bin", tmp_path / "home", tmp_path / "log"
    for d in (bin_dir, home, logs):
        d.mkdir()
    for name, body in (("ssh", SSH), ("docker", DOCKER)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755 | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("FAKE_LOG", str(logs))
    for k in ("FAKE_SSH_DOWN", "FAKE_DOCKER_STATE", "FAKE_DOCKER_LOG"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


def applier(box: Path, fleet, identity=lambda b, s: (FLEET_ID, BOX_ID)) -> GatewayApplier:
    return GatewayApplier(fleet, lambda name: str(box / "state" / "servers" / name / "cluster.json"), identity,
                          key_path=str(box / "key"), known_hosts=str(box / "known_hosts"),
                          ssh_bin=str(box / "bin" / "ssh"), control_dir=str(box))


def write_intent(box: Path, state: str = nc.UP, **launch) -> dict:
    d = box / "state" / "servers" / "tf" / nc.NODE_DIR
    d.mkdir(parents=True, exist_ok=True)
    doc = {"id": 1, "at": 1_791_742_000.0, "state": state, "force": False,
           "launch": {"image": IMAGE_ID, **launch}}
    (d / nc.INTENT).write_text(json.dumps(doc))
    return doc


def docker_calls(box: Path) -> list[list[str]]:
    p = box / "log" / "docker.calls"
    return [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []


def composes(box: Path) -> list[list[str]]:
    return [c for c in docker_calls(box) if c[:1] == ["compose"]]


def files(argv: list[str]) -> list[str]:
    return [Path(argv[i + 1]).name for i, a in enumerate(argv) if a == "-f"]


# ── what the gateway derives ───────────────────────────────────────────────────────────────────────────────────


def test_its_server_file_is_derived_from_the_fleet_labels_included(fleet):
    assert recipe_node_wiring(fleet, "tf", FLEET_ID, BOX_ID) == [
        "EDGE_NODE_PROJECT=catflops-node-tf", "EDGE_NODE_NAME=catflops-node-tf", "EDGE_NODE_NETWORK=catflops-node-tf",
        "EDGE_NODE_PUBLISH=10.0.0.10:8200", "EDGE_NODE_PUBLISH_PRIVATE=yes", "EDGE_MODELS_DIR=/srv/models",
        f"EDGE_NODE_LABEL_FLEET={FLEET_ID}", f"EDGE_NODE_LABEL_BOX={BOX_ID}", "EDGE_NODE_LABEL_SERVER=tf"]


Q4 = "qwen4-35b-a3b-tensorfold-mlx"
#: THE GATEWAY'S OWN BOX SERVING (2026-12-09): a Radeon 8060S (ROCm) under a one-box recipe server, reached over
#: its own ssh; `gpu` the box's `gpu_groups` line (None: the fleet states none).
def rocm_text(gpu: str | None = "    gpu_groups: {video: 44, render: 992}\n") -> str:
    t = private(text()).replace(
        "      - {index: 0, type: radeon8060s, serves: false}\n",
        "      - {index: 0, type: radeon8060s, serves: true}\n"
        "    label: gateway-gpu\n    ram_gib: 124\n    ssh: operator@10.0.0.12\n    api_address: 10.0.0.12\n"
        "    storage: {models: /srv/models, images: /srv/images}\n    node_ports: {first: 18100, last: 18109}\n"
        "    node_limits: {memory_gib: 64, cpus: 16, pids: 4096, nice: 10, crash_restarts: 5}\n" + (gpu or ""), 1)
    return t.replace("  node-2-classic:", f"  q4:\n    load_balancer: none\n    control: local\n    boxes: [gateway]\n"
                                          f"    recipe: {Q4}\n    target: 1x-radeon8060s\n    port: 18100\n"
                                          "  node-2-classic:")


def test_a_rocm_node_is_added_to_the_boxs_video_and_render_groups_by_their_stated_ids(library):
    """node-gpu.rocm.yml adds the container to the host's video and render groups by NUMBER (the card's device files):
    the gateway's server file names them from the fleet (boxes.<b>.gpu_groups) — never read off the box."""
    wiring = recipe_node_wiring(parse_fleet(rocm_text(), "fleet.yml"), "q4", FLEET_ID, BOX_ID)
    assert ("EDGE_NODE_VIDEO_GID=44", "EDGE_NODE_RENDER_GID=992") == \
        tuple(ln for ln in wiring if ln.startswith(("EDGE_NODE_VIDEO_GID=", "EDGE_NODE_RENDER_GID=")))


def test_a_rocm_recipe_servers_box_without_gpu_groups_is_refused_naming_the_key(library):
    with pytest.raises(ValueError) as e:
        parse_fleet(rocm_text(gpu=None), "fleet.yml")
    assert "boxes.gateway.gpu_groups" in str(e.value) and "video" in str(e.value) and "render" in str(e.value), e.value


def test_a_gpu_group_is_a_numeric_id_of_a_group_some_runtime_names(library):
    for bad in ("    gpu_groups: {video: 44}\n", "    gpu_groups: {video: '44', render: 992}\n",
                "    gpu_groups: {video: 44, render: 992, docker: 999}\n", "    gpu_groups: {video: -1, render: 992}\n"):
        with pytest.raises(ValueError) as e:
            parse_fleet(rocm_text(gpu=bad), "fleet.yml")
        assert "gpu_groups" in str(e.value), (bad, e.value)


def test_an_nvidia_node_names_no_group_ids(fleet):
    assert not [ln for ln in recipe_node_wiring(fleet, "tf", FLEET_ID, BOX_ID) if "_GID=" in ln]


def test_the_groups_each_runtime_names_are_its_node_overrides_group_ids():
    """hardware facts.RUNTIME_GROUPS is what deploy/standalone/node-gpu.<runtime>.yml's group_add reads (`${EDGE_NODE_<G>_GID:?}`),
    for every runtime the hardware library knows — one list, read back from the files it serves."""
    from vllm_lb.hardware.facts import GPU_RUNTIMES, RUNTIME_GROUPS
    standalone = Path(node_remote.__file__).resolve().parents[2] / "deploy" / "standalone"
    assert set(RUNTIME_GROUPS) == set(GPU_RUNTIMES)
    for runtime, groups in RUNTIME_GROUPS.items():
        said = re.findall(r"\$\{EDGE_NODE_(\w+)_GID:\?", (standalone / f"node-gpu.{runtime}.yml").read_text())
        assert [g.lower() for g in said] == list(groups), runtime


def test_a_declared_server_has_no_derived_server_file(fleet):
    with pytest.raises(ValueError) as e:
        recipe_node_wiring(fleet, "pair", FLEET_ID, BOX_ID)
    assert "no one-box recipe server" in str(e.value), e.value


def test_a_new_recipe_server_takes_the_lowest_unheld_port_of_its_boxs_range(library):
    assert lowest_unheld_node_port(parse_fleet(private(text()), "fleet.yml"), "node-1") == 8201, "tf holds 8200"
    twin = (f"  tf2:\n    load_balancer: none\n    control: local\n    boxes: [node-1]\n"
            f"    recipe: {TF27}\n    target: 1x-gb10\n    port: 8201\n")
    full = parse_fleet(private(text()).replace("  node-2-classic:", twin + "  node-2-classic:"), "fleet.yml")
    with pytest.raises(ValueError) as e:
        lowest_unheld_node_port(full, "node-1")
    assert "boxes.node-1.node_ports" in str(e.value) and "8200-8201" in str(e.value), e.value
    with pytest.raises(ValueError) as e:
        lowest_unheld_node_port(full, "node-2")
    assert "node_ports" in str(e.value) and "node-2" in str(e.value), e.value


# ── the pass, on the box ───────────────────────────────────────────────────────────────────────────────────────


def test_the_gateway_applies_its_intent_on_its_box_with_the_one_up_sh(fleet, box):
    write_intent(box)
    report = applier(box, fleet).pass_one("tf")
    applied = report["applied"]
    assert (applied["id"], applied["exit"], applied["refused"]) == (1, 0, ""), applied
    assert (box / "log" / "ssh.targets").read_text().split() == ["operator@10.0.0.10"] * 5, \
        "the link's master made (cluster_exec.LINKS), inspect before, up, inspect after, inspect for the report — " \
        "all over the box's fleet ssh"
    [up] = composes(box)
    assert files(up) == ["node.yml", "node-gpu.nvidia.yml", "node-mfu.off.yml", "node-engine.tensorfold.yml",
                         "node-labels.yml"], up
    assert up[-3:] == ["up", "-d", "node"], up
    node = box / "home" / ".catflops" / "nodes" / "tf"
    assert (node / "server.env").read_text().splitlines() == recipe_node_wiring(fleet, "tf", FLEET_ID, BOX_ID)
    assert (node / "node.env").read_text().splitlines() == node_env(fleet, "tf", {"image": IMAGE_ID})
    assert (node / "deploy" / "standalone" / "vllm-mfu" / "sitecustomize.py").is_file(), "kept: node-mfu.on mounts it"
    assert report["host"] == "node-1" and report["unreachable"] == ""


def test_a_stop_runs_node_stop_on_its_box(fleet, box):
    write_intent(box, state=nc.DOWN)
    report = applier(box, fleet).pass_one("tf")
    assert report["applied"]["exit"] == 0, report["applied"]
    [stop] = composes(box)
    assert stop[-2:] == ["stop", "node"] and files(stop)[-1] == "node-labels.yml", stop


def test_an_intent_is_applied_once_and_every_pass_is_a_heartbeat(fleet, box, monkeypatch):
    write_intent(box)
    a = applier(box, fleet)
    a.pass_one("tf")
    monkeypatch.setenv("FAKE_DOCKER_STATE", "running|0|0|2026-12-03T10:00:00Z")
    monkeypatch.setenv("FAKE_DOCKER_LOG", "loading")
    report = a.pass_one("tf")
    assert len(composes(box)) == 1
    assert report["container"]["status"] == "running" and report["log"].strip() == "loading"
    assert nc.read_report(str(box / "state" / "servers" / "tf" / nc.NODE_DIR), report["heartbeat"])["listening"]


def test_a_box_that_cannot_be_reached_refuses_the_intent_naming_it(fleet, box, monkeypatch):
    write_intent(box)
    monkeypatch.setenv("FAKE_SSH_DOWN", "1")
    report = applier(box, fleet).pass_one("tf")
    why = report["applied"]["refused"]
    assert "box node-1 cannot be reached over ssh operator@10.0.0.10" in why and "No route to host" in why, why
    assert report["container"] is None and "node-1" in report["unreachable"], report
    assert composes(box) == []
    plan = plan_local(desired=nc.parse_intent(json.loads(
        (box / "state" / "servers" / "tf" / nc.NODE_DIR / nc.INTENT).read_text())),
        intent=nc.parse_intent(json.loads((box / "state" / "servers" / "tf" / nc.NODE_DIR / nc.INTENT).read_text())),
        report=nc.read_report(str(box / "state" / "servers" / "tf" / nc.NODE_DIR), report["heartbeat"]),
        live=False, error="", busy=0, box="node-1")
    assert plan.state == "failed" and "node-1" in plan.detail, plan


def test_an_intent_refused_because_its_box_was_unreachable_is_applied_once_the_box_answers(fleet, box, monkeypatch):
    """A box switched off refuses the intent it could not hear (above) — but that is not the intent APPLIED: the next
    pass after the box answers applies it (operator 2026-12-05: a server removed while its box was off stayed `failed`
    for ever, its removal waiting on an `off` that never came)."""
    write_intent(box, state=nc.DOWN)
    monkeypatch.setenv("FAKE_SSH_DOWN", "1")
    a = applier(box, fleet)
    assert a.pass_one("tf")["applied"]["refused"]
    monkeypatch.delenv("FAKE_SSH_DOWN")
    report = a.pass_one("tf")
    assert report["applied"]["refused"] == "" and report["applied"]["exit"] == 0, report["applied"]
    [stop] = composes(box)
    assert stop[-2:] == ["stop", "node"], stop


def test_an_intent_the_box_refused_itself_is_never_applied_again(fleet, box, monkeypatch):
    """Only an UNREACHED box is asked again: a refusal the box gave (here an unsafe render) stands until a new intent."""
    from vllm_lb import fleet as fleet_mod
    write_intent(box)
    monkeypatch.setattr(fleet_mod, "node_env", lambda *a, **k: ["EDGE_NODE_MAX_MODEL_LEN=$(reboot)"])
    a = applier(box, fleet)
    first = a.pass_one("tf")["applied"]
    assert first["refused"] and a.pass_one("tf")["applied"]["done_at"] == first["done_at"]


def test_a_box_box_setup_has_not_passed_runs_nothing(fleet, box):
    write_intent(box)
    why = "box node-1 has not been set up yet (its first contact is pending)"
    report = applier(box, fleet, identity=lambda b, s: why).pass_one("tf")
    assert report["applied"]["refused"] == why and report["unreachable"] == why
    assert docker_calls(box) == [] and not (box / "log" / "ssh.targets").exists()


def test_no_box_setup_runs_nothing_and_says_so(fleet, box):
    write_intent(box)
    report = applier(box, fleet, identity=None).pass_one("tf")
    assert "node-1" in report["applied"]["refused"] and "box setup" in report["applied"]["refused"]


def test_the_applier_thread_passes_its_recipe_servers_only(fleet, box):
    assert applier(box, fleet).servers() == ["tf"], "the pair is the cluster loop's, a declared node its host's"


def test_a_removed_recipe_servers_node_is_reaped_by_reconcile(library, fleet):
    labels = box_setup.labels(FLEET_ID, BOX_ID, "node", "tf")
    container = {"id": "c" * 64, "box": labels[box_setup.LABEL_BOX], "role": labels[box_setup.LABEL_ROLE],
                 "server": labels[box_setup.LABEL_SERVER]}
    assert box_setup.unwanted(container, box="node-1", box_id=BOX_ID, fleet=fleet) == ""
    gone = parse_fleet(private(text(port="")).replace(
        f"  tf:\n    load_balancer: none\n    control: local\n    boxes: [node-1]\n    recipe: {TF27}\n"
        f"    target: 1x-gb10\n", ""), "fleet.yml")
    assert "tf" not in gone.servers
    assert box_setup.unwanted(container, box="node-1", box_id=BOX_ID, fleet=gone) == \
        "server 'tf' is not in the fleet file"


def test_a_host_applier_refuses_a_recipe_server(library, tmp_path):
    from vllm_lb import node_applier
    from tests.fleet_files import host_fleet_file
    staged = f"checkpoints:\n  {TF27}: {{path: Qwen3.8-27B-NVFP4, draft: Qwen3.8-27B-DFlash2}}\n"
    host_fleet_file(tmp_path).write_text(private(text()) + staged)
    with pytest.raises(ValueError) as e:
        node_applier.cluster_of(tmp_path, {"EDGE_MODELS_DIR": "/srv/models"}, "tf")
    assert "recipe server" in str(e.value) and "node_remote" in str(e.value), e.value


def test_a_tick_passes_a_new_intent_at_once_and_otherwise_only_on_the_heartbeat(fleet, box):
    import time
    a = applier(box, fleet)
    write_intent(box)
    a.tick()
    a._busy["tf"].join(30)
    assert len(composes(box)) == 1
    first = a._busy["tf"]
    a.tick()
    assert a._busy["tf"] is first, "applied and heartbeat fresh: no pass due"
    a.tick(now=time.time() + nc.APPLIER_PERIOD_S + 1)
    assert a._busy["tf"] is not first, "the heartbeat's pass"
    a._busy["tf"].join(30)
    assert len(composes(box)) == 1, "the intent is applied once"


def test_the_node_files_are_where_node_remote_reads_them():
    """In the image (lb mounted over /app, nothing else: CI's shape) they are lb/Dockerfile's copy of the `standalone`
    build context at /deploy/standalone; on a checkout, its deploy/standalone. Either way every bundled file is there —
    never skipped when absent: an image without them could not apply a recipe server."""
    for pattern in node_remote.BUNDLE:
        assert sorted(node_remote.STANDALONE_DIR.glob(pattern)), f"{node_remote.STANDALONE_DIR}/{pattern}: missing"


# ── the line guards: the only gate between fleet/board values and a file on the box ─────────────────────────────

#: Lines a server file must never carry: a second line smuggled in, a command substitution, a word split, a value
#: read as an option, a key outside the node's, a backtick.
UNSAFE_WIRING = ("EDGE_NODE_PUBLISH_ADDRESS=10.0.0.10\nEDGE_NODE_EXTRA=1", "EDGE_MODELS_DIR=$(reboot)",
                 "EDGE_MODELS_DIR=/srv/my models", "EDGE_NODE_PUBLISH_ADDRESS=-oProxyCommand=sh", "EDGE_MODELS_DIR=-rf",
                 "EDGE_MODELS_DIR=~/-rf", "PATH=/tmp/evil", "EDGE_MODELS_DIR=`id`")


@pytest.mark.parametrize("line", UNSAFE_WIRING)
def test_a_server_file_line_outside_its_alphabet_is_refused_naming_it(line):
    with pytest.raises(ValueError) as e:
        node_remote.bundle([line], [])
    assert repr(line) in str(e.value), e.value


def test_the_server_file_lines_the_fleet_derives_pass(fleet):
    """The guard refuses only what it must: the real derived wiring (address, labels, models dir) is bundled."""
    wiring = recipe_node_wiring(fleet, "tf", FLEET_ID, BOX_ID)
    assert node_remote.bundle(wiring, [])


@pytest.mark.parametrize("line", ["EDGE_NODE_MAX_MODEL_LEN=1 2", "EDGE_NODE_MAX_MODEL_LEN=$(id)",
                                  "EDGE_NODE_MAX_MODEL_LEN=1\nEDGE_NODE_X=2", "OTHER=1"])
def test_a_node_env_line_outside_its_alphabet_is_refused_naming_it(line):
    with pytest.raises(ValueError) as e:
        node_remote.bundle([], [line])
    assert repr(line) in str(e.value), e.value


def test_a_pass_whose_render_yields_an_unsafe_line_is_refused_and_sends_nothing(fleet, box, monkeypatch):
    """The gateway checks node-env's rendered lines itself, before anything is sent: refused in its words, no bundle
    shipped (no node dir on the box), no compose run — the pass only reads the container's state for its report."""
    from vllm_lb import fleet as fleet_mod
    write_intent(box)
    monkeypatch.setattr(fleet_mod, "node_env", lambda *a, **k: ["EDGE_NODE_MAX_MODEL_LEN=$(reboot)"])
    report = applier(box, fleet).pass_one("tf")
    why = report["applied"]["refused"]
    assert why.startswith("node-env rendered a line node.env cannot carry safely") and "$(reboot)" in why, why
    assert composes(box) == [] and [c[0] for c in docker_calls(box)] == ["inspect"], docker_calls(box)
    assert not (box / "home" / ".catflops").exists(), "the node's bundle reached the box"


# ── the staging folder: outside every server's name (security review, 2026-12-04) ──────────────────────────────

def _run_script(home: Path, server: str) -> None:
    """node_remote.SCRIPT run for real under `home` for `server`, its bundle a stub up.sh that does nothing."""
    import base64
    import io
    import subprocess
    import tarfile
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        data = b"exit 0\n"
        info = tarfile.TarInfo("deploy/standalone/up.sh")
        info.size, info.mode = len(data), 0o755
        tar.addfile(info, io.BytesIO(data))
    payload = base64.encodebytes(out.getvalue()).decode().rstrip("\n")
    r = subprocess.run(["bash", "-s", "--", server, "node"], input=node_remote.SCRIPT.format(payload=payload).encode(),
                       env={"HOME": str(home), "PATH": os.environ["PATH"]}, capture_output=True, timeout=30)
    assert r.returncode == 0, r.stderr


def test_a_servers_install_never_touches_another_servers_node_dir(tmp_path):
    """The install stages its files beside the node dir before the swap. Staged as `<server>.new`, server `foo`'s pass
    deleted server `foo.new`'s node dir (a fleet name may hold dots). The staging folder's name is one no server name
    can be — a leading dot, which fleet.py's name refuses — so every node dir of another server survives."""
    from vllm_lb.fleet import _NAME
    nodes = tmp_path / ".catflops" / "nodes"
    for name in ("foo.new", "foo.stage", ".stage-foo-not"):
        (nodes / name).mkdir(parents=True)
        (nodes / name / "keep").write_text(name)
    _run_script(tmp_path, "foo")
    assert (nodes / "foo" / "deploy" / "standalone" / "up.sh").is_file(), "foo installed"
    for name in ("foo.new", "foo.stage", ".stage-foo-not"):
        assert (nodes / name / "keep").read_text() == name, f"{name}'s node dir survived foo's install"
    staged = {p.name for p in nodes.iterdir()} - {"foo", "foo.new", "foo.stage", ".stage-foo-not"}
    assert staged == set(), f"nothing left behind: {staged}"
    assert "$dir.new" not in node_remote.SCRIPT
    stage = re.search(r'stage="([^"]+)"', node_remote.SCRIPT).group(1)
    assert not _NAME.fullmatch(stage.rsplit("/", 1)[-1].replace("$1", "foo")), stage
