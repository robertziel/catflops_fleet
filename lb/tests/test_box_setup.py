"""S20 — box setup over ssh, the box identity, the fleet's container labels and reconcile-by-label cleanup
(vllm_lb/box_setup.py, lb/cluster/box-setup; docs/design/box-setup.md).

Each fake box is a directory: a home (where `~/.catflops/box.json` lands), a fake `docker` on PATH that keeps its
containers in a JSON file and logs every argv, and nothing else. A fake `ssh` maps each `user@address` to one of those
directories — two addresses may name ONE box (an ssh change) or two — and does what sshd does with a plain key: runs
the command line in that box's shell with the script on stdin. Nothing here needs ssh, docker or a GPU.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.fleet_files import PAIR
from vllm_lb import box_setup as bs
from vllm_lb.fleet import parse_fleet
from tests.wiring import WIRING

LB = Path(__file__).resolve().parents[1]
SCRIPT = LB / "cluster" / "box-setup"
TP_RANK = LB / "cluster" / "tp-rank"

FAKE_DOCKER = r'''#!PYTHON
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "docker.json"
args = sys.argv[1:]
with (ROOT / "docker-calls.jsonl").open("a") as f:
    f.write(json.dumps(args) + "\n")
st = json.loads(STATE.read_text())
if st.get("down"):
    sys.stderr.write("Cannot connect to the Docker daemon at unix:///var/run/docker.sock.\n"); sys.exit(1)
cs = st.setdefault("containers", {})
def save():
    STATE.write_text(json.dumps(st))
def ours(*filters):
    """Containers matching every `label=<key>=<value>` filter, as docker ANDs them."""
    want = [f.split("=", 1)[1].split("=", 1) for f in filters]
    return [(i, c) for i, c in cs.items() if all(c["labels"].get(k) == v for k, v in want)]
def filters(rest):
    return [rest[i + 1] for i in range(len(rest) - 1) if rest[i] == "--filter"]
if args[:2] == ["version", "--format"]:
    print(st.get("version", "29.2.1"))
elif args[:2] == ["info", "--format"]:
    print("".join(r + " " for r in st.get("runtimes", ["runc"])))
elif args[:4] == ["ps", "-a", "--no-trunc", "--filter"] and args[-2] == "--format":
    for i, c in ours(*filters(args)):
        L = c["labels"]
        print("|".join([i, c["name"], L.get("catflops.box", ""), L.get("catflops.role", ""),
                        L.get("catflops.server", ""), c.get("state", "running")]))
elif args[:5] == ["ps", "-a", "-q", "--no-trunc", "--filter"]:
    for i, _ in ours(*filters(args)):
        print(i)
elif args[:2] == ["inspect", "-f"] and args[2] == '{{index .Config.Labels "catflops.fleet"}}|{{index .Config.Labels "catflops.box"}}':
    c = cs.get(args[3])
    if c is None:
        sys.stderr.write(f"Error: No such object: {args[3]}\n"); sys.exit(1)
    print(c["labels"].get("catflops.fleet", "") + "|" + c["labels"].get("catflops.box", ""))
elif args[:2] == ["rm", "-f"]:
    cs.pop(args[2], None); save(); print(args[2])
else:
    sys.stderr.write(f"fake docker: unexpected {args}\n"); sys.exit(97)
'''

FAKE_SSH = r'''#!PYTHON
import json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE / "ssh.json").read_text())
args = sys.argv[1:]
target = args[-2]
with (HERE / "ssh-calls.jsonl").open("a") as f:
    f.write(json.dumps(args) + "\n")
root = cfg["targets"].get(target)
if root is None or target in cfg.get("down", []):
    sys.stderr.write(f"ssh: connect to host {target} port 22: No route to host\n"); sys.exit(255)
root = Path(root)
env = {"PATH": f"{root}/bin:/usr/bin:/bin", "HOME": str(root / "home"), "LC_ALL": "C"}
sys.exit(subprocess.run(["bash", "-c", args[-1]], stdin=sys.stdin, env=env, cwd=root / "home").returncode)
'''


def _install(path: Path, text: str) -> None:
    """A fake tool, run by THIS interpreter (a box's PATH is only its own bin/ and the system's)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace("#!PYTHON", f"#!{sys.executable}", 1))
    path.chmod(0o755)


class Box:
    """One fake box (see the module)."""

    def __init__(self, root: Path, *, runtimes=("io.containerd.runc.v2", "nvidia", "runc"), docker: bool = True):
        self.root = root
        (root / "home").mkdir(parents=True)
        if docker:
            _install(root / "bin" / "docker", FAKE_DOCKER)
        self.state = {"runtimes": list(runtimes), "containers": {}}
        self.save()

    def save(self) -> None:
        (self.root / "docker.json").write_text(json.dumps(self.state))

    def load(self) -> dict:
        self.state = json.loads((self.root / "docker.json").read_text())
        return self.state

    def add(self, cid: str, name: str, **labels) -> None:
        self.load()["containers"][cid] = {"name": name, "labels": labels, "state": "running"}
        self.save()

    def containers(self) -> dict:
        return self.load()["containers"]

    def calls(self) -> list[list[str]]:
        p = self.root / "docker-calls.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    @property
    def identity_file(self) -> Path:
        return self.root / "home" / ".catflops" / "box.json"

    def run(self, *argv: str, env: dict | None = None) -> tuple[int, dict]:
        """box-setup run directly in this box's shell (no ssh): (exit, its one JSON line)."""
        proc = subprocess.run(["bash", "-s", "--", *argv], input=SCRIPT.read_bytes(), capture_output=True,
                              env={"PATH": f"{self.root}/bin:/usr/bin:/bin", "HOME": str(self.root / "home"),
                                   **(env or {})}, cwd=self.root / "home")
        lines = proc.stdout.decode().splitlines()
        assert len(lines) == 1, (proc.stdout, proc.stderr)
        return proc.returncode, json.loads(lines[0])


class World:
    """Fake boxes, a fake ssh over them, a ledger and a BoxSetup driving them."""

    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.boxes: dict[str, Box] = {}
        self.ssh_cfg = {"targets": {}, "down": []}
        _install(tmp / "ssh" / "ssh", FAKE_SSH)
        self._save_ssh()
        self.heard = {}
        self.now = 1000.0

    def box(self, name: str, target: str, **kw) -> Box:
        b = self.boxes[name] = Box(self.tmp / name, **kw)
        self.route(target, name)
        return b

    def route(self, target: str, name: str) -> None:
        self.ssh_cfg["targets"][target] = str(self.boxes[name].root)
        self._save_ssh()

    def down(self, *targets: str) -> None:
        self.ssh_cfg["down"] = list(targets)
        self._save_ssh()

    def _save_ssh(self) -> None:
        (self.tmp / "ssh" / "ssh.json").write_text(json.dumps(self.ssh_cfg))

    def setup(self, fleet, **kw) -> bs.BoxSetup:
        self.ledger = bs.Ledger(str(self.tmp / "state" / "boxes"))
        return bs.BoxSetup(fleet, self.ledger, key_path="/k", known_hosts="/kh", ssh_bin=str(self.tmp / "ssh" / "ssh"),
                           control_dir=str(self.tmp), heard=lambda b: self.heard.get(b.name, (True, "heard 1 s ago")),
                           clock=lambda: self.now, **kw)


def fleet_of(text: str = PAIR):
    return parse_fleet(text, "fleet.yml")


def with_ssh(text: str, box: str, ssh: str) -> str:
    """PAIR with box `box`'s ssh line pointing at `ssh` instead."""
    old = {"node-1": "operator@192.0.2.10", "node-2": "operator@192.0.2.11"}[box]
    return text.replace(f"ssh: {old}", f"ssh: {ssh}")


@pytest.fixture
def world(tmp_path) -> World:
    w = World(tmp_path)
    w.box("node-1", "operator@192.0.2.10")
    w.box("node-2", "operator@192.0.2.11")
    return w


def steps(view: dict) -> dict:
    return {s["step"]: s for s in view["steps"]}


# ── the identity line and the labels: one spelling everywhere ─────────────────────────────────


def test_box_setup_tp_rank_and_the_gateway_read_the_identity_file_with_one_pattern():
    """The identity is written by box-setup and read by tp-rank before it labels a rank: one line, one pattern."""
    pattern = re.escape(bs.IDENTITY_LINE)
    for script in (SCRIPT, TP_RANK):
        assert re.search(rf"readonly IDENTITY_LINE='{pattern}'", script.read_text()), script.name
    assert re.fullmatch(bs.IDENTITY_LINE[1:-1], '{"fleet": "0123456789abcdef", "box": "fedcba9876543210"}')


def test_the_label_set_is_fleet_box_role_and_server_where_one_is_served():
    f, b = "0123456789abcdef", "fedcba9876543210"
    assert bs.labels(f, b, "rank", "pair") == {"catflops.fleet": f, "catflops.box": b, "catflops.role": "rank",
                                               "catflops.server": "pair"}
    assert bs.labels(f, b, "telemetry") == {"catflops.fleet": f, "catflops.box": b, "catflops.role": "telemetry"}
    with pytest.raises(ValueError, match="role 'gpu'"):
        bs.labels(f, b, "gpu")
    with pytest.raises(ValueError, match="16 lowercase hex"):
        bs.labels("192.0.2.10", b, "rank")


def test_tp_rank_labels_a_rank_with_the_same_four_labels():
    """tp-rank's `docker run` carries catflops.fleet/box/role=rank/server — the builder's keys, in bash."""
    text = TP_RANK.read_text()
    run = text[text.index("local run=(run -d"):]
    run = run[:run.index(")\n")]
    for key in ("catflops.fleet=$CLUSTER_FLEET_ID", "catflops.box=$CLUSTER_BOX_ID", "catflops.role=rank",
                "catflops.server=$CLUSTER_SERVER"):
        assert key in run
    assert "lb.cluster.server=" not in run, "the S9 label is never written"


# ── the gateway's record ──────────────────────────────────────────────────────────────────────


def test_the_fleet_id_is_made_once_and_kept(tmp_path):
    ledger = bs.Ledger(str(tmp_path / "boxes"))
    first = ledger.fleet_id()
    assert re.fullmatch(r"[0-9a-f]{16}", first)
    assert bs.Ledger(str(tmp_path / "boxes")).fleet_id() == first
    assert json.loads((tmp_path / "boxes" / "fleet.json").read_text()) == {"fleet_id": first}


def test_a_fleet_id_file_that_does_not_read_is_refused_never_replaced(tmp_path):
    (tmp_path / "boxes").mkdir()
    (tmp_path / "boxes" / "fleet.json").write_text("{nope")
    with pytest.raises(ValueError, match="fleet.json does not read"):
        bs.Ledger(str(tmp_path / "boxes")).fleet_id()
    assert (tmp_path / "boxes" / "fleet.json").read_text() == "{nope"


# ── first contact ─────────────────────────────────────────────────────────────────────────────


def test_first_contact_checks_each_step_and_writes_the_box_identity_once(world):
    setup = world.setup(fleet_of())
    setup.tick()
    view = setup.view()
    one = view["boxes"]["node-1"]
    assert one["state"] == "ready", one
    assert [s["step"] for s in one["steps"]] == list(bs.STEPS)
    assert all(s["ok"] for s in one["steps"]), one["steps"]
    fleet_id, box_id = view["fleet_id"], one["box_id"]
    assert world.boxes["node-1"].identity_file.read_text() == f'{{"fleet": "{fleet_id}", "box": "{box_id}"}}\n'
    assert world.ledger.known("node-1") == {"box_id": box_id, "ssh": "operator@192.0.2.10", "claimed_at": 1000.0}
    assert setup.identity("node-1", "operator@192.0.2.10") == (fleet_id, box_id)
    # the two boxes are two identities; the gateway's box (no ssh) is not set up over ssh at all
    assert view["boxes"]["node-2"]["box_id"] != box_id
    assert view["boxes"]["gateway"]["state"] == "unmanaged"
    # a second contact keeps the identity — nothing is rewritten
    world.now += 400
    setup.tick()
    assert setup.view()["boxes"]["node-1"]["box_id"] == box_id
    assert "first contact" not in steps(setup.view()["boxes"]["node-1"])["identity"]["detail"]


def test_box_setup_only_reads_docker_it_installs_nothing(world):
    setup = world.setup(fleet_of())
    setup.tick()
    verbs = {tuple(c[:2]) for c in world.boxes["node-1"].calls()}
    assert verbs <= {("version", "--format"), ("info", "--format"), ("ps", "-a")}, verbs


def test_a_box_whose_docker_has_no_nvidia_runtime_is_refused_naming_it(tmp_path):
    w = World(tmp_path)
    w.box("node-1", "operator@192.0.2.10", runtimes=("runc",))
    w.box("node-2", "operator@192.0.2.11")
    setup = w.setup(fleet_of())
    setup.tick()
    one = setup.view()["boxes"]["node-1"]
    assert one["state"] == "refused"
    gpu = steps(one)["gpu_runtime"]
    assert not gpu["ok"] and "no nvidia runtime" in gpu["detail"] and "NVIDIA Container Toolkit" in gpu["detail"]
    assert "installs nothing" in gpu["detail"]
    why = setup.identity("node-1", "operator@192.0.2.10")
    assert isinstance(why, str) and "gpu_runtime" in why


def test_a_box_without_docker_is_refused_naming_it(tmp_path):
    w = World(tmp_path)
    w.box("node-1", "operator@192.0.2.10", docker=False)
    w.box("node-2", "operator@192.0.2.11")
    setup = w.setup(fleet_of())
    setup.tick()
    d = steps(setup.view()["boxes"]["node-1"])["docker"]
    assert not d["ok"] and "no docker command" in d["detail"]
    assert steps(setup.view()["boxes"]["node-1"])["reconcile"]["ok"] is False


def test_storage_dirs_are_checked_as_the_box_sees_them_and_never_made(world):
    text = PAIR.replace("    api_address: 192.0.2.10\n",
                        "    api_address: 192.0.2.10\n    storage: {models: ~/models, images: /srv/images}\n")
    (world.boxes["node-1"].root / "home" / "models").mkdir()
    setup = world.setup(fleet_of(text))
    setup.tick()
    one = setup.view()["boxes"]["node-1"]
    st = steps(one)["storage"]
    assert not st["ok"] and "/srv/images" in st["detail"] and "~/models" not in st["detail"]
    assert one["state"] == "incomplete" and one["ready"], "storage is reported, it does not gate a rank's labels"
    assert not any(c[0] == "mkdir" for c in world.boxes["node-1"].calls())


def test_telemetry_is_reported_from_what_the_gateway_hears(world):
    world.heard["node-2"] = bs.telemetry_heard({}, fleet_of().boxes["node-2"])
    setup = world.setup(fleet_of())
    setup.tick()
    t = steps(setup.view()["boxes"]["node-2"])["telemetry"]
    assert not t["ok"] and "node-2-host" in t["detail"] and "lb/hw_sender" in t["detail"]
    assert bs.telemetry_heard({"node-2": {"age_s": 2.0, "stale": False}}, fleet_of().boxes["node-2"]) == \
        (True, "heard 2.0 s ago")


def test_an_unreachable_box_is_reported_and_retried(world):
    world.down("operator@192.0.2.10")
    setup = world.setup(fleet_of(), retry_s=30)
    setup.tick()
    one = setup.view()["boxes"]["node-1"]
    assert one["state"] == "unreachable" and "No route to host" in steps(one)["ssh"]["detail"]
    assert not world.boxes["node-1"].identity_file.exists()
    world.down()
    world.now += 10
    setup.tick()
    assert setup.view()["boxes"]["node-1"]["state"] == "unreachable", "not due before retry_s"
    world.now += 25
    setup.tick()
    assert setup.view()["boxes"]["node-1"]["state"] == "ready"


# ── the ssh connection changes: the identity file decides ─────────────────────────────────────


def test_a_new_address_for_the_same_box_is_recognised_by_its_identity(world):
    setup = world.setup(fleet_of())
    setup.tick()
    box_id = setup.view()["boxes"]["node-1"]["box_id"]
    world.route("ops@203.0.113.7", "node-1")                       # the same machine, a new address and user
    setup.adopt(fleet_of(with_ssh(PAIR, "node-1", "ops@203.0.113.7")))
    assert isinstance(setup.identity("node-1", "ops@203.0.113.7"), str), "a new connection is checked first"
    setup.tick()
    one = setup.view()["boxes"]["node-1"]
    assert one["state"] == "ready" and one["box_id"] == box_id
    assert "same box" in steps(one)["identity"]["detail"]
    assert world.ledger.known("node-1")["ssh"] == "ops@203.0.113.7"


def test_a_new_address_that_reaches_another_box_of_the_fleet_is_refused_naming_both(world):
    setup = world.setup(fleet_of())
    setup.tick()
    ids = {n: setup.view()["boxes"][n]["box_id"] for n in ("node-1", "node-2")}
    setup.adopt(fleet_of(with_ssh(PAIR, "node-1", "operator@192.0.2.11")))     # points at node-2's machine
    setup.tick()
    one = setup.view()["boxes"]["node-1"]
    assert one["state"] == "refused"
    detail = steps(one)["identity"]["detail"]
    assert f"this host is {ids['node-2']}" in detail and f"box node-1 is {ids['node-1']}" in detail
    assert world.ledger.known("node-1")["ssh"] == "operator@192.0.2.10", "the record keeps the box's own connection"


def test_a_host_without_an_identity_where_one_was_given_is_refused_never_claimed(world, tmp_path):
    setup = world.setup(fleet_of())
    setup.tick()
    world.boxes["fresh"] = Box(tmp_path / "fresh")
    world.route("operator@203.0.113.9", "fresh")
    setup.adopt(fleet_of(with_ssh(PAIR, "node-1", "operator@203.0.113.9")))
    setup.tick()
    detail = steps(setup.view()["boxes"]["node-1"])["identity"]["detail"]
    assert "has no box identity" in detail and "lb/state/boxes/known/node-1.json" in detail
    assert not world.boxes["fresh"].identity_file.exists()


def test_a_host_of_another_fleet_is_refused_and_its_identity_left_alone(world):
    other = '{"fleet": "aaaaaaaaaaaaaaaa", "box": "bbbbbbbbbbbbbbbb"}\n'
    world.boxes["node-1"].identity_file.parent.mkdir()
    world.boxes["node-1"].identity_file.write_text(other)
    setup = world.setup(fleet_of())
    setup.tick()
    detail = steps(setup.view()["boxes"]["node-1"])["identity"]["detail"]
    assert "belongs to fleet aaaaaaaaaaaaaaaa" in detail
    assert world.boxes["node-1"].identity_file.read_text() == other


def test_claim_never_overwrites_an_identity_and_a_garbled_one_is_refused(world):
    b = world.boxes["node-1"]
    assert b.run("claim", "0123456789abcdef", "fedcba9876543210")[0] == 0
    code, out = b.run("claim", "0123456789abcdef", "1111111111111111")
    assert code == 2 and out["identity"] == {"fleet": "0123456789abcdef", "box": "fedcba9876543210"}
    assert b.run("claim", "0123456789abcdef", "fedcba9876543210")[1]["action"] == "kept"
    b.identity_file.write_text("hello\n")
    code, out = b.run("claim", "0123456789abcdef", "fedcba9876543210")
    assert code == 2 and "not a box identity" in out["error"]
    assert b.identity_file.read_text() == "hello\n"


def test_box_setup_refuses_any_argument_outside_its_alphabet(world):
    code, out = world.boxes["node-1"].run("claim", "0123456789abcdef", "$(reboot)")
    assert code == 2 and "refused argument" in out["error"]
    assert world.boxes["node-1"].calls() == []


# ── reconcile by label ────────────────────────────────────────────────────────────────────────


def _seed(world, setup, box="node-1"):
    """After a first contact: the ids the containers are labelled with."""
    setup.tick()
    v = setup.view()
    return v["fleet_id"], v["boxes"][box]["box_id"]


def test_reconcile_removes_only_what_the_fleet_does_not_want_and_never_an_unlabelled_container(world):
    setup = world.setup(fleet_of())
    fleet_id, box_id = _seed(world, setup)
    b = world.boxes["node-1"]
    rank = dict(**{"catflops.fleet": fleet_id, "catflops.box": box_id, "catflops.role": "rank"})
    b.add("a" * 64, "qwen38-cluster-vllm", **rank, **{"catflops.server": "pair"})          # wanted
    b.add("b" * 64, "old-rank", **rank, **{"catflops.server": "gone"})                      # server gone
    b.add("c" * 64, "moved", **{**rank, "catflops.box": "9" * 16}, **{"catflops.server": "pair"})   # another box's
    b.add("d" * 64, "retired", **{**rank, "catflops.role": "warmer"})                       # retired role
    b.add("e" * 64, "sender", **{**rank, "catflops.role": "telemetry"})                     # wanted
    b.add("f" * 64, "ci-registry-mirror")                                                   # not ours: never
    b.add("0" * 64, "other-fleet", **{**rank, "catflops.fleet": "1" * 16}, **{"catflops.server": "gone"})
    b.add("1" * 64, "legacy-rank", **{"lb.cluster.server": "gone"})                         # S9 label only: unlabelled, never
    world.now += 400
    setup.tick()
    left = set(b.containers())
    assert left == {"a" * 64, "e" * 64, "f" * 64, "0" * 64, "1" * 64}
    rec = steps(setup.view()["boxes"]["node-1"])["reconcile"]
    assert rec["ok"] and "removed 3" in rec["detail"] and "server 'gone' is not in the fleet file" in rec["detail"]
    touched = {c[-1] for c in b.calls() if c[:2] in (["rm", "-f"], ["inspect", "-f"])}
    assert touched == {"b" * 64, "c" * 64, "d" * 64}, "only our fleet's unwanted containers are even looked at"


def test_the_remove_verb_rereads_the_label_and_skips_a_container_that_is_not_ours(world):
    b = world.boxes["node-1"]
    b.add("a" * 64, "theirs", **{"catflops.fleet": "1" * 16})
    b.add("b" * 64, "mine", **{"catflops.fleet": "0123456789abcdef"})
    code, out = b.run("remove", "0123456789abcdef", "a" * 64, "b" * 64, "c" * 64)
    assert code == 0 and out["removed"] == ["b" * 64] and out["skipped"] == ["a" * 64]
    assert set(b.containers()) == {"a" * 64}


def test_unwanted_is_the_one_rule(world):
    fleet = fleet_of()
    ok = {"box": "f" * 16, "role": "rank", "server": "pair"}
    assert bs.unwanted(ok, box="node-1", box_id="f" * 16, fleet=fleet) == ""
    assert "does not run on box gateway" in bs.unwanted(ok, box="gateway", box_id="f" * 16, fleet=fleet)
    # a classic server (control: broker) is the broker's, never a server of the fleet's own containers
    assert "not in the fleet file" in bs.unwanted({**ok, "server": "node-1-classic"}, box="node-1",
                                                  box_id="f" * 16, fleet=fleet)
    assert bs.unwanted({"box": "f" * 16, "role": "build"}, box="node-1", box_id="f" * 16, fleet=fleet) == ""
    assert "retired" in bs.unwanted({"box": "f" * 16, "role": ""}, box="node-1", box_id="f" * 16, fleet=fleet)


# ── a box removed from the fleet file ─────────────────────────────────────────────────────────

WITHOUT_NODE_2 = """
panel:
  style: vibe
gateway: {box: gateway}
memory_free: {ram_gib: 5, vram_gib: 0.5}
boxes:
  node-1:
    hostname: node-1-host
    platform: linux/arm64
    ssh: operator@192.0.2.10
    cards:
      - {index: 0, type: gb10, serves: false}
  gateway:
    hostname: gateway-host
    platform: linux/amd64
    cards:
      - {index: 0, type: radeon8060s, serves: false}
box_groups:
  one: {boxes: [node-1]}
  gateway: {boxes: [gateway]}
servers: {}
load_balancers:
  chat: {port: none, task: chat, default: true, names: [], loose: refuse}
"""


def test_a_removed_box_is_torn_down_over_its_last_connection_once_reached(world):
    setup = world.setup(fleet_of())
    fleet_id, box_id = _seed(world, setup, "node-2")
    b2 = world.boxes["node-2"]
    b2.add("a" * 64, "rank", **{"catflops.fleet": fleet_id, "catflops.box": box_id, "catflops.role": "rank",
                                "catflops.server": "pair"})
    b2.add("b" * 64, "comfyui")
    world.down("operator@192.0.2.11")
    setup.adopt(fleet_of(WITHOUT_NODE_2))
    assert world.ledger.known("node-2") is None and "node-2" in world.ledger.teardowns()
    world.now += 1
    setup.tick()
    pending = setup.view()["teardown"]["node-2"]
    assert pending["ssh"] == "operator@192.0.2.11" and "No route to host" in pending["error"]
    assert b2.identity_file.exists()
    world.down()
    world.now += 31
    setup.tick()
    assert setup.view()["teardown"] == {}
    assert set(b2.containers()) == {"b" * 64}
    assert not b2.identity_file.exists()
    assert not b2.identity_file.parent.exists(), "the empty ~/.catflops goes with it (Phase A): the box as it was"


def test_teardown_keeps_a_catflops_dir_that_holds_anything_else(world):
    setup = world.setup(fleet_of())
    _seed(world, setup, "node-2")
    b2 = world.boxes["node-2"]
    (b2.identity_file.parent / "notes.txt").write_text("the operator's")
    setup.adopt(fleet_of(WITHOUT_NODE_2))
    world.now += 1
    setup.tick()
    assert setup.view()["teardown"] == {} and not b2.identity_file.exists()
    assert (b2.identity_file.parent / "notes.txt").read_text() == "the operator's", "never removed: not ours"


def test_a_box_removed_while_the_gateway_was_down_is_parked_at_start(world):
    setup = world.setup(fleet_of())
    _seed(world, setup, "node-2")
    again = world.setup(fleet_of(WITHOUT_NODE_2))
    assert "node-2" in world.ledger.teardowns()
    again.tick()
    assert not world.boxes["node-2"].identity_file.exists()


def test_a_box_back_in_the_file_before_its_teardown_is_set_up_again_not_torn_down(world):
    setup = world.setup(fleet_of())
    _, box_id = _seed(world, setup, "node-2")
    world.down("operator@192.0.2.11")
    setup.adopt(fleet_of(WITHOUT_NODE_2))
    setup.tick()
    world.down()
    setup.adopt(fleet_of())
    assert world.ledger.teardowns() == {} and world.ledger.known("node-2")["box_id"] == box_id
    world.now += 1
    setup.tick()
    assert setup.view()["boxes"]["node-2"]["state"] == "ready"
    assert world.boxes["node-2"].identity_file.exists()


def test_teardown_leaves_an_identity_that_is_not_the_removed_boxes(world):
    b = world.boxes["node-1"]
    b.run("claim", "0123456789abcdef", "fedcba9876543210")
    b.add("a" * 64, "rank", **{"catflops.fleet": "0123456789abcdef", "catflops.box": "1111111111111111"})
    code, out = b.run("teardown", "0123456789abcdef", "1111111111111111")
    assert code == 2 and "this host is box fedcba9876543210" in out["error"], "another box answers: refused"
    assert b.identity_file.exists() and set(b.containers()) == {"a" * 64}, "nothing torn down there"


# ── the executor labels a rank with box setup's identity ──────────────────────────────────────


def test_an_up_on_a_box_box_setup_has_not_passed_never_dials(tmp_path):
    from tests.test_tp_rank import FakeBox, FakeSsh
    ssh = FakeSsh(FakeBox(tmp_path))
    ex, host = ssh.executor(identity=lambda box, target: f"box {box} has not been set up yet")
    ok, why = ex.up(host, rank=0, gen=7, max_num_seqs=8, max_model_len=65536)
    assert not ok and why == "up: box box-a has not been set up yet"
    assert ssh.calls() == []


def test_an_up_sends_the_identity_box_setup_verified_for_that_connection(tmp_path):
    from tests.test_tp_rank import BOX_ID, FLEET_ID, NAME, FakeBox, FakeSsh
    box = FakeBox(tmp_path)
    ssh = FakeSsh(box)
    asked = []

    def identity(b, target):
        asked.append((b, target))
        return FLEET_ID, BOX_ID
    ex, host = ssh.executor(identity=identity)
    ok, why = ex.up(host, rank=0, gen=7, max_num_seqs=8, max_model_len=65536)
    assert ok, why
    assert asked == [("box-a", "user@192.0.2.2")]
    assert {k: v for k, v in box.containers()[NAME]["labels"].items() if k.startswith("catflops.")} == \
        bs.labels(FLEET_ID, BOX_ID, "rank", "pair")
    # the box's identity file decides: an id it does not carry is refused there, before docker
    ex2, _ = ssh.executor(identity=lambda b, t: (FLEET_ID, "1" * 16))
    from vllm_lb.cluster_exec import LaunchRefused
    with pytest.raises(LaunchRefused, match="this host is box fedcba9876543210"):
        ex2.up(host, rank=0, gen=8, max_num_seqs=8, max_model_len=65536)


# ── a Start waits for box setup; a join and a swap do not ─────────────────────────────────────


class _Setup:
    def __init__(self, problems):
        self.problems = problems

    def problem(self, box, ssh):
        return self.problems.get(box, "")


def _pair_run(tmp_path):
    from dataclasses import replace
    from tests.fleet_files import write
    from vllm_lb.cluster_run import ClusterRun
    from vllm_lb.config import Config
    from vllm_lb.hub import Hub
    cfg = replace(Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PAIR),
                                   "LB_SERVER_STATE": str(tmp_path / "c.json")}),
                  listen_host="127.0.0.1", listen_port=0, perf_dir=str(tmp_path / "perf"))
    return ClusterRun(cfg, Hub(cfg), None)


def test_a_start_of_an_ssh_server_is_blocked_by_a_box_that_has_not_passed_box_setup(tmp_path):
    run = _pair_run(tmp_path)
    with run.start_guard("pair") as blocked:
        assert blocked == [], "no box setup wired: nothing of it is asked"
    run.box_setup = _Setup({"node-2": "box node-2 did not pass box setup: gpu_runtime: docker has no nvidia runtime"})
    with run.start_guard("pair") as blocked:
        assert blocked == [{"box": "node-2", "server": None,
                            "reason": "box node-2: box node-2 did not pass box setup: gpu_runtime: docker has no "
                                      "nvidia runtime"}]
    assert run.blockers("pair") == [], "a join or a swap is never blocked by box setup"
    run.box_setup = _Setup({})
    with run.start_guard("pair") as blocked:
        assert blocked == []


# ── round 21: a reused address, and a swap landing mid-tick ───────────────────────────────────


def test_r21_teardown_over_a_reused_address_removes_a_live_boxes_ranks(world):
    """node-2 is removed while unreachable; its old address is then given to node-1 (DHCP, re-cabling). The retried
    teardown must recognise node-1 by its identity and refuse, naming both — never remove node-1's rank."""
    setup = world.setup(fleet_of())
    setup.tick()
    v = setup.view()
    fleet_id, one, two = v["fleet_id"], v["boxes"]["node-1"]["box_id"], v["boxes"]["node-2"]["box_id"]
    b1 = world.boxes["node-1"]
    b1.add("a" * 64, "qwen38-cluster-vllm", **{"catflops.fleet": fleet_id, "catflops.box": one,
                                                "catflops.role": "rank", "catflops.server": "pair"})
    world.down("operator@192.0.2.11")
    setup.adopt(fleet_of(WITHOUT_NODE_2))
    world.now += 1
    setup.tick()
    world.down()
    world.route("operator@192.0.2.11", "node-1")
    world.now += 31
    setup.tick()
    assert set(b1.containers()) == {"a" * 64}
    assert b1.identity_file.exists()
    pending = setup.view()["teardown"]["node-2"]
    assert f"this host is box {one}" in pending["error"] and two in pending["error"], pending


def test_r21_teardown_removes_only_the_removed_boxes_containers(world):
    """On a host with no identity (or the removed box's own), teardown takes only containers labelled for THAT box."""
    b = world.boxes["node-1"]
    b.add("a" * 64, "theirs", **{"catflops.fleet": "0123456789abcdef", "catflops.box": "2" * 16})
    b.add("b" * 64, "mine", **{"catflops.fleet": "0123456789abcdef", "catflops.box": "1" * 16})
    code, out = b.run("teardown", "0123456789abcdef", "1" * 16)
    assert code == 0 and out["removed"] == ["b" * 64]
    assert set(b.containers()) == {"a" * 64}


def test_r21_reconcile_judges_by_the_fleet_the_tick_started_with(world):
    """A live swap that lands while the probe is out: reconcile judges against the CURRENT fleet, never removes a rank
    the new fleet runs."""
    setup = world.setup(fleet_of())
    fleet_id, box_id = _seed(world, setup)
    b = world.boxes["node-1"]
    b.add("a" * 64, "qwen38-cluster-vllm", **{"catflops.fleet": fleet_id, "catflops.box": box_id,
                                               "catflops.role": "rank", "catflops.server": "pair"})
    old = fleet_of(PAIR.replace("servers:\n  pair:", "servers:\n  pair2:")
                   .replace("loose: [[pair, ", "loose: [[pair2, "))
    setup.adopt(old)
    world.heard["node-1"] = None

    def heard(box):
        setup.adopt(fleet_of())                       # the swap lands between the probe and reconcile
        return True, "heard"
    setup.heard = heard
    world.now += 400
    setup.tick()
    assert set(b.containers()) == {"a" * 64}


# ── round 21 mutants: the identity paths, the control rule, the id filter ─────────────────────


def test_r21_a_host_claiming_another_known_box_of_this_fleet_is_refused_naming_it(world):
    """B10a: the gateway's record of node-1 is gone, and node-1's address now reaches node-2's machine."""
    setup = world.setup(fleet_of())
    setup.tick()
    two = setup.view()["boxes"]["node-2"]["box_id"]
    (world.tmp / "state" / "boxes" / "known" / "node-1.json").unlink()
    world.route("operator@192.0.2.10", "node-2")
    world.now += 400
    setup.tick()
    detail = steps(setup.view()["boxes"]["node-1"])["identity"]
    assert not detail["ok"] and f"this host is {two}, which is box node-2 of this fleet" in detail["detail"]
    assert "the fleet file says node-1" in detail["detail"]


def test_r21_a_host_with_this_fleets_id_for_a_box_the_state_does_not_know_is_refused(world):
    """B10b: the host carries our fleet id and a box id no record names: refused, never adopted, file untouched."""
    ledger = bs.Ledger(str(world.tmp / "state" / "boxes"))
    line = f'{{"fleet": "{ledger.fleet_id()}", "box": "{"3" * 16}"}}\n'
    world.boxes["node-1"].identity_file.parent.mkdir()
    world.boxes["node-1"].identity_file.write_text(line)
    setup = world.setup(fleet_of())
    setup.tick()
    detail = steps(setup.view()["boxes"]["node-1"])["identity"]
    assert not detail["ok"] and f"this host is box {'3' * 16} of this fleet, which this gateway's state does not know" \
        in detail["detail"]
    assert world.boxes["node-1"].identity_file.read_text() == line
    assert world.ledger.known("node-1") is None


def test_r21_identity_answers_only_for_the_connection_setup_passed_over(world):
    """B18: a passed setup over one address is no answer for another."""
    setup = world.setup(fleet_of())
    setup.tick()
    assert isinstance(setup.identity("node-1", "operator@192.0.2.10"), tuple)
    why = setup.identity("node-1", "ops@203.0.113.7")
    assert isinstance(why, str) and "was set up over operator@192.0.2.10, not ops@203.0.113.7" in why


def test_r21_a_swap_that_changes_a_boxs_ssh_drops_its_report_until_the_new_address_passes(world):
    """B19: after the swap, neither the old nor the new address has an identity until a setup over the new one."""
    setup = world.setup(fleet_of())
    setup.tick()
    world.route("ops@203.0.113.7", "node-1")
    setup.adopt(fleet_of(with_ssh(PAIR, "node-1", "ops@203.0.113.7")))
    assert setup.view()["boxes"]["node-1"]["state"] == "pending"
    assert isinstance(setup.identity("node-1", "operator@192.0.2.10"), str)
    assert isinstance(setup.identity("node-1", "ops@203.0.113.7"), str)
    setup.tick()
    assert isinstance(setup.identity("node-1", "ops@203.0.113.7"), tuple)


def test_r21_a_container_of_a_role_its_servers_control_runs_none_of_is_unwanted():
    """B7: a `rank` labelled for a local server, a `node` for an ssh one — each removed with its reason."""
    from types import SimpleNamespace as NS
    box = NS(name="node-1")
    fleet = NS(servers={"edge": NS(boxes=(box,), control="local"), "pair": NS(boxes=(box,), control="ssh")})
    c = {"box": "f" * 16, "role": "rank", "server": "edge"}
    assert bs.unwanted(c, box="node-1", box_id="f" * 16, fleet=fleet) == \
        "server 'edge' is control local, which runs no rank container"
    assert bs.unwanted({**c, "role": "node", "server": "pair"}, box="node-1", box_id="f" * 16, fleet=fleet) == \
        "server 'pair' is control ssh, which runs no node container"
    assert bs.unwanted({**c, "role": "node"}, box="node-1", box_id="f" * 16, fleet=fleet) == ""


def test_r21_a_probed_container_whose_id_is_not_hex_is_never_sent_to_remove(world):
    """B8: only a docker id (12-64 lowercase hex) ever reaches `remove`, whatever the probe reported."""
    setup = world.setup(fleet_of())
    fleet_id, box_id = _seed(world, setup)
    b = world.boxes["node-1"]
    b.add("not-an-id;x", "odd", **{"catflops.fleet": fleet_id, "catflops.box": box_id, "catflops.role": "warmer"})
    world.now += 400
    setup.tick()
    assert "not-an-id;x" in b.containers()
    assert not [c for c in b.calls() if c[:2] in (["rm", "-f"], ["inspect", "-f"])]
    assert steps(setup.view()["boxes"]["node-1"])["reconcile"]["ok"]


def test_r21_teardown_on_a_host_whose_identity_is_garbled_is_refused_and_touches_nothing(world):
    """F6: an identity file this gateway did not write is never read as absent."""
    b = world.boxes["node-1"]
    b.identity_file.parent.mkdir()
    b.identity_file.write_text("hello\n")
    b.add("a" * 64, "rank", **{"catflops.fleet": "0123456789abcdef", "catflops.box": "1" * 16})
    code, out = b.run("teardown", "0123456789abcdef", "1" * 16)
    assert code == 2 and "not one this gateway reads" in out["error"]
    assert set(b.containers()) == {"a" * 64} and b.identity_file.read_text() == "hello\n"


@pytest.mark.parametrize("change", ["removed", "new ssh"])
def test_r21_a_box_a_swap_changes_while_it_is_probed_is_not_reconciled(world, change):
    """F5: the box left the fleet file (or got another ssh) during the probe: reconcile does not run on it."""
    setup = world.setup(fleet_of())
    fleet_id, box_id = _seed(world, setup, "node-2")
    b2 = world.boxes["node-2"]
    b2.add("a" * 64, "old", **{"catflops.fleet": fleet_id, "catflops.box": box_id, "catflops.role": "rank",
                               "catflops.server": "gone"})
    swapped = fleet_of(WITHOUT_NODE_2 if change == "removed" else with_ssh(PAIR, "node-2", "ops@203.0.113.8"))
    seen = {}

    def heard(box):
        if box.name == "node-2":
            setup.adopt(swapped)
        return True, "heard"
    setup.heard = heard
    original = setup._reconcile

    def spy(*a, **kw):
        step = original(*a, **kw)
        seen[a[1].name] = step
        return step
    setup._reconcile = spy
    world.now += 400
    setup.tick()
    assert set(b2.containers()) == {"a" * 64}
    assert seen["node-2"].ok is False and seen["node-2"].detail == \
        "not run: the fleet file changed this box while it was probed"


# ── the store survey (Phase A F2, 2026-12-04) ──────────────────────────────────────────────────────────────────────

def test_every_contact_that_reaches_a_box_runs_the_survey_and_an_unreached_one_does_not(world):
    """What each box's models store holds at the standard paths is asked on every contact that reached it (the survey,
    inventory.survey_models, wired by __main__), so the board's plan says `verify` for a copy already there before any
    drop — not only when a drop asks."""
    called = []
    setup = world.setup(fleet_of(), survey=lambda fleet, box: called.append(box.name), retry_s=30)
    setup.tick()
    assert sorted(called) == ["node-1", "node-2"], "the gateway's box has no ssh: never surveyed"
    world.down("operator@192.0.2.11")
    world.now += 400
    called.clear()
    setup.tick()
    assert called == ["node-1"], called


def test_a_survey_that_raises_is_logged_never_out_of_the_tick(world, caplog):
    def boom(fleet, box):
        raise RuntimeError("store probe broke")
    setup = world.setup(fleet_of(), survey=boom)
    setup.tick()
    assert setup.view()["boxes"]["node-1"]["state"] == "ready"
    assert "store probe broke" in caplog.text


def test_every_contact_that_reached_a_box_reports_its_boot_id_to_the_power_record(world):
    """box_power.py: each contact's boot id is handed on (`contact`) so a boot brings its servers back; a box that did
    not answer hands nothing on (it may be off, not booted)."""
    seen = []
    world.down("operator@192.0.2.11")
    setup = world.setup(fleet_of(), contact=lambda box, boot_id: seen.append((box, boot_id)))
    setup.tick()
    assert [b for b, _ in seen] == ["node-1"], seen
    assert seen[0][1] == setup._reports["node-1"].boot_id
