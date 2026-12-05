"""THE IMAGE REACHES EVERY BOX (vllm_lb/provision.py `ImageStep`, servers_api.py's drop, placement.image_steps) — per
box, each box's docker holding the same id (operator ruling 2026-12-03: images are per box; models are one shared store).

A drop asks every box first; a box that does not answer refuses it 503 naming the box, never "absent". Otherwise the
server is written and its provisioning job runs the image step: ONE build on the head while nothing holds it (R7),
saved once as the archive in the head's images store, each other box sent that archive into its own docker, every step
said as a phase (minutes for a build, GiB for a send), and the boxes asked again after each. A step placement refuses
(a write past health.disk_full_pct) refuses the drop 409 naming the box; one that becomes refused while the job runs
fails the job in the same words.

Two halves:
  - the job, over the real gateway and Provisioner: the probe is the recorded stand-in (tests.test_placement
    RecordedProber), and the step's three actions (build.sh, the head's `docker load -i`, the send) are replaced by
    `World`, which changes that record the way the real ones change the boxes;
  - the actions themselves, for real against stand-ins: build.sh is a script here, ssh runs the command in a local
    bash under the box's own home, docker is a script that keeps what it loaded.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_box_setup import _install
from tests.test_placement import NATIVE, STORE, native_item, native_tag, stock
from tests.test_servers_api import gateway  # noqa: F401 — the fixture
from vllm_lb import inventory as inv
from vllm_lb import provision
from vllm_lb.fleet import parse_fleet

ID = "sha256:" + "a" * 64
OTHER = "sha256:" + "b" * 64
GB21 = 21_000_000_000
PATH = f"{STORE}/{native_item().rel}"


class World:
    """THE BOXES BEHIND THE IMAGE STEP'S ACTIONS: each box's docker id of the native tag (or None), whether its images
    store keeps the archive, its disk %. build.sh `remote` puts the id in the head's docker, `store` puts the archive in
    the head's store, the head's load and a send put the archive's id in that box's docker; each rewrites the record
    the probe stand-in reads. `fail[action]` makes that action fail; `gate[action]` holds it until set; `after[action]`
    runs once it has changed the boxes."""

    def __init__(self, tmp_path, monkeypatch, **boxes):
        self.tmp_path = tmp_path
        self.boxes = {b: {"docker": None, "stored": False, "disk": 50, **kw} for b, kw in boxes.items()}
        self.calls: list[tuple] = []
        self.fail: dict[str, str] = {}
        self.gate: dict[str, threading.Event] = {}
        self.after: dict[str, object] = {}
        self.write()
        world = self

        def build_sh(step, job, phase, said, engine, build, accelerator, action, *args):
            job.say(phase, f"{said} · 0 min", force=True)
            world.act(action, args[0], *args[1:])

        monkeypatch.setattr(provision.ImageStep, "_build_sh", build_sh)
        monkeypatch.setattr(provision.ImageStep, "_load", lambda step, job, head, path: world.act("load", head, path))
        monkeypatch.setattr(provision.ImageStep, "_send",
                            lambda step, job, head, box, path, size: world.act("send", box, head, path, size))

    def write(self) -> None:
        for b, st in self.boxes.items():
            tags = {native_tag(): {"id": st["docker"], "bytes": GB21}} if st["docker"] else {}
            stock(self.tmp_path, b, tags, stored=st["stored"], disk=st["disk"])

    def box_of(self, who: str) -> str:
        return {"operator@192.0.2.10": "node-1", "operator@192.0.2.11": "node-2"}.get(who, who)

    def act(self, action: str, who: str, *rest) -> None:
        box = self.box_of(who)
        self.calls.append((action, box, *rest))
        if action in self.gate:
            self.gate[action].wait(10)
        if action in self.fail:
            raise provision.StepFailed(self.fail[action])
        st = self.boxes[box]
        if action == "remote":
            st["docker"] = ID
        elif action == "store":
            st["stored"] = True
        else:
            st["docker"] = ID
        self.write()
        if action in self.after:
            self.after.pop(action)()


def drop(g):
    return g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})


def boot(gateway, monkeypatch, **boxes):
    g = gateway(stocked=())
    return g, World(g.tmp_path, monkeypatch, **boxes)


def settle(g, name="flash-next", timeout=20.0) -> dict:
    """The job's outcome: wait for ITS end (`Job.ended`, set after its last write of provision.json), then read the
    file — never a state read beside a liveness check, which can pair a `running` read with a thread that ended
    between the two."""
    p = g.proxy.servers_api.provisioner
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        job = p.jobs.get(name)
        if job is not None and job.ended.wait(max(0.0, min(0.05, end - time.monotonic()))):
            if p.jobs.get(name) is job:                       # not replaced by a retry meanwhile
                return p.read(name) or {}
        elif job is None:
            time.sleep(0.02)
    raise AssertionError(f"{name}'s job did not end: {p.read(name)}")


@pytest.fixture
def phases(monkeypatch):
    """Every phase line a job says, in order."""
    lines: list[str] = []
    real = provision.Job.say

    def say(job, name, text, *a, **kw):
        lines.append(text)
        return real(job, name, text, *a, **kw)
    monkeypatch.setattr(provision.Job, "say", say)
    return lines


# ── the job ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_no_image_anywhere_is_built_once_on_the_head_stored_once_sent_to_the_other_box_and_started(
        gateway, monkeypatch, phases):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {}, "node-2": {}})
    status, body = drop(g)
    assert status == 201, body
    assert [(s["phase"], s["box"]) for s in body["provisioning"]] == [("build", "node-1"), ("send", "node-2")]
    job = settle(g)
    assert job["state"] != "failed", job
    assert world.calls == [("remote", "node-1"), ("store", "node-1", STORE), ("send", "node-2", "node-1", PATH, GB21)]
    assert "preparing node-1 · 0 min" in phases and "storing the image in node-1's images store · 0 min" in phases
    assert g.desired("flash-next").mode == "cluster", "switched up through the drop's own path once every box has it"


def test_the_heads_docker_holding_it_is_stored_then_sent_and_built_nowhere(gateway, monkeypatch):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {"docker": ID}, "node-2": {}})
    assert drop(g)[0] == 201
    assert settle(g)["state"] != "failed"
    assert world.calls == [("store", "node-1", STORE), ("send", "node-2", "node-1", PATH, GB21)]


def test_the_heads_docker_lacking_it_loads_its_own_stored_archive_then_sends(gateway, monkeypatch):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {"stored": True}, "node-2": {}})
    assert drop(g)[0] == 201
    assert settle(g)["state"] != "failed"
    assert world.calls == [("load", "node-1", PATH), ("send", "node-2", "node-1", PATH, GB21)]


def test_another_id_in_a_boxs_docker_is_sent_the_heads_again(gateway, monkeypatch):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {"docker": ID, "stored": True},
                                              "node-2": {"docker": OTHER}})
    assert drop(g)[0] == 201
    assert settle(g)["state"] != "failed"
    assert world.calls == [("send", "node-2", "node-1", PATH, GB21)]


def test_every_box_holding_it_starts_at_once_with_no_job(gateway, monkeypatch):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {"docker": ID}, "node-2": {"docker": ID}})
    status, body = drop(g)
    assert status == 201 and "provisioning" not in body, body
    assert "flash-next" not in g.proxy.servers_api.provisioner.jobs and world.calls == []
    assert set(g.prober.calls) == {"node-1", "node-2"}, "the drop asked every box first"


def test_a_head_held_when_the_build_would_begin_fails_the_job_naming_the_holder(gateway, monkeypatch):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {}, "node-2": {}})
    from vllm_lb.state import VLLM

    def classic_comes_up(box):
        if len(g.prober.calls) > 2:                 # after the drop's own look at both boxes: the job's
            b = next(b for b in g.hub.backends() if b.kind == VLLM and b.box == "node-1")
            b.live = True
    g.prober.before = classic_comes_up
    assert drop(g)[0] == 201
    job = settle(g)
    assert job["state"] == "failed", job
    assert job["error"] == ("node-1 has no image for this recipe: it is built there, which needs the box whole — it is "
                            "busy with node-1-classic"), job["error"]
    assert world.calls == [], "nothing built on a held box"


def test_a_head_held_at_the_drop_is_refused_naming_the_holder_before_any_job(gateway, monkeypatch):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {}, "node-2": {}})
    from vllm_lb.state import VLLM
    next(b for b in g.hub.backends() if b.kind == VLLM and b.box == "node-1").live = True
    status, body = drop(g)
    assert status == 409 and "node-1 has no image for this recipe: it is built there, which needs the box whole — it is busy with node-1-classic" in body["error"]["message"], body
    assert "flash-next" not in g.proxy.servers_api.provisioner.jobs and world.calls == []


def test_a_failed_build_fails_the_job_in_build_shs_words_and_starts_nothing(gateway, monkeypatch):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {}, "node-2": {}})
    world.fail["remote"] = "build.sh remote operator@192.0.2.10 exited 1: zig build failed"
    assert drop(g)[0] == 201
    job = settle(g)
    assert job["state"] == "failed" and "zig build failed" in job["error"], job
    assert [c[0] for c in world.calls] == ["remote"]
    assert g.desired("flash-next") is None or g.desired("flash-next").mode != "cluster"


def test_a_send_that_leaves_the_box_without_the_id_fails_the_job_naming_it(gateway, monkeypatch):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {"docker": ID, "stored": True}, "node-2": {}})

    def lost():
        world.boxes["node-2"]["docker"] = None
        world.write()
    world.after["send"] = lost
    assert drop(g)[0] == 201
    job = settle(g)
    assert job["state"] == "failed" and "send on node-2 ran and the box still lacks the image" in job["error"], job


def test_a_box_filled_past_the_threshold_while_the_job_runs_fails_it_naming_the_box_and_percent(
        gateway, monkeypatch):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {}, "node-2": {}})

    def fills():
        world.boxes["node-2"]["disk"] = 95
        world.write()
    world.after["store"] = fills
    assert drop(g)[0] == 201
    job = settle(g)
    assert job["state"] == "failed", job
    assert "node-2's disk under /var/lib/docker is 95% full" in job["error"] and "disk_full_pct 90" in job["error"]
    assert [c[0] for c in world.calls] == ["remote", "store"], "nothing sent onto a full disk"


def test_a_send_past_the_threshold_at_the_drop_is_refused_409_naming_the_box(gateway, monkeypatch):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {"docker": ID, "stored": True}, "node-2": {"disk": 97}})
    status, body = drop(g)
    assert status == 409 and body["error"]["type"] == "needs_provisioning", body
    assert "node-2" in body["error"]["message"] and "97%" in body["error"]["message"]
    assert "flash-next" not in (g.fleet()["servers"] or {}) and world.calls == []


def test_an_unreachable_box_is_503_naming_it_never_absent_and_nothing_is_written(gateway, monkeypatch):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {"docker": ID}, "node-2": {"docker": ID}})
    g.prober.down = {"node-2"}
    status, body = drop(g)
    assert status == 503 and body["error"]["type"] == "box_unreachable", body
    assert "node-2" in body["error"]["message"] and "No route to host" in body["error"]["message"]
    assert "absent" not in body["error"]["message"]
    assert "flash-next" not in (g.fleet()["servers"] or {}) and world.calls == []


def test_a_box_unreachable_when_the_job_asks_fails_it_naming_the_box(gateway, monkeypatch):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {}, "node-2": {}})
    world.after["store"] = lambda: g.prober.down.add("node-2")
    assert drop(g)[0] == 201
    job = settle(g)
    assert job["state"] == "failed" and "node-2" in job["error"] and "No route to host" in job["error"], job
    assert [c[0] for c in world.calls] == ["remote", "store"]


# ── the actions, for real against stand-ins ───────────────────────────────────────────────────────────────────────────

FAKE_SSH = r'''#!PYTHON
"""ssh that is not a network: the command line to a local bash under the box's own home (homes/<target>), its bin
first on PATH, stdin passed through; every call logged. The box's shell in a SESSION OF ITS OWN, as a real box's is on
another machine: ending this ssh's process group ends this ssh, never the box's command — only the box's own watch
(provision.BOX_WATCH) does."""
import json, os, subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parent
args = sys.argv[1:]
with (root / "ssh-calls.jsonl").open("a") as f:
    f.write(json.dumps(args) + "\n")
home = root / "homes" / args[-2].replace("@", "_")
env = {**os.environ, "HOME": str(home), "PATH": f"{home}/bin:{os.environ['PATH']}"}
sys.exit(subprocess.run(["bash", "-c", args[-1]], env=env, start_new_session=True).returncode)
'''

FAKE_DOCKER = r'''#!PYTHON
"""docker load (stdin or -i) that keeps what it read in $HOME/loaded and its byte count in $HOME/loaded.n."""
import os, sys
from pathlib import Path
home = Path(os.environ["HOME"])
args = sys.argv[1:]
if (home / "docker-fails").exists():
    sys.stderr.write((home / "docker-fails").read_text()); sys.exit(1)
if args[:1] != ["load"]:
    sys.stderr.write(f"fake docker: unexpected {args}\n"); sys.exit(97)
data = Path(args[2]).read_bytes() if args[1:2] == ["-i"] else sys.stdin.buffer.read()
(home / "loaded").write_bytes(data)
print("Loaded image: " + data[:16].decode("ascii", "replace"))
'''


class Stand:
    """The stand-ins: an ssh, a home per box with a docker on its PATH, a job that records what it says."""

    def __init__(self, tmp_path: Path):
        self.tmp = tmp_path
        _install(tmp_path / "ssh" / "ssh", FAKE_SSH)
        for who in ("operator_192.0.2.10", "operator_192.0.2.11"):
            _install(tmp_path / "ssh" / "homes" / who / "bin" / "docker", FAKE_DOCKER)
        self.fleet = parse_fleet(FLEET, "fleet.yml")
        self.lines: list[tuple] = []
        remote = inv.Remote(key_path="/run/k", known_hosts="/run/kh", ssh_bin=str(tmp_path / "ssh" / "ssh"),
                            control_dir=str(tmp_path))
        p = SimpleNamespace(remote=remote, fleet=lambda: self.fleet, api=SimpleNamespace(pins_dir=str(tmp_path)))
        self.job = SimpleNamespace(p=p, proc=None, cancelled=threading.Event(),
                                   say=lambda name, said, done=None, total=None, unit=None, force=False:
                                   self.lines.append((name, said, done, total, unit)))

    def home(self, box: str) -> Path:
        return self.tmp / "ssh" / "homes" / {"node-1": "operator_192.0.2.10", "node-2": "operator_192.0.2.11"}[box]

    def calls(self) -> list:
        return [json.loads(x) for x in (self.tmp / "ssh" / "ssh-calls.jsonl").read_text().splitlines()]


FLEET = """
panel: {style: vibe}
gateway: {box: gateway}
memory_free: {ram_gib: 5, vram_gib: 0.5}
boxes:
  node-1:
    hostname: node-1-host
    platform: linux/arm64
    ssh: operator@192.0.2.10
    cards: [{index: 0, type: gb10, serves: false}]
  node-2:
    hostname: node-2-host
    platform: linux/arm64
    ssh: operator@192.0.2.11
    cards: [{index: 0, type: gb10, serves: false}]
  gateway: {hostname: gateway-host, platform: linux/amd64, cards: []}
box_groups:
  node-1: {boxes: [node-1]}
  node-2: {boxes: [node-2]}
  gateway: {boxes: [gateway]}
servers: {}
load_balancers: {}
"""


@pytest.fixture
def stand(tmp_path):
    return Stand(tmp_path)


def test_a_send_streams_the_heads_archive_into_the_boxs_docker_saying_its_gib(stand, monkeypatch):
    monkeypatch.setattr(provision, "CHUNK", 1 << 20)
    archive = stand.tmp / "store" / "img"
    archive.mkdir(parents=True)
    data = b"engine-x:build-1 " + os.urandom(3 * (1 << 20))
    (archive / "image.tar").write_bytes(data)
    provision.ImageStep()._send(stand.job, "node-1", "node-2", str(archive), len(data))
    assert (stand.home("node-2") / "loaded").read_bytes() == data, "every byte, in order, into node-2's docker"
    calls = {c[-2]: c for c in stand.calls()}           # the two run at once: logged in either order
    cat, load = calls["operator@192.0.2.10"], calls["operator@192.0.2.11"]
    assert cat[-1] == provision.watched(f"cat {archive}/image.tar") and load[-1] == provision.watched("docker load")
    assert cat[4:7] == ["-i", "/run/k", "-o"], "the gateway's own ssh (its pinned key, known hosts), unshared"
    sends = [x for x in stand.lines if x[0] == "sending"]
    assert sends[0][1] == "sending the image to node-2 0.0/0.0 GiB" and sends[0][2:] == (0, len(data), "bytes")
    assert sends[-1][2] == len(data) and len(sends) >= 4, sends


def test_a_send_whose_docker_load_fails_names_the_box_and_dockers_words(stand):
    archive = stand.tmp / "store" / "img"
    archive.mkdir(parents=True)
    (archive / "image.tar").write_bytes(b"x" * 100)
    (stand.home("node-2") / "docker-fails").parent.mkdir(parents=True, exist_ok=True)
    (stand.home("node-2") / "docker-fails").write_text("Error processing tar file: no space left on device\n")
    with pytest.raises(provision.StepFailed) as e:
        provision.ImageStep()._send(stand.job, "node-1", "node-2", str(archive), 100)
    assert "docker load on node-2 exited 1: Error processing tar file: no space left on device" in str(e.value)


def test_a_send_whose_archive_cannot_be_read_names_the_head(stand):
    with pytest.raises(provision.StepFailed) as e:
        provision.ImageStep()._send(stand.job, "node-1", "node-2", str(stand.tmp / "nowhere"), 100)
    assert "reading the archive on node-1 exited 1" in str(e.value) and "No such file" in str(e.value)


def test_the_heads_load_runs_docker_load_on_its_own_stored_archive(stand):
    archive = stand.tmp / "store" / "img"
    archive.mkdir(parents=True)
    (archive / "image.tar").write_bytes(b"engine-x:build-1 tar")
    provision.ImageStep()._load(stand.job, "node-1", str(archive))
    assert (stand.home("node-1") / "loaded").read_bytes() == b"engine-x:build-1 tar"
    (call,) = stand.calls()
    assert call[-1] == provision.watched(f"docker load -i {archive}/image.tar")
    assert stand.lines[0][1] == "loading the image into node-1 from its images store"


def test_build_sh_runs_with_the_gateways_ssh_word_for_word_its_minutes_said_while_it_runs(stand, monkeypatch):
    (stand.tmp / "build.sh").write_text('echo "$BOX_SSH|$*" > "$(dirname "$0")/ran"; sleep 0.5\n')
    monkeypatch.setattr(provision, "RESAY_S", 0.05)
    ticks = iter(range(0, 10_000, 61))
    monkeypatch.setattr(provision.ImageStep, "clock", staticmethod(lambda: float(next(ticks))))
    provision.ImageStep()._build_sh(stand.job, "preparing", "preparing node-1", "tensorfold", "native",
                                    "nvidia-sm121", "remote", "operator@192.0.2.10")
    words, args = (stand.tmp / "ran").read_text().strip().split("|")
    assert words.split() == provision._unshared(stand.job.p.remote.options()), \
        "BOX_SSH: the gateway's ssh options, word for word, on a connection of its own (no shared master)"
    assert "--" not in words.split(), "build.sh puts its own `--` before the box: BOX_SSH holds only options"
    assert args == "tensorfold native nvidia-sm121 remote operator@192.0.2.10"
    said = [x[1] for x in stand.lines]
    assert said[0] == "preparing node-1 · 0 min" and "preparing node-1 · 1 min" in said, said
    assert stand.job.proc is None


def test_a_failing_build_sh_is_a_step_failure_naming_its_last_line(stand):
    (stand.tmp / "build.sh").write_text('echo "== building"; echo "base differs on box" >&2; exit 1\n')
    with pytest.raises(provision.StepFailed) as e:
        provision.ImageStep()._build_sh(stand.job, "storing", "storing", "tensorfold", "native", "nvidia-sm121",
                                        "store", "operator@192.0.2.10", STORE)
    assert str(e.value) == f"build.sh store operator@192.0.2.10 {STORE} exited 1: base differs on box"


def test_an_ssh_word_holding_a_space_is_refused_before_build_sh_runs(stand):
    stand.job.p.remote.key_path = "/run/a key"
    (stand.tmp / "build.sh").write_text('touch "$(dirname "$0")/ran"\n')
    with pytest.raises(provision.StepFailed, match="holds a space"):
        provision.ImageStep()._build_sh(stand.job, "preparing", "x", "tensorfold", "native", "nvidia-sm121",
                                        "remote", "operator@192.0.2.10")
    assert not (stand.tmp / "ran").exists()


def test_the_gateway_image_carries_build_sh_and_resolves_the_tag_a_start_launches():
    """The LB image holds deploy/images (/deploy/images) and the matrix where image-tag.sh reads it, so the gateway's
    build lands under exactly the tag placement asks for, and its archive under the ref the gateway looks for."""
    from vllm_lb.recipes import PINS_DIR
    env = {"PATH": os.environ["PATH"]}
    r = subprocess.run(["bash", str(PINS_DIR / "build.sh"), "tensorfold", "native", "nvidia-sm121", "tag"],
                       capture_output=True, text=True, timeout=30, env=env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == native_tag()
    r = subprocess.run(["bash", str(PINS_DIR / "build.sh"), "tensorfold", "native", "nvidia-sm121", "ref"],
                       capture_output=True, text=True, timeout=30, env=env)
    assert r.returncode == 0 and native_item().rel == f"tensorfold/native/{r.stdout.strip()}", r


def test_a_held_head_is_overridable_and_anyway_builds_beside_the_holder_saying_so(gateway, monkeypatch):  # noqa: F811
    """INFORM, NEVER REFUSE (operator 2026-12-05): the drop on a held head says it may be overridden; `anyway: true`
    writes it and its job BUILDS beside the holder (the operator's choice), the warning on the job and the answer."""
    g, world = boot(gateway, monkeypatch, **{"node-1": {}, "node-2": {}})
    from vllm_lb.state import VLLM
    next(b for b in g.hub.backends() if b.kind == VLLM and b.box == "node-1").live = True
    status, body = drop(g)
    assert status == 409 and body["error"]["overridable"] is True, body
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair", "anyway": True})
    assert status == 201, body
    assert any("busy with node-1-classic" in w for w in body["warnings"]), body
    job = settle(g)
    assert [c[0] for c in world.calls][:1] == ["remote"], "built beside the holder: the operator said so"
    assert any("busy with node-1-classic" in w for w in job.get("warnings", [])), job


def test_a_wait_start_on_a_held_head_is_queued_and_started_by_the_tick_once_the_holder_unloads(gateway, monkeypatch):  # noqa: F811
    """START WAITS FOR UNLOAD (operator 2026-12-05): `wait: true` on a held head queues the Start (202, on the board's
    `waiting` with what it waits on); nothing is built while the holder runs; once it is gone the gateway's tick starts
    it by itself and the queue is empty. A queued start can be dropped (DELETE /lb/waiting-starts/<id>)."""
    g, world = boot(gateway, monkeypatch, **{"node-1": {}, "node-2": {}})
    from vllm_lb.state import VLLM
    classic = next(b for b in g.hub.backends() if b.kind == VLLM and b.box == "node-1")
    classic.live = True
    status, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair", "wait": True})
    assert status == 202 and any("busy with node-1-classic" in w for w in body["waiting"]["waits_on"]), body
    _, board = g.call("GET", "/lb/board")
    assert [w["id"] for w in board["waiting"]] == [body["waiting"]["id"]]
    g.proxy.servers_api.tick()
    assert world.calls == [] and len(g.proxy.servers_api.waiting()) == 1, "still held: still waiting, nothing built"
    classic.live = False
    g.proxy.servers_api.tick()
    assert g.proxy.servers_api.waiting() == [], "its place is free: started"
    assert "flash-next" in g.fleet()["servers"]
    settle(g)
    assert [c[0] for c in world.calls][:1] == ["remote"]


def test_a_queued_start_is_dropped_by_delete(gateway, monkeypatch):  # noqa: F811
    g, world = boot(gateway, monkeypatch, **{"node-1": {}, "node-2": {}})
    from vllm_lb.state import VLLM
    next(b for b in g.hub.backends() if b.kind == VLLM and b.box == "node-1").live = True
    _, body = g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair", "wait": True})
    status, out = g.call("DELETE", f"/lb/waiting-starts/{body['waiting']['id']}")
    assert status == 200 and g.proxy.servers_api.waiting() == [], out
    assert g.call("DELETE", f"/lb/waiting-starts/{body['waiting']['id']}")[0] == 404
