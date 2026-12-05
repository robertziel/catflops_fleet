"""EVERY COMMAND THE IMAGE STEP RUNS ON A BOX ENDS WITH ITS SSH (provision.py `ImageStep._ssh`, `BOX_WATCH`).

Without a pty a remote command is not signalled when its ssh goes: a `docker load` (the head's, from its store; a box's,
fed by a send) would load on after a cancel, a timeout or a dead gateway let the box go. So the load and the send run
exactly as build.sh runs its box commands: on a connection of their own (`_unshared`: no shared master, so the session's
sshd goes with the ssh) under build.sh's own watch line, which stops the command once that sshd is gone; and on the
gateway's side in a process group ended whole on a cancel or past IMAGE_STEP_TIMEOUT_S.

Run for real over the stand's ssh (tests/test_provision_image.py `Stand`: the box's shell in a session of its own, as on
another machine), its docker a stand-in that runs until it is signalled. Every wait is bounded: a regression fails.
"""
from __future__ import annotations

import os
import re
import signal
import threading
import time
from pathlib import Path

import pytest

from tests.test_box_setup import _install
from tests.test_provision_image import Stand
from vllm_lb import provision, recipes

#: A docker that says it runs, then runs until signalled, saying TERM when it is.
HANGING_DOCKER = """#!/bin/sh
trap 'echo TERM > "$HOME/docker.got"; exit 143' TERM
cat >/dev/null &
echo running > "$HOME/docker.got"
while :; do sleep 0.1; done
"""


@pytest.fixture
def stand(tmp_path):
    return Stand(tmp_path)


def hang(stand, box: str) -> Path:
    _install(stand.home(box) / "bin" / "docker", HANGING_DOCKER)
    return stand.home(box) / "docker.got"


def until(check, what: str, s: float = 20.0) -> None:
    end = time.monotonic() + s
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.05)
    raise AssertionError(f"not within {s:g} s: {what}")


def said(got: Path) -> str:
    try:
        return got.read_text().strip()
    except FileNotFoundError:
        return ""


def ssh_pids(stand, target: str) -> list[int]:
    """The local ssh processes of THIS stand (its ssh script, under its own tmp dir) dialling `target`."""
    mine = f"{stand.tmp}/ssh/ssh".encode()
    out = []
    for e in os.listdir("/proc"):
        if not e.isdigit():
            continue
        try:
            argv = Path(f"/proc/{e}/cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if mine in argv and target.encode() in argv:
            out.append(int(e))
    return out


def box_pids(stand) -> list[int]:
    """Every process still running ON a box of this stand: the stand's ssh gives each box's shell HOME=<its home>, and
    everything the box runs (the watch, the docker) inherits it."""
    homes = f"HOME={stand.tmp}/ssh/homes/".encode()
    out = []
    for e in os.listdir("/proc"):
        if not e.isdigit():
            continue
        try:
            env = Path(f"/proc/{e}/environ").read_bytes().split(b"\0")
            with open(f"/proc/{e}/stat") as f:
                zombie = f.read().rsplit(")", 1)[1].split()[0] == "Z"
        except OSError:
            continue
        if not zombie and any(v.startswith(homes) for v in env):
            out.append(int(e))
    return out


class Run:
    """A step run in a thread, its outcome kept; joined with a bound."""

    def __init__(self, fn):
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, args=(fn,), daemon=True)
        self.thread.start()

    def _run(self, fn):
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 — kept for the test to read
            self.error = exc

    def join(self, s: float = 30.0):
        self.thread.join(s)
        assert not self.thread.is_alive(), f"the step still runs after {s:g} s"
        return self.error


def archive(stand) -> str:
    d = stand.tmp / "store" / "img"
    d.mkdir(parents=True, exist_ok=True)
    (d / "image.tar").write_bytes(b"engine-x:build-1 " + b"x" * (1 << 20))
    return str(d)


def test_the_box_watch_is_build_shs_own_line():
    text = (recipes.PINS_DIR / "build.sh").read_text(encoding="utf-8")
    assert re.search(r"^WATCH='(.*)'$", text, re.M).group(1) == provision.BOX_WATCH, \
        "one watch line: build.sh's, the gateway's word for word"
    assert provision.watched("docker load") == f"exec 3<&0; docker load <&3 3<&- & {provision.BOX_WATCH}"


def test_fetch_checkpoint_watches_its_box_commands_with_the_same_line():
    """push's `held` / `receive` and the gateway's verify end with their ssh: fetch-checkpoint carries the watch line
    word for word (its own copy: the script runs with no gateway beside it)."""
    import ast
    tree = ast.parse((Path(provision.__file__).parents[1] / "cluster" / "fetch-checkpoint").read_text())
    [watch] = [n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
               and any(getattr(t, "id", None) == "WATCH" for t in n.targets)]
    assert ast.literal_eval(watch) == provision.BOX_WATCH


def test_a_box_command_whose_client_is_terminated_stops_on_the_box(stand):
    """What a cancel does to a verify or a copy (Job.cancel → terminate the ssh client): the box's command stops with
    it, because box_argv runs it watched on a connection of its own."""
    import subprocess
    got = hang(stand, "node-1")
    proc = subprocess.Popen(provision.box_argv(stand.job.p.remote, "operator@192.0.2.10", "docker load"),
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    until(lambda: said(got) == "running", "the box's command started")
    proc.terminate()
    proc.wait(10)
    until(lambda: said(got) == "TERM", "the box's command stopped once its client was ended")
    until(lambda: not box_pids(stand), "nothing on the box runs on")


def test_a_load_and_a_send_run_watched_on_connections_of_their_own(stand):
    path = archive(stand)
    provision.ImageStep()._load(stand.job, "node-1", path)
    provision.ImageStep()._send(stand.job, "node-1", "node-2", path, None)
    calls = stand.calls()
    assert sorted(c[-1] for c in calls) == sorted(provision.watched(x) for x in (
        f"docker load -i {path}/image.tar", f"cat {path}/image.tar", "docker load")), calls
    for c in calls:
        assert c[:4] == ["-o", "ControlMaster=no", "-o", "ControlPath=none"], c
        assert not any(w.startswith("Control") and w not in ("ControlMaster=no", "ControlPath=none") for w in c), c
        assert c[4:8] == ["-i", "/run/k", "-o", "UserKnownHostsFile=/run/kh"] or "/run/k" in c, \
            "the gateway's own ssh (its pinned key) still"


def test_a_load_whose_ssh_dies_stops_the_boxs_docker_load(stand):
    got = hang(stand, "node-1")
    run = Run(lambda: provision.ImageStep()._load(stand.job, "node-1", archive(stand)))
    until(lambda: said(got) == "running", "the box's docker load started")
    [pid] = ssh_pids(stand, "operator@192.0.2.10")
    os.kill(pid, signal.SIGKILL)                        # the ssh alone: its process group is left as it is
    until(lambda: said(got) == "TERM", "the box's docker load stopped once its ssh was gone")
    assert isinstance(run.join(), provision.StepFailed)
    until(lambda: not box_pids(stand), "nothing on the box runs on after the step")


def test_a_send_whose_receiving_ssh_dies_stops_the_boxs_docker_load(stand, monkeypatch):
    got = hang(stand, "node-2")
    run = Run(lambda: provision.ImageStep()._send(stand.job, "node-1", "node-2", archive(stand), None))
    until(lambda: said(got) == "running", "the box's docker load started")
    [pid] = ssh_pids(stand, "operator@192.0.2.11")
    os.kill(pid, signal.SIGKILL)
    until(lambda: said(got) == "TERM", "the box's docker load stopped once its ssh was gone")
    assert isinstance(run.join(), provision.StepFailed)
    until(lambda: not box_pids(stand), "nothing on the box runs on after the step")


def test_a_cancelled_load_ends_now_and_the_boxs_docker_load_with_it(stand):
    got = hang(stand, "node-1")
    run = Run(lambda: provision.ImageStep()._load(stand.job, "node-1", archive(stand)))
    until(lambda: said(got) == "running", "the box's docker load started")
    stand.job.cancelled.set()
    err = run.join()
    assert isinstance(err, provision.StepFailed) and str(err) == "cancelled"
    assert not ssh_pids(stand, "operator@192.0.2.10"), "the load's ssh outlived the step"
    until(lambda: said(got) == "TERM", "the box's docker load stopped once its ssh was ended")
    until(lambda: not box_pids(stand), "nothing on the box runs on after the step")


def test_a_cancelled_send_ends_now_and_the_boxs_docker_load_with_it(stand):
    got = hang(stand, "node-2")
    run = Run(lambda: provision.ImageStep()._send(stand.job, "node-1", "node-2", archive(stand), None))
    until(lambda: said(got) == "running", "the box's docker load started")
    stand.job.cancelled.set()
    err = run.join()
    assert isinstance(err, provision.StepFailed) and str(err) == "cancelled"
    assert not ssh_pids(stand, "operator@192.0.2.10") and not ssh_pids(stand, "operator@192.0.2.11"), \
        "a send's ssh outlived the step"
    until(lambda: said(got) == "TERM", "the box's docker load stopped once its ssh was ended")
    until(lambda: not box_pids(stand), "nothing on the box runs on after the step")


@pytest.mark.parametrize("step", ["load", "send"])
def test_a_load_or_send_past_the_step_timeout_fails_naming_it_and_leaves_nothing(stand, monkeypatch, step):
    monkeypatch.setattr(provision, "IMAGE_STEP_TIMEOUT_S", 0.5)
    box = "node-1" if step == "load" else "node-2"
    got = hang(stand, box)
    path = archive(stand)
    fn = (lambda: provision.ImageStep()._load(stand.job, "node-1", path)) if step == "load" else \
        (lambda: provision.ImageStep()._send(stand.job, "node-1", "node-2", path, None))
    err = Run(fn).join()
    assert isinstance(err, provision.StepFailed) and "ran past" in str(err), err
    assert not ssh_pids(stand, "operator@192.0.2.10") and not ssh_pids(stand, "operator@192.0.2.11")
    # the timeout may come before the box's docker even started: whichever, nothing on the box outlives the step
    until(lambda: not box_pids(stand), "nothing on the box runs on after the step")
    assert said(got) in ("", "TERM"), said(got)


def test_a_send_that_raises_mid_stream_leaves_nothing_running(stand):
    """An error inside the send (here: saying its GiB) ends both ssh links and so everything on the boxes — the step
    raises, nothing of it runs on."""
    got = hang(stand, "node-2")
    lines = stand.lines

    def say(name, said_, done=None, total=None, unit=None, force=False):
        lines.append((name, said_))
        if said_text(got) == "running" and name == "sending":
            raise RuntimeError("the board went away")
    stand.job.say = say
    err = Run(lambda: provision.ImageStep()._send(stand.job, "node-1", "node-2", archive(stand), None)).join()
    assert isinstance(err, RuntimeError), err
    assert not ssh_pids(stand, "operator@192.0.2.10") and not ssh_pids(stand, "operator@192.0.2.11")
    until(lambda: not box_pids(stand), "nothing on the box runs on after the step")


def said_text(got: Path) -> str:
    until(lambda: said(got) != "", "the box's docker started", s=20)
    return said(got)
