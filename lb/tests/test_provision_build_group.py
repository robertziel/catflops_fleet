"""AN IMAGE BUILD ENDS WHOLE (provision.py `ImageStep._build_sh`): build.sh runs in a process group of its own, and a
cancel (Stop, bin, take-back), the 4 h timeout or bash's own end ends every process of it — the `tar | ssh <head>
docker build` pipeline included — before the call returns; the job's head stays held (`preparing`) until then.

Run for real with a build.sh stand-in of build.sh's `remote` shape: a pipeline whose far end runs as long as the build.
"""
from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace

import pytest

from vllm_lb import provision
from vllm_lb.cluster_exec import ssh_options

PIPELINE = "tar -C / -c --files-from /dev/null | (echo $BASHPID > {marker}; exec sleep 60)\n"


def alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def job_for(tmp_path):
    said = []
    return SimpleNamespace(cancelled=threading.Event(), proc=None, say=lambda *a, **k: said.append(a),
                           p=SimpleNamespace(remote=SimpleNamespace(options=lambda: ["ssh", "-o", "x"]),
                                             api=SimpleNamespace(pins_dir=str(tmp_path))))


def start(tmp_path, step, job):
    marker = tmp_path / "still-building"
    (tmp_path / "build.sh").write_text(PIPELINE.format(marker=marker))
    out = {}

    def run():
        try:
            step._build_sh(job, "preparing", "preparing h", "e", "b", "a", "remote", "h")
        except provision.StepFailed as exc:
            out["err"] = str(exc)
    t = threading.Thread(target=run)
    t.start()
    for _ in range(100):
        if marker.exists() and marker.read_text().strip() and job.proc is not None:
            break
        time.sleep(0.05)
    return t, int(marker.read_text()), out


def test_a_cancel_ends_the_whole_build_pipeline_not_only_bash(tmp_path):
    """The reviewer's repro (round 25): Provisioner.cancel's own two lines, then the pipeline's far end must be gone
    by the time the step returns."""
    job = job_for(tmp_path)
    t, pid, out = start(tmp_path, provision.ImageStep(), job)
    job.cancelled.set()
    job.proc.terminate()
    t.join(30)
    assert not t.is_alive()
    assert out == {"err": "cancelled"}, out
    assert not alive(pid), "the build kept running after the cancel"


def test_a_cancel_alone_ends_it_too(tmp_path):
    """The cancel flag without the terminate (a cancel landing between Popen and job.proc): the step's own watch."""
    job = job_for(tmp_path)
    t, pid, out = start(tmp_path, provision.ImageStep(), job)
    job.cancelled.set()
    t.join(30)
    assert out == {"err": "cancelled"} and not alive(pid), out


def test_the_timeout_fires_and_ends_the_whole_build(tmp_path, monkeypatch):
    """Past IMAGE_STEP_TIMEOUT_S the build is ended — every process of it — and the step fails saying so."""
    now = [0.0]
    step = provision.ImageStep()
    step.clock = lambda: now[0]
    job = job_for(tmp_path)
    t, pid, out = start(tmp_path, step, job)
    assert alive(pid)
    now[0] = provision.IMAGE_STEP_TIMEOUT_S + 1
    t.join(30)
    assert out == {"err": "build.sh remote ran past 4 h"}, out
    assert not alive(pid), "the build ran on past its timeout"


def test_a_build_that_ends_leaves_nothing_of_its_group(tmp_path):
    """bash done but a member of its pipeline left behind (backgrounded): ended before the step returns."""
    marker = tmp_path / "left"
    (tmp_path / "build.sh").write_text(f"(echo $BASHPID > {marker}.tmp; mv {marker}.tmp {marker}; exec sleep 60) &\n"
                                       f"while [ ! -s {marker} ]; do sleep 0.01; done\nexit 0\n")
    job = job_for(tmp_path)
    provision.ImageStep()._build_sh(job, "preparing", "preparing h", "e", "b", "a", "remote", "h")
    assert not alive(int(marker.read_text()))


def test_the_head_stays_held_until_the_jobs_thread_has_ended(tmp_path):
    """Provisioner.cancel releases `preparing` only when no thread of the job runs; the thread's own end (`release`,
    after the build's group is gone) lets it go."""
    preparing = {"flash-next"}
    api = SimpleNamespace(run=SimpleNamespace(preparing=preparing))
    p = provision.Provisioner.__new__(provision.Provisioner)
    p.api, p.jobs = api, {}
    gate = threading.Event()
    job = provision.Job(p, "flash-next", {"state": provision.RUNNING})
    job.thread = threading.Thread(target=lambda: (gate.wait(10), p.release("flash-next")))
    p.jobs["flash-next"] = job
    job.thread.start()
    p.cancel("flash-next")
    assert preparing == {"flash-next"}, "released while the job's build may still run"
    gate.set()
    job.thread.join(10)
    assert preparing == set()


def test_a_stop_holds_the_head_until_the_jobs_thread_has_ended_too(tmp_path):
    """Provisioner.stop marks the job `stopped` at once but, as a cancel, lets its boxes go only once no thread of the
    job runs: a Stop mid-build frees the head when the build's group is gone (`release`), never before."""
    preparing = {"flash-next"}
    api = SimpleNamespace(run=SimpleNamespace(preparing=preparing, lock=threading.Lock()),
                          _state_dir=lambda name: str(tmp_path))
    p = provision.Provisioner.__new__(provision.Provisioner)
    p.api, p.jobs = api, {}
    p.changed = lambda: None
    state = {"state": provision.RUNNING}
    provision.write_json(p.path("flash-next"), state)
    gate = threading.Event()
    job = provision.Job(p, "flash-next", dict(state))
    job.thread = threading.Thread(target=lambda: (gate.wait(10), p.release("flash-next")))
    p.jobs["flash-next"] = job
    job.thread.start()
    p.stop("flash-next")
    assert p.read("flash-next")["state"] == provision.STOPPED
    assert preparing == {"flash-next"}, "released while the job's build may still run"
    gate.set()
    job.thread.join(10)
    assert preparing == set()


def test_a_builds_ssh_is_a_connection_of_its_own():
    """Over a shared master the box's session shell keeps its parent, and build.sh's watcher there would never see
    the build's ssh go: the build's ssh words carry no Control* option of the gateway's but ControlMaster=no."""
    words = provision._unshared(ssh_options("ssh", "/k", "/kh", "/cm"))
    opts = [words[i + 1] for i, w in enumerate(words) if w == "-o"]
    assert [o for o in opts if o.startswith("Control")] == ["ControlMaster=no", "ControlPath=none"], opts
    assert words[0] == "ssh" and "-i" in words and "BatchMode=yes" in opts


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(provision, "GROUP_GRACE_S", 2.0)


def _ended_within(pgid: int, s: float, **kw) -> None:
    """_end_group(pgid) in a thread, joined with a hard bound: a regression that never returns fails, never hangs."""
    t = threading.Thread(target=provision._end_group, args=(pgid,), kwargs=kw, daemon=True)
    t.start()
    t.join(s)
    assert not t.is_alive(), f"_end_group({pgid}) still running after {s:g} s"


def test_a_member_that_ignores_sigterm_is_sigkilled_past_the_grace():
    """The SIGKILL step: a build step that traps SIGTERM (a docker CLI mid-pull, a shell ignoring it) is killed once the
    grace is over, and the call returns then."""
    import subprocess
    proc = subprocess.Popen(["sh", "-c", 'trap "" TERM; echo ready; exec sleep 60'], start_new_session=True,
                            stdout=subprocess.PIPE)
    try:
        assert proc.stdout.readline() == b"ready\n"
        _ended_within(proc.pid, 15, grace_s=0.3)
        assert proc.wait(5) == -9, "ended by SIGKILL, the SIGTERM ignored"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_a_group_left_with_only_a_zombie_is_ended_at_once():
    """The zombie filter: the gateway's PID 1 reaps no orphans, so an ended build's member can stay a zombie in the
    group. killpg still finds the group; `_group_alive` must not, and `_end_group` returns without waiting out the
    grace and the SIGKILL wait."""
    import subprocess
    proc = subprocess.Popen(["true"], start_new_session=True)      # not waited for: it stays a zombie of this process
    try:
        until_zombie = time.monotonic() + 10
        while time.monotonic() < until_zombie:
            with open(f"/proc/{proc.pid}/stat") as f:
                if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                    break
            time.sleep(0.02)
        else:
            raise AssertionError("the child never exited")
        os.killpg(proc.pid, 0)                                      # the group is still there to signal
        assert not provision._group_alive(proc.pid)
        started = time.monotonic()
        _ended_within(proc.pid, 5, grace_s=30)
        assert time.monotonic() - started < 3, "waited on a zombie"
    finally:
        proc.wait()


def test_a_group_that_survives_sigkill_fails_naming_its_pids_within_the_bound(monkeypatch):
    """The SIGKILL wait is bounded: a group still alive KILL_WAIT_S after SIGKILL (a process in uninterruptible sleep,
    a signal that never lands — here, signals made to land nowhere) is a StepFailed naming its pids, never a wait of
    an hour that hangs the job (and a regression in the liveness check, the suite)."""
    import subprocess
    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        monkeypatch.setattr(os, "killpg", lambda pgid, sig: None)
        monkeypatch.setattr(provision, "KILL_WAIT_S", 0.3)
        failed = []

        def end():
            try:
                provision._end_group(proc.pid, grace_s=0.1)
            except provision.StepFailed as exc:
                failed.append(str(exc))
        t = threading.Thread(target=end, daemon=True)
        t.start()
        t.join(10)
        assert not t.is_alive(), "_end_group still waiting after 10 s"
        assert failed and str(proc.pid) in failed[0] and "SIGKILL" in failed[0], failed
    finally:
        monkeypatch.undo()
        proc.kill()
        proc.wait()
