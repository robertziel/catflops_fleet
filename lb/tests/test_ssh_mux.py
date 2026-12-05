"""ONE LOGIN PER BOX, NOT ONE PER CALL (vllm_lb/cluster_exec.py `ssh_options`, `prepare_control_dir`).

Incident 2026-12-05: a box's systemd-logind ran out of D-Bus queue under ssh session churn — every fresh ssh login is a
logind session and a systemd scope — until container scopes timed out and even `reboot` was refused. Every periodic
call the gateway makes to a box therefore rides ONE multiplexed connection per (user, host, port, identity):

* the words: `ControlMaster=auto`, a `ControlPath` that names the identity as well as `%C` (user, host, port — `%C` does
  NOT hash the key, and a second key must never ride a first key's master), `ControlPersist`, and `ServerAlive*` so a
  dead box ends its master instead of wedging every call behind it;
* the directory: private (0700, ours), short enough for a unix socket path, and proven at BOOT by binding a socket in
  it. ssh itself falls back to a fresh login per call when it cannot bind its control socket — silently, on stderr —
  so the gateway refuses to start (78, naming the directory) rather than run unmultiplexed.

What a REAL ssh does with these words (one master for N calls, a stale socket replaced, concurrent first calls, stdin
and long streams over the mux) is proven against a real sshd by lb/tests/ssh_mux_proof/run.sh — not here: this image
has no sshd.
"""
from __future__ import annotations

import inspect
import logging
import os
import socket
import stat

import pytest

from vllm_lb import cluster_exec
from vllm_lb.cluster_exec import (CONTROL_DIR, CONTROL_PERSIST_S, ControlDirError, control_path,
                                  prepare_control_dir, ssh_argv, ssh_options)


@pytest.fixture
def short(tmp_path):
    """A directory short enough for a socket path (pytest's tmp_path is not: ~70 bytes before a name)."""
    import shutil
    import tempfile
    d = tempfile.mkdtemp(prefix="m", dir="/tmp")
    yield __import__("pathlib").Path(d)
    shutil.rmtree(d)


def _opts(words: list[str]) -> dict[str, str]:
    return dict(words[i + 1].split("=", 1) for i, w in enumerate(words) if w == "-o")


def test_every_call_to_a_box_names_one_shared_master_per_identity(tmp_path):
    """N calls to the same box with the same key name the SAME control socket (one master, one login); another key
    names another socket, so a call never rides a master that logged in with a different identity."""
    a = [_opts(ssh_argv("ssh", "/keys/a", "/kh", str(tmp_path), "u@h", f"echo {n}")) for n in range(5)]
    assert {o["ControlPath"] for o in a} == {control_path(str(tmp_path), "/keys/a")}
    assert all(o["ControlMaster"] == "auto" and o["ControlPersist"] == str(CONTROL_PERSIST_S) for o in a)
    b = _opts(ssh_argv("ssh", "/keys/b", "/kh", str(tmp_path), "u@h", "true"))
    assert b["ControlPath"] != a[0]["ControlPath"]
    assert control_path(str(tmp_path), "/keys/a").endswith("-%C"), "user, host and port still split the masters"


def test_a_dead_box_is_noticed_so_its_master_never_wedges_the_calls_behind_it(tmp_path):
    o = _opts(ssh_options("ssh", "/k", "/kh", str(tmp_path)))
    assert int(o["ServerAliveInterval"]) * int(o["ServerAliveCountMax"]) <= 15
    assert int(o["ConnectTimeout"]) <= 10


def test_the_control_socket_path_fits_a_unix_socket_with_sshs_temporary_suffix():
    """sun_path is 108 bytes on Linux, 104 on the BSDs; ssh binds `<path>.<16 random chars>` then renames it."""
    longest = control_path(CONTROL_DIR, "/k").replace("%C", "f" * 40) + "." + "x" * 16
    assert len(longest.encode()) < 104, longest


def test_every_ssh_client_of_the_gateway_uses_the_one_control_dir():
    """No `/tmp` literal per class: each one's default is THE constant `prepare_control_dir` checked at boot."""
    from vllm_lb.box_setup import BoxSetup
    from vllm_lb.inventory import Remote
    from vllm_lb.node_remote import GatewayApplier, RemoteHost
    for cls in (cluster_exec.SshExecutor, Remote, BoxSetup, RemoteHost, GatewayApplier):
        assert inspect.signature(cls).parameters["control_dir"].default == CONTROL_DIR, cls


def test_the_control_dir_is_created_private_and_proven_bindable(short):
    d = short / "mux"
    prepare_control_dir(str(d))
    st = d.lstat()
    assert stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o700 and st.st_uid == os.geteuid()
    assert list(d.iterdir()) == [], "the bind probe leaves nothing behind"
    prepare_control_dir(str(d))                       # a restart finds its own directory: fine


def test_a_control_dir_others_can_enter_is_refused_naming_it(tmp_path):
    """Whoever can open a control socket holds the box account: a directory group or others can enter is refused,
    never quietly chmodded (it may be shared with something that wants it so)."""
    d = tmp_path / "mux"
    d.mkdir(mode=0o755)
    os.chmod(d, 0o755)
    with pytest.raises(ControlDirError, match=str(d)):
        prepare_control_dir(str(d))


def test_a_control_dir_that_is_a_symlink_is_refused(short):
    (short / "real").mkdir(mode=0o700)
    (short / "mux").symlink_to(short / "real")
    with pytest.raises(ControlDirError, match="symlink"):
        prepare_control_dir(str(short / "mux"))


def test_a_control_dir_that_cannot_be_made_is_refused_naming_it(tmp_path):
    (tmp_path / "file").write_text("")
    with pytest.raises(ControlDirError, match=str(tmp_path / "file" / "mux")):
        prepare_control_dir(str(tmp_path / "file" / "mux"))


def test_a_control_dir_too_long_for_a_socket_path_is_refused(tmp_path):
    d = tmp_path / ("d" * 90)
    with pytest.raises(ControlDirError, match="too long"):
        prepare_control_dir(str(d))


def test_a_control_dir_where_no_socket_binds_is_refused(short, monkeypatch):
    """The case ssh hides: it cannot bind its socket and logs in afresh on every call. The probe is a real bind."""
    def refuse(self, *_a):
        raise OSError(95, "Operation not supported")
    monkeypatch.setattr(socket.socket, "bind", refuse)
    with pytest.raises(ControlDirError, match="Operation not supported"):
        prepare_control_dir(str(short / "mux"))


def test_the_gateway_refuses_to_boot_on_an_unusable_control_dir(tmp_path, monkeypatch, caplog):
    """Checked before anything else at boot — 78 (EX_CONFIG) and one line naming the directory, never a gateway that
    logs in to every box afresh on every call."""
    from vllm_lb import __main__ as entry
    bad = str(tmp_path / "file" / "mux")
    (tmp_path / "file").write_text("")
    monkeypatch.setattr(cluster_exec, "CONTROL_DIR", bad)
    with caplog.at_level(logging.ERROR):
        assert entry.main() == 78
    assert bad in caplog.text


# ── SharedLinks: the one place every shared ssh call goes through ─────────────────────────────────────────────────

class FakeSsh:
    """What SharedLinks asks of ssh, scripted: `-O check` answers whether a master runs (and its pid), `-O stop` ends
    it, a warm-up `true` makes one. Records every argv; `slow` holds a warm-up so racing threads overlap it."""

    def __init__(self, *, master: int | None = None, slow: float = 0.0):
        import threading
        self.master, self.slow, self.calls, self.lock = master, slow, [], threading.Lock()

    def __call__(self, argv, **_kw):
        import subprocess
        import time
        with self.lock:
            self.calls.append(argv)
        if "-O" in argv:
            verb = argv[argv.index("-O") + 1]
            if verb == "check":
                return subprocess.CompletedProcess(argv, 0 if self.master else 255, b"",
                                                   f"Master running (pid={self.master})\r\n".encode() if self.master
                                                   else b"Control socket connect(x): No such file or directory\r\n")
            if verb == "stop":
                self.master = None
                return subprocess.CompletedProcess(argv, 0, b"", b"Stop listening request sent.\r\n")
        time.sleep(self.slow)
        with self.lock:
            self.master = self.master or 4242
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    def verbs(self) -> list[str]:
        return [a[a.index("-O") + 1] if "-O" in a else a[-1] for a in self.calls]


def _links(fake, *, age=0.0, now=None):
    from vllm_lb.cluster_exec import SharedLinks
    clock = now or [1000.0]
    return SharedLinks(runner=fake, age_of=lambda pid: age, clock=lambda: clock[0]), clock


ARGV = ssh_argv("ssh", "/keys/a", "/kh", "/c", "u@box-a", "status")


def test_concurrent_first_calls_make_one_master_not_one_login_each():
    """OpenSSH runs every loser of a first-call race UNSHARED (a fresh login each: 10 racing calls = 10 logins,
    lb/tests/ssh_mux_proof). The first call to a link makes the master under that link's lock; the rest wait for it."""
    import threading
    fake = FakeSsh(slow=0.3)
    links, _ = _links(fake)
    threads = [threading.Thread(target=links.prepare, args=(ARGV,)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert fake.verbs().count("true") == 1, fake.verbs()


def test_a_link_is_looked_at_once_per_check_period_not_per_call():
    fake = FakeSsh(master=7)
    links, clock = _links(fake)
    for _ in range(5):
        links.prepare(ARGV)
    assert fake.verbs() == ["check"]
    clock[0] += cluster_exec.LINK_CHECK_S
    links.prepare(ARGV)
    assert fake.verbs() == ["check", "check"]


def test_a_master_past_its_age_is_retired_gracefully_and_a_fresh_one_made():
    """ControlPersist restarts at every call, so a polled master would live forever: a replaced key, a group the box
    added the account to (box setup's docker group), an sshd config change would never take effect. Past
    MASTER_MAX_AGE_S it is told `-O stop` (no NEW session on it; one still running finishes) and a new one is made."""
    fake = FakeSsh(master=7)
    links, _ = _links(fake, age=cluster_exec.MASTER_MAX_AGE_S + 1)
    links.prepare(ARGV)
    assert fake.verbs() == ["check", "stop", "true"]
    stop = next(a for a in fake.calls if "stop" in a)
    assert stop[stop.index("--") + 1] == "u@box-a" and any(w.startswith("ControlPath=") for w in stop)


def test_a_young_master_is_left_alone():
    fake = FakeSsh(master=7)
    links, _ = _links(fake, age=5.0)
    links.prepare(ARGV)
    assert fake.verbs() == ["check"]


def test_a_call_that_ran_unshared_is_said_and_counted_naming_the_box(caplog):
    """No silent fallback: ssh going unshared (a full master — sshd's MaxSessions — a lost race, a socket that would
    not bind) is a fresh login, so it is a warning naming the box and a count in /lb/status (`ssh_links`)."""
    import subprocess
    links, _ = _links(FakeSsh(master=7))
    err = (b"mux_client_request_session: session request failed: Session open refused by peer\r\n"
           b"ControlSocket /tmp/fleet-ssh/cm-x already exists, disabling multiplexing\r\n")
    with caplog.at_level(logging.WARNING, logger="vllm_lb"):
        links.note(ARGV, subprocess.CompletedProcess(ARGV, 0, b"", err))
    assert "u@box-a" in caplog.text and "unshared" in caplog.text
    view = links.view()["u@box-a"]
    assert view["unshared"] == 1 and "Session open refused by peer" in view["last_unshared"]


def test_a_shared_call_is_not_counted():
    import subprocess
    links, _ = _links(FakeSsh(master=7))
    links.note(ARGV, subprocess.CompletedProcess(ARGV, 0, b"ok", b""))
    assert links.view().get("u@box-a", {}).get("unshared", 0) == 0


def test_run_prepares_the_link_then_runs_the_call_and_notes_it():
    fake = FakeSsh()
    links, _ = _links(fake)
    proc = links.run(ARGV, capture_output=True)
    assert proc.returncode == 0 and fake.verbs() == ["check", "true", "status"]


def test_every_shared_call_site_goes_through_the_one_registry():
    """The gateway's ssh calls that share a master (tp-rank verbs, the reach check, box setup, store questions, node
    passes, checkpoint verify/copy) run through cluster_exec.LINKS — no bare subprocess call on a shared argv."""
    import re
    from pathlib import Path
    root = Path(cluster_exec.__file__).parent
    for name in ("cluster_exec.py", "box_setup.py", "inventory.py", "node_remote.py"):
        src = (root / name).read_text()
        assert not re.search(r"subprocess\.(run|Popen)\(", src.split("class SharedLinks")[-1]
                             if name == "cluster_exec.py" else src), name


def test_status_carries_the_links_view():
    from pathlib import Path
    assert '"ssh_links": cluster_exec.LINKS.view()' in (Path(cluster_exec.__file__).parent / "proxy.py").read_text()


def test_the_gateway_container_reaps_the_masters_it_leaves():
    """A ControlPersist master daemonises: when it ends it is reparented to PID 1, the gateway's python, which never
    waits on it — 2 zombies per ended master (review 2026-12-05). `init: true` puts a reaper at PID 1."""
    import yaml
    from pathlib import Path
    compose = yaml.safe_load((Path(cluster_exec.__file__).parents[1] / "docker-compose.yml").read_text())
    assert compose["services"]["vllm-lb"].get("init") is True


def test_a_probe_left_by_a_killed_boot_does_not_fail_the_next_one(short):
    """A SIGKILL between the probe's bind and its unlink leaves `probe-<pid>`; in a container the pid is the same next
    boot and /tmp survives a restart — the old file must not read as "a socket cannot bind there"."""
    d = short / "mux"
    d.mkdir(mode=0o700)
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(d / f"probe-{os.getpid()}"))
    stale.close()                                      # the file stays, nobody listens: what a SIGKILL leaves
    prepare_control_dir(str(d))
    assert list(d.iterdir()) == []


def test_a_real_call_ssh_ran_unshared_reaches_the_log_and_the_status(short, caplog):
    """In-suite guard for the silent fallback: a fake ssh that answers as OpenSSH does when it gives up sharing (rc 0,
    the words on stderr) — the store question still answers, and the box shows in LINKS.view() and the log."""
    from vllm_lb.inventory import Remote
    fake = short / "ssh"
    fake.write_text("#!/bin/sh\nfor a in \"$@\"; do [ \"$a\" = -O ] && exit 255; done\n"
                    "echo 'ControlSocket /tmp/fleet-ssh/cm-x already exists, disabling multiplexing' >&2\n"
                    "echo hi\n")
    fake.chmod(0o755)
    target = f"u@unshared-{short.name}"
    with caplog.at_level(logging.WARNING, logger="vllm_lb"):
        said = Remote(key_path="/k", known_hosts="/kh", ssh_bin=str(fake), control_dir=str(short))._ask(
            "box-x", target, "echo hi", 1)
    assert said == ["hi"]
    assert cluster_exec.LINKS.view()[target]["unshared"] >= 1
    assert target in caplog.text and "unshared" in caplog.text
