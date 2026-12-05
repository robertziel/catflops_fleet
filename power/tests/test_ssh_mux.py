"""ONE LOGIN PER (KEY, BOX), NOT ONE PER CALL (fleet_power/ssh_link.py; the gateway's twin is lb/vllm_lb/cluster_exec.py).

Every fresh ssh login is a logind session and a systemd scope on the box; on 2026-12-05 login churn filled a box's
logind D-Bus queue until even `reboot` was refused. The panel's calls ride one master per identity — and per identity
is load-bearing HERE: each panel key's forced command IS its action, and `%C` (user, host, port) does not hash the key,
so a clock key's call riding a poweroff key's master would run poweroff. The control path names the key.
"""
from __future__ import annotations

import os
import shutil
import stat
import tempfile
from pathlib import Path

import pytest

from fleet_power import ssh_link
from fleet_power.app import ACTION_SPECS
from fleet_power.ssh_link import CONTROL_PERSIST_S, ControlDirError, control_path, prepare_control_dir
from tests.fakes import FakeRunner, make_app


def _opts(argv: list[str]) -> dict[str, str]:
    return dict(argv[i + 1].split("=", 1) for i, w in enumerate(argv) if w == "-o")


@pytest.fixture
def short():
    """A directory short enough for a socket path (pytest's tmp_path is not)."""
    d = tempfile.mkdtemp(prefix="m", dir="/tmp")
    yield Path(d)
    shutil.rmtree(d)


def test_calls_with_one_key_to_one_box_share_one_master(tmp_path):
    app = make_app(tmp_path, runner=FakeRunner())
    box = app.boxes["box-b"]
    paths = {_opts(app.ssh_argv(box))["ControlPath"] for _ in range(5)}
    assert paths == {control_path(ssh_link.CONTROL_DIR, "/keys/fleet-power")}
    o = _opts(app.ssh_argv(box))
    assert o["ControlMaster"] == "auto" and o["ControlPersist"] == str(CONTROL_PERSIST_S)


def test_every_key_has_its_own_master_so_no_action_rides_another_actions_forced_command(tmp_path):
    app = make_app(tmp_path, runner=FakeRunner())
    box = app.boxes["box-b"]
    by_key = {}
    for action in ACTION_SPECS:
        argv = app.ssh_argv(box, action)
        key = argv[argv.index("-i") + 1]
        by_key.setdefault(key, set()).add(_opts(argv)["ControlPath"])
    assert all(len(p) == 1 for p in by_key.values()), by_key
    assert len({next(iter(p)) for p in by_key.values()}) == len(by_key), "two keys share a control socket"


def test_a_dead_box_ends_its_master(tmp_path):
    o = _opts(make_app(tmp_path).ssh_argv(make_app(tmp_path).boxes["box-b"]))
    assert int(o["ServerAliveInterval"]) * int(o["ServerAliveCountMax"]) <= 15


def test_the_control_socket_path_fits_with_sshs_temporary_suffix():
    longest = control_path(ssh_link.CONTROL_DIR, "/k").replace("%C", "f" * 40) + "." + "x" * 16
    assert len(longest.encode()) < 104, longest


def test_the_control_dir_is_created_private_and_proven_bindable(short):
    d = short / "mux"
    prepare_control_dir(str(d))
    st = d.lstat()
    assert stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o700 and st.st_uid == os.geteuid()
    assert list(d.iterdir()) == []
    prepare_control_dir(str(d))


def test_a_control_dir_others_can_enter_is_refused_naming_it(short):
    d = short / "mux"
    d.mkdir()
    os.chmod(d, 0o755)
    with pytest.raises(ControlDirError, match=str(d)):
        prepare_control_dir(str(d))


def test_a_control_dir_that_cannot_be_made_is_refused_naming_it(short):
    (short / "file").write_text("")
    with pytest.raises(ControlDirError, match=str(short / "file" / "mux")):
        prepare_control_dir(str(short / "file" / "mux"))


def test_a_control_dir_too_long_for_a_socket_path_is_refused(tmp_path):
    with pytest.raises(ControlDirError, match="too long"):
        prepare_control_dir(str(tmp_path / ("d" * 90)))


def test_the_panel_refuses_to_start_on_an_unusable_control_dir(short, monkeypatch, capsys):
    from fleet_power import __main__ as entry
    (short / "file").write_text("")
    bad = str(short / "file" / "mux")
    monkeypatch.setattr(ssh_link, "CONTROL_DIR", bad)
    with pytest.raises(SystemExit) as exited:
        entry.main()
    assert exited.value.code == 78, "EX_CONFIG, as the gateway refuses an unusable control dir"
    said = capsys.readouterr()
    assert bad in said.out + said.err and "fleet-power refused" in said.out + said.err


def test_a_call_ssh_ran_unshared_is_said_naming_the_box(short, capsys):
    """No silent fallback: ssh going unshared (a full master, a lost race, a socket that would not bind) is a fresh
    login on the box — the panel prints it, naming the box, instead of letting it pass on stderr."""
    from fleet_power.__main__ import run_ssh
    fake = short / "ssh"
    fake.write_text("#!/bin/sh\necho 'ControlSocket /tmp/x already exists, disabling multiplexing' >&2\necho done\n")
    fake.chmod(0o755)
    rc, out, _err = run_ssh([str(fake), "-o", "BatchMode=yes", "--", "fleet-power@192.0.2.2", "poweroff"], 5)
    assert rc == 0 and out.strip() == "done"
    said = capsys.readouterr().out
    assert "fleet-power@192.0.2.2" in said and "unshared" in said and "disabling multiplexing" in said
    assert said.startswith("fleet-power: "), said


def test_a_shared_call_says_nothing(short, capsys):
    from fleet_power.__main__ import run_ssh
    fake = short / "ssh"
    fake.write_text("#!/bin/sh\necho done\n")
    fake.chmod(0o755)
    run_ssh([str(fake), "--", "fleet-power@192.0.2.2", "poweroff"], 5)
    assert "unshared" not in capsys.readouterr().out


def test_the_panel_container_reaps_the_masters_it_leaves():
    """A ControlPersist master daemonises; an ended one is reparented to PID 1 (the panel's python), which never waits
    on it — two zombies per ended master. `init: true` puts a reaper at PID 1."""
    import re
    compose = (Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text()
    power = compose.split("\n  power:\n", 1)[1].split("\n  frpc:\n", 1)[0]
    assert re.search(r"^    init: true$", power, re.M), power


def test_a_probe_left_by_a_killed_start_does_not_fail_the_next_one(short):
    import socket
    d = short / "mux"
    d.mkdir(mode=0o700)
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(d / f"probe-{os.getpid()}"))
    stale.close()
    prepare_control_dir(str(d))
    assert list(d.iterdir()) == []
