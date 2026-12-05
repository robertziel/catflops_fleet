"""ONE ssh LOGIN PER (KEY, BOX), NOT ONE PER CALL — the panel's shared connections.

WHY: every fresh ssh login is a PAM session, so a systemd-logind session and a systemd scope on the box. On 2026-12-05
login churn from the gateway host filled a box's logind D-Bus queue: new container scopes timed out, ssh logins hung
after auth, and `reboot` itself was refused. A channel over an existing master is no new login (sshd opens the PAM
session once per connection), so every ssh this panel runs carries `ControlMaster=auto` + `ControlPersist` + a
`ControlPath` in a private directory (`app.PowerApp.ssh_argv` adds `mux_options`).

PER KEY, NOT ONLY PER BOX: each panel key's forced command on the box IS its action (poweroff, one clock cap, the dry
run's sudo question). ssh's `%C` hashes local host, user, host and port — not the key — and a call that finds a master
rides it whatever `-i` it was given. So the socket names the key too (`control_path`): a clock call can never ride the
poweroff key's connection and run its forced command.

WHY A COPY OF THE GATEWAY'S (lb/vllm_lb/cluster_exec.py `control_path`, `prepare_control_dir`) and not an import: the
panel is its own image built from power/ alone (its Dockerfile's context), stdlib only, and must run with no gateway
checkout beside it. The two are ~40 lines and pinned by the same tests on each side (tests/test_ssh_mux.py here and in
lb/tests); sharing a package across the two build contexts would cost both images a build-context dependency for that.

THE DIRECTORY is proven at start (`prepare_control_dir`): ssh that cannot bind its control socket quietly logs in afresh
on every call, warning only on stderr — the churn this exists to stop — so the panel refuses to start instead, naming
the directory. It lives in the container's own tmpfs /tmp (power/docker-compose.yml `tmpfs: [/tmp]`), never a bind
mount. A dead master is ssh's own: `auto` unlinks a socket nobody answers on and becomes the master.

A CALL ssh RAN UNSHARED anyway (a full master — sshd's MaxSessions —, a lost first-call race, a socket that would not
bind) is said, naming the box (`unshared_lines`, __main__.run_ssh): never a fresh login nobody sees.

NO AGE BOUND HERE (the gateway retires a master past cluster_exec.MASTER_MAX_AGE_S): the panel never polls a box over
ssh — its calls are a click or a reboot's clock — so ControlPersist's idle timer ends every master within
CONTROL_PERSIST_S of its last call. A caller that polls must bring the gateway's SharedLinks with it.

THE MASTERS ARE DAEMONS: an ended one is reparented to PID 1, so the container runs a reaper there
(power/docker-compose.yml `init: true`) — without one, two zombies per ended master.
"""
from __future__ import annotations

import hashlib
import os
import socket
import stat

#: Where the panel's control sockets live: its container's tmpfs /tmp. A behaviour constant, not a deployment's value —
#: nothing outside the container reads it. Short: see SOCKET_PATH_MAX.
CONTROL_DIR = "/tmp/fleet-power-ssh"
#: How long a master outlives its last call: longer than any period the panel polls a box at (the clock reconcile), so
#: a polled box keeps one connection; a box nobody asks about holds none for long. Follows the panel's own cadence.
CONTROL_PERSIST_S = 120
#: sun_path: 108 bytes on Linux, 104 on the BSDs; ssh first binds `<path>.<16 random characters>` and renames it.
SOCKET_PATH_MAX = 104
_SSH_TEMP_SUFFIX = 17
_PERCENT_C_LEN = 40                                     # %C is a SHA-1 in hex


#: What ssh writes on stderr when a call did NOT ride the master but logged in afresh (OpenSSH mux.c / ssh.c).
UNSHARED_MARKERS = ("disabling multiplexing", "cannot bind to path", "too long for Unix domain socket",
                    "Failed to connect to new control master")


def unshared_lines(stderr: str) -> list[str]:
    """The lines of a call's stderr that say ssh ran it unshared — a fresh login on the box."""
    return [line.strip() for line in (stderr or "").splitlines() if any(m in line for m in UNSHARED_MARKERS)]


class ControlDirError(RuntimeError):
    """The control directory cannot carry a shared connection: the panel does not start."""


def control_path(control_dir: str, key_path: str) -> str:
    """The control socket of one (key, user, host, port): the key's short hash in front of ssh's `%C`."""
    identity = hashlib.sha256(key_path.encode()).hexdigest()[:8]
    return f"{control_dir}/cm-{identity}-%C"


def mux_options(control_dir: str, key_path: str) -> list[str]:
    """The ssh words that share one connection per (key, box)."""
    return ["-o", "ControlMaster=auto", "-o", f"ControlPath={control_path(control_dir, key_path)}",
            "-o", f"ControlPersist={CONTROL_PERSIST_S}"]


def prepare_control_dir(path: str) -> None:
    """Make and prove the control directory, or raise ControlDirError naming it: short enough for a socket path, 0700
    and this user's (whoever opens a control socket holds the box account — a directory others can enter is refused,
    never chmodded), not a symlink, and a unix socket really binds in it. No fallback directory."""
    longest = len(control_path(path, "").replace("%C", "x" * _PERCENT_C_LEN).encode()) + _SSH_TEMP_SUFFIX
    if longest >= SOCKET_PATH_MAX:
        raise ControlDirError(f"ssh control dir {path} is too long: its control sockets would be {longest} bytes, "
                              f"a unix socket path holds fewer than {SOCKET_PATH_MAX}")
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    except OSError as exc:
        raise ControlDirError(f"ssh control dir {path} cannot be made: {exc}") from None
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise ControlDirError(f"ssh control dir {path} is a symlink: it must be this container's own directory")
    if not stat.S_ISDIR(st.st_mode):
        raise ControlDirError(f"ssh control dir {path} is not a directory")
    if st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) & 0o077:
        raise ControlDirError(f"ssh control dir {path} is not private (owner uid {st.st_uid}, mode "
                              f"{stat.S_IMODE(st.st_mode):o}): it must be 0700 and this user's (uid {os.geteuid()})")
    probe = os.path.join(path, f"probe-{os.getpid()}")
    if os.path.lexists(probe):                  # left by a boot killed between bind and unlink: same pid, same /tmp
        os.unlink(probe)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(probe)
    except OSError as exc:
        raise ControlDirError(f"ssh control dir {path}: a unix socket cannot bind there ({exc}), so ssh would log in "
                              f"afresh on every call") from None
    finally:
        sock.close()
        if os.path.lexists(probe):
            os.unlink(probe)
