"""THE SHARED-CONNECTION PROOF (run.sh): the gateway's ssh words against a real sshd, counting logins.

Each "Accepted publickey" line sshd logs is one login: one PAM session, so one systemd-logind session and one scope
on a real box — the unit that ran a box's logind out of D-Bus queue on 2026-12-05. A channel over a master logs none.
Prints one line per check with its figures; exits 1 on the first that fails.
"""
from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/app")
from vllm_lb import cluster_exec  # noqa: E402
from vllm_lb.cluster_exec import CONTROL_DIR, LINKS, SharedLinks, control_path, prepare_control_dir, ssh_argv  # noqa

from vllm_lb.provision import _unshared  # noqa: E402

LOG, KEYS, KH = "/tmp/sshd.log", "/tmp/keys", "/tmp/known_hosts"
BOX_A, BOX_B = "box@127.0.0.1", "box@localhost"        # two "boxes": %C differs by host name


def sh(*argv, **kw):
    return subprocess.run(argv, check=True, capture_output=True, **kw)


def logins() -> int:
    with open(LOG) as f:
        return sum("Accepted publickey" in line for line in f)


def fail(what: str) -> None:
    print(f"FAIL  {what}")
    with open(LOG) as f:
        print("".join(f.readlines()[-15:]))
    sys.exit(1)


def check(ok: bool, what: str) -> None:
    if not ok:
        fail(what)
    print(f"ok    {what}")


def call(target: str, command: str, key: str = "a", *, unshared=False, control_dir=CONTROL_DIR, stdin=None,
         timeout=30) -> subprocess.CompletedProcess:
    argv = ssh_argv("ssh", f"{KEYS}/{key}", KH, control_dir, target, command)
    if unshared:
        argv = _unshared(argv[:argv.index("--")]) + argv[argv.index("--"):]
    return subprocess.run(argv, input=stdin, capture_output=True, timeout=timeout,
                          stdin=None if stdin is not None else subprocess.DEVNULL)


def masters() -> list[int]:
    out = subprocess.run(["pgrep", "-f", r"^ssh: .*\[mux\]"], capture_output=True, text=True).stdout
    return [int(p) for p in out.split()]


def setup() -> None:
    sh("ssh-keygen", "-A")
    os.makedirs(KEYS, mode=0o700)
    auth = []
    for k, forced in (("a", ""), ("b", ""), ("c", 'command="echo FROM-C" '), ("d", 'command="echo FROM-D" ')):
        sh("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", f"{KEYS}/{k}")
        auth.append(forced + open(f"{KEYS}/{k}.pub").read().strip())
    os.makedirs("/home/box/.ssh", mode=0o700, exist_ok=True)
    with open("/home/box/.ssh/authorized_keys", "w") as f:
        f.write("\n".join(auth) + "\n")
    sh("chown", "-R", "box:box", "/home/box/.ssh")
    host = open("/etc/ssh/ssh_host_ed25519_key.pub").read().split()[:2]
    with open(KH, "w") as f:
        f.write(f"127.0.0.1 {' '.join(host)}\nlocalhost {' '.join(host)}\n")
    open(LOG, "w").close()
    subprocess.Popen(["/usr/sbin/sshd", "-E", LOG, "-o", "LogLevel=VERBOSE", "-o", "ListenAddress=127.0.0.1",
                      "-o", "MaxStartups=100"])        # MaxSessions: sshd's default (10), as on a box
    for _ in range(50):
        if subprocess.run(["sh", "-c", "exec 3<>/dev/tcp/127.0.0.1/22"], executable="/bin/bash",
                          capture_output=True).returncode == 0:
            break
        time.sleep(0.1)
    prepare_control_dir(CONTROL_DIR)


def main() -> None:
    setup()
    n = 20

    # BEFORE: what each call cost with no shared connection — one login each.
    before = logins()
    for _ in range(n):
        assert call(BOX_A, "true", unshared=True).returncode == 0
    unshared = logins() - before
    check(unshared == n, f"unshared: {n} calls -> {unshared} logins")

    # AFTER: N sequential calls to one box with one key -> one master, one login.
    before = logins()
    rcs = [call(BOX_A, "true").returncode for _ in range(n)]
    check(rcs == [0] * n and logins() - before == 1 and len(masters()) == 1,
          f"shared: {n} calls -> {logins() - before} login(s), {len(masters())} master")

    # Concurrent FIRST calls racing to create the master, BARE ssh: every call succeeds, but OpenSSH runs each loser
    # unshared — the race costs a login per racer. (Through LINKS, below, it costs one.)
    sh("ssh", "-O", "exit", "-o", f"ControlPath={control_path(CONTROL_DIR, KEYS + '/a')}", BOX_A)
    time.sleep(0.5)
    before = logins()
    with ThreadPoolExecutor(10) as pool:
        rcs = list(pool.map(lambda _: call(BOX_A, "true").returncode, range(10)))
    raced = logins() - before
    check(rcs == [0] * 10, f"bare ssh: 10 concurrent first calls all succeed ({raced} logins for the race)")
    before = logins()
    with ThreadPoolExecutor(8) as pool:
        rcs = list(pool.map(lambda _: call(BOX_A, "true").returncode, range(8)))
    check(rcs == [0] * 8 and logins() - before == 0, f"8 concurrent calls on the live master -> "
                                                     f"{logins() - before} logins")

    # A DEAD master (SIGKILL: its socket file stays, nobody listens): the next call replaces it, never wedges.
    for pid in masters():
        os.kill(pid, signal.SIGKILL)
    time.sleep(0.3)
    stale = [p for p in os.listdir(CONTROL_DIR) if p.startswith("cm-")]
    before = logins()
    t = time.monotonic()
    rc = call(BOX_A, "true").returncode
    check(bool(stale) and rc == 0 and logins() - before == 1,
          f"stale socket {stale} replaced: rc {rc}, {logins() - before} login, {time.monotonic() - t:.2f} s")

    # BINARY STDIN over the master (the tp-rank script, a manifest): every byte arrives.
    blob = os.urandom(8 << 20)
    before = logins()
    proc = call(BOX_A, "sha256sum", stdin=blob)
    check(proc.returncode == 0 and proc.stdout.split()[0].decode() == hashlib.sha256(blob).hexdigest()
          and logins() - before == 0, "8 MiB binary stdin over the master: sha256 matches, 0 logins")

    # A LONG STREAM over the master (a log tail, a checkpoint push's progress): lines arrive as written.
    argv = ssh_argv("ssh", f"{KEYS}/a", KH, CONTROL_DIR, BOX_A, "for i in 1 2 3 4; do echo $i; sleep 1; done")
    before = logins()
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    stamps = [time.monotonic() for _ in iter(p.stdout.readline, b"")]
    p.wait()
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    check(p.returncode == 0 and len(stamps) == 4 and all(g > 0.7 for g in gaps) and logins() - before == 0,
          f"streamed 4 lines over the master, gaps {[round(g, 2) for g in gaps]} s, 0 logins")

    # A DEAD LINK (the box stops answering: its sshd session frozen): noticed by ServerAlive, the call fails in
    # bounded time, and the next call after the box answers again builds a new master.
    # The master's per-connection processes ("sshd: box…" or, OpenSSH ≥ 9.8, "sshd-session: box…"); the listener
    # keeps answering, as a box whose link to this one connection died would for a new one.
    frozen = [int(x) for x in subprocess.run(["pgrep", "-f", r"^sshd(-session)?: box"], capture_output=True,
                                             text=True).stdout.split()]
    check(bool(frozen), f"the master's sshd session processes found: {frozen}")
    for pid in frozen:
        os.kill(pid, signal.SIGSTOP)
    t = time.monotonic()
    try:
        rc = call(BOX_A, "true", timeout=60).returncode
    except subprocess.TimeoutExpired:
        rc = None
    took = time.monotonic() - t
    for pid in frozen:
        os.kill(pid, signal.SIGCONT)
        os.kill(pid, signal.SIGKILL)
    # ServerAlive (5 s x 2) ends the dead master; the waiting call then dials afresh (rc 0) or fails — either way
    # within the bound, never parked behind a master that will not answer.
    check(rc is not None and took < 25, f"frozen link: the call came back (rc {rc}) after {took:.1f} s, never hung")
    before = logins()
    check(call(BOX_A, "true").returncode == 0 and logins() - before <= 1 and len(masters()) == 1,
          f"after it: one live master again ({logins() - before} login)")

    # PER IDENTITY: another key to the same box is its own master, so it never runs as the first key. With the old
    # path (`cm-%C`, no key in it) a forced-command key's call rides another key's master and runs ITS command.
    old = [*ssh_argv("ssh", f"{KEYS}/c", KH, CONTROL_DIR, BOX_A, "x")]
    old[old.index(next(w for w in old if w.startswith("ControlPath=")))] = f"ControlPath={CONTROL_DIR}/old-%C"
    subprocess.run(old, capture_output=True, stdin=subprocess.DEVNULL)
    old_d = [w.replace(f"{KEYS}/c", f"{KEYS}/d") for w in old]
    rode = subprocess.run(old_d, capture_output=True, stdin=subprocess.DEVNULL).stdout.decode().strip()
    check(rode == "FROM-C", f"old path cm-%C: key d's call ran key c's forced command ({rode!r}) — the hazard")
    c = call(BOX_A, "x", "c").stdout.decode().strip()
    d = call(BOX_A, "x", "d").stdout.decode().strip()
    check((c, d) == ("FROM-C", "FROM-D"), f"identity in the path: key c -> {c!r}, key d -> {d!r}")

    # A TWO-BOX MINUTE, compressed: the loop's calls at 1 Hz per box for 60 ticks (status + a log line each).
    for pid in masters():
        os.kill(pid, signal.SIGKILL)
    time.sleep(0.3)
    before = logins()
    for _ in range(60):
        for box in (BOX_A, BOX_B):
            assert call(box, "true").returncode == 0
            assert call(box, "echo log").returncode == 0
    shared = logins() - before
    check(shared == 2, f"two boxes, 240 calls (2/s/box for 60 ticks): {shared} logins (unshared: 240)")
    links_checks()
    zombies = count_zombies()
    check(zombies == 0, f"with a reaper at PID 1 (docker --init, compose init: true): {zombies} zombies after "
                        f"every master above ended")
    print(f"RESULT unshared {n}/{n} calls = {unshared} logins; shared {n} calls = 1 login; "
          f"two-box minute 240 calls = {shared} logins")


def count_zombies() -> int:
    return sum(st.startswith("Z") for st in subprocess.run(["ps", "-eo", "stat="], capture_output=True,
                                                           text=True).stdout.split())


def without_a_reaper() -> None:
    """run.sh's contrast run, python as PID 1 (no --init): three masters made and ended leave zombies behind."""
    setup()
    for _ in range(3):
        assert call(BOX_A, "true").returncode == 0
        sh("ssh", "-O", "exit", "-o", f"ControlPath={control_path(CONTROL_DIR, KEYS + '/a')}", BOX_A)
    time.sleep(1)
    zombies = count_zombies()
    check(zombies > 0, f"WITHOUT a reaper at PID 1: 3 masters ended -> {zombies} zombies (why init: true)")


def links_checks() -> None:
    """THE GATEWAY'S REGISTRY (cluster_exec.LINKS) on the same sshd: the race made one login, an overflow said, an
    old master retired without cutting a call still running on it."""
    for pid in masters():
        os.kill(pid, signal.SIGKILL)
    time.sleep(0.3)
    links = SharedLinks()
    argv = lambda cmd: ssh_argv("ssh", f"{KEYS}/a", KH, CONTROL_DIR, BOX_A, cmd)  # noqa: E731
    before = logins()
    with ThreadPoolExecutor(10) as pool:
        rcs = list(pool.map(lambda _: links.run(argv("true"), capture_output=True, stdin=subprocess.DEVNULL,
                                                timeout=30).returncode, range(10)))
    check(rcs == [0] * 10 and logins() - before == 1 and links.view() == {},
          f"LINKS: 10 concurrent first calls -> {logins() - before} login, nothing unshared")

    # A FULL MASTER (sshd's default MaxSessions=10, 14 calls at once): ssh runs the overflow unshared — LINKS says it.
    before = logins()
    with ThreadPoolExecutor(14) as pool:
        rcs = list(pool.map(lambda _: links.run(argv("sleep 2"), capture_output=True, stdin=subprocess.DEVNULL,
                                                timeout=30).returncode, range(14)))
    seen = links.view().get(BOX_A, {})
    check(rcs == [0] * 14 and seen.get("unshared", 0) == logins() - before > 0
          and "Session open refused by peer" in seen.get("last_unshared", ""),
          f"LINKS: 14 calls on a MaxSessions=10 master -> {logins() - before} unshared logins, counted "
          f"{seen.get('unshared')} and said: {seen.get('last_unshared', '')[:70]!r}")

    # AN OLD MASTER RETIRED: past MASTER_MAX_AGE_S the next call stops it (`-O stop`: no new session) and makes a
    # fresh one; a stream already running on the old one finishes, and then the old master is gone.
    old = masters()
    stream = subprocess.Popen(argv("for i in 1 2 3 4; do echo $i; sleep 1; done"), stdout=subprocess.PIPE,
                              stdin=subprocess.DEVNULL)
    time.sleep(1.5)
    cluster_exec.MASTER_MAX_AGE_S, cluster_exec.LINK_CHECK_S = 1.0, 0.0
    before = logins()
    rc = links.run(argv("true"), capture_output=True, stdin=subprocess.DEVNULL, timeout=30).returncode
    rotated = logins() - before
    lines = stream.stdout.read().split()
    stream.wait()
    time.sleep(0.5)
    cluster_exec.MASTER_MAX_AGE_S, cluster_exec.LINK_CHECK_S = 600.0, 10.0
    check(rc == 0 and rotated == 1 and stream.returncode == 0 and lines == [b"1", b"2", b"3", b"4"]
          and not set(old) & set(masters()) and len(masters()) == 1,
          f"LINKS: master {old} past its age retired: 1 fresh login, the running stream finished "
          f"({len(lines)}/4 lines, rc {stream.returncode}), now master {masters()}")


if __name__ == "__main__":
    without_a_reaper() if sys.argv[1:] == ["no-init"] else main()
