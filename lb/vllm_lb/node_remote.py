"""A ONE-BOX RECIPE SERVER, APPLIED BY THE GATEWAY OVER ITS BOX'S SSH — the gateway as the second caller of the node
applier's one pass (node_applier.pass_on).

A declared local node (control `local`, a launch block in the fleet file) is applied by its HOST: a systemd applier
there reads the intent the gateway writes and runs deploy/standalone/up.sh with the host's own server file
(node_applier.py). A RECIPE SERVER dropped on one box from the board has no host install and no server file: the
operator added the box as one fleet entry with its `ssh` (box_setup.py), and the gateway sets up what runs on it. So
the gateway applies it itself, with the SAME pass, over that ssh:

  the intent      the same file in the server's node dir (node_control.py), released by the same cluster loop
                  (cluster.plan_local), read with the same reading
  the launch      validated and rendered by the same code (`fleet.node_env`: `validate_launch`, the catalog's limits,
                  the card's fit) into the same node.env
  the server file what a host states by hand, DERIVED from the fleet (`fleet.recipe_node_wiring`): the compose project
                  and container (catflops-node-<server>), the address (the box's api_address on the server's `port`,
                  inside the box's `node_ports`), the checkpoint mount (the box's `storage.models`, as that box sees it)
                  and the fleet's four labels (box_setup.labels) — so reconcile-by-label stops and removes the node
                  once its server leaves the fleet file
  the command     the same deploy/standalone/up.sh node | node-stop, run ON THE BOX: `RemoteHost.up` sends the node's
                  files of deploy/standalone (up.sh, .env.example, node*.yml, vllm-mfu/ — `BUNDLE`) with the two env
                  files as one tar inside the script on ssh's stdin, unpacked into ~/.catflops/nodes/<server>/ (kept
                  there: a running node bind-mounts vllm-mfu/ from it) and run from there. Nothing is installed on the
                  box and nothing of the box's own is run by path; the box needs docker with compose, bash, tar and
                  base64 (box setup's docker step)
  the report      the same report.json in the same node dir — its heartbeat this gateway's `GatewayApplier` thread, so
                  the panel and the cluster loop read a recipe node exactly as a declared one

No fallback: a box with no ssh is refused at load (fleet.py), and a box box setup has not passed over its fleet `ssh`
(unreachable, a changed identity, no docker) refuses the start naming the box (proxy.py) and every pass's commands
(`Unreachable`, said in the report) — a recipe server is never handed to a host applier, and a host applier refuses one
(node_applier.cluster_of).

The node's files are in the gateway's image: lb/Dockerfile copies the checkout's deploy/standalone (the named build
context `standalone`, as `pins` is deploy/images) to /deploy/standalone, which is `STANDALONE_DIR` (lb/../deploy/standalone
from /app/vllm_lb, as recipes.PINS_DIR is lb/../deploy/images). In the image, never a runtime mount: a mount exists only
where compose runs, and the image the suite is tested in has none. A missing one refuses the apply naming it.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import re
import shlex
import subprocess
import tarfile
import threading
import time
from pathlib import Path
from typing import Callable

from vllm_lb import node_control as nc
from vllm_lb.cluster_exec import CONTROL_DIR, LINKS, ERROR_MAX_CHARS, remote_command, ssh_argv
from vllm_lb.node_applier import DOCKER_TIMEOUT_S, Unreachable, pass_on, safe_line

log = logging.getLogger("vllm_lb.node_remote")

STANDALONE_DIR = Path(__file__).resolve().parents[2] / "deploy" / "standalone"
#: What of deploy/standalone a node needs on its box (up.sh reads .env.example for the node section's required names;
#: node-gpu/-mfu/-engine are chosen by node.env's values, node-labels.yml by the labels; node-mfu.on.yml mounts
#: vllm-mfu/'s modules). Globs, so a new engine's override travels without a change here — each naming FILES (`*` only
#: beside a suffix), never a directory's whole contents: deploy/standalone/.dockerignore lets in exactly these, and a
#: `dir/*` there would admit every subdirectory under it.
BUNDLE = ("up.sh", ".env.example", "node.yml", "node-labels.yml", "node-gpu.*.yml", "node-mfu.*.yml",
          "node-engine.*.yml", "vllm-mfu/*.py")
#: A server-file line the gateway may send: a node key (or the models dir) and a value compose can neither interpolate
#: nor split — node_applier.SAFE_LINE's alphabet, and a leading `~/` for a box dir under its ssh user's home — never
#: starting with `-` (an address or a dir is never one; a value a command could read as an option is refused).
WIRING_LINE = re.compile(r"EDGE_(?:NODE_[A-Z0-9_]+|MODELS_DIR)=(?:~/)?[A-Za-z0-9._:/@+][A-Za-z0-9._:/@+-]*")

#: The script sent on ssh's stdin: ONE compound command, so bash reads all of it — the tar included — before it runs
#: anything (a command reading stdin cannot eat the rest of the script). $1 the server, $2 node | node-stop. The files
#: are staged in `.stage-<server>` beside the node dirs and swapped in: a leading dot is outside every server name
#: (fleet.py `_NAME`), so no server's staging folder is another server's node dir (`<server>.new` was: server `foo`'s
#: pass deleted server `foo.new`'s).
SCRIPT = """{{
set -euo pipefail
dir="$HOME/.catflops/nodes/$1"
stage="$HOME/.catflops/nodes/.stage-$1"
rm -rf "$stage"
mkdir -p "$stage"
base64 -d <<'CATFLOPS_BUNDLE_END' | tar -xzf - -C "$stage"
{payload}
CATFLOPS_BUNDLE_END
rm -rf "$dir"
mv "$stage" "$dir"
bash "$dir/deploy/standalone/up.sh" --env "$dir/server.env" --node-env "$dir/node.env" "$2" </dev/null
}}
"""


def bundle(wiring: list[str], node_env: list[str], standalone: Path = STANDALONE_DIR) -> bytes:
    """The node's files (`BUNDLE`, under deploy/standalone/) and its two env files (server.env: `wiring`; node.env:
    `node_env`), as one gzipped tar. ValueError naming a missing file or an unsafe line."""
    unsafe = [ln for ln in wiring if not WIRING_LINE.fullmatch(ln)] + [ln for ln in node_env if not safe_line(ln)]
    if unsafe:
        raise ValueError(f"a line the node's env files cannot carry safely: {unsafe[0]!r}")
    files: list[Path] = []
    for pattern in BUNDLE:
        found = sorted(standalone.glob(pattern))
        if not found:
            raise ValueError(f"{standalone}/{pattern}: missing — the gateway sends the node's files its image carries "
                             f"(lb/Dockerfile: --build-context standalone=<checkout>/deploy/standalone)")
        files.extend(f for f in found if f.is_file())
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        def add(arcname: str, data: bytes, mode: int) -> None:
            info = tarfile.TarInfo(arcname)
            info.size, info.mode, info.mtime = len(data), mode, 0
            tar.addfile(info, io.BytesIO(data))
        for f in files:
            add(f"deploy/standalone/{f.relative_to(standalone).as_posix()}", f.read_bytes(),
                0o755 if f.name == "up.sh" else 0o644)
        add("server.env", "".join(f"{ln}\n" for ln in wiring).encode(), 0o600)
        add("node.env", "".join(f"{ln}\n" for ln in node_env).encode(), 0o600)
    return out.getvalue()


class RemoteHost:
    """THE BOX OF A RECIPE NODE, over the gateway's ssh (cluster_exec.ssh_argv: its key, its pinned host keys, one
    shared connection per box) — node_applier.LocalHost's two verbs: `docker` and `up`. ssh's own failure (exit 255:
    no route, refused, a host key that changed) raises Unreachable naming the box, never read as a docker answer."""

    def __init__(self, box: str, ssh: str, server: str, wiring: list[str], *, key_path: str, known_hosts: str,
                 ssh_bin: str = "ssh", control_dir: str = CONTROL_DIR, standalone: Path = STANDALONE_DIR) -> None:
        self.name, self.ssh, self.server, self.wiring = box, ssh, server, wiring
        self.key_path, self.known_hosts, self.ssh_bin, self.control_dir = key_path, known_hosts, ssh_bin, control_dir
        self.standalone = standalone

    def _run(self, command: str, *, stdin: bytes | None, timeout: float) -> subprocess.CompletedProcess:
        argv = ssh_argv(self.ssh_bin, self.key_path, self.known_hosts, self.control_dir, self.ssh, command)
        try:
            r = LINKS.run(argv, input=stdin if stdin is not None else b"", capture_output=True, timeout=timeout)
        except OSError as exc:
            raise Unreachable(f"box {self.name} cannot be reached over ssh {self.ssh}: {exc}"[:ERROR_MAX_CHARS]) from None
        out, err = r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")
        if r.returncode == 255:
            last = err.strip().splitlines()
            raise Unreachable(f"box {self.name} cannot be reached over ssh {self.ssh}: "
                              f"{last[-1] if last else 'ssh exit 255'}"[:ERROR_MAX_CHARS])
        return subprocess.CompletedProcess(argv, r.returncode, out, err)

    def docker(self, *args: str, merged: bool = False) -> subprocess.CompletedProcess:
        command = shlex.join(["docker", *args]) + (" 2>&1" if merged else "")
        return self._run(command, stdin=None, timeout=DOCKER_TIMEOUT_S)

    def up(self, node_env: Path, target: str) -> subprocess.CompletedProcess:
        lines = [ln for ln in node_env.read_text().splitlines() if ln]
        try:
            payload = base64.encodebytes(bundle(self.wiring, lines, self.standalone)).decode().rstrip("\n")
        except (OSError, ValueError) as exc:
            return subprocess.CompletedProcess([], 1, "", f"node_remote: {exc}")
        return self._run(remote_command({}, [self.server, target]), stdin=SCRIPT.format(payload=payload).encode(),
                         timeout=nc.UP_TIMEOUT_S)


class Refused:
    """A box this gateway may not command now (box setup has not passed over its fleet `ssh`): every call raises
    Unreachable with why, so the pass refuses the intent and reports the box in those words."""

    def __init__(self, box: str, why: str) -> None:
        self.name, self.why = box, why

    def docker(self, *args, **kw):
        raise Unreachable(self.why)

    def up(self, *args, **kw):
        raise Unreachable(self.why)


class GatewayApplier:
    """THE GATEWAY'S APPLIER THREAD for its one-box recipe servers: every `period_s` it looks at each one in the run and
    runs node_applier.pass_on for it — at once when its intent is new, else once every node_control.APPLIER_PERIOD_S
    (the heartbeat, as the host applier's timer) — each pass on a worker of its own, so one box pulling an image
    holds up no other server. `state_path(name)`: the server's switch path (its node dir beside it), or KeyError while
    it is not in the run. `identity(box, ssh)`: box setup's (fleet id, box id), or why not (box_setup.BoxSetup);
    None = no box setup runs, so nothing is applied and every pass says so."""

    def __init__(self, fleet, state_path: Callable[[str], str], identity, *, key_path: str, known_hosts: str,
                 ssh_bin: str = "ssh", control_dir: str = CONTROL_DIR, standalone: Path = STANDALONE_DIR,
                 period_s: float = 2.0, clock: Callable[[], float] = time.time) -> None:
        self._fleet, self.state_path, self.identity = fleet, state_path, identity
        self.key_path, self.known_hosts, self.ssh_bin, self.control_dir = key_path, known_hosts, ssh_bin, control_dir
        self.standalone, self.period_s, self.clock = standalone, period_s, clock
        self._lock = threading.Lock()
        self._busy: dict[str, threading.Thread] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def follow(self, cfg) -> None:
        """A live fleet swap (proxy.fleet_followers): the next tick applies the new fleet's recipe servers."""
        with self._lock:
            self._fleet = cfg.fleet

    def servers(self) -> list[str]:
        with self._lock:
            fleet = self._fleet
        return [s.name for s in fleet.servers.values() if s.recipe is not None and s.control == "local"] \
            if fleet is not None else []

    def host(self, fleet, name: str):
        """The host server `name`'s pass runs its commands on: its box over ssh, with its derived server file — or
        `Refused`, naming the box, while box setup has not passed over that box's fleet `ssh`."""
        from vllm_lb import fleet as fleet_mod
        box = fleet.servers[name].boxes[0]
        if self.identity is None:
            return Refused(box.name, f"box {box.name}: this gateway runs no box setup, so it starts nothing on a box")
        ids = self.identity(box.name, box.ssh)
        if isinstance(ids, str):
            return Refused(box.name, ids)
        return RemoteHost(box.name, box.ssh, name, fleet_mod.recipe_node_wiring(fleet, name, *ids),
                          key_path=self.key_path, known_hosts=self.known_hosts, ssh_bin=self.ssh_bin,
                          control_dir=self.control_dir, standalone=self.standalone)

    def pass_one(self, name: str, now: float | None = None) -> dict:
        """ONE PASS for recipe server `name` (node_applier.pass_on, on its box); the report it wrote."""
        from vllm_lb import fleet as fleet_mod
        with self._lock:
            fleet = self._fleet
        state_dir = Path(nc.node_dir(self.state_path(name)))
        state_dir.mkdir(parents=True, exist_ok=True)
        server = fleet.servers[name]
        host_port = server.url.split("://", 1)[1].rstrip("/")

        def render(launch: dict) -> list[str]:
            lines = fleet_mod.node_env(fleet, name, launch)
            unsafe = [ln for ln in lines if not safe_line(ln)]
            if unsafe:
                raise ValueError(f"node-env rendered a line node.env cannot carry safely: {unsafe[0]!r}")
            return lines

        try:
            host = self.host(fleet, name)
        except ValueError as exc:
            host = Refused(server.boxes[0].name, str(exc))
        return pass_on(host, render, name=f"{fleet_mod.NODE_PREFIX}{name}", publish=host_port, state_dir=state_dir,
                       now=self.clock() if now is None else now)

    def due(self, name: str, now: float) -> bool:
        """Is a pass due for `name`: its intent not yet applied, or its heartbeat APPLIER_PERIOD_S old?"""
        directory = nc.node_dir(self.state_path(name))
        report = nc.read_report(directory, now)
        try:
            intent = nc.IntentStore(os.path.join(directory, nc.INTENT)).read()
        except ValueError:
            return True                                    # an unreadable intent is reported by the pass
        if intent is not None and not nc.same_intent(intent, report["applied"]):
            return True
        age = report["heartbeat_age_s"]
        return age is None or age >= nc.APPLIER_PERIOD_S

    def tick(self, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        for name in self.servers():
            with self._lock:
                worker = self._busy.get(name)
            if worker is not None and worker.is_alive():
                continue
            try:
                if not self.due(name, now):
                    continue
            except KeyError:
                continue                                   # not in the run (yet): nothing of it to apply
            worker = threading.Thread(target=self._work, args=(name,), name=f"node-remote-{name}", daemon=True)
            with self._lock:
                self._busy[name] = worker
            worker.start()

    def _work(self, name: str) -> None:
        try:
            self.pass_one(name)
        except Exception:                                  # a pass never takes the thread down; said in the log
            log.exception("[node-remote] %s: the pass failed", name)

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.wait(self.period_s):
                try:
                    self.tick()
                except Exception:
                    log.exception("[node-remote] tick failed")
        self._thread = threading.Thread(target=loop, name="node-remote", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
