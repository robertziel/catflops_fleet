"""THE HOST'S HALF of a one-host node the LB requests (fleet control `local`): one PASS of the node applier.

Run on the node's host — never in the LB — by `systemd --user`, one unit set PER CLUSTER
(vllm-node-applier-<cluster>.{service,path,timer}, rendered from deploy/standalone/vllm-node-applier.*.in by
deploy/standalone/install-node-applier.sh --cluster <cluster> --recipes-root <dir>) with the host's python and this checkout's lb/ on
PYTHONPATH:

    python3 -m vllm_lb.node_applier --repo <checkout> [--env <server file>] [--cluster <name>] [--node-dir]

`--cluster`: the fleet cluster this pass applies (required when the fleet names several local nodes); its node dir is
the LB's own rule (`state_dir_of`). `--node-dir` prints that dir and exits — the installer renders its units from it.

A ONE-BOX RECIPE SERVER (`recipe` + `target` in the fleet file) does not use this applier: the gateway applies it
itself, over the box's ssh, with this module's same pass (`pass_on`, on node_remote.RemoteHost instead of
`LocalHost`) — so a recipe server is refused here (`cluster_of`), never applied twice.

The .path unit runs a pass when the LB writes an intent; the .timer runs one every node_control.APPLIER_PERIOD_S, which
is the heartbeat (and picks up an intent written while a pass ran). A pass:

  1. reads the intent (vllm_lb/node_control.py `parse_intent`, the LB's own reading) — nothing to do unless it is one
     this applier has not applied (`same_intent`: its (id, at));
  2. renders the node's env with the FLEET's validator and renderer — `fleet.node_env(fleet, <its control-local
     cluster>, intent.launch)`, i.e. `validate_launch`: the launch block's own rules, the catalog's limits and whatever
     else the fleet checks (the card's fit) — the same code the LB ran before it wrote. A refusal is reported in its
     words and nothing runs;
  3. refuses a RELAUNCH — the node container is running — while the node has requests in flight, unless the intent
     says `force` (operator, 2026-10-11: a restart cut five requests). In flight is the node's OWN count, off its
     /metrics at EDGE_NODE_PUBLISH (vllm:num_requests_running + waiting, read by the LB's own parser); a node that does
     not answer serves nothing;
  4. writes node.env (atomic) — every line `EDGE_NODE_<KEY>=<value>` with the value in [A-Za-z0-9._:/@+-] alone, so
     nothing in it can be interpolated by compose or break a line, whatever the fleet's renderer produced; EMPTY only
     for an optional key left to vLLM's own default (fleet.OPTIONAL_NODE_ENV: the prefill chunk) — and runs
     deploy/standalone/up.sh --env <server file> --node-env <its node.env> node (state up; compose reads node.env as a SECOND --env-file, later
     wins, so a hand-run `up.sh node` converges on it) or node-stop (state down), and keeps its exit code and stderr.

Every pass then reads the node container's docker state and log tail, and writes the report (node_control.report_doc)
whole. The pass itself fails (exit 1, journal) only when it cannot read its own inputs — no server file, no fleet.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from vllm_lb import node_control as nc

#: A line node.env may carry: a node key, and a value compose can neither interpolate (`$`) nor split.
SAFE_LINE = re.compile(r"EDGE_NODE_[A-Z0-9_]+=[A-Za-z0-9._:/@+-]+")
DOCKER_TIMEOUT_S = 30


def safe_line(line: str) -> bool:
    """A SAFE_LINE, or an OPTIONAL key's empty line (fleet.OPTIONAL_NODE_ENV): left to vLLM's own default, and empty
    so a server file's own value cannot stand in for it. A required key is never empty — compose's `:?` refuses it."""
    from vllm_lb.fleet import OPTIONAL_NODE_ENV
    return bool(SAFE_LINE.fullmatch(line)) or (line.endswith("=") and line[:-1] in OPTIONAL_NODE_ENV)


def read_server_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines, read the way up.sh reads them — never sourced, nothing in it executed."""
    out = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"not KEY=VALUE in {path}: {line}")
        key, _, value = line.partition("=")
        out[key] = value
    return out


#: THE FLEET FILE ON THE HOST, from the checkout's root: its own directory since 2026-12-03, mounted into the gateway, which
#: writes it (fleet_store.py; lb/docker-compose.yml says why a directory). `LEGACY_FLEET`: where it lived before.
FLEET = Path("lb", "fleet", "fleet.yml")
LEGACY_FLEET = Path("lb", "fleet.yml")
MOVE = "mkdir -p lb/fleet && mv lb/fleet.yml lb/fleet/fleet.yml"


def fleet_file(repo: Path) -> Path:
    """The fleet file of the checkout at `repo` — or ValueError naming the move when it is still at its pre-2026-12-03 place
    (never read from there: the gateway writes lb/fleet/fleet.yml, so the old file would be a second, stale copy)."""
    new, old = repo / FLEET, repo / LEGACY_FLEET
    if old.exists():
        raise ValueError(f"{old}: the fleet file moved to {new} (since 2026-12-03 the gateway writes it, and needs its directory "
                         f"mounted) — run in {repo}: {MOVE}" if not new.exists() else
                         f"{old} and {new} both exist: the fleet file is {new} since 2026-12-03 — remove {old}")
    return new


def cluster_of(repo: Path, server: dict[str, str], name: str | None, catalog: dict | None = None):
    """(the fleet, the name of the cluster THIS applier applies): a node the LB requests from a launch block (control
    `local`) — `name` (`--cluster`) when the fleet offers several, the one when it offers one (a unique answer, not a
    guess). ValueError naming the choices for no name among several, or a name that is not such a cluster."""
    from vllm_lb import fleet as fleet_mod
    from vllm_lb.catalog import ModelCatalog, document
    # The catalog the fleet validates against — the library ASSEMBLED FOR THIS FLEET (its checkpoints, its targets),
    # its folders the node's own mount (EDGE_MODELS_DIR) — as the LB on this server reads it
    # (deploy/standalone/lb.override.yml: MODELS_SEARCH_DIRS=${EDGE_MODELS_DIR}).
    path = fleet_file(repo)
    deployment = fleet_mod.catalog_deployment_of(path)
    doc = document(deployment) if catalog is None else catalog
    fleet = fleet_mod.load_fleet(path,
                                 catalog=ModelCatalog.from_dict(doc, roots=[server["EDGE_MODELS_DIR"]],
                                                                targets=deployment.targets))
    ours = [c.name for c in fleet.servers.values() if c.launch is not None and fleet_mod.CONTROLS[c.control].drives
            and c.recipe is None]
    if name is not None and name in fleet.servers and fleet.servers[name].recipe is not None:
        raise ValueError(f"{fleet.source}: server {name!r} is a recipe server: the gateway applies it over its box's "
                         f"ssh (node_remote.py), never a host's applier")
    if name is None:
        if len(ours) != 1:
            raise ValueError(f"{fleet.source}: {len(ours)} servers this host could apply ({', '.join(ours) or 'none'})"
                             f" — name one with --cluster")
        name = ours[0]
    elif name not in ours:
        raise ValueError(f"{fleet.source}: server {name!r} is not a node this host applies; those are "
                         f"{', '.join(ours) or 'none'}")
    return fleet, name


def state_dir_of(repo: Path, fleet, name: str) -> Path:
    """This server's node dir under the checkout's lb/state — lb/state/servers/<name>/node, one server or several:
    the LB's own rule (node_control.state_path_for), so the intent the LB writes is the one read here, and a layout
    left from before is refused in the LB's own words."""
    # shortcut: the LB's switch file name is LB_SERVER_STATE's basename, /data/cluster.json by default; the applier
    # has always assumed lb/state is /data — upgrade when a deployment names the file otherwise.
    return Path(nc.node_dir(nc.state_path_for(str(repo / "lb" / "state" / "cluster.json"), name, list(fleet.servers))))


def render(repo: Path, server: dict[str, str], launch: dict, cluster: str | None = None) -> list[str]:
    """The node's env lines for `launch`, by the fleet's own validator and renderer — ValueError, in its words, for an
    intent the fleet refuses or a line node.env could not carry safely."""
    from vllm_lb import fleet as fleet_mod
    fleet, name = cluster_of(repo, server, cluster)
    lines = fleet_mod.node_env(fleet, name, launch)
    unsafe = [ln for ln in lines if not safe_line(ln)]
    if unsafe:
        raise ValueError(f"node-env rendered a line node.env cannot carry safely: {unsafe[0]!r}")
    return lines


def in_flight(publish: str, fetch=None) -> tuple[int, str]:
    """(requests the node is serving or queueing, how that was read) — off its own /metrics. A node that does not
    answer serves nothing: 0, and the reading says why."""
    from vllm_lb.probe import parse_vllm_metrics
    url = f"http://{publish}/metrics"
    try:
        text = fetch(url) if fetch else urllib.request.urlopen(url, timeout=5).read().decode("utf-8", "replace")
    except Exception as exc:                       # refused, reset, timeout: nothing is being served there
        return 0, f"the node does not answer ({type(exc).__name__})"
    m = parse_vllm_metrics(text)
    running, waiting = m.get("running"), m.get("waiting")
    if running is None or waiting is None:
        return 0, "the node's /metrics names no request counts"
    return int(running) + int(waiting), f"running {int(running)}, waiting {int(waiting)}"


def docker_env(server: dict[str, str]) -> dict[str, str]:
    """The environment of this node's docker calls: the server file's EDGE_NODE_DOCKER_HOST (a node on another box's
    daemon, e.g. ssh://user@host) as DOCKER_HOST — named per call, never set on the process."""
    host = server.get("EDGE_NODE_DOCKER_HOST")
    return {**os.environ, "DOCKER_HOST": host} if host else dict(os.environ)


class LocalHost:
    """WHERE A PASS RUNS ITS COMMANDS — here, the host's own: its docker (the server file's EDGE_NODE_DOCKER_HOST when
    it names another daemon) and its checkout's deploy/standalone/up.sh with its server file. The gateway's one-box
    recipe servers are applied by the same pass over their box's ssh instead (node_remote.RemoteHost: the same two
    verbs), so a node launch has ONE apply path and two callers."""

    def __init__(self, repo: Path, server_file: Path, server: dict[str, str]) -> None:
        self.repo, self.server_file, self.env = repo, server_file, docker_env(server)
        self.name = socket.gethostname()

    def docker(self, *args: str, merged: bool = False) -> subprocess.CompletedProcess:
        """`docker <args>` — stderr folded into stdout when `merged` (a log tail)."""
        return subprocess.run(["docker", *args], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT if merged else subprocess.PIPE, text=True,
                              timeout=DOCKER_TIMEOUT_S, env=self.env)

    def up(self, node_env: Path, target: str) -> subprocess.CompletedProcess:
        """`up.sh --env <server file> --node-env <node_env> <target>` — up.sh reads THIS server's node.env (its node
        dir: node_control.state_path_for), named, never a path it would have to guess among several servers."""
        return subprocess.run(["bash", str(self.repo / "deploy" / "standalone" / "up.sh"), "--env",
                               str(self.server_file), "--node-env", str(node_env), target],
                              capture_output=True, text=True, timeout=nc.UP_TIMEOUT_S, env=self.env)


class Unreachable(Exception):
    """The node's box cannot be reached to run a command there (a host that is not this one): said, never read as
    "no container"."""


def container_state(name: str, host) -> dict | None:
    """The node container's docker state ({status, exit_code, restarts, started_at}), or None when it does not
    exist. Unreachable propagates: a box that does not answer is not a box without the container."""
    r = host.docker("inspect", "-f", "{{.State.Status}}|{{.State.ExitCode}}|{{.RestartCount}}|{{.State.StartedAt}}",
                    name)
    if r.returncode != 0:
        return None
    status, code, restarts, started = (r.stdout.strip().split("|") + ["", "", "", ""])[:4]
    return {"status": status, "exit_code": int(code) if code.lstrip("-").isdigit() else None,
            "restarts": int(restarts) if restarts.isdigit() else None, "started_at": started or None}


def log_tail(name: str, host) -> tuple[str | None, str]:
    """The node's log tail and "" — or None and why not: a `docker logs` past its timeout (a busy box) is said in the
    report, and the pass carries on with its heartbeat and the container's state (it is no failure of the pass)."""
    try:
        r = host.docker("logs", "--tail", str(nc.LOG_TAIL_LINES), name, merged=True)
    except subprocess.TimeoutExpired:
        return None, f"docker logs did not answer within {DOCKER_TIMEOUT_S:g} s: no log tail this pass"
    if r.returncode != 0:
        return None, f"docker logs exited {r.returncode}: {(r.stdout or '').strip()[-200:]}"
    return r.stdout[-nc.LOG_TAIL_CHARS:], ""


def apply(intent: dict, *, host, render, name: str, publish: str, state_dir: Path, previous: dict | None = None,
          fetch=None) -> dict:
    """Apply ONE intent on `host` (LocalHost, or node_remote.RemoteHost); how it went, as report.applied. `render`:
    the launch → node.env lines (the fleet's validator and renderer; ValueError in its words). `name`: the node
    container; `publish`: the host:port its /metrics answer at. `previous`: the last report's applied, kept in the
    report that says this intent is being applied; `state_dir`: the server's node dir (`state_dir_of`)."""
    out = {k: intent[k] for k in ("id", "at", "state", "force", "launch")}
    out.update(done_at=None, exit=None, stderr="", refused="", restarts_at_apply=None)
    try:
        lines = render(intent["launch"])
        running = (container_state(name, host) or {}).get("status") in ("running", "restarting")
    except ValueError as exc:
        out.update(refused=str(exc), done_at=time.time())
        return out
    except Unreachable as exc:
        # UNREACHED, not refused by the box: the intent was never heard, so the next pass asks again (`pass_on`)
        out.update(refused=str(exc), done_at=time.time(), unreached=True)
        return out
    if running and not intent["force"]:
        count, how = in_flight(publish, fetch)
        if count > 0:
            out.update(refused=f"{count} request(s) in flight on the node ({how}): not relaunched — send it again "
                               f"with force to cut them", done_at=time.time())
            return out
    tmp = state_dir / f"{nc.FRAGMENT}.tmp"
    tmp.write_text("".join(f"{ln}\n" for ln in lines))
    os.replace(tmp, state_dir / nc.FRAGMENT)
    target = "node" if intent["state"] == nc.UP else "node-stop"
    # SAID BEFORE IT RUNS: the command may pull an image for minutes, and the panel must read "applying", not a
    # heartbeat going stale.
    since = time.time()
    nc.write_report(str(state_dir), nc.report_doc(
        heartbeat=since, host=host.name, applied=previous, container=None, log=None,
        applying={**{k: intent[k] for k in ("id", "at", "state", "force")}, "since": since}))
    try:
        r = host.up(state_dir / nc.FRAGMENT, target)
        out.update(exit=r.returncode, stderr=(r.stderr or "")[-nc.STDERR_TAIL_CHARS:])
    except subprocess.TimeoutExpired as exc:
        tail = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        out.update(exit=None, stderr=f"up.sh {target} did not finish in {nc.UP_TIMEOUT_S} s: "
                                     f"{tail[-nc.STDERR_TAIL_CHARS:]}")
    except Unreachable as exc:
        out.update(exit=None, stderr=str(exc)[-nc.STDERR_TAIL_CHARS:], unreached=True)
    # The container's RestartCount right after the command: a node that crash-loops after its intent reads `running`
    # between attempts, and only this count, grown, says so (cluster.plan_local).
    try:
        out["restarts_at_apply"] = (container_state(name, host) or {}).get("restarts")
    except Unreachable:
        pass
    out["done_at"] = time.time()
    return out


def _node_env(state_dir: Path) -> dict[str, str]:
    """The applied intent's node.env as KEY → value ({} when there is none)."""
    try:
        text = (state_dir / nc.FRAGMENT).read_text(encoding="utf-8")
    except OSError:
        return {}
    return dict(line.partition("=")[::2] for line in text.splitlines() if "=" in line)


def _crash_restarts(state_dir: Path) -> int | None:
    """The crash guard's bound as the applied intent's node.env carries it (EDGE_NODE_CRASH_RESTARTS, the box's
    `node_limits.crash_restarts`): plain ASCII digits, at least 1 — None for anything else, and for a node.env rendered
    before the guard existed: nothing is stopped then."""
    value = _node_env(state_dir).get("EDGE_NODE_CRASH_RESTARTS", "")
    return int(value) if re.fullmatch(r"[0-9]+", value) and int(value) >= 1 else None


def _refusal(state_dir: Path):
    """The applied engine's refusal class (fleet.NodeEngine.refusal: a compiled pattern a fatal line matches), read off
    node.env's EDGE_NODE_ENGINE — None for an engine the fleet does not know."""
    from vllm_lb.fleet import ENGINES
    engine = ENGINES.get(_node_env(state_dir).get("EDGE_NODE_ENGINE", ""))
    return re.compile(engine.refusal) if engine is not None else None


def log_since(name: str, host, since: str) -> str | None:
    """The node's log since `since` (docker's --since: an RFC 3339 time or a Unix timestamp), or None — None too when
    `docker logs` is past its timeout (a busy box, as log_tail): the crash guard then judges nothing this pass."""
    try:
        r = host.docker("logs", "--since", since, name, merged=True)
    except subprocess.TimeoutExpired:
        return None
    return r.stdout[-nc.LOG_TAIL_CHARS:] if r.returncode == 0 else None


def crash_guard(applied: dict, container: dict | None, since_apply: str | None, this_start: str | None,
                bound: int | None, refusal) -> dict | None:
    """THE CRASH GUARD (2026-12-04): `{restarts, line}` when the node container is CRASHING ON ONE REFUSAL — two
    TensorFold nodes refused their start 56 and 53 times ("CUDA startup memory budget cannot fit …"), retried every
    minute by `restart: unless-stopped`. All of, never fewer (the security review of 2026-12-04: it must never stop a
    healthy node):
      * the container is restarting, or exited / dead NON-ZERO — a running container is never the guard's;
      * it restarted at least `bound` times since the intent was applied (RestartCount against `restarts_at_apply`);
      * its CURRENT start's log (`this_start`: since its StartedAt) ends on a line of the engine's REFUSAL CLASS
        (`refusal`: fleet.NodeEngine.refusal — TensorFold's `tensorfold: …` fatal line, an exception line) — a request
        echo or any other repeated line is no refusal;
      * that very line was printed at least `bound` times since the intent was applied (`since_apply`) — the same
        refusal every attempt, which another restart prints again.
    The caller stops the container and keeps this on `applied` until a new intent; the LB reads it as the node FAILED
    in that line (cluster.plan_local). None otherwise."""
    if bound is None or refusal is None or not container or not isinstance(this_start, str) \
            or not isinstance(since_apply, str):
        return None
    status, code = container.get("status"), container.get("exit_code")
    if not (status == "restarting" or (status in ("exited", "dead") and isinstance(code, int) and code != 0)):
        return None
    at, now = applied.get("restarts_at_apply"), container.get("restarts")
    if not isinstance(at, int) or not isinstance(now, int) or now - at < bound:
        return None
    current = [ln.strip() for ln in this_start.splitlines() if ln.strip()]
    if not current or not refusal.search(current[-1]):
        return None
    line = current[-1]
    if [ln.strip() for ln in since_apply.splitlines()].count(line) < bound:
        return None
    return {"restarts": now - at, "line": line}


def pass_on(host, render, *, name: str, publish: str, state_dir: Path, now: float, fetch=None) -> dict:
    """ONE PASS for the server whose node dir is `state_dir`, its commands run on `host`: the intent read (the LB's
    own reading), applied once by its identity, then the node container's state and log tail read and the report
    written whole — the heartbeat. A box that cannot be reached is said in the report (`unreachable`), never read as
    a node without a container. The report it wrote."""
    previous = nc.read_report(str(state_dir), now)
    applied = previous["applied"]
    try:
        with open(state_dir / nc.INTENT, encoding="utf-8") as fh:
            intent = nc.parse_intent(json.load(fh))
    except FileNotFoundError:
        intent = None
    except ValueError as exc:
        intent = None
        applied = {"id": None, "at": None, "state": None, "force": None, "done_at": now, "exit": None,
                   "stderr": "", "refused": f"{nc.INTENT}: {exc}"}
    # AN INTENT ITS BOX NEVER HEARD (`unreached`: off, partitioned, box setup pending) is not applied: every pass —
    # the heartbeat's pace — asks again, so a stop sent while the box was off lands once it answers (operator
    # 2026-12-05: a removed server stayed `failed` for ever). A refusal the box itself gave stands until a new intent.
    if intent is not None and (not nc.same_intent(intent, applied) or (applied or {}).get("unreached")):
        applied = apply(intent, host=host, render=render, name=name, publish=publish, state_dir=state_dir,
                        previous=applied, fetch=fetch)
    unreachable, log_why = "", ""
    try:
        container = container_state(name, host)
        log, log_why = log_tail(name, host) if container is not None else (None, "")
        bound = _crash_restarts(state_dir)
        if applied is not None and bound is None and applied.get("state") == nc.UP:
            # NEVER A GUARD SILENTLY OFF: said on the applied intent, naming the key and where it comes from.
            applied = {**applied, "crash_guard": (
                f"off: the applied node.env states no valid EDGE_NODE_CRASH_RESTARTS (rendered from the box's fleet "
                f"node_limits.crash_restarts) — docker restarts a crashing node unbounded until a new intent renders it")}
        if applied is not None and "gave_up" not in applied and container is not None and bound is not None \
                and container.get("status") in ("restarting", "exited", "dead") \
                and isinstance(applied.get("done_at"), (int, float)):
            started = container.get("started_at")
            gave_up = crash_guard(applied, container, log_since(name, host, f"{applied['done_at']:.3f}"),
                                  log_since(name, host, started) if started else None, bound, _refusal(state_dir))
            if gave_up is not None:
                host.docker("stop", name)
                applied = {**applied, "gave_up": gave_up}
                container = container_state(name, host)
    except Unreachable as exc:
        container, log, unreachable = None, None, str(exc)
    doc = nc.report_doc(heartbeat=time.time(), host=host.name, applied=applied, container=container, log=log,
                        unreachable=unreachable, log_why=log_why)
    nc.write_report(str(state_dir), doc)
    return doc


def run_pass(repo: Path, server_file: Path, *, now: float | None = None, fetch=None,
             cluster: str | None = None) -> dict:
    """One pass for `cluster` (`--cluster`; the fleet's one local node when left out); the report it wrote."""
    now = time.time() if now is None else now
    server = read_server_file(server_file)
    fleet, cluster = cluster_of(repo, server, cluster)
    return pass_on(LocalHost(repo, server_file, server), lambda launch: render(repo, server, launch, cluster),
                   name=server["EDGE_NODE_NAME"], publish=server["EDGE_NODE_PUBLISH"],
                   state_dir=state_dir_of(repo, fleet, cluster), now=now, fetch=fetch)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m vllm_lb.node_applier", description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", required=True, type=Path, help="the checkout deploy/standalone runs from")
    p.add_argument("--env", type=Path, default=None, help="the server file (default: deploy/standalone/.env)")
    p.add_argument("--cluster", default=None, help="the fleet cluster this host applies (required when the fleet "
                                                   "names several local nodes; worklog/parallel-clusters.md)")
    p.add_argument("--node-dir", action="store_true", help="print the cluster's node dir (where the LB writes its "
                                                           "intent) and exit: the installer's watch, never re-derived")
    a = p.parse_args(argv)
    server_file = a.env or a.repo / "deploy" / "standalone" / ".env"
    try:
        if a.node_dir:
            fleet, name = cluster_of(a.repo, read_server_file(server_file), a.cluster)
            print(state_dir_of(a.repo, fleet, name))
            return 0
        doc = run_pass(a.repo, server_file, cluster=a.cluster)
    except (OSError, ValueError, KeyError) as exc:
        print(f"node-applier: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    applied = doc["applied"] or {}
    how = applied.get("refused") or f"exit {applied.get('exit')}"
    print(f"node-applier: heartbeat; last applied #{applied.get('id')} ({applied.get('state')}): {how}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
