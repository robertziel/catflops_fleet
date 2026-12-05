"""BOX SETUP — what the gateway does to a box over its ssh connection: check it, give it an identity, and keep the
fleet's own containers on it to what the fleet wants (docs/design/box-setup.md; operator 2026-12-03: "just add ssh
connection and let our services set everything up. Question how we clean up trash containers if ssh connection
changes?").

ADDING A BOX is one hand-written fleet-file entry — its hardware type and its `ssh` (lb/fleet.example.yml; R10: the
topology is written by hand, never detected). On FIRST CONTACT, and again on every reconnect, this module sends
lb/cluster/box-setup over that connection and reports each step (`STEPS`):

  ssh          the connection answers (the gateway's key, a host key already in known_hosts — cluster_exec.ssh_argv)
  docker       a docker daemon answers there
  gpu_runtime  docker can reach the box's GPUs: the runtime each card's accelerator names (`gpu_runtime`, judged by
               vllm_lb/hardware/runtimes.py). REFUSED naming what is missing — box setup installs nothing, no package,
               no toolkit, no directory
  storage      the box's storage dirs (`boxes.<b>.storage`) exist as that box sees them
  identity     the BOX IDENTITY, `~/.catflops/box.json` = {fleet id, box id}: written once, random, on first contact
  telemetry    the gateway hears the box's hardware sender (lb/hw_sender; started by its own compose, never here)
  reconcile    the fleet's labelled containers there that the fleet no longer wants are removed

THE IDENTITY IS THE BOX, NOT ITS ADDRESS. The gateway keeps its own random FLEET ID and, per box, the box id it gave
and the connection that last reached it (`Ledger`, lb/state/boxes/). When the fleet file's `ssh` changes, the next
contact reads the identity there: the same box id is the same box (the new connection is recorded, reconcile runs);
another id is REFUSED naming both ("this host is <id>, the fleet file's box <name> is <id>"), and so is a host with no
identity where one was given — a different machine answering at that address is never set up as the old one.

EVERY CONTAINER THE FLEET STARTS ON A BOX CARRIES FOUR LABELS (`labels`): catflops.fleet, catflops.box,
catflops.role (`ROLES`) and catflops.server where it serves one. tp-rank labels each rank it launches so (its
CLUSTER_FLEET_ID / CLUSTER_BOX_ID come from this module, per box, through SshExecutor). The rank's server label was
`lb.cluster.server` until this change (S9): it is no longer read anywhere — a rank carrying only it is an unlabelled rank
(cluster.owned_rank) — and the first deploy restarts every server, relabelling its ranks.

CLEANUP IS RECONCILE BY LABEL, never by address or name: on every (re)connect the gateway lists the containers labelled
with ITS fleet id on that box and removes each one the fleet does not want (`unwanted`: a box id that is not this
box's, a retired role, a server the fleet no longer runs on this box). A container without our fleet label — another
fleet's, the operator's own, a rank launched before the labels — is never touched; box-setup re-reads the label on the
box before every removal.

A BOX REMOVED FROM THE FLEET FILE is torn down once over its LAST-KNOWN connection, kept in the ledger: our labelled
containers go and its identity is removed. Unreachable, it stays PENDING (lb/state/boxes/teardown/<box>.json) and is
retried until it is reached; a box that comes back into the file under its old name is set up again instead.
"""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from vllm_lb import atomic
from vllm_lb.cluster_exec import CONTROL_DIR, LINKS, ERROR_MAX_CHARS, remote_command, ssh_argv

log = logging.getLogger("vllm_lb.box_setup")

SCRIPT = Path(__file__).resolve().parent.parent / "cluster" / "box-setup"

LABEL_FLEET = "catflops.fleet"
LABEL_BOX = "catflops.box"
LABEL_ROLE = "catflops.role"
LABEL_SERVER = "catflops.server"
#: What a labelled container is for: a server's rank (tp-rank), a one-host node, the hardware sender, a checkpoint
#: fetch, an image build. A role not listed here is RETIRED: reconcile removes a container that carries one.
ROLES = ("rank", "node", "telemetry", "fetch", "build")
#: The roles that serve one server, and the control whose servers they serve.
SERVER_ROLES = {"rank": "ssh", "node": "local"}
#: The identity file's one line (box-setup and tp-rank read it with this same pattern; tests/test_box_setup.py pins it).
IDENTITY_LINE = r'^\{"fleet": "([0-9a-f]{16})", "box": "([0-9a-f]{16})"\}$'
IDENTITY_FILE = "~/.catflops/box.json"
_ID = re.compile(r"[0-9a-f]{16}")
#: A docker container id as `docker ps --no-trunc` prints it — the only thing reconcile passes to `remove`.
_CONTAINER_ID = re.compile(r"[0-9a-f]{12,64}")

#: The steps of one setup, in order; `GATES` are the ones a box must pass before the gateway labels a rank on it.
STEPS = ("ssh", "docker", "gpu_runtime", "storage", "identity", "telemetry", "reconcile")
GATES = ("ssh", "docker", "gpu_runtime", "identity")


def new_id() -> str:
    """A fleet or box id: 16 random lowercase hex (64 bits), made once and never derived from an address."""
    return secrets.token_hex(8)


def labels(fleet_id: str, box_id: str, role: str, server: str | None = None) -> dict[str, str]:
    """THE LABEL SET of a container the fleet starts on a box (tp-rank writes the same four for a rank)."""
    if not (_ID.fullmatch(fleet_id or "") and _ID.fullmatch(box_id or "")):
        raise ValueError(f"a fleet id and a box id are 16 lowercase hex each, not {fleet_id!r} / {box_id!r}")
    if role not in ROLES:
        raise ValueError(f"role {role!r} is none of {', '.join(ROLES)}")
    out = {LABEL_FLEET: fleet_id, LABEL_BOX: box_id, LABEL_ROLE: role}
    if server is not None:
        out[LABEL_SERVER] = server
    return out


def unwanted(container: Mapping[str, str], *, box: str, box_id: str, fleet) -> str:
    """Why the fleet does not want `container` (one of OUR fleet's, as box-setup lists it: id, box, role, server) on
    box `box` (whose identity is `box_id`) — "" when it does. THE ONE RULE reconcile removes by."""
    if container.get("box") != box_id:
        return f"it is labelled for box {container.get('box') or '(none)'}, and this host is {box_id}"
    role = container.get("role", "")
    if role not in ROLES:
        return f"its role {role or '(none)'!r} is retired (roles: {', '.join(ROLES)})"
    server = container.get("server") or ""
    control = SERVER_ROLES.get(role)
    if control is None and not server:
        return ""
    s = fleet.servers.get(server) if server else None
    if s is None:
        return f"server {server or '(none)'!r} is not in the fleet file"
    if box not in {b.name for b in s.boxes}:
        return f"server {server!r} does not run on box {box}"
    if control is not None and s.control != control:
        return f"server {server!r} is control {s.control}, which runs no {role} container"
    return ""


def telemetry_heard(snapshot: Mapping[str, dict], box) -> tuple[bool, str]:
    """Is box `box`'s hardware sender heard (the hardware listener's snapshot, hw.HwCollector.snapshot)?"""
    seen = snapshot.get(box.name)
    if seen is None:
        return False, (f"no hardware sample from hostname {box.hostname!r}: start its sender (lb/hw_sender, "
                       f"docker compose up -d on the box)")
    if seen.get("stale"):
        return False, f"its sender went quiet {seen.get('age_s')} s ago (lb/hw_sender on the box)"
    return True, f"heard {seen.get('age_s')} s ago"


# ── the gateway's own record ─────────────────────────────────────────────────────────────────────


def call(ssh_bin: str, key_path: str, known_hosts: str, control_dir: str, script_path: str | Path, ssh: str,
         words: list[str], env: dict, timeout_s: float) -> tuple[dict | None, str]:
    """ONE box-setup VERB at `ssh` — the script's bytes on stdin under the one ssh command line (cluster_exec.ssh_argv)
    — (its JSON reply, "") or (the reply or None, why it failed). Box setup and the store probe (inventory.py) both
    call a box this way."""
    try:
        argv = ssh_argv(ssh_bin, key_path, known_hosts, control_dir, ssh, remote_command(env, words))
        proc = LINKS.run(argv, input=Path(script_path).read_bytes(), capture_output=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return None, f"{words[0]}: timed out after {timeout_s:g} s"
    except (OSError, ValueError) as exc:
        return None, f"{words[0]}: {type(exc).__name__}: {exc}"[:ERROR_MAX_CHARS]
    out = proc.stdout.decode("utf-8", "replace").strip().splitlines()
    try:
        data = json.loads(out[-1]) if out else None
    except ValueError:
        data = None
    if proc.returncode == 0 and isinstance(data, dict) and data.get("ok") is True:
        return data, ""
    if isinstance(data, dict) and data.get("error"):
        return data, f"{words[0]}: {data['error']}"[:ERROR_MAX_CHARS]
    err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
    return None, (f"{words[0]}: exit {proc.returncode}: "
                  f"{err[-1] if err else (out[-1] if out else 'no output')}")[:ERROR_MAX_CHARS]


class Ledger:
    """WHAT THE GATEWAY REMEMBERS OF ITS BOXES, under lb/state/boxes/: `fleet.json` (its fleet id, random once),
    `known/<box>.json` (the box id it gave and the connection that last reached it) and `teardown/<box>.json` (a box
    removed from the fleet file, not reached yet). Every file is written whole (atomic.write_json). A file that does not
    parse is an error naming it — never replaced by a fresh one, which would orphan every container labelled with the
    old id."""

    def __init__(self, root: str) -> None:
        self.root = Path(root)

    def _read(self, path: Path) -> dict | None:
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"{path} does not read as this gateway's box record ({exc}): fix or move it") from None
        if not isinstance(data, dict):
            raise ValueError(f"{path} is not a JSON object: fix or move it")
        return data

    def fleet_id(self) -> str:
        """This fleet's id — made the first time it is asked for, then the same for every start of this gateway."""
        path = self.root / "fleet.json"
        data = self._read(path)
        if data is None:
            data = {"fleet_id": new_id()}
            atomic.write_json(str(path), data)
        if not _ID.fullmatch(str(data.get("fleet_id", ""))):
            raise ValueError(f"{path}: fleet_id must be 16 lowercase hex, got {data.get('fleet_id')!r}")
        return data["fleet_id"]

    def known(self, name: str) -> dict | None:
        return self._read(self.root / "known" / f"{name}.json")

    def remember(self, name: str, entry: dict) -> None:
        atomic.write_json(str(self.root / "known" / f"{name}.json"), entry)

    def names(self) -> list[str]:
        return sorted(p.stem for p in (self.root / "known").glob("*.json"))

    def teardowns(self) -> dict[str, dict]:
        return {p.stem: self._read(p) for p in sorted((self.root / "teardown").glob("*.json"))}

    def park(self, name: str, at: float) -> None:
        """Box `name` left the fleet file: its record becomes a pending teardown (same box id, last connection)."""
        entry = self.known(name)
        if entry is None:
            return
        atomic.write_json(str(self.root / "teardown" / f"{name}.json"), {**entry, "removed_at": at})
        (self.root / "known" / f"{name}.json").unlink()

    def unpark(self, name: str) -> None:
        """Box `name` is back in the fleet file before its teardown ran: it is known again, as it was."""
        path = self.root / "teardown" / f"{name}.json"
        entry = self._read(path)
        if entry is None:
            return
        entry.pop("removed_at", None)
        self.remember(name, entry)
        path.unlink()

    def done(self, name: str) -> None:
        (self.root / "teardown" / f"{name}.json").unlink(missing_ok=True)


# ── one box's setup ───────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Step:
    step: str
    ok: bool
    detail: str

    def view(self) -> dict:
        return {"step": self.step, "ok": self.ok, "detail": self.detail}


@dataclass(frozen=True)
class Report:
    """One setup of one box: the connection it ran over, its steps, and when. `box_id` once the identity holds."""
    box: str
    ssh: str
    at: float
    steps: tuple[Step, ...]
    box_id: str | None = None
    boot_id: str = ""

    @property
    def ready(self) -> bool:
        """Every GATE passed: the gateway may label a rank on this box."""
        by = {s.step: s for s in self.steps}
        return all(g in by and by[g].ok for g in GATES)

    @property
    def problem(self) -> str:
        """The first failed gate's words ("" when ready)."""
        by = {s.step: s for s in self.steps}
        for g in GATES:
            if g not in by:
                return f"box setup has not reached its {g} step"
            if not by[g].ok:
                return f"{g}: {by[g].detail}"
        return ""

    def view(self) -> dict:
        failed = [s for s in self.steps if not s.ok]
        return {"box": self.box, "ssh": self.ssh, "at": self.at, "box_id": self.box_id, "ready": self.ready,
                "state": "ready" if not failed else ("unreachable" if failed[0].step == "ssh"
                                                     else "refused" if not self.ready else "incomplete"),
                "steps": [s.view() for s in self.steps]}


def _runtimes_needed(box) -> list[str]:
    """The GPU runtimes box `box`'s cards need (their accelerator's `gpu_runtime`), each once, in card order."""
    out: list[str] = []
    for card in box.cards:
        fact = card.type.accelerator.gpu_runtime
        if fact.known and fact.value not in out:
            out.append(fact.value)
    return out


def _gpu_step(box, probe: dict) -> Step:
    """Can docker reach this box's cards — each runtime its cards' accelerators name (hardware/runtimes.py)?"""
    from vllm_lb.hardware.runtimes import runtime_problem
    needed = _runtimes_needed(box)
    if not needed:
        return Step("gpu_runtime", True, "no GPU on this box: none needed")
    missing = [why for r in needed
               for why in [runtime_problem(r, probe.get("runtimes") or [], probe.get("devices") or {})] if why]
    if missing:
        return Step("gpu_runtime", False, "; ".join(missing) + " — box setup installs nothing")
    return Step("gpu_runtime", True, ", ".join(needed))


def _storage_step(box, probe: dict) -> Step:
    if box.storage is None:
        return Step("storage", True, "the fleet file names no storage on this box")
    seen = {s.get("dir"): s.get("exists") for s in probe.get("storage") or []}
    missing = [d for d in (box.storage.models, box.storage.images) if not seen.get(d)]
    if missing:
        return Step("storage", False, f"missing on the box: {', '.join(missing)} (boxes.{box.name}.storage) — "
                                      f"mount or make it there; box setup creates no directory")
    return Step("storage", True, f"{box.storage.models}, {box.storage.images}")


class BoxSetup:
    """THE GATEWAY'S BOX SETUP (see the module): one thread that sets up each box with an `ssh` in the fleet file on
    first contact and again on every reconnect, tears down boxes removed from it, and answers the cluster loops which
    identity to label a rank with (`identity`). Never raises out of a tick: every failure is a step's words."""

    def __init__(self, fleet, ledger: Ledger, *, key_path: str, known_hosts: str,
                 heard: Callable[[object], tuple[bool, str]], ssh_bin: str = "ssh", control_dir: str = CONTROL_DIR,
                 script_path: str | Path = SCRIPT, clock: Callable[[], float] = time.time,
                 timeout_s: float = 30.0, recheck_s: float = 300.0, retry_s: float = 30.0,
                 survey: Callable[[object, object], None] | None = None,
                 contact: Callable[[str, str], None] | None = None) -> None:
        self.ledger = ledger
        #: THE BOOT WATCH (box_power.py): called with (box, its boot id) after every contact that reached the box — a
        #: new boot id, or a contact while the box is marked off, brings its servers back.
        self.contact = contact
        #: THE STORE SURVEY (Phase A F2): called with (fleet, box) after every contact that reached the box — what its
        #: models store holds at the standard paths (inventory.survey_models), so a plan knows before any drop.
        self.survey = survey
        self.key_path, self.known_hosts, self.ssh_bin, self.control_dir = key_path, known_hosts, ssh_bin, control_dir
        self.script_path = Path(script_path)
        self.heard, self.clock = heard, clock
        self.timeout_s, self.recheck_s, self.retry_s = timeout_s, recheck_s, retry_s
        self._lock = threading.Lock()
        self._fleet = fleet
        self._reports: dict[str, Report] = {}
        self._teardown: dict[str, dict] = {}            # box → {at, error} of its last teardown attempt
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._park_removed(fleet)

    # ── the fleet ──────────────────────────────────────────────────────────────────────────────

    def follow(self, cfg) -> None:
        """A live fleet swap (proxy.fleet_followers): boxes gone from the file are parked for teardown, boxes back in
        it unparked, and a box whose connection changed is set up again at the next tick."""
        self.adopt(cfg.fleet)

    def adopt(self, fleet) -> None:
        with self._lock:
            self._fleet = fleet
            for name in list(self._reports):
                if name not in fleet.boxes or self._reports[name].ssh != (fleet.boxes[name].ssh or ""):
                    self._reports.pop(name)
        self._park_removed(fleet)

    def _park_removed(self, fleet) -> None:
        now = self.clock()
        try:
            for name in self.ledger.names():
                if name not in fleet.boxes:
                    self.ledger.park(name, now)
                    log.info("[boxes] %s left the fleet file: its teardown is pending", name)
            for name in self.ledger.teardowns():
                if name in fleet.boxes:
                    self.ledger.unpark(name)
                    log.info("[boxes] %s is back in the fleet file: set up again instead of torn down", name)
        except (OSError, ValueError) as exc:
            log.error("[boxes] %s", exc)

    # ── what the run asks ──────────────────────────────────────────────────────────────────────

    def identity(self, box: str, ssh: str) -> tuple[str, str] | str:
        """(fleet id, box id) to label a container on `box` reached at `ssh` with — or why not yet: no setup has passed
        its gates over THAT connection (a changed `ssh` is a new contact)."""
        with self._lock:
            report = self._reports.get(box)
        if report is None:
            return f"box {box} has not been set up yet (its first contact is pending)"
        if report.ssh != ssh:
            return f"box {box} was set up over {report.ssh}, not {ssh}: its new connection is being checked"
        if not report.ready:
            return f"box {box} did not pass box setup: {report.problem}"
        return self.ledger.fleet_id(), report.box_id

    def problem(self, box: str, ssh: str) -> str:
        """Why a rank cannot be labelled on `box` now ("" when it can): `identity`'s refusal."""
        got = self.identity(box, ssh)
        return got if isinstance(got, str) else ""

    def view(self) -> dict:
        """/lb/status `box_setup`: each box of the fleet file — its last setup, or `unmanaged` (no ssh) / `pending` —
        and each removed box whose teardown is pending."""
        with self._lock:
            fleet, reports, tried = self._fleet, dict(self._reports), dict(self._teardown)
        boxes = {}
        for name, b in fleet.boxes.items():
            if b.ssh is None:
                boxes[name] = {"box": name, "state": "unmanaged", "steps": [],
                               "detail": "the fleet file states no ssh for it: nothing is set up over ssh"}
            elif name in reports:
                boxes[name] = reports[name].view()
            else:
                boxes[name] = {"box": name, "ssh": b.ssh, "state": "pending", "steps": [],
                               "detail": "first contact pending"}
        try:
            pending = {n: {"box": n, "box_id": e.get("box_id"), "ssh": e.get("ssh"), "removed_at": e.get("removed_at"),
                           **tried.get(n, {})} for n, e in self.ledger.teardowns().items()}
            fleet_id = self.ledger.fleet_id()
        except (OSError, ValueError) as exc:
            return {"error": str(exc), "boxes": boxes, "teardown": {}}
        return {"fleet_id": fleet_id, "boxes": boxes, "teardown": pending}

    # ── the work ───────────────────────────────────────────────────────────────────────────────

    def tick(self, now: float | None = None) -> None:
        """Teardowns first (a removed box's host may be re-added under another name), then every box that is due."""
        now = self.clock() if now is None else now
        with self._lock:
            fleet = self._fleet
        # Re-read every tick, so a setup that recorded a box while a swap removed it is parked here, not orphaned.
        self._park_removed(fleet)
        try:
            pending = self.ledger.teardowns()
        except (OSError, ValueError) as exc:
            log.error("[boxes] %s", exc)
            pending = {}
        for name, entry in pending.items():
            with self._lock:
                last = self._teardown.get(name, {}).get("at")
            if last is None or now - last >= self.retry_s:
                self._tear_down(name, entry, now)
        for name, box in fleet.boxes.items():
            if box.ssh is not None and self._due(name, box.ssh, now):
                report = self.setup_one(fleet, box, now)
                with self._lock:
                    if self._fleet is fleet:
                        self._reports[name] = report
                reached = bool(report.steps) and report.steps[0].step == "ssh" and report.steps[0].ok
                if self.contact is not None and reached:
                    try:
                        self.contact(name, report.boot_id)
                    except Exception as exc:              # never takes the tick down: logged, heard next contact
                        log.error("[boxes] %s: the boot watch failed: %s: %s", name, type(exc).__name__, exc)
                if self.survey is not None and reached:
                    try:
                        self.survey(fleet, box)
                    except Exception as exc:              # a survey never takes the tick down: logged, retried
                        log.error("[boxes] %s: the store survey failed: %s: %s", name, type(exc).__name__, exc)

    def _due(self, name: str, ssh: str, now: float) -> bool:
        with self._lock:
            report = self._reports.get(name)
        if report is None or report.ssh != ssh:
            return True
        return now - report.at >= (self.recheck_s if report.ready else self.retry_s)

    def _call(self, ssh: str, words: list[str], env: dict) -> tuple[dict | None, str]:
        """One box-setup verb at `ssh`: (its JSON reply, "") or (the reply or None, why it failed)."""
        return call(self.ssh_bin, self.key_path, self.known_hosts, self.control_dir, self.script_path, ssh, words,
                    env, self.timeout_s)

    def setup_one(self, fleet, box, now: float) -> Report:
        """ONE SETUP of `box` over its fleet `ssh` (see the module's steps). Returns its report; never raises."""
        steps: list[Step] = []
        ssh = box.ssh
        try:
            fleet_id = self.ledger.fleet_id()
            known = self.ledger.known(box.name)
        except (OSError, ValueError) as exc:
            return Report(box.name, ssh, now, (Step("identity", False, str(exc)),))
        dirs = [box.storage.models, box.storage.images] if box.storage is not None else []
        probe, why = self._call(ssh, ["probe"], {"BOX_STORAGE_DIRS": ":".join(dirs), "BOX_FLEET_ID": fleet_id})
        if probe is None or why:
            return Report(box.name, ssh, now, (Step("ssh", False, why),))
        steps.append(Step("ssh", True, f"{ssh} answers as hostname {probe.get('hostname')!r}"))
        docker = probe.get("docker") or {}
        steps.append(Step("docker", bool(docker.get("ok")),
                          f"docker {docker.get('version')}" if docker.get("ok")
                          else f"{docker.get('error') or 'no docker answer'} — install docker on the box (box setup "
                               f"installs nothing)"))
        steps.append(_gpu_step(box, probe))
        steps.append(_storage_step(box, probe))
        identity, box_id = self._identity_step(box, ssh, probe.get("identity"), known, fleet_id, now)
        steps.append(identity)
        heard, said = self.heard(box)
        steps.append(Step("telemetry", heard, said))
        if box_id is not None and docker.get("ok"):
            steps.append(self._reconcile(fleet, box, ssh, box_id, fleet_id, probe.get("containers") or []))
        else:
            steps.append(Step("reconcile", False, "not run: it needs docker and this box's identity"))
        report = Report(box.name, ssh, now, tuple(steps), box_id=box_id, boot_id=str(probe.get("boot_id") or ""))
        log.info("[boxes] %s over %s: %s%s", box.name, ssh, report.problem or "ready",
                 "".join(f"; {s.step}: {s.detail}" for s in steps if not s.ok))
        return report

    def _identity_step(self, box, ssh: str, seen, known: dict | None, fleet_id: str,
                       now: float) -> tuple[Step, str | None]:
        """Recognise the box by its identity file (see the module) — (the step, its box id or None)."""
        where = f"{IDENTITY_FILE} on {ssh}"
        if isinstance(seen, dict) and seen.get("error"):
            return Step("identity", False, f"{where} is not one this gateway reads ({seen['error']}): move it away "
                                           f"to set the box up"), None
        if seen is None:
            if known is not None:
                return Step("identity", False, (
                    f"this host has no box identity, but box {box.name} was set up as {known.get('box_id')} over "
                    f"{known.get('ssh')}: another machine answers at {ssh}. If it is a new machine for {box.name}, "
                    f"remove the gateway's record lb/state/boxes/known/{box.name}.json")), None
            box_id = new_id()
            claimed, why = self._call(ssh, ["claim", fleet_id, box_id], {})
            if why:
                return Step("identity", False, why), None
            try:
                self.ledger.remember(box.name, {"box_id": box_id, "ssh": ssh, "claimed_at": now})
            except OSError as exc:
                return Step("identity", False, f"claimed {box_id} on the box, but the gateway could not record it: "
                                               f"{exc}"), None
            return Step("identity", True, f"first contact: this box is {box_id} ({where})"), box_id
        their_fleet, their_box = seen.get("fleet"), seen.get("box")
        if their_fleet != fleet_id:
            return Step("identity", False, (
                f"this host belongs to fleet {their_fleet} (box {their_box}), this gateway is fleet {fleet_id}: "
                f"remove {where} (and that fleet's containers) to give it to this fleet")), None
        if known is None:
            other = next((n for n in self.ledger.names() if (self.ledger.known(n) or {}).get("box_id") == their_box),
                         None)
            return Step("identity", False, (
                f"this host is {their_box}, which is box {other} of this fleet, and the fleet file says {box.name}"
                if other else
                f"this host is box {their_box} of this fleet, which this gateway's state does not know: remove "
                f"{where} to set it up as {box.name}")), None
        if their_box != known.get("box_id"):
            return Step("identity", False, f"this host is {their_box}, the fleet file's box {box.name} is "
                                           f"{known.get('box_id')}"), None
        if known.get("ssh") != ssh:
            try:
                self.ledger.remember(box.name, {**known, "ssh": ssh})
            except OSError as exc:
                return Step("identity", False, f"could not record the new connection {ssh}: {exc}"), None
            return Step("identity", True, f"same box {their_box}, reached over {ssh} now (was {known.get('ssh')})"), \
                their_box
        return Step("identity", True, f"box {their_box}"), their_box

    def _reconcile(self, fleet, box, ssh: str, box_id: str, fleet_id: str, containers: list) -> Step:
        """Remove our fleet's containers on `box` that the fleet does not want (`unwanted`) — judged against the fleet
        as it stands NOW, re-read under the lock: the probe's ssh round trip may have outlasted a live swap
        (`follow`), and the run may already have started a rank the new fleet wants. A box the new fleet no longer has,
        or reaches over another connection, is not reconciled here (its teardown, or its next setup, is)."""
        with self._lock:
            current = self._fleet
        if current is not fleet:
            now_box = current.boxes.get(box.name)
            if now_box is None or now_box.ssh != ssh:
                return Step("reconcile", False, "not run: the fleet file changed this box while it was probed")
            fleet = current
        gone = {c.get("id"): unwanted(c, box=box.name, box_id=box_id, fleet=fleet) for c in containers}
        gone = {cid: why for cid, why in gone.items() if why and isinstance(cid, str) and _CONTAINER_ID.fullmatch(cid)}
        if not gone:
            return Step("reconcile", True, f"{len(containers)} labelled container(s), all wanted")
        done, why = self._call(ssh, ["remove", fleet_id, *gone], {})
        if why:
            return Step("reconcile", False, why)
        names = {c.get("id"): c.get("name") for c in containers}
        said = "; ".join(f"{names.get(cid) or cid[:12]}: {gone[cid]}" for cid in done.get("removed", []))
        skipped = done.get("skipped") or []
        if skipped:
            # box-setup re-read the label and found it is not ours (any more): never removed, and said.
            said += f"{'; ' if said else ''}left {len(skipped)} whose fleet label changed under us"
        return Step("reconcile", True, f"removed {len(done.get('removed', []))}: {said}" if said
                    else f"{len(containers)} labelled container(s), none left to remove")

    def _tear_down(self, name: str, entry: dict | None, now: float) -> None:
        """Box `name` left the fleet file: over its last-known connection, remove our labelled containers and its
        identity. Unreachable: stays pending, retried every `retry_s`."""
        entry = entry or {}
        ssh, box_id = entry.get("ssh"), entry.get("box_id")
        try:
            fleet_id = self.ledger.fleet_id()
        except (OSError, ValueError) as exc:
            self._tried(name, {"at": now, "error": str(exc)})
            return
        if not ssh or not _ID.fullmatch(str(box_id or "")):
            self._tried(name, {"at": now, "error": f"lb/state/boxes/teardown/{name}.json names no connection and box "
                                                   f"id to tear down with"})
            return
        done, why = self._call(ssh, ["teardown", fleet_id, box_id], {})
        if why:
            self._tried(name, {"at": now, "error": why})
            log.warning("[boxes] teardown of removed box %s over %s pending: %s", name, ssh, why)
            return
        self.ledger.done(name)
        self._tried(name, None)
        log.info("[boxes] removed box %s torn down over %s: %d container(s) removed, identity %s", name, ssh,
                 len(done.get("removed", [])), "removed" if done.get("identity_removed") else
                 f"left ({done.get('identity')})")

    def _tried(self, name: str, attempt: dict | None) -> None:
        """Record (None: forget) the last teardown attempt of box `name`, under the lock `view` reads it under."""
        with self._lock:
            if attempt is None:
                self._teardown.pop(name, None)
            else:
                self._teardown[name] = attempt

    # ── the thread ─────────────────────────────────────────────────────────────────────────────

    def start(self, period_s: float = 5.0) -> None:
        def loop():
            while not self._stop.is_set():
                try:
                    self.tick()
                except Exception:                     # noqa: BLE001 — a bug here must not end box setup for good
                    log.exception("[boxes] tick failed")
                self._stop.wait(period_s)
        self._thread = threading.Thread(target=loop, name="box-setup", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


def state_dir(cfg) -> str:
    """lb/state/boxes/ as this gateway mounts it: beside servers/ under LB_SERVER_STATE's directory."""
    return os.path.join(os.path.dirname(cfg.state_root or cfg.cluster_state_path), "boxes")
