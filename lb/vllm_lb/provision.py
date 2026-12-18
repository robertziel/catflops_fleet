"""PROVISIONING — what a dropped recipe server needs on its boxes before it can start, put there once, resumably, and
said on the board while it happens (operator, 2026-12-03).

A recipe dropped on a lane is written to the fleet file at once (servers_api.py); when its placement says something
must reach its boxes first (placement.provision), its switch is NOT turned up yet: a JOB runs here, and only when
every step passed is the server switched up through the switch's own path — so a start never begins against a model
that is not there, and nothing is ever started on a substitute.

THE MODEL STEP (`ModelStep`) — a store model (catalog.ModelSpec.in_store: nobody staged it by hand, every checkpoint
it needs has a source), for each checkpoint the target needs (`items`: its weights; the drafter its recipe launches
with; the variant the target serves):
  1. the head's store is asked (inventory.Remote.markers) for `<store>/<hub_path>/.verified`, the standard layout —
     present (it is there AND names the source's repo and revision): nothing to fetch; a stamp naming anything else
     fails the job naming the path and the difference — never fetched over;
  2. else, the head must be free — a fetch or a copy onto a box that another engine holds (a declared server, an
     orphan, a broker engine: ClusterRun.holders) is refused in plain words, "<box> is busy with <holder> and is needed
     to prepare this recipe" (a unified-memory box under a running engine has no headroom for it);
  3. DOWNLOADED where the deploy scripts download (deploy/models-env.sh's MODELS_DIR, mounted into the gateway at the
     same path), in the standard layout: lb/cluster/fetch-checkpoint `fetch`, run in the gateway's container, phase
     "downloading N%" — the internet download never loads a serving box;
  4. STAGED onto the head's store: fetch-checkpoint `push` run in the gateway streams the download's BYTES over the
     gateway's ssh to `receive` on the head (the script, then a tar; the box checks every file and renames the copy
     into place) — no box mounts the download disk — phase "copying to <head> N%";
  5. every OTHER box of the server is asked for the same standard path in ITS store: present (it sees the head's drive)
     → nothing to do (the question opens every ancestor directory first, so a shared mount's lookup cache cannot
     answer "absent" for a copy the head stamped seconds ago — inventory `_fresh`); absent → the job fails naming the box and the checkpoint — never a silent second copy; a stamp
     there naming something else fails naming the box, the path and the difference.

THE JOB is resumable and survives a restart: its state is lb/state/servers/<n>/provision.json (`state` running |
failed | done, the step, the phase, the error) and the gateway's tick (`Provisioner.tick`, after every cluster tick)
resumes a running one with no live thread — a cut download resumes where it stopped (fetch-checkpoint keeps its
.partial). A failed job waits for the operator's Retry (POST /lb/servers/<n>/retry), which runs it again: the token
file a gated source needs (HF_TOKEN_FILE) is read on every attempt, so writing it and pressing Retry is enough. While a
job runs its server HOLDS its boxes (ClusterRun.holding): no other drop, build or fetch is placed on them.

THE IMAGE STEP (`ImageStep`, operator ruling 2026-12-03: images are per box) — every box runs the image out of its OWN
docker (Docker runs nothing from a shared dir), all with the same id (a TP pair runs the same bits on each rank). Each
round asks the boxes what they hold (servers_api `look_at`: inventory.Prober, recorded) and takes the next step
placement.image_steps names, until none is left:
  build  deploy/images/build.sh <engine> <build> <accelerator> remote <head> — ONE build, on the head, only while
         nothing else holds it (`ClusterRun.holders`; R7: a docker build on a unified-memory box under a running engine
         crashed that engine) — placement.build_held's words otherwise. Phase
         "preparing <head> · N min", re-said every 15 s, so a 40-minute compile reads as alive.
  store  build.sh … store <head> <its images dir> — the head's docker copy saved ONCE as the archive at the image's
         standard path in its images store (`.verified` last); the source every other box is sent from.
  load   the head's docker loads the archive its own store keeps (`docker load -i`), when its docker lost the image.
  send   each other box whose docker lacks the id: the head's archive streamed through the gateway's two ssh links
         (`cat` on the head into `docker load` on the box), phase "sending the image to <box> 12.3/19.6 GiB". WHY THIS
         AND NOT THE BOX READING THE ARCHIVE OVER A SHARED MOUNT: one path for every topology — it needs no assumption
         about which box mounts whose drive (the images store of another box may be on its own disk), and the
         archive's `.verified` id is checked on the box after, the same way whichever drive it came off.
Each step is checked by asking the boxes again; whatever they answer decides the next one. A step placement `refused`
(a write past health.disk_full_pct, no images store on the head, no pin) fails the job in its words.

A STEP is a class with `name`, `needed(job)` and `run(job)`, raising `StepFailed(message)`; `STEPS` is the order they
run in.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from vllm_lb.atomic import write_json
from vllm_lb.inventory import Remote, StoreUnreachable, marker_problem, model_item, on_box, store_dir

log = logging.getLogger("vllm_lb.provision")

#: The job's file, beside the server's switch.
JOB_FILE = "provision.json"
#: A job's states.
RUNNING, FAILED, DONE, STOPPED = "running", "failed", "done", "stopped"
#: The one fetcher (lb/cluster/fetch-checkpoint), shipped in the gateway image beside tp-rank.
FETCH_SCRIPT = Path(__file__).resolve().parents[1] / "cluster" / "fetch-checkpoint"
#: Each hub's own address — the code that fetches from it is fetch-checkpoint (catalog.HUBS).
HUB_URLS = {"huggingface": "https://huggingface.co"}
#: The stamp fetch-checkpoint writes into a whole, verified folder: presence is read by it.


class StepFailed(Exception):
    """A provisioning step that cannot go on, said in one line (the board's failed bar)."""


@dataclass(frozen=True)
class Item:
    """One checkpoint a server needs in its boxes' stores: its role (`weights`, `draft`, `variants.<v>`) and source."""

    role: str
    source: object                      # catalog.ModelSource

    @property
    def said(self) -> str:
        return f"{self.role} {self.source.key[:self.source.key.index('@') + 13]}"


def file_args(source) -> list[str]:
    """`--file <path>` for each file a source names (catalog.ModelSource.files), none for the whole repository — the words
    fetch-checkpoint cuts the revision's manifest down by (a download, the manifest a verify in place is judged against,
    and that verify on the box). `push` is told nothing: it reads the subset from its download's stamp."""
    return [w for f in (source.files or ()) for w in ("--file", f)]


def items(recipe, target, sources) -> list[Item]:
    """The checkpoints `recipe` at `target` needs, each with its source: the weights; the drafter, when its recipe
    launches with one that is its own checkpoint (`Recipe.needs_draft`); the variant the target serves. A needed role
    with no source raises StepFailed naming it (the library check keeps such a target unlit, so this is a guard)."""
    out = [("weights", sources.weights)]
    if recipe.needs_draft():
        out.append(("draft", sources.draft))
    if target.variant is not None:
        out.append((f"variants.{target.variant}", sources.variants.get(target.variant)))
    missing = [role for role, s in out if s is None]
    if missing:
        raise StepFailed(f"{recipe.model} names no source for {', '.join(missing)} (library/models.json sources)")
    return [Item(role, s) for role, s in out]


#: The fleet key (`checkpoints.<id>.<key>`) of each checkpoint role a hand-staged model names.
STAGED_KEYS = {"weights": "path", "draft": "draft", "variants.uncensored": "uncensored"}
#: A revision pinned for good: a full commit id (a branch or tag moves under it).
_PINNED = re.compile(r"[0-9a-f]{40}")


def staged(recipe, target, spec) -> list[tuple[str, str, str]]:
    """THE CHECKPOINTS A ONE-BOX RECIPE NODE OF A HAND-STAGED MODEL MOUNTS — (role, folder under its box's models store,
    the fleet key that names it), the same roles `items` needs: its weights, the drafter its recipe launches with, the
    variant its target serves. [] for a store model (`items` covers it) or a wider target (a pair's ranks search the
    models roots, not one box's store)."""
    if spec is None or spec.in_store or target.boxes != 1:
        return []
    out = [("weights", spec.path, "path")]
    if recipe.needs_draft() and spec.node_draft:
        out.append(("draft", spec.node_draft, "draft"))
    if target.variant == "uncensored" and spec.uncensored is not None:
        out.append(("variants.uncensored", spec.uncensored.path, "uncensored"))
    return out


def pinned_source(sources, role: str):
    """Role `role`'s source when it is pinned for good (a repo at a 40-hex revision) — else None (nothing to fetch it
    from: a hand-staged checkpoint missing on its box is then refused, never a guess at what to fetch)."""
    if sources is None:
        return None
    src = (sources.weights if role == "weights" else sources.draft if role == "draft"
           else (sources.variants or {}).get(role.split(".", 1)[1]) if role.startswith("variants.") else None)
    return src if src is not None and _PINNED.fullmatch(str(getattr(src, "revision", "") or "")) else None


class Job:
    """ONE server's provisioning (see the module): its state on disk, the thread that runs it, its live phase."""

    def __init__(self, provisioner: "Provisioner", name: str, state: dict) -> None:
        self.p, self.name, self.state = provisioner, name, dict(state)
        self.thread: threading.Thread | None = None
        self.proc: subprocess.Popen | None = None
        self.cancelled = threading.Event()
        #: SET ONCE THE JOB IS OVER — after its last write of provision.json and its release of the boxes (`run`'s
        #: finally): whoever waits for a job's outcome waits on this and reads the file after it, never on the thread's
        #: liveness read beside a state read (a state read just before the thread ended is a stale `running`).
        self.ended = threading.Event()
        #: ONE LOCK PER JOB (review r25): `cancelled` is set, and this job's file written, only under it — so a write
        #: that checked `cancelled` lands before a Stop's `stopped`, never after it (a Stop is never undone).
        self.lock = threading.Lock()
        self._said_at = 0.0

    # ── what the board reads ─────────────────────────────────────────────────────────────────────────────────────

    def phase(self) -> dict:
        ph = dict(self.state.get("phase") or {})
        if self.state.get("state") == FAILED:
            return {"name": "failed", "reason": self.state.get("error") or "", "done": None, "total": None,
                    "unit": None}
        return {"name": ph.get("name", "preparing"), "reason": ph.get("said", ""), "done": ph.get("done"),
                "total": ph.get("total"), "unit": ph.get("unit")}

    def say(self, name: str, said: str, done=None, total=None, unit=None, *, force: bool = False) -> None:
        """Publish the phase: kept in memory at once, written (and the board told) at most once a second. A cancelled
        job says nothing more: what it was stopped at is the board's."""
        if self.cancelled.is_set():
            return
        self.state["phase"] = {"name": name, "said": said, "done": done, "total": total, "unit": unit}
        now = time.monotonic()
        if force or now - self._said_at >= 1.0:
            self._said_at = now
            self.save()
            self.p.changed()

    def past(self, why: str) -> None:
        """A guard this job meets (a box another server holds, no room beside its holders): with the operator's
        `anyway` (inform.py) the step goes on and the warning is kept on the job (`warnings`) and logged; without it,
        the step fails in the guard's own words."""
        if not self.state.get("anyway"):
            raise StepFailed(why)
        warned = self.state.setdefault("warnings", [])
        if why not in warned:
            warned.append(why)
            log.warning("[provision] %s goes on anyway (the operator's choice): %s", self.name, why)
            self.save()

    # ── the run ──────────────────────────────────────────────────────────────────────────────────────────────────

    def run(self) -> None:
        try:
            for step in self.p.steps:
                if self.cancelled.is_set():
                    return
                if step.needed(self):
                    self.state["step"] = step.name
                    step.run(self)
            if self.cancelled.is_set():
                return
            self.say("starting", "every checkpoint and the image are on its boxes: starting", force=True)
            self.p.done(self)
        except StepFailed as exc:
            self.fail(str(exc))
        except Exception as exc:                        # a bug must still end the job in words, never hang the bar
            log.exception("[provision] %s: the job raised", self.name)
            self.fail(f"provisioning stopped on an error: {type(exc).__name__}: {exc}")
        finally:
            self.p.release(self.name)
            self.ended.set()

    def fail(self, error: str) -> None:
        if self.cancelled.is_set():
            return
        # PUBLISHED FIRST, then said: a log line saying "failed" while the file still says running is a window in which
        # every reader (the board, a waiter) sees a job the log already buried.
        self.state.update(state=FAILED, error=error)
        self.save()
        log.warning("[provision] %s failed: %s", self.name, error)
        self.p.changed()

    def save(self) -> None:
        """This job's state to its file — unless it was cancelled: the check and the write under the job's lock, so a
        cancel (and a Stop's `stopped`) lands either before the check or after the write, never between."""
        with self.lock:
            if self.cancelled.is_set():
                return
            write_json(self.p.path(self.name), self.state)

    def cancel(self) -> None:
        """Cancelled: no write of this job lands after this returns (`save`); the process it runs is terminated."""
        with self.lock:
            self.cancelled.set()
        proc = self.proc
        if proc is not None and proc.poll() is None:
            proc.terminate()

    def stream(self, argv: list[str], *, stdin: bytes | None, env: dict | None, phase: Callable[[int, int], None]
               ) -> dict:
        """Run `argv` (fetch-checkpoint, locally or over ssh), feeding `phase(done, total)` from its `progress` lines;
        its closing JSON line — or StepFailed with its words. A cancelled job starts nothing, and a cancel that lands
        between the check and the start ends what was started (`cancel` terminates a running one). Over ssh, `argv` is
        `box_argv` / `box_dial`'s: the box's command ends with the client a cancel terminates. stderr is read beside
        stdout, so a command that fills the stderr pipe before closing stdout cannot wedge the job."""
        if self.cancelled.is_set():
            raise StepFailed("cancelled")
        try:
            self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        except OSError as exc:
            raise StepFailed(f"{argv[0]}: {exc}") from None
        if self.cancelled.is_set():
            self.proc.terminate()
        if stdin is not None:
            try:
                self.proc.stdin.write(stdin)
                self.proc.stdin.close()
            except OSError:
                pass
        errs: list[bytes] = []
        drain = threading.Thread(target=lambda proc=self.proc: errs.append(proc.stderr.read()), daemon=True)
        drain.start()
        last: dict = {}
        for raw in self.proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("progress "):
                parts = line.split()
                if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
                    phase(int(parts[1]), int(parts[2]))
            elif line.startswith("{"):
                try:
                    last = json.loads(line)
                except ValueError:
                    pass
        rc = self.proc.wait()
        drain.join()
        err = b"".join(errs).decode("utf-8", "replace").strip().splitlines()
        self.proc = None
        if self.cancelled.is_set():
            raise StepFailed("cancelled")
        if rc != 0 or last.get("ok") is not True:
            raise StepFailed(last.get("error") or f"exit {rc}: {err[-1] if err else 'no output'}")
        return last


def box_with_input(script: Path) -> str:
    """How the box runs fetch-checkpoint when stdin carries more than the script (a verify's manifest): the script's
    own `BOX_WITH_INPUT` — a length line, that many bytes of script, then the input the verb reads; nothing is
    installed on the box. ONE definition, in the script (its `push` sends it too). Read from the script's SOURCE (the
    assignment's literal, `ast`), never by running the script in the gateway, and only when a job needs it: a broken
    script fails that job naming why (StepFailed), not the gateway's import."""
    import ast
    try:
        tree = ast.parse(Path(script).read_text(encoding="utf-8"), str(script))
    except OSError as exc:
        raise StepFailed(f"{script} cannot be read: {exc}") from None
    except SyntaxError as exc:
        raise StepFailed(f"{script} does not parse (SyntaxError line {exc.lineno}: {exc.msg})") from None
    for node in tree.body:
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["BOX_WITH_INPUT"]:
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                raise StepFailed(f"{script}: BOX_WITH_INPUT is not a literal string") from None
            if isinstance(value, str):
                return value
            raise StepFailed(f"{script}: BOX_WITH_INPUT is not a literal string")
    raise StepFailed(f"{script} defines no BOX_WITH_INPUT: the box bootstrap a verify is sent with")


def _hub_env(cfg) -> dict:
    """The environment of a fetch-checkpoint run that asks the hub, in the gateway: clean — PATH, the token file, and
    SSL_CERT_FILE when the gateway has one (the trust an operator gives an https mirror signed by a private CA; a token
    is sent only over https)."""
    try:
        path = os.environ["PATH"]
    except KeyError:
        raise StepFailed("PATH is not set in the gateway: the checkpoint fetch runs under the gateway's own PATH "
                         "— set it in the gateway's environment, restart the gateway, then Retry") from None
    return {"PATH": path,
            **({"HF_TOKEN_FILE": cfg.hf_token_file} if cfg.hf_token_file else {}),
            **({"SSL_CERT_FILE": os.environ["SSL_CERT_FILE"]} if os.environ.get("SSL_CERT_FILE") else {})}


def _pct(done: int, total: int) -> int:
    return int(done * 100 / total) if total else 100


class ModelStep:
    """The model step (see the module)."""

    name = "model"

    def needed(self, job: Job) -> bool:
        from vllm_lb import recipes
        spec = job.p.catalog().get(job.state["recipe"])
        if spec is None:
            return False
        recipe = recipes.library()[job.state["recipe"]]
        return spec.in_store or bool(staged(recipe, recipe.targets[job.state["target"]], spec))

    def run(self, job: Job) -> None:
        from vllm_lb import recipes
        from vllm_lb.catalog import library_sources
        p, fleet = job.p, job.p.fleet()
        recipe = recipes.library()[job.state["recipe"]]
        target = recipe.targets[job.state["target"]]
        boxes = list(job.state["boxes"])
        head = boxes[0]
        spec = p.catalog().get(recipe.model)
        if spec is not None and not spec.in_store:
            return self._staged(job, recipe, target, spec, head)
        try:
            stores = {b: store_dir(fleet, b, "models") for b in boxes}
        except ValueError as exc:
            raise StepFailed(str(exc)) from None
        for item in items(recipe, target, library_sources()[recipe.model]):
            rel = item.source.hub_path
            at = {b: f"{stores[b].rstrip('/')}/{rel}" for b in boxes}
            if not self._present(job, head, at[head], item):
                # a verify reads the whole checkpoint on the head, a fetch stages it there: both need it whole (R7)
                why = p.prepare_problem(head, job.name)     # room beside its holders, in their stated GiB
                if why:
                    job.past(why)
                if self._there(job, head, at[head]):
                    self._verify(job, head, at[head], item)   # a copy already there, never stamped (F2)
                else:
                    downloaded = self._download(job, item, rel)
                    self._stage(job, head, downloaded, at[head], item)
            p.record(head, rel)
            for b in boxes[1:]:
                job.say("checking", f"checking {b} sees {item.said}", force=True)
                if not self._present(job, b, at[b], item):
                    raise StepFailed(f"{b} cannot read {item.source.key} at {at[b]} (its boxes.{b}.storage.models "
                                     f"{stores[b]}): the head's copy is at {at[head]} on {head} — put {b}'s store on a "
                                     f"drive that holds it (the head's, shared), then Retry")
                p.record(b, rel)

    def _staged(self, job: Job, recipe, target, spec, head: str) -> None:
        """A ONE-BOX NODE OF A HAND-STAGED MODEL (placement.staged_steps): each folder it mounts is looked for on its
        box; one there is left as the operator staged it (no verify, no stamp written into it); one missing is fetched
        from its PINNED source into that very folder and stamped — and with nothing pinned the job fails naming the
        fleet key and the box (the place refuses that first; this is the guard)."""
        from vllm_lb.catalog import library_sources
        p, fleet = job.p, job.p.fleet()
        try:
            root = store_dir(fleet, head, "models").rstrip("/")
        except ValueError as exc:
            raise StepFailed(str(exc)) from None
        for role, rel, key in staged(recipe, target, spec):
            at = f"{root}/{rel}"
            job.say("checking", f"checking {head} holds {rel}", force=True)
            if self._there(job, head, at):
                p.record(head, rel)
                continue
            src = pinned_source(library_sources().get(recipe.model), role)
            if src is None:
                raise StepFailed(f"checkpoints.{recipe.model}.{key} ({rel}) is not on {head} at {at}, and the library "
                                 f"pins no source to fetch it from — stage it there, then Retry")
            why = p.prepare_problem(head, job.name)         # room beside its holders, in their stated GiB
            if why:
                job.past(why)
            item = Item(role, src)
            downloaded = self._download(job, item, rel)
            self._stage(job, head, downloaded, at, item)
            p.record(head, rel)

    def _present(self, job: Job, box: str, path: str, item: Item) -> bool:
        """Is `item` whole at `path` in box `box`'s store: its `.verified` there names the source's repo and revision
        (inventory.marker_problem). No stamp → False; a stamp naming anything else → StepFailed naming the box, the
        path and the difference (never fetched or copied over)."""
        b = job.p.fleet().boxes[box]
        try:
            text = job.p.remote.markers(box, b.ssh, [path])[path]
        except StoreUnreachable as exc:
            raise StepFailed(str(exc)) from None
        if text is None:
            return False
        wrong = marker_problem(text, dict(model_item(item.source).expect))
        if wrong:
            raise StepFailed(f"{box} holds something else at {path}: {wrong} — move it away (or point "
                             f"boxes.{box}.storage.models at a store that holds {item.source.key}), then Retry")
        return True

    def _there(self, job: Job, box: str, path: str) -> bool:
        """Is there a folder at `path` in box `box`'s store (stamped or not)."""
        b = job.p.fleet().boxes[box]
        try:
            return job.p.remote.probe(box, b.ssh, [path])[path]
        except StoreUnreachable as exc:
            raise StepFailed(str(exc)) from None

    def _verify(self, job: Job, head: str, path: str, item: Item) -> None:
        """A COPY AT THE STANDARD PATH WITH NO `.verified` (a hand download into the store's hub, Phase A F2): checked IN
        PLACE on the head against its revision's manifest and stamped. Nothing is downloaded; a file that does not
        match fails the job naming the folder and the file.

        THE MANIFEST IS THE GATEWAY'S (REVIEW r4794806609). The gateway asks the hub for the pinned repo@revision's
        manifest itself (fetch-checkpoint `manifest`, with ITS token over ITS network, as a download is), and hands it
        to the box's `fetch --verify-only --manifest -` on stdin after the script's own bytes (`box_with_input`). The
        box never reads a manifest found in the folder it judges — another revision brought in with its own would be
        stamped as this one — and never reaches the hub: it holds no token and may have no route there."""
        b = job.p.fleet().boxes[head]
        if not b.ssh:
            raise StepFailed(f"box {head} names no ssh: the gateway cannot verify {path} there (boxes.{head}.ssh)")
        cfg = job.p.cfg()
        endpoint = cfg.hf_endpoint or HUB_URLS[item.source.hub]
        argv = [sys.executable, "-I", str(job.p.script), "manifest", "--repo", item.source.repo, "--revision",
                item.source.revision, "--endpoint", endpoint] + (["--gated"] if item.source.gated else []) \
            + file_args(item.source)
        job.say("verifying", f"verifying {item.said} on {head} 0%", force=True)
        manifest = job.stream(argv, stdin=None, env=_hub_env(cfg), phase=lambda d, t: None)["manifest"]
        command = (box_with_input(job.p.script) + " fetch --verify-only --repo " + shlex.quote(item.source.repo) + " --revision "
                   + shlex.quote(item.source.revision) + " --dest " + on_box(path) + " --manifest -"
                   + "".join(" " + shlex.quote(w) for w in file_args(item.source)))
        script = job.p.script.read_bytes()
        # watched, on a connection of its own (box_argv): a cancel that ends the ssh ends the box's hashing with it
        job.stream(box_argv(job.p.remote, b.ssh, command),
                   stdin=b"%d\n" % len(script) + script + json.dumps(manifest).encode(), env=None,
                   phase=lambda d, t: job.say("verifying", f"verifying {item.said} on {head} {_pct(d, t)}%", d, t,
                                              "bytes"))

    def _download(self, job: Job, item: Item, rel: str) -> str:
        """fetch-checkpoint `fetch` into MODELS_DIR (the download disk, same path in the gateway), phase
        "downloading N%". Returns the folder."""
        cfg = job.p.cfg()
        if not cfg.models_dir:
            raise StepFailed("MODELS_DIR is not set: the disk checkpoints are downloaded to (lb/.env, mounted into "
                             "the gateway at the same path) — set it, restart the gateway, then Retry")
        if not os.path.isdir(cfg.models_dir):
            raise StepFailed(f"MODELS_DIR {cfg.models_dir} is not mounted in the gateway: put docker-compose.fetch.yml "
                             f"in COMPOSE_FILE (lb/.env), restart the gateway, then Retry")
        dest = f"{cfg.models_dir.rstrip('/')}/{rel}"
        endpoint = cfg.hf_endpoint or HUB_URLS[item.source.hub]
        argv = [sys.executable, "-I", str(job.p.script), "fetch", "--repo", item.source.repo, "--revision",
                item.source.revision, "--dest", dest, "--endpoint", endpoint]
        if item.source.gated:
            argv.append("--gated")
        argv += file_args(item.source)
        env = _hub_env(cfg)
        job.say("downloading", f"downloading {item.said} 0%", force=True)
        job.stream(argv, stdin=None, env=env, phase=lambda d, t: job.say(
            "downloading", f"downloading {item.said} {_pct(d, t)}%", d, t, "bytes"))
        return dest

    def _stage(self, job: Job, head: str, src: str, dest: str, item: Item) -> None:
        """The download at `src` (in the gateway) carried onto the head's store at `dest`: fetch-checkpoint `push` run
        HERE, dialling the head over the gateway's own ssh words (`Remote.dial`) and streaming the BYTES on ssh's stdin
        — the script, then a tar of the folder — to `receive` on the box, which checks every file against the
        manifest and renames the copy into place. Phase "copying <item> to <head> N%" with done/total bytes, from the
        box's own progress lines (relayed by `push`).

        WHY NOT A PATH ON THE BOX: the box reading MODELS_DIR at the gateway's path needed the download disk mounted
        on every box at that path — a hidden requirement that failed live (2026-12-05: "... on <box> has no
        .verified: fetch it first (and check the download disk is mounted here at that path)"). The bytes go over the
        ssh the gateway already holds; no box shares a disk with it."""
        b = job.p.fleet().boxes[head]
        if not b.ssh:
            raise StepFailed(f"box {head} names no ssh: the gateway cannot copy the checkpoint onto it "
                             f"(boxes.{head}.ssh)")
        argv = [sys.executable, "-I", str(job.p.script), "push", "--src", src, "--dest", dest, "--repo",
                item.source.repo, "--revision", item.source.revision, "--", *box_dial(job.p.remote, b.ssh)]
        job.say("copying", f"copying {item.said} to {head} 0%", force=True)
        job.stream(argv, stdin=None, env=None,
                   phase=lambda d, t: job.say("copying", f"copying {item.said} to {head} {_pct(d, t)}%", d, t,
                                              "bytes"))


#: How long one build.sh call may take: a native engine build compiles its tree on the box (tens of minutes), a store
#: writes tens of GB through one disk. Past this it is killed and the job fails naming the step.
IMAGE_STEP_TIMEOUT_S = 4 * 3600.0
#: How often a long image step's phase is said again (its minutes).
RESAY_S = 15.0
#: How long a build's process group is given after SIGTERM before SIGKILL (`_end_group`).
GROUP_GRACE_S = 10.0
#: How long a group is given after SIGKILL (`_end_group`): the kernel ends a SIGKILLed process at once unless it is in
#: uninterruptible sleep, so a group alive past this is an error to name, not a wait to extend.
KILL_WAIT_S = 10.0
#: How often a running build looks at its job's cancel.
CANCEL_POLL_S = 0.5


def _group_alive(pgid: int) -> bool:
    """Does process group `pgid` still have a LIVE member (one not a zombie)? Read from /proc: the gateway's PID 1 reaps
    no orphans, so a dead member of an ended build stays a zombie in the group, and killpg(pgid, 0) would still find it."""
    return bool(_group_members(pgid))


def _group_members(pgid: int) -> list[int]:
    """The LIVE members (not zombies) of process group `pgid`, by pid (`_group_alive`)."""
    members = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", encoding="utf-8", errors="replace") as f:
                fields = f.read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[2]) == pgid and fields[0] != "Z":
            members.append(int(entry))
    return members


def _end_group(pgid: int, grace_s: float | None = None) -> None:
    """End EVERY process of a build's group (`bash build.sh` and its pipeline: tar, ssh, the `on` calls) — SIGTERM,
    then SIGKILL past `grace_s` — and return only once none is left alive. The box's `docker build` ends with its ssh:
    build.sh runs it on a connection of its own under a watcher that stops it once that connection is gone. A group
    still alive KILL_WAIT_S after SIGKILL is a StepFailed naming its pids: bounded, never a wait that hangs the job."""
    import signal
    for sig, wait_s in ((signal.SIGTERM, GROUP_GRACE_S if grace_s is None else grace_s), (signal.SIGKILL, KILL_WAIT_S)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            if not _group_alive(pgid):
                return
            time.sleep(0.05)
    alive = _group_members(pgid)
    if alive:                                           # (ended between the last look and this one: nothing to say)
        raise StepFailed(f"process group {pgid} still runs {KILL_WAIT_S:g} s after SIGKILL: pids "
                         f"{', '.join(map(str, alive))}")


def _unshared(words: list[str]) -> list[str]:
    """The gateway's ssh words with connection SHARING off (ControlMaster=no, ControlPath=none): a build's ssh is its
    own connection, so ending it ends the box's session — over a shared master the session's shell keeps its parent
    and build.sh's watcher on the box would never see the build's ssh go."""
    out, i = [], 0
    while i < len(words):
        if words[i] == "-o" and i + 1 < len(words) and words[i + 1].startswith("Control"):
            i += 2
            continue
        out.append(words[i])
        i += 1
    return out[:1] + ["-o", "ControlMaster=no", "-o", "ControlPath=none"] + out[1:]


#: THE BOX'S WATCH — deploy/images/build.sh WATCH word for word (tests pin the two equal): run after a command started
#: in the background on a box, it waits on that command (its output and exit status are the command's) while a watcher
#: beside it looks at the shell's CURRENT parent (/proc: the kernel reparents it the moment the session's sshd exits,
#: while a dead sshd not yet reaped still answers kill -0) and sends the command SIGTERM once it changed. Without a
#: pty a remote command is not signalled when its ssh dies, and a docker CLI stops its daemon's work only when it is
#: itself signalled: without this a load would load on after its ssh — a cancel, a timeout, a dead gateway — was gone.
BOX_WATCH = ('b=$!; exec 3<&-; p=$PPID; { while :; do read -r s </proc/$$/stat; s=${s##*) }; set -- $s; '
             '[ "$2" = "$p" ] || break; sleep 1; done; kill -TERM $b; } '
             '</dev/null >/dev/null 2>&1 & w=$!; wait $b; r=$?; kill $w 2>/dev/null; exit $r')


def watched(command: str) -> str:
    """`command` as a box's shell runs it, stopped once its ssh session is gone (build.sh `watched`): in the background,
    its stdin handed on through fd 3 (a background command's stdin is otherwise /dev/null — dash applies that before a
    plain `<&0`), then BOX_WATCH."""
    return f"exec 3<&0; {command} <&3 3<&- & {BOX_WATCH}"


def box_dial(remote: Remote, ssh: str) -> list[str]:
    """The gateway's ssh words to `ssh` on a connection of ITS OWN (`_unshared`), `--` and the target, no command: for
    a program that adds a watched box command itself (fetch-checkpoint `push`, whose `held` / `receive` it watches with
    this same line). Unshared because the watch looks for its session's sshd to go, and a shared master's sshd stays."""
    return [*_unshared(remote.options()), "--", ssh]


def box_argv(remote: Remote, ssh: str, command: str) -> list[str]:
    """`command` on the box at `ssh` the way build.sh runs its box commands: watched, on a connection of its own — so
    killing the client (a cancel, a timeout, a dead gateway) stops the command on the box. A fresh login each, so only
    for job steps (a load, a send, a verify, a copy), never a poll."""
    return [*box_dial(remote, ssh), watched(command)]
#: The bytes one read of a send moves.
CHUNK = 4 * 2 ** 20


class ImageStep:
    """The image step (see the module)."""

    name = "image"
    #: The clock a long step's minutes are read from (a test sets its own).
    clock = staticmethod(time.monotonic)

    def needed(self, job: Job) -> bool:
        return True                      # asked every time: a box's docker may have lost the image since the drop

    def run(self, job: Job) -> None:
        from vllm_lb import placement, recipes
        from vllm_lb.inventory import inventory_of
        api, fleet = job.p.api, job.p.fleet()
        recipe = recipes.library()[job.state["recipe"]]
        target = recipe.targets[job.state["target"]]
        boxes = list(job.state["boxes"])
        head = boxes[0]
        engine, build = recipe.engine_of(target), recipe.build_of(target)
        accelerator = _accelerator(target)
        done: set[tuple[str, str]] = set()
        for _ in range(2 + len(boxes)):
            job.say("checking", f"checking the image on {', '.join(boxes)}", force=True)
            why = api.look_at(recipe, target, boxes)
            if why:
                raise StepFailed(why)
            steps = placement.image_steps(recipe, target, boxes, fleet=fleet, inventory=inventory_of(job.p.cfg()),
                                          pins_dir=api.pins_dir)
            if not steps:
                return
            stuck = [s for s in steps if s.get("refused") or s["phase"] == placement.INVENTORY]
            if stuck:
                raise StepFailed("; ".join(s.get("refused") or s["why"] for s in stuck))
            s = steps[0]
            if (s["phase"], s["box"]) in done:
                raise StepFailed(f"{s['phase']} on {s['box']} ran and the box still lacks the image: {s['why']}")
            done.add((s["phase"], s["box"]))
            images = store_dir(fleet, head, "images")
            if s["phase"] == placement.BUILD:
                busy = [h for h in job.p.holders(head) if h != job.name]
                if busy:
                    job.past(placement.build_held(head, busy))
                self._build_sh(job, "preparing", "preparing " + head, engine, build, accelerator, "remote", fleet.boxes[head].ssh)
                self._build_sh(job, "storing", f"storing the image in {head}'s images store", engine, build, accelerator,
                               "store", fleet.boxes[head].ssh, images)
            elif s["phase"] == placement.STORE:
                # on the head, or on the fleet box the image is sent from (placement `_fleet_source`)
                at = s["box"]
                self._build_sh(job, "storing", f"storing the image in {at}'s images store", engine, build, accelerator,
                               "store", fleet.boxes[at].ssh, store_dir(fleet, at, "images"))
            elif s["phase"] == placement.LOAD:
                self._load(job, head, s["path"])
            else:
                for one in [x for x in steps if x["phase"] == placement.SEND]:
                    self._send(job, one.get("from", head), one["box"], one["path"], one["bytes"])
                    done.add((placement.SEND, one["box"]))
        raise StepFailed(f"the image still does not reach every box of {', '.join(boxes)} after building, storing "
                         f"and sending it")

    def _ssh(self, job: Job, box: str, command: str) -> list[str]:
        """The gateway's ssh running `command` on `box` as build.sh runs its box commands: on a connection of its own
        (`_unshared`), `watched` — so the box's command ends with this ssh, whatever ends it."""
        b = job.p.fleet().boxes[box]
        if not b.ssh:
            raise StepFailed(f"box {box} names no ssh: the gateway cannot reach it (boxes.{box}.ssh)")
        return box_argv(job.p.remote, b.ssh, command)

    def _build_sh(self, job: Job, phase: str, said: str, engine: str, build: str, accelerator: str, action: str,
                  *args: str) -> None:
        """build.sh from the gateway image over the gateway's ssh (BOX_SSH), its phase re-said with its minutes.

        A CANCEL OR A TIMEOUT ENDS THE WHOLE BUILD, not only `bash build.sh`: build.sh runs in a session (process group)
        of its own, and on either — or once bash has ended at all — the group is ended (`_end_group`: tar, ssh, every
        `on` call) and this returns only after none of it is alive. The job's thread is still running until then, so
        its head stays held (`preparing`: `Provisioner.release` lets it go when the thread ends), never free while a
        build runs on it (R7). On the box, the build's ssh is its own connection (`_unshared`), under which build.sh
        stops `docker build` when that connection ends — the docker CLI stops the BuildKit build when it is signalled,
        not when its ssh goes (no pty: no SIGHUP)."""
        words = _unshared(job.p.remote.options())
        bad = [w for w in words if not w or any(c.isspace() for c in w)]
        if bad:
            raise StepFailed(f"build.sh takes the ssh command word by word, and {bad!r} holds a space")
        argv = ["bash", str(Path(job.p.api.pins_dir) / "build.sh"), engine, build, accelerator, action, *args]
        job.say(phase, f"{said} · 0 min", force=True)
        rc, out = self._supervised(job, argv, f"build.sh {action}", env={**os.environ, "BOX_SSH": " ".join(words)},
                                   tick=lambda elapsed: job.say(phase, f"{said} · {int(elapsed // 60)} min", force=True))
        if rc != 0:
            lines = out.decode("utf-8", "replace").strip().splitlines()
            raise StepFailed(f"build.sh {action} {' '.join(args)} exited {rc}: {lines[-1] if lines else 'no output'}")

    def _supervised(self, job: Job, argv: list[str], what: str, *, env: dict | None = None,
                    tick: Callable[[float], None] | None = None) -> tuple[int, bytes]:
        """Run `argv` (a build.sh call, an ssh to a box) in a process group of its own and answer (exit status, its
        output, stderr folded in). A cancel or IMAGE_STEP_TIMEOUT_S ends the WHOLE group (`_end_group`), and so does
        its end: nothing of it outlives this call, so the job's thread — and with it the head's hold (`preparing`) —
        ends only after it. `tick(elapsed)` is called every RESAY_S while it runs (the phase's minutes). A box's command
        ends with its ssh (`_ssh`: watched, unshared)."""
        started = self.clock()
        try:
            job.proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            raise StepFailed(f"{what} could not run: {exc}") from None
        proc = job.proc
        out: list[bytes] = []                           # its output, read aside so the minutes below keep being said
        reader = threading.Thread(target=lambda: out.append(proc.stdout.read()), daemon=True)
        reader.start()
        timed_out = False
        said_at = time.monotonic()
        try:
            while True:
                try:
                    rc = proc.wait(timeout=min(CANCEL_POLL_S, RESAY_S))   # neither a cancel nor a minute waits on the other
                    break
                except subprocess.TimeoutExpired:
                    pass
                if job.cancelled.is_set():
                    break
                elapsed = self.clock() - started
                if elapsed > IMAGE_STEP_TIMEOUT_S:
                    timed_out = True
                    break
                if tick is not None and time.monotonic() - said_at >= RESAY_S:
                    said_at = time.monotonic()
                    tick(elapsed)
        finally:
            # Whatever ended the wait — it ended, a cancel, the timeout, an error here — nothing of it outlives this
            # call: its group is ended and its head reaped before the job's boxes can be let go.
            _end_group(proc.pid)
            rc = proc.wait()
            reader.join(5)
            job.proc = None
        if timed_out:
            raise StepFailed(f"{what} ran past {IMAGE_STEP_TIMEOUT_S / 3600:g} h")
        if job.cancelled.is_set():
            raise StepFailed("cancelled")
        return rc, b"".join(out)

    def _load(self, job: Job, head: str, path: str) -> None:
        """The head's docker loads the archive its own images store keeps."""
        job.say("loading", f"loading the image into {head} from its images store", force=True)
        rc, out = self._supervised(job, self._ssh(job, head, f"docker load -i {on_box(path + '/image.tar')}"),
                                   f"docker load on {head}")
        if rc != 0:
            err = out.decode("utf-8", "replace").strip().splitlines()
            raise StepFailed(f"docker load on {head} exited {rc}: {err[-1] if err else 'no output'}")

    def _send(self, job: Job, head: str, box: str, path: str, size: int | None) -> None:
        """The head's stored archive into `box`'s docker (see the module), its GiB said as they go."""
        # Both ssh links in ONE process group of their own, ended whole on a cancel or past IMAGE_STEP_TIMEOUT_S (the
        # guard below: the pump blocks on reads and writes, so it cannot look) and once both have ended — and each box's
        # command ends with its ssh (`_ssh`: watched, unshared). As `_supervised`, for two processes and a pump.
        src = subprocess.Popen(self._ssh(job, head, f"cat {on_box(path + '/image.tar')}"),
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               process_group=0)        # a group of its own in this session: the receiving end joins it
        group = src.pid
        try:
            dst = subprocess.Popen(self._ssh(job, box, "docker load"), stdin=subprocess.PIPE,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, process_group=group)
        except OSError as exc:
            _end_group(group)
            src.wait()
            raise StepFailed(f"sending the image to {box}: ssh could not run: {exc}") from None
        job.proc = src
        over, timed_out = threading.Event(), threading.Event()

        def guard():
            started = time.monotonic()
            while not over.wait(CANCEL_POLL_S):
                if job.cancelled.is_set() or time.monotonic() - started > IMAGE_STEP_TIMEOUT_S:
                    if not job.cancelled.is_set():
                        timed_out.set()
                    _end_group(group)
                    return
        guarding = threading.Thread(target=guard, name=f"send-guard-{box}", daemon=True)
        guarding.start()
        total = size if isinstance(size, int) and size > 0 else None
        sent = 0

        def say(force=False):
            of = f"/{total / 2 ** 30:.1f}" if total else ""
            job.say("sending", f"sending the image to {box} {sent / 2 ** 30:.1f}{of} GiB", sent, total, "bytes",
                    force=force)
        try:
            say(True)
            try:
                while True:
                    chunk = src.stdout.read(CHUNK)
                    if not chunk:
                        break
                    dst.stdin.write(chunk)
                    sent += len(chunk)
                    say()
                dst.stdin.close()
            except (OSError, ValueError):     # the receiving end closed (or was ended): its exit says why, below
                src.kill()                    # and the reading end, which would block on a pipe nobody reads
            src_rc, dst_rc = src.wait(), dst.wait()       # the box's load finishing, still under the guard
        finally:
            over.set()
            guarding.join()
            if src.poll() is None or dst.poll() is None:   # left running by an error here: never outliving the call
                _end_group(group)
                src.wait()
                dst.wait()
            job.proc = None
        if timed_out.is_set():
            raise StepFailed(f"sending the image to {box} ran past {IMAGE_STEP_TIMEOUT_S / 3600:g} h")
        if job.cancelled.is_set():
            raise StepFailed("cancelled")
        for rc, proc, where in ((src_rc, src, f"reading the archive on {head}"), (dst_rc, dst, f"docker load on {box}")):
            if rc != 0:
                err = proc.stderr.read().decode("utf-8", "replace").strip().splitlines()
                raise StepFailed(f"sending the image to {box}: {where} exited {rc}: {err[-1] if err else 'no output'}")
        say(True)


def _accelerator(target) -> str:
    from vllm_lb.hardware import types
    return types()[target.type].accelerator.key


#: The steps a job runs, in order: the checkpoints (the longest wait), then the image.
STEPS = (ModelStep(), ImageStep())


class Provisioner:
    """Every server's provisioning job over one gateway (`api`: its ServersApi — the run, the fleet, the switch).

    `start` writes a job and runs it; `tick` resumes a running job that has no thread (a restart); `retry` runs a
    failed one again; `cancel` stops one (its server binned); `phase` is what the board says for it."""

    def __init__(self, api, *, script: Path = FETCH_SCRIPT, steps=STEPS, remote: Remote | None = None) -> None:
        self.api, self.script, self.steps = api, Path(script), tuple(steps)
        self._remote = remote
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        #: box → standard paths provisioning saw whole in that box's store (`seen`): what the board's placement reads
        #: before the job has asked the box again.
        self._seen: dict[str, set[str]] = {}

    # ── the gateway it runs in ───────────────────────────────────────────────────────────────────────────────────

    def cfg(self):
        return self.api.run.cfg

    def fleet(self):
        return self.api.run.cfg.fleet

    def catalog(self):
        return self.api.proxy.catalog

    @property
    def remote(self) -> Remote:
        if self._remote is None:
            cfg = self.cfg()
            self._remote = Remote(key_path=cfg.cluster_ssh_key, known_hosts=cfg.cluster_known_hosts)
        return self._remote

    def holders(self, box: str) -> list[str]:
        return self.api.run.holders(box)

    def prepare_problem(self, box: str, name: str) -> str:
        return self.api.run.prepare_problem(box, name)

    def changed(self) -> None:
        self.api.proxy.hub.notify_change()

    def record(self, box: str, rel: str) -> None:
        with self.lock:
            self._seen.setdefault(box, set()).add(rel)

    def seen(self, box: str, rel: str) -> bool:
        """Did provisioning see `rel` whole in `box`'s store (this process)?"""
        with self.lock:
            return rel in self._seen.get(box, set())

    # ── state on disk ────────────────────────────────────────────────────────────────────────────────────────────

    def path(self, name: str) -> str:
        return os.path.join(self.api._state_dir(name), JOB_FILE)

    def read(self, name: str) -> dict | None:
        try:
            with open(self.path(name), encoding="utf-8") as f:
                raw = json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            return {"server": name, "state": FAILED, "error": f"{self.path(name)} cannot be read ({exc})"}
        return raw if isinstance(raw, dict) else None

    def save(self, name: str, state: dict) -> None:
        """Server `name`'s job file, for the NEW job a start or a retry is about to run — written outright: the
        cancelled-job guard is the job's own (Job.save), so an old job cancelled under a reused name never holds back
        the new one's state."""
        write_json(self.path(name), state)

    # ── the jobs ─────────────────────────────────────────────────────────────────────────────────────────────────

    def start(self, name: str, *, recipe: str, target: str, boxes: list[str], settings: dict | None,
              anyway: bool = False) -> None:
        """A new job for server `name` (just written to the fleet file), run at once. `anyway`: the operator's "start it
        anyway" (inform.py) — a step beside a server holding the box warns on the job instead of failing it."""
        state = {"server": name, "recipe": recipe, "target": target, "boxes": list(boxes), "settings": settings,
                 "anyway": anyway, "warnings": [], "asked_at": time.time(),   # its start: pending order (lb_window)
                 "state": RUNNING, "step": None, "phase": {"name": "preparing", "said": "preparing"}, "error": ""}
        self.save(name, state)
        self._run(name, state)

    def _run(self, name: str, state: dict) -> None:
        with self.lock:
            job = self.jobs.get(name)
            if job is not None and job.thread is not None and job.thread.is_alive():
                return
            job = self.jobs[name] = Job(self, name, state)
            self.api.run.preparing.add(name)
            job.thread = threading.Thread(target=job.run, name=f"provision-{name}", daemon=True)
            job.thread.start()

    def release(self, name: str) -> None:
        """A job's thread ended: its server holds its boxes again only by its own wish."""
        job = self.jobs.get(name)
        if job is None or job.state.get("state") != RUNNING or job.cancelled.is_set():
            self.api.run.preparing.discard(name)

    def done(self, job: Job) -> None:
        """Every step passed: the server switched up through the switch's own path, the job marked done."""
        with self.api.run.lock:
            if job.cancelled.is_set():
                return
            self.api.run.preparing.discard(job.name)
            status, body = self.api.switch_up(job.name, job.state)
            if status != 202:
                raise StepFailed(f"its checkpoints are in place, but its start was refused: "
                                 f"{(body or {}).get('error', {}).get('message', body)}")
            job.state.update(state=DONE, error="")
            job.state["phase"] = {"name": "starting", "said": "starting"}
            job.save()
        log.info("[provision] %s provisioned and switched up", job.name)
        self.changed()

    def tick(self) -> None:
        """After every cluster tick: a RUNNING job with no live thread — this process restarted under it — resumed."""
        for c in list(self.api.run.cfg.clusters):
            state = self.read(c.name)
            if state is not None and state.get("state") == RUNNING:
                job = self.jobs.get(c.name)
                if job is None or job.thread is None or not job.thread.is_alive():
                    log.info("[provision] %s: resuming its provisioning", c.name)
                    self._run(c.name, state)

    def retry(self, name: str) -> bool:
        """Run server `name`'s FAILED job again (False when it has none)."""
        state = self.read(name)
        if state is None or state.get("state") != FAILED:
            return False
        state.update(state=RUNNING, error="", phase={"name": "preparing", "said": "preparing"})
        self.save(name, state)
        self._run(name, state)
        self.changed()
        return True

    def cancel(self, name: str) -> None:
        """Stop server `name`'s job (its server is being removed): the running fetch or build is terminated. Its boxes
        stay held (`preparing`) while its thread still runs — a build's thread ends only once the build's whole process
        group has (`ImageStep._build_sh`), and `release` lets them go then; never free while something of it runs."""
        job = self.jobs.get(name)
        if job is None:
            return
        job.cancel()
        if job.thread is None or not job.thread.is_alive():
            self.api.run.preparing.discard(name)

    def stop(self, name: str) -> None:
        """Server `name` STOPPED by the operator while its job runs (a plain Stop: its switch off): the job is
        cancelled and marked `stopped` on disk, so it never switches the server up after the Stop and no tick — nor a
        restart — resumes it. Under the run's lock, as `done`'s switch-up: a Stop and a finishing job never cross. A
        failed or finished job is left as it is. `cancelled` is set and `stopped` written under the job's own lock
        (Job.save): a phase write the job's thread already checked lands first, and `stopped` overwrites it — never the
        other way round (review r25: a RUNNING written after `stopped` let the next tick resume the stopped job). The
        lock, not joining the thread: the thread may sit in a step that takes a while to notice (a build, an ssh), and
        the operator's Stop must not wait on it. Its boxes, as on a cancel, stay held while the job's thread runs."""
        with self.api.run.lock:
            state = self.read(name)
            if state is None or state.get("state") != RUNNING:
                return
            state.update(state=STOPPED, error="", phase={"name": "stopped", "said": "stopped before it was ready"})
            job = self.jobs.get(name)
            if job is None:
                write_json(self.path(name), state)
            else:
                with job.lock:
                    job.cancelled.set()
                    write_json(self.path(name), state)
                job.cancel()
            if job is None or job.thread is None or not job.thread.is_alive():
                self.api.run.preparing.discard(name)    # else `release`, once the thread (a build's group) has ended
        log.info("[provision] %s stopped while being provisioned: its job is cancelled", name)
        self.changed()

    def restart(self, name: str) -> tuple[int, dict] | None:
        """A Start of server `name` whose job was stopped or failed: PLANNED AGAIN — the job runs from the top (the
        head asked first, only what is missing fetched), then switches it up — (202, body). None when its server has
        no such job (the Start is the switch's own). 409 while the stopped job's thread is still winding down."""
        state = self.read(name)
        if state is None or state.get("state") not in (STOPPED, FAILED):
            return None
        job = self.jobs.get(name)
        if job is not None and job.thread is not None and job.thread.is_alive():
            return 409, {"error": {"type": "provisioning_stopping", "message": (
                f"{name}'s provisioning is still stopping (its fetch is being ended): Start it again in a moment")}}
        state.update(state=RUNNING, step=None, error="", phase={"name": "preparing", "said": "preparing"})
        write_json(self.path(name), state)
        self._run(name, state)
        self.changed()
        return 202, {"server": name, "provisioning": True}

    def phase(self, name: str) -> dict | None:
        """The board's phase for server `name` while it is provisioned or after its provisioning failed; None once
        done (its view speaks from then on) or when it never needed any."""
        job = self.jobs.get(name)
        if job is not None and job.cancelled.is_set():
            job = None                                  # a cancelled job's memory is not its state: the file is
        state = job.state if job is not None else self.read(name)
        if state is None or state.get("state") in (DONE, STOPPED):
            return None
        return (job or Job(self, name, state)).phase()

    def pending(self, name: str) -> bool:
        """Is server `name` still being provisioned (or failed doing so) — not switched up yet?"""
        state = self.read(name)
        return state is not None and state.get("state") in (RUNNING, FAILED)
