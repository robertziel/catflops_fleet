"""STORES — where a box keeps what a server is provisioned with, and whether an item is there (operator, 2026-12-03:
"define where models and images are stored; if in same place as on the other box, then image or model is already there,
software will detect that and not download another one").

A STORE is a directory a box sees: `boxes.<b>.storage.<kind>` in the fleet file (kind `models` or `images`), written as
THAT box sees it (absolute, or `~/…` — the box's home, expanded only on the box). Two boxes whose store dirs are one
drive (one exports it, the other mounts it) see one store; nothing declares that, and nothing marks it: an item has
ONE STANDARD PATH inside a store (models: `hub/models--<org>--<name>/snapshots/<rev>`, catalog.ModelSource.hub_path),
so an item present at its standard path in the store a box sees is present for that box — and a box that does not see
it there lacks it. Folders anywhere else are never guessed at.

PRESENT = THE STANDARD PATH EXISTS AND VERIFIES: the item's folder holds `.verified` (written last, after every file
matched its manifest, before the rename into place — lb/cluster/fetch-checkpoint) and that stamp names what is wanted
(`marker_problem`: for a model its repo and revision). A stamp naming something else, or one that cannot be read, is
NOT present, and the reason names the difference — never read as present, never fetched over silently.

PRESENCE IS ASKED OF THE BOX (`probe` for existence, `markers` for the stamps): one ssh call per box naming every path
it is asked about, answered by the box's own shell. An ssh failure is raised naming the box — never read as "absent",
so an unreachable box is never sent a second copy of something it may hold.

IMAGES (operator ruling 2026-12-03: "Image can be separate defined by our standards"). Every box runs an image out of
its OWN docker — Docker runs nothing from a shared dir — so an image is PER BOX, judged by the docker id of its tag. The
head box also keeps the image's ARCHIVE in its images store at the image's standard path,

  <images>/<engine>/<build>/<ref>/image.tar + .verified      ref = the git blob id of the image's pin file

(`image_item`; deploy/images/build.sh `store` writes it, `.verified` last: {kind, tag, ref, id, bytes}), the one copy
every other box's docker is sent from (provision.py `ImageStep`). The question asked of a box for images is richer than
`test -e` — the `.verified` line, docker's id and size of the tag, how full the disks are — so it is box-setup's
read-only `stock` verb (`Remote.stock`, over the same ssh) for docker and the disks, the stamp read by `markers` and
judged by `marker_problem` like a model's (`Prober`, `judge`: a stamp that does not name this tag and ref is ABSENT), and kept per box as state (`Inventory`, lb/state/inventory/<box>.json)
for placement to read between drops. A box that does not answer is UNKNOWN, never absent.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from vllm_lb import atomic
from vllm_lb.causes import Why
from vllm_lb.cluster_exec import CONTROL_DIR, LINKS, ERROR_MAX_CHARS, ssh_argv, ssh_options

#: The kinds of store a box may state (`fleet.Storage`).
KINDS = ("models", "images")


class StoreUnreachable(RuntimeError):
    """A box could not be asked what its store holds — said with the box's name, never read as absent."""


class StoreMissing(ValueError):
    """A box that states no store folders: a ValueError (every caller's), its message a causes.Why of kind no_store —
    the board's "Where files are kept" is where it is set (`args[0]` keeps the kind)."""


def store_dir(fleet, box: str, kind: str) -> str:
    """Box `box`'s store of `kind` as that box sees it — or ValueError naming the fleet key to set."""
    if kind not in KINDS:
        raise ValueError(f"no store kind {kind!r}: the kinds are {', '.join(KINDS)}")
    b = fleet.boxes.get(box)
    if b is None:
        raise ValueError(f"no box {box!r} in the fleet file")
    if b.storage is None:
        raise StoreMissing(Why(f"box {box} states no store: set boxes.{box}.storage.{kind} in the fleet file", "no_store"))
    return getattr(b.storage, kind)


#: The stamp an item's folder holds once whole (lb/cluster/fetch-checkpoint VERIFIED).
VERIFIED = ".verified"
#: The most of a stamp a box is asked to send: a stamp is one short JSON line.
MARKER_MAX_BYTES = 65536


def marker_problem(text: str | None, expect: dict) -> str:
    """Why stamp `text` (a `.verified`'s content; None: there is none) does not say it holds `expect` — "" when every
    key of `expect` is in it with an equal value."""
    if text is None:
        return f"no {VERIFIED}"
    try:
        said = json.loads(text)
    except ValueError:
        return f"its {VERIFIED} is unreadable (not JSON)"
    if not isinstance(said, dict):
        return f"its {VERIFIED} is unreadable (not an object)"
    for key, want in expect.items():
        if said.get(key) != want:
            return f"its {VERIFIED} names {key} {str(said.get(key))[:64]!r}, not {want!r}"
    return ""


def on_box(path: str) -> str:
    """`path` as the box's shell must be handed it: quoted, with a leading `~/` left for the box to expand."""
    if path == "~" or path.startswith("~/"):
        return '"$HOME"' + shlex.quote(path[1:]) if len(path) > 1 else '"$HOME"'
    return shlex.quote(path)


def _fresh(path: str) -> str:
    """Shell words that OPEN every directory from the root (or the box's home, for `~/…`) down to `path`, one at a
    time, before a store question looks `path`'s child up. WHY: a box whose store is another box's drive over NFS
    caches lookups — a name it asked for before it existed stays "absent" (a negative dentry) until the parent
    directory's cached attributes expire (acdirmin/acdirmax, a mount option: 30-60 s by default, any value an operator
    set). 2026-12-05 a member box missed a `.verified` the head had stamped seconds before, and a Retry later passed.
    Opening a directory is close-to-open revalidated by the Linux NFS client (fs/nfs/dir.c nfs_lookup_verify_inode:
    a directory looked up with LOOKUP_OPEN is forced to a GETATTR unless the mount says `nocto`); its new change
    attribute no longer matches the negative child's verifier, so the child is looked up on the server again. Top
    down, one `ls` each: a stale component can only be refreshed after its parent was. Not verified against a real
    NFS server here (tests model the cache: tests/test_provision_fetch.py NFS_PRELUDE); a `nocto` mount defeats it."""
    parts = [p for p in path.split("/") if p]
    home = path == "~" or path.startswith("~/")
    if home:
        parts = parts[1:]
    out, at = [], "~" if home else ""
    out.append(on_box("~") if home else "/")
    for p in parts:
        at = f"{at}/{p}"
        out.append(on_box(at))
    return "".join(f"ls -a -- {d} >/dev/null 2>&1; " for d in out)


class Remote:
    """How the gateway reaches a box for a store question (cluster_exec.ssh_argv: the gateway's key, known hosts and
    shared connection)."""

    def __init__(self, *, key_path: str, known_hosts: str, ssh_bin: str = "ssh", control_dir: str = CONTROL_DIR,
                 timeout_s: float = 30.0) -> None:
        self.key_path, self.known_hosts, self.ssh_bin = key_path, known_hosts, ssh_bin
        self.control_dir, self.timeout_s = control_dir, timeout_s

    def argv(self, ssh: str, command: str) -> list[str]:
        return ssh_argv(self.ssh_bin, self.key_path, self.known_hosts, self.control_dir, ssh, command)

    def dial(self, ssh: str) -> list[str]:
        """`argv` without its command: the words a program that adds the box's command itself is handed
        (fetch-checkpoint `push`). The same ssh command line, `--` before the target."""
        return [*self.options(), "--", ssh]

    def options(self) -> list[str]:
        """The ssh words without a target (build.sh's BOX_SSH: it adds `-- <box> <command>` itself)."""
        return ssh_options(self.ssh_bin, self.key_path, self.known_hosts, self.control_dir)

    def _ask(self, box: str, ssh: str | None, command: str, n: int) -> list[str]:
        """`command` run in box `box`'s shell — its `n` stdout lines; StoreUnreachable naming the box when it cannot
        be asked (no ssh in the fleet file, a refused connection, a timeout, an answer of another length)."""
        if not ssh:
            raise StoreUnreachable(f"box {box} names no ssh: the gateway cannot ask what its store holds "
                                   f"(boxes.{box}.ssh)")
        try:
            proc = LINKS.run(self.argv(ssh, command), stdin=subprocess.DEVNULL, capture_output=True,
                                  timeout=self.timeout_s)
        except subprocess.TimeoutExpired:
            raise StoreUnreachable(f"box {box} did not answer within {self.timeout_s:g} s") from None
        except OSError as exc:
            raise StoreUnreachable(f"box {box}: {type(exc).__name__}: {exc}"[:ERROR_MAX_CHARS]) from None
        said = proc.stdout.decode("utf-8", "replace").splitlines()
        if proc.returncode != 0 or len(said) != n:
            err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
            raise StoreUnreachable(f"box {box} could not be asked about its store: ssh exit {proc.returncode}: "
                                   f"{err[-1] if err else json.dumps(said[:4])}"[:ERROR_MAX_CHARS])
        return said

    def probe(self, box: str, ssh: str | None, paths: list[str]) -> dict[str, bool]:
        """Does each of `paths` (as box `box` sees them) exist there — ONE ssh call (`_ask`); its ancestors opened
        first (`_fresh`), so a shared mount's lookup cache cannot answer for the server."""
        if not paths:
            return {}
        said = self._ask(box, ssh, "; ".join(
            f"{_fresh(p.rstrip('/').rsplit('/', 1)[0] or '/')}if test -e {on_box(p)}; then echo 1; else echo 0; fi"
            for p in paths), len(paths))
        if not set(said) <= {"0", "1"}:
            raise StoreUnreachable(f"box {box} could not be asked about its store: {json.dumps(said[:4])}"
                                   [:ERROR_MAX_CHARS])
        return {p: s == "1" for p, s in zip(paths, said)}

    def markers(self, box: str, ssh: str | None, dirs: list[str]) -> dict[str, str | None]:
        """Each of `dirs`' `.verified` (as box `box` sees them): its text, None where there is none — ONE ssh call
        (`_ask`); each stamp sent base64, so no content can break the one-line-per-dir answer."""
        if not dirs:
            return {}
        command = "; ".join(
            f"{_fresh(d.rstrip('/'))}if test -f {on_box(d.rstrip('/') + '/' + VERIFIED)}; then printf '1 '; "
            f"head -c {MARKER_MAX_BYTES} {on_box(d.rstrip('/') + '/' + VERIFIED)} | base64 | tr -d '\\n'; echo; "
            f"else echo 0; fi" for d in dirs)
        out: dict[str, str | None] = {}
        for d, line in zip(dirs, self._ask(box, ssh, command, len(dirs))):
            flag, _, b64 = line.partition(" ")
            if flag == "0" and not b64:
                out[d] = None
                continue
            try:
                if flag != "1":
                    raise ValueError(flag)
                out[d] = base64.b64decode(b64, validate=True).decode("utf-8", "replace")
            except (binascii.Error, ValueError):
                raise StoreUnreachable(f"box {box} could not be asked about its store: {line[:80]!r}"
                                       [:ERROR_MAX_CHARS]) from None
        return out

    def stock(self, box: str, ssh: str | None, *, tags: list[str], disks: list[str]) -> dict:
        """box-setup's read-only `stock` verb at box `box` (see the module): docker's id and size of each tag, docker's
        root, and the disk % under each dir. StoreUnreachable naming the box when it cannot be asked."""
        from vllm_lb import box_setup
        if not ssh:
            raise StoreUnreachable(f"box {box} names no ssh: the gateway cannot ask what it holds (boxes.{box}.ssh)")
        reply, why = box_setup.call(self.ssh_bin, self.key_path, self.known_hosts, self.control_dir,
                                    box_setup.SCRIPT, ssh, ["stock"],
                                    {"BOX_STOCK_TAGS": " ".join(tags), "BOX_DISK_DIRS": ":".join(disks)},
                                    self.timeout_s)
        if reply is None or why:
            raise StoreUnreachable(f"box {box} did not answer over {ssh}: {why}"[:ERROR_MAX_CHARS])
        return reply


#: The image item kind.
IMAGE = "image"
#: What a presence can be: found and verified; not there (or not verifying, said why); not known (the box did not
#: answer, or was never asked).
PRESENT, ABSENT, UNKNOWN = "present", "absent", "unknown"
#: A MODEL's folder found at its standard path with no `.verified` (Phase A F2, 2026-12-04: a hand `hf download` into
#: the store's hub leaves exactly that) — verified IN PLACE (fetch-checkpoint `fetch --verify-only`) and stamped, never
#: downloaded again; and one whose `.verified` names another checkpoint — refused naming the folder, never fetched over.
UNSTAMPED, FOREIGN = "unstamped", "foreign"
#: The model item kind (its store kind).
MODEL = "models"
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class Item:
    """One thing a store holds, at its ONE standard path `rel` under the store root of its `kind`. `expect`: what its
    `.verified` line must say (each key, equal). `label`: how a refusal names it."""

    kind: str
    rel: str
    expect: Mapping[str, str]
    label: str

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.rel}"


def model_item(source) -> Item:
    """Checkpoint `source` (catalog.ModelSource) as a models store holds it: at its standard path, its `.verified`
    naming its repo and revision — and, for a source naming `files`, exactly those (`only`); a whole source expects NO
    `only`, so a folder fetched for one quant of a repository is never taken for the whole of it, nor for another quant."""
    return Item(MODEL, source.hub_path, MappingProxyType({
        "repo": source.repo, "revision": source.revision, "only": list(source.files) if source.files else None}),
        source.key)


def staged_item(rel: str) -> Item:
    """A checkpoint STAGED BY HAND for a one-box recipe node (the fleet's `checkpoints.<id>`), at `rel` in its box's
    models store — the folder the node mounts. It carries no stamp to check (nobody fetched it): a folder there is
    there (UNSTAMPED reads as there), and its absence is said by path."""
    return Item(MODEL, rel, MappingProxyType({}), f"checkpoint {rel}")


def probe_models(remote: "Remote", fleet, box: str, items, clock=time.time) -> "BoxReport":
    """WHAT BOX `box`'s MODELS STORE HOLDS of `items` (model_item), asked now — whether each standard path is there
    (`Remote.probe`) and its stamp (`Remote.markers`): PRESENT, UNSTAMPED, FOREIGN (a stamp naming something else, why
    naming it) or ABSENT. A box that cannot be asked is a report with `why` and every item UNKNOWN, never absent."""
    now = clock()
    b = fleet.boxes[box]
    try:
        root = store_dir(fleet, box, MODEL).rstrip("/")
    except ValueError as exc:
        return BoxReport(box, now, "", {i.key: Presence(box, i.key, ABSENT, None, why=str(exc)) for i in items})
    paths = {i.key: f"{root}/{i.rel}" for i in items}
    try:
        there = remote.probe(box, b.ssh, list(paths.values()))
        stamps = remote.markers(box, b.ssh, [p for p in paths.values() if there[p]])
    except StoreUnreachable as exc:
        return BoxReport(box, now, str(exc), {i.key: Presence(box, i.key, UNKNOWN, paths[i.key], why=str(exc))
                                              for i in items})
    out = {}
    for i in items:
        path = paths[i.key]
        if not there[path]:
            out[i.key] = Presence(box, i.key, ABSENT, path, why=f"{box} has no {i.label} at {path}")
        elif stamps[path] is None:
            out[i.key] = Presence(box, i.key, UNSTAMPED, path, why=f"{path} on {box} is there without {VERIFIED}")
        else:
            problem = marker_problem(stamps[path], dict(i.expect))
            out[i.key] = (Presence(box, i.key, FOREIGN, path, why=f"{box} holds something else at {path}: {problem}")
                          if problem else Presence(box, i.key, PRESENT, path, json.loads(stamps[path])))
    return BoxReport(box, now, "", out)


def survey_models(remote: "Remote", inventory: "Inventory", fleet, box: str) -> "BoxReport":
    """THE STORE SURVEY of box `box` (box_setup.BoxSetup calls it after every contact that reached the box): every
    checkpoint the library states a source for, asked at its standard path in the box's models store (`probe_models`)
    and recorded — so placement's plan says `verify` for a copy already there, nothing for a stamped one, before any
    drop (Phase A F2). A box that states no models store is not asked."""
    from vllm_lb.catalog import library_sources
    b = fleet.boxes[box]
    if b.storage is None or not b.ssh:
        return BoxReport(box, time.time(), "")
    seen: dict = {}
    for s in library_sources().values():
        for x in (s.weights, s.draft, *(s.variants or {}).values()):
            if x is not None:
                seen.setdefault(x.key, model_item(x))
    report = probe_models(remote, fleet, box, list(seen.values()))
    inventory.record(report)
    return report


def pin_ref(pins_dir: str | Path, engine: str, build: str, accelerator: str) -> str:
    """THE REF an image built from this pin is kept under: the pin file's git blob id (`git hash-object`; sha1 over
    "blob <size>\\0" and its bytes) — deploy/images/build.sh `ref` says the same. ValueError naming the file when it is
    not there (no pin, no known build: never a nearest one)."""
    rel = f"{engine}/{build}.{accelerator}.env"
    path = Path(pins_dir) / rel
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"no image pin deploy/images/{rel} ({exc.strerror or exc}): the image cannot be kept or "
                         f"built without it") from None
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def image_item(engine: str, build: str, accelerator: str, *, tag: str, pins_dir: str | Path) -> Item:
    """The image `tag` of `engine`'s `build` on `accelerator`, as a store holds it: <engine>/<build>/<pin ref>/."""
    for what, v in (("engine", engine), ("build", build), ("accelerator", accelerator)):
        if not isinstance(v, str) or not _WORD.fullmatch(v):
            raise ValueError(f"an image's {what} is a plain word, got {v!r}")
    ref = pin_ref(pins_dir, engine, build, accelerator)
    return Item(IMAGE, f"{engine}/{build}/{ref}", MappingProxyType({"kind": IMAGE, "tag": tag, "ref": ref}),
                f"image {tag} ({engine} {build}, pin {ref[:12]})")


@dataclass(frozen=True)
class Presence:
    """Is `item` (its key) present for `box`: its `state`, the `path` it was looked for at, what its `.verified` line
    holds (`held`, when present) and why it is not (`why`)."""

    box: str
    item: str
    state: str
    path: str | None
    held: Mapping[str, Any] | None = None
    why: str = ""

    def view(self) -> dict:
        return {"box": self.box, "item": self.item, "state": self.state, "path": self.path,
                "held": dict(self.held) if self.held is not None else None, "why": self.why}

    @classmethod
    def read(cls, raw: Mapping[str, Any]) -> "Presence":
        return cls(raw["box"], raw["item"], raw["state"], raw.get("path"), raw.get("held"), raw.get("why", ""))


def judge(box: str, item: Item, path: str, stamp: str | None) -> Presence:
    """The archive at `path` judged for `item` from its `.verified` stamp (`Remote.markers`: its text, None when there
    is none) by THE ONE RULE of a stamp, `marker_problem` — present only when it names this tag and ref."""
    problem = marker_problem(stamp, dict(item.expect))
    if problem:
        return Presence(box, item.key, ABSENT, path, why=f"{box} has no {item.label} at {path}: {problem}")
    return Presence(box, item.key, PRESENT, path, json.loads(stamp))


@dataclass(frozen=True)
class BoxReport:
    """ONE PROBE of a box (see the module): when (`at`), whether it answered (`why` "" when it did), each item's
    presence by key, the docker images asked for (tag → {id, bytes}, or None for a tag docker does not hold; a tag not
    asked is not there), docker's root dir, and how full each disk dir is (dir → used %)."""

    box: str
    at: float
    why: str
    items: Mapping[str, Presence] = field(default_factory=dict)
    docker: Mapping[str, Mapping[str, Any] | None] = field(default_factory=dict)
    docker_root: str | None = None
    disk: Mapping[str, int] = field(default_factory=dict)

    def view(self) -> dict:
        return {"box": self.box, "at": self.at, "why": self.why,
                "items": {k: p.view() for k, p in self.items.items()},
                "docker": {t: (dict(v) if v is not None else None) for t, v in self.docker.items()},
                "docker_root": self.docker_root, "disk": dict(self.disk)}

    @classmethod
    def read(cls, raw: Mapping[str, Any]) -> "BoxReport":
        return cls(raw["box"], float(raw["at"]), raw.get("why", ""),
                   {k: Presence.read(p) for k, p in (raw.get("items") or {}).items()},
                   dict(raw.get("docker") or {}), raw.get("docker_root"),
                   {d: int(v) for d, v in (raw.get("disk") or {}).items()})


def image_path(fleet, box: str, item: Item) -> str:
    """Where `item` sits for `box`: its standard path under that box's images store, as the box sees it (ValueError
    naming boxes.<b>.storage.images when it states none)."""
    return f"{store_dir(fleet, box, 'images').rstrip('/')}/{item.rel}"


class Prober:
    """WHAT A BOX HOLDS OF AN IMAGE, asked now (`Remote.stock`) and judged (`judge`): a `BoxReport`. Never raises for
    the box: one that cannot be asked — no ssh, no answer — is a report with `why` and every item UNKNOWN."""

    def __init__(self, remote: Remote, clock=time.time) -> None:
        self.remote, self.clock = remote, clock

    def probe(self, fleet, box: str, items, docker_tags=()) -> BoxReport:
        now = self.clock()
        b = fleet.boxes[box]
        try:
            paths = {i.key: image_path(fleet, box, i) for i in items}
            roots = sorted({store_dir(fleet, box, "images")}) if items else []
        except ValueError as exc:
            paths, roots, problem = {i.key: None for i in items}, [], str(exc)
        else:
            problem = ""
        try:
            stamps = self.remote.markers(box, b.ssh, [p for p in paths.values() if p])
            reply = self.remote.stock(box, b.ssh, tags=list(docker_tags), disks=roots)
        except StoreUnreachable as exc:
            why = str(exc)
            return BoxReport(box, now, why, {i.key: Presence(box, i.key, UNKNOWN, paths[i.key], why=why)
                                             for i in items})
        presence = {i.key: (judge(box, i, paths[i.key], stamps[paths[i.key]]) if paths[i.key]
                            else Presence(box, i.key, ABSENT, None, why=problem)) for i in items}
        dock = reply.get("docker") or {}
        images: dict = {}
        if dock.get("ok"):
            got = {d.get("tag"): d for d in dock.get("images") or [] if isinstance(d, dict)}
            for t in docker_tags:
                d = got.get(t)
                images[t] = {"id": d["id"], "bytes": int(d["bytes"])} if d is not None and d.get("id") else None
        disk = {d.get("dir"): int(d["used_pct"]) for d in reply.get("disk") or []
                if isinstance(d, dict) and isinstance(d.get("used_pct"), int)}
        why = "" if dock.get("ok") or not docker_tags else f"box {box}'s docker did not answer: {dock.get('error')}"
        return BoxReport(box, now, why, presence, images, dock.get("root"), disk)


#: One lock per record directory, across every `Inventory` over it: two drops probing one box at once merge into its
#: record one after the other (a merge is read, update, write — and atomic.write_bytes stages through one tmp name).
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_LOCK = threading.Lock()


class Inventory:
    """THE RECORD under `directory` (lb/state/inventory/): per box, its last `BoxReport` (see the module)."""

    def __init__(self, directory: str) -> None:
        self.directory = directory
        with _LOCKS_LOCK:
            self._lock = _LOCKS.setdefault(os.path.abspath(directory), threading.Lock())

    def path(self, box: str) -> str:
        return os.path.join(self.directory, f"{box}.json")

    def record(self, report: BoxReport) -> None:
        """Keep `report` as box `report.box`'s inventory, merged over the last: an item or tag this probe did not ask
        about keeps what the last probe saw (the box's other recipes), one it asked about is replaced."""
        with self._lock:
            self._record(report)

    def _record(self, report: BoxReport) -> None:
        last, _ = self.report(report.box)
        items = dict(last.items) if last is not None else {}
        docker = dict(last.docker) if last is not None else {}
        disk = dict(last.disk) if last is not None else {}
        items.update(report.items)
        docker.update(report.docker)
        disk.update(report.disk)
        merged = BoxReport(report.box, report.at, report.why, items, docker,
                           report.docker_root or (last.docker_root if last is not None else None), disk)
        atomic.write_json(self.path(report.box), merged.view())

    def report(self, box: str) -> tuple[BoxReport | None, str]:
        """Box `box`'s recorded inventory and "" — or None and why it is not known (never probed, or a record that
        cannot be read). Never an empty report standing in for "not known"."""
        path = self.path(box)
        try:
            with open(path, encoding="utf-8") as f:
                return BoxReport.read(json.load(f)), ""
        except FileNotFoundError:
            return None, f"{box}'s stores are not inventoried yet ({path}: a drop probes them)"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return None, f"{box}'s inventory {path} cannot be read ({type(exc).__name__}: {exc})"

    def presence(self, box: str, item: Item) -> Presence:
        """`item` for `box` as last recorded — UNKNOWN with why when it was never looked for there."""
        report, why = self.report(box)
        if report is None:
            return Presence(box, item.key, UNKNOWN, None, why=why)
        p = report.items.get(item.key)
        if p is None:
            return Presence(box, item.key, UNKNOWN, None, why=f"{box}'s stores were never probed for {item.label}")
        return p

    def docker(self, box: str, tag: str) -> tuple[Mapping[str, Any] | None, str]:
        """Box `box`'s docker copy of `tag` ({id, bytes}) and "" — None and "" when docker holds no such tag; None and
        why when it is not known."""
        report, why = self.report(box)
        if report is None:
            return None, why
        if tag not in report.docker:
            return None, f"{box}'s docker was never asked for {tag}"
        return report.docker[tag], ""

    def disk(self, box: str, directory: str) -> int | None:
        report, _ = self.report(box)
        return report.disk.get(directory) if report is not None else None


def inventory_of(cfg) -> Inventory:
    """The inventory beside this gateway's state (lb/state/inventory/)."""
    root = cfg.state_root or cfg.cluster_state_path
    return Inventory(os.path.join(os.path.dirname(root), "inventory"))
