"""THE GATEWAY WRITES THE FLEET FILE — the one writer of what a deployment IS (operator 2026-12-03: "a drag saves
to the fleet file — through the one validated loader, the previous file kept as a dated backup, a refused write says
why").

Until 2026-12-03 the fleet file was the operator's alone: mounted read-only, and every change made on the panel lived until a
restart (the panel offered the YAML to paste). Now a board change is SAVED, and the file stays the operator's as much
as before. So a write holds these, in this order (`FleetStore.write`):

  1. THE FILE AS IT IS NOW. The bytes on disk are read. If they are not the bytes this gateway last read or wrote, the
     operator edited it by hand: the loader reads it — refused, the write is refused in the loader's words (nothing
     is written over a file the operator is half-way through); accepted, the caller ADOPTS it (`adopt`: proxy.py
     `swap_fleet`, the live fleet swap — servers added, removed or changed join, leave or are rebuilt, without a
     restart) before the edit is made on top of it. An adopter that refuses (a running server re-described under
     itself) refuses the write. POST /lb/fleet/reload is this step alone (`reload`).
  2. THE EDIT, ON THE OPERATOR'S TEXT (`edit_text`). The file carries its deployment's history in comments — dates,
     reasons, measured figures — and PyYAML drops every one on a dump. ruamel.yaml's round trip keeps them, but even
     it re-renders some lines (a one-key mapping in a flow list, a leading blank line, indentation it was not told
     of). So the new text is SPLICED: only the lines ruamel changes for the edit are taken from its rendering; every
     other line is the operator's, byte for byte. What comes out must read (with the strict loader, yamlfile.py) as
     exactly the edited document, or nothing is written.
  3. THE LOADER'S WORD. The new text is read by `parse_fleet` — the one loader the boot uses. Refused → the write is
     refused in its words and the file is byte-identical. Then the caller's word (`check`: the swap the new file
     would make, planned — proxy.py `plan_fleet`): refused → nothing written either, so the file never states a fleet
     the running gateway cannot be.
  4. THE BACKUP. The old bytes go to `backups/fleet.<UTC>.yml` beside the file, with its owner and mode, fsynced,
     before the file is replaced. One backup per write; none for an edit that changes nothing. The newest `keep`
     (LB_FLEET_BACKUPS_KEEP, required: no number in code) stay; an older one of this file's goes as the next is written,
     so board drags never fill the disk (security review, 2026-12-03). Nothing else in backups/ is touched.
  5. THE WRITE. `atomic.write_bytes`: a temporary file beside the target, given the old file's uid, gid and mode (the
     gateway is root in its container; the file is the operator's on the host), fsynced, renamed over the target.
     A crash at any point leaves the old file whole.

WHY A DIRECTORY MOUNT (lb/docker-compose.yml: `./fleet` → `/etc/vllm-lb`). A single-file bind mount IS a mount point:
a rename onto it fails (EBUSY), and a host editor that saves by rename (vim, most) leaves the container reading the old
inode for ever — so the gateway could neither write atomically nor see a hand edit. Mounting the directory makes both
work: the rename is inside one filesystem, and every read sees the file the directory names now.

THE LOCK ORDER IS FIXED: ClusterRun.lock, then this store's lock. Every writer — a route change, a server added or
removed, a reload — holds the run's lock first, so a write and a Start's check-and-write never interleave; the store
ASSERTS it (an AssertionError is a bug in the caller, never a refusal to answer).

Refusals are `FleetRefused` (status, kind, message): 409 for a change the loader refuses or a file changed on disk that
it refuses, 503 for a fleet file that cannot be written (a read-only mount, a full disk).
"""
from __future__ import annotations

import difflib
import errno
import io
import logging
import os
import re
import stat
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq

from vllm_lb import atomic, yamlfile

log = logging.getLogger("vllm_lb.fleet_store")

#: Where the old files go: a directory beside the fleet file (on the same mount, with the same owner).
BACKUPS = "backups"
#: The indentations a fleet file is written in (mapping, sequence, dash offset) — the store renders with the one that
#: reproduces the operator's file most closely, so the lines it changes are indented like their neighbours.
_INDENTS = ((2, 4, 2), (2, 2, 0), (4, 4, 0), (4, 6, 2), (2, 3, 1))
#: Never re-wrap a line: a flow line the operator wrote long stays one line.
_WIDTH = 1 << 20


class FleetRefused(ValueError):
    """A fleet-file write that is refused, with the HTTP status and error type the API answers it with."""

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(message)
        self.status, self.kind = status, kind


@dataclass(frozen=True)
class Written:
    """What a write did: the fleet the file now states (`fleet`), the backup it kept (None: nothing changed, nothing
    written) and the on-disk fleet it adopted first (None: the file was as this gateway last left it)."""

    fleet: Any
    backup: str | None
    adopted: Any = None


# ── the edit, on the operator's text ─────────────────────────────────────────────────────────────────────────────────

def _yaml(indent: tuple[int, int, int]) -> YAML:
    y = YAML(typ="rt")
    y.preserve_quotes = True
    y.width = _WIDTH
    # `[{box: a}]` stays `[{box: a}]` — ruamel's default writes the braces away (`[box: a]`): the same document, a
    # line that reads unlike the operator's.
    y.brace_single_entry_mapping_in_flow_sequence = True
    y.indent(mapping=indent[0], sequence=indent[1], offset=indent[2])
    return y


def _dump(y: YAML, doc) -> str:
    out = io.StringIO()
    y.dump(doc, out)
    return out.getvalue()


def _unequal(a: list[str], b: list[str]) -> int:
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in
               difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal")


def _splice(original: str, before: str, after: str) -> str:
    """`original` with the change ruamel made from `before` (its rendering of `original`) to `after` (its rendering of
    the edited document) — and nothing else. Lines are aligned original↔before; each changed run of `before` lines is
    replaced in `original` by the `after` lines that replace it. A run that starts or ends inside lines ruamel renders
    differently from the operator (an alignment gap) grows to the whole gap, rendered as ruamel renders it — those are
    lines the edit touched."""
    o, r0, r1 = (t.splitlines(keepends=True) for t in (original, before, after))
    align = difflib.SequenceMatcher(None, o, r0, autojunk=False).get_opcodes()

    def at(i: int, end: bool) -> tuple[int, int]:
        """(position in `original`, position in `before`) for boundary `i` of `before`, a gap grown outwards."""
        for tag, a1, _, b1, b2 in align:
            if tag == "equal" and b1 <= i <= b2:
                return a1 + (i - b1), i
        for _, a1, a2, b1, b2 in align:
            if b1 <= i <= b2:
                return (a2, b2) if end else (a1, b1)
        raise AssertionError(f"boundary {i} outside the alignment")    # every boundary 0..len(r0) is in an opcode

    groups: list[list] = []          # [o_start, o_end, r0_start, r0_end, [(i1, i2, j1, j2), ...]]
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, r0, r1, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        (oa, ia), (ob, ib) = at(i1, False), at(i2, True)
        if groups and oa <= groups[-1][1]:
            g = groups[-1]
            g[1], g[3] = max(g[1], ob), max(g[3], ib)
            g[4].append((i1, i2, j1, j2))
        else:
            groups.append([oa, ob, ia, ib, [(i1, i2, j1, j2)]])
    out = list(o)
    for oa, ob, ia, ib, hunks in reversed(groups):
        lines, pos = [], ia
        for i1, i2, j1, j2 in hunks:
            lines += r0[pos:i1] + r1[j1:j2]
            pos = i2
        lines += r0[pos:ib]
        out[oa:ob] = lines
    return "".join(out)


@dataclass
class Layout:
    """The indentation a fleet file is written in (`_INDENTS`) as last chosen for it, and how many of its lines that
    rendering did not reproduce then (`unequal`). A store keeps one (`FleetStore.layout`) so a write does not round-trip
    the file once per candidate indentation: that search was ~70% of a write's cost (~0.3 s idle), and on a loaded box
    (the CI gate: 32 workers on 8 CPUs) a write took up to 5.4 s — a refused Start's attach and undo, two writes in one
    request, outlasted a 10 s client. The kept choice is used while it reproduces the file AT LEAST as well as when it
    was chosen; a file that a hand edit re-indented renders worse, and the search runs again."""

    indent: tuple[int, int, int] | None = None
    unequal: int = 0


def _trial(text: str, lines: list[str], indent: tuple[int, int, int]) -> tuple:
    """(lines not reproduced, indent, its YAML, the round-trip document, its rendering) of `text` in `indent`."""
    y = _yaml(indent)
    doc = y.load(text)
    before = _dump(y, doc)
    return _unequal(lines, before.splitlines(keepends=True)), indent, y, doc, before


def _rendering(text: str, layout: Layout | None) -> tuple:
    """`text` loaded in the indentation that reproduces it best — the `layout`'s kept one when it still does as well
    as when it was chosen, else the best of `_INDENTS` (the first, on a tie), kept in `layout` for the next write."""
    lines = text.splitlines(keepends=True)
    kept = None
    if layout is not None and layout.indent is not None:
        kept = _trial(text, lines, layout.indent)
        if kept[0] <= layout.unequal:
            return kept
    trials = [kept if kept is not None and kept[1] == ind else _trial(text, lines, ind) for ind in _INDENTS]
    best = min(trials, key=lambda t: t[0])
    if layout is not None:
        layout.indent, layout.unequal = best[1], best[0]
    return best


def edit_text(text: str, edit: Callable[[CommentedMap], None], source: str, layout: Layout | None = None) -> str:
    """The fleet file `text` with `edit` applied to its round-trip document (a ruamel CommentedMap, changed in place) —
    every line the edit did not change kept byte for byte (`_splice`). The text itself when the edit changes nothing.
    FleetRefused when the spliced text does not read as the edited document (the layout could not be kept).
    `layout`: the indentation kept from the last write of this file (`Layout`), used and updated."""
    _, _, y, doc, before = _rendering(text, layout)
    edit(doc)
    after = _dump(y, doc)
    if after == before:
        return text
    out = _splice(text, before, after)
    if yamlfile.parse(out, source) != yamlfile.parse(after, source):
        raise FleetRefused(409, "fleet_layout", (
            f"{source}: the change could not be made without changing other lines of the file (its layout is one the "
            f"editor cannot keep) — nothing was written; make it by hand, or restate the file in the layout of "
            f"lb/fleet.example.yml"))
    return out


def plain(value: Any) -> Any:
    """A round-trip value as plain Python (dicts, lists, scalars) — what an edit compares against."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [plain(v) for v in value]
    return value


def put(mapping: CommentedMap, key: str, value: Any) -> None:
    """Set `mapping[key]` to the plain `value` — and leave it alone when it already says that, so an unchanged value
    keeps its spelling and comments. A list or mapping takes the style of what it replaces; a new one the style of its
    siblings that are mappings (block when any of them is block), else flow — as the fleet files write short values:
    `names: []`, `loose: [[a, b]]`, `chat: {port: none, task: chat, …}`."""
    if key in mapping and plain(mapping[key]) == value:
        return
    old = mapping.get(key)
    if isinstance(old, (CommentedMap, CommentedSeq)):
        flow = bool(old.fa.flow_style())
    else:
        flow = all(v.fa.flow_style() for v in mapping.values() if isinstance(v, CommentedMap))
    mapping[key] = _styled(value, flow)


def _styled(value: Any, flow: bool) -> Any:
    if isinstance(value, dict):
        m = CommentedMap((k, _styled(v, True)) for k, v in value.items())
        m.fa.set_flow_style() if flow else m.fa.set_block_style()
        return m
    if isinstance(value, list):
        s = CommentedSeq(_styled(v, True) for v in value)
        s.fa.set_flow_style() if flow else s.fa.set_block_style()
        return s
    return value


# ── the store ────────────────────────────────────────────────────────────────────────────────────────────────────────

def held(lock) -> bool:
    """Is the re-entrant `lock` (ClusterRun.lock, a threading.RLock) held by THIS thread? `_is_owned` is RLock's own
    answer (both its C and Python implementations have it); `locked()` would say yes for another thread's hold."""
    return bool(lock._is_owned())


class FleetStore:
    """The fleet file at `path` and the one way it is written. `run_lock`: ClusterRun.lock, which every writer holds
    before it calls `write`. `loader(text, source)` reads a fleet file's text — the boot's own (`parse_fleet`)."""

    def __init__(self, path: str, run_lock, loader: Callable[[str, str], Any] | None = None,
                 clock: Callable[[], float] = time.time, *, keep: int) -> None:
        if isinstance(keep, bool) or not isinstance(keep, int) or keep < 1:
            raise ValueError(f"the fleet file's backups kept (LB_FLEET_BACKUPS_KEEP) must be a whole number ≥ 1, "
                             f"got {keep!r}")
        #: How many backups stay (see the module, step 4).
        self.keep = keep
        if loader is None:
            from vllm_lb.fleet import parse_fleet
            loader = parse_fleet
        self.path, self.run_lock, self.loader, self.clock = Path(path), run_lock, loader, clock
        self._lock = threading.Lock()
        #: The file's indentation as the last write chose it (`Layout`): a write round-trips the file once, not once per
        #: candidate.
        self.layout = Layout()
        #: The bytes this gateway last read or wrote — the file its live fleet states. Read once here, when the proxy
        #: is built at boot, after the config's load. A hand edit landing in that moment is taken as known: every
        #: change is still made on the file as it is on disk, so nothing of it is lost, but a server it changed runs
        #: as the config loaded it until a restart.
        self.known = self._read()

    @property
    def backups(self) -> Path:
        return self.path.parent / BACKUPS

    def _read(self) -> bytes:
        try:
            return self.path.read_bytes()
        except OSError as exc:
            raise FleetRefused(503, "fleet_unreadable", f"{self.path}: cannot be read ({exc.strerror}) — the fleet "
                                                        f"file is lb/fleet/fleet.yml, mounted at {self.path.parent}") from None

    def _unwritable(self, exc: OSError, what: Path) -> FleetRefused:
        if exc.errno in (errno.EROFS, errno.EACCES, errno.EPERM):
            return FleetRefused(503, "fleet_read_only", (
                f"{what}: not writable ({exc.strerror}) — the gateway saves every board change to the fleet file: "
                f"mount {self.path.parent} read-write (lb/docker-compose.yml: ./fleet → {self.path.parent}). "
                f"Nothing was written."))
        return FleetRefused(503, "fleet_write_failed", f"{what}: the write failed ({exc.strerror}) — the fleet file "
                                                        f"is unchanged")

    def _backup(self, old: bytes, st: os.stat_result) -> Path:
        """The old bytes as `backups/fleet.<UTC>.yml`, owned and moded like the file they were."""
        now = self.clock()
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now)) + f".{int(now * 1e6) % 1_000_000:06d}Z"
        target = self.backups / f"{self.path.stem}.{stamp}{self.path.suffix}"
        if not self.backups.is_dir():
            self.backups.mkdir(mode=0o755)
            os.chown(self.backups, st.st_uid, st.st_gid)
        atomic.write_bytes(str(target), old, owner=(st.st_uid, st.st_gid), mode=stat.S_IMODE(st.st_mode))
        self._prune()
        return target

    def _prune(self) -> None:
        """This file's backups beyond the newest `keep` removed — by name, which sorts by its UTC stamp. Only names of
        this file's own backups (`<stem>.<stamp>Z<suffix>`) are counted or removed."""
        name = re.compile(re.escape(self.path.stem) + r"\.\d{8}T\d{6}\.\d{6}Z" + re.escape(self.path.suffix))
        own = sorted(p for p in self.backups.iterdir() if p.is_file() and name.fullmatch(p.name))
        for old in own[:-self.keep]:
            old.unlink()

    def _assert_held(self, what: str) -> None:
        if not held(self.run_lock):
            raise AssertionError(f"fleet_store.{what} without ClusterRun.lock held by this thread: the lock order is "
                                 f"the run's lock, then the store's (vllm_lb/fleet_store.py)")

    def _adopt_disk(self, adopt: Callable[[Any, str], None] | None) -> tuple[bytes, Any]:
        """Step 1 (see the module): the bytes on disk, and the fleet they state when they are not the bytes this
        gateway last read or wrote — ADOPTED first (`adopt(fleet, text)`, which may raise to refuse: then nothing is
        taken and the file stays unadopted, asked again next time). None when the file is as this gateway left it."""
        disk = self._read()
        if disk == self.known:
            return disk, None
        source, text = self.path.name, disk.decode("utf-8")
        try:
            adopted = self.loader(text, source)
        except ValueError as exc:
            raise FleetRefused(409, "fleet_invalid_on_disk", (
                f"the fleet file changed on disk and the loader refuses it: {exc} — fix the file; nothing "
                f"was taken or written")) from None
        if adopt is not None:
            adopt(adopted, text)
        log.info("[fleet] %s changed on disk: read again and adopted", self.path)
        self.known = disk
        return disk, adopted

    def reload(self, adopt: Callable[[Any, str], None]) -> bool:
        """POST /lb/fleet/reload: the file on disk, adopted (`adopt(fleet, text)`) if it changed since this gateway
        last read or wrote it — True — or nothing to do, False. FleetRefused for a file the loader refuses; the
        adopter's own refusal propagates. Under the run's lock, like every write."""
        self._assert_held("reload")
        with self._lock:
            return self._adopt_disk(adopt)[1] is not None

    def write(self, edit: Callable[[CommentedMap], None],
              adopt: Callable[[Any, str], None] | None = None,
              check: Callable[[Any, str], None] | None = None) -> Written:
        """Apply `edit` to the fleet file (see the module for every step). `adopt(fleet, text)` is called with the
        on-disk fleet and its text when the file changed since this gateway last read it; `check(fleet, text)` with
        the fleet the edited text states, before anything is written. Each may raise to refuse, and so may `edit`.
        Nothing is written on any refusal."""
        self._assert_held("write")
        with self._lock:
            disk, adopted = self._adopt_disk(adopt)
            source = self.path.name
            text = disk.decode("utf-8")
            new = edit_text(text, edit, source, self.layout)
            try:
                fleet = self.loader(new, source)
            except ValueError as exc:
                raise FleetRefused(409, "fleet_refused", f"the loader refuses the change: {exc} — the fleet file "
                                                         f"is unchanged") from None
            if check is not None:
                check(fleet, new)
            if new == text:
                return Written(fleet, None, adopted)
            st = os.stat(self.path)
            try:
                backup = self._backup(disk, st)
            except OSError as exc:
                raise self._unwritable(exc, self.backups) from None
            try:
                atomic.write_bytes(str(self.path), new.encode("utf-8"), owner=(st.st_uid, st.st_gid),
                                   mode=stat.S_IMODE(st.st_mode))
            except OSError as exc:
                backup.unlink(missing_ok=True)             # one backup per write MADE
                raise self._unwritable(exc, self.path) from None
            self.known = new.encode("utf-8")
            log.info("[fleet] %s written; the old file is %s", self.path, backup)
            return Written(fleet, str(backup), adopted)
