"""THE GATEWAY WRITES THE FLEET FILE (vllm_lb/fleet_store.py; operator 2026-12-03: "a drag saves to the fleet
file — through the one validated loader, the previous file kept as a dated backup, a refused write says why").

What every write must hold:
  * the operator's file is EDITED, not re-emitted: every comment and every line the edit did not touch is kept byte
    for byte;
  * the result is read by the one loader (parse_fleet) before anything is written; a refusal leaves the file
    byte-identical and answers in the loader's words;
  * the old file is kept as `backups/fleet.<UTC>.yml` beside it, equal to the old bytes, with the old owner and mode;
  * the new file keeps the old owner and mode (the gateway is root in its container; the file is the operator's);
  * a file changed on disk since the gateway read it is re-read first: valid → adopted, invalid → refused;
  * the lock order is fixed — ClusterRun.lock, then the store's — and a write without the run's lock is a bug.
"""
from __future__ import annotations

import errno
import os
import threading
from pathlib import Path

import pytest

from tests.fleet_files import PARALLEL, write
from vllm_lb import fleet_store
from vllm_lb.fleet import parse_fleet
from vllm_lb.fleet_store import FleetRefused, FleetStore, edit_text

COMMENTED = PARALLEL.replace("servers:\n", "# the servers — the operator's note, dated 2026-11-30\nservers:\n", 1).replace(
    "    max_num_batched_tokens: 8192\n",
    "    max_num_batched_tokens: 8192          # measured 2026-11-02: boots in 4 min\n", 1)


def _store(tmp_path, text=COMMENTED):
    (tmp_path / "fleet").mkdir()
    path = Path(write(tmp_path / "fleet", text))
    lock = threading.RLock()
    return FleetStore(str(path), lock, keep=KEEP), path, lock


#: How many backups the suite's stores keep (LB_FLEET_BACKUPS_KEEP in a deployment).
KEEP = 3


def _detach_gui(doc):
    doc["servers"]["gui"]["load_balancer"] = "none"


def _plain(text):
    return parse_fleet(text, "fleet.yml")


# ── the edit keeps the operator's file ────────────────────────────────────────────────────────────────────────────────

def test_a_valid_edit_keeps_every_comment_and_untouched_line_and_makes_one_backup_of_the_old_bytes(tmp_path):
    store, path, lock = _store(tmp_path)
    old = path.read_bytes()
    with lock:
        written = store.write(_detach_gui)
    new = path.read_text()
    assert "# the servers — the operator's note, dated 2026-11-30\n" in new
    assert "    max_num_batched_tokens: 8192          # measured 2026-11-02: boots in 4 min\n" in new
    changed = [(a, b) for a, b in zip(old.decode().splitlines(), new.splitlines()) if a != b]
    assert changed == [("    load_balancer: chat", "    load_balancer: none")] and len(new.splitlines()) == len(old.splitlines()), \
        "exactly the one line the edit changed"
    assert written.fleet.servers["gui"].load_balancer is None and _plain(new).servers["gui"].load_balancer is None
    backups = sorted((path.parent / "backups").iterdir())
    assert [b.read_bytes() for b in backups] == [old], "one backup, equal to the old bytes"
    assert written.backup == str(backups[0]) and backups[0].name.startswith("fleet.") and backups[0].name.endswith("Z.yml")


def test_an_untouched_flow_line_keeps_its_braces_and_a_touched_one_keeps_its_meaning(tmp_path):
    """ruamel writes a one-key mapping in a flow list as `[box: x]` unless told otherwise — the same document, a
    different file. The store asks for the braces, so a classic server's line edited reads like the operator's."""
    store, path, lock = _store(tmp_path)
    with lock:
        store.write(lambda doc: doc["servers"]["node-1-classic"].__setitem__("url", "http://192.0.2.10:8001"))
    text = path.read_text()
    assert ("  node-1-classic: {load_balancer: chat, control: broker, url: http://192.0.2.10:8001, "
            "boxes: [node-1]}\n") in text
    assert "  node-2-classic: {load_balancer: chat, control: broker, url: http://192.0.2.11:8000, boxes: [node-2]}\n" in text


@pytest.mark.parametrize("example", ["fleet.example.yml", "fleet.parallel.example.yml", "fleet.one-host.example.yml",
                                     "fleet.amd-node.example.yml"])
def test_every_shipped_example_survives_an_edit_with_only_the_edited_line_changed(example):
    """The layouts an operator copies from: whatever their indentation, an edit changes its own line and no other."""
    text = (Path(__file__).resolve().parent.parent / example).read_text()
    def edit(doc):
        doc["load_balancers"][next(iter(doc["load_balancers"]))]["names"] = ["only-this-*"]
    out = edit_text(text, edit, example)
    diff = [(a, b) for a, b in zip(text.splitlines(), out.splitlines()) if a != b]
    assert len(text.splitlines()) == len(out.splitlines()) and len(diff) == 1, diff
    assert "only-this-*" in diff[0][1]


def test_an_edit_that_changes_nothing_writes_nothing(tmp_path):
    store, path, lock = _store(tmp_path)
    old, mtime = path.read_bytes(), path.stat().st_mtime_ns
    with lock:
        written = store.write(lambda doc: None)
    assert written.backup is None and path.read_bytes() == old and path.stat().st_mtime_ns == mtime
    assert not (path.parent / "backups").exists()


# ── refusals leave the file as it was ─────────────────────────────────────────────────────────────────────────────────

def test_an_edit_the_loader_refuses_leaves_the_file_byte_identical_and_says_the_loaders_words(tmp_path):
    store, path, lock = _store(tmp_path)
    old = path.read_bytes()
    with lock, pytest.raises(FleetRefused) as exc:
        store.write(lambda doc: doc["servers"]["gui"].__setitem__("load_balancer", "ghost"))
    assert exc.value.status == 409 and exc.value.kind == "fleet_refused"
    with pytest.raises(ValueError) as loader:
        _plain(COMMENTED.replace("    load_balancer: chat\n    control: local", "    load_balancer: ghost\n    control: local"))
    assert str(loader.value) in str(exc.value), "the loader's own message"
    assert path.read_bytes() == old and not (path.parent / "backups").exists()


def test_a_read_only_fleet_directory_is_refused_naming_the_mount(tmp_path, monkeypatch):
    """The gateway is root in its container, so a chmod cannot stand in for a read-only mount: the write is made to
    fail as a `read_only: true` mount fails it (EROFS)."""
    store, path, lock = _store(tmp_path)
    old = path.read_bytes()

    def erofs(*a, **kw):
        raise OSError(errno.EROFS, "Read-only file system")
    monkeypatch.setattr(fleet_store.atomic, "write_bytes", erofs)
    with lock, pytest.raises(FleetRefused) as exc:
        store.write(_detach_gui)
    assert exc.value.status == 503 and exc.value.kind == "fleet_read_only"
    assert "read-write" in str(exc.value) and "lb/docker-compose.yml" in str(exc.value) and str(path.parent) in str(exc.value)
    assert path.read_bytes() == old and list((path.parent / "backups").iterdir()) == [], "no backup of a write not made"


def test_a_crash_before_the_rename_leaves_the_old_file_whole(tmp_path, monkeypatch):
    store, path, lock = _store(tmp_path)
    old = path.read_bytes()

    def crash(src, dst):
        if str(dst) == str(path):
            raise OSError(errno.EIO, "the process died here")
        return real(src, dst)
    real = os.replace
    monkeypatch.setattr(os, "replace", crash)
    with lock, pytest.raises(FleetRefused):
        store.write(_detach_gui)
    monkeypatch.undo()
    assert path.read_bytes() == old
    assert sorted(p.name for p in path.parent.iterdir()) == ["backups", "fleet.yml"], "no temporary file is left"


# ── owner and mode ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_new_file_and_its_backup_keep_the_operators_owner_and_mode(tmp_path):
    store, path, lock = _store(tmp_path)
    os.chown(path, 1000, 1000)
    os.chmod(path, 0o644)
    with lock:
        written = store.write(_detach_gui)
    for p in (path, Path(written.backup)):
        st = os.stat(p)
        assert (st.st_uid, st.st_gid, st.st_mode & 0o7777) == (1000, 1000, 0o644), p
    st = os.stat(path.parent / "backups")
    assert (st.st_uid, st.st_gid) == (1000, 1000), "the operator can clear their own backups"


# ── a file changed on disk ────────────────────────────────────────────────────────────────────────────────────────────

def test_a_file_changed_on_disk_and_valid_is_read_again_and_adopted_before_the_edit(tmp_path):
    store, path, lock = _store(tmp_path)
    hand = path.read_text().replace("names: []", "names: [hand-*]")
    path.write_text(hand)
    seen = []
    with lock:
        written = store.write(_detach_gui, adopt=lambda fleet, text: seen.append((fleet, text)))
    assert len(seen) == 1 and seen[0][0].load_balancers["chat"].names == ("hand-*",) and seen[0][1] == hand
    assert written.adopted is seen[0][0]
    text = path.read_text()
    assert "names: [hand-*]" in text and "load_balancer: none" in text, "the edit is made on the file as it is now"
    assert Path(written.backup).read_text() == hand, "the backup is the file the edit replaced"


def test_the_edited_fleet_is_checked_before_anything_is_written(tmp_path):
    """`check(fleet, text)` sees the fleet the edited file states — the swap the gateway plans — and its refusal
    writes nothing: the file never states a fleet the running gateway cannot be."""
    store, path, lock = _store(tmp_path)
    old = path.read_bytes()
    seen = []

    def refuse(fleet, text):
        seen.append((fleet.servers["gui"].load_balancer, "load_balancer: none" in text))
        raise FleetRefused(409, "server_not_off", "server 'gui' is running")
    with lock, pytest.raises(FleetRefused, match="running"):
        store.write(_detach_gui, check=refuse)
    assert seen == [(None, True)] and path.read_bytes() == old and not (path.parent / "backups").exists()


def test_a_reload_adopts_a_changed_file_once_and_an_unchanged_one_not_at_all(tmp_path):
    store, path, lock = _store(tmp_path)
    seen = []
    with lock:
        assert store.reload(lambda fleet, text: seen.append(text)) is False
    hand = path.read_text().replace("names: []", "names: [hand-*]")
    path.write_text(hand)
    with lock:
        assert store.reload(lambda fleet, text: seen.append(text)) is True
        assert store.reload(lambda fleet, text: seen.append(text)) is False
    assert seen == [hand] and not (path.parent / "backups").exists(), "a reload reads; it writes nothing"


def test_an_adopter_that_refuses_stops_the_write(tmp_path):
    store, path, lock = _store(tmp_path)
    changed = path.read_text().replace("max_num_batched_tokens: 8192", "max_num_batched_tokens: 4096")
    path.write_text(changed)

    def refuse(fleet, text):
        raise FleetRefused(409, "server_not_off", f"servers.pair: {fleet.servers['pair'].max_num_batched_tokens}")
    with lock, pytest.raises(FleetRefused, match="servers.pair"):
        store.write(_detach_gui, adopt=refuse)
    assert path.read_text() == changed
    with lock, pytest.raises(FleetRefused, match="servers.pair"):
        store.write(_detach_gui, adopt=refuse)          # still unadopted: asked again, refused again


def test_a_file_changed_on_disk_and_invalid_is_refused_with_the_loaders_message(tmp_path):
    store, path, lock = _store(tmp_path)
    broken = path.read_text().replace("    load_balancer: chat\n    control: local", "    load_balancer: ghost\n    control: local")
    path.write_text(broken)
    with lock, pytest.raises(FleetRefused) as exc:
        store.write(_detach_gui)
    assert exc.value.status == 409 and exc.value.kind == "fleet_invalid_on_disk"
    assert "ghost" in str(exc.value) and "changed on disk" in str(exc.value)
    assert path.read_text() == broken and not (path.parent / "backups").exists()


# ── the lock order ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_write_without_the_run_lock_is_an_assertion_error(tmp_path):
    store, path, _ = _store(tmp_path)
    old = path.read_bytes()
    with pytest.raises(AssertionError, match="ClusterRun.lock"):
        store.write(_detach_gui)
    assert path.read_bytes() == old


def test_the_run_lock_held_by_another_thread_is_not_held_by_this_one(tmp_path):
    store, _, lock = _store(tmp_path)
    held, release = threading.Event(), threading.Event()

    def other():
        with lock:
            held.set()
            release.wait(5)
    t = threading.Thread(target=other)
    t.start()
    held.wait(5)
    try:
        with pytest.raises(AssertionError):
            store.write(_detach_gui)
    finally:
        release.set()
        t.join()


# ── the guards inside a write, each pinned ────────────────────────────────────────────────────────────────────────────

def test_a_splice_that_reads_as_another_document_is_refused_and_nothing_is_written(tmp_path, monkeypatch):
    """The spliced text must read as exactly the edited document, or nothing is written: a splice that kept a line it
    should have changed (here: the operator's text unchanged but for an unrelated byte) would save a file that says
    something other than the change — even one the loader accepts."""
    store, path, lock = _store(tmp_path)
    old = path.read_bytes()
    monkeypatch.setattr(fleet_store, "_splice", lambda original, before, after: original.replace("names: []", "names: [x-*]"))
    with lock, pytest.raises(FleetRefused) as exc:
        store.write(_detach_gui)
    assert (exc.value.status, exc.value.kind) == (409, "fleet_layout") and "nothing was written" in str(exc.value)
    assert path.read_bytes() == old and not (path.parent / "backups").exists()


def test_a_write_that_fails_after_the_backup_leaves_no_backup_and_the_file_unchanged(tmp_path, monkeypatch):
    """The backup is made first; when the file's own write then fails, the backup goes too — one backup per write
    MADE, so `backups/` never holds a file for a change that is not in the fleet file."""
    store, path, lock = _store(tmp_path)
    old = path.read_bytes()
    real = fleet_store.atomic.write_bytes

    def file_write_fails(target, data, **kw):
        if target == str(path):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(target, data, **kw)
    monkeypatch.setattr(fleet_store.atomic, "write_bytes", file_write_fails)
    with lock, pytest.raises(FleetRefused) as exc:
        store.write(_detach_gui)
    assert (exc.value.status, exc.value.kind) == (503, "fleet_write_failed")
    assert path.read_bytes() == old
    assert list((path.parent / "backups").iterdir()) == [], "the backup of the write not made is removed"


# ── a write's cost ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_write_round_trips_the_file_once_once_its_layout_is_known(tmp_path, monkeypatch):
    """Choosing the file's indentation round-trips it once per candidate (five); doing that on EVERY write made one
    write ~0.3 s idle and up to 5.4 s on the loaded CI gate — a refused Start's attach and undo (two writes, one
    request) outlasted a 10 s client. The store keeps the choice (`Layout`): the first write searches, every later one
    round-trips the file once while the kept indentation reproduces it as well as before."""
    store, path, lock = _store(tmp_path)
    trials = []
    real = fleet_store._trial
    monkeypatch.setattr(fleet_store, "_trial", lambda text, lines, indent: trials.append(indent) or real(text, lines, indent))
    with lock:
        store.write(_detach_gui)
        first = len(trials)
        store.write(lambda doc: doc["servers"]["gui"].__setitem__("load_balancer", "chat"))
    assert first == len(fleet_store._INDENTS), "the first write searches every candidate"
    assert len(trials) - first == 1, "a later write round-trips the file once"
    assert "    load_balancer: chat\n" in path.read_text()


def test_a_hand_edit_that_re_indents_the_file_makes_the_next_write_search_again(tmp_path, monkeypatch):
    """The kept indentation is used only while it reproduces the file as well as when it was chosen: a file the
    operator re-indented by hand renders worse in it, and the search runs again — the edit still touches its own line
    only."""
    store, path, lock = _store(tmp_path)
    with lock:
        store.write(_detach_gui)
    reindented = path.read_text().replace("    cards:\n      - {index: 0", "    cards:\n    - {index: 0")
    path.write_text(reindented)
    store.known = path.read_bytes()                 # as if this gateway had written it (no adoption path here)
    trials = []
    real = fleet_store._trial
    monkeypatch.setattr(fleet_store, "_trial", lambda text, lines, indent: trials.append(indent) or real(text, lines, indent))
    with lock:
        store.write(lambda doc: doc["servers"]["gui"].__setitem__("load_balancer", "chat"))
    assert len(trials) == len(fleet_store._INDENTS), trials
    diff = [(a, b) for a, b in zip(reindented.splitlines(), path.read_text().splitlines()) if a != b]
    assert diff == [("    load_balancer: none", "    load_balancer: chat")], diff


# ── the backups are pruned to the newest LB_FLEET_BACKUPS_KEEP ────────────────────────────────────────────────────────

def test_only_the_newest_keep_backups_stay_each_write_pruning_the_oldest(tmp_path):
    """Security review (2026-12-03): every board write adds a backup, and nothing pruned them — a disk filled by
    drags. The store keeps the newest KEEP (LB_FLEET_BACKUPS_KEEP); an older one goes as the next is written. A file
    in backups/ that is not one of this fleet file's backups is never touched."""
    store, path, lock = _store(tmp_path)
    ticks = iter(range(1_000, 2_000))
    store.clock = lambda: float(next(ticks))
    (path.parent / "backups").mkdir()
    (path.parent / "backups" / "operator-notes.txt").write_text("mine")
    olds = []
    for i in range(KEEP + 3):
        olds.append(path.read_bytes())
        with lock:
            store.write(_detach_gui if i % 2 == 0 else (lambda doc: doc["servers"]["gui"].__setitem__(
                "load_balancer", "chat")))
    kept = sorted(p for p in (path.parent / "backups").iterdir() if p.name.startswith("fleet."))
    assert [b.read_bytes() for b in kept] == olds[-KEEP:], "the newest KEEP backups, oldest pruned"
    assert (path.parent / "backups" / "operator-notes.txt").read_text() == "mine"


@pytest.mark.parametrize("keep", [0, -1, None, "3", 2.5, True])
def test_a_store_keeps_a_positive_whole_number_of_backups_never_a_default(tmp_path, keep):
    (tmp_path / "fleet").mkdir()
    path = write(tmp_path / "fleet", COMMENTED)
    with pytest.raises(ValueError, match="LB_FLEET_BACKUPS_KEEP"):
        FleetStore(path, threading.RLock(), keep=keep)
