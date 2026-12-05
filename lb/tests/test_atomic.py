"""One small JSON file, written so that no reader and no restart ever sees half of it.

The LB's switches live in files under `/data` (each cluster's, e.g. `cluster.json`), so a restarted LB
reads what the operator last chose. A write that dies part-way must leave the file it was replacing
whole: the new content goes to a temporary file in the same directory, is flushed and fsynced, and only then takes the old file's name in one `os.replace`.
"""
from __future__ import annotations

import json
import os

import pytest

from vllm_lb.atomic import write_json


def test_a_reader_gets_back_exactly_what_was_written(tmp_path):
    path = tmp_path / "state" / "switch.json"              # its directory does not exist yet
    write_json(str(path), {"boxes": ["box-a"], "updated_at": 1.5})
    assert json.loads(path.read_text()) == {"boxes": ["box-a"], "updated_at": 1.5}
    write_json(str(path), {"boxes": []})
    assert json.loads(path.read_text()) == {"boxes": []}
    assert [p.name for p in path.parent.iterdir()] == ["switch.json"], "no temporary file is left"


def test_the_new_content_is_synced_beside_the_file_before_it_takes_the_name(tmp_path, monkeypatch):
    path = tmp_path / "switch.json"
    path.write_text('{"old": true}')
    seen: list[tuple] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        seen.append(("fsync", os.readlink(f"/proc/self/fd/{fd}")))
        return real_fsync(fd)

    def replace(src, dst):
        seen.append(("replace", str(src), str(dst)))
        assert json.loads(path.read_text()) == {"old": True}, "a reader saw new content before the rename"
        return real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    write_json(str(path), {"new": True})
    monkeypatch.undo()

    assert [step[0] for step in seen] == ["fsync", "replace", "fsync"], seen
    synced, (_, src, dst) = seen[0][1], seen[1]
    assert seen[2][1] == str(tmp_path), "then the directory: the rename itself is durable"
    assert synced == src != dst == str(path), "the file synced is the one renamed onto the target"
    assert os.path.dirname(src) == str(tmp_path), "a rename is atomic only inside one filesystem"
    assert json.loads(path.read_text()) == {"new": True}


@pytest.mark.parametrize("failure", ["unserialisable", "rename refused"])
def test_a_write_that_fails_leaves_the_old_file_whole_and_no_temporary_file(tmp_path, monkeypatch, failure):
    path = tmp_path / "switch.json"
    path.write_text('{"old": true}')
    new: dict = {"new": True}
    if failure == "unserialisable":
        new = {"new": True, "then": object()}          # json.dump has written part of it when it raises
    else:
        def disk_full(src, dst):
            raise OSError(28, "No space left on device")
        monkeypatch.setattr(os, "replace", disk_full)
    with pytest.raises((TypeError, OSError)):
        write_json(str(path), new)
    monkeypatch.undo()
    assert json.loads(path.read_text()) == {"old": True}
    assert [p.name for p in tmp_path.iterdir()] == ["switch.json"]


# ── write_bytes: the fleet file's write (vllm_lb/fleet_store.py) ─────────────────────────────────────────────────────

from vllm_lb.atomic import write_bytes  # noqa: E402 — the section's own import


def test_write_bytes_keeps_the_owner_and_mode_it_is_given(tmp_path):
    """The gateway runs as root in its container; the fleet file is the operator's (uid 1000, 0644 on the host). A
    replacement created by root would hand the operator a root-owned file they cannot edit — so the new file takes
    the owner and mode the caller names (the old file's) BEFORE it takes the name: no moment shows a root file."""
    path = tmp_path / "fleet.yml"
    path.write_bytes(b"old\n")
    os.chown(path, 1000, 1000)
    os.chmod(path, 0o644)
    write_bytes(str(path), b"new\n", owner=(1000, 1000), mode=0o644)
    st = os.stat(path)
    assert path.read_bytes() == b"new\n"
    assert (st.st_uid, st.st_gid, st.st_mode & 0o7777) == (1000, 1000, 0o644)
    assert [p.name for p in tmp_path.iterdir()] == ["fleet.yml"], "no temporary file is left"


def test_write_bytes_that_dies_before_the_rename_leaves_the_old_file_whole(tmp_path, monkeypatch):
    path = tmp_path / "fleet.yml"
    path.write_bytes(b"old\n")

    def crash(src, dst):
        raise OSError(5, "the process died here")
    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(OSError):
        write_bytes(str(path), b"new\n")
    monkeypatch.undo()
    assert path.read_bytes() == b"old\n"
    assert [p.name for p in tmp_path.iterdir()] == ["fleet.yml"], "the half-done temporary file is removed"


def test_write_json_is_write_bytes_of_its_json(tmp_path, monkeypatch):
    """ONE atomic write (DRY): write_json is write_bytes of the document's JSON."""
    import vllm_lb.atomic as atomic
    seen = []
    monkeypatch.setattr(atomic, "write_bytes", lambda path, data, **kw: seen.append((path, data)))
    atomic.write_json(str(tmp_path / "s.json"), {"a": 1})
    assert seen == [(str(tmp_path / "s.json"), b'{"a": 1}')]
