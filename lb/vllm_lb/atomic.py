"""One small file, written so that no reader and no restart ever sees half of it.

The LB keeps the operator's switches in files under `/data`: each cluster's (`cluster.DesiredStore`) — and, since
since 2026-12-03, writes the fleet file itself (`fleet_store`), through the same `write_bytes`.
A restarted LB reads what was last chosen, so a write that dies
part-way (a crash, a full disk, a value that will not serialise) must leave the previous file whole.
The new content goes to a temporary file beside the target, is flushed and fsynced, and only then
takes the target's name in one `os.replace`, which is atomic within a filesystem.
"""
from __future__ import annotations

import json
import logging
import os

log = logging.getLogger("vllm_lb.atomic")


def write_bytes(path: str, data: bytes, *, owner: tuple[int, int] | None = None, mode: int | None = None) -> None:
    """Replace the file at `path` with `data`: whole, or not at all. Creates its directory.

    `owner` (uid, gid) and `mode` are set on the temporary file BEFORE it takes the name, so no reader ever sees the
    new file with the wrong owner: the gateway runs as root in its container and the fleet file is the operator's
    (vllm_lb/fleet_store.py) — a root-owned replacement is one the operator can no longer edit on the host.

    The temporary file sits BESIDE the target (`<path>.tmp`): a rename is atomic only inside one filesystem, which is
    also why the fleet file is mounted as a DIRECTORY (lb/docker-compose.yml) — a single-file bind mount is a mount
    point, and a rename onto it fails (EBUSY)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            if owner is not None:
                os.fchown(fh.fileno(), *owner)
            if mode is not None:
                os.fchmod(fh.fileno(), mode)
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)            # a half-written temp file is nobody's state
        except OSError:
            pass
        raise
    # THE RENAME DURABLE TOO: the new name lives in the directory, so the directory is fsynced after the replace — a
    # power cut right after must not bring back the old file. A directory that cannot be opened (a platform without
    # O_DIRECTORY) leaves the rename as durable as the filesystem makes it — said in the log; the content is safe.
    try:
        dfd = os.open(os.path.dirname(path) or ".", os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError as exc:
        log.warning("[atomic] %s written; its directory could not be fsynced (%s)", path, exc)
        return
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def write_json(path: str, obj) -> None:
    """Replace the file at `path` with `obj` as JSON: whole, or not at all (`write_bytes`). Creates its directory."""
    write_bytes(path, json.dumps(obj).encode("utf-8"))


#: THE PROVENANCE FIELD OF THE BLUEPRINT ERA (2026-10-30, a few hours): a pair's switch file and a node's wish named the
#: start blueprint a selection came from. Blueprints left the runtime (operator, 2026-10-30: "Blueprints meant to be
#: only for agent to build their own fleet settings, not something user chooses"; docs/design/engines.md
#: "Blueprints"), and the field never launched anything — every figure it stood for is stored beside it.
RETIRED_STATE_FIELD = "blueprint"


def retire_blueprint_field(path: str, raw):
    """`raw` (a state file's document, as read from `path`) without the retired `blueprint` field — MIGRATED ONCE: the
    file is rewritten whole without it, and the line says so, naming the file and the id it carried. Neither refused
    (the pair or node would stop over a field that changed nothing it runs) nor read past (an ignored key is a value
    nobody can see is dead): removed where it is stored, with nothing else touched — the selection, its generation and
    its start id are what they were. A document without it is returned as it is, unwritten."""
    if not isinstance(raw, dict) or RETIRED_STATE_FIELD not in raw:
        return raw
    out = {k: v for k, v in raw.items() if k != RETIRED_STATE_FIELD}
    write_json(path, out)
    log.info("state: migrated %s — removed the retired `%s` field (%r): blueprints are the setup wizard's reference "
             "setups now, never a runtime object; the stored selection is unchanged", path, RETIRED_STATE_FIELD,
             raw[RETIRED_STATE_FIELD])
    return out
