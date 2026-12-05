"""POST /lb/boxes/<box>/storage {models?, images?} — A BOX'S TWO FOLDERS, WRITTEN FROM THE FLEET BOARD (2026-12-03, the
accepted board: the box drawer's "Where files are kept").

WHY ONLY THESE: where recipe models and images are kept on a box (fleet.py `storage`: each a dir as THAT box sees it)
is the one box fact an operator changes while the fleet runs — a disk added, a store moved — and a model already in
the folder is not fetched again. Everything else about a box (its cards, its group, its link, its address) is what the
fleet IS and stays the fleet file's alone: the drawer shows it read-only, "set in the fleet file".

ONE WRITER: the change is made on the fleet file's own document and saved through `Proxy.save_fleet`, as every board
change is (fleet_store.py: a hand edit on disk adopted first, the LOADER's word on the result — `_storage`: absolute or
`~/…`, a plain dir, both keys — a dated backup, an atomic write, then taken live). A folder the loader refuses, a swap
the run refuses, a file that cannot be written: refused in that writer's words and status, nothing written. A folder
not named keeps its value AS THE FILE STATES IT when the write is made (read inside the edit, under the writer's lock);
a box that has no folders yet needs both (the loader says so). Admin only, like every LB write (roles.py); the media
type is application/json, exactly — the CSRF rule of every LB write.
"""
from __future__ import annotations

import urllib.parse

from vllm_lb.fleet_store import FleetRefused, put

#: The path's prefix and the one action under a box.
PREFIX = "/lb/boxes/"
ACTION = "storage"
#: The folders a write may name.
FOLDERS = ("models", "images")


def owns(path: str) -> bool:
    """Whether `path` is this route's: /lb/boxes/<box>/storage, and nothing else under /lb/boxes/. WHY so narrow: the
    retired per-box writes (`/lb/boxes/<box>/keep`, …) keep the LB's answer to an unknown write (405, test_static_ui),
    so a client still sending one is told the same thing it was told before this route existed."""
    box, _, action = path[len(PREFIX):].partition("/") if path.startswith(PREFIX) else ("", "", "")
    return bool(box) and action == ACTION


def _refuse(h, status: int, kind: str, message: str) -> None:
    return h.send_json(status, {"error": {"type": kind, "message": message}})


def request(proxy, h, path: str) -> None:
    """/lb/boxes/<box>/storage (see the module); the caller has asked `owns(path)`."""
    from vllm_lb.proxy import _as_json, _is_json_type
    box = urllib.parse.unquote(path[len(PREFIX):].partition("/")[0])
    raw = h.read_body()
    fleet = proxy.run.cfg.fleet if proxy.run is not None else None
    if fleet is None or box not in fleet.boxes:
        what = f"box {box!r} is not in the fleet file" if fleet is not None else "this gateway runs no fleet file"
        return _refuse(h, 404, "not_found", f"{what}: a box's folders are written by POST {PREFIX}<box>/{ACTION} "
                                            f"{{models?, images?}}; everything else about a box is set in the fleet file")
    if h.command != "POST":
        return _refuse(h, 405, "method_not_allowed", f"{h.command} {path} is not a route: it is POST {path}; a box "
                                                     f"is read at GET /lb/board")
    ctype = h.headers.get("Content-Type")
    if not _is_json_type(ctype):
        return _refuse(h, 415, "unsupported_media_type", f"a folder write is a POST with `Content-Type: "
                                                         f"application/json`; any other type is one a cross-site page "
                                                         f"could send")
    body = _as_json(raw or b"{}", ctype)
    unknown = sorted(set(body or {}) - set(FOLDERS))
    if body is None or unknown or not body or not all(isinstance(v, str) for v in body.values()):
        return _refuse(h, 400, "invalid_request", (
            f"a folder write takes models and/or images, each a dir as {box} sees it (a string)"
            + (f"; unknown: {', '.join(unknown)}" if unknown else "")))

    def edit(doc) -> None:
        # The folder not named comes from the document AS ADOPTED, under the writer's lock (save_fleet: a hand edit on
        # disk taken first) — never from this gateway's in-memory fleet, which a hand edit or a concurrent write may
        # have moved on from: reading it here would write the stale value back over theirs, with a 200.
        entry = (doc.get("boxes") or {}).get(box)
        if entry is None:
            raise FleetRefused(409, "fleet_layout", f"box {box!r} is no longer in the fleet file (edited on disk): "
                                                    f"nothing written")
        cur = entry.get("storage") or {}
        folders = {**{k: cur[k] for k in FOLDERS if k in cur}, **body}
        put(entry, "storage", {k: folders[k] for k in FOLDERS if k in folders})
    try:
        proxy.save_fleet(edit)
    except FleetRefused as exc:
        return _refuse(h, exc.status, exc.kind, str(exc))
    now = proxy.run.cfg.fleet.boxes[box].storage
    return h.send_json(200, {"box": box, "storage": {"models": now.models, "images": now.images}})
