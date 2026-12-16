"""A VERSION SWITCH UNDER WAY, as it is kept on disk: servers/<name>/switching.json, beside the server's wish. The
switch itself is servers_api.py's (`version` writes it, its tick carries it on); who holds a box is cluster_run.py's, and
a server between its unload and its load still holds its own — so both read the file through here.
"""
from __future__ import annotations

import json
import os

SWITCHING_FILE = "switching.json"
#: Its two steps: waiting for the server to be off; asking for its start as the version.
UNLOAD, START = "unload", "start"


def path_of(directory: str) -> str:
    return os.path.join(directory, SWITCHING_FILE)


def read(directory: str, name: str) -> dict | None:
    """Server `name`'s switch — {server, model, version, step, asked_at, anyway, short_since, waiting, error} — or None.
    `waiting`: why its next step is not taken yet. A file that is no whole switch is said as its `error`, never dropped:
    nothing is started from it."""
    path = path_of(directory)
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        number = (int, float)
        if not (isinstance(raw, dict) and all(isinstance(raw.get(k), str) for k in ("model", "version", "error", "waiting"))
                and raw.get("step") in (UNLOAD, START) and isinstance(raw.get("anyway"), bool) and isinstance(raw.get("fetch", False), bool)
                and isinstance(raw.get("asked_at"), number)
                and (raw.get("short_since", "") is None or isinstance(raw.get("short_since"), number))):
            raise ValueError("not a version switch")
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        return {"server": name, "model": None, "version": None, "step": None, "asked_at": None, "anyway": False,
                "short_since": None, "waiting": "", "error": f"{path} cannot be read ({exc})"}
    return raw


def under_way(directory: str, name: str) -> bool:
    """Is it between its unload and its load (one that stopped with an `error` is not)?"""
    s = read(directory, name)
    return s is not None and not s["error"]
