"""THE GATEWAY'S APPEARANCE — which skin every page shows, for every browser and device (operator, 2026-12-05: "copy
customisation button and system … make aurora default").

WHY ON THE SERVER. The Customize switch (static/customize.js) is the panel's one place to change its look, and the look
is the GATEWAY'S, not one browser's: an operator who picks a skin on the desk sees it on the phone too, and a member
signing in sees the panel as its admin set it. So the choice is a revision kept here — the per-browser localStorage
choice of the retired style switch (`lb.style`) is forgotten by skin.js at the first page. It is RUNTIME STATE, not a
deployment fact: nothing in the fleet file or the env names it (the fleet's old `panel.style` is refused at boot naming
this — fleet.RETIRED_FLEET_KEYS); a gateway where nobody chose shows DEFAULT, Aurora, by design rather than as a stand-in.

  A REVISION   {id, doc, author, at}; `author` is where the save came from as the gateway sees it (proxy.py
               `_asked_by`: the client address, its User-Agent, the edge's X-Forwarded-For) — not a person's name, which
               the gateway is not told; doc = {skin} — the skin's key or "auto" (the system's light or dark base). The doc
               is a closed set of KEYS so the panel's next sections (a font, a text size, a wallpaper) are new keys here
               and new sections in the switch, not a second store.
  THE FILE     lb/state/appearance.json: {"revisions": [...]}, oldest first, the newest the one shown — every earlier
               one kept as the history of when the look changed and from where (at most HISTORY). No file = nobody chose: revision 0,
               DEFAULT. A file that does not parse, or a revision of the wrong shape, is an error at the read
               (`Unreadable`: every page and GET /lb/appearance a 500 naming the file and why), never a quiet DEFAULT.
               DEFAULT itself must be a skin file: checked at boot, which refuses naming it.
  A SAVE       POST /lb/appearance {base, doc}: `base` is the revision the page loaded — if someone saved since, it is
               refused 409 and the page shows the newest (nobody's choice is overwritten unseen). What the save CHANGES
               is checked against the skins loaded now: a skin no file has is refused 422 naming the ones there are.
               An admin's: the route is under /lb/, which roles.member_may refuses a member.
  A SKIN GONE  a saved skin whose file was removed since is carried as it is (the read checks the shape only) and the
               page REPORTS it (skin.js: data-appearance-error, the console and a notice), showing the dark base until
               someone chooses again — never another skin chosen for them.
"""
from __future__ import annotations

import json
import os
import threading
import time
from html import escape
from typing import Callable

from vllm_lb import skins as skins_mod

KEYS = ("skin",)
DEFAULT = {"skin": "aurora"}
HISTORY = 200
FILE = "appearance.json"


class Refused(ValueError):
    """A document the gateway will not keep: its message says why (a key missing or unknown, a skin no file has)."""


class Conflict(ValueError):
    """A save based on a revision that is no longer the newest."""


class Unreadable(ValueError):
    """lb/state/appearance.json is there and cannot be read as revisions: the message names the file and why. Every
    page and GET /lb/appearance answer it as a 500 saying so (proxy.py) — a failure, never a page in DEFAULT."""


def path_for(cfg) -> str:
    """lb/state/appearance.json as this gateway mounts it: beside cluster.json / servers/ under the state directory."""
    return os.path.join(os.path.dirname(cfg.state_root or cfg.cluster_state_path), FILE)


def shape(doc) -> dict:
    """`doc` as a document {skin} — or Refused naming what is wrong (every read and every save)."""
    if not isinstance(doc, dict):
        raise Refused(f"appearance must be an object {{{', '.join(KEYS)}}}")
    missing = [k for k in KEYS if k not in doc]
    if missing:
        raise Refused(f"appearance: missing {', '.join(missing)}")
    unknown = [k for k in doc if k not in KEYS]
    if unknown:
        raise Refused(f"appearance: unknown {', '.join(sorted(unknown))} (known: {', '.join(KEYS)})")
    skin = doc["skin"]
    if not isinstance(skin, str) or not (skin == skins_mod.AUTO or skins_mod.KEY.match(skin)):
        raise Refused(f"appearance: skin must be a skin's key or {skins_mod.AUTO}, got {skin!r}")
    return {"skin": skin}


class Appearance:
    def __init__(self, path: str, skins: tuple[dict, ...], clock: Callable[[], float] = time.time) -> None:
        self.path, self.skins, self.clock = path, skins, clock
        self._lock = threading.Lock()
        # THE DEFAULT IS A SKIN FILE, checked at boot: without it a gateway where nobody chose would show the dark base
        # under a false "saved skin is no skin file" notice, and the switch's Reset would pick a skin it cannot name.
        if skins_mod.find(skins, DEFAULT["skin"]) is None:
            raise ValueError(f"the default skin {DEFAULT['skin']!r} (appearance.DEFAULT) is no skin file in "
                             f"lb/vllm_lb/library/skins — restore {DEFAULT['skin']}.yml or {DEFAULT['skin']}/skin.yml; "
                             f"skins loaded: {', '.join(skins_mod.keys(skins))}")

    def _revisions(self) -> list[dict]:
        try:
            with open(self.path, encoding="utf-8") as fh:
                text = fh.read()
        except FileNotFoundError:
            return []
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise Unreadable(f"{self.path}: not JSON ({exc})") from None
        revs = data.get("revisions") if isinstance(data, dict) else None
        if not isinstance(revs, list) or not revs:
            raise Unreadable(f"{self.path}: want {{\"revisions\": [{{id, doc, author, at}}, …]}}")
        for r in revs:
            if not isinstance(r, dict) or not isinstance(r.get("id"), int) or not isinstance(r.get("author"), str):
                raise Unreadable(f"{self.path}: a revision is {{id, doc, author, at}}, got {r!r}")
            try:
                r["doc"] = shape(r.get("doc"))
            except Refused as exc:
                raise Unreadable(f"{self.path}: revision {r['id']}: {exc}") from None
        return revs

    def current(self) -> dict:
        """{revision, doc}: the newest revision — revision 0 and DEFAULT when nobody ever chose."""
        revs = self._revisions()
        if not revs:
            return {"revision": 0, "doc": dict(DEFAULT)}
        return {"revision": revs[-1]["id"], "doc": revs[-1]["doc"]}

    def history(self, limit: int = 20) -> list[dict]:
        return [{"id": r["id"], "author": r["author"], "at": r.get("at")} for r in reversed(self._revisions())][:limit]

    def save(self, doc, base, author: str) -> dict:
        """A new revision from `doc` on top of `base` (the revision the page loaded) → {revision, doc}."""
        doc = shape(doc)
        if not isinstance(base, int) or isinstance(base, bool):
            raise Refused(f"base must be the revision the page loaded (a number), got {base!r}")
        if not author:
            raise Refused("author is required")
        with self._lock:
            revs = self._revisions()
            now = revs[-1]["id"] if revs else 0
            if base != now:
                raise Conflict(f"revision {base} is not the newest ({now} is): the newest is shown")
            was = revs[-1]["doc"] if revs else DEFAULT
            known = skins_mod.keys(self.skins)
            if doc["skin"] != was["skin"] and doc["skin"] != skins_mod.AUTO and doc["skin"] not in known:
                raise Refused(f"skin {doc['skin']!r} is not one of {skins_mod.AUTO}, {', '.join(known)}")
            revs.append({"id": now + 1, "doc": doc, "author": author, "at": self.clock()})
            self._write(revs[-HISTORY:])
            return {"revision": now + 1, "doc": doc}

    def _write(self, revs: list[dict]) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"revisions": revs}, fh, indent=1, sort_keys=True)
        os.replace(tmp, self.path)

    # ── what the pages carry ──────────────────────────────────────────────────────────────────────

    def view(self) -> dict:
        """GET /lb/appearance: the current revision, the skins of the moment and their CSS."""
        cur = self.current()
        return {**cur, "default": DEFAULT, "skins": json.loads(skins_mod.meta(self.skins)),
                "css": skins_mod.css(self.skins), "history": self.history()}

    def stamp(self, html: bytes, member: bool = False) -> bytes:
        """`html` with the skins, the current Appearance and the skins' CSS written into the three empty slots every
        page carries in its <head> — so skin.js applies the look BEFORE FIRST PAINT, with no request of its own. A page
        without the slots is returned unchanged (a page that loads no skin.js). A MEMBER's page carries
        <html data-role="member"> from the first byte (the edge told the gateway who asks): the switch, an admin's, is
        never drawn for them while access.js is still asking the gateway who they are."""
        cur = self.current()
        look = json.dumps({"revision": cur["revision"], "doc": cur["doc"], "default": DEFAULT}, separators=(",", ":"))
        if member:
            html = html.replace(b'<html lang="en">', b'<html lang="en" data-role="member">', 1)
        return (html.replace(b'<meta name="skins" content="">',
                             b'<meta name="skins" content="' + escape(skins_mod.meta(self.skins)).encode() + b'">', 1)
                    .replace(b'<meta name="appearance" content="">',
                             b'<meta name="appearance" content="' + escape(look).encode() + b'">', 1)
                    .replace(b'<style id="skins-css"></style>',
                             b'<style id="skins-css">' + skins_mod.css(self.skins).encode() + b'</style>', 1))
