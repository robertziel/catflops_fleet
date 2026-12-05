"""THE DEFAULT MODEL TAG — which model a load balancer's requests naming no model reach, chosen by the operator.

The operator's words (2026-12-05): "is there default model, can we define it? Ensure we follow openai and anthropic API
standards. Tag would be nice, once tagged, it should be default forever till changed or offline, then take first not
offline one".

THERE IS ONE DEFAULT, and it already existed before this module: a request naming no model is LOOSE on its task's
default load balancer (on a load balancer's own port: that one), which walks its `loose` order and gives the request to
the first READY server (load_balancers.resolve, step 5). The tag sits in front of that walk — never beside it:

  * SCOPE   one tag per LOAD BALANCER (a model name, served name or ref). An unnamed request is routed per load
            balancer — the main port's goes to its task's default one, a load balancer's own port is that one — so a
            client talking to one port reaches exactly one tag. A per-gateway tag could name a chat model for a
            transcription load balancer; a per-server one is what `loose` already orders.
  * TAGGED  the tagged model is the default while an attached server serving it is READY (live and, a cluster head,
            held by its loop — `Candidate.ready`, the one definition routing uses) and answers the request's protocol.
  * OFFLINE no such server: the request goes to the first ready server of the load balancer's `loose` order — the
            operator's written order of exactly this walk (fleet file `load_balancers.<name>.loose`, which /v1/models
            follows: the default route's models first). The operator chose this substitution, so it is allowed — and
            it is SAID on every answer: `X-Fleet-Default: substitute; model=<served>; tagged=<tag>`, /v1/models
            (`default_reason`, `default_tagged`), /lb/status (`default_model`) and the panel.
  * NONE    nothing ready: the waiting route of before (a cluster starting is waited for — the tagged one first), then
            the 503 in each API's own error shape (proxy `_refuse`).
  * BACK    the tag is "forever till changed": it is kept while its model is offline, and the moment a server serving
            it is ready again it is the default again.
  * ALIAS   `default` (load_balancers.ALIAS): a request naming it is a request naming no model; /v1/models lists it as
            its own entry (`default_of`: the model it reaches now), so a strict client validating `model` against the
            listing can send it. The answer's `model` is the REAL model that served (router.rewrite_model sets the
            engine's own name; the engine echoes it), never the alias.

WHERE: one JSON file in the LB's state directory (`path_for`: beside the cluster switches, `<state>/default-model.json`)
— runtime state like cluster intent, never the fleet file (a deployment is configuration; this is the operator's
runtime choice, set and cleared from the panel). Written whole or not at all (atomic.write_json); read once at boot and
handed to the hub (`Hub.set_default_tags`), so every routing question (the choice, /v1/models, the 503's words) reads
the same tags from the same snapshot.

NO FALLBACK on the file: one that cannot be read is REFUSED — its error is in the view (/lb/status names it), no tag is
read from it, and a write is refused until the operator clears it (never overwritten unread).
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading

from vllm_lb.atomic import write_json
from vllm_lb.load_balancers import ALIAS

log = logging.getLogger("vllm_lb.default_model")

__all__ = ["ALIAS", "FILE", "TAGGED", "SUBSTITUTE", "RULE", "HEADER", "TagRefused", "DefaultTags", "path_for",
           "header"]

#: The file's name in the LB's state directory.
FILE = "default-model.json"
#: Route.default's words: which default took a loose request. TAG_UNREADABLE: the tag file could not be read — the
#: loose order answered, and every answer says the tag is unknown (never a quiet `rule`).
TAGGED, SUBSTITUTE, RULE, TAG_UNREADABLE = "tagged", "substitute", "rule", "tag_unreadable"
#: A header parameter value that needs no quoting (RFC 8941 token-ish: what a model id usually is).
_BARE = re.compile(r"[A-Za-z0-9!#$%&'*+.^_`|~/:@-]+")
#: The response header naming which default answered a request that named no model (or the alias).
HEADER = "X-Fleet-Default"


class TagRefused(ValueError):
    """A tag write that is refused, with the HTTP status the API answers it with."""

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(message)
        self.status, self.kind = status, kind


def path_for(cfg) -> str:
    """The tag file of the gateway whose Config is `cfg`: in its state directory — the directory of its switch root
    (`state_root`, else `cluster_state_path`), where the cluster switches and boxes files live."""
    return os.path.join(os.path.dirname(cfg.state_root or cfg.cluster_state_path), FILE)


def _value(v: str) -> str:
    """A parameter value as RFC 8941 writes one: bare when it is token-like, else a quoted string (backslash and `"`
    escaped) — a model id holding `;`, `=` or a space cannot break the header apart."""
    if _BARE.fullmatch(v):
        return v
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def header(reason: str, model: str, tagged: str | None) -> str:
    """`X-Fleet-Default`'s value: `tagged; model=<m>` | `substitute; model=<served>; tagged=<tag>` | `rule; model=<m>`
    | `tag_unreadable; model=<m>` — values quoted where they need it (`_value`)."""
    return f"{reason}; model={_value(model)}" + (f"; tagged={_value(tagged)}" if reason == SUBSTITUTE and tagged else "")


class DefaultTags:
    """The tags on disk at `path`: load balancer name -> {model, by, at}. Thread-safe; every write is whole."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._tags: dict[str, dict] = {}
        #: Why the file could not be read ("" when it could, or there is none): said in the view, writes refused.
        self.error = ""
        self._load()

    def _load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as fh:
                doc = json.load(fh)
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            self.error = f"{self.path} is unreadable: {exc}"
            log.error("[default-model] %s — no tag is read from it; clear it to tag again", self.error)
            return
        tags = doc.get("tags") if isinstance(doc, dict) else None
        if not isinstance(tags, dict) or not all(
                isinstance(k, str) and isinstance(v, dict) and isinstance(v.get("model"), str) and v["model"]
                for k, v in tags.items()):
            self.error = f"{self.path} is no tag file: expected {{\"tags\": {{<load balancer>: {{\"model\": ...}}}}}}"
            log.error("[default-model] %s — no tag is read from it; clear it to tag again", self.error)
            return
        self._tags = {k: {"model": v["model"], "by": v.get("by") or "", "at": v.get("at")} for k, v in tags.items()}

    def _write(self, tags: dict) -> None:
        """The whole file, or TagRefused 500 `tag_not_written` naming the path and why — the tag in memory is then
        unchanged (the caller swaps it only after this returns)."""
        try:
            write_json(self.path, {"tags": tags})
        except OSError as exc:
            raise TagRefused(500, "tag_not_written", f"the tag file {self.path} was not written: {exc}") from None

    def tags(self) -> dict[str, str]:
        """load balancer -> its tagged model: what routing reads (`resolve(..., tags=)`)."""
        with self._lock:
            return {k: v["model"] for k, v in self._tags.items()}

    def view(self) -> dict[str, dict]:
        """load balancer -> {model, by, at}: who tagged what, when."""
        with self._lock:
            return {k: dict(v) for k, v in self._tags.items()}

    def set(self, lb: str, model: str, *, by: str, at: float) -> str | None:
        """Tag `model` as `lb`'s default; returns the model it replaced (None: none)."""
        with self._lock:
            if self.error:
                raise TagRefused(409, "tag_file_unreadable", f"{self.error}: clear the tag to start a new file")
            was = self._tags.get(lb, {}).get("model")
            nxt = {**self._tags, lb: {"model": model, "by": by, "at": at}}
            self._write(nxt)
            self._tags = nxt
            return was

    def clear(self, lb: str) -> str | None:
        """Remove `lb`'s tag; returns the model it named (None: there was none). On an unreadable file: starts a new
        one without `lb` — the operator's explicit clear is the one write that may replace what could not be read."""
        with self._lock:
            if self.error:
                self._write({})
                self.error, self._tags = "", {}
                return None
            if lb not in self._tags:
                return None
            nxt = {k: v for k, v in self._tags.items() if k != lb}
            self._write(nxt)
            was = self._tags[lb]["model"]
            self._tags = nxt
            return was
