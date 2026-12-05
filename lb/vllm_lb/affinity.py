"""THE CACHE STAYS WITH ITS CONVERSATION — which backend last served a conversation, so its next turn goes back to it
(operator 2026-12-05: "send each conversation's next turn back to the box that already holds its cache, and use the
other box only when that one is full").

WHY. Two copies of one model on two boxes each keep their OWN prompt cache (the engine's prefix cache, in that box's
KV pool); nothing is shared between them. The router picked the shallowest queue, so a conversation's turns alternated
between boxes and each switch re-prefilled the whole prompt (~10k tokens for a coding-agent turn).

WHAT. `key_of` names a conversation: the client's session (request_queue.session_of) where it sends one, else a hash
of what opens it — the system prompt and the messages up to the first user turn, which every later turn of that
conversation repeats. `Affinity` remembers key → backend url for `ttl_s` after its last turn (past it the engine's
cache has likely moved on), at most `max_entries` (oldest dropped). The router PREFERS that backend while it has room
(router.choose `prefer`); full, gone or already tried for this request, the turn goes where the router sends it
anyway — the ordinary choice, not a substitute.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Callable

#: How long a conversation's backend is remembered after its last turn: a coding agent's next turn comes within
#: minutes; past half an hour the engine's prefix cache has most likely been reused by others.
TTL_S = 1800.0
#: The most conversations remembered (a few hundred bytes each).
MAX_ENTRIES = 4096


def key_of(session: str | None, body: dict | None) -> str | None:
    """The conversation a request belongs to (see the module) — None when nothing names one."""
    if session:
        return f"s:{session}"
    if not isinstance(body, dict):
        return None
    msgs = body.get("messages") if isinstance(body.get("messages"), list) else []
    opening = []
    for m in msgs:
        opening.append(m)
        if isinstance(m, dict) and m.get("role") == "user":
            break
    if not opening and body.get("system") is None:
        return None
    raw = json.dumps([body.get("system"), opening], sort_keys=True, default=str)
    return "c:" + hashlib.sha256(raw.encode()).hexdigest()[:16]


class Affinity:
    def __init__(self, ttl_s: float = TTL_S, max_entries: int = MAX_ENTRIES,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.ttl_s, self.max_entries, self.clock = ttl_s, max_entries, clock
        self._seen: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self._lock = threading.Lock()

    def prefer(self, key: str | None) -> str | None:
        """The url that last served conversation `key`, while remembered; else None."""
        if key is None:
            return None
        with self._lock:
            hit = self._seen.get(key)
            if hit is None:
                return None
            if self.clock() - hit[1] > self.ttl_s:
                del self._seen[key]
                return None
            return hit[0]

    def served(self, key: str | None, url: str) -> None:
        """Conversation `key`'s turn went to `url`."""
        if key is None:
            return
        with self._lock:
            self._seen[key] = (url, self.clock())
            self._seen.move_to_end(key)
            while len(self._seen) > self.max_entries:
                self._seen.popitem(last=False)
