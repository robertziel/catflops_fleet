"""WHICH CACHED KV A CLEAR DROPS — the scope: all of it, the least recently used share of it, or what was not used for
some minutes. The vocabulary kv_retention.py (the owner), kv_engines.py (each engine's call) and the panel share.

Operator, 2026-12-02: "Clear KV button should allow clear all, 25%, 50%, or older than 15min, 30min etc." and "ensure
KV garbage collection removes based on last time used, so cached context that last for 1h but is used frequently is not
removed". So a partial scope is always by LAST USE, never by age of creation: `share` is the least recently used share
of the cached tokens, `idle_min` every entry no request has used for that many minutes. A prefix used a minute ago is
never in either, however long ago it was first cached.

THE BODY of POST /lb/clusters/<name>/kv/clear: {"scope": "all" | {"share": f} | {"idle_min": m}} — one of them, said,
never a default (an empty body is refused naming the shapes). `MENU` is what the panel offers, in its order; the API
takes any share strictly between 0 and 1 and any whole minute up to a day — the furthest back an engine's own record of
last use reaches (SGLang's kv-evict-lru patch keeps one window per second of use for 86,400 s).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

#: The furthest back "not used for" reaches, in minutes: a day (the engine keeps last-use times that long).
IDLE_MIN_MAX = 24 * 60
#: How the body may name a scope, for a refusal to quote.
SHAPES = '{"scope": "all" | {"share": 0.25} | {"idle_min": 30}}'


@dataclass(frozen=True)
class KvScope:
    """One scope: `share` (0 < f < 1) or `idle_min` (whole minutes), or neither — all of it."""

    share: float | None = None
    idle_min: int | None = None

    @property
    def whole(self) -> bool:
        """Does it drop everything (the engine's flush, not its last-use walk)?"""
        return self.share is None and self.idle_min is None

    @property
    def key(self) -> str:
        """A stable word for it: "all", "share:0.25", "idle:30" — the panel's option value."""
        return "all" if self.whole else f"share:{self.share:g}" if self.share is not None else f"idle:{self.idle_min}"

    @property
    def label(self) -> str:
        """What the panel and the events call it."""
        if self.whole:
            return "all"
        if self.share is not None:
            return f"least used {self.share * 100:g} %"
        return f"unused {self.idle_min} min"

    def view(self) -> Any:
        """Its body form: "all", {"share": f} or {"idle_min": m}."""
        return "all" if self.whole else {"share": self.share} if self.share is not None else {"idle_min": self.idle_min}

    def engine_body(self) -> dict:
        """What an engine's last-use evict takes: {"share": f} or {"older_than_s": seconds}."""
        if self.whole:
            raise ValueError("all is the engine's flush, not a last-use evict")
        return {"share": self.share} if self.share is not None else {"older_than_s": self.idle_min * 60}


ALL = KvScope()
#: What the panel offers, in this order.
MENU: tuple[KvScope, ...] = (ALL, KvScope(share=0.25), KvScope(share=0.5),
                             KvScope(idle_min=15), KvScope(idle_min=30), KvScope(idle_min=60))


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def parse(body: Any) -> KvScope:
    """The scope a clear's JSON body names — or ValueError saying what it takes."""
    if not isinstance(body, Mapping) or set(body) != {"scope"}:
        raise ValueError(f"the body names one scope: {SHAPES}")
    raw = body["scope"]
    if raw == "all":
        return ALL
    if not isinstance(raw, Mapping) or len(raw) != 1 or not set(raw) <= {"share", "idle_min"}:
        raise ValueError(f"scope is \"all\", {{\"share\": f}} or {{\"idle_min\": m}}, got {raw!r}")
    if "share" in raw:
        share = raw["share"]
        if not _number(share) or not 0 < share < 1:
            raise ValueError(f"share is a fraction above 0 and below 1 (all is \"all\"), got {share!r}")
        return KvScope(share=float(share))
    idle = raw["idle_min"]
    if not isinstance(idle, int) or isinstance(idle, bool) or not 0 < idle <= IDLE_MIN_MAX:
        raise ValueError(f"idle_min is whole minutes from 1 to {IDLE_MIN_MAX}, got {idle!r}")
    return KvScope(idle_min=idle)
