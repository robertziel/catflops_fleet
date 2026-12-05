"""INFORM, NEVER REFUSE — the one rule every recipe guard follows when a server is started (operator 2026-12-05: "we
should never refuse, we should inform, all guards should follow that rule when running recipe").

A guard that judges whether a Start is WISE — a box held by another server, memory past a box's pool, a box's live
MemAvailable short of what the engine needs, a build or fetch beside a running server — answers 409 with its sentence
AND `overridable: true` and its `warnings`. The operator's own `anyway: true` on the same request starts it: the
warnings travel in the answer (and on a provisioning job), the gateway logs them, nothing is refused. That is the
operator's explicit choice, never a fallback the code makes for them.

Or the operator's `wait: true`: the Start is queued and the gateway starts it by itself once the holder has unloaded
and the place warns of nothing (servers_api `waiting`), never beside it.

What is NOT a judgement stays a refusal, because nothing could start: a box that has not passed box setup (no ssh, no
docker), hardware that cannot run the recipe at all, an image no box holds, a malformed request.
"""
from __future__ import annotations

#: The request key that says "start it anyway" — JSON true only.
ANYWAY = "anyway"
#: The request key that says "wait until the box is free, then start it" (operator 2026-12-05: "Start waits for
#: unload") — JSON true only: a Start a guard would warn about is queued (servers_api `waiting`) and launched by the
#: gateway's tick once its place warns of nothing; a refusal no wait can mend still refuses.
WAIT = "wait"


def anyway_of(body: dict) -> bool:
    """The body's `anyway` (False when absent); ValueError when it is not a boolean."""
    value = body.get(ANYWAY, False)
    if not isinstance(value, bool):
        raise ValueError(f"`{ANYWAY}` must be true or false")
    return value


def overridable(status: int, error_type: str, message: str, warnings, **extra) -> tuple[int, dict]:
    """The refusal an operator may override: (status, body) with `overridable: true` and the `warnings` a Start with
    `anyway: true` would carry."""
    return status, {"error": {"type": error_type, "message": message, "overridable": True,
                              "warnings": list(warnings), **extra}}


def by_server(blockers) -> tuple[list[dict], list[dict]]:
    """(overridable, hard): a blocker another SERVER causes (its `server` named — a holder, a pool past its sum, an
    orphan's engine) is a judgement the operator may override; one with no server (a box that has not passed box
    setup, an unlabeled rank nobody's switch holds) is not."""
    soft = [b for b in blockers if b.get("server") is not None]
    return soft, [b for b in blockers if b.get("server") is None]
