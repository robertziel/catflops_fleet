"""THE DATAGRAM'S SIGNATURE — one definition for the sender (fleet_telemetry) and the gateway (vllm_lb/hw.py).

WHY (the security review of 2026-12-04): the gateway's start gate reads a box's MemAvailable off its sender's UDP
datagram (vllm_lb/fleet.py `start_memory_problem`), and a UDP datagram names its host in its own body: anyone on the
LAN could send "box-a has 120 GiB free" (a start that then crash-loops) or "box-a is full" (every start refused).
So every datagram carries `sig`, an HMAC-SHA256 of its CANONICAL form under a secret only the senders and the gateway
hold (HW_SENDER_SECRET / LB_HW_SECRET, the same value; required on both, never defaulted), and the gateway drops one
that does not verify.

THE CANONICAL FORM is the datagram's JSON without `sig`, keys sorted, no spaces, ASCII-escaped — what both sides
compute from the same decoded object, so neither key order nor whitespace on the wire matters; a value changed after
signing does. Python's float repr round-trips, so a figure decoded and re-encoded is the same text.

What it does not do: hide the figures (the datagram stays readable on the LAN). A REPLAY of a datagram a box really
sent carries its own signed `sampled_at`; the gateway keeps only a box's newest (vllm_lb/hw.py `receive`: one not newer
than the last accepted is dropped), so an old "empty box" cannot be played back once the box has spoken since. Stdlib
only: it runs inside the sender image.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any, Mapping

#: The field the signature travels in.
SIG = "sig"
#: The shortest secret either side accepts: an HMAC key is a password nobody types, so a short one is a mistake.
MIN_SECRET = 32


def canonical(data: Mapping[str, Any]) -> bytes:
    """The bytes the signature covers: `data` without `sig`, keys sorted, compact, ASCII."""
    return json.dumps({k: v for k, v in data.items() if k != SIG}, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode("ascii")


def signature(data: Mapping[str, Any], secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), canonical(data), hashlib.sha256).hexdigest()


def sign(data: Mapping[str, Any], secret: str) -> dict:
    """`data` with its `sig` — what the sender broadcasts."""
    return {**{k: v for k, v in data.items() if k != SIG}, SIG: signature(data, secret)}


def verified(data: Mapping[str, Any], secret: str) -> bool:
    """Does `data` carry a `sig` that `secret` made over it? False with no secret: nothing is trusted unsigned."""
    sig = data.get(SIG)
    return bool(secret) and isinstance(sig, str) and hmac.compare_digest(sig, signature(data, secret))
