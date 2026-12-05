"""EVERY ERROR BODY THE GATEWAY WRITES ON THE INFERENCE API, in the shape of the API the client speaks.

The operator (2026-12-05): "Ensure we follow openai and anthropic API standards". The gateway's refusals were written
as `{"error": {"type": <its own word>, "message"}}` on every path — neither API's shape: an Anthropic SDK reads
`error.type` against its own list, an OpenAI SDK expects `param` and `code`. ONE place reshapes them all
(`standardize`, called by the handler's `send_json` for every status >= 400), so no refusal written anywhere in the
proxy — a 400 before routing, a 405, a 413 from the body reader, a 503, a 504 — can miss it:

  * ANTHROPIC — `/v1/messages`, `/v1/messages/count_tokens`, and `/v1/models[/<id>]` asked with `anthropic-version`
    (API reference, Errors): `{"type": "error", "error": {"type", "message"}}`, `error.type` the reference's word for
    the HTTP status (`ANTHROPIC_TYPES`; a 4xx it does not list is `invalid_request_error`, a 5xx `api_error`; a 503 is
    `overloaded_error` only when it is worth retrying — `RETRYABLE_503`). The
    gateway's own word (`model_required`, `no_backend`, …) and any field the refusal carried go in
    `error.details` — `details.error_code` is the reference's optional detail — so nothing a client or the log read
    before is lost.
  * OPENAI — every other `/v1/` path (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, audio, models):
    `{"error": {"message", "type", "param", "code"}}` — `type` and `code` the gateway's word, `param` null unless the
    refusal names one. Extra fields stay, additive.
  * Everything else (`/lb/…`, the page) is the gateway's own API and keeps its shape.

A body ALREADY in Anthropic's shape (`type: "error"` at the top) is left exactly as written: its writer chose the type
deliberately (a kill's `policy_blocked`, which Claude Code does not resend — request_kill.py; /v1/models' own 400/404).
"""
from __future__ import annotations

import urllib.parse
from typing import Mapping

#: Anthropic's error type per HTTP status (API reference, Errors).
ANTHROPIC_TYPES: Mapping[int, str] = {
    400: "invalid_request_error", 401: "authentication_error", 402: "billing_error", 403: "permission_error",
    404: "not_found_error", 409: "conflict_error", 413: "request_too_large", 429: "rate_limit_error",
    500: "api_error", 504: "timeout_error", 529: "overloaded_error",
}
#: THE 503s THAT ARE "TRY AGAIN SHORTLY": nothing can take the turn now but something is on its way, or the gateway is
#: restarting. Only these are `overloaded_error` (the reference's retryable 529 condition; a 503 is not in its table) —
#: and only when the answer does not say `x-should-retry: false`. Every other 503 (a model nobody serves, a member's
#: model not loaded, nothing coming) is `api_error`: a client retrying it would get the same answer.
RETRYABLE_503 = frozenset({"no_backend", "draining"})
#: Every type Anthropic's reference lists.
ANTHROPIC_TYPE_SET = frozenset(ANTHROPIC_TYPES.values())


def anthropic_type(status: int, kind: str | None = None, retry: bool = True) -> str:
    """Anthropic's word for `status`: the reference's, else `invalid_request_error` (4xx) / `api_error` (5xx); a 503
    is `overloaded_error` only for a retryable refusal (`RETRYABLE_503`, `retry`)."""
    if status == 503:
        return "overloaded_error" if retry and kind in RETRYABLE_503 else "api_error"
    return ANTHROPIC_TYPES.get(status) or ("invalid_request_error" if status < 500 else "api_error")


def protocol_of(path: str, headers: Mapping[str, str] | None = None) -> str | None:
    """`anthropic` | `openai` | None (not the inference API: the gateway's own shape)."""
    p = urllib.parse.urlsplit(path).path
    if p == "/v1/messages" or p.startswith("/v1/messages/"):
        return "anthropic"
    if (p == "/v1/models" or p.startswith("/v1/models/")) and headers is not None \
            and headers.get("anthropic-version") is not None:
        return "anthropic"
    return "openai" if p.startswith("/v1/") else None


def _parts(obj: dict) -> tuple[str | None, str, dict]:
    """(the gateway's word, the message, every other field — the error's own, then the body's top level)."""
    err = obj.get("error")
    if isinstance(err, dict):
        kind = err.get("type") if isinstance(err.get("type"), str) else None
        message = err.get("message")
        extra = {k: v for k, v in err.items() if k not in ("type", "message")}
    else:
        kind, message, extra = None, err, {}
    extra.update({k: v for k, v in obj.items() if k != "error"})
    return kind, message if isinstance(message, str) else ("" if message is None else str(message)), extra


def anthropic(status: int, kind: str | None, message: str, extra: dict | None = None, retry: bool = True) -> dict:
    """An Anthropic error body for `status`: the reference's type; the gateway's word and extras in `details`."""
    details = {**({"error_code": kind} if kind else {}), **(extra or {})}
    return {"type": "error", "error": {"type": anthropic_type(status, kind, retry), "message": message,
                                       **({"details": details} if details else {})}}


def openai(status: int, kind: str | None, message: str, extra: dict | None = None) -> dict:
    """An OpenAI error body: message, type, param, code — `type`/`code` the gateway's word (`api_error` /
    `invalid_request_error` by status when it has none), extras additive."""
    extra = dict(extra or {})
    word = kind or ("invalid_request_error" if status < 500 else "api_error")
    param = extra.pop("param", None)
    code = extra.pop("code", None) or word
    return {"error": {"message": message, "type": word, "param": param, "code": code, **extra}}


def standardize(path: str, headers: Mapping[str, str] | None, status: int, obj, *, retry: bool = True):
    """`obj` (an error body the gateway wrote with `status`) in the shape of the API `path` speaks — unchanged off the
    inference API, below 400, for a non-dict, and for a body already in Anthropic's shape (module docstring).
    `retry`: False when the answer carries `x-should-retry: false` (a 503 is then never `overloaded_error`)."""
    if status < 400 or not isinstance(obj, dict) or "error" not in obj:
        return obj
    proto = protocol_of(path, headers)
    if proto is None or obj.get("type") == "error":
        return obj
    kind, message, extra = _parts(obj)
    return (anthropic(status, kind, message, extra, retry) if proto == "anthropic"
            else openai(status, kind, message, extra))
