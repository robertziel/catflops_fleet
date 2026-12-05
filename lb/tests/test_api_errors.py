"""EVERY ERROR BODY ON THE INFERENCE API IN ITS API'S SHAPE (vllm_lb/api_errors.py; operator 2026-12-05: "Ensure we
follow openai and anthropic API standards").

Anthropic (API reference, Errors): `{"type": "error", "error": {"type": <the reference's word for the status>,
"message"}}`; OpenAI: `{"error": {"message", "type", "param", "code"}}`. The gateway's own word is kept
(`details.error_code` / `code`), nothing a refusal said is dropped, and `/lb/` keeps the gateway's own shape.
"""
from __future__ import annotations

import http.client
import json

import pytest

from vllm_lb import api_errors
from tests.test_parallel_clusters import two_live  # noqa: F401 — the fixture

ANTHROPIC_DOC = {400: "invalid_request_error", 401: "authentication_error", 402: "billing_error",
                 403: "permission_error", 404: "not_found_error", 409: "conflict_error", 413: "request_too_large",
                 429: "rate_limit_error", 500: "api_error", 504: "timeout_error", 529: "overloaded_error",
                 503: "api_error", 405: "invalid_request_error", 411: "invalid_request_error",
                 415: "invalid_request_error", 502: "api_error"}
OURS = {"error": {"type": "model_required", "message": "name one", "tried": ["x"]}, "extra": 1}


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
@pytest.mark.parametrize("status,kind", sorted(ANTHROPIC_DOC.items()))
def test_an_anthropic_path_gets_anthropics_shape_with_the_type_for_its_status(path, status, kind):
    body = api_errors.standardize(path, {}, status, OURS)
    assert body == {"type": "error", "error": {"type": kind, "message": "name one",
                                               "details": {"error_code": "model_required", "tried": ["x"], "extra": 1}}}


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions", "/v1/responses",
                                  "/v1/audio/transcriptions", "/v1/models", "/v1/embeddings"])
@pytest.mark.parametrize("status", [400, 403, 404, 405, 413, 415, 500, 502, 503, 504])
def test_an_openai_path_gets_message_type_param_code(path, status):
    body = api_errors.standardize(path, {}, status, OURS)
    assert body == {"error": {"message": "name one", "type": "model_required", "param": None,
                              "code": "model_required", "tried": ["x"], "extra": 1}}


def test_models_asked_in_anthropics_dialect_are_anthropics():
    body = api_errors.standardize("/v1/models/x", {"anthropic-version": "2023-06-01"}, 404,
                                  {"error": {"type": "nope", "message": "m"}})
    assert body["type"] == "error" and body["error"]["type"] == "not_found_error"


@pytest.mark.parametrize("path,status,obj", [
    ("/lb/status", 400, OURS),                                    # the gateway's own API keeps its shape
    ("/v1/messages", 200, OURS),                                  # not an error
    ("/v1/messages", 400, {"type": "error", "error": {"type": "policy_blocked", "message": "killed"}}),  # deliberate
    ("/v1/chat/completions", 400, {"ok": False}),                 # no error field
])
def test_left_alone(path, status, obj):
    assert api_errors.standardize(path, {}, status, obj) is obj


def test_an_openai_body_already_standard_is_kept_as_is():
    std = {"error": {"message": "m", "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}
    assert api_errors.standardize("/v1/models/x", {}, 404, std) == std


def test_a_bare_error_string_is_a_message():
    assert api_errors.standardize("/v1/messages", {}, 500, {"error": "boom"}) == \
        {"type": "error", "error": {"type": "api_error", "message": "boom"}}


# ── through the gateway: refusals written in different places all come out standard ────────────────────────────

def _call(proxy, method, path, body=None, headers=None, raw=None):
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=20)
    conn.request(method, path, body=raw if raw is not None else (None if body is None else json.dumps(body)),
                 headers={"Content-Type": "application/json", **(headers or {})})
    r = conn.getresponse()
    return r.status, json.loads(r.read() or b"{}")


def _anthropic_ok(body, kind):
    assert set(body) == {"type", "error"} and body["type"] == "error", body
    assert body["error"]["type"] == kind and isinstance(body["error"]["message"], str), body


def _openai_ok(body):
    assert set(body) == {"error"} and {"message", "type", "param", "code"} <= set(body["error"]), body


def test_gateway_refusals_on_messages_are_anthropic_shaped(two_live):
    proxy, *_ = two_live
    status, body = _call(proxy, "GET", "/v1/messages")                       # 405: the method guard
    assert status == 405
    _anthropic_ok(body, "invalid_request_error")
    status, body = _call(proxy, "POST", "/v1/messages", {"model": "A", "max_tokens": 1},
                         headers={"X-Vllm-Role": "bogus"})                   # 403: an unknown role
    assert status == 403
    _anthropic_ok(body, "permission_error")
    assert body["error"]["details"]["error_code"] == "role_unknown"
    status, body = _call(proxy, "POST", "/v1/messages", {"model": "A", "max_tokens": 1},
                         headers={"X-Vllm-Role": "member", "X-Vllm-Models": "B"})   # 403: not granted
    assert status == 403
    _anthropic_ok(body, "permission_error")
    assert body["error"]["details"]["error_code"] == "model_not_granted"


def test_gateway_refusals_on_chat_completions_are_openai_shaped(two_live):
    proxy, *_ = two_live
    status, body = _call(proxy, "GET", "/v1/chat/completions")
    assert status == 405
    _openai_ok(body)
    assert body["error"]["code"] == "method_not_allowed"
    status, body = _call(proxy, "POST", "/v1/chat/completions", {"model": "A"},
                         headers={"X-Vllm-Role": "member", "X-Vllm-Models": "B"})
    assert status == 403
    _openai_ok(body)
    assert body["error"]["code"] == "model_not_granted"


def test_the_gateways_own_api_keeps_its_shape(two_live):
    proxy, *_ = two_live
    status, body = _call(proxy, "POST", "/lb/load-balancers/ghost/default-model", {"model": "B"})
    assert status == 404 and body == {"error": {"type": "load_balancer_unknown", "message": body["error"]["message"]}}


# ── review: overloaded_error only for what the client should retry ────────────

@pytest.mark.parametrize("kind,retry,want", [
    ("no_backend", True, "overloaded_error"), ("draining", True, "overloaded_error"),
    ("no_backend", False, "api_error"), ("model_not_served", True, "api_error"),
    ("model_not_loaded", True, "api_error"), ("model_not_routed", True, "api_error"),
])
def test_a_503_is_overloaded_only_when_retryable(kind, retry, want):
    body = api_errors.standardize("/v1/messages", {}, 503, {"error": {"type": kind, "message": "m"}}, retry=retry)
    assert body["error"]["type"] == want and body["error"]["details"]["error_code"] == kind
