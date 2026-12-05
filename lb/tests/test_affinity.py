"""The conversation → backend memory (vllm_lb/affinity.py): which box last served a conversation, so its next turn
goes back where its prompt cache is (router.choose `prefer`)."""
from vllm_lb.affinity import Affinity, key_of


def test_a_conversation_is_keyed_by_its_session_else_by_its_opening_messages():
    assert key_of("ab12cd34", {"messages": [{"role": "user", "content": "x"}]}) == "s:ab12cd34"
    one = {"system": "be terse", "messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"},
                                              {"role": "user", "content": "more"}]}
    later = {**one, "messages": one["messages"] + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "q"}]}
    other = {**one, "messages": [{"role": "user", "content": "something else"}]}
    assert key_of(None, one) == key_of(None, later) != key_of(None, other)
    assert key_of(None, {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}) == \
        key_of(None, {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                                   {"role": "assistant", "content": "a"}]})
    assert key_of(None, {}) is None and key_of(None, None) is None


def test_the_backend_that_served_a_conversation_is_preferred_until_it_ages_out():
    t = [100.0]
    a = Affinity(ttl_s=60, max_entries=10, clock=lambda: t[0])
    assert a.prefer("s:1") is None
    a.served("s:1", "http://a:8000")
    assert a.prefer("s:1") == "http://a:8000"
    t[0] += 61
    assert a.prefer("s:1") is None


def test_the_memory_is_bounded_oldest_dropped_first_and_a_none_key_is_ignored():
    a = Affinity(ttl_s=600, max_entries=2, clock=lambda: 0.0)
    for k in ("s:1", "s:2", "s:3"):
        a.served(k, f"http://{k}")
    assert a.prefer("s:1") is None and a.prefer("s:3") == "http://s:3"
    a.served(None, "http://x")
    assert a.prefer(None) is None


# ── through the gateway: two boxes serving one model ────────────────────────────────────────────────────────────────

import http.client
import json
import time

from tests.fakes import FakeBackend
from vllm_lb.config import Config, VllmBox
from vllm_lb.hub import Hub
from vllm_lb.proxy import Proxy


def _ask(port, session, text="hi"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    body = {"model": "qwen3.8:latest", "max_tokens": 8, "messages": [{"role": "user", "content": text}]}
    c.request("POST", "/v1/messages", json.dumps(body),
              {"Content-Type": "application/json", "X-Claude-Code-Session-Id": session})
    r = c.getresponse()
    r.read()
    return r.status


def test_a_conversations_turns_stay_on_the_box_that_served_its_first_while_it_has_room():
    a, b = FakeBackend(), FakeBackend()
    try:
        cfg = Config(endpoint_bind="", listen_host="127.0.0.1", listen_port=0, broker_enabled=False,
                     vllm_boxes=(VllmBox("box-a-gpu", "box-a", a.url), VllmBox("box-b-gpu", "box-b", b.url)))
        hub = Hub(cfg)
        for x in (a, b):
            hub.update_backend(x.url, live=True, served_models=("qwen3.8:latest",), last_probe_at=time.time(),
                               depth_known=True)
        p = Proxy(cfg, hub)
        p.start()
        try:
            assert _ask(p.port, "session-one-0001", "turn 0") == 200          # both idle: the url order picks one
            first, other = (a, b) if a.requests and any(r["method"] == "POST" for r in a.requests) else (b, a)
            # the first box now runs one request (room left): the shallowest queue alone would send every later turn
            # to the other
            hub.update_backend(first.url, running=1, waiting=0, last_probe_at=time.time())
            for i in range(1, 4):
                assert _ask(p.port, "session-one-0001", f"turn {i}") == 200
            for i in range(4):
                assert _ask(p.port, "session-two-0002", f"turn {i}") == 200
            boxes_of = {}
            for fake, name in ((a, "a"), (b, "b")):
                for r in fake.requests:
                    if r["method"] == "POST":
                        boxes_of.setdefault(r["headers"].get("x-claude-code-session-id"), set()).add(name)
            assert set(boxes_of) == {"session-one-0001", "session-two-0002"}, boxes_of
            one, two = ("a", "b") if first is a else ("b", "a")
            assert boxes_of == {"session-one-0001": {one}, "session-two-0002": {two}}, boxes_of
        finally:
            p.stop()
    finally:
        a.close()
        b.close()
