"""EACH LOAD BALANCER LISTENS ON ITS OWN PORT (vllm_lb/proxy.py `_lb_listeners`; vllm_lb/endpoints.py).

A request on a load balancer's port is routed through THAT load balancer alone; the port answers the inference API
only (GET /v1/models, POST /v1/*) and nothing of the gateway's own surface. A port set, changed or cleared on the board
is written to the fleet file and its listener opened or closed at once — no restart. A port the host will not give
the gateway refuses the write, naming why, with the file unchanged.
"""
from __future__ import annotations

from tests.error_word import code_of, said

import http.client
import json
import socket
from dataclasses import replace

import pytest

from tests.fakes import FakeBackend, held_port
from tests.fleet_files import PARALLEL, head_at, write
from tests.test_parallel_clusters import HELD
from tests.wiring import WIRING
from vllm_lb.config import Config
from vllm_lb.hub import Hub


def _call(port, method, path, body=None, host=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    headers = {"Content-Type": "application/json"}
    if host is not None:
        headers["Host"] = host
    conn.request(method, path, body=None if body is None else json.dumps(body).encode(), headers=headers)
    r = conn.getresponse()
    return r.status, json.loads(r.read() or b"{}")


def _refused(port) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
    except ConnectionRefusedError:
        return True
    return False


@pytest.fixture
def side(tmp_path):
    """The pair (serving `A`) on load balancer `chat` (port p1) and gui (serving `B`) on load balancer `side` (port p2),
    behind a real Proxy whose endpoint range holds both and a third, free port p3. Yields
    (proxy, (p1, p2, p3), pair_head, gui_head, fleet_path)."""
    from vllm_lb.cluster_run import ClusterRun
    from vllm_lb.proxy import Proxy
    p1, p2, p3 = sorted(held_port() for _ in range(3))
    a, b = FakeBackend(served=("A",)), FakeBackend(served=("B",))
    text = (head_at(PARALLEL, a.url).replace("http://198.51.100.20:8000", b.url)
            .replace("  gui:\n    load_balancer: chat\n", "  gui:\n    load_balancer: side\n")
            .replace("chat: {port: none, task: chat,", f"chat: {{port: {p1}, task: chat,"))
    text += f"  side: {{port: {p2}, task: chat, default: false, names: [], loose: [gui]}}\n"
    path = write(tmp_path, text)
    cfg = replace(Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_ENDPOINT_PORTS": f"{p1}-{p3}",
                                   "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": path,
                                   "LB_SERVER_STATE": str(tmp_path / "c.json")}),
                  listen_host="127.0.0.1", listen_port=0, connect_timeout_s=2.0, first_byte_timeout_s=10.0,
                  broker_enabled=False)
    hub = Hub(cfg)
    for name, head, model in (("pair", a, "A"), ("gui", b, "B")):
        hub.update_backend(head.url, live=True, served_models=(model,), max_model_len=4096, depth_known=True)
        hub.set_cluster({**hub.cluster_views[name], **HELD, "state": "running"}, name)
    proxy = Proxy(cfg, hub, run=ClusterRun(cfg, hub, None))
    proxy.start()
    yield proxy, (p1, p2, p3), a, b, path
    proxy.stop()
    a.close()
    b.close()


def _models(head) -> list[str]:
    return [json.loads(r["body"])["model"] for r in head.requests if r["method"] == "POST"]


def test_a_request_naming_no_model_on_a_load_balancers_port_walks_that_one_only(side):
    _, (p1, p2, _), a, b, _ = side
    assert _call(p2, "POST", "/v1/messages", {"max_tokens": 1})[0] == 200
    assert _call(p1, "POST", "/v1/messages", {"max_tokens": 1})[0] == 200
    assert _models(b) == ["B"] and _models(a) == ["A"]


def test_a_model_another_load_balancer_serves_is_refused_on_this_port_naming_no_other(side):
    _, (p1, p2, _), a, b, _ = side
    status, body = _call(p2, "POST", "/v1/messages", {"model": "A", "max_tokens": 1})
    assert status == 503 and body["error"]["details"]["error_code"] == "model_not_served"
    assert "chat" not in body["error"]["message"] and str(p1) not in body["error"]["message"]
    assert _models(a) == [] and _models(b) == [], "never relayed across"


def test_the_main_port_still_routes_every_load_balancer_by_the_model_named(side):
    proxy, _, a, b, _ = side
    assert _call(proxy.port, "POST", "/v1/messages", {"model": "B", "max_tokens": 1})[0] == 200
    assert _models(b) == ["B"]


def test_models_on_a_load_balancers_port_lists_its_servers_models_only(side):
    proxy, (p1, p2, _), _, _, _ = side
    assert [m["id"] for m in _call(p2, "GET", "/v1/models")[1]["data"]] == ["B", "default"]
    assert [m["id"] for m in _call(p1, "GET", "/v1/models")[1]["data"]] == ["A", "default"]
    assert sorted(m["id"] for m in _call(proxy.port, "GET", "/v1/models")[1]["data"]) == ["A", "B", "default"]


@pytest.mark.parametrize("method, path", [("GET", "/lb/status"), ("GET", "/"), ("POST", "/lb/load-balancers"),
                                          ("GET", "/lb/board"), ("GET", "/v1/messages")])
def test_a_load_balancers_port_answers_the_inference_api_only(side, method, path):
    _, (_, p2, _), _, _, _ = side
    status, body = _call(p2, method, path, {} if method == "POST" else None)
    assert status in (404, 405) and code_of(body) in ("endpoint_inference_only", "method_not_allowed")


def test_a_load_balancers_port_answers_only_to_its_own_names(side):
    _, (_, p2, _), _, _, _ = side
    assert _call(p2, "GET", "/v1/models", host=f"127.0.0.1:{p2}")[0] == 200
    assert _call(p2, "GET", "/v1/models", host="rebound.example")[0] == 421


def test_a_load_balancers_port_answers_to_every_host_lb_endpoint_urls_names_at_that_port(side):
    """LB_ENDPOINT_URLS names the host a client on each network dials (here docker=http://vllm-lb): that host AT THE
    LOAD BALANCER'S PORT is a name it is reached by — so a port set on the board answers its LAN or docker clients at
    once, with no LB_ALLOWED_HOSTS edit and no restart. The same host at another port is not."""
    proxy, (_, p2, p3), _, _, _ = side
    assert _call(p2, "GET", "/v1/models", host=f"vllm-lb:{p2}")[0] == 200
    assert _call(p2, "GET", "/v1/models", host="vllm-lb:8010")[0] == 421
    assert _call(proxy.port, "POST", "/lb/load-balancers/side", {"port": p3})[0] == 200
    assert _call(p3, "GET", "/v1/models", host=f"vllm-lb:{p3}")[0] == 200
    assert _call(proxy.port, "GET", "/lb/status", host=f"vllm-lb:{proxy.port}")[0] == 421, \
        "the main port's names are LB_ALLOWED_HOSTS' alone"


def test_a_port_set_on_the_board_listens_at_once_and_the_old_one_stops(side):
    proxy, (p1, p2, p3), _, b, path = side
    status, body = _call(proxy.port, "POST", "/lb/load-balancers/side", {"port": p3})
    assert status == 200, body
    assert f"port: {p3}" in open(path).read()
    assert [m["id"] for m in _call(p3, "GET", "/v1/models")[1]["data"]] == ["B", "default"]
    assert _refused(p2), "the old port is closed"
    status, _ = _call(proxy.port, "POST", "/lb/load-balancers/side", {"port": None})
    assert status == 200 and _refused(p3)


def test_a_new_load_balancer_with_a_port_listens_without_a_restart(side):
    proxy, (_, p2, p3), _, _, path = side
    _call(proxy.port, "POST", "/lb/load-balancers/side", {"port": None})
    status, body = _call(proxy.port, "POST", "/lb/load-balancers",
                         {"name": "spare", "task": "chat", "default": False, "port": p3})
    assert status in (200, 201), body
    assert _call(p3, "GET", "/v1/models")[1]["data"] == [], "a load balancer with no server serves nothing"


def test_a_port_the_host_will_not_give_refuses_the_write_and_changes_nothing(side):
    proxy, (p1, p2, p3), _, _, path = side
    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen()
    try:
        port = taken.getsockname()[1]
        before = open(path).read()
        wide = replace(proxy.cfg, endpoint_ports=(min(port, p1), max(port, p3)))
        proxy.cfg = wide
        status, body = _call(proxy.port, "POST", "/lb/load-balancers/side", {"port": port})
        assert status == 409 and code_of(body) == "port_unavailable", body
        assert str(port) in body["error"]["message"]
        assert open(path).read() == before, "nothing written"
        assert _call(p2, "GET", "/v1/models")[0] == 200, "the old listener still answers"
    finally:
        taken.close()


def test_a_port_outside_the_published_range_is_refused_naming_it(side):
    proxy, (_, p2, p3), _, _, path = side
    status, body = _call(proxy.port, "POST", "/lb/load-balancers/side", {"port": p3 + 1 if p3 < 65535 else 1})
    assert status == 409 and "LB_ENDPOINT_PORTS" in body["error"]["message"]


def test_a_stop_closes_every_listener(side):
    proxy, (p1, p2, _), _, _, _ = side
    proxy.stop()
    assert _refused(p1) and _refused(p2)


# ── what the panel reads: each load balancer's endpoint, per network, and the range a new one picks from ──────────

def test_the_board_states_each_load_balancers_endpoint_per_network_and_the_lowest_open_port(side):
    proxy, (p1, p2, p3), _, _, _ = side
    status, board = _call(proxy.port, "GET", "/lb/board")
    assert status == 200
    side_lb = next(lb for lb in board["load_balancers"] if lb["name"] == "side")
    assert side_lb["port"] == p2
    assert side_lb["endpoint"] == {"port": p2, "bind": "127.0.0.1", "missing": None, "networks": [
        {"network": "loopback", "url": f"http://127.0.0.1:{p2}", "openai_base_url": f"http://127.0.0.1:{p2}/v1",
         "anthropic_base_url": f"http://127.0.0.1:{p2}"},
        {"network": "docker", "url": f"http://vllm-lb:{p2}", "openai_base_url": f"http://vllm-lb:{p2}/v1",
         "anthropic_base_url": f"http://vllm-lb:{p2}"}]}
    assert board["endpoints"] == {"first": p1, "last": p3, "bind": "127.0.0.1", "free": p1 + 1 if p1 + 1 not in (p2,)
                                  else p1 + 2}


def test_the_board_states_the_protocols_each_server_answers(side):
    proxy, _, _, _, _ = side
    rows = {s["name"]: s for s in _call(proxy.port, "GET", "/lb/board")[1]["servers"]}
    assert rows["gui"]["protocols"] == ["anthropic_messages", "openai_chat"]


def test_a_load_balancer_with_no_port_says_set_a_port(side):
    proxy, _, _, _, _ = side
    _call(proxy.port, "POST", "/lb/load-balancers/side", {"port": None})
    side_lb = next(lb for lb in _call(proxy.port, "GET", "/lb/load-balancers")[1]["load_balancers"]
                   if lb["name"] == "side")
    assert side_lb["endpoint"]["port"] is None and side_lb["endpoint"]["networks"] == []
    assert side_lb["endpoint"]["missing"].startswith("no endpoint: set a port")


# ── security review 2026-12-04: what a LAN client can do to a load balancer's port ────────────────────────────────

import time  # noqa: E402

from vllm_lb import endpoints, proxy as proxy_mod  # noqa: E402


def _raw(port, data: bytes, wait=5.0) -> bytes:
    s = socket.create_connection(("127.0.0.1", port), timeout=wait)
    s.sendall(data)
    out = b""
    try:
        while chunk := s.recv(65536):
            out += chunk
    except socket.timeout:
        pass
    s.close()
    return out


def test_a_body_over_the_cap_is_413_before_it_is_read(side):
    _, (_, p2, _), _, b, _ = side
    head = (f"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{p2}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {endpoints.LB_PORT_BODY_MAX_BYTES + 1}\r\n\r\n{{}}").encode()
    out = _raw(p2, head)
    assert out.startswith(b"HTTP/1.1 413") and b"body_too_large" in out and b"Connection: close" in out
    assert _models(b) == []


def test_a_chunked_body_over_the_cap_is_413(side, monkeypatch):
    _, (_, p2, _), _, b, _ = side
    monkeypatch.setattr(proxy_mod._LbHandler, "body_cap", 1000)
    chunk = b"x" * 600
    req = (f"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{p2}\r\nContent-Type: application/json\r\n"
           f"Transfer-Encoding: chunked\r\n\r\n").encode() + (b"258\r\n" + chunk + b"\r\n") * 2 + b"0\r\n\r\n"
    out = _raw(p2, req)
    assert out.startswith(b"HTTP/1.1 413") and _models(b) == []


def test_the_main_port_keeps_no_body_cap(side):
    assert proxy_mod._Handler.body_cap is None, "the panel's own uploads are the operator's, behind its sign-in"


def test_a_load_balancers_port_handler_carries_the_stated_timeout_and_body_cap():
    assert proxy_mod._LbHandler.timeout == endpoints.LB_PORT_TIMEOUT_S == 60
    assert proxy_mod._LbHandler.body_cap == endpoints.LB_PORT_BODY_MAX_BYTES == 32 * 1024 * 1024
    assert proxy_mod._LbHandler.request_deadline_s == endpoints.LB_PORT_REQUEST_DEADLINE_S == 120
    assert endpoints.LB_PORT_CONNECTIONS_MAX == 64


def test_a_client_that_stops_sending_is_cut_off_after_the_stated_timeout(side, monkeypatch):
    _, (_, p2, _), _, _, _ = side
    monkeypatch.setattr(proxy_mod._LbHandler, "timeout", 0.5)
    s = socket.create_connection(("127.0.0.1", p2), timeout=5)
    s.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: x")
    t0 = time.monotonic()
    assert s.recv(100) == b"" and time.monotonic() - t0 < 4, "the gateway closed the stalled connection"
    s.close()
    assert proxy_mod._LbHandler.timeout == 0.5 and endpoints.LB_PORT_TIMEOUT_S > 0


def test_connections_past_the_cap_are_503_at_once(side):
    proxy, (_, p2, _), _, _, _ = side
    import threading
    proxy._lb_listeners[p2].slots = threading.BoundedSemaphore(1)
    hold = socket.create_connection(("127.0.0.1", p2), timeout=5)       # an idle client takes the one place
    time.sleep(0.3)
    out = _raw(p2, f"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{p2}\r\n\r\n".encode())
    assert out.startswith(b"HTTP/1.1 503") and b"too_many_connections" in out
    hold.close()
    time.sleep(0.3)
    assert _call(p2, "GET", "/v1/models")[0] == 200, "the place is given back when the client goes"
    assert endpoints.LB_PORT_CONNECTIONS_MAX > 0


def test_a_priority_from_a_load_balancers_port_is_refused_naming_it(side):
    proxy, (_, p2, _), _, b, _ = side
    conn = http.client.HTTPConnection("127.0.0.1", p2, timeout=10)
    conn.request("POST", "/v1/messages", body=json.dumps({"model": "B", "max_tokens": 1}).encode(),
                 headers={"Content-Type": "application/json", "X-Priority": "-5"})
    r = conn.getresponse()
    body = json.loads(r.read())
    assert r.status == 400 and code_of(body) == "priority_not_allowed" and "X-Priority" in body["error"]["message"]
    status, body = _call(p2, "POST", "/v1/messages", {"model": "B", "max_tokens": 1, "priority": -5})
    assert status == 400 and code_of(body) == "priority_not_allowed" and "priority" in body["error"]["message"]
    assert _models(b) == [], "never sent"


@pytest.mark.parametrize("path", ["/v1/../lb/servers", "/v1/messages;x", "/v1//messages", "/v1/m%65ssages",
                                  "/v1/completions", "/v1/load_lora_adapter", "/v1/responses"])
def test_a_load_balancers_port_relays_only_the_stated_inference_paths(side, path):
    _, (_, p2, _), _, b, _ = side
    out = _raw(p2, (f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{p2}\r\nContent-Type: application/json\r\n"
                    f"Content-Length: 2\r\n\r\n{{}}").encode())
    assert out.startswith(b"HTTP/1.1 404") and b"endpoint_inference_only" in out, out[:200]
    assert _models(b) == []


def test_a_stated_path_with_a_query_is_relayed(side):
    _, (_, p2, _), _, b, _ = side
    assert _call(p2, "POST", "/v1/messages?beta=true", {"max_tokens": 1})[0] == 200 and _models(b) == ["B"]


def test_a_504_on_a_load_balancers_port_names_no_backend_address(side):
    proxy, (_, p2, _), a, b, _ = side
    proxy.cfg = replace(proxy.cfg, first_byte_timeout_s=0.5)
    b.first_byte_delay_s = 3
    status, body = _call(p2, "POST", "/v1/messages", {"max_tokens": 1})
    assert status == 504 and "backend" not in body["error"] and b.url not in json.dumps(body)
    a.first_byte_delay_s = 3
    status, body = _call(proxy.port, "POST", "/v1/messages", {"model": "A", "max_tokens": 1})
    assert status == 504 and said(body)["backend"] == a.url, "the main port's answer is unchanged"


def test_a_swap_that_fails_while_applied_gives_its_bound_port_back(side, monkeypatch):
    proxy, (_, p2, p3), _, _, _ = side

    def boom(*_a, **_k):
        raise RuntimeError("the run refused mid-apply")
    monkeypatch.setattr(proxy.run, "apply_swap", boom)
    status, _ = _call(proxy.port, "POST", "/lb/load-balancers/side", {"port": p3})
    assert status >= 500
    assert _refused(p3), "the listener the plan bound is closed again"


def test_a_write_that_fails_after_the_plan_bound_its_port_gives_the_port_back(side, monkeypatch):
    """The plan binds the new port first; the fleet file's write then fails (the disk refuses the atomic write): the
    new port is closed again, the old one still answers, and the file is unchanged (review 2026-12-04)."""
    from vllm_lb import fleet_store
    proxy, (_, p2, p3), _, _, path = side
    before = open(path).read()

    def refuse(*_a, **_k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(fleet_store.atomic, "write_bytes", refuse)
    status, body = _call(proxy.port, "POST", "/lb/load-balancers/side", {"port": p3})
    assert status >= 500 and "No space left" in json.dumps(body), body
    assert _refused(p3), "the port the plan bound is closed again"
    assert _call(p2, "GET", "/v1/models")[0] == 200, "the old port still answers"
    assert open(path).read() == before


# ── security re-check 2026-12-04: the chunked framing, the read deadline, the content type, what a reply tells ──────

def _post_raw(port, head_extra: str, body: bytes = b"", wait=8.0) -> bytes:
    return _raw(port, (f"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n"
                       f"{head_extra}\r\n").encode() + body, wait)


def test_a_chunk_size_line_past_its_bound_is_400_without_reading_on(side):
    _, (_, p2, _), _, b, _ = side
    out = _post_raw(p2, "Transfer-Encoding: chunked\r\n", b"1" * (endpoints.CHUNK_LINE_MAX_BYTES * 4))
    assert out.startswith(b"HTTP/1.1 400") and b"bad_chunked_body" in out and _models(b) == []


def test_a_chunk_size_that_is_not_hex_is_400(side):
    _, (_, p2, _), _, b, _ = side
    out = _post_raw(p2, "Transfer-Encoding: chunked\r\n", b"zz\r\nab\r\n0\r\n\r\n")
    assert out.startswith(b"HTTP/1.1 400") and b"bad_chunked_body" in out and _models(b) == []


@pytest.mark.parametrize("trailers", [
    lambda: b"".join(b"X-T%d: v\r\n" % i for i in range(endpoints.CHUNK_TRAILERS_MAX + 1)),
    lambda: b"X-Long: " + b"v" * (endpoints.CHUNK_TRAILER_LINE_MAX_BYTES * 2) + b"\r\n",
])
def test_trailers_past_their_bounds_are_400(side, trailers):
    _, (_, p2, _), _, b, _ = side
    out = _post_raw(p2, "Transfer-Encoding: chunked\r\n", b"2\r\n{}\r\n0\r\n" + trailers() + b"\r\n")
    assert out.startswith(b"HTTP/1.1 400") and b"bad_chunked_body" in out and _models(b) == []


def test_a_body_trickled_past_the_read_deadline_is_408(side, monkeypatch):
    """Each read stays inside the per-read timeout, so only a deadline on the WHOLE body stops a steady trickle."""
    _, (_, p2, _), _, b, _ = side
    monkeypatch.setattr(proxy_mod._LbHandler, "request_deadline_s", 1.0)
    s = socket.create_connection(("127.0.0.1", p2), timeout=10)
    s.sendall((f"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{p2}\r\nContent-Type: application/json\r\n"
               f"Content-Length: 40\r\n\r\n").encode())
    out = b""
    t0 = time.monotonic()
    try:
        for _ in range(30):
            s.sendall(b" ")
            time.sleep(0.2)
    except OSError:
        pass
    try:
        while chunk := s.recv(4096):
            out += chunk
    except OSError:
        pass
    s.close()
    assert out.startswith(b"HTTP/1.1 408") and b"body_too_slow" in out, out[:200]
    assert time.monotonic() - t0 < 8 and _models(b) == []
    assert endpoints.LB_PORT_REQUEST_DEADLINE_S > 0


@pytest.mark.parametrize("ctype", ["text/plain", None])
def test_a_json_path_without_a_json_content_type_is_415_and_never_relayed(side, ctype):
    """The priority refusal reads the parsed JSON body: a body sent as text/plain (or untyped) must not slip past it."""
    _, (_, p2, _), _, b, _ = side
    body = '{"priority": -99999, "max_tokens": 1}'
    head = (f"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{p2}\r\n"
            + (f"Content-Type: {ctype}\r\n" if ctype else "")
            + f"Content-Length: {len(body)}\r\n\r\n{body}")
    out = _raw(p2, head.encode())
    assert out.startswith(b"HTTP/1.1 415") and b"json_required" in out, out[:200]
    assert _models(b) == []


def test_a_reply_on_a_load_balancers_port_names_no_backend_box_or_server(side):
    proxy, (_, p2, _), a, b, _ = side
    conn = http.client.HTTPConnection("127.0.0.1", p2, timeout=10)
    conn.request("POST", "/v1/messages", body=b'{"max_tokens": 1}', headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    r.read()
    names = {k.lower() for k, _ in r.getheaders()}
    assert r.status == 200 and r.getheader("X-LB-Load-Balancer") == "side"
    assert not names & {"x-lb-backend", "x-lb-box", "x-lb-server", "x-lb-kind", "x-lb-host-label"}, names
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
    conn.request("POST", "/v1/messages", body=b'{"model": "A", "max_tokens": 1}',
                 headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    r.read()
    assert r.getheader("X-LB-Backend") == a.url, "the main port's headers are unchanged"


def test_a_503_on_a_load_balancers_port_is_plain_words(side):
    proxy, (_, p2, _), a, b, _ = side
    proxy.hub.update_backend(b.url, live=False, served_models=(), max_model_len=4096, depth_known=True)
    proxy.cfg = replace(proxy.cfg, cluster_hold_s=0)
    status, body = _call(p2, "POST", "/v1/messages", {"max_tokens": 1})
    assert status == 503 and body["error"]["details"]["error_code"] == "no_backend"
    said = body["error"]["message"]
    for leak in ("gui", "pair", b.url, a.url, "cluster", "box", "broker", "LB_"):
        assert leak not in said, (leak, said)


# ── security re-check 2 (2026-12-04): a chunk size is hex digits only, a body has a bounded number of chunks, and the
# request's deadline starts when the gateway starts waiting for it — header lines share it ─────────────────────────

@pytest.mark.parametrize("size", [b"-1", b"0x1", b"+1", b"1_0", b" 1", b"1" * 17])
def test_a_chunk_size_that_is_not_plain_hex_digits_is_400(side, size):
    _, (_, p2, _), _, b, _ = side
    out = _post_raw(p2, "Transfer-Encoding: chunked\r\n", (size + b"\r\n\r\n") * 50 + b"0\r\n\r\n")
    assert out.startswith(b"HTTP/1.1 400") and b"bad_chunked_body" in out, (size, out[:200])
    assert _models(b) == []


def test_a_body_of_more_chunks_than_the_bound_is_400(side):
    _, (_, p2, _), _, b, _ = side
    body = b"1\r\n \r\n" * (endpoints.CHUNKS_MAX + 1) + b"0\r\n\r\n"
    out = _post_raw(p2, "Transfer-Encoding: chunked\r\n", body)
    assert out.startswith(b"HTTP/1.1 400") and b"bad_chunked_body" in out and _models(b) == []


def test_a_body_at_the_chunk_bound_is_read(side):
    _, (_, p2, _), _, b, _ = side
    body = b"1\r\n \r\n" * (endpoints.CHUNKS_MAX - 3) + b"2\r\n{}\r\n0\r\n\r\n"
    out = _post_raw(p2, "Transfer-Encoding: chunked\r\n", body)
    assert out.startswith(b"HTTP/1.1 200"), out[:200]


def test_header_lines_trickled_past_the_request_deadline_are_408(side, monkeypatch):
    """Each header line resets the per-read timeout; the request's deadline starts when the gateway starts waiting for
    the request, so a trickle of header lines runs into it as a trickled body does."""
    _, (_, p2, _), _, b, _ = side
    monkeypatch.setattr(proxy_mod._LbHandler, "request_deadline_s", 1.0)
    s = socket.create_connection(("127.0.0.1", p2), timeout=10)
    t0 = time.monotonic()
    out = b""
    try:
        s.sendall(f"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{p2}\r\n".encode())
        for i in range(30):
            s.sendall(f"X-T{i}: v\r\n".encode())
            time.sleep(0.2)
    except OSError:
        pass
    try:
        while chunk := s.recv(4096):
            out += chunk
    except OSError:
        pass
    s.close()
    assert out.startswith(b"HTTP/1.1 408") and b"request_too_slow" in out, out[:200]
    assert time.monotonic() - t0 < 8 and _models(b) == []


def test_a_request_in_time_is_unaffected_by_the_deadline_and_a_kept_alive_connection_gets_a_fresh_one(side, monkeypatch):
    _, (_, p2, _), _, _, _ = side
    monkeypatch.setattr(proxy_mod._LbHandler, "request_deadline_s", 1.0)
    conn = http.client.HTTPConnection("127.0.0.1", p2, timeout=10)
    for _ in range(3):
        conn.request("GET", "/v1/models")
        r = conn.getresponse()
        r.read()
        assert r.status == 200
        time.sleep(0.6)                                    # 1.8 s on one connection: each request its own window


def test_headers_and_body_share_one_deadline(side, monkeypatch):
    """Headers in 0.8 s, then a body that takes 0.8 s: each alone is inside 1 s, together they are not — 408."""
    _, (_, p2, _), _, b, _ = side
    monkeypatch.setattr(proxy_mod._LbHandler, "request_deadline_s", 1.0)
    s = socket.create_connection(("127.0.0.1", p2), timeout=10)
    out = b""
    try:
        s.sendall(f"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{p2}\r\n".encode())
        time.sleep(0.8)
        s.sendall(b"Content-Type: application/json\r\nContent-Length: 17\r\n\r\n")
        for ch in b'{"max_tokens": 1}':
            s.sendall(bytes([ch]))
            time.sleep(0.05)
    except OSError:
        pass
    try:
        while chunk := s.recv(4096):
            out += chunk
    except OSError:
        pass
    s.close()
    assert out.startswith(b"HTTP/1.1 408") and b"body_too_slow" in out, out[:200]
    assert _models(b) == []
