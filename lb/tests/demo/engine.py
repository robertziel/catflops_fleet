"""DEMO ENGINES: two stand-in inference servers on one container, for the gateway to probe.

  :8100  the `node` cluster's head on box-a (fleet.demo.yml) — answers for the whole run.
  :8001  box-c's classic server — answers for DEMO_ENGINE_DOWN_AFTER_S seconds, then closes its listener, so the
         gateway's `backend_down` finding goes PENDING (fleet.demo.yml holds it pending for an hour) and the Check
         dialog shows a failed engine row with its hint.

SIMULATED NODES (DEMO_BOXES_DIR set: up.sh DEMO_STAND=boxes): beside the two, every recipe node the gateway started on a
simulated box (stand.py, recorded by ssh-stand-in) is served at its own publish address once it has loaded — /health,
/v1/models, vLLM's /metrics from its real work (stand.Engine: seats, a queue, KV held, counters) and chat completions
streamed token by token at an engine's pace — and each node's work is written to the boxes dir for the sender and the
log (`Boxes.write_activity`). A node stopped is closed.

Each answers what the gateway's prober reads: GET /v1/models, /metrics, /health. Nothing here is a model; a chat
request gets a canned reply. The head speaks SGLang's vocabulary with the KV pool in kv.demo.json — what running
requests hold, what the radix cache holds, the pool — so the KV tile draws both shares (audit.mjs checks them).
Stdlib only; run as `python -I engine.py` in the gateway's own image.
"""
from __future__ import annotations

import json
import os
import pathlib
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import stand  # noqa: E402

SERVED = {8100: "Qwen/Qwen3.8-27B", 8001: "Qwen/Qwen3.8-27B"}
KV = json.loads((pathlib.Path(__file__).resolve().parent / "kv.demo.json").read_text())


def sglang_metrics(served: str) -> str:
    """The head's exposition: SGLang's queue, running and KV families, one rank (tp_rank 0)."""
    lab = f'model_name="{served}",tp_rank="0"'
    free = KV["pool"] - KV["used"] - KV["cached"]
    return "".join(f"sglang:{name}{{{lab}}} {value}\n" for name, value in (
        ("num_running_reqs", KV["running"]), ("num_queue_reqs", 0), ("max_total_num_tokens", KV["pool"]),
        ("kv_used_tokens", KV["used"]), ("kv_evictable_tokens", KV["cached"]), ("kv_available_tokens", free),
        ("full_token_usage", KV["used"] / KV["pool"])))


def handler(served: str):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # noqa: D102 — quiet
            return

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.startswith("/v1/models"):
                data = [{"id": served, "object": "model", "max_model_len": 65536}]
                return self._send(200, json.dumps({"object": "list", "data": data}).encode(), "application/json")
            if self.path.startswith("/metrics"):
                text = sglang_metrics(served) if self.server.server_port == 8100 else (
                    f'vllm:num_requests_waiting{{model_name="{served}"}} 0\n'
                    f'vllm:num_requests_running{{model_name="{served}"}} 1\n')
                return self._send(200, text.encode(), "text/plain")
            if self.path.startswith("/health"):
                return self._send(200, b"", "text/plain")
            return self._send(404, b'{"error":"not found"}', "application/json")

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
            if self.path == "/cache/evict":
                # SGLang's last-use evict (deploy/images/sglang kv-evict-lru): a share of the cached tokens,
                # or a stand-in tenth of them for "not used for" — so the panel's line under Clear KV has figures.
                scope = json.loads(body or b"{}")
                tokens = int(KV["cached"] * scope.get("share", 0.1))
                return self._send(200, json.dumps({"evicted": {"device_tokens": tokens, "host_tokens": 0,
                                                               "disk_files": 0, "disk_bytes": 0}}).encode(),
                                  "application/json")
            reply = {"id": "demo", "object": "chat.completion", "model": served,
                     "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}}
            return self._send(200, json.dumps(reply).encode(), "application/json")
    return H


def serve(port: int) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("0.0.0.0", port), handler(SERVED[port]))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


#: Words a simulated reply is made of (its text is never read: only its tokens' pace is).
WORDS = ("the", "request", "is", "retried", "once", "and", "the", "timeout", "is", "said", "in", "the", "log", "so",
         "a", "reader", "sees", "why", "each", "step", "returns", "its", "result", "with", "tests", "for", "every",
         "case", "including", "leap", "years", "and", "zones.")


def node_handler(node: dict, eng: "stand.Engine", lock: threading.Lock, kind: str):
    """A simulated node's API: what the prober reads and what a client streams (OpenAI chat completions)."""
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # noqa: D102 — quiet
            return

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.startswith("/v1/models"):
                data = [{"id": node["served"], "object": "model", "max_model_len": node["max_model_len"]}]
                return self._send(200, json.dumps({"object": "list", "data": data}).encode(), "application/json")
            if self.path.startswith("/metrics"):
                with lock:
                    text = eng.metrics()
                return self._send(200, text.encode(), "text/plain")
            if self.path.startswith("/health"):
                with lock:
                    body = eng.health()
                return self._send(200, body, "application/json" if body else "text/plain")
            return self._send(404, b'{"error":"not found"}', "application/json")

        def _chunk(self, obj: dict) -> None:
            data = f"data: {json.dumps(obj)}\n\n".encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            if not self.path.startswith("/v1/chat/completions"):
                return self._send(404, b'{"error":"not found"}', "application/json")
            text = "".join(str(m.get("content", "")) for m in body.get("messages", []) if isinstance(m, dict))
            rnd = random.Random()
            req = stand.Request(prompt=max(1, len(text) // 4), out=int(body.get("max_tokens") or 512),
                                tok_s=stand.pace(kind, rnd), arrived=time.time())
            with lock:
                eng.admit(req, req.arrived)
            rid = f"chatcmpl-demo{rnd.getrandbits(48):012x}"
            stream = bool(body.get("stream"))
            try:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                written = 0
                while written < req.out:
                    time.sleep(0.05)
                    with lock:
                        eng.seat(time.time())
                        k = eng.step(req, time.time())
                    if k and stream:
                        words = " ".join(WORDS[(written + i) % len(WORDS)] for i in range(k))
                        self._chunk({"id": rid, "object": "chat.completion.chunk", "model": node["served"],
                                     "choices": [{"index": 0, "delta": {"content": " " + words}, "finish_reason": None}]})
                    written += k
                usage = {"prompt_tokens": req.prompt, "completion_tokens": req.out,
                         "total_tokens": req.prompt + req.out}
                if stream:
                    self._chunk({"id": rid, "object": "chat.completion.chunk", "model": node["served"],
                                 "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}], "usage": usage})
                    data = b"data: [DONE]\n\n"
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n0\r\n\r\n")
                else:
                    reply = {"id": rid, "object": "chat.completion", "model": node["served"], "usage": usage,
                             "choices": [{"index": 0, "finish_reason": "length", "message": {
                                 "role": "assistant", "content": " ".join(WORDS[i % len(WORDS)] for i in range(req.out))}}]}
                    self._send(200, json.dumps(reply).encode(), "application/json")
            except OSError:
                pass                                   # the client went away: its seat is freed below
            finally:
                with lock:
                    eng.finish(req, time.time())
    return H


def serve_nodes(boxes: "stand.Boxes") -> None:
    """Open each serving node's listener, close a stopped one's, and write every node's work — every half second."""
    live: dict[str, tuple[ThreadingHTTPServer, stand.Engine, threading.Lock, dict]] = {}
    last_gen: dict[str, tuple[float, int]] = {}
    while True:
        now = time.time()
        want = {n["publish"]: n for n in boxes.serving(now)}
        for pub in [p for p in live if p not in want or live[p][3]["started_at"] != want[p]["started_at"]]:
            srv = live.pop(pub)[0]
            srv.shutdown()
            srv.server_close()
            print(f"[engine] {pub} closed", flush=True)
        for pub, node in want.items():
            if pub in live:
                continue
            host, port = pub.rsplit(":", 1)
            eng = stand.Engine(served=node["served"], seats=node["seats"], window=node["max_model_len"], kind=node["engine"])
            lock = threading.Lock()
            try:
                srv = ThreadingHTTPServer((host, int(port)), node_handler(node, eng, lock, node["engine"]))
            except OSError as exc:
                print(f"[engine] {pub}: {exc}", flush=True)
                continue
            srv.daemon_threads = True
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            live[pub] = (srv, eng, lock, node)
            print(f"[engine] {pub} serving {node['served']} ({node['container']})", flush=True)
        doc = {}
        for pub, (_srv, eng, lock, _node) in live.items():
            with lock:
                t0, g0 = last_gen.get(pub, (now, eng.gen_total))
                rate = (eng.gen_total - g0) / (now - t0) if now > t0 else 0.0
                last_gen[pub] = (now, eng.gen_total)
                doc[pub] = {"done": eng.done_total, "running": len(eng.running), "waiting": len(eng.waiting),
                            "gen_tok_s": round(rate, 1), "kv": round(eng.kv_used(), 3)}
        boxes.write_activity(doc)
        time.sleep(0.5)


def main() -> None:
    if os.environ.get("DEMO_BOXES_DIR"):
        threading.Thread(target=serve_nodes, args=(stand.Boxes(pathlib.Path(os.environ["DEMO_BOXES_DIR"])),),
                         daemon=True).start()
    down_after = float(os.environ["DEMO_ENGINE_DOWN_AFTER_S"])
    serve(8100)
    classic = serve(8001)
    print(f"[engine] :8100 and :8001 up; :8001 stops in {down_after:g} s", flush=True)
    time.sleep(down_after)
    classic.shutdown()
    classic.server_close()
    print("[engine] :8001 down", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
