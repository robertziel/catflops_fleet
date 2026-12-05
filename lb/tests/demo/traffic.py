"""DEMO CLIENTS (up.sh DEMO_TRAFFIC=<n>): n requests kept in flight through the demo gateway, so its panel shows a fleet
at work — live requests streaming, generated tokens/s, seats and queues, KV held — for the README's pictures.

WHY THROUGH THE GATEWAY. Every figure the panel draws must be the gateway's own reading: its proxy's count of what is
in flight, its prober's scrape of each engine's /metrics. So the clients talk to the gateway (127.0.0.1:8010 in its
network namespace) as any client does — OpenAI chat completions, most of them streamed — and the stand's engines
(engine.py, stand.Engine) do the work at an engine's pace. Nothing here writes a figure.

Each worker: picks a model the gateway lists (GET /v1/models, re-read every MODELS_EVERY_S; the `default` alias too, as
a client naming no model would), sends a request shaped by stand.request_plan (its prompt padded to its length), reads
the reply to its end, rests a moment, again. A refused or failed request is printed and retried after a rest: until the
stand's servers have loaded the gateway answers 503, and that is expected.
Stdlib only; run as `python -I traffic.py` in the gateway's own image.
"""
from __future__ import annotations

import http.client
import json
import os
import random
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stand  # noqa: E402

GATEWAY = ("127.0.0.1", 8010)
MODELS_EVERY_S = 10.0
#: The clients' User-Agents, generic (the panel's request rows show each request's client by it).
CLIENTS = ("agent-cli/1.4", "chat-web/2.3", "notebook/0.9", "ci-review/1.0")
_models: list[str] = []
_models_at = 0.0
_lock = threading.Lock()


def models() -> list[str]:
    global _models, _models_at
    with _lock:
        if time.time() - _models_at < MODELS_EVERY_S and _models:
            return _models
        _models_at = time.time()
    try:
        c = http.client.HTTPConnection(*GATEWAY, timeout=10)
        c.request("GET", "/v1/models")
        data = json.loads(c.getresponse().read() or b"{}").get("data") or []
        ids = [m["id"] for m in data if isinstance(m, dict) and isinstance(m.get("id"), str)]
    except (OSError, ValueError):
        ids = []
    with _lock:
        _models = ids
    return ids


def one(rnd: random.Random) -> None:
    ids = models()
    if not ids:
        time.sleep(2)
        return
    plan = stand.request_plan(rnd)
    pad = " ".join("context" for _ in range(max(0, plan["prompt_tokens"] * 4 // 8)))
    body = {"model": rnd.choice(ids), "max_tokens": plan["max_tokens"], "stream": plan["stream"],
            "messages": [{"role": "system", "content": pad}, {"role": "user", "content": plan["prompt"]}]}
    if plan["stream"]:
        body["stream_options"] = {"include_usage": True}
    c = http.client.HTTPConnection(*GATEWAY, timeout=300)
    c.request("POST", "/v1/chat/completions", json.dumps(body),
              {"Content-Type": "application/json", "User-Agent": rnd.choice(CLIENTS)})
    r = c.getresponse()
    while r.read(4096):
        pass
    if r.status != 200:
        print(f"[traffic] {body['model']}: HTTP {r.status}", flush=True)
        time.sleep(3)


def worker(i: int) -> None:
    rnd = random.Random(i * 7919 + int(time.time()))
    time.sleep(rnd.uniform(0, 4))                       # not all at once
    while True:
        try:
            one(rnd)
        except (OSError, http.client.HTTPException) as exc:
            print(f"[traffic] worker {i}: {exc}", flush=True)
            time.sleep(3)
        time.sleep(rnd.uniform(0.3, 2.5))


def main() -> None:
    n = int(os.environ["DEMO_TRAFFIC"])
    print(f"[traffic] {n} clients -> {GATEWAY[0]}:{GATEWAY[1]}", flush=True)
    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
    for t in threads:
        t.start()
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
