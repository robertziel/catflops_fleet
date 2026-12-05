"""THE SIMULATED BOXES (up.sh DEMO_STAND=boxes): what stands behind the demo's ssh when a demo must show servers RUNNING —
the README's screenshots and film (deploy/readme-images/build) — while still no host is reached.

WHY A SIMULATION AND NOT THE IDLE STAND-IN. The default ssh-stand-in answers every box as empty and refuses every verb
that would run something, so a Start in the demo fails where a Start against an unreachable box fails: right for the
UX audits, which check what the panel says about refusals. A picture of the panel at work needs the opposite — servers
that start, load, serve and stream — with the gateway's OWN code doing everything it does in production: the board's
POST /lb/servers, the cluster loop's intent, node_remote's pass over ssh (the bundle, `docker inspect`, `docker logs`),
the prober's /health, /v1/models and /metrics, the proxy's streams. Only what a box would do is played here.

THE FILES (one directory, DEMO_BOXES_DIR — the demo's state volume, so the gateway's container, where ssh-stand-in
runs, and the engine container, which serves, see the same): one JSON per node container per box,
`<container>@<target>.json`:

    {"container", "target", "server", "publish": "host:port", "served", "max_model_len", "seats", "engine",
     "status": "running" | "exited", "started_at": epoch, "restarts": 0}

ssh-stand-in writes it (`record_up` from the bundle node_remote sends, `stop` on node-stop / docker stop) and answers
`docker inspect` / `docker logs` from it; engine.py's `serve_nodes` opens a listener for each node `serving` — LOAD_S
after its start, so the panel shows a start's steps first (the log's lines, timed: `startup_log`), as a real one does.

Everything here is pure (a clock passed in, a directory named) and stdlib only but PyYAML where the fleet file is read
(stage_checkpoints): it runs in the gateway's image, which carries both, and is
tested in lb/tests/test_demo_stand.py.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import random
import re
import tarfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

#: Seconds from a node's start to its API answering: long enough for the panel to draw the start's steps (the film
#: watches one), short enough for a film.
LOAD_S = 14.0

#: A start's log, by seconds since its start — the engine's own opening words (TensorFold's and vLLM's, the phrases
#: vllm_lb/cluster_startup.py reads a step from), so the panel names each step as it would for a real start. `{served}`
#: is the node's served name. The last line comes at LOAD_S: the API answers from then on.
STARTUP = {
    "tensorfold": (
        (0.0, "[tensorfold] loading {served}: on CUDA, rank 0 of 1"),
        (3.0, "[tensorfold] building CUDA extension tensorfold_qmm (first start after an install or update; later "
              "starts reuse it)"),
        (7.0, "[tensorfold] HC fusion self-check on cuda:0: passed; enabled"),
        (10.0, "[tensorfold] up to {seats} streams while memory lasts (48.0 GiB free for their caches)"),
        (LOAD_S, "[tensorfold] serving {served} at http://0.0.0.0:8000/v1 on CUDA, rank 0 of 1"),
    ),
    "vllm": tuple([(0.0, "INFO {stamp} [api_server.py] vLLM API server version 0.12.0"),
                   (1.0, "INFO {stamp} [gpu_model_runner.py] Starting to load model {served}...")]
                  + [(2.0 + i * 1.6, f"Loading safetensors checkpoint shards: {round(100 * i / 6)}% Completed | {i}/6 "
                                     f"[00:{2 * i:02d}<00:10, 1.60s/it]") for i in range(7)]
                  + [(12.4, "INFO {stamp} [gpu_worker.py] Available KV cache memory: 9.81 GiB"),
                     (13.0, "Capturing CUDA graphs (mixed prefill-decode, PIECEWISE): 100%"),
                     (LOAD_S, "INFO {stamp} [launcher.py] Application startup complete.")]),
}

#: The lines a node keeps printing once it serves (a request done), so a log tail stays a serving engine's.
SERVING_LINE = {"tensorfold": "[tensorfold] done req-{n:012x} prompt={p} tokens={t} finish=stop",
                "vllm": "INFO {stamp} [loggers.py] Engine 000: Avg generation throughput: {t} tokens/s"}

#: The node keys ssh-stand-in reads off the two env files node_remote sends (fleet.recipe_node_wiring, fleet.node_env).
WIRING_KEYS = ("EDGE_NODE_NAME", "EDGE_NODE_PUBLISH", "EDGE_NODE_SERVED_NAME", "EDGE_NODE_MAX_MODEL_LEN",
               "EDGE_NODE_MAX_NUM_SEQS", "EDGE_NODE_ENGINE")


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", text)


def bundle_env(script: str) -> dict[str, str]:
    """The node's settings out of node_remote's script (its SCRIPT: the bundle as base64 between CATFLOPS_BUNDLE_END
    markers): server.env and node.env merged, node.env last as up.sh reads them. ValueError when the script carries no
    bundle or the bundle no env file — said, never a node with made-up settings."""
    m = re.search(r"<<'CATFLOPS_BUNDLE_END'[^\n]*\n(.*?)\nCATFLOPS_BUNDLE_END", script, re.S)
    if not m:
        raise ValueError("the script carries no bundle (node_remote.SCRIPT's CATFLOPS_BUNDLE_END heredoc)")
    env: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(m.group(1))), mode="r:gz") as tar:
        for name in ("server.env", "node.env"):
            try:
                member = tar.extractfile(name)
            except KeyError:
                raise ValueError(f"the bundle has no {name}") from None
            for line in member.read().decode().splitlines():
                key, sep, value = line.partition("=")
                if sep:
                    env[key] = value
    missing = [k for k in WIRING_KEYS if not env.get(k)]
    if missing:
        raise ValueError(f"the bundle's env files name no {', '.join(missing)}")
    return env


@dataclass
class Boxes:
    """The node containers of every simulated box, one file each under `root` (DEMO_BOXES_DIR)."""
    root: Path

    def path(self, container: str, target: str) -> Path:
        return self.root / f"{_safe(container)}@{_safe(target)}.json"

    def read(self, container: str, target: str) -> dict | None:
        try:
            return json.loads(self.path(container, target).read_text())
        except FileNotFoundError:
            return None

    def write(self, node: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.path(node["container"], node["target"])
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(node))
        os.replace(tmp, p)

    def record_up(self, target: str, server: str, env: dict[str, str], now: float) -> dict:
        """up.sh `node`: the container (re)started now, with the bundle's settings."""
        node = {"container": env["EDGE_NODE_NAME"], "target": target, "server": server,
                "publish": env["EDGE_NODE_PUBLISH"], "served": env["EDGE_NODE_SERVED_NAME"],
                "max_model_len": int(env["EDGE_NODE_MAX_MODEL_LEN"]), "seats": int(env["EDGE_NODE_MAX_NUM_SEQS"]),
                "engine": env["EDGE_NODE_ENGINE"] if env["EDGE_NODE_ENGINE"] in STARTUP else "vllm",
                "status": "running", "started_at": now, "restarts": 0}
        self.write(node)
        return node

    def stop(self, container: str, target: str, now: float) -> bool:
        """up.sh `node-stop` / `docker stop`: the container exited 0; False when there is none."""
        node = self.read(container, target)
        if node is None:
            return False
        node.update(status="exited", stopped_at=now)
        self.write(node)
        return True

    def all(self) -> list[dict]:
        if not self.root.is_dir():
            return []
        out = []
        for p in sorted(self.root.glob("*@*.json")):
            try:
                out.append(json.loads(p.read_text()))
            except (OSError, ValueError):
                continue                    # a file being replaced: read on the next pass
        return out

    ACTIVITY = "activity.json"

    def activity(self) -> dict:
        """What engine.py last wrote of each serving node's work, by publish address: {"done", "running", "waiting",
        "gen_tok_s", "kv"} — read by ssh-stand-in (a log's request lines) and sender.py (a busy box's GPU)."""
        try:
            return json.loads((self.root / self.ACTIVITY).read_text())
        except (OSError, ValueError):
            return {}

    def write_activity(self, doc: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f"{self.ACTIVITY}.tmp"
        tmp.write_text(json.dumps(doc))
        os.replace(tmp, self.root / self.ACTIVITY)

    def done_count(self, node: dict) -> int:
        return int(self.activity().get(node["publish"], {}).get("done", 0))

    def serving(self, now: float) -> list[dict]:
        """The nodes whose API answers now: running, LOAD_S after their start."""
        return [n for n in self.all() if n["status"] == "running" and now - n["started_at"] >= LOAD_S]


#: The only root a simulated box's store may be staged under: the gateway container's scratch, never a real path.
STORE_ROOT = "/tmp/demo-store/"


def stage_checkpoints(fleet_file: str) -> list[str]:
    """Every checkpoint the fleet file names (`checkpoints.<id>`: path, draft, uncensored) as a folder in every box's
    models store under STORE_ROOT — a checkpoint staged by hand (inventory.staged_item: a folder there is there), so a
    drop on a simulated box provisions nothing. A store outside STORE_ROOT is refused (ValueError), never written."""
    import yaml
    fleet = yaml.safe_load(Path(fleet_file).read_text())
    made = []
    for name, box in fleet["boxes"].items():
        root = (box.get("storage") or {}).get("models")
        if root is None:
            continue
        if not root.startswith(STORE_ROOT):
            raise ValueError(f"boxes.{name}.storage.models {root!r}: a simulated box's store is under {STORE_ROOT}")
        for ck in (fleet.get("checkpoints") or {}).values():
            for rel in (ck.get(k) for k in ("path", "draft", "uncensored")):
                if rel:
                    d = Path(root) / rel
                    d.mkdir(parents=True, exist_ok=True)
                    made.append(str(d))
    return made


def inspect_line(node: dict | None) -> str | None:
    """`docker inspect -f '{{.State.Status}}|{{.State.ExitCode}}|{{.RestartCount}}|{{.State.StartedAt}}'` — None when
    there is no such container (docker exits 1)."""
    if node is None:
        return None
    started = datetime.fromtimestamp(node["started_at"], timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f000Z")
    return f"{node['status']}|0|{node['restarts']}|{started}"


def startup_log(node: dict, now: float, served_requests: int = 0) -> str:
    """The node's log as `docker logs` would print it at `now`: its start's lines up to now, then (once serving) one
    request line per request it finished, the last few."""
    if node["status"] != "running":
        return ""
    age = now - node["started_at"]
    stamp = datetime.fromtimestamp(now, timezone.utc).strftime("%m-%d %H:%M:%S")
    fill = {"served": node["served"], "seats": node["seats"], "stamp": stamp}
    lines = [text.format(**fill) for at, text in STARTUP[node["engine"]] if at <= age]
    if age >= LOAD_S:
        rnd = random.Random(node["started_at"])
        for n in range(max(0, served_requests - 5), served_requests):
            lines.append(SERVING_LINE[node["engine"]].format(n=n, p=rnd.randint(400, 9000), t=rnd.randint(80, 900),
                                                             stamp=stamp))
    return "\n".join(lines) + ("\n" if lines else "")


def box_load(boxes: dict, nodes: list[dict], activity: dict) -> dict[str, dict]:
    """Each fleet box's work for the sender (sender.py DEMO_SENDER=readme): {"loaded": a node holds its memory,
    "busy": 0…1, how full its node's seats are, "containers": its running node containers}. A node is placed on its box
    by its ssh target (the fleet's `ssh`) — what the box's own sender would see."""
    by_ssh = {b.get("ssh"): name for name, b in boxes.items() if b.get("ssh")}
    out = {name: {"loaded": False, "busy": 0.0, "containers": []} for name in boxes}
    for n in nodes:
        box = by_ssh.get(n["target"])
        if box is None or n["status"] != "running":
            continue
        work = activity.get(n["publish"], {})
        busy = min(1.0, (work.get("running", 0) + work.get("waiting", 0)) / max(1, n["seats"]))
        out[box] = {"loaded": True, "busy": max(out[box]["busy"], busy),
                    "containers": out[box]["containers"] + [n["container"]]}
    return out


# ── the engine's figures ─────────────────────────────────────────────────────────────────────────────────────────────

@dataclass
class Request:
    """One request a simulated engine holds: its prompt, how many tokens it will write, at what pace."""
    prompt: int
    out: int
    tok_s: float
    arrived: float
    seated: float | None = None
    first: float | None = None
    written: int = 0


@dataclass
class Engine:
    """One simulated node's work and its counters, in ITS ENGINE'S /metrics vocabulary — TensorFold's `tensorfold:*`
    for a TensorFold node, vLLM's `vllm:*` otherwise — the families the gateway's prober parses
    (vllm_lb/engine_metrics.py), so the panel reads a simulated node exactly as a real one of that engine, gaps included
    (TensorFold publishes no FLOP or byte estimate: its bandwidth and compute tiles say so).

    Requests take a SEAT (max_num_seqs) or wait for one; a seated one is prefilled at PREFILL_TOK_S (the share
    CACHED_SHARE of its prompt restored, not computed), then writes its tokens at its pace — MTP drafts accepted at
    ACCEPT of them. Counters only grow; gauges are what is held now."""
    served: str
    seats: int
    window: int
    kind: str = "tensorfold"
    waiting: list[Request] = field(default_factory=list)
    running: list[Request] = field(default_factory=list)
    gen_total: int = 0
    gen_done: int = 0
    prompt_total: int = 0
    cached_total: int = 0
    done_total: int = 0
    ttft_sum: float = 0.0
    prefill_sum: float = 0.0
    prefills: int = 0
    e2e_sum: float = 0.0
    busy_s: float = 0.0
    _busy_at: float | None = None

    PREFILL_TOK_S = 6000.0
    CACHED_SHARE = 0.6
    ACCEPT = 0.72                     # drafts accepted, of those drafted
    DRAFTS_PER_TOKEN = 0.9            # drafts per generated token

    def _tick(self, now: float) -> None:
        if self._busy_at is not None and self.running:
            self.busy_s += max(0.0, now - self._busy_at)
        self._busy_at = now

    def admit(self, req: Request, now: float) -> None:
        self.waiting.append(req)
        self.seat(now)

    def seat(self, now: float) -> None:
        self._tick(now)
        while self.waiting and len(self.running) < self.seats:
            r = self.waiting.pop(0)
            r.seated = now
            self.running.append(r)

    def step(self, req: Request, now: float) -> int:
        """Tokens `req` may write by `now` beyond those written (0 while it waits or prefills)."""
        self._tick(now)
        if req.seated is None:
            return 0
        computed = req.prompt * (1 - self.CACHED_SHARE)
        ready = req.seated + computed / self.PREFILL_TOK_S
        if now < ready:
            return 0
        if req.first is None:
            req.first = now
            self.ttft_sum += now - req.arrived
            self.prefill_sum += ready - req.seated
            self.prefills += 1
            self.prompt_total += req.prompt
            self.cached_total += int(req.prompt * self.CACHED_SHARE)
        due = min(req.out, int((now - req.first) * req.tok_s) + 1)
        n = max(0, due - req.written)
        req.written += n
        self.gen_total += n
        return n

    def finish(self, req: Request, now: float) -> None:
        self._tick(now)
        if req in self.running:
            self.running.remove(req)
            self.gen_done += req.written
            if req.written >= req.out:
                self.done_total += 1
                self.e2e_sum += now - req.arrived
        elif req in self.waiting:
            self.waiting.remove(req)
        self.seat(now)

    def kv_used(self) -> float:
        """The share of the seats' windows the running streams fill."""
        held = sum(min(self.window, r.prompt + r.written) for r in self.running)
        return min(1.0, held / (self.window * self.seats))

    def health(self) -> bytes:
        """The /health body: TensorFold's carries its streams (the seats its KV pool is reserved for: the gateway reads
        the pool in use from it, engine_metrics._tensorfold_health); vLLM's is empty."""
        if self.kind != "tensorfold":
            return b""
        prefilling = sum(1 for r in self.running if r.first is None)
        return json.dumps({"ok": True, "backend": "tensorfold", "busy": bool(self.running),
                           "requests_running": len(self.running), "requests_total": self.done_total,
                           "prompt_tokens_total": self.prompt_total, "completion_tokens_total": self.gen_total,
                           "cached_tokens_total": self.cached_total,
                           "streams": {"decoding": len(self.running) - prefilling, "prefilling": prefilling,
                                       "max": self.seats}, "context_length": self.window}).encode()

    def metrics(self) -> str:
        return self._tensorfold() if self.kind == "tensorfold" else self._vllm()

    def _tensorfold(self) -> str:
        running = sum(r.written for r in self.running)
        drafted = int(self.gen_total * self.DRAFTS_PER_TOKEN)
        computed = self.prompt_total - self.cached_total
        rows = [("requests_running", len(self.running)), ("requests_waiting", len(self.waiting)),
                ("generation_tokens_total", self.gen_done), ("generation_tokens_running", running),
                ("prompt_tokens_total", self.prompt_total), ("prompt_tokens_computed_total", computed),
                ("prompt_tokens_cached_total", self.cached_total),
                ("request_prefill_computed_tokens_total", computed),
                ("spec_decode_num_draft_tokens_total", drafted),
                ("spec_decode_num_accepted_tokens_total", int(drafted * self.ACCEPT)),
                ("request_latency_seconds_sum", round(self.e2e_sum, 3)),
                ("request_latency_seconds_count", self.done_total),
                ("time_to_first_token_seconds_sum", round(self.ttft_sum, 3)),
                ("time_to_first_token_seconds_count", self.prefills),
                ("request_prefill_seconds_sum", round(self.prefill_sum, 3)),
                ("request_prefill_seconds_count", self.prefills),
                ("decode_passes_total", int(self.gen_total / (1 + self.ACCEPT * self.DRAFTS_PER_TOKEN))),
                ("prompt_passes_total", self.prefills), ("busy_seconds_total", round(self.busy_s, 3)),
                ("preemptions_total", 0)]
        out = "".join(f"tensorfold:{name} {value}\n" for name, value in rows)
        fills = [min(1.0, (r.prompt + r.written) / self.window) for r in self.running] or [0.0]
        return out + "".join(f'tensorfold:kv_cache_usage_ratio{{pool="{i}"}} {round(f, 4)}\n'
                             for i, f in enumerate(fills))

    def _vllm(self) -> str:
        lab = f'model_name="{self.served}",engine="0"'
        rows = (("num_requests_running", len(self.running)), ("num_requests_waiting", len(self.waiting)),
                ("kv_cache_usage_perc", round(self.kv_used(), 4)),
                ("generation_tokens_total", self.gen_total), ("prompt_tokens_total", self.prompt_total),
                ("prompt_tokens_cached_total", self.cached_total),
                ("prefix_cache_queries_total", self.prompt_total), ("prefix_cache_hits_total", self.cached_total),
                ("request_success_total", self.done_total),
                ("request_prefill_kv_computed_tokens_sum", self.prompt_total - self.cached_total),
                ("request_prefill_time_seconds_sum", round(self.prefill_sum, 4)),
                ("request_prefill_time_seconds_count", self.prefills),
                ("time_to_first_token_seconds_sum", round(self.ttft_sum, 4)),
                ("time_to_first_token_seconds_count", self.prefills),
                ("e2e_request_latency_seconds_sum", round(self.e2e_sum, 4)),
                ("e2e_request_latency_seconds_count", self.done_total))
        return "".join(f"vllm:{name}{{{lab}}} {value}\n" for name, value in rows)


# ── the traffic ──────────────────────────────────────────────────────────────────────────────────────────────────────

#: What the clients ask, a few of each (synthetic: a coding agent, a chat, a summary) — the live requests' first words.
PROMPTS = ("Refactor the retry loop in the HTTP client so a timeout is retried once and said",
           "Summarise this design document in five bullet points for the weekly notes",
           "Write unit tests for the date parser, covering leap years and time zones",
           "Explain the difference between tensor and pipeline parallelism with an example",
           "Draft a reply to the customer asking for a delivery date",
           "Review this pull request diff and list the risky changes first",
           "Translate the onboarding guide's first section into German",
           "Plan a three-day hiking trip with daily distances and water stops")


def request_plan(rnd: random.Random) -> dict:
    """One client request's shape: its prompt words, its prompt length (tokens), how many tokens it asks for and
    whether it streams (most do)."""
    prompt = rnd.choice(PROMPTS)
    return {"prompt": prompt, "prompt_tokens": int(rnd.lognormvariate(math.log(4000), 0.9)) + 200,
            "max_tokens": rnd.randint(250, 1400), "stream": rnd.random() < 0.9}


def pace(engine_kind: str, rnd: random.Random) -> float:
    """A stream's tokens per second on a simulated node: the engine's typical single-stream pace, give or take."""
    base = {"tensorfold": 42.0, "vllm": 68.0}.get(engine_kind, 50.0)
    return round(base * rnd.uniform(0.75, 1.2), 1)
