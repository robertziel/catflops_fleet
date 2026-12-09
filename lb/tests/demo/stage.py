"""THE DEMO'S STAGE: puts a demo instance into the state a SCENE file describes, through the gateway's own routes, and
waits until it is there — what deploy/readme-images/build runs before it photographs the panel.

    python -I stage.py <scene.json>          (in the gateway's image, in demo-lb's network namespace: 127.0.0.1:8010)

THE SCENE (deploy/readme-images/scene.json; every key required, `validate` says which is missing):

    {"fleet": "<fleet file beside up.sh>", "traffic": <clients>,
     "drops": [{"recipe": "<id>", "box": "<box>"}, …],      each one POST /lb/servers, as the grid's "+" sends it
     "default": {"load_balancer": "<lb>", "recipe": "<id>"}, the model tagged default there (its servers' model id)
     "scale": {"recipe": "<id>", "box": "<box>"},            the film's Scale: checked FREE here, never dropped
     "ready_s": <seconds to wait for every drop to serve and every server to be streaming>,
     "recorder_s": <seconds of history every box's flight recorder holds before READY>}

WHY THROUGH THE ROUTES. A picture of the panel is only honest if the state in it is one the panel can reach: so the
servers are dropped as the grid drops them (its body: box_grid.js bgStartBody — the recipe, the default load
balancer of its task, the board's own placement), the default is tagged as the row head tags it, and READY is read off
the gateway's documents — /lb/board (every dropped server's phase `running`) and /lb/status (requests in flight on
each, generated tokens/s measured) — never assumed after a sleep. THE RECORDER: each box's flight recorder lives in
the gateway's memory and fills only as the box sends (vllm_lb/recorder.py), so a picture taken at once shows an hour
"filling · 2 of 60 min"; READY waits until every box's recorder holds `recorder_s` (/lb/status hardware.<box>.recorder
held_s), with the traffic streaming all along. Anything missing fails loudly with what and why, and
the build writes no image.
Stdlib only.
"""
from __future__ import annotations

import http.client
import json
import sys
import time

GATEWAY = ("127.0.0.1", 8010)
SCENE_KEYS = ("fleet", "traffic", "drops", "default", "scale", "ready_s", "recorder_s")


class StageError(Exception):
    """The stage cannot be reached: said with what is missing, and the build stops."""


def validate(scene: dict) -> dict:
    """The scene as read, or StageError naming the first key missing or malformed."""
    missing = [k for k in SCENE_KEYS if k not in scene]
    if missing:
        raise StageError(f"the scene names no {', '.join(missing)}")
    for i, d in enumerate(scene["drops"]):
        if not isinstance(d, dict) or not d.get("recipe") or not d.get("box"):
            raise StageError(f"drops[{i}] needs a recipe and a box, not {d!r}")
    for key in ("default", "scale"):
        if not isinstance(scene[key], dict):
            raise StageError(f"{key} is an object")
    if not scene["drops"]:
        raise StageError("the scene drops nothing: the panel would show an empty grid")
    return scene


def recipe_of(board: dict, rid: str) -> dict:
    for r in board.get("recipes") or []:
        if r.get("id") == rid:
            return r
    raise StageError(f"the board lists no recipe {rid}")


def drop_body(board: dict, rid: str, box: str) -> dict:
    """The grid's start body for recipe `rid` on `box` (box_grid.js bgStartBody): the board's one-box placement there and
    the default load balancer of the recipe's task. StageError naming why when the board offers neither."""
    r = recipe_of(board, rid)
    place = next((p for p in r.get("placements") or [] if p.get("span") == 1 and (p.get("boxes") or [None])[0] == box),
                 None)
    if place is None:
        why = next((b.get("reason") for b in r.get("blocked") or [] if (b.get("boxes") or [None])[0] == box), "")
        raise StageError(f"{rid} has no place on {box}: {why or 'the board offers none'}")
    lb = next((l["name"] for l in board.get("load_balancers") or [] if l.get("default") and l.get("task") == r.get("task")),
              None)
    if lb is None:
        raise StageError(f"no default load balancer for {r.get('task')} requests")
    p = {"group": place["group"], "box": box, "target": place["target"], **({"share": True} if place.get("shares") else {})}
    return {"recipe": rid, "load_balancer": lb, "placements": [p]}


def not_ready(board: dict, status: dict, names: list[str]) -> list[str]:
    """What still keeps the stage from READY, one line each — [] when every server named is running on the board, the
    gateway calls its backend live, and it is streaming (requests in flight, generated tokens/s measured above 0)."""
    phases = {s.get("name"): (s.get("phase") or {}).get("name") for s in board.get("servers") or []}
    by_name = {b.get("server"): b for b in status.get("backends") or [] if isinstance(b, dict)}
    out = []
    for n in names:
        if phases.get(n) != "running":
            out.append(f"{n}: phase {phases.get(n)}")
            continue
        b = by_name.get(n)
        if b is None:
            out.append(f"{n}: not in /lb/status backends")
        elif not b.get("live"):
            out.append(f"{n}: not live ({b.get('last_error') or 'no probe yet'})")
        elif not b.get("inflight"):
            out.append(f"{n}: nothing in flight")
        elif not ((b.get("throughput") or {}).get("generated") or {}).get("tok_s"):
            out.append(f"{n}: no generated tokens/s measured yet")
    return out


def recorder_short(recorders: dict, need_s: float) -> list[str]:
    """What keeps the recorders from the picture, one line per box — [] when every box's recorder holds `need_s`."""
    out = []
    for box, rec in recorders.items():
        if not isinstance(rec, dict) or not isinstance(rec.get("held_s"), (int, float)):
            out.append(f"{box}: no recorder")
        elif rec["held_s"] < need_s:
            out.append(f"{box}: its recorder holds {round(rec['held_s'])} of {round(need_s)} s")
    return out


def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    c = http.client.HTTPConnection(*GATEWAY, timeout=30)
    c.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
    r = c.getresponse()
    raw = r.read()
    try:
        return r.status, json.loads(raw or b"{}")
    except ValueError:
        return r.status, {"raw": raw[:200].decode("utf-8", "replace")}


def wait_board(scene: dict, deadline: float) -> dict:
    """The board once every place the scene needs is offered (each drop's and the Scale's) — a box still booting or
    in its first contact has none yet. StageError with the board's last reason past the deadline."""
    while True:
        status, board = call("GET", "/lb/board")
        try:
            if status != 200:
                raise StageError(f"/lb/board answered HTTP {status}")
            for d in scene["drops"] + [scene["scale"]]:
                drop_body(board, d["recipe"], d["box"])
            return board
        except StageError as exc:
            if time.time() > deadline:
                raise
        time.sleep(1)


def main() -> None:
    scene = validate(json.load(open(sys.argv[1])))
    deadline = time.time() + scene["ready_s"]
    board = wait_board(scene, deadline)
    names = []
    for d in scene["drops"]:
        status, j = call("POST", "/lb/servers", drop_body(board, d["recipe"], d["box"]))
        if status not in (200, 201) or not j.get("servers"):
            raise StageError(f"drop {d['recipe']} on {d['box']}: HTTP {status}: {json.dumps(j)[:400]}")
        names += [s["server"] for s in j["servers"]]
        print(f"[stage] dropped {d['recipe']} on {d['box']} → {', '.join(s['server'] for s in j['servers'])}", flush=True)
        board = call("GET", "/lb/board")[1]
    drop_body(board, scene["scale"]["recipe"], scene["scale"]["box"])          # the film's Scale has its free place
    dm = scene["default"]
    model = next((s.get("model_id") for s in board.get("servers") or [] if s.get("recipe") == dm["recipe"]), None)
    if not model:
        raise StageError(f"no dropped server runs {dm['recipe']}: nothing to tag default on {dm['load_balancer']}")
    status, j = call("POST", f"/lb/load-balancers/{dm['load_balancer']}/default-model", {"model": model})
    if status != 200:
        raise StageError(f"default {model} on {dm['load_balancer']}: HTTP {status}: {json.dumps(j)[:300]}")
    while True:
        board, st = call("GET", "/lb/board")[1], call("GET", "/lb/status")[1]
        left = not_ready(board, st, names)
        if not left:
            break
        if time.time() > deadline:
            raise StageError(f"not ready after {scene['ready_s']} s: {'; '.join(left)}")
        time.sleep(1)
    print(f"[stage] streaming: {', '.join(names)} running · {model} default on {dm['load_balancer']}", flush=True)
    need = scene["recorder_s"]
    deadline = time.time() + need + scene["ready_s"]
    said = 0.0
    while True:
        st = call("GET", "/lb/status")[1]
        hw = st.get("hardware") or {}
        left = recorder_short({b: (hw.get(b) or {}).get("recorder") for b in st.get("boxes") or []}, need)
        left += not_ready(call("GET", "/lb/board")[1], st, names)
        if not left:
            break
        if time.time() > deadline:
            raise StageError(f"the recorders are not full after {need + scene['ready_s']} s: {'; '.join(left)}")
        if time.time() - said >= 300:
            print(f"[stage] waiting for the recorders: {'; '.join(left)}", flush=True)
            said = time.time()
        time.sleep(5)
    print(f"[stage] ready: {', '.join(names)} running and streaming · {model} default on {dm['load_balancer']} · "
          f"every recorder holds {need} s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except StageError as exc:
        print(f"[stage] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
