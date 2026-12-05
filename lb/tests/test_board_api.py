"""GET /lb/board (vllm_lb/board.py): the Fleet board's one document — the gateway box, the box groups with their
boxes, every recipe with whether it can be placed in this fleet (lit, else grey with one reason) and its placement per
group (placement.py), the load balancers, and every server with its recipe, target, boxes, phase and pending removal.
"""
from __future__ import annotations

import pytest

from tests.test_placement import NATIVE
from tests.test_servers_api import gateway  # noqa: F401 — the fixture


def test_the_board_lights_native_on_the_pair_and_greys_it_on_a_one_box_group(gateway):  # noqa: F811
    g = gateway(stocked=("node-1",))
    from tests.test_placement import stock
    stock(g.tmp_path, "node-2", {})
    status, board = g.call("GET", "/lb/board")
    assert status == 200, board
    assert board["gateway"] == "gateway"
    assert {gr["name"]: [b["name"] for b in gr["boxes"]] for gr in board["groups"]} == {
        "pair": ["node-1", "node-2"], "gateway": ["gateway"]}
    native = next(r for r in board["recipes"] if r["id"] == NATIVE)
    assert native["lit"] is True and native["reason"] == ""
    assert native["family"] and native["task"] == "chat" and native["size_gib"] > 100
    places = {p["group"]: p for p in native["placements"]}
    assert places["pair"]["target"] == "2x-gb10" and places["pair"]["reason"] == ""
    assert places["pair"]["boxes"] == ["node-1", "node-2"]
    (send,) = places["pair"]["provision"]
    assert (send["phase"], send["box"], send["bytes"]) == ("send", "node-2", 21_000_000_000), \
        "the bytes to send node-2 are on the board"
    assert "refused" not in send, "a normal step, never an OK asked for"
    assert set(places) == {"pair"}, "placements are the places it can start; the rest are blocked"
    assert native["blocked"] == [], "the gateway's lane serves on no card: it is not asked (Phase A F10)"


def test_the_board_lists_load_balancers_and_servers_with_their_phase_and_pending_removal(gateway):  # noqa: F811
    g = gateway()
    assert g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})[0] == 201
    assert g.call("DELETE", "/lb/servers/flash-next")[0] == 202
    _, board = g.call("GET", "/lb/board")
    (chat,) = board["load_balancers"]
    assert chat["name"] == "chat" and chat["task"] == "chat" and "flash-next" in chat["servers"]
    servers = {s["name"]: s for s in board["servers"]}
    fn = servers["flash-next"]
    assert fn["recipe"] == NATIVE and fn["target"] == "2x-gb10" and fn["boxes"] == ["node-1", "node-2"]
    assert fn["group"] == "pair" and fn["load_balancer"] == "chat" and fn["removing_at"] == g.now[0] + 10
    assert fn["can_remove"] is True and fn["phase"]["name"]
    assert servers["pair"]["recipe"] is None and servers["pair"]["can_remove"] is True
    classic = servers["node-1-classic"]
    assert classic["can_remove"] is False and "started by the broker" in classic["remove_reason"]


def test_the_board_is_a_get(gateway):  # noqa: F811
    g = gateway()
    assert g.call("POST", "/lb/board", {})[0] == 405


@pytest.mark.parametrize("held_by", ["seen running", "boxes recorded, not observed yet"])
def test_a_held_place_is_offered_with_the_holders_words_as_its_warning(gateway, held_by):  # noqa: F811
    g = gateway(off=())
    if held_by == "seen running":
        g.hub.set_cluster({**g.hub.cluster_views["pair"], "state": "running"}, "pair")
    else:                                            # a Start recorded its boxes; its view is still `unknown`
        with g.run._lock:
            g.run.record_boxes("pair")
    _, board = g.call("GET", "/lb/board")
    native = next(r for r in board["recipes"] if r["id"] == NATIVE)
    assert native["lit"] is True, "a held box never greys the tile"
    # INFORM, NEVER REFUSE (inform.py, operator 2026-12-05): a place other servers hold is OFFERED, its warning said —
    # Start asks once, then goes past it with `anyway`
    held = next(p for p in native["placements"] if p["boxes"] == ["node-1", "node-2"])
    assert held["target"] == "2x-gb10" and held["warning"].startswith(
        "node-1 and node-2 run pair — stop it or move it to start here ("), held
    assert not any(b["boxes"] == ["node-1", "node-2"] for b in native["blocked"])


def test_the_board_states_each_boxs_facts(gateway):  # noqa: F811
    import json
    from vllm_lb.hardware import types
    from vllm_lb.hw import HwCollector
    g = gateway()
    g.proxy.hw = HwCollector(g.proxy.cfg)
    g.proxy.hw.ingest(json.dumps({"host": "node-1-host", "ram_used_mb": 40 * 1024, "ram_total_mb": 120 * 1024}))
    _, board = g.call("GET", "/lb/board")
    pair = next(gr for gr in board["groups"] if gr["name"] == "pair")
    assert pair["link"] == "roce" and pair["root"] is False
    n1, n2 = pair["boxes"]
    assert n1["kind_label"] == types()["gb10"].name and n1["label"] == "node-1-gpu"
    assert (n1["memory_gib"], n1["used_gib"], n1["reachable"]) == (120.0, 40.0, True)
    assert (n2["memory_gib"], n2["used_gib"], n2["reachable"]) == (None, None, False), "never a number not heard"
    assert n2["reachable_reason"] == "no hardware sample heard from node-2"
    assert n1["storage"] == {"models": "/srv/models", "images": "/srv/images"} and n1["setup"] == "not configured"
    assert n1["cards"] == [{"type": "gb10", "name": types()["gb10"].name, "serves": True}]
    native = next(r for r in board["recipes"] if r["id"] == NATIVE)
    (place,) = native["placements"]
    assert set(place["memory_gib"]) == {"node-1", "node-2"} and place["memory_gib"]["node-1"] > 10


def test_the_board_states_each_servers_model_task_memory_load_and_whether_it_stops(gateway):  # noqa: F811
    from vllm_lb.recipes import _value
    from vllm_lb.board import _rows
    g = gateway()
    assert g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})[0] == 201
    # Its loop publishes the seats the router admits (the wish's max_num_seqs) and the memory estimate per box.
    g.hub.set_cluster({**g.hub.cluster_views["flash-next"], "max_depth": 6,
                       "boxes": {b: {"memory": {"total_gib": 61.5}} for b in ("node-1", "node-2")}}, "flash-next")
    _, board = g.call("GET", "/lb/board")
    servers = {s["name"]: s for s in board["servers"]}
    fn = servers["flash-next"]
    assert fn["model"] == _value(_rows()[NATIVE]["label"]) and fn["task"] == "chat"
    assert fn["can_stop"] is True and "stop_reason" not in fn
    assert fn["seats"] == 6 and fn["busy"] is None, "no engine answered yet: busy is not claimed"
    assert fn["memory_gib"] == {"node-1": 61.5, "node-2": 61.5}
    assert servers["pair"]["memory_gib"] is None and servers["pair"]["seats"] is None, "nothing published, nothing said"
    classic = servers["node-1-classic"]
    assert classic["can_stop"] is False and "started by the broker" in classic["stop_reason"]
    assert classic["task"] == "chat"


def test_busy_is_the_routers_own_measure_once_an_engine_answers(gateway):  # noqa: F811
    g = gateway()
    head = next(b for b in g.hub.backends() if b.url == "http://192.0.2.10:8000")
    head.live, head.running, head.inflight = True, 1, 3
    _, board = g.call("GET", "/lb/board")
    classic = next(s for s in board["servers"] if s["name"] == "node-1-classic")
    assert classic["busy"] == 3 and classic["seats"] == g.proxy.cfg.vllm_max_depth
    assert classic["phase"]["name"] == "serving"


def test_each_recipe_names_its_model_and_each_place_how_many_boxes_one_server_spans(gateway):  # noqa: F811
    """The board's picker writes the model's display name (models.json `label`), and the board asks "one box each or
    across 2" of each place: `span` is the TARGET's box count, never the length of `boxes` — a two-box target asked of
    a one-box group lists that one box, and is still a two-box place."""
    from vllm_lb.recipes import _value
    from vllm_lb.board import _rows
    from tests.test_placement import HEADS
    # the gateway's own card serves (a free box, Phase A F1), so its one-box lane is asked of the two-box target
    serving_gateway = HEADS.replace("    platform: linux/amd64\n    cards:\n      - {index: 0, type: radeon8060s, serves: false}",
                                    "    label: gateway-gpu\n    platform: linux/amd64\n    cards:\n"
                                    "      - {index: 0, type: radeon8060s, serves: true}")
    assert serving_gateway != HEADS
    g = gateway(text=serving_gateway, stocked=("node-1",))
    from tests.test_placement import stock
    stock(g.tmp_path, "node-2", {})
    _, board = g.call("GET", "/lb/board")
    native = next(r for r in board["recipes"] if r["id"] == NATIVE)
    assert native["model"] == _value(_rows()[NATIVE]["label"])
    (place,) = native["placements"]
    assert place["span"] == 2 and place["boxes"] == ["node-1", "node-2"]
    (grey,) = native["blocked"]
    assert grey["boxes"] == ["gateway"] and grey["span"] == 2, "a two-box target on a one-box group spans 2"


def test_a_starting_server_states_its_step_and_percent_and_no_other_phase_claims_one(gateway):  # noqa: F811
    """The pill's progress (waiting → loading n% → serving) is the head's own start, as its loop reads it
    (`loading`: the step's words and, while a weight pass counts, its percent) — None where nothing is counted."""
    g = gateway()
    assert g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})[0] == 201
    g.hub.set_cluster({**g.hub.cluster_views["flash-next"], "state": "starting",
                       "loading": {"phase": "loading model weights", "steps": [], "completed": 3, "total": 12,
                                   "percent": 25.0}}, "flash-next")
    _, board = g.call("GET", "/lb/board")
    servers = {s["name"]: s for s in board["servers"]}
    assert servers["flash-next"]["phase"] == {"name": "starting", "reason": servers["flash-next"]["phase"]["reason"],
                                              "step": "loading model weights", "percent": 25.0}
    g.hub.set_cluster({**g.hub.cluster_views["flash-next"], "state": "starting",
                       "loading": {"phase": "starting vLLM", "steps": []}}, "flash-next")
    _, board = g.call("GET", "/lb/board")
    fn = next(s for s in board["servers"] if s["name"] == "flash-next")
    assert fn["phase"]["step"] == "starting vLLM" and fn["phase"]["percent"] is None, "no count, no percent"
    g.hub.set_cluster({**g.hub.cluster_views["flash-next"], "state": "running",
                       "loading": {"phase": "loading model weights", "percent": 100.0}}, "flash-next")
    _, board = g.call("GET", "/lb/board")
    fn = next(s for s in board["servers"] if s["name"] == "flash-next")
    assert fn["phase"]["step"] is None and fn["phase"]["percent"] is None, "only a start has a step"
    classic = next(s for s in board["servers"] if s["name"] == "node-1-classic")
    assert classic["phase"]["step"] is None and classic["phase"]["percent"] is None


def test_each_server_states_the_port_it_answers_on(gateway):  # noqa: F811
    """A replica's details name its box AND its port (one model on two boxes is two servers, each on its own
    address): the port of the url the gateway routes to — the pair's api_port, a broker server's own."""
    g = gateway()
    _, board = g.call("GET", "/lb/board")
    servers = {s["name"]: s for s in board["servers"]}
    assert servers["pair"]["port"] == 8100 and servers["node-1-classic"]["port"] == 8000, servers


def test_recipes_carry_target_settings(gateway):  # noqa: F811
    """The Recipe runner (recipe_runner.js) says a recipe's tested settings before Start ("8 at once · 128k context")
    and names a two-box option by its TP: `targets` is every target of the recipe by key — its `settings` and
    `estimated` as the recipe file states them (Target.view), `span` (its box count), `tp` and the `engine` it runs
    (the engine library's name). Read from the recipe library, never worked out in the page."""
    from vllm_lb import recipes
    from vllm_lb.engine_library import engines
    g = gateway(stocked=("node-1",))
    _, board = g.call("GET", "/lb/board")
    native = next(r for r in board["recipes"] if r["id"] == NATIVE)
    recipe = recipes.library()[NATIVE]
    assert set(native["targets"]) == set(recipe.targets) and native["targets"]
    for key, t in recipe.targets.items():
        assert native["targets"][key] == {"span": t.boxes, "tp": t.tp, "engine": engines()[recipe.engine_of(t)].name,
                                          "settings": t.view()["settings"], "estimated": t.estimated}
    assert native["targets"]["2x-gb10"]["settings"]["max_num_seqs"] == 6


def test_target_without_settings_is_null(gateway):  # noqa: F811
    """A target nothing was tested on states no settings: null on the board, never a number standing in for one."""
    from vllm_lb import recipes
    g = gateway(stocked=("node-1",))
    _, board = g.call("GET", "/lb/board")
    untested = [(rid, k) for rid, r in recipes.library().items() if r.startable
                for k, t in r.targets.items() if t.settings is None]
    assert untested, "the shipped library has a target with no tested settings"
    rows = {r["id"]: r for r in board["recipes"]}
    for rid, k in untested:
        if rid in rows:
            assert rows[rid]["targets"][k]["settings"] is None


def test_a_recipe_whose_engine_the_library_lacks_greys_its_own_row_never_the_board(gateway, monkeypatch):  # noqa: F811
    """`targets` names each target's engine from the engine library. A recipe whose engine the library lacks fails ITS
    row (unavailable, the reason naming the engine), never the whole GET /lb/board, and never a stand-in engine name."""
    from vllm_lb import engine_library, recipes
    lib = recipes.library()
    victim = lib[NATIVE]
    gone = {victim.engine_of(t) for t in victim.targets.values()}
    shipped = engine_library.engines()
    monkeypatch.setattr(engine_library, "engines", lambda: {k: v for k, v in shipped.items() if k not in gone})
    g = gateway(stocked=("node-1",))
    status, board = g.call("GET", "/lb/board")
    assert status == 200, board
    row = next(r for r in board["recipes"] if r["id"] == NATIVE)
    assert row["lit"] is False and row["placements"] == [] and row["targets"] == {}, row
    assert all(e in row["reason"] for e in gone) and "engine library" in row["reason"], row["reason"]
    others = [r for r in board["recipes"] if r["id"] != NATIVE]
    assert others and all(r["targets"] for r in others if not any(
        recipes.library()[r["id"]].engine_of(t) in gone for t in recipes.library()[r["id"]].targets.values()))


def test_a_failed_servers_phase_carries_the_nodes_own_detail(gateway):  # noqa: F811
    """A failed server says WHY on the board (the runner's row shows phase.reason): its loop's detail — the restart
    count, exit code and the node's own last error line (cluster.plan_local) — never an empty reason beside "failed"
    (the live run, 2026-12-04). A server that runs says no reason: its state is the whole story."""
    g = gateway()
    assert g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})[0] == 201
    said = "intent #1 (up): the node container restarted 9 time(s) (exit 1): engine: /models/M is neither a directory"
    g.hub.set_cluster({**g.hub.cluster_views["flash-next"], "state": "failed", "detail": said}, "flash-next")
    _, board = g.call("GET", "/lb/board")
    fn = next(s for s in board["servers"] if s["name"] == "flash-next")
    assert fn["phase"]["name"] == "failed" and fn["phase"]["reason"] == said, fn["phase"]
    g.hub.set_cluster({**g.hub.cluster_views["flash-next"], "state": "running", "detail": "TP=2 up (intent #1)"}, "flash-next")
    _, board = g.call("GET", "/lb/board")
    fn = next(s for s in board["servers"] if s["name"] == "flash-next")
    assert fn["phase"]["reason"] == "", fn["phase"]


def test_a_failed_servers_reason_is_clamped(gateway):  # noqa: F811
    """The detail comes from the node's own log (up to its tail's 64 KiB): on the board it is at most REASON_MAX_CHARS
    and an ellipsis — never the log itself."""
    from vllm_lb.board import REASON_MAX_CHARS
    g = gateway()
    assert g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})[0] == 201
    said = "intent #1 (up): the node container restarted 9 time(s) (exit 1): " + "x" * 10_000
    g.hub.set_cluster({**g.hub.cluster_views["flash-next"], "state": "failed", "detail": said}, "flash-next")
    _, board = g.call("GET", "/lb/board")
    r = next(s for s in board["servers"] if s["name"] == "flash-next")["phase"]["reason"]
    assert REASON_MAX_CHARS == 300 and r == said[:300] + "…", (len(r), r[-5:])


def test_a_stalled_servers_phase_carries_its_detail_too(gateway):  # noqa: F811
    """`stalled` is a failure as `failed` is (fleet_board.js FB_BAD): its detail is its reason on the board."""
    g = gateway()
    assert g.call("POST", "/lb/servers", {"recipe": NATIVE, "group": "pair"})[0] == 201
    said = "intent #1 (up): no token in 600 s since it loaded"
    g.hub.set_cluster({**g.hub.cluster_views["flash-next"], "state": "stalled", "detail": said}, "flash-next")
    _, board = g.call("GET", "/lb/board")
    fn = next(s for s in board["servers"] if s["name"] == "flash-next")
    assert fn["phase"]["name"] == "stalled" and fn["phase"]["reason"] == said, fn["phase"]
