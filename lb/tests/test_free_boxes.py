"""A FREE BOX (Phase A F1, 2026-12-04): a box whose card serves and on which no server of the fleet runs yet is a drop
target, not a fault. The fleet file of a deployment that has only written its boxes (R10/R12: boxes by hand, servers
dropped from recipes on the board) loads, and recipes are offered on its boxes. A lane a recipe does not fit says what
ACTUALLY fails — never "needs 2 linked <type> boxes" of a lane that has two linked boxes of that type.
"""
from __future__ import annotations

import re

from tests.fleet_files import write
from tests.test_placement import HEADS, NATIVE, _run, pins, stock, native_tag
from vllm_lb import inventory, placement
from vllm_lb.catalog import ModelCatalog
from vllm_lb.fleet import parse_fleet

#: HEADS with no server at all: only the boxes, their groups and one load balancer — what R10 says an operator writes.
FREE = re.sub(r"\nservers:\n(?:  .*\n)+", "\nservers: {}\n", HEADS).replace(
    "loose: [[pair, node-1-classic, node-2-classic]]", "loose: []")
#: FREE with the pair boxes' GB10 cards set not to serve.
QUIET = FREE.replace("{index: 0, type: gb10, serves: true}", "{index: 0, type: gb10, serves: false}")


def test_a_fleet_of_boxes_with_no_server_loads():
    assert "servers: {}" in FREE and "node-1-classic" not in FREE
    f = parse_fleet(FREE, "fleet.yml")
    assert dict(f.servers) == {} and dict(f.backends) == {}
    assert [c.type.key for c in f.boxes["node-1"].serving_cards] == ["gb10"], "its card still serves"


def _place(tmp_path, text, recipe=NATIVE, group="pair"):
    cfg, hub, run = _run(tmp_path, text)
    for b in ("node-1", "node-2"):
        stock(tmp_path, b, {native_tag(): {"id": "sha256:" + "a" * 64, "bytes": 21_000_000_000}})
    return placement.place(run, recipe, group, catalog=ModelCatalog.load(),
                           inventory=inventory.Inventory(str(tmp_path / "inventory")), pins_dir=pins(tmp_path))


def test_a_recipe_is_offered_on_free_boxes(tmp_path):
    p = _place(tmp_path, FREE)
    assert p.fits and p.target == "2x-gb10" and p.boxes == ("node-1", "node-2")
    assert p.reason == "" and p.blockers == (), p.view()


def test_two_linked_boxes_whose_cards_do_not_serve_say_so_not_that_two_are_needed(tmp_path):
    write(tmp_path, QUIET)
    p = _place(tmp_path, QUIET)
    assert not p.fits and p.kind == "no_fit"
    assert "needs 2 linked" not in p.reason, p.reason
    assert "serves: false" in p.reason and "node-1" in p.reason and "node-2" in p.reason, p.reason


def test_a_named_target_on_boxes_whose_cards_do_not_serve_says_so(tmp_path):
    cfg, hub, run = _run(tmp_path, QUIET)
    q = placement.place(run, NATIVE, "pair", target="2x-gb10", catalog=ModelCatalog.load(),
                        inventory=inventory.Inventory(str(tmp_path / "inventory")), pins_dir=pins(tmp_path))
    assert not q.fits and "serves: false" in q.reason and "needs 2 linked" not in q.reason, q.reason


def test_a_lane_of_other_hardware_still_says_what_the_recipe_needs(tmp_path):
    from vllm_lb.hardware import types
    cfg, hub, run = _run(tmp_path, FREE)
    q = placement.place(run, NATIVE, "gateway", target="2x-gb10", catalog=ModelCatalog.load(),
                        inventory=inventory.Inventory(str(tmp_path / "inventory")), pins_dir=pins(tmp_path))
    assert q.reason.startswith("needs 2 linked ") and types()["gb10"].name in q.reason, q.reason


# ── the board ────────────────────────────────────────────────────────────────────────────────────────────────────────

from tests.test_servers_api import gateway  # noqa: E402,F401 — the fixture


def test_the_board_offers_recipes_on_free_boxes(gateway):  # noqa: F811
    g = gateway(text=FREE, off=())
    status, board = g.call("GET", "/lb/board")
    assert status == 200, board
    native = next(r for r in board["recipes"] if r["id"] == NATIVE)
    assert native["lit"] is True and [p["group"] for p in native["placements"]] == ["pair"], native


def test_the_board_greys_a_recipe_on_quiet_cards_with_the_true_reason(gateway):  # noqa: F811
    g = gateway(text=QUIET, off=())
    _, board = g.call("GET", "/lb/board")
    native = next(r for r in board["recipes"] if r["id"] == NATIVE)
    assert native["lit"] is False and "serves: false" in native["reason"], native["reason"]
    assert native["kind"] == "no_fit"


def test_the_gateway_lane_with_no_serving_card_is_not_asked(gateway):  # noqa: F811
    """F10: the root lane runs the load balancers; with no card that serves it is no place for a recipe, so the board
    lists no "needs 2 linked …" line for it under every recipe."""
    g = gateway(text=FREE, off=())
    _, board = g.call("GET", "/lb/board")
    for r in board["recipes"]:
        assert all(b["boxes"] != ["gateway"] for b in r["blocked"]), (r["id"], r["blocked"])
