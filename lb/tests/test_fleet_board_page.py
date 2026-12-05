"""The Fleet board on the page (vllm_lb/static/fleet_board.js, fleet_board.css): tests/fleet_board.node.js runs its
logic under node when node is on the path (the LB image ships none —
`docker run --rm -v "$PWD/lb":/lb:ro -w /lb node:22-slim node tests/fleet_board.node.js`; the CI browser gate runs every
tests/*.node.js); the markup, the build's stamps, the clock gateway.js gives it and the sheet's rules are pinned here.
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess

import pytest

HERE = pathlib.Path(__file__).resolve().parent
LB = HERE.parent
STATIC = LB / "vllm_lb" / "static"


@pytest.mark.skipif(shutil.which("node") is None,
                    reason="node is not in the LB image: run tests/fleet_board.node.js under node:22-slim")
def test_the_boards_logic_under_node():
    r = subprocess.run(["node", str(HERE / "fleet_board.node.js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "checks ok" in r.stdout


def test_the_board_is_the_servers_tiles_entry_surface():
    """In its modal, opened from the dock — both the page's, outside every layout tile, so no layout moves or hides
    them; hidden until it has drawn; every part the module mounts into is there — the network is one SVG, the bar speaks
    politely, the details and the picker are dialogs."""
    html = (STATIC / "index.html").read_text()
    # Re-pointed (operator 2026-12-05: "make it small size in left column (load balancer, port details one) but position
    # fixed bottom left, allow click to open full size modal"): the board left its tile under the server tabs for a
    # native modal dialog; the page keeps a fixed dock that opens it. Its title stays Cluster (operator 2026-12-04).
    tile = html[html.index('<dialog id="fb-modal"'):html.index('</dialog>', html.index('<dialog id="fb-modal"'))]
    main_end = html.index("</main>")
    assert main_end < html.index('<dialog id="fb-modal"') and main_end < html.index('<aside id="fb-dock"'), \
        "the dock and the modal are the page's, not a layout tile's"
    tabs = html[html.index('<div id="server-tabs" data-ly="tabs"'):html.index('id="requests-kill-say"')]
    assert 'id="fleet-board"' not in tabs, "the board is no longer drawn under the server tabs"
    dock = html[html.index('<aside id="fb-dock"'):html.index("</aside>", html.index('<aside id="fb-dock"'))]
    assert re.search(r'<button id="fb-dock-open"[^>]*aria-haspopup="dialog" aria-controls="fb-modal"', dock), \
        "the dock is a button that opens the modal"
    assert re.search(r'<button id="fb-dock-fold"[^>]*aria-controls="fb-dock-body" aria-expanded="true"', dock), \
        "the fold is its own button, saying whether the dock is open"
    assert 'id="fb-modal-close"' in tile, "the modal has a close button beside Esc and the backdrop"
    # ONE NAME PER LANDMARK (review 2026-12-05: three landmarks were all "Cluster"): the dock is the Cluster summary, the
    # modal is named by the board's own title, and the board inside it is no second named region
    assert re.search(r'<aside id="fb-dock" class="fb-dock" aria-label="Cluster summary"', html)
    assert re.search(r'<dialog id="fb-modal" class="fb-modal" aria-labelledby="fb-title">', html)
    assert re.search(r'<section id="fleet-board" class="fb" hidden>', tile)
    assert re.search(r'<header class="fb-head"><h2 id="fb-title">Cluster</h2><span class="fb-sum" id="fb-sum"></span>', tile), \
        "the board's own title, Cluster"
    # the dock button's name is its label; its lines (load balancers, boxes) are read as its description
    assert re.search(r'<button id="fb-dock-open"[^>]*aria-describedby="fb-dock-body"', dock), "the dock's lines are announced"
    # what a grid write said (box_grid.js bgStart / bgAct → fbSay) shows in the dock while the board's modal is closed
    assert re.search(r'<p id="fb-dock-say" class="fb-dock-say" role="status" aria-live="polite"></p>', dock)
    css = (STATIC / "fleet_board.css").read_text()
    assert re.search(r'\.fb-dock-say:empty\s*\{\s*display:\s*none', css), "nothing said: no line"
    # no room for the open dock (fleet_board.js `fbDockFits`): drawn as the pill, its fold button gone, the stored choice kept
    assert re.search(r'\.fb-dock\[data-room="none"\] \.fb-dock-fold\s*\{\s*display:\s*none', css)
    section = re.search(r'<details id="cluster-section".*?</details>', html, re.S).group(0)
    assert 'id="fleet-board"' not in section and "<h2>Fleet</h2>" in section, "the Fleet section holds the boxes' cards only"
    for needed in ('id="fb-sum"', 'id="fb-add"', 'id="fb-stage"', '<svg id="fb-net" class="fb-net" role="group" aria-label="Cluster network" tabindex="-1">', 'id="fb-bar" aria-live="polite"',
                   'id="fb-fail" role="alert"', 'id="fb-scrim"', 'id="fb-pop" role="dialog"', 'id="fb-picker" role="dialog"'):
        assert needed in tile, f"{needed} is not in the board"
    assert '>+ Add recipe</button>' in tile and 'aria-label="Add recipe"' in tile, "the picker lists recipes (operator)"
    assert "add a model" not in html.lower()


def test_the_module_and_sheet_are_wired_stamped_and_clocked():
    """lb/Dockerfile rewrites every static ref with a content hash and FAILS on a miss (AGENTS.md pitfalls); gateway.js
    hands it every status it takes from the stream — its clock."""
    html = (STATIC / "index.html").read_text()
    assert '<script src="/fleet_board.js"></script>' in html and '<link rel="stylesheet" href="/fleet_board.css">' in html
    assert html.index('"/clusters.js"') < html.index('"/fleet_board.js"') < html.index('"/gateway.js"'), \
        "after the tabs (Charts & settings selects through them), before the page that clocks it"
    dockerfile = (LB / "Dockerfile").read_text()
    loop = re.search(r"for f in ([^;]+); do", dockerfile).group(1).split()
    assert "fleet_board.js" in loop and "fleet_board.css" in loop
    assert "grep -q 'fleet_board.js?v=' index.html" in dockerfile and "grep -q 'fleet_board.css?v=' index.html" in dockerfile
    gw = (STATIC / "gateway.js").read_text()
    assert "if (typeof renderFleetBoard === 'function') renderFleetBoard();" in gw


def test_the_phone_layout_at_every_width_in_the_panels_tokens():
    """One card, ≤ 420 px, centred — never stretched (operator, 2026-12-03); touch targets; the colours are the
    panel's tokens, and the only new ones, --lb-0..3, are read from the panel's own tag hues so every style follows."""
    css = (STATIC / "fleet_board.css").read_text()
    card = re.search(r"^\.fb \{([^}]*)\}", css, re.M).group(1)
    assert "max-width: 420px" in card and "margin: 8px auto" in card
    assert re.search(r"\.fb-pk-row \{[^}]*min-height: 44px", css), "picker rows are 44 px targets"
    assert re.search(r"\.fb-btn \{[^}]*min-height: 30px", css)
    assert "prefers-reduced-motion" in css, "the spinner stops for a reader who asked"
    # the details' head: the name whole (a long one breaks only where it must), the state badge cut with an ellipsis —
    # the whole sentence is the "Right now" line below it — so a long job phase never squeezes the name to "pai r"
    assert re.search(r"\.fb-ttl \{[^}]*flex: 0 1 auto", css) and re.search(r"\.fb-pop h3 \.fb-badge \{[^}]*text-overflow: ellipsis", css)
    assert re.search(r"\.fb-kind \{[^}]*white-space: nowrap", css)
    body = css.split("*/", 1)[1]
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", body), "no colour literal: tokens only"
    tokens = (STATIC / "gateway.css").read_text()
    for i, tag in enumerate(("--tag-sglang", "--tag-drafter", "--tag-tensorfold")):
        assert f"--lb-{i}: rgb(var({tag}));" in tokens
    assert "--lb-3: var(--vivid-orange);" in tokens       # the skin's ochre (skins.py TOKENS)
    js = (STATIC / "fleet_board.js").read_text()
    assert "FB_MAX_W = 420" in js


def test_the_board_reads_only_its_document_and_writes_only_api_routes():
    """GET /lb/board is the one read; every write is a route the API names (servers_api.py, routes.py) — a drop never
    creates a load balancer: only the explicit "+ new load balancer" POSTs one."""
    js = (STATIC / "fleet_board.js").read_text().split("'use strict'", 1)[1]
    urls = set(re.findall(r"'(/lb/[a-z/-]*)", js)) | set(re.findall(r"`(/lb/[a-z/-]*)", js))
    assert urls == {"/lb/board", "/lb/servers", "/lb/servers/", "/lb/load-balancers", "/lb/load-balancers/", "/lb/boxes/"}, urls
    # The board keeps no state of its own in the browser. The one key is the DOCK's fold (operator 2026-12-05: the dock
    # collapsible to a pill, remembered like the page's other UI prefs) — `fbDockStore`, and nothing else touches it.
    store = re.search(r"const fbDockStore = \{.*?\n\};\n", js, re.S)
    assert store and "localStorage" in store.group(0) and "const FB_DOCK_KEY = 'lb.boardDock';" in js
    rest = js.replace(store.group(0), "")
    assert "/lb/status" not in js and "localStorage" not in rest


def test_no_page_file_still_speaks_of_the_retired_launcher():
    """The launcher window is retired (2026-12-03): the board's "+ Add recipe" starts a server. No page file — markup,
    script, sheet or style — keeps a comment, id or word of it, so nobody reads one and goes looking for it."""
    left = [p.relative_to(STATIC).as_posix() for p in STATIC.rglob("*") if p.is_file()
            and p.suffix in (".html", ".js", ".css", ".json") and "launcher" in p.read_text(encoding="utf-8").lower()]
    assert left == [], f"the retired launcher is still named in {left}"
