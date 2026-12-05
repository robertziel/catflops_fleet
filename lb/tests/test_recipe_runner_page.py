"""THE RECIPE RUNNER on the page (vllm_lb/static/recipe_runner.js): the top of the server panel, where a
recipe is run — its markup, its stamped assets, the list it replaces, and its logic (tests/recipe_runner.node.js).
Since 2026-12-05 the server panel, the runner with it, is /legacy's (legacy.html; operator: "anything below this part
move to separate `/legacy` view"), and the settings it shows are the editor's one definition (server_editor.js).

The LB image has no node, so the node test runs where node exists and SKIPS — naming the command — where it does not:

    docker run --rm -v "$PWD/lb":/lb:ro -w /lb node:22-slim node tests/recipe_runner.node.js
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


def _panel() -> str:
    html = (STATIC / "legacy.html").read_text()
    return html[html.index('<section id="cluster-panel"'):html.index('<section id="lb-servers"')]


def _editor() -> str:
    return (STATIC / "server_editor.js").read_text()


def test_the_server_panel_is_the_recipe_runner_and_opens_with_it():
    html = (STATIC / "legacy.html").read_text()
    assert re.search(r'<section id="cluster-panel" class="cluster" role="tabpanel"', html), "the panel, on /legacy"
    assert "/recipe_runner.js" not in (STATIC / "index.html").read_text(), "the runner is /legacy's alone"
    panel = _panel()
    runner = panel.index('<section id="recipe-runner"')
    assert runner < panel.index('class="cluster-head"'), "the runner is the top of the panel"
    for needed in ('<h2 id="rr-title">Recipe runner</h2>', 'id="rr-top"', 'id="rr-wiz"', 'id="rr-q" type="search"',
                   'data-act="q"', 'id="rr-recipes"', 'id="rr-options"', 'id="rr-start"'):
        assert needed in panel, f"{needed} is not in the runner"


def test_the_flat_server_list_is_gone():
    """The load balancer tabs and their rows replace it: one list of the servers, not two."""
    assert 'id="server-states"' not in (STATIC / "index.html").read_text()
    gw = (STATIC / "gateway.js").read_text()
    assert "renderServerStates" not in gw and "serverStateRow" not in gw


def test_the_settings_are_titled_settings_and_folded_at_first():
    panel = _editor()
    assert '<div id="server-editor" class="server-editor">' in _panel(), "the panel carries the editor's home"
    assert '<details id="cluster-settings" class="cluster-settings">' in panel, "folded at first: no `open`"
    assert '<summary id="cluster-settings-summary">Settings</summary>' in panel
    gw = (STATIC / "gateway.js").read_text()
    assert "'Next start'" not in gw and "'Change settings'" not in gw, "one title: Settings"
    assert 'id="rr-recipe-said"' in panel, "a recipe server says its recipe where the Model picker was"


def test_a_mode_change_folds_the_settings_again():
    """The Settings disclosure folds on a mode change (operator, 2026-12-04: a run starts from the Recipe runner), in
    renderSettingsDisclosure itself — not only in the markup's first state."""
    gw = (STATIC / "gateway.js").read_text()
    body = gw[gw.index("function renderSettingsDisclosure("):]
    body = body[:body.index("\nfunction ")]
    assert "outer.open = false;" in body


def test_the_runner_is_wired_stamped_and_clocked():
    html = (STATIC / "legacy.html").read_text()
    assert '<script src="/recipe_runner.js"></script>' in html and '<link rel="stylesheet" href="/recipe_runner.css">' in html
    assert html.index('"/fleet_board.js"') < html.index('"/recipe_runner.js"') < html.index('"/gateway.js"'), \
        "after the board (its document and helpers), before the page that clocks it"
    dockerfile = (LB / "Dockerfile").read_text()
    loop = re.search(r"for f in ([^;]+); do", dockerfile).group(1).split()
    assert "recipe_runner.js" in loop and "recipe_runner.css" in loop
    assert "grep -q 'recipe_runner.js?v=' legacy.html" in dockerfile and "grep -q 'recipe_runner.css?v=' legacy.html" in dockerfile
    gw = (STATIC / "gateway.js").read_text()
    assert "if (typeof rrRender === 'function') rrRender();" in gw


def test_the_board_is_not_touched():
    """The schema is frozen (operator, 2026-12-04): the runner reads the board's document and writes through its fbSend,
    and nothing in fleet_board.js names the runner."""
    assert not re.findall(r"\brr[A-Z]\w*", (STATIC / "fleet_board.js").read_text())


@pytest.mark.skipif(shutil.which("node") is None,
                    reason="node is not in the LB image: run tests/recipe_runner.node.js under node:22-slim")
def test_the_runner_logic():
    r = subprocess.run(["node", str(HERE / "recipe_runner.node.js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "recipe_runner.node.js:" in r.stdout and "checks ok" in r.stdout
