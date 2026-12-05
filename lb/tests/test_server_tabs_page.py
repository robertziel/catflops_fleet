"""The server tabs and the page's two sections (worklog/parallel-clusters.md, "Servers, not clusters"): tests/server_tabs.node.js
runs under node when it is on the path (the LB image ships none —
`docker run --rm -v "$PWD/lb":/lb:ro -w /lb node:22-slim node tests/server_tabs.node.js`); the markup is pinned here."""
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
                    reason="node is not in the LB image: run tests/server_tabs.node.js under node:22-slim")
def test_one_tab_per_server_selects_it_on_the_page():
    r = subprocess.run(["node", str(HERE / "server_tabs.node.js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ok" in r.stdout


def test_the_tabs_module_is_wired_into_the_page_and_the_build_stamps_it():
    """lb/Dockerfile rewrites every static ref with a content hash and FAILS on a miss (AGENTS.md pitfalls)."""
    html = (STATIC / "index.html").read_text()
    assert '<script src="/clusters.js"></script>' in html
    assert html.index('"/clusters.js"') < html.index('"/gateway.js"'), "the tabs' module is loaded before the page's"
    dockerfile = (LB / "Dockerfile").read_text()
    loop = re.search(r"for f in ([^;]+); do", dockerfile).group(1)
    assert "clusters.js" in loop.split()
    assert "grep -q 'clusters.js?v=' index.html" in dockerfile
    gateway = (STATIC / "gateway.js").read_text()
    assert "renderClusters(s)" in gateway, "the poll hands every status to the tabs"
    assert "function renderStatus(s)" in gateway, "the one entry a tab's selection redraws the page through"


def test_the_page_is_two_sections_the_selected_server_and_the_cluster_of_boxes():
    """Operator (2026-10-17): the upper section is the SELECTED server alone — its card, its engine, its requests;
    the machines are a separate section titled "Fleet" (every box), never switched by the tab; "Server" is an engine."""
    html = (STATIC / "index.html").read_text()
    tablist = re.search(r'<div id="tablist"[^>]*>(.*?)</div>', html, re.S)
    assert tablist and 'aria-label="servers"' in tablist.group(0)
    assert "tab-btn-fleet" not in html and "tab-btn-clusters" not in html and 'id="tab-clusters"' not in html, "no Fleet or Clusters tab"
    assert "clusters-panel" not in html and "cluster-pick" not in html, "the Clusters cards and the card's chips are gone: the tabs select"
    # Since 2026-12-05 the selected server's card, its engine, its requests and its saturation are /legacy's
    # (legacy.html; operator: "anything below this part move to separate `/legacy` view"), where the same tabs select
    # them; on `/` a tab marks the server's boxes and is the server the Settings editor edits.
    legacy = (STATIC / "legacy.html").read_text()
    assert re.search(r'<section id="cluster-panel"[^>]*role="tabpanel"', legacy), "a tab controls the server's card, on /legacy"
    assert re.search(r'<div id="tablist" role="tablist" aria-label="servers">', legacy), "/legacy has the tabs too"
    assert "tab-server" not in html and 'aria-controls="cluster-panel"' in (STATIC / "clusters.js").read_text()
    for own in ("cluster-panel", "lb-servers", "lb-requests-cols", "sat-section"):
        assert f'id="{own}"' in legacy and f'id="{own}"' not in html, f"{own} is the selected server's, on /legacy"
    assert re.search(r'id="lb-backends"(?! data-ly)', html) and 'id="cluster-section" data-ly="cluster"' in html, \
        "the machines are the Fleet tile, not the server's"
    # Operator's naming (2026-12-04): the FLEET is every box; a CLUSTER is a smaller group of boxes in it (a box_group).
    # The section of every box is the Fleet — its id and layout key stay `cluster`, so no saved layout breaks.
    fleet = re.search(r'<details id="cluster-section" data-ly="cluster" data-ly-label="Fleet" class="section" open>\s*<summary><h2>Fleet</h2>.*?</details>', html, re.S)
    assert fleet and 'id="lb-backends" class="machines"' in fleet.group(0), "the boxes are the Fleet section"
    assert html.index('id="cluster-section"') < html.index('<nav class="tabs">'), \
        "operator 2026-10-18: the Fleet section sits over the server tabs (the default template's order is the markup's)"
    assert "<h2>Servers not serving</h2>" not in html and "<h2>Other servers</h2>" not in html, \
        "Other servers is retired (2026-10-17): the tabs are the run's servers"
    assert 'id="lb-summary"' not in html and 'id="chat"' not in html, "the Fleet and Chat sections are retired"
    nav = re.search(r'<nav class="tabs">(.*?)</nav>', html, re.S).group(1)
    assert "<button" not in nav.split("</div>", 1)[1] and 'id="launcher-open"' not in html, \
        'no "+" beside the tabs: the Fleet board\'s "+ Add recipe" is where a server is started (test_fleet_board_page.py)'
    assert "tab-btn-add" not in html and 'id="tab-add"' not in html, "no + tab and no + page"
    assert "add-panel" not in html and "no server declared" not in html, "the declared-servers list is gone"
    editor = (STATIC / "server_editor.js").read_text()      # the editor's one definition, on both pages
    assert "Start server" in editor and "Start cluster" not in editor and "Start cluster" not in html
    server = legacy[legacy.index('id="cluster-panel"'):legacy.index('id="lb-servers"')]
    assert 'id="cluster-links"' in server, "the server's own pages: performance, sessions, connect"
    for page in (html, legacy):
        top = page.split('<header class="top">')[1].split("</header>")[0]
        assert "connect-open" not in top and "/benchmarks" not in top and "/sessions" not in top, "nothing fleet-wide has a page: no header links"
    assert "<summary>Boxes</summary>" not in html + legacy and "Planner &middot; per rank" in legacy, \
        "the card's disclosure is the planner's per-rank reading, the Fleet section the hardware — named apart"


def test_the_operator_reads_server_never_cluster_in_the_panel_words():
    """Code names, API fields and ids keep `cluster`; what is SHOWN says server. The API's own sentences (a 409's
    message) are the API's words and are out of scope here (worklog)."""
    html = (STATIC / "index.html").read_text()
    body = re.sub(r"<!--.*?-->", "", html, flags=re.S)
    shown = re.findall(r'>([^<]*?)<|(?:aria-label|title|placeholder)="([^"]*)"', body)
    said = [a or b for a, b in shown if re.search(r"cluster", a or b, re.I)]
    # the board's name: the dock (its landmark "Cluster summary" and its head — operator 2026-12-05: the board opens from
    # a dock at the bottom-left), the board's title (which also names its modal: aria-labelledby, one landmark name,
    # not three) and its network
    assert said == ["Cluster summary", "Cluster", "Cluster", "Cluster network"], \
        f"the only visible 'cluster' is the board's name (the dock, its title, its network): {said}"
    # what moved to /legacy (its page, and the editor's one definition both pages carry) shows none at all
    editor = (STATIC / "server_editor.js").read_text()
    editor = editor[editor.index("const SERVER_EDITOR_HTML = `"):editor.index("\n`;")]
    for name, markup in (("legacy.html", (STATIC / "legacy.html").read_text()), ("server_editor.js", editor)):
        moved = re.sub(r"<!--.*?-->", "", markup, flags=re.S)
        seen = re.findall(r'>([^<]*?)<|(?:aria-label|title|placeholder)="([^"]*)"', moved)
        assert not [a or b for a, b in seen if re.search(r"cluster", a or b, re.I)], f"{name} shows 'cluster'"
    js = (STATIC / "gateway.js").read_text()
    for label in ("'Stop cluster'", "'Start cluster'", "'Stop node'", "'Start node'", "cluster on'", "rank of cluster"):
        assert label not in js, label
    assert "`Stop ${c.name}`" in js and "`Start ${c.name}`" in js, \
        "the hold button names the server it acts on (design, 2026-12-04: three Starts on one screen)"
    css = (STATIC / "gateway.css").read_text()
    assert "cl-chip" not in css and ".cl-open" not in css and ".cl-engine" not in css, "the Clusters cards' styles are gone"
    phone = re.search(r"@media \(max-width: 600px\) \{\s*/\* 44 px touch targets[^}]*\}[^}]*\}", css)
    assert phone and '[role="tab"]' in phone.group(0) and ".cl-act" in phone.group(0) and "min-height: 44px" in phone.group(0)
    assert ".cl-card" not in css and ".clusters {" not in css, "the declared-servers cards' styles are gone with the list"


def test_the_servers_pages_take_a_server_and_say_what_they_cannot_split():
    """performance / sessions `?server=<name>`: the title names the server; the perf log carries no server name
    (control._record feeds none while several run), so the figures are replaced by the reason, never another server's."""
    for page, js in (("benchmarks", "benchmarks.js"), ("sessions", "sessions.js")):
        html = (STATIC / f"{page}.html").read_text()
        src = (STATIC / js).read_text()
        assert "serverScope(" in src, f"{js} reads ?server="
        assert 'id="server-only"' in html, f"{page}.html has the slot the reason is written to"
    gateway = (STATIC / "gateway.js").read_text()
    assert "?server=${encodeURIComponent(c.name)}" in gateway and "`/benchmarks${q}`" in gateway and "`/sessions${q}`" in gateway
    assert "function scopeQueue(" in gateway, "the Requests card is the selected server's rows, counts and decode"
