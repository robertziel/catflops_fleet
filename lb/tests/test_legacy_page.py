"""THE LEGACY VIEW (operator, 2026-12-05: "anything below this part move to separate `/legacy` view, where we store
legacy components for now" — "this part" being the server tabs row).

What is pinned here, and why:

  THE SPLIT      `/` keeps the header, the queued leases, the Activity feed, the Fleet (the box matrix), the server
                 tabs and the Cluster board. Everything that stood BELOW the tabs — the selected server's panel (the
                 Recipe runner, its card, the test swarm, the planner's per-rank rows), the engine throughput, the slim
                 "Held & other requests" card and the saturation — is served at `/legacy` (static legacy.html), each
                 with its scripts, so it keeps working there. `/` no longer carries any of them.
  THE EDITOR     the grid's per-cell Settings MOVES the server editor (`#cluster-settings` + `#cluster-action`) into
                 the cell. Its markup is one definition (server_editor.js) put into `#server-editor` on BOTH pages: a
                 hidden home on `/`, inside the panel on `/legacy`. A page without that home fails loudly (the node
                 test tests/legacy_split.node.js).
  THE ROUTE      `/legacy` (and `/legacy/`) is an alias for the static legacy.html, as `/benchmarks` is for
                 benchmarks.html; a member reads it as they read `/` (roles.MEMBER_READS).
  THE LAYOUT     index.html stays the ONE registry of movable elements (data-ly, layout.js); legacy.html is a fixed
                 page: no data-ly, no layout.js — a second registry would fight the first over the browser's
                 `lb.layout`.
  THE BUILD      lb/Dockerfile stamps every ref legacy.html links and fails on a miss.
"""
from __future__ import annotations

import http.client
import pathlib
import re

import pytest

from tests.fakes import FakeBackend
from vllm_lb import roles
from vllm_lb.config import Config, VllmBox
from vllm_lb.hub import Hub
from vllm_lb.proxy import Proxy

HERE = pathlib.Path(__file__).resolve().parent
LB = HERE.parent
STATIC = LB / "vllm_lb" / "static"

#: The hosts that moved to /legacy: the panel (its Recipe runner, swarm and per-rank planner rows inside it), the
#: engine throughput, the slim requests card and the saturation.
MOVED = ("cluster-panel", "recipe-runner", "swarm", "cluster-boxes", "lb-servers", "lb-requests-cols", "lb-requests",
         "sat-section", "cluster-saturation")
#: What `/` keeps.
KEPT = ("lb-queued", "events-section", "cluster-section", "lb-backends", "server-tabs", "tablist", "fleet-board",
        "server-editor", "requests-kill-say")


def ids(html: str) -> set[str]:
    return set(re.findall(r'\bid="([^"]+)"', html))


@pytest.fixture
def proxy():
    b = FakeBackend()
    cfg = Config(endpoint_bind="", vllm_boxes=(VllmBox("box-a-gpu", "box-a", b.url),), listen_host="127.0.0.1", listen_port=0)
    p = Proxy(cfg, Hub(cfg))
    p.start()
    yield p
    p.stop()
    b.close()


def get(proxy, path: str, headers: dict | None = None) -> tuple[int, str, str]:
    c = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
    c.request("GET", path, headers=headers or {})
    r = c.getresponse()
    body = r.read().decode("utf-8", "replace")
    c.close()
    return r.status, r.getheader("Content-Type") or "", body


@pytest.mark.parametrize("path", ["/legacy", "/legacy/", "/legacy.html"])
def test_legacy_is_served_with_every_section_that_moved(proxy, path):
    status, ctype, body = get(proxy, path)
    assert status == 200 and "text/html" in ctype
    have = ids(body)
    for i in MOVED + ("server-editor", "tablist"):
        assert i in have, f"/legacy lacks #{i}"
    assert 'href="/"' in body and "Back to fleet" in body


def test_the_main_page_no_longer_carries_what_moved_and_keeps_the_fleet(proxy):
    status, ctype, body = get(proxy, "/")
    assert status == 200 and "text/html" in ctype
    have = ids(body)
    for i in MOVED:
        assert i not in have, f"/ still carries #{i}: it moved to /legacy"
    for i in KEPT:
        assert i in have, f"/ lost #{i}"
    link = re.search(r'<a class="page-link" href="/legacy"[^>]*>(.*?)</a>', body)
    assert link and re.sub(r"<[^>]+>", "", link.group(1)) == "Legacy view", "the header links the legacy view"


def test_the_editor_has_a_hidden_home_on_the_main_page_and_sits_in_the_panel_on_legacy():
    main = (STATIC / "index.html").read_text()
    legacy = (STATIC / "legacy.html").read_text()
    assert re.search(r'<div id="server-editor"[^>]*\bhidden\b', main), "/: the editor's home is hidden until a cell borrows it"
    panel = legacy[legacy.index('id="cluster-panel"'):legacy.index('id="lb-servers"')]
    assert re.search(r'<div id="server-editor"(?![^>]*\bhidden\b)[^>]*>', panel), "/legacy: the editor shows in the panel"
    editor = (STATIC / "server_editor.js").read_text()
    for i in ("cluster-settings", "cluster-action", "cluster-toggle", "cluster-apply", "cluster-recommended"):
        assert f'id="{i}"' in editor, f"the editor's one definition carries #{i}"
        assert f'id="{i}"' not in main and f'id="{i}"' not in legacy, f"#{i} is defined once, in server_editor.js"
    for page in (main, legacy):
        assert page.index('"/server_editor.js"') < page.index('"/gateway.js"'), "the editor is in the page before gateway.js wires it"


def test_legacy_is_a_fixed_page_outside_the_layout_registry():
    legacy = (STATIC / "legacy.html").read_text()
    assert "data-ly=" not in legacy and "/layout.js" not in legacy and 'id="layout-button"' not in legacy


def test_a_member_reads_legacy_as_they_read_the_main_page():
    assert "/legacy" in roles.MEMBER_READS and "/" in roles.MEMBER_READS
    assert roles.member_may("GET", "/legacy", lambda p: False)


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("path", ["/legacy", "/legacy/", "/legacy.html"])
def test_a_member_reads_every_spelling_the_proxy_serves_legacy_at(method, path):
    """proxy.py serves /legacy and /legacy/ as legacy.html (nginx and the gate accept both): a member is refused none of
    them — member_may sees the RAW path, so the trailing slash is listed, not normalised (an exact name)."""
    static = lambda p: p == "/legacy.html"                                              # noqa: E731
    assert roles.member_may(method, path, static), path
    assert not roles.member_may("POST", path, static)


def test_the_build_stamps_every_ref_legacy_links():
    dockerfile = (LB / "Dockerfile").read_text()
    legacy = (STATIC / "legacy.html").read_text()
    loop = re.search(r"for f in ([^;]+); do", dockerfile.split("RUN cd /app/vllm_lb/static \\")[1]).group(1).split()
    assert "server_editor.js" in loop
    pages = re.search(r'sed -i "s#\\"/\$f\\"#\\"/\$f\?v=\$v\\"#g" ([^;]+);', dockerfile).group(1).split()
    assert "legacy.html" in pages and "index.html" in pages
    for ref in re.findall(r'(?:src|href)="/([a-z_-]+\.(?:js|css))"', legacy):
        assert ref in loop, f"legacy.html links {ref}: the stamp loop must hash it"
        assert f"grep -q '{ref}?v=' legacy.html" in dockerfile, f"the build fails if {ref}'s stamp missed in legacy.html"

