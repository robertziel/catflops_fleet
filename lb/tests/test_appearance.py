"""THE GATEWAY'S APPEARANCE (vllm_lb/appearance.py) — which skin every page shows, saved by the Customize switch
(operator, 2026-12-05: "copy customisation button and system … make aurora default").

  THE DEFAULT     a gateway where nobody chose shows Aurora: no file is revision 0 with {skin: aurora}.
  A SAVE          a new revision on top of the one the page loaded (`base`); someone saved since → Conflict (409) with
                  the newest; a skin no file has, an unknown key, a missing one → Refused (422); auto is a choice; every
                  earlier revision is kept as the history.
  A SKIN GONE     a saved skin whose file was removed since is read as it is (the page reports it) — never replaced.
  A BROKEN FILE   is an error at the read, naming the file — never a quiet default.
  SERVED          every page carries the skins, the current revision and the skins' CSS in its <head> (the three
                  slots), a member's too; GET /lb/appearance answers the same with the history; POST saves — a member
                  is refused both routes (they are under /lb/), but reads a skin's wallpaper as the page needs it.
  RETIRED         the fleet file's `panel:` block (the old deployment default style) is refused at boot naming this.
"""
from __future__ import annotations

import hashlib
import html
import http.client
import json
import pathlib
import re
import shutil
import subprocess

import pytest

from tests.fakes import FakeBackend
from tests.fleet_files import PAIR
from vllm_lb import appearance, skins
from vllm_lb.config import Config, VllmBox
from vllm_lb.fleet import parse_fleet
from vllm_lb.hub import Hub
from vllm_lb.proxy import Proxy

LB = pathlib.Path(__file__).resolve().parent.parent
STATIC = LB / "vllm_lb" / "static"
PAGES = ("index.html", "benchmarks.html", "sessions.html", "legacy.html")


@pytest.fixture
def store(tmp_path):
    return appearance.Appearance(str(tmp_path / "state" / "appearance.json"), skins.library(), clock=lambda: 1000.0)


# ── the store ───────────────────────────────────────────────────────────────────────────────────────

def test_nobody_chose_is_aurora(store):
    assert store.current() == {"revision": 0, "doc": {"skin": "aurora"}}
    assert appearance.DEFAULT == {"skin": "aurora"}
    assert skins.find(skins.library(), appearance.DEFAULT["skin"]) is not None


def test_a_save_is_a_new_revision_and_the_history_keeps_every_one(store):
    assert store.save({"skin": "matrix"}, 0, "admin") == {"revision": 1, "doc": {"skin": "matrix"}}
    assert store.save({"skin": "auto"}, 1, "admin") == {"revision": 2, "doc": {"skin": "auto"}}
    assert store.current() == {"revision": 2, "doc": {"skin": "auto"}}
    assert [h["id"] for h in store.history()] == [2, 1]
    on_disk = json.loads(pathlib.Path(store.path).read_text())
    assert [r["doc"]["skin"] for r in on_disk["revisions"]] == ["matrix", "auto"]


def test_the_history_keeps_the_newest_HISTORY_revisions_and_numbering_goes_on(store):
    """At most HISTORY revisions are kept (the oldest go); ids keep increasing past the cut, and the next save's base
    is the newest id — numbering never restarts, so a page's stale base is still a stale base."""
    looks = ("dark", "light")
    for i in range(appearance.HISTORY + 5):
        assert store.save({"skin": looks[i % 2]}, i, "admin")["revision"] == i + 1
    revs = json.loads(pathlib.Path(store.path).read_text())["revisions"]
    assert len(revs) == appearance.HISTORY == 200
    assert [r["id"] for r in revs] == list(range(6, appearance.HISTORY + 6))
    assert store.current()["revision"] == appearance.HISTORY + 5
    assert store.save({"skin": "aurora"}, appearance.HISTORY + 5, "admin")["revision"] == appearance.HISTORY + 6
    with pytest.raises(appearance.Conflict):
        store.save({"skin": "dark"}, 3, "admin")


def test_a_save_on_a_stale_revision_is_a_conflict(store):
    store.save({"skin": "light"}, 0, "one tab")
    with pytest.raises(appearance.Conflict, match="revision 0 is not the newest"):
        store.save({"skin": "dark"}, 0, "another tab")
    assert store.current()["doc"] == {"skin": "light"}


@pytest.mark.parametrize("doc, says", [
    ({"skin": "neon"}, "skin 'neon' is not one of auto, light, dark, aurora, matrix, vibe"),
    ({}, "missing skin"),
    ({"skin": "dark", "font": "inter"}, "unknown font"),
    ({"skin": "Dark"}, "skin must be a skin's key or auto"),
    ({"skin": 3}, "skin must be a skin's key or auto"),
    ("dark", "appearance must be an object"),
])
def test_a_document_that_names_no_look_is_refused(store, doc, says):
    with pytest.raises(appearance.Refused, match=re.escape(says)):
        store.save(doc, 0, "admin")
    assert store.current()["revision"] == 0


def test_base_and_author_are_required(store):
    with pytest.raises(appearance.Refused, match="base must be the revision"):
        store.save({"skin": "dark"}, "0", "admin")
    with pytest.raises(appearance.Refused, match="base must be the revision"):
        store.save({"skin": "dark"}, True, "admin")
    with pytest.raises(appearance.Refused, match="author is required"):
        store.save({"skin": "dark"}, 0, "")


def test_a_saved_skin_whose_file_is_gone_is_read_as_it_is(store):
    pathlib.Path(store.path).parent.mkdir(parents=True)
    pathlib.Path(store.path).write_text(json.dumps({"revisions": [
        {"id": 7, "doc": {"skin": "ocean"}, "author": "admin", "at": 1}]}))
    assert store.current() == {"revision": 7, "doc": {"skin": "ocean"}}


@pytest.mark.parametrize("text", ["{not json", "[]", '{"revisions": []}', '{"revisions": [{"id": 1}]}',
                                  '{"revisions": [{"id": 1, "author": "a", "doc": {"skin": "x", "font": "y"}}]}'])
def test_a_broken_file_is_an_error_naming_it_never_the_default(store, text):
    pathlib.Path(store.path).parent.mkdir(parents=True)
    pathlib.Path(store.path).write_text(text)
    with pytest.raises(ValueError, match="appearance.json"):
        store.current()


def _library_without(tmp_path, key: str) -> tuple[dict, ...]:
    """The shipped library copied with one skin left out."""
    src = LB / "vllm_lb" / "library" / "skins"
    dst = tmp_path / "skins"
    shutil.copytree(src, dst)
    gone = dst / key
    shutil.rmtree(gone) if gone.is_dir() else (dst / f"{key}.yml").unlink()
    return skins.load(dst)


def test_a_library_without_the_default_skin_refuses_the_boot_naming_it(tmp_path):
    """DEFAULT is what a gateway where nobody chose shows: a library without it would show the dark base under a false
    "saved skin is no skin file" notice, and the switch's Reset would pick a skin the page cannot name. Refused at
    boot instead, naming the skin and where the default is set."""
    lib = _library_without(tmp_path, "aurora")
    with pytest.raises(ValueError, match=r"the default skin 'aurora' \(appearance\.DEFAULT\) is no skin file"):
        appearance.Appearance(str(tmp_path / "appearance.json"), lib)
    appearance.Appearance(str(tmp_path / "appearance.json"), _library_without(tmp_path / "b", "matrix"))   # fine


def test_the_file_lives_beside_the_gateways_other_state():
    cfg = Config(endpoint_bind="", vllm_boxes=(), listen_host="127.0.0.1", listen_port=0,
                 cluster_state_path="/data/cluster.json")
    assert appearance.path_for(cfg) == "/data/appearance.json"


def test_stamp_fills_the_three_slots(store):
    page = (STATIC / "index.html").read_bytes()
    out = store.stamp(page).decode()
    meta = re.search(r'<meta name="skins" content="([^"]*)">', out).group(1)
    assert [s["key"] for s in json.loads(html.unescape(meta))] == ["light", "dark", "aurora", "matrix", "vibe"]
    look = json.loads(html.unescape(re.search(r'<meta name="appearance" content="([^"]*)">', out).group(1)))
    assert look == {"revision": 0, "doc": {"skin": "aurora"}, "default": {"skin": "aurora"}}
    assert ':root[data-skin-key="aurora"]' in re.search(r'<style id="skins-css">(.*?)</style>', out, re.S).group(1)


# ── every page ──────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("page", PAGES)
def test_every_page_applies_the_skin_before_it_paints_and_carries_the_switch(page):
    text = (STATIC / page).read_text()
    head = text[:text.index("</head>")]
    assert '<html lang="en">' in text
    for slot in ('<meta name="skins" content="">', '<meta name="appearance" content="">', '<style id="skins-css"></style>',
                 '<script src="/skin.js"></script>', 'href="/skins.css"', 'href="/customize.css"'):
        assert slot in head, (page, slot)
    assert head.index('href="/gateway.css"') < head.index('href="/skins.css"') < head.index('"/skin.js"')
    assert head.index('<style id="skins-css">') < head.index('"/skin.js"')
    body = text[text.index("</head>"):]
    for part in ('id="customize-slot"', 'id="cz-bar"', 'id="skin-notice"', 'id="cz-flash"', '"/customize.js"'):
        assert part in body, (page, part)
    for gone in ("styles.js", "style-slot", "style-notice", "data-style"):
        assert gone not in text, (page, gone)
    for script in ("gateway.js", "benchmarks.js"):
        if f'"/{script}"' in body:
            assert '"/palette.js"' in body and body.index('"/palette.js"') < body.index(f'"/{script}"'), page


# ── served ──────────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def gateway(tmp_path):
    b = FakeBackend()
    cfg = Config(endpoint_bind="", vllm_boxes=(VllmBox("box-a-gpu", "box-a", b.url),), listen_host="127.0.0.1",
                 listen_port=0, cluster_state_path=str(tmp_path / "cluster.json"))
    p = Proxy(cfg, Hub(cfg))
    p.start()
    yield p
    p.stop()
    b.close()


def ask(p, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", p.port, timeout=10)
    hdrs = dict(headers or {})
    payload = None
    if body is not None:
        payload = json.dumps(body).encode()
        hdrs.setdefault("Content-Type", "application/json")
    c.request(method, path, body=payload, headers=hdrs)
    r = c.getresponse()
    data = r.read()
    ctype = r.getheader("Content-Type") or ""
    return r.status, (json.loads(data) if "json" in ctype else data), ctype


MEMBER = {"X-Vllm-Role": "member", "X-Vllm-Models": "m"}


@pytest.mark.parametrize("path", ["/", "/index.html", "/benchmarks", "/sessions", "/legacy"])
def test_every_page_is_served_with_the_appearance_stamped(gateway, path):
    status, body, _ = ask(gateway, "GET", path)
    page = body.decode()
    assert status == 200
    assert "&quot;doc&quot;:{&quot;skin&quot;:&quot;aurora&quot;}" in page
    assert '<style id="skins-css">:root[data-skin="light"]' in page


def test_get_post_and_the_next_page_shows_the_saved_skin(gateway, tmp_path):
    status, view, _ = ask(gateway, "GET", "/lb/appearance")
    assert status == 200 and view["revision"] == 0 and view["doc"] == {"skin": "aurora"}
    assert [s["key"] for s in view["skins"]] == ["light", "dark", "aurora", "matrix", "vibe"] and view["css"]
    status, saved, _ = ask(gateway, "POST", "/lb/appearance", {"base": 0, "doc": {"skin": "matrix"}})
    assert status == 200 and saved == {"revision": 1, "doc": {"skin": "matrix"}}
    assert (tmp_path / "appearance.json").is_file()
    _, page, _ = ask(gateway, "GET", "/")
    assert "&quot;revision&quot;:1,&quot;doc&quot;:{&quot;skin&quot;:&quot;matrix&quot;}" in page.decode()
    status, again, _ = ask(gateway, "POST", "/lb/appearance", {"base": 0, "doc": {"skin": "light"}})
    assert status == 409 and again["revision"] == 1 and again["doc"] == {"skin": "matrix"}
    assert again["error"]["type"] == "appearance_conflict"


@pytest.mark.parametrize("body, status", [
    ({"base": 0, "doc": {"skin": "neon"}}, 422),
    ({"base": 0}, 422),
    ({"base": 0, "doc": {"skin": "dark"}, "extra": 1}, 422),
])
def test_a_refused_save_says_why(gateway, body, status):
    got, answer, _ = ask(gateway, "POST", "/lb/appearance", body)
    assert got == status and answer["error"]["type"] == "appearance_refused"


def test_a_save_not_sent_as_json_is_refused(gateway):
    got, answer, _ = ask(gateway, "POST", "/lb/appearance", {"base": 0, "doc": {"skin": "dark"}},
                         {"Content-Type": "text/plain"})
    assert got == 415


def test_a_member_sees_the_look_and_may_not_change_it(gateway):
    status, page, _ = ask(gateway, "GET", "/", headers=MEMBER)
    assert status == 200 and '<style id="skins-css">:root' in page.decode()
    # the page is a member's from its first paint: no switch drawn while access.js asks who they are
    assert '<html lang="en" data-role="member">' in page.decode()
    assert '<html lang="en">' in ask(gateway, "GET", "/")[1].decode(), "an admin's page carries no role"
    assert ask(gateway, "GET", "/lb/appearance", headers=MEMBER)[0] == 403
    status, answer, _ = ask(gateway, "POST", "/lb/appearance", {"base": 0, "doc": {"skin": "dark"}}, MEMBER)
    assert status == 403 and answer["error"]["type"] == "admin_only"
    url = skins.view(skins.library(), skins.find(skins.library(), "aurora"))["backgrounds"][0]["url"]
    status, png, ctype = ask(gateway, "GET", url, headers=MEMBER)
    assert status == 200 and ctype == "image/png" and png[:4] == b"\x89PNG"


@pytest.mark.parametrize("path", ["/", "/legacy", "/lb/appearance"])
def test_a_broken_appearance_file_is_a_500_naming_the_file_and_why_never_the_default(gateway, tmp_path, path):
    """A corrupt lb/state/appearance.json is a FAILURE on every page and on GET /lb/appearance — 500 — but one that
    says which file and what is wrong with it (not the generic "internal"), and never a page in the default skin."""
    (tmp_path / "appearance.json").write_text("{not json")
    status, answer, ctype = ask(gateway, "GET", path)
    assert status == 500 and "json" in ctype, (status, ctype)
    assert answer["error"]["type"] == "appearance_unreadable"
    assert str(tmp_path / "appearance.json") in answer["error"]["message"]
    assert "not JSON" in answer["error"]["message"]


def _cache(p, path, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", p.port, timeout=10)
    c.request("GET", path, headers=headers or {})
    r = c.getresponse()
    r.read()
    return r.status, r.getheader("Cache-Control")


def test_a_content_stamped_wallpaper_or_font_is_cached_for_good_anything_else_revalidated(gateway):
    """A wallpaper's URL carries ?v=<sha256[:12] of its bytes> (skins.background_url) and the build stamps every font
    and script the same way (lb/Dockerfile): such a URL names ONE content forever, so it is served `immutable` for a
    year — the ~135 KB of wallpaper and fonts are fetched once, not on every page. The same path without its stamp,
    or with a stamp that is not this content's (an older build's), and every page, are `no-cache`: revalidated."""
    lib = skins.library()
    url = skins.view(lib, skins.find(lib, "aurora"))["backgrounds"][0]["url"]
    assert re.search(r"\?v=[0-9a-f]{12}$", url)
    year = "public, max-age=31536000, immutable"
    assert _cache(gateway, url) == (200, year)
    assert _cache(gateway, url, MEMBER) == (200, year), "a member's page needs it too"
    assert _cache(gateway, url.split("?")[0]) == (200, "no-cache")
    assert _cache(gateway, url.split("?")[0] + "?v=000000000000") == (200, "no-cache")
    font = STATIC / "fonts" / "Inter-400.woff2"
    assert _cache(gateway, f"/fonts/Inter-400.woff2?v={sha12(font)}") == (200, year)
    assert _cache(gateway, "/fonts/Inter-400.woff2") == (200, "no-cache")
    assert _cache(gateway, f"/skin.js?v={sha12(STATIC / 'skin.js')}") == (200, year)
    assert _cache(gateway, "/?v=" + sha12(STATIC / "index.html"))[1] == "no-cache", "a page is never cached for good"


@pytest.mark.parametrize("path", ["/skins/aurora/backgrounds/9.png", "/skins/aurora/skin.yml",
                                  "/skins/../vllm_lb/skins.py", "/skins/aurora/backgrounds/..%2fskin.yml"])
def test_only_a_listed_wallpaper_is_served(gateway, path):
    assert ask(gateway, "GET", path)[0] == 404


def test_the_retired_scripts_and_sheets_are_gone(gateway):
    for path in ("/styles.js", "/styles/index.json", "/styles/clean.css"):
        assert ask(gateway, "GET", path)[0] == 404, path
    for path in ("/skin.js", "/customize.js", "/skins.css", "/customize.css", "/fonts/Inter-400.woff2"):
        assert ask(gateway, "GET", path)[0] == 200, path


# ── the fleet's old panel block ─────────────────────────────────────────────────────────────────────

def test_the_fleets_panel_block_is_refused_naming_the_appearance():
    with pytest.raises(ValueError) as e:
        parse_fleet("panel:\n  style: vibe\n" + PAIR, "fleet.yml")
    msg = str(e.value)
    assert "panel is retired (2026-12-05)" in msg and "Customize switch" in msg and "appearance.json" in msg


def test_no_shipped_fleet_example_names_a_panel_block():
    for p in sorted(LB.glob("fleet*.example.yml")):
        assert not re.search(r"^panel:", p.read_text(), re.M), p.name


# ── stamped: the Dockerfile's own steps, run on a copy ──────────────────────────────────────────────

def stamp_steps() -> list[str]:
    """The Dockerfile's static-stamping RUN commands, as shell, in build order: the fonts in skins.css, then the pages."""
    text = (LB / "Dockerfile").read_text().replace("\\\n", " ")
    runs = [m.group(1) for m in re.finditer(r"^RUN (cd /app/vllm_lb/static.*)$", text, re.M)]
    assert len(runs) == 2, "the fonts step, then the pages' step"
    return runs


def sha12(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def test_the_build_stamps_every_font_then_the_skin_files_in_every_page(tmp_path):
    app = tmp_path / "app" / "vllm_lb"
    shutil.copytree(STATIC, app / "static")
    built = app / "static"
    for cmd in stamp_steps():
        r = subprocess.run(["sh", "-c", cmd.replace("/app/vllm_lb", str(app))], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    css = (built / "skins.css").read_text()
    for font in sorted((STATIC / "fonts").glob("*.woff2")):            # each font, in skins.css (hashed before it)
        assert f'url("fonts/{font.name}?v={sha12(font)}")' in css, font.name
    for page in PAGES:
        text = (built / page).read_text()
        for f in ("skin.js", "skins.css", "customize.js", "customize.css"):
            assert f'"/{f}?v={sha12(built / f)}"' in text, (page, f)


def test_a_font_skins_css_names_unstamped_fails_the_build(tmp_path):
    app = tmp_path / "app" / "vllm_lb"
    shutil.copytree(STATIC, app / "static")
    with open(app / "static" / "skins.css", "a") as fh:
        fh.write('@font-face { font-family: "Gone"; src: url("fonts/Gone.woff2") format("woff2"); }\n')
    r = subprocess.run(["sh", "-c", stamp_steps()[0].replace("/app/vllm_lb", str(app))], capture_output=True, text=True)
    assert r.returncode != 0
