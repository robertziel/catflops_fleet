"""THE SKINS (vllm_lb/skins.py, vllm_lb/library/skins/; operator, 2026-12-05: "copy skins … make aurora default").

What is pinned here, and why:

  THE LIBRARY    the shipped skins are exactly light, dark (the bases), aurora (a folder skin with its wallpapers),
                 matrix and vibe (the panel's original look, kept when the skins replaced the styles); every base sets
                 every token and every style key.
  REFUSED        a skin file that cannot mean one look stops the boot naming the file and the value: an unknown token,
                 a colour that is not one, a hex-only token written as rgba, an unknown style value, a bad key or base,
                 a stray file in a skin folder, a wallpaper with a bad name, a missing base — never "the skins that
                 loaded".
  THE CSS        a base's rule on data-skin, every other skin's on data-skin-key after the bases (later wins), each
                 hex token of RGB_PAIRS with its -rgb triple, the style as --sans / the radius scale / --body-size /
                 --mat-blur; nothing a file says can close the <style>.
  READABLE       body text keeps WCAG AA (≥ 4.5:1) in every skin: --ink, --ink-dim and --ink-faint on --panel, --panel-2
                 and --bg (each resolved through the base), and the button label on --button-fill.
  USED           every token of the vocabulary is read by some stylesheet of the panel (a token nobody reads is a
                 colour a skin author sets for nothing).
  WALLPAPERS     served only as a listed file of a loaded skin, with its type; nothing of the request becomes a path.
  THE NAMES      no look's source — a site, a company, a product, a film — is named anywhere in the shipped static tree
                 or the skins library (moved here from the retired styles' test).
"""
from __future__ import annotations

import pathlib
import re

import pytest

from vllm_lb import skins

LB = pathlib.Path(__file__).resolve().parent.parent
STATIC = LB / "vllm_lb" / "static"
LIB = LB / "vllm_lb" / "library" / "skins"


def write(root: pathlib.Path, name: str, text: str) -> pathlib.Path:
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def base_text(base: str, **over) -> str:
    """A complete base skin — every token and style key — copied from the shipped one, with `over` replacing lines."""
    text = (LIB / f"{base}.yml").read_text()
    for k, v in over.items():
        text = re.sub(rf'(?m)^  "{k}": .*$', f'  "{k}": {v}', text)
    return text


@pytest.fixture
def lib(tmp_path):
    root = tmp_path / "skins"
    write(root, "light.yml", base_text("light"))
    write(root, "dark.yml", base_text("dark"))
    return root


# ── the library ─────────────────────────────────────────────────────────────────────────────────────

def test_the_shipped_skins_are_the_bases_then_the_others_by_key():
    assert skins.keys(skins.library()) == ("light", "dark", "aurora", "matrix", "vibe")


def test_every_base_sets_every_token_and_every_style_key():
    for b in skins.BASES:
        s = skins.find(skins.library(), b)
        assert set(s["tokens"]) == set(skins.TOKENS), b
        assert set(s["style"]) == set(skins.STYLE), b


def test_aurora_is_a_folder_skin_whose_first_wallpaper_is_shown_first():
    s = skins.find(skins.library(), "aurora")
    assert [b["file"] for b in s["backgrounds"]] == ["1-aurora.png"]   # one: the page shows the first; a second waits for a wallpaper section
    view = skins.view(skins.library(), s)
    assert view["backgrounds"][0]["url"].startswith("/skins/aurora/backgrounds/1-aurora.png?v=")
    assert view["style"] == {"font": "inter", "radius": "round", "text": "medium", "glass": True}


def test_a_skin_inherits_what_it_does_not_set_from_its_base():
    lib = skins.library()
    matrix = skins.find(lib, "matrix")
    assert "--scrim" not in matrix["tokens"]
    assert skins.resolved(lib, matrix, "tokens", "--scrim") == skins.find(lib, "dark")["tokens"]["--scrim"]
    assert skins.view(lib, matrix)["style"] == skins.view(lib, skins.find(lib, "dark"))["style"]


def test_a_loaded_library_is_its_bases_and_a_new_file_is_a_new_skin(lib):
    write(lib, "ocean.yml", 'label: Ocean\nbase: dark\ntokens:\n  "--bg": "#0b2a3a"\n')
    assert skins.keys(skins.load(lib)) == ("light", "dark", "ocean")


# ── refused, loudly ─────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, says", [
    ('label: X\nbase: dark\ntokens:\n  "--sparkle": "#000000"\n', "unknown token '--sparkle'"),
    ('label: X\nbase: dark\ntokens:\n  "--bg": "red"\n', "'red' is not a colour"),
    ('label: X\nbase: dark\ntokens:\n  "--bg": "#00000g"\n', "is not a colour"),
    ('label: X\nbase: dark\ntokens:\n  "--bg": "rgb(0,0,0)"\n', "is not a colour"),
    ('label: X\nbase: dark\ntokens:\n  "--bg": "#000; } body { x: y"\n', "is not a colour"),
    ('label: X\nbase: dark\ntokens:\n  "--ok": "rgba(1, 2, 3, 0.5)"\n', "--ok must be a hex colour"),
    ('label: X\nbase: dark\nstyle: {font: comic}\ntokens: {}\n', "style font 'comic' is not one of"),
    ('label: X\nbase: dark\nstyle: {glass: 1}\ntokens: {}\n', "style glass 1 is not one of"),
    ('label: X\nbase: dark\nstyle: {blur: true}\ntokens: {}\n', "style 'blur' unknown"),
    ('label: X\nbase: sepia\ntokens: {}\n', "base must be one of light, dark"),
    ('label: X\nbase: dark\n', "no tokens"),
    ('label: ""\nbase: dark\ntokens: {}\n', "label must be 1-40 characters"),
    (f'label: {"x" * 41}\nbase: dark\ntokens: {{}}\n', "label must be 1-40 characters"),
    ('label: X\nbase: dark\ntokens: {}\ncss: "body{}"\n', "unknown key 'css'"),
    ('label: X\nlabel: Y\nbase: dark\ntokens: {}\n', "written twice"),
])
def test_a_skin_that_cannot_mean_one_look_is_refused_naming_it(lib, text, says):
    write(lib, "x.yml", text)
    with pytest.raises(skins.Invalid) as e:
        skins.load(lib)
    assert "skins/x.yml" in str(e.value) and says in str(e.value), str(e.value)


def test_a_base_that_misses_a_token_is_refused(lib):
    write(lib, "dark.yml", re.sub(r'(?m)^  "--scrim".*\n', "", base_text("dark")))
    with pytest.raises(skins.Invalid, match="a base sets every token and style key — missing --scrim"):
        skins.load(lib)


def test_no_base_no_library(tmp_path):
    write(tmp_path / "skins", "dark.yml", base_text("dark"))
    with pytest.raises(skins.Invalid, match="no light base skin"):
        skins.load(tmp_path / "skins")


@pytest.mark.parametrize("name", ["Auto.yml", "auto.yml", "9lives.yml", "has_underscore.yml"])
def test_a_key_that_is_no_skin_key_is_refused(lib, name):
    write(lib, name, 'label: X\nbase: dark\ntokens: {}\n')
    with pytest.raises(skins.Invalid, match="is no skin key"):
        skins.load(lib)


def test_a_skin_folder_holds_only_its_skin_its_wallpapers_and_a_readme(lib):
    write(lib, "ocean/skin.yml", 'label: Ocean\nbase: dark\ntokens: {}\n')
    write(lib, "ocean/README.md", "notes")
    write(lib, "ocean/backgrounds/1-sea.png", "png")
    assert skins.find(skins.load(lib), "ocean")["backgrounds"][0]["file"] == "1-sea.png"
    write(lib, "ocean/extra.css", "body{}")
    with pytest.raises(skins.Invalid, match="holds skin.yml, backgrounds/ and README.md only — not extra.css"):
        skins.load(lib)


@pytest.mark.parametrize("name", ["Sea.png", "sea.gif", "-sea.png", "sea png.png"])
def test_a_wallpaper_with_a_bad_name_is_refused(lib, name):
    write(lib, "ocean/skin.yml", 'label: Ocean\nbase: dark\ntokens: {}\n')
    write(lib, f"ocean/backgrounds/{name}", "x")
    with pytest.raises(skins.Invalid, match="a wallpaper is named"):
        skins.load(lib)


def test_a_wallpaper_link_is_refused(lib, tmp_path):
    write(lib, "ocean/skin.yml", 'label: Ocean\nbase: dark\ntokens: {}\n')
    (lib / "ocean" / "backgrounds").mkdir()
    (lib / "ocean" / "backgrounds" / "sea.png").symlink_to(tmp_path / "elsewhere.png")
    with pytest.raises(skins.Invalid, match="not a plain file"):
        skins.load(lib)


def test_a_key_both_file_and_folder_is_refused(lib):
    write(lib, "ocean.yml", 'label: Ocean\nbase: dark\ntokens: {}\n')
    write(lib, "ocean/skin.yml", 'label: Ocean\nbase: dark\ntokens: {}\n')
    with pytest.raises(skins.Invalid, match="both a file and a folder"):
        skins.load(lib)


# ── the CSS ─────────────────────────────────────────────────────────────────────────────────────────

def test_the_css_writes_the_bases_first_on_data_skin_and_the_others_on_data_skin_key():
    css = skins.css(skins.library())
    lines = css.splitlines()
    assert [ln.split(" {")[0] for ln in lines] == [
        ':root[data-skin="light"]', ':root[data-skin="dark"]', ':root[data-skin-key="aurora"]',
        ':root[data-skin-key="matrix"]', ':root[data-skin-key="vibe"]']
    aurora = lines[2]
    assert "--accent: #3ddbb0; --accent-rgb: 61, 219, 176;" in aurora
    assert '--sans: "Inter"' in aurora and "--radius-card: 20px;" in aurora and "--mat-blur: blur(20px)" in aurora
    assert "--body-size" not in aurora                      # aurora leaves its text size to its base
    assert "--body-size: 14px;" in lines[1]
    assert "</" not in css and "<" not in css


def test_rgb_is_the_hex_colours_triple():
    assert skins.rgb("#a8380a") == "168, 56, 10"
    assert skins.rgb("#a83") == "170, 136, 51"
    assert skins.rgb("#a8380aff") == "168, 56, 10"


# ── readable in every skin ──────────────────────────────────────────────────────────────────────────

def _channels(colour: str) -> tuple[float, float, float, float]:
    if colour.startswith("#"):
        h = colour[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        a = int(h[6:8], 16) / 255 if len(h) == 8 else 1.0
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a
    nums = [float(x) for x in re.findall(r"[\d.]+", colour)]
    return nums[0], nums[1], nums[2], nums[3] if len(nums) == 4 else 1.0


def _luminance(rgb) -> float:
    def lin(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = rgb[:3]
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast(fg: str, bg: str) -> float:
    a, b = _luminance(_channels(fg)), _luminance(_channels(bg))
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def contrast_table() -> dict[str, dict[str, float]]:
    lib = skins.library()
    out = {}
    for s in lib:
        t = lambda name: skins.resolved(lib, s, "tokens", name)   # noqa: E731 — a two-line lookup
        row = {}
        for ink in ("--ink", "--ink-dim", "--ink-faint"):
            for ground in ("--panel", "--panel-2", "--bg"):
                row[f"{ink} on {ground}"] = contrast(t(ink), t(ground))
        row["label on --button-fill"] = contrast("#ffffff", t("--button-fill"))
        out[s["key"]] = row
    return out


@pytest.mark.parametrize("key", ["light", "dark", "aurora", "matrix", "vibe"])
def test_body_text_keeps_aa_in_every_skin(key):
    low = {k: round(v, 2) for k, v in contrast_table()[key].items() if v < 4.5}
    assert not low, f"{key}: below 4.5:1 — {low}"


# ── used ────────────────────────────────────────────────────────────────────────────────────────────

def test_every_token_of_the_vocabulary_is_read_by_the_panel():
    sheets = "".join(p.read_text() for p in STATIC.glob("*.css"))
    unread = [t for t in skins.TOKENS if f"var({t})" not in sheets and f"var({t}-rgb)" not in sheets]
    assert not unread, f"tokens a skin sets that no stylesheet reads: {unread}"


# ── wallpapers ──────────────────────────────────────────────────────────────────────────────────────

def test_only_a_listed_wallpaper_of_a_loaded_skin_is_served():
    lib = skins.library()
    path, ctype = skins.background(lib, "/skins/aurora/backgrounds/1-aurora.png")
    assert ctype == "image/png" and path.read_bytes()[:4] == b"\x89PNG"
    for bad in ("/skins/aurora/backgrounds/../skin.yml", "/skins/aurora/skin.yml", "/skins/aurora/backgrounds/x.png",
                "/skins/ocean/backgrounds/1-aurora.png", "/skins/aurora/backgrounds/%2e%2e", "/skins/"):
        assert skins.background(lib, bad) is None, bad


# ── the names ───────────────────────────────────────────────────────────────────────────────────────

# A look is named for what it looks like, never for where it came from (operator): no site, company, product, film or
# typeface name. Each word is assembled, so this file does not carry it either. A font stack's `-apple-system` keyword
# is CSS, not a name: the vendor's word is banned only standing alone.
BANNED_NAMES = [
    re.compile("open" + r"[\s_-]?" + "wear" + "ables", re.I),
    re.compile(r"(?<![-\w])" + "app" + r"le(?![-\w])", re.I),
    re.compile(r"\b" + "mac" + r"\s?os\b", re.I),
    re.compile(r"\bi" + "OS" + r"\b"),
    re.compile(r"\bSF[\s-]?" + "Pro" + r"\b", re.I),
    # the green-phosphor skin's film: its title used as a look ("… style", "… rain"), its makers, its people and places.
    # The bare noun stays: the panel has a core matrix, a benchmark matrix and a skin of that one word.
    re.compile("mat" + r"rix[\s_-]?(style|green|rain|theme|look|terminal|code|effect)\b", re.I),
    re.compile(r"\b(" + "|".join(["wach" + "owski", "mor" + "pheus", "zi" + "on", "nebuchad" + "nezzar",
                                   "white " + "rabbit", "(red|blue) " + "pill"]) + r")\b", re.I),
]


def test_no_source_name_anywhere_in_the_shipped_tree():
    for root in (STATIC, LIB):
        for p in root.rglob("*"):
            for banned in BANNED_NAMES:
                assert not banned.search(p.name), p
                if p.is_file() and p.suffix in {".css", ".js", ".json", ".html", ".txt", ".md", ".yml"}:
                    hit = banned.search(p.read_text(errors="replace"))
                    assert not hit, f"{p.relative_to(root)}: {hit.group(0)!r}"


def test_the_banned_names_catch_what_they_must_and_spare_the_font_keyword():
    stack = '--sans: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui;'
    assert not any(b.search(stack) for b in BANNED_NAMES)
    for word in ("App" + "le", "mac" + "OS", "Mac " + "OS", "i" + "OS", "SF " + "Pro", "SF" + "-Pro",
                 "Mat" + "rix-style", "mat" + "rix rain", "Mor" + "pheus", "red " + "pill", "Wach" + "owski"):
        assert any(b.search(f"a style like {word} apps") for b in BANNED_NAMES), word
    assert not any(b.search("ratios bios scenarios") for b in BANNED_NAMES)
    for fine in ("the core matrix", "renderPerfMatrix", "the matrix holds the pair", "a hold-to-start pill", "region",
                 "label: Matrix"):
        assert not any(b.search(fine) for b in BANNED_NAMES), fine


def test_the_green_skin_keeps_its_key_and_names_no_film():
    """Operator review, 2026-12-05: the phosphor-green skin's label is generic ("Terminal green"), not a film's name;
    its key stays `matrix` so a saved Appearance naming it still shows it."""
    lib = skins.library()
    green = skins.find(lib, "matrix")
    assert green is not None and green["label"] == "Terminal green"
    assert not any(s["label"].lower() == "matrix" for s in lib)


def test_notice_names_the_fonts_where_they_are_and_every_wallpaper():
    """NOTICE is the provenance of everything shipped that is not code: the fonts' folder as it is now (static/fonts,
    not the retired styles' folder) and every skin wallpaper by its path — a new background file needs its line."""
    notice = (LB.parent / "NOTICE").read_text(encoding="utf-8")
    assert "lb/vllm_lb/static/fonts/" in notice and "styles/fonts" not in notice
    for old in ('"Clean"', '"Glass"', '"Mono"', '"Terminal"'):
        assert old not in notice, f"NOTICE still names the retired style {old}"
    for f in sorted((LB / "vllm_lb" / "static" / "fonts").glob("*-OFL.txt")):
        assert f.name in notice, f.name
    for s in skins.library():
        for b in s["backgrounds"]:
            folder = "lb/" + b["path"].parent.relative_to(LB).as_posix() + "/"
            assert folder in notice and b["file"] in notice, f"{s['key']}: wallpaper {folder}{b['file']} has no NOTICE line"


@pytest.mark.parametrize("key", ["light", "dark", "aurora", "matrix", "vibe"])
def test_healthy_and_clickable_are_two_colours_in_every_skin(key):
    """--ok says a thing is healthy; --accent says a thing can be clicked. One colour for both makes a status read as a
    control (review, 2026-12-05: Aurora had both #3ddbb0)."""
    lib = skins.library()
    s = skins.find(lib, key)
    ok, accent = (skins.resolved(lib, s, "tokens", t).lower() for t in ("--ok", "--accent"))
    assert ok != accent, f"{key}: --ok and --accent are both {ok}"
