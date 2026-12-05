"""THE PANEL'S SKINS — every look the gateway's pages can wear, one file each (operator, 2026-12-05: "copy customisation
button and system, though for now change only skin … make aurora default").

WHY A LIBRARY. A look is data, not code: a new skin is a new file under vllm_lb/library/skins/, read at boot the way the
other libraries are (the hardware types, the engines) — strictly (yamlfile), every value checked, and a file that does
not load STOPS the boot naming the file and the value (AGENTS.md: no fallbacks — never "the skins that did load").
The skins replaced the five hand-written style sheets (static/styles/, retired 2026-12-05): those were whole CSS files
a reviewer had to read rule by rule; a skin is thirty-odd colours and four style words, checked here.

A SKIN = `<key>.yml`, or a folder `<key>/` holding `skin.yml` and, optionally, `backgrounds/` (its wallpapers) and a
`README.md`; nothing else may sit in the folder. The key is the file or folder name: a-z, 0-9, -, starting with a
letter, never `auto` (the page's own choice: the system's light or dark base).

    label: Ocean          # 1-40 characters: the name on the skin's card
    base: dark            # light | dark — the skin starts from that base skin's tokens and style
    style:                # optional (a base sets all four): font · radius · text · glass, each a closed set (STYLE)
      font: inter
    tokens:               # required ({} for none): any of TOKENS over the base's
      "--bg": "#0b2a3a"

  THE BASES      light.yml and dark.yml set EVERY token and every style key; another skin sets some over its base's.
                 skin.js puts the base on <html data-skin>, so every rule written for a base (skins.css's light block:
                 the figure scales, the mark, the shadows a light ground needs) applies to all of that base's skins,
                 and the skin's own key on data-skin-key beside it.
  THE TOKENS     a closed vocabulary (TOKENS) — the colours a skin author thinks in (grounds, inks, rules, frosted
                 materials, eight vivid hues, the four meanings). gateway.css derives everything else it draws with
                 from these (a tag's hue from a vivid, a parked diode from --vivid-blue, a step in progress from
                 --working), so a skin never has to know the panel's hundred internal names. Values: #rgb, #rrggbb,
                 #rrggbbaa, rgb(r, g, b) or rgba(r, g, b, a) — plain numbers only, because the CSS is written into a
                 <style> in every page's <head> and nothing a file says may close it. A token in RGB_PAIRS takes hex
                 only: its `-rgb` triple (for rgba() tints) is derived from it here.
  THE STYLE      not colours: the typeface (`--sans`), the radius scale (RADIUS_NAMES), the body text size
                 (`--body-size`) and whether surfaces are frosted (`--mat-blur`, and data-skin-glass for the rules a
                 blur needs) — each a NAME from a closed set, never free CSS.
  WALLPAPERS     `backgrounds/`: png, jpg or webp (names BACKGROUND, ≤ 8 MiB, ≤ 32 per skin, no links), sorted by name;
                 the first is the skin's wallpaper, shown behind the frosted surfaces. Served at
                 /skins/<key>/backgrounds/<file> (`background`): only a listed file of a loaded skin.

Which skin a page shows is the gateway's Appearance (appearance.py), not this module's: this module only says what the
skins ARE — the CSS for all of them (`css`), the list the page's switch offers (`meta`), a wallpaper's file.
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from vllm_lb import yamlfile

DIR = Path(__file__).resolve().parent / "library" / "skins"

#: The colours a skin may set, in the order the CSS writes them. Each has a use in the panel (gateway.css's token block
#: derives the rest of its palette from these; tests/test_skins.py proves every one is read somewhere).
TOKENS = (
    "--bg", "--panel", "--panel-2", "--surface-3", "--line", "--line-strong", "--ink", "--ink-dim", "--ink-faint",
    "--track", "--row-rule", "--row-hover",
    "--mat-bar", "--mat-card", "--mat-fill", "--mat-fill-2", "--mat-thumb",
    "--vivid-blue", "--vivid-green", "--vivid-orange", "--vivid-red", "--vivid-yellow", "--vivid-purple",
    "--vivid-teal", "--vivid-pink",
    "--button-fill", "--ok", "--warn", "--bad", "--accent", "--working", "--scrim",
)
#: Tokens whose "r, g, b" triple the panel also reads (rgba(var(--ok-rgb), .15) tints; palette.js's neutral): hex only,
#: the `-rgb` written beside the colour.
RGB_PAIRS = frozenset({
    "--ok", "--warn", "--bad", "--accent", "--working", "--ink-dim", "--ink-faint",
    "--vivid-blue", "--vivid-green", "--vivid-orange", "--vivid-red", "--vivid-yellow", "--vivid-purple",
    "--vivid-teal", "--vivid-pink",
})
#: The typefaces. Inter, Fragment Mono and JetBrains Mono are vendored (static/fonts/, SIL OFL 1.1): the panel loads
#: nothing from a CDN.
FONTS = {
    "system": '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif',
    "inter": '"Inter", system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif',
    "mono": '"Fragment Mono", "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace',
    "serif": 'ui-serif, "Iowan Old Style", Georgia, "Times New Roman", serif',
}
#: The radius scale gateway.css draws with, largest first (a card … a chip); `soft` is the panel's look before skins.
RADIUS_NAMES = ("--radius-card", "--radius-menu", "--radius-band", "--radius-box", "--radius-ctl", "--radius-ctl-sm",
                "--radius-badge", "--radius-chip")
RADII = {
    "none": (0, 0, 0, 0, 0, 0, 0, 0),
    "sharp": (4, 4, 3, 3, 3, 2, 2, 2),
    "soft": (14, 12, 10, 8, 7, 6, 5, 4),
    "round": (20, 16, 14, 12, 10, 9, 8, 6),
}
TEXTS = {"small": "13px", "medium": "14px", "large": "15px"}
GLASS = {True: "blur(20px) saturate(180%)", False: "none"}
STYLE = {"font": tuple(FONTS), "radius": tuple(RADII), "text": tuple(TEXTS), "glass": tuple(GLASS)}
BASES = ("light", "dark")
#: The page's own choice (the system's light or dark base): no skin's key.
AUTO = "auto"
KEY = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
HEX = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
RGBA = re.compile(r"^rgba?\(\d{1,3}, \d{1,3}, \d{1,3}(?:, (?:0|1|0?\.\d{1,3}))?\)$")
LABEL_MAX = 40
BACKGROUND = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}\.(?:png|jpe?g|webp)$")
BACKGROUND_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
BACKGROUND_MAX_BYTES = 8 * 1024 * 1024
BACKGROUNDS_MAX = 32
#: What a skin folder may hold besides its skin.yml.
FOLDER_EXTRAS = ("backgrounds", "README.md")
#: The colours a skin's card in the switch is drawn from (customize.js `preview`).
SWATCH = ("--bg", "--panel", "--ink", "--ink-dim", "--accent", "--line")


class Invalid(ValueError):
    """A skin file the gateway refuses — its message names the file and what is wrong."""


def rgb(hex_colour: str) -> str:
    """"#a8380a" / "#a83" / "#a8380aff" → "168, 56, 10"."""
    h = hex_colour[1:]
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return ", ".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4))


def _check_tokens(where: str, raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise Invalid(f"{where}: tokens must be a mapping of colour tokens ({{}} for none)")
    unknown = [k for k in raw if k not in TOKENS]
    if unknown:
        raise Invalid(f"{where}: unknown token {unknown[0]!r} (known: {', '.join(TOKENS)})")
    for name, v in raw.items():
        if not isinstance(v, str) or not (HEX.match(v) or RGBA.match(v)):
            raise Invalid(f"{where}: {name}: {v!r} is not a colour (#rgb, #rrggbb, #rrggbbaa, rgb(r, g, b), "
                          f"rgba(r, g, b, a))")
        if name in RGB_PAIRS and not HEX.match(v):
            raise Invalid(f"{where}: {name} must be a hex colour (its {name}-rgb triple is derived from it), got {v!r}")
    return {k: raw[k] for k in TOKENS if k in raw}


def _check_style(where: str, raw: Any) -> dict:
    if not isinstance(raw, dict):
        raise Invalid(f"{where}: style must be a mapping {{{', '.join(STYLE)}}}")
    unknown = [k for k in raw if k not in STYLE]
    if unknown:
        raise Invalid(f"{where}: style {unknown[0]!r} unknown (known: {', '.join(STYLE)})")
    for k, v in raw.items():
        # True == 1 in python: a glass of 1 or a radius of True must not slip through `in`
        if not any(v is c or (type(v) is type(c) and v == c) for c in STYLE[k]):
            raise Invalid(f"{where}: style {k} {v!r} is not one of {', '.join(str(c).lower() for c in STYLE[k])}")
    return {k: raw[k] for k in STYLE if k in raw}


def _backgrounds(where: str, folder: Path) -> tuple[dict, ...]:
    """The wallpapers of a folder skin, sorted by name: [{file, path, version}] — each checked."""
    d = folder / "backgrounds"
    if not d.exists():
        return ()
    if d.is_symlink() or not d.is_dir():
        raise Invalid(f"{where}: backgrounds must be a folder")
    out = []
    for p in sorted(d.iterdir(), key=lambda q: q.name):
        if p.is_symlink() or not p.is_file():
            raise Invalid(f"{where}: backgrounds/{p.name} is not a plain file (no links, no folders)")
        if not BACKGROUND.match(p.name):
            raise Invalid(f"{where}: backgrounds/{p.name}: a wallpaper is named a-z 0-9 . _ - and is png, jpg or webp")
        size = p.stat().st_size
        if size > BACKGROUND_MAX_BYTES:
            raise Invalid(f"{where}: backgrounds/{p.name} is {size} bytes (at most {BACKGROUND_MAX_BYTES})")
        out.append({"file": p.name, "path": p, "version": hashlib.sha256(p.read_bytes()).hexdigest()[:12]})
    if len(out) > BACKGROUNDS_MAX:
        raise Invalid(f"{where}: {len(out)} wallpapers (at most {BACKGROUNDS_MAX})")
    return tuple(out)


def _read_one(key: str, path: Path, folder: Path | None) -> dict:
    where = str(path.relative_to(path.parents[2 if folder else 1]))
    if not KEY.match(key) or key == AUTO:
        raise Invalid(f"{where}: {key!r} is no skin key (a-z, 0-9, -, starting with a letter; never {AUTO})")
    try:
        raw = yamlfile.read(path)
    except ValueError as exc:
        raise Invalid(f"{where}: {exc}") from None
    if not isinstance(raw, dict):
        raise Invalid(f"{where}: a skin is a mapping {{label, base, style?, tokens}}")
    unknown = [k for k in raw if k not in ("label", "base", "style", "tokens")]
    if unknown:
        raise Invalid(f"{where}: unknown key {unknown[0]!r} (a skin has label, base, style, tokens)")
    label = raw.get("label")
    if not isinstance(label, str) or not label.strip() or len(label) > LABEL_MAX or "\n" in label:
        raise Invalid(f"{where}: label must be 1-{LABEL_MAX} characters on one line, got {label!r}")
    if raw.get("base") not in BASES:
        raise Invalid(f"{where}: base must be one of {', '.join(BASES)}, got {raw.get('base')!r}")
    if "tokens" not in raw:
        raise Invalid(f"{where}: no tokens (write `tokens: {{}}` for none)")
    if key in BASES and raw["base"] != key:
        raise Invalid(f"{where}: the {key} base must have base {key}")
    tokens = _check_tokens(where, raw["tokens"])
    style = _check_style(where, raw.get("style", {}))
    if key in BASES:
        missing = [t for t in TOKENS if t not in tokens] + [s for s in STYLE if s not in style]
        if missing:
            raise Invalid(f"{where}: a base sets every token and style key — missing {', '.join(missing)}")
    if folder is not None:
        extra = [p.name for p in folder.iterdir() if p.name != "skin.yml" and p.name not in FOLDER_EXTRAS]
        if extra:
            raise Invalid(f"{where}: a skin folder holds skin.yml, backgrounds/ and README.md only — not {sorted(extra)[0]}")
    return {"key": key, "label": label, "base": raw["base"], "style": style, "tokens": tokens,
            "backgrounds": _backgrounds(where, folder) if folder is not None else ()}


def load(root: Path = DIR) -> tuple[dict, ...]:
    """Every skin of `root`, the bases first (light, dark), then the others by key — or Invalid naming the first file
    that does not load. A key present both as a file and as a folder is refused (which one is meant?)."""
    if not root.is_dir():
        raise Invalid(f"{root}: no skins folder")
    found: dict[str, dict] = {}
    for p in sorted(root.iterdir(), key=lambda q: q.name):
        if p.name == "README.md":
            continue
        if p.is_symlink():
            raise Invalid(f"skins/{p.name}: a link — a skin is a file or a folder of its own")
        if p.is_dir():
            key, skin = p.name, _read_one(p.name, p / "skin.yml", p)
        elif p.suffix == ".yml":
            key, skin = p.stem, _read_one(p.stem, p, None)
        else:
            raise Invalid(f"skins/{p.name}: not a skin (<key>.yml or a folder <key>/ with skin.yml)")
        if key in found:
            raise Invalid(f"skins/{p.name}: skin {key!r} is both a file and a folder")
        found[key] = skin
    missing = [b for b in BASES if b not in found]
    if missing:
        raise Invalid(f"{root}: no {missing[0]} base skin ({missing[0]}.yml)")
    return tuple(found[b] for b in BASES) + tuple(found[k] for k in sorted(found) if k not in BASES)


@functools.lru_cache(maxsize=1)
def library() -> tuple[dict, ...]:
    """The shipped skins, read once (the library ships in the image: a new file is a new build)."""
    return load(DIR)


def keys(skins: tuple[dict, ...]) -> tuple[str, ...]:
    return tuple(s["key"] for s in skins)


def find(skins: tuple[dict, ...], key: str) -> dict | None:
    return next((s for s in skins if s["key"] == key), None)


def resolved(skins: tuple[dict, ...], s: dict, group: str, name: str):
    """A skin's value of a token or style key: its own, else its base's."""
    if name in s[group]:
        return s[group][name]
    return find(skins, s["base"])[group][name]


def style_decls(style: dict) -> list[str]:
    out: list[str] = []
    for k, v in style.items():
        if k == "font":
            out.append(f"--sans: {FONTS[v]};")
        elif k == "radius":
            out += [f"{n}: {px}px;" for n, px in zip(RADIUS_NAMES, RADII[v])]
        elif k == "text":
            out.append(f"--body-size: {TEXTS[v]};")
        elif k == "glass":
            out.append(f"--mat-blur: {GLASS[v]};")
    return out


def css(skins: tuple[dict, ...]) -> str:
    """The <style id="skins-css"> every page carries: a base's rule on :root[data-skin="<base>"] (on for every skin of
    that base), then each other skin's on :root[data-skin-key="<key>"] — same specificity, later wins, so a skin's
    values go over its base's. Every name and value passed KEY / TOKENS / HEX / RGBA / STYLE: nothing here can close the
    rule or the <style>."""
    rules = []
    for s in skins:
        decls = []
        for name, v in s["tokens"].items():
            decls.append(f"{name}: {v};")
            if name in RGB_PAIRS:
                decls.append(f"{name}-rgb: {rgb(v)};")
        decls += style_decls(s["style"])
        attr = "data-skin" if s["key"] in BASES else "data-skin-key"
        rules.append(f':root[{attr}="{s["key"]}"] {{ {" ".join(decls)} }}')
    return "\n".join(rules)


def background_url(s: dict, bg: dict) -> str:
    return f"/skins/{s['key']}/backgrounds/{bg['file']}?v={bg['version']}"


def view(skins: tuple[dict, ...], s: dict) -> dict:
    """One skin as the page sees it: {key, label, base, style (resolved), swatch, backgrounds: [{file, url}]}."""
    return {"key": s["key"], "label": s["label"], "base": s["base"],
            "style": {k: resolved(skins, s, "style", k) for k in STYLE},
            "swatch": {t: resolved(skins, s, "tokens", t) for t in SWATCH},
            "backgrounds": [{"file": b["file"], "url": background_url(s, b)} for b in s["backgrounds"]]}


def meta(skins: tuple[dict, ...]) -> str:
    """<meta name="skins"> — what skin.js and the switch read: [view] (the page escapes it)."""
    return json.dumps([view(skins, s) for s in skins], separators=(",", ":"))


def background(skins: tuple[dict, ...], url_path: str) -> tuple[Path, str] | None:
    """The file `/skins/<key>/backgrounds/<file>` names — only a listed wallpaper of a loaded skin — and its type, or
    None. No part of the request becomes a path: the answer is the path loaded at boot."""
    m = re.fullmatch(r"/skins/([a-z][a-z0-9-]{0,31})/backgrounds/([a-z0-9][a-z0-9._-]{0,63})", url_path)
    if not m:
        return None
    s = find(skins, m.group(1))
    bg = next((b for b in s["backgrounds"] if b["file"] == m.group(2)), None) if s else None
    if bg is None:
        return None
    return bg["path"], BACKGROUND_TYPES[bg["path"].suffix]
