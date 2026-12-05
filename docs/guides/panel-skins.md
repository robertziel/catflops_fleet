# Panel skins

The gateway panel (`/`, `/legacy`, `/benchmarks`, `/sessions`) wears one **skin**: a set of colours and four style
words. Layout, data and behaviour are the same in every skin.

## The skins

| key | label | base | look | font · radius · glass |
|---|---|---|---|---|
| `aurora` | Aurora | dark | **the default**: deep blue ground, teal accent, frosted surfaces over a soft aurora wallpaper | Inter · round · frosted |
| `dark` | Dark | dark | a base: neutral graphite, orange accent | system · soft · frosted |
| `light` | Light | light | a base: warm paper ground, white cards, dark accents | system · soft · frosted |
| `matrix` | Terminal green | dark | near-black ground, phosphor-green ink and accents | system · soft · frosted |
| `vibe` | Vibe coded | dark | close to the panel's original look: cool dark ground, blue accent, flat (parked, the cores and the third load balancer now take the skin's hues) | system · soft · flat |

Plus **Auto**: the light or dark base, as the system is set (followed when it changes).

The skins replaced the five styles of 2026-10-30 (`static/styles/*.css`, the "Style · …" menu): Vibe coded is kept,
close to as it was, as the `vibe` skin; Clean is superseded by Light, Glass by Aurora (frosted surfaces), Terminal by Terminal green (green
phosphor); Mono was a typeface, which becomes a later section of the Customize switch (a font over any skin).

## Who picks

**The gateway's Appearance** — one choice every browser and device shares (`vllm_lb/appearance.py`):

- the **Customize** switch in every page's header (four tiles and a track). On, a bar opens under the header: a
  carousel of skin cards, each drawn small from its own colours, corners and wallpaper. A card picked is shown at once;
  **Done** (or the switch off again) saves one revision, **Cancel** or Esc puts the old skin back, **Reset** picks the
  default (Aurora). Keyboard: Tab lands on the picked card, ← → Home End pick the one beside it.
- saved as a revision in `lb/state/appearance.json` (`{"revisions": [{id, doc: {skin}, author, at}, …]}`, the newest
  shown, the earlier ones kept as history). No file = nobody chose = **Aurora**.
- `GET /lb/appearance` — the current revision, the skins and their CSS; `POST /lb/appearance {base, doc}` — a new
  revision on top of `base` (the revision the page loaded). Someone saved since → 409 with the newest; a skin no file
  has → 422. Both routes are an admin's: a member is refused (`roles.member_may`) and shown no switch, but sees the
  skin the admin chose — every page carries it.
- **Before first paint**: the gateway writes the skins (`<meta name="skins">`), the Appearance
  (`<meta name="appearance">`) and the skins' CSS (`<style id="skins-css">`) into every page it serves; `skin.js`
  (render-blocking in `<head>`) puts `data-skin=<base>`, `data-skin-key=<key>` and the wallpaper on `<html>`.
- It is runtime state, not deployment configuration: the fleet file's old `panel: {style: …}` block is refused at boot
  naming this (`fleet.RETIRED_FLEET_KEYS`) — delete it. The old per-browser choice (`localStorage["lb.style"]`) is
  forgotten at the first page.
- A saved skin whose file was removed since: the page shows the dark base, says so in a notice under the header (with
  "Choose a skin"), on `<html data-appearance-error>` and in the console — never another skin chosen silently.

## Adding a skin

A skin is a file: `lb/vllm_lb/library/skins/<key>.yml`, or a folder `<key>/` with `skin.yml` and optionally
`backgrounds/` (png, jpg or webp; the first by name is its wallpaper) and a `README.md`. See
`lb/vllm_lb/library/skins/README.md` for the format; `vllm_lb/skins.py` checks it at boot and **refuses the boot**
naming the file and the value on anything it cannot mean (an unknown token, a colour that is not one, an unknown style
word, a stray file).

- **Tokens** — the colours a skin may set (`skins.TOKENS`): grounds (`--bg`, `--panel`, `--panel-2`, `--surface-3`),
  rules (`--line`, `--line-strong`, `--track`, `--row-rule`), inks (`--ink`, `--ink-dim`, `--ink-faint`), hovers
  (`--row-hover`), materials (`--mat-bar`, `--mat-card`, `--mat-fill`, `--mat-fill-2`, `--mat-thumb`), eight
  `--vivid-*` hues (engine tags, load balancers' wires, parked, a step in progress, the mark), `--button-fill`, the
  meanings (`--ok`, `--warn`, `--bad`, `--accent`), `--working` (a server starting on the Fleet board) and `--scrim`.
  gateway.css derives the rest of its palette from these.
- **Style** — `font` (system · inter · mono · serif), `radius` (none · sharp · soft · round), `text` (small 13 px ·
  medium 14 px · large 15 px), `glass` (true: the header frosted, cards translucent).
- **Bases** — `light.yml` and `dark.yml` set every token and every style word; another skin sets some over its base's.
  A light base also gets `skins.css`'s light block (figure scales, the mark, shadows that read on white).

## What gates it

| test | what it pins |
|---|---|
| `lb/tests/test_skins.py` | the library, every refusal, the CSS, body text ≥ 4.5:1 in every skin, every token used, wallpapers served only from the list, no source name in the shipped tree |
| `lb/tests/test_appearance.py` | the default (Aurora), save / 409 / 422, a broken file is an error, every page stamped (a member's too), member refused the routes, the fleet's `panel:` refused, the build stamps |
| `lb/tests/skin.node.js` | skin.js: apply, auto, a missing skin shown as the dark base with the error, preview / revert / show, the old choice forgotten |
| `lb/tests/customize.node.js` | the switch's state machine: pick, reset, cancel, one revision on Done, 409, refusals said |
| `lb/tests/palette.node.js` | every skin's scales, its text and tags at AA; a dark skin's scales are the panel's original colours |
| `lb/tests/test_style_tokens.py` | no colour, font size, family or radius literal outside a token block, in every sheet |
