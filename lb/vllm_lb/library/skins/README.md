# Skins

Every look of the gateway panel is a file here (docs/guides/panel-skins.md): `<key>.yml`, or a folder `<key>/` holding
`skin.yml` and, optionally, `backgrounds/` (its wallpapers) and a `README.md`. `vllm_lb/skins.py` reads them at boot;
a file that does not load stops the boot naming the file and the value. A new skin is a new file.

```yaml
label: Ocean          # the name on the skin's card, 1-40 characters
base: dark            # light | dark: the skin starts from that base skin's colours and style
style:                # optional, any of (a base sets all four):
  font: inter         #   system · inter · mono · serif
  radius: round       #   none · sharp · soft · round
  text: medium        #   small (13px) · medium (14px) · large (15px)
  glass: true         #   frosted header and translucent cards, or flat
tokens:               # required: any of skins.TOKENS over the base's — `tokens: {}` for none
  "--bg": "#0b2a3a"
  "--accent": "#36d1c4"
```

- `light.yml` and `dark.yml` are the two bases: each sets every token and every style key. Aurora (`aurora/`) is what a
  gateway shows until someone chooses (vllm_lb/appearance.py `DEFAULT`).
- Values: `#rgb`, `#rrggbb`, `#rrggbbaa`, `rgb(r, g, b)` or `rgba(r, g, b, a)`. The hues the panel also tints with
  (`--ok`, `--warn`, `--bad`, `--accent`, `--working`, `--ink-dim`, `--ink-faint`, every `--vivid-*`) take hex only:
  their `-rgb` triple is derived.
- The key (file or folder name): `a-z`, `0-9`, `-`, starting with a letter; never `auto`.
- `backgrounds/`: png, jpg or webp (names `a-z 0-9 . _ -`, ≤ 8 MiB, ≤ 32 per skin, no links), sorted by name; the first
  is the skin's wallpaper. Served at `/skins/<key>/backgrounds/<file>`.
- Body text must keep 4.5:1 (`--ink`, `--ink-dim`, `--ink-faint` on `--panel`, `--panel-2`, `--bg`; a white label on
  `--button-fill`): `lb/tests/test_skins.py` refuses a skin that does not.
