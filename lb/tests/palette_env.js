/* THE STYLE TOKENS UNDER NODE: what a browser's getComputedStyle(:root) would answer, read from the real sheets.
 *
 * gateway.js and benchmarks.js compute colours through palette.js, which reads the active skin's tokens from the
 * page. A node harness has no page, so this file builds the cascade a page wearing a skin has — gateway.css's `:root`
 * block, the skin's base and its own tokens (vllm_lb/library/skins/), skins.css's light block for a light base —
 * resolving var() the way a browser does for a custom property ("Vibe coded" unless a skin is named). The harnesses read the SHIPPED tokens: a test never carries its own copy of a
 * colour.
 *
 *   const { withPalette } = require('./palette_env');
 *   const src = withPalette(fs.readFileSync(.../gateway.js, 'utf8'));   // palette.js, then the script
 */
'use strict';
const fs = require('fs');
const path = require('path');

const STATIC = path.join(__dirname, '..', 'vllm_lb', 'static');
const PALETTE_SRC = fs.readFileSync(path.join(STATIC, 'palette.js'), 'utf8');
const stripComments = (css) => css.replace(/\/\*[\s\S]*?\*\//g, '');

/** The top-level rules of a sheet: [{prelude, body}] — a body may hold nested rules (CSS nesting, @media). */
function topRules(css) {
  const text = stripComments(css);
  const out = [];
  let depth = 0, start = 0, open = -1;
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '{') { if (depth === 0) open = i; depth++; }
    else if (text[i] === '}') {
      depth--;
      if (depth === 0) { out.push({ prelude: text.slice(start, open).trim(), body: text.slice(open + 1, i) }); start = i + 1; }
    } else if (text[i] === ';' && depth === 0) start = i + 1;   // a top-level statement (@import …)
  }
  return out;
}

/** A rule body's own declarations — depth 0 only, nested rules skipped — as [name, value]. */
function ownDeclarations(body) {
  const out = [];
  let depth = 0, cur = '';
  for (const ch of body) {
    if (ch === '{') { depth++; cur = ''; continue; }
    if (ch === '}') { depth--; cur = ''; continue; }
    if (depth) continue;
    if (ch === ';') { out.push(cur); cur = ''; } else cur += ch;
  }
  out.push(cur);
  return out.map((d) => { const i = d.indexOf(':'); return i < 0 ? null : [d.slice(0, i).trim(), d.slice(i + 1).trim()]; })
    .filter((p) => p && p[0]);
}

/** Every custom property declared, at its top level, by the rules whose selector is exactly `selector`. */
function declarations(css, selector) {
  const out = {};
  for (const r of topRules(css)) {
    if (r.prelude !== selector) continue;
    for (const [name, value] of ownDeclarations(r.body)) if (name.startsWith('--')) out[name] = value;
  }
  return out;
}

const SKINS = path.join(STATIC, '..', 'library', 'skins');

/** A skin file's base and tokens (vllm_lb/skins.py's format, read as the shipped files write it: `base: <b>` and one
 *  `"--token": "<colour>"` per line), every hex colour with its -rgb triple beside it, as skins.py's CSS writes it. */
function skinFile(key) {
  const flat = path.join(SKINS, `${key}.yml`);
  const file = fs.existsSync(flat) ? flat : path.join(SKINS, key, 'skin.yml');
  const text = fs.readFileSync(file, 'utf8');
  const base = (/^base:\s*(\w+)/m.exec(text) || [])[1];
  if (!base) throw new Error(`${file}: no base`);
  const tokens = {};
  for (const m of text.matchAll(/^\s+"(--[\w-]+)":\s*"([^"]+)"/gm)) {
    tokens[m[1]] = m[2];
    const hex = /^#([0-9a-f]{3}|[0-9a-f]{6}|[0-9a-f]{8})$/i.exec(m[2]);
    if (hex) {
      const h = hex[1].length === 3 ? hex[1].split('').map((c) => c + c).join('') : hex[1];
      tokens[`${m[1]}-rgb`] = [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)).join(', ');
    }
  }
  return { base, tokens };
}

/** Every shipped skin's key (the library's files and folders). */
function skinKeys() {
  return fs.readdirSync(SKINS).filter((n) => n !== 'README.md').map((n) => n.replace(/\.yml$/, ''));
}

/** What a page wearing skin `key` computes on :root: gateway.css's token block, the skin's base, skins.css's block for a
 *  light base, then the skin's own tokens — the cascade skin.js sets up (data-skin=<base>, data-skin-key=<key>). */
function tokensOf(key = 'vibe') {
  const t = declarations(fs.readFileSync(path.join(STATIC, 'gateway.css'), 'utf8'), ':root');
  const skin = skinFile(key);
  Object.assign(t, skinFile(skin.base).tokens);
  if (skin.base === 'light') {
    Object.assign(t, declarations(fs.readFileSync(path.join(STATIC, 'skins.css'), 'utf8'), ':root[data-skin="light"]'));
  }
  Object.assign(t, skin.tokens);
  return t;
}

/** var(--x) substituted, as a browser computes a custom property; an undefined reference is the empty string. */
function resolve(tokens, value, depth = 0) {
  if (depth > 20) throw new Error(`var() cycle at ${value}`);
  return value.replace(/var\((--[\w-]+)\)/g, (_, n) => (n in tokens ? resolve(tokens, tokens[n], depth + 1) : ''));
}

function computedStyleOf(skin) {
  const tokens = tokensOf(skin);
  return () => ({ getPropertyValue: (n) => (n in tokens ? resolve(tokens, tokens[n]) : '') });
}

/** palette.js wrapped to read skin `skin`'s tokens, prepended to `src`: `palette` is in scope for the script. */
function withPalette(src, skin = 'vibe') {
  const key = `__palette_cs_${String(skin).replace(/\W/g, '_')}`;
  globalThis[key] = computedStyleOf(skin);
  return `const palette = (function (getComputedStyle, document) {\n${PALETTE_SRC}\n;return palette;\n})(`
    + `globalThis.${key}, { documentElement: {}, addEventListener() {} });\n${src}`;
}

module.exports = { STATIC, PALETTE_SRC, topRules, ownDeclarations, declarations, skinFile, skinKeys, tokensOf, computedStyleOf,
  withPalette };
