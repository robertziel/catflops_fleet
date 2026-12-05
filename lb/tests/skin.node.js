/* THE SKIN (vllm_lb/static/skin.js) under node: the skins list and Appearance it accepts, what a doc shows (its skin on
 * <html>, the base, the wallpaper), Aurora as the default the server stamps, auto following the system, a preview that
 * is never committed, a show that only moves forward, the retired per-browser choice forgotten — and the loud cases:
 * a page without its meta, a malformed list, a saved skin no file has (the dark base shown WITH the error on <html>
 * and in the console, never another skin), a preview of a skin the page does not list (thrown).
 *
 *   docker run --rm -v "$PWD":/repo:ro -w /repo/lb node:22-slim node tests/skin.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const STATIC = path.join(__dirname, '..', 'vllm_lb', 'static');
const src = fs.readFileSync(path.join(STATIC, 'skin.js'), 'utf8');
const throws = (fn, re) => { let e = null; try { fn(); } catch (x) { e = x; } assert.ok(e, `expected a throw ${re}`); assert.ok(re.test(e.message), `${e.message} !~ ${re}`); };
let checks = 0;

// No document: the module's own boot does nothing under node.
const { SK, SkinPage } = new Function('document', 'window', `${src}\n;return { SK, SkinPage };`)(undefined, undefined);

// ── the skins the page carries: the shipped library, as vllm_lb/skins.py `meta` writes it ─────────────────────────
const swatch = { '--bg': '#000000', '--panel': '#111111', '--ink': '#ffffff', '--ink-dim': '#dddddd', '--accent': '#3ddbb0', '--line': '#222222' };
const style = { font: 'system', radius: 'soft', text: 'medium', glass: true };
const SKINS = [
  { key: 'light', label: 'Light', base: 'light', style, swatch, backgrounds: [] },
  { key: 'dark', label: 'Dark', base: 'dark', style, swatch, backgrounds: [] },
  { key: 'aurora', label: 'Aurora', base: 'dark', style, swatch,
    backgrounds: [{ file: '1-aurora.png', url: '/skins/aurora/backgrounds/1-aurora.png?v=abc' }] },
  { key: 'matrix', label: 'Terminal green', base: 'dark', style, swatch, backgrounds: [] },
  { key: 'vibe', label: 'Vibe coded', base: 'dark', style, swatch, backgrounds: [] },
];
const LOOK = (skin, revision = 0) => ({ revision, doc: { skin }, default: { skin: 'aurora' } });

// a small fake <html>, window and document
function fakeRoot() {
  const attrs = {}, props = {};
  return {
    attrs, props,
    setAttribute(k, v) { attrs[k] = String(v); }, getAttribute(k) { return k in attrs ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; },
    style: { colorScheme: '', setProperty(k, v) { props[k] = v; }, removeProperty(k) { delete props[k]; } },
  };
}
function fakePage({ dark = false } = {}) {
  const root = fakeRoot();
  const events = [], errors = [];
  let mqListener = null;
  const mq = { matches: dark, addEventListener(t, fn) { mqListener = fn; } };
  const doc = { documentElement: root, dispatchEvent(ev) { events.push(ev); } };
  const win = {
    matchMedia: () => mq,
    console: { error: (m) => errors.push(m) },
    CustomEvent: class { constructor(type, init) { this.type = type; this.detail = init.detail; } },
  };
  return { root, doc, win, events, errors, mq, flip(v) { mq.matches = v; if (mqListener) mqListener(); } };
}

// ── 1. the checks: a malformed list or Appearance is thrown, never "no skins" ───────────────────────────────────────
assert.strictEqual(SK.check(SKINS), SKINS); checks++;
throws(() => SK.check({}), /skins must be a list/); checks++;
throws(() => SK.check([{ key: 'x', label: 'X', base: 'sepia', swatch, backgrounds: [] }]), /bad skin/); checks++;
throws(() => SK.check([...SKINS, { key: 'auto', label: 'A', base: 'dark', swatch, backgrounds: [] }]), /no skin may be called auto/); checks++;
throws(() => SK.check(SKINS.filter((s) => s.key !== 'light')), /lists no light skin/); checks++;
throws(() => SK.check([{ key: 'x', label: 'X', base: 'dark', swatch }]), /has no backgrounds list/); checks++;
throws(() => SK.checkLook({ revision: '1', doc: { skin: 'dark' }, default: { skin: 'aurora' } }), /bad appearance/); checks++;
throws(() => SK.checkLook({ revision: 1, doc: { skin: 'dark' } }), /bad appearance/); checks++;

// ── 2. the switch's order: light, dark, auto, then the others as listed ──────────────────────────────────────────
assert.deepStrictEqual(SK.choices(SKINS), ['light', 'dark', 'auto', 'aurora', 'matrix', 'vibe']); checks++;
assert.strictEqual(SK.label(SKINS, 'auto'), 'Auto'); checks++;
assert.strictEqual(SK.label(SKINS, 'vibe'), 'Vibe coded'); checks++;
throws(() => SK.label(SKINS, 'neon'), /no skin neon/); checks++;

// ── 3. the meta tags: a page without them, or with them empty (served unstamped), is broken ─────────────────────────
const metaDoc = (content) => ({ querySelector: (q) => (content === undefined ? null : { getAttribute: () => content }) });
throws(() => SK.meta(metaDoc(undefined), 'skins'), /has no <meta name="skins">/); checks++;
throws(() => SK.meta(metaDoc(''), 'appearance'), /<meta name="appearance"> is empty/); checks++;
assert.deepStrictEqual(SK.meta(metaDoc('{"a":1}'), 'appearance'), { a: 1 }); checks++;

// ── 4. aurora, as the server stamps it for a gateway where nobody chose: on <html> with its first wallpaper ──────────
{
  const p = fakePage();
  const page = new SkinPage(p.doc, p.win, SKINS, LOOK('aurora'));
  const d = page.revert();
  assert.strictEqual(p.root.attrs['data-skin'], 'dark');
  assert.strictEqual(p.root.attrs['data-skin-key'], 'aurora');
  assert.strictEqual(p.root.attrs['data-skin-choice'], 'aurora');
  assert.strictEqual(p.root.style.colorScheme, 'dark');
  assert.strictEqual(p.root.props['--wallpaper'], 'url("/skins/aurora/backgrounds/1-aurora.png?v=abc")');
  assert.strictEqual(p.root.attrs['data-wallpaper'], '1-aurora.png');
  assert.ok(!('data-appearance-error' in p.root.attrs));
  assert.deepStrictEqual(d.errors, []);
  assert.strictEqual(p.events.at(-1).type, 'fleet:skin');
  assert.strictEqual(p.events.at(-1).detail.skin, 'aurora');
  assert.strictEqual(page.get(), 'aurora');
  checks += 11;
  // a skin without wallpapers takes the wallpaper away again
  page.preview({ skin: 'light' });
  assert.strictEqual(p.root.attrs['data-skin'], 'light');
  assert.strictEqual(p.root.style.colorScheme, 'light');
  assert.ok(!('--wallpaper' in p.root.props) && !('data-wallpaper' in p.root.attrs));
  checks += 3;
}

// ── 5. auto: the system's light or dark base, followed when the system changes ─────────────────────────────────────
{
  const p = fakePage({ dark: false });
  const page = new SkinPage(p.doc, p.win, SKINS, LOOK('auto'));
  page.revert();
  assert.strictEqual(p.root.attrs['data-skin-key'], 'light');
  assert.strictEqual(p.root.attrs['data-skin-choice'], 'auto');
  p.flip(true);
  assert.strictEqual(p.root.attrs['data-skin-key'], 'dark');
  assert.strictEqual(p.events.length, 2, 'the system flip re-applied and told palette.js');
  checks += 4;
  // not auto: a system flip changes nothing
  const q = fakePage({ dark: false });
  new SkinPage(q.doc, q.win, SKINS, LOOK('matrix')).revert();
  q.flip(true);
  assert.strictEqual(q.root.attrs['data-skin-key'], 'matrix');
  assert.strictEqual(q.events.length, 1);
  checks += 2;
}

// ── 6. a saved skin no file has: the dark base shown, the error on <html> and in the console — never another skin ──
{
  const p = fakePage();
  const page = new SkinPage(p.doc, p.win, SKINS, LOOK('ocean', 4));
  const d = page.revert();
  assert.strictEqual(p.root.attrs['data-skin-key'], 'dark');
  assert.strictEqual(p.root.attrs['data-skin-choice'], 'ocean');
  assert.match(p.root.attrs['data-appearance-error'], /saved skin "ocean" is no skin file any more/);
  assert.match(p.errors[0], /appearance \(revision 4\): saved skin "ocean"/);
  assert.deepStrictEqual(d.problems, [{ kind: 'skin', skin: 'ocean' }]);
  assert.deepStrictEqual(page.problems(), [{ kind: 'skin', skin: 'ocean' }]);
  assert.deepStrictEqual(p.events.at(-1).detail.errors.length, 1);
  checks += 7;
  // choosing again clears it
  page.show(5, { skin: 'vibe' });
  assert.ok(!('data-appearance-error' in p.root.attrs));
  assert.deepStrictEqual(page.problems(), []);
  checks += 2;
}

// ── 7. preview is never committed; revert goes back; show only moves forward ──────────────────────────────────────
{
  const p = fakePage();
  const page = new SkinPage(p.doc, p.win, SKINS, LOOK('aurora', 2));
  page.revert();
  page.preview({ skin: 'matrix' });
  assert.strictEqual(p.root.attrs['data-skin-key'], 'matrix');
  assert.deepStrictEqual(page.appearance(), { revision: 2, doc: { skin: 'aurora' }, default: { skin: 'aurora' } });
  page.revert();
  assert.strictEqual(p.root.attrs['data-skin-key'], 'aurora');
  throws(() => page.preview({ skin: 'neon' }), /no skin neon to preview/);
  assert.strictEqual(p.root.attrs['data-skin-key'], 'aurora', 'a refused preview changes nothing');
  checks += 5;
  page.show(3, { skin: 'light' });
  assert.strictEqual(page.get(), 'light');
  assert.strictEqual(page.show(1, { skin: 'dark' }), null, 'an older revision is ignored');
  assert.strictEqual(page.get(), 'light');
  throws(() => page.show('4', { skin: 'dark' }), /show\(revision, doc\)/);
  checks += 4;
}

// ── 8. the boot: in <head>, the retired per-browser choice is forgotten and the stamped Appearance applied ──────────
{
  const p = fakePage();
  const removed = [];
  const metas = { skins: JSON.stringify(SKINS), appearance: JSON.stringify(LOOK('vibe', 9)) };
  p.doc.querySelector = (q) => { const m = /name="(\w+)"/.exec(q); return m ? { getAttribute: () => metas[m[1]] } : null; };
  p.win.localStorage = { removeItem: (k) => removed.push(k) };
  new Function('document', 'window', src)(p.doc, p.win);
  assert.deepStrictEqual(removed, ['lb.style']);
  assert.strictEqual(p.root.attrs['data-skin-key'], 'vibe');
  assert.strictEqual(p.win.fleetSkin.appearance().revision, 9);
  checks += 3;
  // a browser that keeps nothing (a throwing localStorage) still gets its skin
  const q = fakePage();
  q.doc.querySelector = p.doc.querySelector;
  Object.defineProperty(q.win, 'localStorage', { get() { throw new Error('denied'); } });
  new Function('document', 'window', src)(q.doc, q.win);
  assert.strictEqual(q.root.attrs['data-skin-key'], 'vibe');
  checks++;
}

console.log(`ok — ${checks} skin checks`);
