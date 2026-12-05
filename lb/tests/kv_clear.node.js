/* CLEAR KV — the hold button under Start / Stop and its scope boxes (gateway.js `kvClearOf`, `clearKv`), under node.
 *
 *   * drawn only where the LB says the server's cache can be dropped (`kv_retention.refused` is "") and it serves;
 *   * a SCOPE is picked first: all · least used 25 % / 50 % · unused 15 / 30 / 60 min — the LB's menu
 *     (`kv_retention.scopes`), each refused scope a disabled box, the reasons in the line under the boxes;
 *   * held, not clicked; while a clear runs it cannot be held; the body is {"scope": <the picked scope>};
 *   * the line under it is figures: what was dropped, how many tokens, when — or the refusal in the LB's words.
 *
 *   docker run --rm -v "$PWD":/repo:ro -w /repo/lb node:22-slim node tests/kv_clear.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const src = require('./palette_env').withPalette(fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.js'), 'utf8'));
const el = () => ({ addEventListener() {}, removeAttribute() {}, setAttribute() {}, append() {},
  classList: { toggle() {}, add() {}, remove() {} }, style: {}, hidden: false, innerHTML: '',
  textContent: '', value: '', dataset: {}, querySelectorAll: () => [], querySelector: () => null,
  focus() {}, observe() {}, closest: () => null, getBoundingClientRect: () => ({}) });
const document = { getElementById: el, createElementNS: el, createElement: el, addEventListener() {},
  querySelectorAll: () => [], querySelector: () => null, body: { style: {}, classList: { toggle() {} } },
  documentElement: { style: {}, classList: { toggle() {} } } };
const window = { addEventListener() {}, innerWidth: 1280, innerHeight: 800, matchMedia: () => ({
  matches: false, addEventListener() {} }), localStorage: { getItem: () => null, setItem() {} } };
const asked = [];
let answer = { status: 200, body: { cleared: {} } };
const fetch = (url, opt) => { asked.push([url, opt]);
  return opt && opt.method === 'POST' ? Promise.resolve({ ok: answer.status === 200, status: answer.status, json: async () => answer.body }) : new Promise(() => {}); };
const api = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout',
  'getComputedStyle', 'ResizeObserver', 'localStorage', 'navigator',
  `${src}\n;return { kvClearOf, clearKv, kvScopeOptions, kvClearSay: () => kvClearSay, SEG_IDS };`)(
  document, window, fetch, { search: '', href: '' }, () => 0, () => 0, () => ({}), undefined, window.localStorage, { userAgent: 'node' });

const FLEET4 = 'SGLang build fleet.4 drops its cache only whole, never by last use: builds fleet.5 do (kv-evict-lru)';
const menu = (why) => [
  { key: 'all', scope: 'all', label: 'all', refused: '' },
  { key: 'share:0.25', scope: { share: 0.25 }, label: 'least used 25 %', refused: why },
  { key: 'share:0.5', scope: { share: 0.5 }, label: 'least used 50 %', refused: why },
  { key: 'idle:15', scope: { idle_min: 15 }, label: 'unused 15 min', refused: why },
  { key: 'idle:30', scope: { idle_min: 30 }, label: 'unused 30 min', refused: why },
  { key: 'idle:60', scope: { idle_min: 60 }, label: 'unused 60 min', refused: why }];
const c = (over, live = true) => ({ name: 'pair', kv_retention: { refused: '', last: null, clearing: false, idle_clear_hours: null, scopes: menu(''), ...over }, live });
const of = (over, live, pick = 'all') => api.kvClearOf(c(over, live), c(over, live).live, 10000, undefined, pick);

assert.deepStrictEqual(of({}), { shown: true, disabled: false, label: 'Clear KV', say: '', scope: 'all', why: '' });

// THE SCOPES: the LB's menu as boxes — value, then its qualifier; a refused one disabled, its reason the hover.
assert.deepStrictEqual(api.kvScopeOptions(c({}).kv_retention).map((o) => [o.value, o.text, o.disabled]), [
  ['all', 'all', false], ['share:0.25', '25 % · least used', false], ['share:0.5', '50 % · least used', false],
  ['idle:15', '15 min · unused', false], ['idle:30', '30 min · unused', false], ['idle:60', '60 min · unused', false]]);
assert.ok(api.SEG_IDS.includes('kv-clear-scope'), 'the scopes are boxes, as every preset row');
const refusedMenu = { scopes: menu(FLEET4) };
const opts = api.kvScopeOptions({ ...c({}).kv_retention, ...refusedMenu });
assert.deepStrictEqual(opts.map((o) => o.disabled), [false, true, true, true, true, true]);
assert.strictEqual(opts[1].title, FLEET4, 'a refused box says why on hover');
// The reasons under the boxes, once per reason: a phone has no hover.
assert.strictEqual(of(refusedMenu).why, `25 % · 50 % · 15 min · 30 min · 60 min: ${FLEET4}`);
assert.strictEqual(of({}).why, '');
// A pick: the button says what it drops, and the body names it. A pick the LB refuses is NEVER swapped for `all` (no
// fallbacks): Clear KV is disabled, says why, and has no scope to send.
assert.deepStrictEqual([of({}, true, 'share:0.25').label, of({}, true, 'share:0.25').scope], ['Clear KV · least used 25 %', { share: 0.25 }]);
assert.deepStrictEqual([of({}, true, 'idle:30').label, of({}, true, 'idle:30').scope], ['Clear KV · unused 30 min', { idle_min: 30 }]);
const refusedPick = of(refusedMenu, true, 'idle:30');
assert.deepStrictEqual([refusedPick.disabled, refusedPick.scope, refusedPick.say], [true, null, FLEET4]);
// No scopes published, or a pick the LB does not offer: nothing to send either.
const unknown = of({ scopes: [] }, true, 'all');
assert.deepStrictEqual([unknown.disabled, unknown.scope], [true, null]);
assert.ok(/no scope/.test(unknown.say), unknown.say);
// The last clear by last use: what each tier lost.
assert.strictEqual(of({ last: { at: 9940, by: 'x', scope: 'unused 30 min', evicted: { device_tokens: 40960, host_tokens: 40960, disk_files: 12, disk_bytes: 9e6 } } }).say,
  'unused 30 min · GPU 41.0k tok · RAM 41.0k tok · disk 12 files · 1 min ago');
assert.strictEqual(of({ refused: 'vLLM …' }).shown, false, 'an engine that takes no clear draws no button');
assert.strictEqual(of({}, false).shown, false, 'nothing serves: nothing to drop');
assert.strictEqual(api.kvClearOf({ name: 'pair' }, true, 1).shown, false, 'an LB that publishes no retention');
assert.deepStrictEqual([of({ clearing: true }).disabled, of({ clearing: true }).label], [true, 'Clearing KV…']);
assert.strictEqual(of({ last: { at: 9940, by: 'x', dropped: ['memory', 'disk'], cached_tokens: 1251177 } }).say,
  'memory + disk · 1.25M tokens · 1 min ago');
assert.strictEqual(of({ last: { at: 9990, by: 'x', dropped: ['memory'], cached_tokens: null } }).say, 'memory · 10 s ago');
assert.strictEqual(of({ idle_clear_hours: 6 }).say, 'drops what went unused 6 h', 'the clock is by last use');

(async () => {
  await api.clearKv('pair', 'all');
  const [url, opt] = asked.find(([, o]) => o && o.method === 'POST');
  assert.strictEqual(url, '/lb/servers/pair/kv/clear');
  assert.strictEqual(opt.headers['Content-Type'], 'application/json');
  assert.deepStrictEqual(JSON.parse(opt.body), { scope: 'all' });
  asked.length = 0;
  await api.clearKv('pair', { idle_min: 30 });
  assert.deepStrictEqual(JSON.parse(asked.find(([, o]) => o && o.method === 'POST')[1].body), { scope: { idle_min: 30 } });
  assert.strictEqual(api.kvClearSay().pair, undefined);
  answer = { status: 409, body: { error: { type: 'kv_busy', message: 'requests run' } } };
  await api.clearKv('pair', 'all');
  assert.strictEqual(api.kvClearSay().pair, 'HTTP 409 — requests run', 'the refusal in the LB\'s words');
  assert.strictEqual(api.kvClearOf(c({}), true, 10000, api.kvClearSay().pair).say, 'HTTP 409 — requests run');
  // the editor's markup: server_editor.js (one definition for `/` and /legacy)
  const html = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'server_editor.js'), 'utf8');
  assert.ok(/id="kv-clear"[^>]*type="button"/.test(html) && /holdButton\(\$\('kv-clear'\), KV_CLEAR_HOLD_MS/.test(src), 'held, never clicked');
  // Every server's card goes through renderCluster's one call: an observed and a local node return early from the settings.
  const calls = src.match(/^ *renderKvClear\(.*$/gm);
  assert.strictEqual(calls.length, 1);
  assert.ok(/\n  renderKvClear\(c, s\);\n  if \(observed\) \{/.test(src), 'before the branches of the kinds of server');
  console.log('kv_clear: ok');
})().catch((e) => { console.error(e); process.exit(1); });

// ── THE PAGE ACROSS POLLS: `renderKvClear` redraws the scope boxes on every status, and a browser's <select> whose
// options are rewritten falls back to its first enabled one ("all"). A refused pick must survive that redraw: read
// once, the next poll had it back on "all" and a hold sent a full clear. Elements here persist, and the
// select resets like a browser's.
{
  const els = new Map();
  const persistent = (id) => {
    if (!els.has(id)) {
      const e = el();
      if (id === 'kv-clear-scope') {
        let html = '';
        Object.defineProperty(e, 'innerHTML', { get: () => html, set: (v) => {
          html = v;
          const first = /<option value="([^"]*)"(?![^>]*disabled)/.exec(v);
          e.value = first ? first[1] : '';                   // a browser picks the first enabled option again
        } });
      }
      els.set(id, e);
    }
    return els.get(id);
  };
  const doc = { ...document, getElementById: persistent };
  const page = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout',
    'getComputedStyle', 'ResizeObserver', 'localStorage', 'navigator',
    `${src}\n;return { renderKvClear, kvClearScope };`)(
    doc, window, fetch, { search: '', href: '' }, () => 0, () => 0, () => ({}), undefined, window.localStorage,
    { userAgent: 'node' });
  const refusedC = c({ scopes: menu(FLEET4) });
  const status = { now: 10000, servers: { pair: refusedC }, backends: [] };
  // A FRESH PAGE has picked nothing yet (the select is empty before its first options): it opens on "all", enabled —
  // not "no scope".
  page.renderKvClear(refusedC, status);
  assert.strictEqual(persistent('kv-clear-scope').value, 'all', 'a fresh page opens on all');
  assert.strictEqual(page.kvClearScope(refusedC, status), 'all', 'and a hold there clears all');
  persistent('kv-clear-scope').value = 'idle:30';              // picked before the refusal, as it would stand
  for (let poll = 0; poll < 2; poll++) {
    page.renderKvClear(refusedC, status);
    assert.strictEqual(persistent('kv-clear-scope').value, 'idle:30', `poll ${poll}: the refused pick stays picked`);
    assert.strictEqual(page.kvClearScope(refusedC, status), null, `poll ${poll}: nothing to send`);
  }
}
console.log('kv_clear: page across polls ok');
