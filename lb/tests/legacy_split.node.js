/* THE MAIN PAGE AND /legacy DRAW FROM ONE SET OF SCRIPTS (operator, 2026-12-05: "anything below this part move to
 * separate `/legacy` view"). Each page is a fake document that holds EXACTLY the ids its HTML carries (plus the server
 * editor server_editor.js puts into `#server-editor`), so an element a render needs and the page lacks is a null, not a
 * stub:
 *
 *   1. the editor is ONE definition (server_editor.js), mounted into `#server-editor`; a page without that home throws,
 *      naming it — never a page whose grid Settings quietly opens nothing;
 *   2. gateway.js LOADS on both pages (its boot wiring finds every element it wires);
 *   3. renderStatus (the whole page, every tick) and renderCluster draw on both pages — the editor on both; every id it asks for and does not find is one the OTHER page
 *      carries (a part of the panel `/` no longer shows, or a part of `/` legacy does not) — an id neither page has is
 *      a typo or a lost element, and fails here;
 *   4. a page with no editor home: renderCluster throws, naming `#server-editor`;
 *   5. the grid's Settings (box_grid.js `bgEditor`) borrows `#cluster-settings` and `#cluster-action` from the editor's
 *      home on `/`, and throws, naming them, where they are missing;
 *   6. a grid cell's queue copies the live table's head row from gateway.js `LIVE_HEAD` (no static card on `/`), and
 *      legacy's slim card is given the same row at load;
 *   7. the board's document is read on /legacy too, which has no board — the Recipe runner draws from it — and a
 *      write's words (fleet_board.js `fbSay`) are said in the runner's own line there;
 *   8. the editor's recipe line (server_editor.js `editorRecipeLine`) runs on both pages: a recipe server says its
 *      recipe and hides the Model picker; a server written by hand keeps the picker;
 *   9. /legacy's throughput card draws the SELECTED server's engine (no grid there to carry it); `/` draws none of it;
 *  10. a board read redraws the Recipe runner at once (no tick behind the document);
 *  11. legacy.html's comments say what the page draws (no grid on it: the whole queue, every server's saturation);
 *  12. the page links carry the selected server (the hash) across: `/` ⇄ /legacy.
 *
 *   docker run --rm -v "$PWD":/repo:ro -w /repo/lb node:22-slim node tests/legacy_split.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const STATIC = path.join(__dirname, '..', 'vllm_lb', 'static');
const read = (f) => fs.readFileSync(path.join(STATIC, f), 'utf8');
const gateway = require('./palette_env').withPalette(read('gateway.js'));
const board = read('fleet_board.js');
const grid = read('box_grid.js');
const runner = read('recipe_runner.js');
const editorSrc = read('server_editor.js');
const editor = require(path.join(STATIC, 'server_editor.js'));
const idsOf = (html) => new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));

let checks = 0;
const ok = (v, m) => { assert.ok(v, m); checks += 1; };

// ── 1. the editor: one definition, mounted into its home; no home, a loud refusal ──────────────────────────────────
const EDITOR = idsOf(editor.SERVER_EDITOR_HTML);
ok(['cluster-settings', 'cluster-action', 'cluster-toggle', 'cluster-apply', 'cluster-recommended'].every((i) => EDITOR.has(i)),
  `the editor carries its controls: ${[...EDITOR].slice(0, 8)}`);
{
  const host = { innerHTML: '' };
  editor.mountServerEditor({ getElementById: (id) => (id === 'server-editor' ? host : null) });
  ok(host.innerHTML === editor.SERVER_EDITOR_HTML, 'mounted: the home holds the editor');
  assert.throws(() => editor.mountServerEditor({ getElementById: () => null }), /#server-editor/);
  checks += 1;
}

const MAIN = new Set([...idsOf(read('index.html')), ...EDITOR]);
const LEGACY = new Set([...idsOf(read('legacy.html')), ...EDITOR]);

/** A fake document holding exactly `ids`: getElementById answers null for anything else, and records the ask. */
function pageDoc(ids) {
  const els = new Map();
  const misses = new Set();
  const el = (id) => ({ id, addEventListener() {}, removeAttribute() {}, setAttribute() {}, getAttribute: () => null,
    append() {}, after() {}, before() {}, appendChild() {}, insertBefore() {}, remove() {},
    classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, style: { setProperty() {} }, hidden: false,
    innerHTML: '', textContent: '', value: '', dataset: {}, disabled: false, open: false, children: [],
    querySelectorAll: () => [], querySelector: () => null, focus() {}, observe() {}, closest: () => null,
    contains: () => false, matches: () => false, getBoundingClientRect: () => ({}), parentNode: { insertBefore() {} } });
  const getElementById = (id) => {
    if (!ids.has(id)) { misses.add(id); return null; }
    if (!els.has(id)) els.set(id, el(id));
    return els.get(id);
  };
  const document = { getElementById, createElementNS: () => el(''), createElement: () => el(''), addEventListener() {},
    querySelectorAll: () => [], querySelector: () => null, activeElement: null,
    body: { style: {}, classList: { toggle() {}, add() {}, remove() {} }, appendChild() {} },
    documentElement: { style: {}, classList: { toggle() {} } } };
  return { document, els, misses };
}

const window = { addEventListener() {}, innerWidth: 1280, innerHeight: 800, matchMedia: () => ({
  matches: false, addEventListener() {} }), localStorage: { getItem: () => null, setItem() {} } };
function load(page, fetch, withEditor = true) {
  return new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout',
    'getComputedStyle', 'ResizeObserver', 'localStorage', 'navigator', 'addEventListener', 'module',
    `${board}\n${grid}\n${runner}\n${withEditor ? editorSrc : ''}\n${gateway}\n;return { setTimeAxis, renderCluster, renderStatus, rqCellHtml, bgEditor, LIVE_HEAD,
      renderFleetBoard, fbState, fbSay, rrSayLine, fbRefresh, pageLinkHref, editorRecipeLine: typeof editorRecipeLine === "function" ? editorRecipeLine : null };`)(
    page.document, window, fetch || (() => new Promise(() => {})), { search: '', href: '', hash: '' }, () => 0, () => 0,
    () => ({}), undefined, window.localStorage, { userAgent: 'node' }, () => {}, undefined);
}

// ── fixtures: a pair the LB starts (the editor's full form), a node it only observes ───────────────────────────────
const ROW = { id: 'model-a', label: 'Model A 27B', served_name: 'org/model-a', size_gib: 17.6, limits: {},
  launch: { cluster: { engine: 'vllm', default: true } }, kv_bytes_per_token: 1000, kv_blocks: null, calibrated: true,
  unsupported: '' };
const SETTINGS = { model_choice: 'model-a', max_num_seqs: 4, max_num_batched_tokens: 8192, max_model_len: 131072,
  num_speculative_tokens: 0, kv_cache_memory: null, kv_offload_gib: null, ple_replicate: null, uncensored: false };
const pair = { name: 'pair', configured: true, state: 'off', held: false, detail: 'off',
  topology: { tp: 2, boxes: ['box-a', 'box-b'], control: 'ssh', why: '', steps: ['load', 'serve'] },
  desired: Object.assign({ mode: 'off' }, SETTINGS), effective: null, defaults: SETTINGS, models: [ROW],
  limits: { max_num_seqs: { min: 1, max: 48 }, max_model_len: { min: 8192, max: 262144 } },
  boxes: { 'box-a': { label: 'box-a', rank: { present: false }, hold: { blockers: [] } },
    'box-b': { label: 'box-b', rank: { present: false }, hold: { blockers: [] } } } };
const observed = { name: 'node', configured: true, state: 'running', held: true, detail: 'up (observed)',
  topology: { tp: 1, boxes: ['node-a'], control: 'none', why: 'observed only', steps: ['load', 'serve'] },
  desired: null, effective: Object.assign({ engine: 'vllm', served_name: 'model-a' }, SETTINGS), defaults: null,
  models: [], limits: {}, boxes: { 'node-a': { label: 'node-a', rank: { present: true, running: true }, hold: { blockers: [] } } },
  loaded_model: { served_name: 'model-a', spec: null, label: null, max_model_len: 131072 }, since: 1, up_since: 1 };
const statusOf = (c) => ({ now: 2, server: c, servers: { [c.name]: c }, backends: [], leases: [], hardware: {},
  broker: { enabled: false }, config: { probe_interval_s: 5 }, models: { cluster: [ROW], classic: [] } });

/** Ids no page's markup carries, by design: a field's segmented boxes, which gateway.js builds beside its select
 *  (`segOf`, `${id}-seg`); the drafter field's warning line, which the shared field render looks for and that field
 *  has none of (`${id}-warn`); the grid's recipe modal and its status line, which box_grid.js builds on its first open (`bgDialog`) and the board's
 *  toast is drawn into (fleet_board.js `fbSayPaint`). */
const BUILT = (id) => /-seg$/.test(id) || id === 'cluster-spec-warn' || id === 'bg-modal' || id === 'bg-modal-say';

// ── 2–3. both pages: gateway.js loads; renderCluster draws the editor; every miss is the other page's ──────────────
for (const [name, ids, other] of [['/', MAIN, LEGACY], ['/legacy', LEGACY, MAIN]]) {
  const page = pageDoc(ids);
  let api;
  assert.doesNotThrow(() => { api = load(page); }, `${name}: gateway.js loads`);
  checks += 1;
  api.setTimeAxis({ config: { probe_interval_s: 5 } });
  for (const c of [pair, observed]) {
    assert.doesNotThrow(() => api.renderCluster(statusOf(c)), `${name}: renderCluster(${c.name}) draws`);
    checks += 1;
    ok(page.els.has('cluster-settings') && page.els.has('cluster-toggle'), `${name}: ${c.name}'s editor drawn`);
  }
  // THE WHOLE PAGE from one status (every tick of the stream): each section is drawn where the page carries it
  assert.doesNotThrow(() => api.renderStatus(statusOf(pair)), `${name}: renderStatus draws the page`);
  checks += 1;
  const lost = [...page.misses].filter((id) => !other.has(id) && !BUILT(id));
  ok(!lost.length, `${name}: ids asked for that neither page carries: ${lost.join(', ')}`);
}
{
  // the main page does not draw the panel's own parts: it has none of them
  const page = pageDoc(MAIN);
  const api = load(page);
  api.setTimeAxis({ config: { probe_interval_s: 5 } });
  api.renderCluster(statusOf(pair));
  ok(['cluster-panel', 'cluster-state', 'cluster-boxes'].every((id) => !MAIN.has(id)), '/ carries no panel part');
}

// ── 4. no editor home: renderCluster refuses loudly ────────────────────────────────────────────────────────────────
{
  const bare = new Set([...MAIN].filter((id) => !EDITOR.has(id) && id !== 'server-editor'));
  // server_editor.js itself refuses such a page at load …
  assert.throws(() => load(pageDoc(bare)), /#server-editor/);
  checks += 1;
  // … and gateway.js's render refuses it too, should the editor's script be missing
  const api = load(pageDoc(bare), null, false);
  api.setTimeAxis({ config: { probe_interval_s: 5 } });
  assert.throws(() => api.renderCluster(statusOf(pair)), /#server-editor/);
  checks += 1;
}

// ── 5. the grid's Settings borrows the editor from its home on `/` ─────────────────────────────────────────────────
{
  const page = pageDoc(MAIN);
  const api = load(page);
  const h = api.bgEditor();
  ok(h && h.settings === page.els.get('cluster-settings') && h.action === page.els.get('cluster-action'),
    'the cell borrows #cluster-settings and #cluster-action');
  const bare = new Set([...MAIN].filter((id) => id !== 'cluster-action'));
  const api2 = load(pageDoc(bare), null, false);
  assert.throws(() => api2.bgEditor(), /#cluster-action/);
  checks += 1;
}

// ── 6. the live table's head row: one definition in gateway.js ─────────────────────────────────────────────────────
{
  const page = pageDoc(MAIN);
  const api = load(page);
  ok(/class="rq-row rq-head"/.test(api.LIVE_HEAD) && />wait</.test(api.LIVE_HEAD) && />ttft</.test(api.LIVE_HEAD),
    'LIVE_HEAD is the live table head');
  ok(api.rqCellHtml('a').includes(api.LIVE_HEAD), "a grid cell's queue carries LIVE_HEAD");
  ok(!MAIN.has('requests-live'), '/ has no static requests card to copy it from');
  const lp = pageDoc(LEGACY);
  load(lp);
  ok(lp.els.get('requests-live').innerHTML === api.LIVE_HEAD, "legacy's slim card is given the head row at load");
}

// ── 7. /legacy reads the board's document with no board, and says a write's words in the runner ────────────────────
{
  const asked = [];
  const page = pageDoc(LEGACY);
  const api = load(page, (url) => { asked.push(url); return new Promise(() => {}); });
  ok(!LEGACY.has('fleet-board'), '/legacy has no board');
  api.renderFleetBoard();
  ok(asked.includes('/lb/board'), `the board's document is read where only the runner draws from it: ${asked}`);
  api.fbSay('pair starting');
  api.rrSayLine();
  const say = page.els.get('rr-say');
  ok(say && !say.hidden && say.innerHTML === 'pair starting', `the runner says the write: ${say && say.innerHTML}`);
}

// ── 8. the editor's recipe line, on both pages ─────────────────────────────────────────────────────────────────────
for (const ids of [MAIN, LEGACY]) {
  const page = pageDoc(ids);
  const pick = { hidden: false };
  page.document.querySelector = (q) => (q === '#cluster-settings .cs-model' ? pick : null);
  const api = load(page);
  const B = { servers: [{ name: 'tf', recipe: 'tf27', target: '1x' }, { name: 'hand', recipe: null }],
    recipes: [{ id: 'tf27', name: 'tf27', model: 'Model T' }] };
  api.editorRecipeLine(B, 'tf');
  const said = page.els.get('rr-recipe-said');
  ok(pick.hidden && !said.hidden && /Model T/.test(said.innerHTML) && /1x/.test(said.innerHTML), 'a recipe server says its recipe');
  api.editorRecipeLine(B, 'hand');
  ok(!pick.hidden && said.hidden, 'a server written by hand keeps the picker');
}

// ── 9. /legacy's throughput card: the selected server's engine — no grid there to carry it ─────────────────────────
{
  const head = { name: 'pair-head', url: 'http://h:1', kind: 'cluster', server: 'pair', box: 'box-a', live: true,
    healthy: true, inflight: 0, seats: 4, models: ['org/model-a'] };
  const other = Object.assign({}, head, { name: 'node-head', url: 'http://n:1', server: 'node', box: 'node-a' });
  const up = Object.assign({}, pair, { state: 'running', desired: Object.assign({}, pair.desired, { mode: 'cluster' }) });
  const st = Object.assign(statusOf(up), { servers: { pair: up, node: observed }, backends: [head, other],
    hardware: { 'box-a': {}, 'box-b': {}, 'node-a': {} } });
  const lp = pageDoc(LEGACY);
  const api = load(lp);
  api.setTimeAxis({ config: { probe_interval_s: 5 } });
  api.renderStatus(st);
  const host = lp.els.get('lb-servers');
  ok(host && host.dataset.n === '1', `/legacy: one engine card, the selected server's (n=${host && host.dataset.n})`);
  ok(/pair/.test(host.innerHTML) && !/node-head/.test(host.innerHTML), 'it is pair\'s (the selected), not node\'s');
  ok(!MAIN.has('lb-servers'), '/ has no throughput card: its engines are the grid\'s');
}

// ── 10. a board read redraws the Recipe runner at once ──────────────────────────────────────────────────────────────
(async () => {
  const lp = pageDoc(LEGACY);
  const api = load(lp, () => Promise.resolve({ ok: false, status: 502, json: async () => ({ error: { message: 'down' } }) }));
  await api.fbRefresh();
  await new Promise((r) => setImmediate(r));
  ok(/Can't read the fleet/.test(lp.els.get('rr-top').innerHTML), `the runner drew the read's answer: ${lp.els.get('rr-top').innerHTML}`);

  // ── 11. legacy.html's comments say what it draws ──────────────────────────────────────────────────────────────
  const lh = read('legacy.html');
  ok(!/what no grid card shows/.test(lh), 'no grid card on /legacy: the requests comment does not speak of one');
  ok(/whole queue/.test(lh.slice(lh.indexOf('REQUESTS'), lh.indexOf('id="lb-requests-cols"'))), 'the slim card: the whole queue here');
  ok(/every server/.test(lh.slice(lh.indexOf('IS THERE HEADROOM'), lh.indexOf('id="sat-section"'))), 'saturation: every server\'s column');
  ok(!/`default` layout/.test(lh), 'a fixed page: no layout template named');

  // ── 12. the page links carry the selected server across ───────────────────────────────────────────────────────
  const api2 = load(pageDoc(MAIN));
  ok(api2.pageLinkHref('/legacy', '#pair') === '/legacy#pair', 'the hash rides along');
  ok(api2.pageLinkHref('/#old', '#node') === '/#node', 'one hash: the current');
  ok(api2.pageLinkHref('/legacy', '') === '/legacy', 'no selection: the bare page');
  console.log(`legacy_split: ok — ${checks} checks`);
})().catch((e) => { console.error(e); process.exit(1); });
