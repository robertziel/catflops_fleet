/* SEVERAL SERVERS AT ONCE (operator 2026-12-01: "two columns with stats and queue per server", "left sidebar should show
 * all loading status"): every running or starting server has its own engine card and its own request queue, side by
 * side; every DECLARED server has a row with its state and, while it loads, its own progress. One server: the page as it
 * was.
 *
 *   node tests/server_columns.node.js   (tests/test_server_columns_page.py runs it when node exists)
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

// palette.js first: the colours this script computes are read from the style's tokens (tests/palette_env.js).
const src = require('./palette_env').withPalette(fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.js'), 'utf8'));

class El {
  constructor(tag) {
    this.tagName = String(tag || 'div').toUpperCase(); this.children = []; this.parentNode = null;
    this.dataset = {}; this.style = {}; this.hidden = false; this.open = false; this.className = '';
    this.innerHTML = ''; this.textContent = '';
    this.classList = { toggle() {}, add() {}, remove() {} };
  }
  appendChild(c) { return this.insertBefore(c, null); }
  insertBefore(c, ref) {
    if (c.parentNode) c.parentNode.children.splice(c.parentNode.children.indexOf(c), 1);
    const i = ref ? this.children.indexOf(ref) : -1;
    if (i < 0) this.children.push(c); else this.children.splice(i, 0, c);
    c.parentNode = this; return c;
  }
  remove() { if (this.parentNode) this.parentNode.children.splice(this.parentNode.children.indexOf(this), 1); this.parentNode = null; }
  addEventListener() {} removeAttribute() {} setAttribute() {} append() {} focus() {} observe() {}
  querySelectorAll() { return []; } querySelector() { return null; } closest() { return null; }
  getBoundingClientRect() { return {}; }
}
const ids = new Map();
const byId = (id) => { if (!ids.has(id)) ids.set(id, new El('div')); return ids.get(id); };
const document = { getElementById: byId, createElementNS: (ns, t) => new El(t), createElement: (t) => new El(t),
  addEventListener() {}, querySelectorAll: () => [], querySelector: () => null, activeElement: null,
  body: { style: {}, classList: { toggle() {} } }, documentElement: { style: {}, classList: { toggle() {} } } };
const window = { addEventListener() {}, innerWidth: 1280, innerHeight: 800, matchMedia: () => ({
  matches: false, addEventListener() {} }), localStorage: { getItem: () => null, setItem() {} } };

const api = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout',
  'getComputedStyle', 'ResizeObserver', 'localStorage', 'navigator',
  `var selectedCluster = "node-a"; ${src}\n;return { setTimeAxis, columnHeads, renderRequests, renderServerStates, serverStateRow, renderSaturation, liveRowOf };`)(
  document, window, () => new Promise(() => {}), { search: '', href: '' }, () => 0, () => 0,
  () => ({}), undefined, window.localStorage, { userAgent: 'node' });
// these fixtures' probes are 5 s apart: 90 s of them is 18 columns (gateway.js setTimeAxis)
api.setTimeAxis({ config: { probe_interval_s: 5 } });

const strip = (h) => h.replace(/<[^>]*>/g, ' ').replace(/&middot;/g, '·').replace(/&nbsp;/g, ' ').replace(/&amp;/g, '&')
  .replace(/&mdash;/g, '—').replace(/\s+/g, ' ').trim();
let checks = 0;
const ok = (v, m) => { assert.ok(v, m); checks += 1; };
const NOW = 1791016000;
const U = { 'node-a': 'http://a:8100', 'node-b': 'http://b:8100' };
const head = (n, live = true) => ({ kind: 'cluster', cluster: n, url: U[n], live, depth_known: true, running: 1, waiting: 0,
  depth_read_at: NOW - 1, history: { depth: [] } });
const view = (n, state, more) => Object.assign({ name: n, configured: true, state, boxes: {} }, more);
const row = (id, n) => ({ id, backend: U[n], state: 'streaming', age_s: 1, phase_s: 1, client: `client-${n}` });
const status = (a, b, over) => Object.assign({ now: NOW, backends: [head('node-a'), head('node-b', b.state === 'running')],
  clusters: { 'node-a': a, 'node-b': b },
  declared: [{ name: 'node-a', active: true }, { name: 'node-b', active: true }, { name: 'pair', active: false,
    blocked_by: [{ cluster: 'node-a', box: 'box-a' }] }],
  queue: { inflight: [row('r1', 'node-a'), row('r2', 'node-b')], recent: [], counts: {}, backends: {
    [U['node-a']]: { rows: { streaming: 1 }, running: 1, waiting: 0 },
    [U['node-b']]: { rows: { streaming: 1 }, running: 1, waiting: 0 } } } }, over);
const A = view('node-a', 'running'); const B = view('node-b', 'running');
const LOADING = view('node-b', 'starting', { loading: { phase: 'loading', passes: [{ name: 'weights', completed: 3, total: 12 }] } });

// ── 1. THE COLUMNS: every running or starting server's head, in the run's order, whichever tab is selected ──
ok(api.columnHeads(status(A, B)).map((b) => b.cluster).join() === 'node-a,node-b', 'both running');
ok(api.columnHeads(status(A, LOADING)).map((b) => b.cluster).join() === 'node-a,node-b', 'a starting one has its column');
ok(api.columnHeads(status(A, view('node-b', 'off'))).map((b) => b.cluster).join() === 'node-a', 'an off one has none');

// ── 2. ITS OWN QUEUE: each server's rows in its own table, never another's ──
{
  byId('requests-live').querySelector = (q) => (q === '.rq-head' ? { outerHTML: '<div class="rq-row rq-head">HEAD-ROW</div>' } : null);
  api.renderRequests(status(A, B));
  const ids = (el) => el.children.map((c) => c.dataset.id).join();
  ok(ids(byId('requests-live')) === 'r1', `the selected server's: ${ids(byId('requests-live'))}`);
  ok(ids(byId('requests-live-node-b')) === 'r2', `the other's: ${ids(byId('requests-live-node-b'))}`);
  ok(/requests-live-node-b/.test(byId('lb-requests-more').innerHTML), 'its card is drawn');
  ok(byId('lb-requests-cols').dataset.n === '2', 'two columns');
  ok((byId('lb-requests-more').innerHTML.match(/HEAD-ROW/g) || []).length === 1, 'its table has the static table\'s own header row');
  ok(api.liveRowOf('r2') === byId('requests-live-node-b').children[0], 'a kill or a priority finds a row in any column');
  const kept = byId('requests-live-node-b').children[0];
  api.renderRequests(status(A, B));
  ok(byId('requests-live-node-b').children[0] === kept, 'a poll keeps the row: a hold on it survives');
  api.renderRequests(status(A, view('node-b', 'off')));
  ok(byId('lb-requests-cols').dataset.n === '1' && byId('lb-requests-more').innerHTML === '', 'one server: the page as it was');
}

// ── 3. THE SIDEBAR: every declared server, its state, and its own loading progress ──
{
  api.renderServerStates(status(A, LOADING));
  const html = byId('server-states').innerHTML;
  for (const n of ['node-a', 'node-b', 'pair']) ok(html.includes(`data-server="${n}"`), `${n} has a row`);
  const line = (s, n) => strip(api.serverStateRow(s, s.declared.find((d) => d.name === n)));
  ok(/running/.test(line(status(A, LOADING), 'node-a')), line(status(A, LOADING), 'node-a'));
  ok(/starting/.test(line(status(A, LOADING), 'node-b')) && /3 \/ 12/.test(line(status(A, LOADING), 'node-b')), 'its shards');
  ok(/not in this run/.test(line(status(A, LOADING), 'pair')), 'a declared server outside the run says so');
  ok(/<progress value="3" max="12"/.test(html), 'a bar');
  ok(!/<progress/.test(api.serverStateRow(status(A, B), { name: 'node-b', active: true })), 'a running one draws none');
  const bad = api.serverStateRow(status(A, view('node-b', 'failed', { detail: '<img src=x>' })), { name: 'node-b', active: true });
  const single = Object.assign(status(A, B), { declared: [{ name: 'node-a', active: true }] });
  api.renderServerStates(single);
  ok(byId('server-states').hidden && byId('server-states').innerHTML === '', 'one declared: no list, the server card under it already says its state and its load');
  ok(!bad.includes('<img') && /failed/.test(bad), 'escaped');
}
// ── 4. SATURATION per running server, each off its own view ──
{
  const sat = (verdict, box) => ({ verdict, because: '', boxes: [{ box, rank: 0, role: 'head', sm_pct: 40 }], gpu_count: 1, history: {} });
  const a = view('node-a', 'running', { saturation: sat('IDLE-A', 'box-a') });
  const b = view('node-b', 'running', { saturation: sat('BOUND-B', 'box-b') });
  const at = (s) => { api.renderSaturation(s); return byId('cluster-saturation').innerHTML; };
  const both = at(status(a, b));
  ok(/IDLE-A/.test(both) && /BOUND-B/.test(both), 'both verdicts');
  ok(both.indexOf('node-a') < both.indexOf('IDLE-A') && both.indexOf('IDLE-A') < both.indexOf('node-b') && both.indexOf('node-b') < both.indexOf('BOUND-B'), 'each under its own name');
  ok(byId('cluster-saturation').dataset.n === '2', 'two columns');
  const one = at(status(a, view('node-b', 'off', { saturation: sat('BOUND-B', 'box-b') })));
  ok(/IDLE-A/.test(one) && !/BOUND-B/.test(one) && !/sat-col/.test(one), 'one server: as it was');
  const none = at(status(a, view('node-b', 'running')));
  ok(/IDLE-A/.test(none) && !/BOUND-B/.test(none), 'a server with no saturation draws none, never another\'s');
  ok(!byId('sat-section').hidden, 'the section shows while any server has one');
}
// ── 6. A PHONE NEVER SCROLLS SIDEWAYS FOR THE HEADER'S WORDS ──
{
  const css = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.css'), 'utf8').replace(/\s+/g, ' ');
  ok(/\.conn #status-text \{ min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; \}/.test(css), 'the status words shrink');
  const phone = css.slice(css.indexOf('@media (max-width: 480px) { .conn #status-text'));
  ok(/clip: rect\(0 0 0 0\)/.test(phone.slice(0, 200)) && /\.lb-stale:not\(\[hidden\]\) \{ display: block; \}/.test(phone.slice(0, 260)), 'on a phone they step aside, and a stale page still says why');
  ok(/:is\(\.ly-open, \.st-open\) \{ max-width: 36vw; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; \}/.test(phone.slice(0, 600)), 'the header buttons shrink on a phone');
}
console.log(`ok · ${checks} checks`);

// ── 5. THE COLUMNS ARE THE STYLESHEET'S: the rules the data-n counts switch on exist, and give one column on a phone ──
{
  const css = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.css'), 'utf8').replace(/\s+/g, ' ');
  for (const [sel, min] of [['.servers[data-n]', 440], ['.rq-cols[data-n]', 520], ['.sat[data-n]', 440]]) {
    const at = css.indexOf(sel);
    assert.ok(at >= 0 && css.slice(at, css.indexOf('}', at)).includes(`grid-template-columns: repeat(auto-fit, minmax(min(100%, ${min}px), 1fr))`), sel);
  }
}
