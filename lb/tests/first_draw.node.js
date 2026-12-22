/* THE FIRST DRAW IS ONE PAINT — the panel is not shown until its first status is drawn and what that started has
 * settled, and it is ALWAYS shown in the end.
 *
 * THE BUG (the Playwright audit, 2026-12-22): the page's elements are in the markup before any figure is. The first
 * status filled the Fleet and un-hid Activity above it; the feed's first read (health.js `loadEvents`) filled that a
 * moment later. Each pushed what had just been drawn down the page: a layout shift of 0.15 on a desk and 0.32 on a
 * phone, on every load, under whatever the operator had started to read.
 *
 * THE RULE, pinned here:
 *   1. a page that follows the stream marks the root `first-draw` at boot (layout.css: the panel is not shown — the
 *      header, its "connecting…" and the alerts above the panel are); a page that cannot follow it never does;
 *   2. the mark goes when the first status is drawn AND every hold taken meanwhile has settled (`firstDrawHold` /
 *      `firstDrawSettle`): the Activity feed's first read is one (health.js `renderHealth`);
 *   3. it goes ANYWAY when a status fails to draw, when the stream is refused or drops, and after
 *      FIRST_DRAW_WAIT_MS — a gateway that is slow or down is said on a page that is there;
 *   4. once shown it is never taken again (a reopened stream, a later hold);
 *   5. the board's first read is a hold too when it is still out at boot: the grid's rows are the board's, and a grid
 *      drawn without it regrouped under the pointer when it arrived (the re-audit, 2026-12-22).
 *
 *   docker run --rm -v "$PWD":/repo:ro -w /repo/lb node:22-slim node tests/first_draw.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const STATIC = path.join(__dirname, '..', 'vllm_lb', 'static');
const src = require('./palette_env').withPalette(fs.readFileSync(path.join(STATIC, 'gateway.js'), 'utf8'));
let checks = 0;
const ok = (c, m) => { assert.ok(c, m); checks++; };
const eq = (a, b, m) => { assert.deepStrictEqual(a, b, m); checks++; };

/** gateway.js booted on a stub page: the root's classes, the timers it set, the stream it opened (none without an
 *  EventSource). Nothing here draws: a status "drawn" on these stubs either passes or throws, and both must settle. */
function boot({ stream = true, board, hooks } = {}) {
  const marks = new Set();
  const timers = [];
  const el = () => ({ addEventListener() {}, removeAttribute() {}, setAttribute() {}, getAttribute: () => null,
    append() {}, after() {}, before() {}, appendChild() {}, insertBefore() {}, remove() {},
    classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, style: { setProperty() {} }, hidden: false,
    innerHTML: '', textContent: '', value: '', dataset: {}, disabled: false, open: false, children: [],
    querySelectorAll: () => [], querySelector: () => null, focus() {}, observe() {}, closest: () => null,
    contains: () => false, matches: () => false, getBoundingClientRect: () => ({}), parentNode: { insertBefore() {} } });
  const document = { getElementById: el, createElementNS: el, createElement: el, addEventListener() {},
    querySelectorAll: () => [], querySelector: () => null, body: { style: {}, classList: { toggle() {} } },
    documentElement: { style: {}, classList: { toggle(c, on) { if (on) marks.add(c); else marks.delete(c); } } } };
  const window = { addEventListener() {}, innerWidth: 1280, innerHeight: 800, matchMedia: () => ({
    matches: false, addEventListener() {} }), localStorage: { getItem: () => null, setItem() {} } };
  class Stream {
    constructor(url) { this.url = url; this.on = {}; this.readyState = 0; this.closed = false; Stream.opened.push(this); }
    addEventListener(k, f) { this.on[k] = f; }
    close() { this.closed = true; this.readyState = Stream.CLOSED; }
  }
  Stream.CLOSED = 2; Stream.opened = [];
  const api = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout',
    'getComputedStyle', 'ResizeObserver', 'localStorage', 'navigator', 'EventSource', 'fbState', 'fbReadHooks',
    `${src}\n;return { firstDraw, firstDrawHold, firstDrawSettle, firstDrawShow, FIRST_DRAW_WAIT_MS, STREAM_REOPEN_MS, renderStatus };`)(
    document, window, () => new Promise(() => {}), { search: '', href: '' }, () => 0,
    (fn, ms) => { timers.push({ fn, ms }); return timers.length; },
    () => ({}), undefined, window.localStorage, { userAgent: 'node' }, stream ? Stream : undefined,
    board, hooks);               // fleet_board.js's state and read hooks, on a page that loads it
  return { api, marks, timers, streams: Stream.opened };
}
const pending = (p) => p.marks.has('first-draw');
// a status these stubs DRAW (one observed node, nothing live) — `drawn` below proves it, or every case here would pass
// by the "failed to draw" door
const NODE = { name: 'node', configured: true, state: 'running', held: true, detail: 'up (observed)',
  topology: { tp: 1, boxes: ['node-a'], control: 'none', why: 'observed only', steps: ['load', 'serve'] },
  desired: null, effective: null, defaults: null, models: [], limits: {},
  boxes: { 'node-a': { label: 'node-a', rank: { present: true, running: true }, hold: { blockers: [] } } },
  loaded_model: null, since: 1, up_since: 1 };
const DOC = { now: 2, server: NODE, servers: { node: NODE }, backends: [], leases: [], hardware: {}, broker: { enabled: false },
  config: { tick_s: 1, probe_interval_s: 5 }, models: { cluster: [], classic: [] } };
const status = { data: JSON.stringify(DOC) };

// ── 1. the mark at boot ────────────────────────────────────────────────────────────────────────────────────────
{
  const p = boot();
  assert.doesNotThrow(() => p.api.renderStatus(DOC), 'the fixture status draws on these stubs');
  checks++;
  ok(pending(p), 'a page that follows the stream holds its first draw');
  eq(p.streams.length, 1, 'one stream opened');
  ok(p.api.FIRST_DRAW_WAIT_MS >= 1000 && p.api.FIRST_DRAW_WAIT_MS <= 3000, `the wait is bounded, a second or three: ${p.api.FIRST_DRAW_WAIT_MS}`);
  ok(p.timers.some((t) => t.ms === p.api.FIRST_DRAW_WAIT_MS), 'and its end is set at boot, whatever follows');
  const none = boot({ stream: false });
  ok(!pending(none), 'a page that cannot follow the stream (no EventSource) holds nothing: it says so, shown');
}

// ── 2. the first status, drawn: shown — unless something it started is still out ─────────────────────────────────
{
  const p = boot();
  p.streams[0].on.status(status);
  ok(!pending(p), 'the first status in: the panel is shown');
}
{
  const p = boot();
  // what health.js `renderHealth` does while the status is drawn: one more thing to wait for
  p.api.firstDrawHold('events');
  p.streams[0].on.status(status);
  ok(pending(p), 'the status is drawn, the feed\'s first read is still out: not shown yet');
  p.api.firstDrawSettle('events');
  ok(!pending(p), 'the read settled: shown');
}
{
  const p = boot();
  p.api.firstDrawHold('events');
  p.api.firstDrawSettle('events');
  ok(pending(p), 'a hold settling before the status is no reason to show an empty panel');
  p.streams[0].on.status(status);
  ok(!pending(p), 'the status: shown');
}

// ── 2b. the board's first read (fleet_board.js) is a hold while it is out ───────────────────────────────────────
{
  const hooks = [];
  let reads = 0;
  const p = boot({ board: { inflight: Promise.resolve(), get B() { reads += 1; return null; } }, hooks });
  ok(p.api.firstDraw.waits.has('board') && hooks.length === 1, 'a board read out at boot: one more wait, and its read hook registered');
  p.streams[0].on.status(status);
  ok(pending(p), 'the status is drawn, the board is still out: not shown (the grid would regroup under the pointer)');
  const drawn = reads;
  ok(drawn > 0, 'the fixture\'s grid asks the board for its rows');
  hooks[0]();
  ok(!pending(p), 'the board is in: shown');
  ok(reads > drawn, 'and the grid is drawn again from it at once, not a status tick later');
  const again = reads;
  hooks[0]();
  ok(!pending(p) && p.api.firstDraw.waits.size === 0 && reads === again, 'a later read is a status tick\'s, as ever: no hold, no extra draw');
}
{
  const hooks = [];
  const p = boot({ board: { inflight: Promise.resolve(), B: null }, hooks });
  hooks[0]();
  ok(pending(p), 'the board in before the status: the status is still awaited');
  p.streams[0].on.status(status);
  ok(!pending(p), 'the status: shown');
}
{
  const hooks = [];
  const p = boot({ board: { inflight: null, B: null }, hooks });
  ok(!p.api.firstDraw.waits.has('board') && hooks.length === 0, 'no board read out at boot (in already, or refused): nothing to wait for');
  const late = boot({ board: { inflight: Promise.resolve(), B: null }, hooks: [] });
  late.streams[0].on.status(status);
  late.timers.find((t) => t.ms === late.api.FIRST_DRAW_WAIT_MS).fn();
  ok(!pending(late), 'a board that never answers: shown when the wait is over');
}

// ── 3. shown ANYWAY ────────────────────────────────────────────────────────────────────────────────────────────
{
  const p = boot();
  p.api.firstDrawHold('events');
  p.timers.find((t) => t.ms === p.api.FIRST_DRAW_WAIT_MS).fn();
  ok(!pending(p), 'the wait is over: shown, whatever is still out');
}
{
  const p = boot();
  p.streams[0].on.status({ data: JSON.stringify({ now: 1 }) });           // no `config`: it cannot be drawn
  ok(!pending(p), 'a status that fails to draw: shown (the header says why)');
}
{
  const p = boot();
  p.streams[0].readyState = 2;                                             // CLOSED: refused (a 502, a sign-in page)
  p.streams[0].on.error();
  ok(!pending(p), 'the stream refused: shown');
  const d = boot();
  d.streams[0].readyState = 0;                                             // CONNECTING: it dropped, reconnecting
  d.streams[0].on.error();
  ok(!pending(d), 'the stream dropped: shown');
  const bad = boot();
  bad.streams[0].on.patch({ data: '{}' });                                 // a patch before any status: reopened
  ok(!pending(bad), 'a stream that had to be reopened: shown');
}

// ── 4. once shown, never held again ────────────────────────────────────────────────────────────────────────────
{
  const p = boot();
  p.streams[0].on.status(status);
  p.api.firstDrawHold('late');
  ok(!pending(p) && p.api.firstDraw.waits.size === 0, 'a hold after the panel is shown is not taken');
  p.api.firstDrawSettle('late');
  ok(!pending(p), 'and settling it changes nothing');
}

// ── 5. the sheet: the mark hides the panel, not the page ───────────────────────────────────────────────────────
{
  const css = fs.readFileSync(path.join(STATIC, 'layout.css'), 'utf8');
  ok(/\.first-draw \.layout\s*\{\s*visibility:\s*hidden;\s*\}/.test(css), 'a held first draw: the panel is not shown');
  ok(!/\.first-draw\s*\{/.test(css) && !/\.first-draw (body|\.top)/.test(css), 'the header and the alerts above the panel stay');
}

// ── 6. the feed's first read is a hold (health.js) ─────────────────────────────────────────────────────────────
{
  const held = []; const settled = [];
  global.firstDrawHold = (w) => held.push(w);
  global.firstDrawSettle = (w) => settled.push(w);
  const nodes = {};
  const node = (id) => (nodes[id] = nodes[id] || { id, hidden: false, open: true, dataset: {}, innerHTML: '', textContent: '', style: {}, on: {},
    children: [], classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, addEventListener(k, f) { this.on[k] = f; }, setAttribute() {},
    removeAttribute() {}, querySelectorAll: () => [], querySelector: () => null, closest: () => null, append() {},
    getBoundingClientRect: () => ({ width: 0, height: 0 }) });
  global.document = { getElementById: node, querySelectorAll: () => [], querySelector: () => null, addEventListener() {},
    visibilityState: 'visible', createElement: () => node(`new${Object.keys(nodes).length}`), body: node('body') };
  let answer; let refuse; let asked = 0; let url = '';
  global.fetch = (u) => new Promise((res, rej) => { asked += 1; url = u; answer = res; refuse = rej; });
  const tick = () => new Promise((r) => setImmediate(r));
  const rows = { ok: true, status: 200, json: async () => ({ events: [], bad: [] }) };
  global.setInterval = () => 1; global.clearInterval = () => {};
  global.window = { addEventListener() {}, matchMedia: () => ({ matches: false, addEventListener() {} }),
    localStorage: { getItem: () => null, setItem() {} } };
  delete require.cache[require.resolve(path.join(STATIC, 'health.js'))];
  const h = require(path.join(STATIC, 'health.js'));
  const s = { now: 10, backends: [], health: { enabled: true, findings: [], no_data: [], alerts: { sent: 0, failed: 0, channels: [], recent_failures: [] } } };
  const run = async () => {
    h.renderHealth(s);
    eq(held, ['events'], 'the first status with a feed: its first read holds the first draw');
    // THE READ, not the call: the tile's own start (`initEvents`) already has the first read out when `renderHealth`
    // asks for one, and that second call used to return at once — the hold settled a microtask later, the panel was
    // shown, and the rows arrived under it (measured: a shift of 0.06 on a desk, 0.14 on a phone, one load in two)
    await new Promise((r) => setImmediate(r));
    eq(settled, [], 'not settled while the read is out');
    eq(asked, 1, 'one read out, shared: not a second request');
    answer({ ok: true, status: 200, json: async () => ({ events: [], bad: [] }) });
    await new Promise((r) => setImmediate(r));
    eq(settled, ['events'], 'the read answered: settled');
    // a second status whose findings moved reads the feed again — and holds nothing: the panel is long shown
    h.renderHealth(Object.assign({}, s, { health: Object.assign({}, s.health, { findings: [{ id: 'a:b', state: 'firing' }] }) }));
    eq(held, ['events'], 'a later read is not a hold');
    await tick();
    eq(asked, 2, 'and it IS a read: the one before it is over, not handed out again for the page\'s life');
    // A CHIP PRESSED WHILE A READ IS OUT is not dropped (re-audit 2026-12-22: the rows of the old filter stood under the
    // new chips until the next poll): the read out is waited for, then the feed is read again with the filter now set
    nodes['events-kinds'].on.click({ target: { closest: () => ({ dataset: { g: h.EVENT_GROUPS[0][0] } }) } });
    await tick();
    eq(asked, 2, 'one read at a time: the chip waits for the read out');
    answer(rows);
    await tick(); await tick();
    eq(asked, 3, 'the read out settled: read again');
    ok(/[?&]kind=/.test(url), `with the filter the chip set: ${url}`);
    // A REFUSED READ SETTLES TOO — said in the list; the next read is a new one
    refuse(new Error('the feed is down'));
    await tick(); await tick();
    ok(/events unreadable · the feed is down/.test(nodes['events-list'].innerHTML), 'a refused read is said in the list');
    h.renderHealth(Object.assign({}, s, { health: Object.assign({}, s.health, { findings: [{ id: 'c:d', state: 'firing' }] }) }));
    await tick();
    eq(asked, 4, 'and the feed is read again after it');
    // a member's page (no health): no feed, no hold
    const held2 = []; global.firstDrawHold = (w) => held2.push(w);
    h.renderHealth({ now: 10, backends: [] });
    eq(held2, [], 'no feed: nothing to wait for');
    // …and a FIRST read that is refused settles the hold as an answered one does (a fresh page)
    delete require.cache[require.resolve(path.join(STATIC, 'health.js'))];
    Object.keys(nodes).forEach((k) => delete nodes[k]);
    const held3 = []; const settled3 = [];
    global.firstDrawHold = (w) => held3.push(w); global.firstDrawSettle = (w) => settled3.push(w);
    const h2 = require(path.join(STATIC, 'health.js'));
    h2.renderHealth(s);
    await tick();
    eq([held3, settled3], [['events'], []], 'a fresh page: held, the read out');
    refuse(new Error('no route'));
    await tick(); await tick();
    eq(settled3, ['events'], 'the first read refused: settled all the same — the panel is shown, the list says why');
    console.log(`ok — ${checks} checks`);
  };
  run().catch((e) => { console.error(e); process.exit(1); });
}
