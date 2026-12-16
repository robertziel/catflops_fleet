/* EACH SERVER'S QUEUE IN THE BOX GRID (operator 2026-12-05: "merge queue part of that grid too, make it height fix
 * expandable on click, find best UX UI for that"): under every engine card the grid shows (gateway.js `renderMachines`)
 * sits that server's own requests queue — `scopeQueue` by its head's url — a fixed-height card of a few rows with a
 * compact counts line, that a real button (aria-expanded) opens to every row. Which servers are open is the page's
 * state keyed by server (`rqOpen`), so the per-status repaint never closes it. What no grid card shows — turns HELD
 * (sent to no server yet), a row of a server the grid does not show — stays in the slim static card (#lb-requests).
 *
 *   node tests/queue_in_grid.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const STATIC = path.join(__dirname, '..', 'vllm_lb', 'static');
const src = require('./palette_env').withPalette(fs.readFileSync(path.join(STATIC, 'gateway.js'), 'utf8'));
const css = fs.readFileSync(path.join(STATIC, 'gateway.css'), 'utf8').replace(/\s+/g, ' ');
const html = fs.readFileSync(path.join(STATIC, 'index.html'), 'utf8');

class El {
  constructor(tag) {
    this.tagName = String(tag || 'div').toUpperCase(); this.children = []; this.parentNode = null;
    this.dataset = {}; this.style = {}; this.hidden = false; this.open = false; this.className = '';
    this.innerHTML = ''; this.textContent = ''; this.attrs = {}; this.id = '';
    const self = this;
    this.classList = {
      has(c) { return self.className.split(/\s+/).includes(c); },
      toggle(c, on) { const has = this.has(c); const want = on === undefined ? !has : !!on;
        if (want && !has) self.className = `${self.className} ${c}`.trim();
        if (!want && has) self.className = self.className.split(/\s+/).filter((x) => x !== c).join(' ');
        return want; },
      add(c) { this.toggle(c, true); }, remove(c) { this.toggle(c, false); }, contains(c) { return this.has(c); },
    };
  }
  appendChild(c) { return this.insertBefore(c, null); }
  insertBefore(c, ref) {
    if (c.parentNode) c.parentNode.children.splice(c.parentNode.children.indexOf(c), 1);
    const i = ref ? this.children.indexOf(ref) : -1;
    if (i < 0) this.children.push(c); else this.children.splice(i, 0, c);
    c.parentNode = this; return c;
  }
  remove() { if (this.parentNode) this.parentNode.children.splice(this.parentNode.children.indexOf(this), 1); this.parentNode = null; }
  replaceChildren(...k) { this.children.forEach((c) => { c.parentNode = null; }); this.children = []; k.forEach((c) => this.appendChild(c)); }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  addEventListener() {} removeAttribute(k) { delete this.attrs[k]; } append() {} focus() {} observe() {}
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

// This DOM parses no markup, so the cards are painted whole here: how they are patched in place is grid_patch.node.js's.
// `gridHeads` is what renderMachines placed in the grid; this harness sets it the way that render would.
const api = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout',
  'getComputedStyle', 'ResizeObserver', 'localStorage', 'navigator',
  `var selectedCluster = "node-a"; ${src}\n;patch = paint; return { setTimeAxis, renderRequests, requestCounts, rqCellHtml, paintEngines,
    rqToggle, rqOpen, scopeQueue, restQueue, RQ_ROWS, requestRow, LIVE_HEAD, setGrid: (h) => { gridHeads = h; } };`)(
  document, window, () => new Promise(() => {}), { search: '', href: '' }, () => 0, () => 0,
  () => ({}), undefined, window.localStorage, { userAgent: 'node' });
api.setTimeAxis({ config: { probe_interval_s: 5 } });

const strip = (h) => String(h).replace(/<[^>]*>/g, ' ').replace(/&middot;/g, '·').replace(/&amp;/g, '&').replace(/\s+/g, ' ').trim();
let checks = 0;
const ok = (v, m) => { assert.ok(v, m); checks += 1; };
const NOW = 1791016000;
const U = { 'node-a': 'http://a:8100', 'node-b': 'http://b:8100' };
const head = (n) => ({ kind: 'cluster', server: n, url: U[n], live: true, depth_known: true, running: 1, waiting: 0,
  depth_read_at: NOW - 1, history: { depth: [] } });
const view = (n) => ({ name: n, configured: true, state: 'running', boxes: {} });
const row = (id, url, state = 'streaming') => ({ id, backend: url, state, age_s: 1, phase_s: 1, client: `client-${id}` });
const status = (rows, held = 0) => ({ now: NOW, backends: [head('node-a'), head('node-b')],
  servers: { 'node-a': view('node-a'), 'node-b': view('node-b') },
  queue: { inflight: rows, recent: [], counts: { held }, backends: {
    [U['node-a']]: { rows: { streaming: rows.filter((r) => r.backend === U['node-a']).length }, running: 1, waiting: 0 },
    [U['node-b']]: { rows: { streaming: rows.filter((r) => r.backend === U['node-b']).length }, running: 1, waiting: 0 } } } });
const liveIds = (id) => byId(id).children.filter((c) => c.dataset.id).map((c) => c.dataset.id).join();
// the live table's head row is gateway.js `LIVE_HEAD`, the one definition of the columns every copy carries (it stood in
// the slim card's markup until that card moved to /legacy, 2026-12-05)

// ── 1. THE CELL'S QUEUE CARD: one per server, its parts under that server's ids, a real toggle button ──
{
  const h = api.rqCellHtml('node-a');
  ok(/id="requests-live-node-a"/.test(h) && h.includes(api.LIVE_HEAD), 'its live table carries the head row (LIVE_HEAD)');
  ok(/id="requests-counts-node-a"/.test(h) && /id="requests-recent-node-a"/.test(h) && /id="requests-gap-node-a"/.test(h), 'counts, gap, finished fold');
  ok(/<button[^>]*id="requests-toggle-node-a"[^>]*aria-expanded="false"[^>]*aria-controls="requests-scroll-node-a"/.test(h), 'the header toggle: a button, aria-expanded, aria-controls');
  ok(/<button[^>]*id="requests-more-node-a"[^>]*aria-controls="requests-scroll-node-a"/.test(h), 'the "Show all" button opens the same rows');
  ok(/id="requests-scroll-node-a"/.test(h), 'the rows box it controls');
  ok(!/<script/i.test(api.rqCellHtml('<script>x</script>')), 'a server name is escaped');
}

// ── 2. paintEngines: an engine card with its queue under it; the queue is the SAME element across repaints ──
{
  const cell = new El('div');
  api.paintEngines(cell, status([]), [head('node-a')]);
  ok(cell.children.length === 1 && cell.children[0].className === 'bg-engine', 'one engine wrapper');
  const [card, queue] = cell.children[0].children;
  ok(card.className === 'bg-card' && queue.id === 'lb-requests-node-a', `card then queue: ${card.className} ${queue.id}`);
  api.paintEngines(cell, status([]), [head('node-a')]);
  ok(cell.children[0].children[1] === queue, 'a repaint keeps the queue element: a hold on a row survives');
  api.paintEngines(cell, status([]), [head('node-a'), head('node-b')]);
  ok(cell.children.length === 2 && cell.children[1].children[1].id === 'lb-requests-node-b', 'a span cell: one per server');
  api.paintEngines(cell, status([]), []);
  ok(cell.children.length === 0, 'no engine: nothing left');
}

// ── 3. EACH SERVER'S ROWS IN ITS OWN GRID CARD; held and the unplaced in the slim static card ──
{
  api.setGrid([head('node-a'), head('node-b')]);
  api.renderRequests(status([row('r1', U['node-a']), row('r2', U['node-b'])]));
  ok(liveIds('requests-live-node-a') === 'r1' && liveIds('requests-live-node-b') === 'r2', 'each its own');
  ok(byId('lb-requests').hidden, 'nothing held, nothing unplaced: no static card');
  ok(byId('lb-requests-cols').hidden, 'and no requests section');
  api.renderRequests(status([row('r1', U['node-a']), row('r9', 'http://c:8100')], 2));
  ok(!byId('lb-requests').hidden && liveIds('requests-live') === 'r9', `a row of a server not in the grid: ${liveIds('requests-live')}`);
  const rest = strip(byId('requests-counts').innerHTML);
  ok(/2 held/.test(rest) && !/engine/.test(rest), `held counted once, no engine figure claimed: ${rest}`);
  ok(!/held/.test(strip(byId('requests-counts-node-a').innerHTML)), 'a server\'s card does not count turns sent to none');
  ok(/held/i.test(byId('requests-title').textContent), `the slim card's title: ${byId('requests-title').textContent}`);
  api.setGrid([]);
  api.renderRequests(status([row('r1', U['node-a']), row('r2', U['node-b'])]));
  ok(liveIds('requests-live') === 'r1,r2' && byId('requests-title').textContent === 'Requests', 'no server in the grid: the whole queue, as before');
}

// ── 4. FIXED HEIGHT, OPENED ON CLICK — and the open state outlives every repaint ──
{
  api.setGrid([head('node-a'), head('node-b')]);
  const many = ['1', '2', '3', '4', '5'].map((i) => row(`a${i}`, U['node-a']));
  api.renderRequests(status([...many, row('r2', U['node-b'])]));
  const card = byId('lb-requests-node-a');
  ok(card.classList.contains('rq-clipped') && !byId('lb-requests-node-b').classList.contains('rq-clipped'), `more than ${api.RQ_ROWS} rows: clipped`);
  ok(/Show all 5/.test(byId('requests-more-node-a').textContent), `the toggle's words: ${byId('requests-more-node-a').textContent}`);
  ok(byId('requests-toggle-node-a').getAttribute('aria-expanded') === 'false', 'closed');
  api.rqToggle('node-a');
  ok(card.classList.contains('rq-open') && byId('requests-toggle-node-a').getAttribute('aria-expanded') === 'true'
    && byId('requests-more-node-a').getAttribute('aria-expanded') === 'true', 'opened: both buttons say so');
  api.renderRequests(status([...many, row('r2', U['node-b'])]));
  ok(card.classList.contains('rq-open') && /Show fewer/.test(byId('requests-more-node-a').textContent), 'a poll keeps it open');
  ok(api.rqOpen.has('node-a') && !api.rqOpen.has('node-b'), 'kept per server');
  // a cell rebuilt (the grid's rows changed): its new queue element opens from the state, not the DOM
  const cell = new El('div');
  api.paintEngines(cell, status([]), [head('node-a')]);
  ok(cell.children[0].children[1].classList.contains('rq-open'), 'a rebuilt card opens from the state');
  api.rqToggle('node-a');
  ok(!card.classList.contains('rq-open') && !api.rqOpen.has('node-a'), 'closed again');
}

// ── 5. THE COMPACT COUNTS: the row states first, then the gateway's and the engine's figures ──
{
  const q = { inflight: [row('x', 'u'), row('y', 'u', 'queued')], inflight_total: 2, counts: { streaming: 1, queued: 1 },
    engine: { running: 1, waiting: 1, backends: 1 } };
  ok(strip(api.requestCounts(q)).startsWith('gateway 2'), 'the full line as it was');
  ok(strip(api.requestCounts(q, true)).startsWith('1 streaming · 1 queued · gateway 2'), strip(api.requestCounts(q, true)));
}

// ── 5b. THE NARROWEST CARD HAS NO WAIT COLUMN: a queued row's verdict rides on its state cell's hover ──
{
  const h = api.requestRow(row('w', 'u', 'queued'), { wait: 'seats', running: 4, seats: 4 });
  ok(/class="rq-state" title="age [^"]*· waits: seats 4\/4"/.test(h), h.slice(0, 160));
  ok(/<span class="rq-ev"><i>·<\/i>Δ/.test(api.requestRow(Object.assign(row('d', 'u'), { tok_s: 9, deltas: 12 }), null)), 'the events part is its own span');
}

// ── 6. THE STYLESHEET: a fixed collapsed height, the open card shows every row (its cell grows: no inner scroller, the
//    page scrolls under the wheel — tests/page_scroll.node.js), narrow columns drop columns ──
{
  ok(/\.rq-cell \.rq-scroll \{[^}]*height: calc\(/.test(css), 'a fixed collapsed height');
  ok(/\.rq-cell\.rq-open \.rq-scroll \{[^}]*height: auto;[^}]*max-height: none;/.test(css), 'opened: every row, uncapped');
  ok(/\.rq-cell\.rq-clipped:not\(\.rq-open\) \.rq-scroll \{[^}]*mask-image/.test(css), 'clipped rows fade');
  const at = (w) => { const i = css.indexOf(`@container (max-width: ${w}px) { .rq-table {`); return i < 0 ? '' : css.slice(i, css.indexOf('} }', i) + 3); };
  ok(/\.rq-last, \.rq-ttft, \.rq-ev, \.rq-sess \{ display: none; \}/.test(at(620)) && /\.rq-who \{ min-width: 0; overflow: hidden; text-overflow: ellipsis; \}/.test(at(620)) && /repeat\(5, auto\)/.test(at(620)), 'one box\'s column: last byte, ttft, events, session go; the client cuts');
  ok(/\.rq-wait, \.rq-prompt \{ display: none; \}/.test(at(480)) && /repeat\(3, auto\)/.test(at(480)), 'a phone\'s column: wait, prompt go');
  ok(/<span class="rq-wait"/.test(api.LIVE_HEAD) && /<span class="rq-prompt"/.test(api.LIVE_HEAD), 'the head row (LIVE_HEAD) names those columns for the rules');
  ok(/<span class="rq-ttft"/.test(api.LIVE_HEAD), 'the head row (LIVE_HEAD) names the ttft column for the rule');
  // the grid's rows are killed on `/`, which has no slim card (it moved to /legacy): the words are said in the page itself
  ok(/id="requests-kill-say"/.test(html) && !/id="lb-requests"/.test(html), 'the kill words are said on `/`, outside any card');
  const legacy = fs.readFileSync(path.join(STATIC, 'legacy.html'), 'utf8');
  ok(legacy.indexOf('id="requests-kill-say"') < legacy.indexOf('id="lb-requests"'),
    "on /legacy, outside the slim card, which may be hidden");
}
console.log(`ok · ${checks} checks`);
