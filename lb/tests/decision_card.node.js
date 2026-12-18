/* THE DECISION CARD: a decision server's card is drawn from its cluster's declared tile groups
 * (`cluster.tiles`, fleet.py TASK_TILES: queue, prompt, requests) — the queue, the prompt tokens it read per second and
 * the requests it answered per minute, then its totals — and NONE of the LLM tiles (generated, prefill, KV) nor the
 * saturation ceilings, nor the speech ones. Every figure is the engine's own (`throughput.decision`) or "—" with its
 * reason. The board names the task and what a seat holds in words.
 *
 *   node tests/decision_card.node.js      (tests/test_decision_card.py runs this when node exists)
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

// palette.js first: the colours this script computes are read from the style's tokens (tests/palette_env.js).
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

const api = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout',
  'getComputedStyle', 'ResizeObserver', 'localStorage', 'navigator',
  `${src}\n;return { setTimeAxis, serverCard };`)(
  document, window, () => new Promise(() => {}), { search: '', href: '' }, () => 0, () => 0,
  () => ({}), undefined, window.localStorage, { userAgent: 'node' });
// these fixtures' probes are 5 s apart: 90 s of them is 18 columns (gateway.js setTimeAxis)
api.setTimeAxis({ config: { probe_interval_s: 5 } });

const strip = (h) => h.replace(/<[^>]*>/g, ' ').replace(/&middot;/g, '·').replace(/&nbsp;/g, ' ')
  .replace(/\s+/g, ' ').trim();
const labels = (html) => [...html.matchAll(/<span class="t-label">([^<]*)<\/span>/g)].map((m) => m[1]);

const decision = (over) => Object.assign({
  prompt_tok_s: 5120.4, prompt_why: null, prompt_window_s: 60, requests_per_min: 42, requests_why: null, window_s: 300,
  running: 1, waiting: 2, totals: { requests: 1234, prompt_tokens: 9876543 } }, over || {});
const backend = (d) => ({ kind: 'cluster', server: 'dec', url: 'http://dec-node:8000', live: true, running: 1,
  waiting: 2, inflight: 3, depth_known: true, history: { depth: [0, 1, 3] }, throughput: { decision: d } });
const view = (tiles, engine) => ({ configured: true, state: 'running', topology: { tp: 1, boxes: ['gb'], control: 'local' },
  tiles, engine, hardware: 'NVIDIA GB10', desired: { mode: 'cluster', max_num_seqs: 4 } });
const status = (c) => ({ now: 1000, servers: { dec: c }, models: {}, hardware: {} });

const VLLM = { name: 'vllm', label: 'vLLM', tiles: ['queue', 'prompt', 'requests'] };
let html = api.serverCard(status(view(['queue', 'prompt', 'requests'], VLLM)), backend(decision()));
assert.deepStrictEqual(labels(html), ['queue', 'prompt', 'requests']);
const text = strip(html);
for (const want of ['prompt 5,120 tok/s', 'requests 42.0 /min', 'Σ requests 1,234', 'Σ prompt 9,876,543', 'run + wait 1 + 2', 'vLLM']) {
  assert.ok(text.includes(want), `${want} in: ${text}`);
}
for (const llm of ['generated', 'prefill', 'kv', 'audio', 'speed', 'answers']) assert.ok(!labels(html).includes(llm), llm);

// An engine that writes no finished-request counter (llama.cpp): the tile says why, never a zero.
html = api.serverCard(status(view(['queue', 'prompt', 'requests'], VLLM)),
  backend(decision({ requests_per_min: null, requests_why: 'not exposed by this server', totals: { requests: null, prompt_tokens: 50 } })));
assert.ok(strip(html).includes('requests — not exposed'), strip(html));
assert.ok(strip(html).includes('Σ requests —'), strip(html));

// A "—" tile says why IN ITS NOTE, in a few words (they fit the compact grid card and the legacy card, never cut), and
// the whole reason is the note's hover title. The grid cell hides every other note (box_grid.css), never this one.
const notes = (h) => [...h.matchAll(/<div class="t-note"([^>]*)>(.*?)<\/div>/g)].map((m) => ({ attrs: m[1], text: strip(m[2]), why: /t-why/.test(m[2]) }));
for (const [why, short] of [['server down', 'server down'], ['not exposed by this server', 'not exposed'],
  ['scrape failed', 'no /metrics'], ['first sample', 'measuring'], ['no request through the LB yet', 'no request']]) {
  html = api.serverCard(status(view(['queue', 'prompt', 'requests'], VLLM)),
    backend(decision({ prompt_tok_s: null, prompt_why: why, requests_per_min: null, requests_why: why })));
  const n = notes(html);
  assert.strictEqual(n[1].text, short, `${why}: ${JSON.stringify(n[1])}`);
  assert.ok(n[1].why && n[2].why && n[1].text.length <= 12, 'a short word, marked as a reason');
  assert.ok(n[1].attrs.startsWith(' title="') && n[1].attrs.includes(why), `the whole reason in the hover: ${n[1].attrs}`);
}
const boxCss = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'box_grid.css'), 'utf8');
assert.ok(/\.bg-cell\.bg-folded \.t-sub:not\(\.t-why\)/.test(boxCss) && !/bg-folded \.t-sub[,\s]/.test(boxCss.replace(/\.t-sub:not\(\.t-why\)/g, '')),
  'the folded grid cell hides every note but a reason');

// THE QUEUE'S WORDS are the decision's: the engine runs and queues, nothing streams or fills.
const queued = (b) => Object.assign(status(view(['queue', 'prompt', 'requests'], VLLM)),
  { queue: { backends: { [b.url]: { rows: { streaming: 0 }, wait: null, why: null } } } });
html = api.serverCard(queued(backend(decision())), backend(decision()));
const q = notes(html)[0].text;
assert.ok(q.includes('1 running') && q.includes('2 queued') && !/stream|fill/.test(q) && !/stream|fill/.test(notes(html)[0].attrs), q);
// A chat server keeps stream / fill.
html = api.serverCard(Object.assign(status(view(['generated', 'prefill', 'prompt', 'queue', 'kv', 'bandwidth', 'compute', 'saturation'],
  { name: 'vllm', label: 'vLLM', tiles: [] })), { queue: { backends: { 'http://dec-node:8000': { rows: { streaming: 0 }, wait: null, why: null } } } }),
  Object.assign(backend(decision()), { throughput: {} }));
assert.ok(/stream/.test(html) && /fill/.test(html), 'a chat card keeps its words');

// THE STATS ROW WRAPS on a decision card (390 px cut it), the other cards' row keeps its one line.
html = api.serverCard(status(view(['queue', 'prompt', 'requests'], VLLM)), backend(decision()));
assert.ok(/<div class="stats wrap"/.test(html), 'the decision card\'s stats row wraps');
const css = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.css'), 'utf8');
assert.ok(/\.stats\.wrap \{[^}]*height: auto[^}]*white-space: normal/.test(css), 'and the style lets it');

// THE DECISION CARD IS NEVER CLIPPED by its compact grid cell (a phone's width stacks its labels: the tiles ended 23-49 px
// below the cell's fixed height). The card is marked, and a compact cell holding one takes its content's height; a chat
// card keeps the fixed height. (Measured in a browser: tiles below the cell 49 px at 390, 22 at 1280, before.)
html = api.serverCard(status(view(['queue', 'prompt', 'requests'], VLLM)), backend(decision()));
assert.ok(/<article class="card server [^"]*\bdecision\b/.test(html), 'the decision card is marked');
assert.ok(!/<article class="card server [^"]*\bdecision\b/.test(api.serverCard(status(view(['generated', 'prefill', 'prompt', 'queue', 'kv', 'bandwidth', 'compute', 'saturation'],
  { name: 'vllm', label: 'vLLM', tiles: [] })), Object.assign(backend(decision()), { throughput: {} }))), 'a chat card is not');
assert.ok(/\.machine-slot > \.bg-cell\.bg-folded:has\(\.card\.server\.decision\) \{ height: auto; max-height: none; \}/.test(boxCss),
  'a compact cell holding a decision card takes its content\'s height');

// A chat cluster keeps the LLM tiles and never draws the decision ones.
html = api.serverCard(status(view(['generated', 'prefill', 'prompt', 'queue', 'kv', 'bandwidth', 'compute', 'saturation'],
  { name: 'vllm', label: 'vLLM', tiles: [] })), Object.assign(backend(decision()), { throughput: {} }));
assert.ok(labels(html).includes('generated') && !labels(html).includes('requests'), labels(html).join());
console.log('ok');
