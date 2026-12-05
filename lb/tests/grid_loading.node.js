/* A LOADING SERVER'S GRID CELL draws the old column's loading facts (operator 2026-12-05: "improve loading model status,
 * reuse left column in previous version we used to load … keep similar informations about loading model here too").
 *
 * The column below the grid — the Recipe runner and the selected server's card — said what a loading server was doing:
 * the state word, the step strip with the current step marked, the load passes, the head's own trail with its clock,
 * the applier's failure, a failed start's reason whole. gateway.js `gridLoadingHtml` hands the SAME builders
 * (`clusterTrack` / `stepStrip` / `stepFacts` / `rescueNote` / `startupTrail` / `applierLine`) to box_grid.js
 * `bgLoadingHtml` for the server's cell — per server, so the grid's clocks never disturb the selected server's panel.
 *
 * Run: docker run --rm -v "$PWD":/repo:ro -w /repo/lb node:22-slim node tests/grid_loading.node.js */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const STATIC = path.join(__dirname, '..', 'vllm_lb', 'static');
const read = (f) => fs.readFileSync(path.join(STATIC, f), 'utf8');
const el = () => ({ addEventListener() {}, removeAttribute() {}, setAttribute() {}, append() {}, appendChild() {},
  classList: { toggle() {}, add() {}, remove() {} }, style: { setProperty() {} }, hidden: false, innerHTML: '',
  textContent: '', value: '', dataset: {}, querySelectorAll: () => [], querySelector: () => null, children: [],
  focus() {}, observe() {}, closest: () => null, getBoundingClientRect: () => ({}) });
const document = { getElementById: el, createElementNS: el, createElement: el, addEventListener() {},
  querySelectorAll: () => [], querySelector: () => null,
  body: { style: {}, classList: { toggle() {} }, appendChild() {} }, documentElement: { style: {}, classList: { toggle() {} } } };
const window = { addEventListener() {}, innerWidth: 1280, innerHeight: 800, matchMedia: () => ({
  matches: false, addEventListener() {} }), localStorage: { getItem: () => null, setItem() {} } };

const api = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout',
  'getComputedStyle', 'ResizeObserver', 'localStorage', 'navigator', 'addEventListener',
  `${read('fleet_board.js')}\n${read('box_grid.js')}\n${read('gateway.js')}
  ;return { gridLoadingHtml, watch: (c, s) => { startupNow = watchStartup(c, s); return startupNow; },
     panelNow: () => startupNow, startupTrail, applierLine, gridSetupItems };`)(
  document, window, () => new Promise(() => {}), { search: '', href: '' }, () => 0, () => 0,
  () => ({}), undefined, window.localStorage, { userAgent: 'node' }, () => {});

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };

const T0 = 1791666300.0;
const B = { groups: [], recipes: [], load_balancers: [], servers: [] };
const board = (name, phase, extra) => Object.assign({ name, label: null, recipe: null, target: null, control: 'local',
  boxes: ['box-a'], phase: Object.assign({ reason: '', step: null, percent: null }, phase), busy: null, seats: 8,
  removing_at: null, can_stop: true }, extra || {});
const view = (name, state, extra) => Object.assign({ name, configured: true, state, since: T0 - 130, detail: '',
  topology: { tp: 1, boxes: ['box-a'], control: 'local', steps: ['load', 'warm up', 'serve'] }, boxes: {}, loading: {},
  applier: null, rescue: null, freeing: null }, extra || {});
const status = (views) => ({ now: T0, servers: Object.fromEntries(views.map((v) => [v.name, v])), backends: [] });
// the board document is passed as the page passes it (gateway.js `gridCellHtml` reads fbState.B once per cell)
const html = (s, srv) => api.gridLoadingHtml(s, srv, B);

// 1. NOT LOADING → nothing: the engine card or the pill keeps the cell
ok(html(status([view('n', 'running')]), board('n', { name: 'running' })) === '', 'serving: no loading module');
ok(html(status([view('n', 'off')]), board('n', { name: 'off' })) === '', 'stopped: no loading module');

// 2. A START: the strip with the current step, the trail with its clock, the elapsed time
const STEPS = ['starting TensorFold', 'initializing model', 'loading model weights'];
const starting = view('n', 'starting', { loading: { phase: STEPS[2], steps: STEPS } });
const sh = html(status([starting]), board('n', { name: 'starting', step: STEPS[2] }));
ok(/class="steps"/.test(sh) && /class="step current"><i><\/i><span>load</.test(sh), `the strip, load current (${sh})`);
ok(/class="step pending"><i><\/i><span>serve</.test(sh), 'serve still to come');
ok(/class="trail"/.test(sh) && sh.includes('loading model weights') && /trail-step now/.test(sh), "the head's own steps, the last marked");
ok(/for 2 min/.test(sh), 'how long it has been starting (the view\'s since, the LB clock)');

// 3. PER SERVER: a grid cell's clock is its own and never moves the selected server's panel clock
const other = view('m', 'starting', { loading: { phase: 'compile', steps: ['compile'] } });
api.watch(starting, { now: T0 });
const panel = api.panelNow();
html(status([starting, other]), board('m', { name: 'starting' }));
ok(api.panelNow() === panel, "the grid does not overwrite the panel's reading");
const later = html({ now: T0 + 200, servers: { m: other }, backends: [] }, board('m', { name: 'starting' }));
ok(/no new step for at least 3 min 20 s/.test(later), `m's own clock, from when the page first drew it (a floor: it did not see the step arrive) (${later})`);

// 4. A FAILED START: the view's reason WHOLE (the board clamps it to 300 characters), Retry and Unload
const LONG = `rank exited (code 1): ${'x'.repeat(400)} — the end`;
const fv = view('n', 'failed', { detail: LONG });
const fh = html(status([fv]), board('n', { name: 'failed', reason: `${LONG.slice(0, 299)}…` }));
ok(fh.includes('— the end'), 'the whole reason, not the board\'s clamp');
ok(/data-bg="retry"/.test(fh) && /data-bg="stop"/.test(fh), 'Retry and Unload');
ok(/class="step failed"/.test(fh), 'the strip marks where it failed');

// 5. A PROVISIONING JOB that failed while the view says something else: the board's reason, no view clock or steps
const WHY = 'MODELS_DIR /models is not mounted in the gateway: put docker-compose.fetch.yml in COMPOSE_FILE, then Retry';
const jh = html(status([view('q', 'unknown', { detail: 'the node does not answer' })]),
  board('q', { name: 'failed', reason: WHY, done: null, total: null, unit: null }));
ok(jh.includes(WHY) && !jh.includes('the node does not answer'), "the job's reason; the view's unrelated words are not mixed in");
ok(!/for \d/.test(jh), 'no clock: the view times another state');

// 6. A WAIT: the planner's own detail, and the limit the gateway states
const wv = view('w', 'freeing', { detail: 'waiting for box-a memory: 77 GiB free, needs 103 GiB', since: T0 - 60,
  freeing: { since: T0 - 60, deadline: T0 + 540 } });
const wh = html(status([wv]), board('w', { name: 'freeing' }));
ok(wh.includes('77 GiB free, needs 103 GiB'), "the planner's detail");
ok(/for 1 min · limit 10 min/.test(wh), `elapsed and the gateway's limit (${wh})`);

// 7. THE APPLIER'S FAILURE (the old column's `#cluster-applier`), its last log lines with it
const av = view('a', 'failed', { detail: 'up.sh failed', applier: { listening: true, host: 'box-a', heartbeat_age_s: 3,
  applying: null, applied: { id: 9, state: 'up', exit: 1, stderr: 'pull failed\nno space left' }, container: null,
  log_tail: ['line one', 'line two'] } });
const ah = html(status([av]), board('a', { name: 'failed', reason: 'up.sh failed' }));
ok(/up\.sh exit 1/.test(ah) && ah.includes('no space left'), 'the applier\'s refusal in its own words');
ok(/class="cp-log"/.test(ah) && ah.includes('line two'), 'and its last log lines');
const fine = html(status([view('a', 'starting', { applier: { listening: true, host: 'box-a', heartbeat_age_s: 3 } })]),
  board('a', { name: 'starting' }));
ok(!/applier/.test(fine), 'a healthy applier is not drawn in a cell');
const line = api.applierLine(av);
ok(line.bad === true && /up\.sh exit 1/.test(line.html), 'applierLine: the panel and the cell read one builder');

// 8. THE VIEW SPEAKS ONLY FOR ITS OWN STATE: a board phase the view does not hold (it is a tick behind, or another
//    writer's) draws the board's half alone — never last state's detail and strip under this state's word
const behind = html(status([view('b', 'off', { detail: 'intent #7 (down) applied: the node is stopped' })]),
  board('b', { name: 'starting', step: 'loading' }));
ok(!behind.includes('intent #7') && !/class="steps"/.test(behind), `a view a state behind is not drawn (${behind})`);
ok(/data-bg="stop"/.test(behind), 'the board half (Unload) still is');

// 9. THE SETUP ITEMS: the wish's values in the panel's own words (`localText`), the recipe target's tested settings as
//    the default, and what a running engine runs with where that differs
const RB = { groups: [], load_balancers: [], servers: [], recipes: [{ id: 'r', targets: { t1: { span: 1,
  settings: { max_num_seqs: 8, max_model_len: 131072, kv_cache_memory: 42949672960, max_num_batched_tokens: null } } } }] };
const sv = view('k', 'running', { desired: { mode: 'cluster', model: 'm', max_num_seqs: 4, max_model_len: 131072, kv_cache_memory: 42949672960 },
  effective: { max_num_seqs: 4, max_model_len: 65536 } });
const it = api.gridSetupItems(status([sv]), board('k', { name: 'running' }, { recipe: 'r', target: 't1' }), RB);
const by = Object.fromEntries(it.map((x) => [x.key, x]));
ok(by.max_num_seqs.text === '4' && by.max_num_seqs.dflt === '8' && by.max_num_seqs.differ, `seats 4, recipe 8 (${JSON.stringify(by.max_num_seqs)})`);
ok(by.max_model_len.text === '131,072' && !by.max_model_len.differ && by.max_model_len.runs === '65,536', 'context at its default, runs 65,536');
ok(by.kv_cache_memory.text === '40.00 GiB' && !by.kv_cache_memory.differ, 'the KV pool in GiB, the panel\'s words');
ok(by.max_num_batched_tokens.text === 'vLLM default' && !by.max_num_batched_tokens.differ, 'unset on both sides: the engine\'s own, no difference');
ok(!('model' in by) && !('model_choice' in by), 'the model is the badge\'s, not a setup item');
ok(api.gridSetupItems(status([]), board('x', { name: 'running' }), RB) === null, 'no view (a broker lane): no setup');
const pv = view('p', 'off', { topology: { tp: 2, boxes: ['box-a', 'box-b'], control: 'ssh', steps: [] },
  desired: { mode: 'classic', max_num_seqs: 6, max_model_len: 131072, num_speculative_tokens: null } });
const pit = api.gridSetupItems(status([pv]), board('p', { name: 'off' }, { boxes: ['box-a', 'box-b'] }), RB);
ok(pit.some((x) => x.key === 'max_num_seqs' && x.text === '6' && x.dflt == null), "a pair: the pair's fields, no recipe stated");

// 10. THE PRESET BOXES FOLLOW THE SERVER SHOWN (found by this card's audit, 2026-12-05): picking a local node after the
//     pair left the radio boxes on the pair's options and checked value (6 seats, 131,072) over a select holding the
//     node's (8, 262,144) — the editor in a cell read wrong. Each renderer that refills the selects resyncs the boxes.
const gw = read('gateway.js');
const body = (name) => { const i = gw.indexOf(`function ${name}(`); const j = gw.indexOf('\n}\n', i); return gw.slice(i, j); };
['renderClusterSettings', 'renderLocalSettings', 'renderObservedSettings'].forEach((f) =>
  ok(/syncSegments\(\)/.test(body(f)), `${f} resyncs the preset boxes with its selects`));

// 11. AN UNSENT EDIT BELONGS TO ITS SERVER (found by this card's audit, 2026-12-05): seats picked for one server, then
//     another server's Settings opened, showed "1 change: seats 4 → 1" — the first server's edit on the second's Apply.
//     Drawing the editor for another server drops the edits not sent (the fields' `dirty`, the confirm).
const els = new Map();
const pel = (id) => { if (!els.has(id)) els.set(id, Object.assign(el(), { id, dataset: {}, hidden: true, contains: () => false })); return els.get(id); };
const pdoc = Object.assign({}, document, { getElementById: pel, querySelectorAll: () => [] });
const papi = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout',
  'getComputedStyle', 'ResizeObserver', 'localStorage', 'navigator', 'addEventListener',
  `${read('gateway.js')}\n;return { forgetEditsOnSwitch };`)(
  pdoc, window, () => new Promise(() => {}), { search: '', href: '' }, () => 0, () => 0,
  () => ({}), undefined, window.localStorage, { userAgent: 'node' }, () => {});
ok(papi.forgetEditsOnSwitch({ name: 'a' }) === false, 'the first server drawn: nothing to forget');
pel('cluster-seqs').dataset.dirty = '1';
ok(papi.forgetEditsOnSwitch({ name: 'a' }) === false && pel('cluster-seqs').dataset.dirty === '1', 'the same server again: its edit stays');
pel('cluster-util').dataset.dirty = '1';
ok(papi.forgetEditsOnSwitch({ name: 'b' }) === true, 'another server: forgotten');
ok(!pel('cluster-seqs').dataset.dirty && !pel('cluster-util').dataset.dirty, "the pair's and a node's fields alike");
ok(/forgetEditsOnSwitch\(c\)/.test(body('renderCluster')), 'renderCluster asks before it draws the editor');

console.log(`ok — ${checks} checks`);
