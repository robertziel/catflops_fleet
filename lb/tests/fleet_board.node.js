/* THE FLEET BOARD's logic (vllm_lb/static/fleet_board.js), with no DOM: the pure half takes GET /lb/board, this tab's
 * view and a text measure, and returns geometry or markup; the actions are the API's own routes.
 *
 *   1. a pill's state is a mark AND a figure (never colour alone): serving busy/seats or "not used", starting n%,
 *      the waiting words, off, failed with its reason, a pending removal's countdown;
 *   2. a server on two boxes is ONE pill spanning both, in the same row of each; one free row is kept, so placing a
 *      model never moves the board;
 *   3. the tab order is the reading order: load balancers, the gateway and its servers, each box then its servers;
 *   4. placing: a lit box gets a slot ("+ run here" / "+ run across both boxes"), a box it cannot use states the
 *      document's reason in its slot row; other tasks' load balancers dim; pills are inert;
 *   5. "Start 2" is ONE POST with `placements` and the load balancer chosen before it (a name, or null);
 *   6. the bar: Start n, "answers on" with "nothing yet" and "+ new load balancer", the span switch only when a
 *      recipe has both; idle: Undo for a pending removal, Retry for a failed server;
 *   7. details: Stop and Remove apart; Start for a stopped one; Undo while removing; a server the gateway cannot stop
 *      says why and offers neither; a load balancer's order moves; an empty one is refused-until-added and deletable;
 *      a box not answering says so with the document's reason; a missing fact is named, never a number;
 *   8. the picker: grey rows are not choosable and carry the document's reason;
 *   9. every write is the route it names; a refused read leaves no picture (B null, the reason kept);
 *  10. words are escaped;
 *  11. replicas: servers of ONE model ref (any box) are one model — a ×n only for the ones the gateway routes a request
 *      naming it to (on any load balancer, serving), every replica in its details with why one takes no requests;
 *      a drop with two or more load balancers of its task asks which one before Start (the API never picks).
 *
 *   docker run --rm -v "$PWD/lb":/lb:ro -w /lb node:22-slim node tests/fleet_board.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const src = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'fleet_board.js'), 'utf8');
const calls = [];
let answers = [];
const fetchImpl = (url, opts) => {
  calls.push([(opts || {}).method || 'GET', url, (opts || {}).body ? JSON.parse(opts.body) : null]);
  // the board's own read answers the test's document unless an answer is queued for it
  const a = answers.shift() || { ok: true, status: 200, body: url === '/lb/board' ? doc() : {} };
  return Promise.resolve({ ok: a.ok, status: a.status, json: async () => a.body });
};
const document = { getElementById: () => null, querySelector: () => null };
const tabs = [];
const fb = new Function('document', 'fetch', 'selectTab', 'setTimeout', 'clearTimeout', `${src}
;return { fbPhase, fbLayout, fbSvg, fbBarHtml, fbPopHtml, fbPickerHtml, fbStartBody, fbNewLbName, fbSummary, fbVerdicts,
  fbFreshUi, fbAct, fbChange, fbGo, fbRefresh, fbState, fbKey, fbSpans, fbEscape, fbPick, fbFit, FB_RH,
  fbDockFacts, fbDockHtml, fbDockPill, fbDockBusy, fbLive, fbSayHtml, fbSay, fbSayPaint, fbModalClosed, fbDockFits, fbDockOpenH,
  fbTask, FB_SEAT_WORDS, fbTileLine, fbFigW };`)(
  document, fetchImpl, (n, f) => tabs.push([n, f]), () => 0, () => {});

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };
const eq = (a, b, msg) => { assert.deepStrictEqual(a, b, msg); checks += 1; };
const tw = (t, wt, sz) => String(t).length * (sz || 11.5) * 0.55;
const settle = () => new Promise((r) => setImmediate(r));
const NOW = 1000;

const box = (name, extra) => Object.assign({ name, label: `${name}-label`, kind_label: 'Test card', memory_gib: 100, used_gib: 40,
  reachable: true, setup: 'ready', setup_reason: '', storage: null }, extra || {});
const srv = (name, boxes, lb, phase, extra) => Object.assign({ name, label: null, recipe: null, target: null, control: 'ssh',
  boxes, group: boxes.length > 1 ? 'pair' : 'g', load_balancer: lb, phase: Object.assign({ reason: '', step: null, percent: null }, phase),
  model_id: `m-${name}`, model: 'Model M', port: null, task: 'chat', memory_gib: null, busy: null, seats: 8, removing_at: null,
  can_stop: true, can_remove: true }, extra || {});
const place = (group, boxes, target, span, extra) => Object.assign({ group, boxes, target, span, port: 8000, lit: true,
  reason: '', blockers: [], alerts: [], provision: [], memory_gib: Object.fromEntries(boxes.map((b) => [b, 20])), memory_reason: '' }, extra || {});
const doc = () => ({
  gateway: 'gw',
  groups: [
    { name: 'pair', link: 'fast', root: false, boxes: [box('box-a'), box('box-b', { used_gib: 90 })] },
    { name: 'gw', link: null, root: true, boxes: [box('gw', { memory_gib: null, used_gib: null, reachable: false, reachable_reason: 'no hardware sample heard from gw' })] },
  ],
  recipes: [
    { id: 'wide', name: 'wide', model: 'Wide Model', task: 'chat', size_gib: 116, lit: true, reason: '',
      placements: [place('pair', ['box-a', 'box-b'], '2x-t', 2)],
      blocked: [{ target: '2x-t', boxes: ['gw'], span: 2, reason: 'needs 2 linked boxes' }] },
    { id: 'small', name: 'small', model: 'Small Model', task: 'chat', size_gib: 28, lit: true, reason: '',
      placements: [place('pair', ['box-a'], '1x-t', 1), place('pair', ['box-b'], '1x-t', 1)],
      blocked: [{ target: '1x-t', boxes: ['gw'], span: 1, reason: 'not tested on this kind of box' }] },
    { id: 'both', name: 'both', model: 'Both Ways', task: 'chat', size_gib: 80, lit: true, reason: '',
      placements: [place('pair', ['box-a', 'box-b'], '2x-t', 2), place('pair', ['box-a'], '1x-t', 1)],
      blocked: [{ target: '1x-t', boxes: ['box-b'], span: 1, reason: 'needs 80 GB · 10 GB free' }, { target: '2x-t', boxes: ['gw'], span: 2, reason: 'needs 2 linked boxes' }] },
    { id: 'grey', name: 'grey', model: 'Grey Model', task: 'chat', size_gib: 96, lit: false, reason: 'not available to install yet: no image pin', kind: 'image_pin',
      placements: [], blocked: [{ target: '2x-t', boxes: ['box-a', 'box-b'], span: 2, reason: 'not available to install yet: no image pin', kind: 'image_pin' }] },
    { id: 'ears', name: 'ears', model: 'Ears', task: 'transcription', size_gib: 3, lit: true, reason: '',
      placements: [place('pair', ['box-a'], '1x-t', 1)], blocked: [] },
  ],
  load_balancers: [
    { name: 'chat', task: 'chat', default: true, names: [], loose: ['s1', 'big'], servers: ['s1', 'big', 'gui'] },
    { name: 'transcription', task: 'transcription', default: true, names: [], loose: [], servers: [] },
  ],
  servers: [
    srv('big', ['box-a', 'box-b'], 'chat', { name: 'off' }),
    srv('s1', ['box-a'], 'chat', { name: 'running' }, { busy: 3 }),
    srv('s2', ['box-b'], null, { name: 'starting', step: 'loading model weights', percent: 34.4 }),
    srv('gui', ['gw'], 'chat', { name: 'unknown' }),
    srv('stt', ['gw'], null, { name: 'idle' }, { control: 'broker', can_stop: false, can_remove: false,
      stop_reason: 'started by the broker', remove_reason: 'started by the broker', task: 'transcription' }),
  ],
});

// ── 1. a pill's state ──────────────────────────────────────────────────────────────────────────────────────
{
  const B = doc();
  const s = (n) => B.servers.find((x) => x.name === n);
  let p = fb.fbPhase(s('s1'), NOW);
  eq([p.cls, p.mark, p.figure], ['serving', 'ok', '3/8'], 'serving: busy of seats');
  p = fb.fbPhase(Object.assign({}, s('s1'), { load_balancer: null }), NOW);
  eq(p.figure, 'not used', 'serving behind no load balancer: not used');
  p = fb.fbPhase(Object.assign({}, s('s1'), { busy: null }), NOW);
  eq(p.figure, '–/8', 'no load reported: a dash, never a 0');
  ok(/no load reported yet/.test(p.text), p.text);
  p = fb.fbPhase(s('s2'), NOW);
  eq([p.cls, p.mark, p.figure, p.progress], ['busy', 'spin', '34%', 0.34], 'starting: the counted percent');
  ok(p.text.includes('loading model weights'), 'the step in its words');
  p = fb.fbPhase(srv('x', ['box-a'], null, { name: 'starting' }), NOW);
  eq([p.figure, p.progress], ['loading', null], 'no count: no percent');
  p = fb.fbPhase(srv('x', ['box-a'], null, { name: 'freeing', reason: 'waiting for 12 GB' }), NOW);
  eq([p.cls, p.mark, p.figure], ['busy', 'wait', 'freeing'], 'a waiting state in its own word');
  ok(p.text === 'freeing: waiting for 12 GB', p.text);
  p = fb.fbPhase(s('big'), NOW);
  eq([p.cls, p.mark, p.figure], ['stopped', 'off', 'off'], 'off: hollow');
  p = fb.fbPhase(srv('x', ['box-a'], null, { name: 'failed', reason: 'not enough free memory' }), NOW);
  eq([p.cls, p.mark, p.figure, p.text], ['failed', 'bad', 'failed', 'failed: not enough free memory'], 'failed: its reason');
  p = fb.fbPhase(s('gui'), NOW);
  eq([p.cls, p.figure], ['unknown', 'unknown'], 'a state not known to the board: its own word, a neutral mark');
  p = fb.fbPhase(srv('x', ['box-a'], null, { name: 'downloading', reason: 'downloading Wide 34%', done: 39.4e9, total: 116e9, unit: 'B' }), NOW);
  eq([p.cls, p.mark, p.figure, p.progress], ['busy', 'spin', '34%', 0.34], 'provisioning: downloading n%, the pill fills');
  eq(p.text, 'downloading Wide 34%', '…in the provisioner\'s words');
  p = fb.fbPhase(srv('x', ['box-a'], null, { name: 'copying', reason: 'copying Wide to box-b', done: null, total: null }), NOW);
  eq([p.cls, p.figure, p.progress], ['busy', 'copying', null], 'no count yet: the word, no fill');
  p = fb.fbPhase(srv('x', ['box-a'], null, { name: 'sending', reason: 'sending the image to box-b 3/9 GiB', done: 3, total: 9, unit: 'GiB' }), NOW);
  eq([p.cls, p.figure, p.text], ['busy', '33%', 'sending the image to box-b 3/9 GiB'], 'a step kind the board never heard of: drawn from its fields alone');
  p = fb.fbPhase(srv('x', ['box-a'], null, { name: 'failed', reason: 'the fetch failed: 404', done: null, total: null }), NOW);
  eq([p.cls, p.text], ['failed', 'failed: the fetch failed: 404'], 'a failed job: red, its reason');
  // the image step's own phases (provision.py / images.py, payload {name, reason, done, total, unit}): no table of
  // names — a job phase with a count fills, any other shows its own word and sentence, at work (spin), never "waiting"
  for (const [ph, fig, pc] of [
    [{ name: 'preparing', reason: 'preparing box-a · 3 min', done: null, total: null, unit: null }, 'preparing', null],
    [{ name: 'storing', reason: 'storing the image in box-a\'s images store · 1 min', done: null, total: null, unit: null }, 'storing', null],
    [{ name: 'loading', reason: 'loading the image into box-a from its images store', done: null, total: null, unit: null }, 'loading', null],
    [{ name: 'sending', reason: 'sending the image to box-b 4.5/18.0 GiB', done: 4.5 * 2 ** 30, total: 18 * 2 ** 30, unit: 'bytes' }, '25%', 0.25],
    [{ name: 'checking', reason: 'checking the image on box-a, box-b', done: null, total: null, unit: null }, 'checking', null],
    [{ name: 'starting', reason: 'every checkpoint and the image are on its boxes: starting', done: null, total: null, unit: null }, 'starting', null],
    [{ name: 'a step added later', reason: 'its own sentence', done: null, total: null, unit: null }, 'a step added later', null],
  ]) {
    p = fb.fbPhase(srv('x', ['box-a'], null, ph), NOW);
    eq([p.cls, p.mark, p.figure, p.text, p.progress], ['busy', 'spin', fig, ph.reason, pc], `job phase ${ph.name}: its own word and sentence`);
    ok(!/waiting/.test(p.figure + p.word + p.text), `job phase ${ph.name}: never "waiting"`);
  }
  p = fb.fbPhase(Object.assign({}, s('s1'), { removing_at: NOW + 7.2 }), NOW);
  eq([p.cls, p.figure], ['removing', '8 s'], 'a pending removal counts down');
}

// ── 2. layout ──────────────────────────────────────────────────────────────────────────────────────────────
{
  const B = doc();
  const ui = fb.fbFreshUi();
  const L = fb.fbLayout(B, ui, 400, tw);
  const a = L.box['box-a'];
  const b = L.box['box-b'];
  const big = L.sv.big;
  ok(big.x >= a.x && big.x < a.x + a.w && big.x + big.w > b.x && big.x + big.w <= b.x + b.w, 'one pill spans both boxes');
  eq(L.sv.s1.y, big.y + fb.FB_RH, 'its next server takes the next row in box-a');
  eq(L.sv.s2.y, big.y + fb.FB_RH, '…and in box-b: the spanning pill holds row 0 of both');
  ok(L.sv.gui.strip && L.sv.stt.strip, "the gateway's servers sit in its strip");
  ok(!L.box.gw, 'the gateway is the strip, not a box');
  const placing = Object.assign(fb.fbFreshUi(), { mode: 'placing', recipe: 'small', n: 1 });
  const P = fb.fbLayout(B, placing, 400, tw);
  eq(P.H, L.H, 'one free row is kept: placing a model never moves the board');
  eq(P.ghosts.map((g) => g.p.boxes.join('+')), ['box-a', 'box-b'], 'a slot in each lit box');
  eq(P.strip.why, 'not tested on this kind of box', "the gateway states why it cannot run it");
  const wide = fb.fbLayout(B, Object.assign(fb.fbFreshUi(), { mode: 'placing', recipe: 'wide', n: 2 }), 400, tw);
  eq(wide.ghosts.length, 1, 'a two-box model: one slot');
  ok(wide.ghosts[0].x < a.x + a.w && wide.ghosts[0].x + wide.ghosts[0].w > b.x, '…spanning both boxes');
  const both = fb.fbLayout(B, Object.assign(fb.fbFreshUi(), { mode: 'placing', recipe: 'both', n: 1 }), 400, tw);
  eq(both.ghosts.map((g) => g.p.boxes[0]), ['box-a'], 'span 1: only box-a fits');
  eq(both.whys.map((w) => w.b.reason), ['needs 80 GB · 10 GB free'], "box-b's reason sits in its slot row");
  eq(fb.fbSpans(B.recipes[2]), [2, 1], 'the spans a recipe can start at, widest first');
  // a grey box shows its cause's short label on the board, the whole reason in its details
  const kb = doc();
  kb.recipes[1].blocked[0].kind = 'no_fit';
  const KP = fb.fbLayout(kb, placing, 400, tw);
  eq(KP.strip.why, 'needs other boxes', "a known kind: its label on the board, not the sentence cut short");
  const ksvg = fb.fbSvg(kb, placing, KP, tw, NOW);
  ok(ksvg.includes('needs other boxes') && !ksvg.includes('· not tested on'), '…in the SVG too');
  ok(ksvg.includes('aria-label="gw: cannot run Small Model — not tested on this kind of box'), '…the whole sentence for a screen reader');
  const kpop = fb.fbPopHtml(kb, Object.assign({}, placing, { pop: { kind: 'box', id: 'gw' } }), NOW);
  ok(kpop.includes('<p class="fb-note fb-not-here"><b>Small Model</b> cannot run here — not tested on this kind of box</p>'),
    "a grey box's details: the whole reason, readable");
  const lpop = fb.fbPopHtml(kb, Object.assign({}, placing, { pop: { kind: 'box', id: 'box-a' } }), NOW);
  ok(!lpop.includes('fb-not-here'), 'a lit box: no such note');
  ok(!/font-size="1[01](\.5)?"/.test(ksvg), 'no SVG text set under 12 px');
}

// ── 3. reading order, 10. escaping ─────────────────────────────────────────────────────────────────────────
{
  const B = doc();
  const ui = fb.fbFreshUi();
  const L = fb.fbLayout(B, ui, 400, tw);
  const svg = fb.fbSvg(B, ui, L, tw, NOW);
  const order = [...svg.matchAll(/<g class="[^"]*" data-kind="([a-z]+)" data-id="([^"]*)"[^>]*tabindex="0"/g)].map((m) => `${m[1]}:${m[2]}`);
  eq(order, ['lb:chat', 'lb:transcription', 'box:gw', 'server:gui', 'server:stt', 'box:box-a', 'server:big', 'server:s1',
    'link:pair', 'box:box-b', 'server:s2'], 'tab order = reading order');
  ok(/aria-label="Server big, Model M, stopped, on box-a and box-b, answers on chat\. Details"/.test(svg), 'a full-sentence label');
  ok(/aria-label="gw, Test card, not answering \(no hardware sample heard from gw\), runs the load balancers\. Details"/.test(svg), 'a box not answering says so');
  ok(svg.includes('>not answering</text>') && svg.includes('fb-down'), "its figure is replaced by 'not answering'");
  // Phase A F10: a box whose setup did not pass says so ON its tile — the state as its figure, the refusal on hover and
  // in its label — before "not answering" (the setup refusal is what to fix)
  const su = doc();
  su.groups[0].boxes[0] = box('box-a', { setup: 'incomplete', reachable: false, reachable_reason: 'no hardware sample heard from box-a',
    setup_reason: 'storage: missing on the box: ~/imgs (boxes.box-a.storage)' });
  const ssvg = fb.fbSvg(su, ui, fb.fbLayout(su, ui, 400, tw), tw, NOW);
  ok(ssvg.includes('>not set up</text>') && /class="fb-t-fig fb-t-bad"[^>]*>not set up</.test(ssvg), 'the tile says its setup did not pass');
  ok(ssvg.includes('<title>setup incomplete — storage: missing on the box: ~/imgs (boxes.box-a.storage)</title>'), 'the refusal on hover');
  // QA r31: the <title> belongs to the box's OWN tile group — its mark (data-kind="box", the group the pointer is over
  // on the tile's name row and figure) — as its first child, so a hover over the tile shows it; and on the visible face
  // too, so whoever inspects the tile's drawing finds the same words there
  const tileMark = (svgText, id) => (svgText.match(new RegExp(`<g class="fb-mark[^"]*" data-kind="box" data-id="${id}"[^>]*>([\\s\\S]*?)</g>`)) || [])[1] || '';
  ok(tileMark(ssvg, 'box-a').startsWith('<title>setup incomplete — storage: missing on the box: ~/imgs (boxes.box-a.storage)</title>'),
    "the box's tile group carries the refusal as its <title>");
  ok(!tileMark(ssvg, 'box-b').includes('<title>'), 'a set-up box\'s tile has no setup title');
  const faces = [...ssvg.matchAll(/<g class="fb-face fb-boxface[^"]*">\s*(<title>[^<]*<\/title>)?/g)].map((m) => m[1] || '');
  ok(faces.includes('<title>setup incomplete — storage: missing on the box: ~/imgs (boxes.box-a.storage)</title>'),
    "the box's visible face carries it too: a hover anywhere on the tile, between its pills included, shows it");
  eq(faces.filter(Boolean).length, 1, 'only the box that is not set up');
  // …and the gateway's own box: its strip face carries the same <title> when it is not set up, none when it is
  const stripTitle = (svgText) => ((svgText.match(/<g class="fb-face fb-strip[^"]*">\s*(<title>[^<]*<\/title>)?/) || [])[1] || '');
  const sg = doc();
  sg.groups[0].boxes[0] = box('gw', { memory_gib: null, used_gib: null, setup: 'incomplete', setup_reason: 'docker: not installed' });
  eq(stripTitle(fb.fbSvg(sg, ui, fb.fbLayout(sg, ui, 400, tw), tw, NOW)), '<title>setup incomplete — docker: not installed</title>',
    "a gateway box that is not set up: its strip face carries the refusal");
  eq(stripTitle(svg), '', 'a set-up gateway\'s strip face has no setup title');
  ok(/<g class="fb-face fb-strip/.test(svg), 'the strip face is there to carry it');
  ok(/aria-label="box-a, Test card, setup incomplete \(storage: missing on the box: ~\/imgs \(boxes\.box-a\.storage\)\), not answering/.test(ssvg),
    'and in its label');
  ok(svg.includes('>not answering</text>') && !svg.includes('>setup ready</text>'), 'a ready box shows no setup word');
  // Operator's naming (2026-12-04): the FLEET is every box; a CLUSTER is a group of boxes in it (a box_group).
  ok(svg.includes('text-anchor="end">cluster pair · linked</text>'), 'a box group\'s band says "cluster <name>", "· linked" when linked');
  ok(!svg.includes('linked boxes</text>'), '…never "<name> · linked boxes"');
  // …and the names, swapped without moving anything (operator: "swap abstraction names, not abstraction itself"): the
  // section of every box is titled Fleet, the board — its own tile under the server tabs — Cluster.
  const page = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'index.html'), 'utf8');
  const section = page.slice(page.indexOf('<details id="cluster-section"'), page.indexOf('</details>', page.indexOf('<details id="cluster-section"')));
  ok(section.includes('<summary><h2>Fleet</h2></summary>') && !section.includes('fleet-board'), 'the boxes\' section: Fleet, the board not in it');
  // THE DOCK RE-MEASURES WHEN THE GRID REPAINTS (UX audit 2026-12-22): a row head's lines arrive inside the heads column
  // after the dock measured it empty — no child of the grid added, no size changed — so the painter says so itself.
  {
    const gw = require('fs').readFileSync(require('path').join(__dirname, '..', 'vllm_lb', 'static', 'gateway.js'), 'utf8');
    const painter = gw.slice(gw.indexOf('function renderMachines('), gw.indexOf('function paintMachine('));
    ok(painter.length > 0 && /if \(typeof fbDockSchedule === 'function'\) fbDockSchedule\(\);\n\}\s*(\/\*\*[\s\S]*)?$/.test(painter.trimEnd() + '\n'),
      'the grid\'s painter ends by scheduling the dock\'s room check');
  }
  // Re-pointed (operator 2026-12-05: "make it small … position fixed bottom left, allow click to open full size modal"):
  // the board is no longer a tile under the server tabs — it lives in its modal, opened from the dock; still titled Cluster.
  const modal = page.slice(page.indexOf('<dialog id="fb-modal"'), page.indexOf('</dialog>', page.indexOf('<dialog id="fb-modal"')));
  ok(modal.includes('id="fleet-board"') && page.includes('<header class="fb-head"><h2 id="fb-title">Cluster</h2>'),
    'the board: in its modal, titled Cluster');
  ok(page.indexOf('</main>') < page.indexOf('<dialog id="fb-modal"') && page.indexOf('</main>') < page.indexOf('id="fb-dock"'),
    'the dock and the modal are the page\'s, outside every layout tile');
  ok(svg.includes('fb-st-busy') && svg.includes('class="fb-prog"'), 'a counted start fills its pill');
  ok(svg.includes('>34%</text>'), 'and shows its percent');
  ok(svg.includes('fb-unused') === false, 's2 is starting, not serving: no "not used" yet');
  ok(/class="fb-meter fb-hot"/.test(svg), 'a box above 85 % wears the warn meter');
  const evil = doc();
  evil.servers[1].label = '<img src=x onerror=alert(1)>';
  evil.groups[0].name = '"><script>';
  const e = fb.fbSvg(evil, ui, fb.fbLayout(evil, ui, 400, tw), tw, NOW);
  ok(!e.includes('<img') && !e.includes('<script>'), 'words are escaped');
}

// ── 4. placing on the network ──────────────────────────────────────────────────────────────────────────────
{
  const B = doc();
  const ui = Object.assign(fb.fbFreshUi(), { mode: 'placing', recipe: 'small', n: 1, lb: 'chat' });
  ui.picks.add(fb.fbKey(B.recipes[1].placements[0]));
  const svg = fb.fbSvg(B, ui, fb.fbLayout(B, ui, 400, tw), tw, NOW);
  ok(/class="fb-lbp fb-lit fb-chosen"[^>]*data-id="chat"/.test(svg), 'the chosen load balancer is lit and marked');
  ok(/class="fb-lbp fb-dim"[^>]*data-id="transcription"/.test(svg), "another task's load balancer dims");
  ok(svg.includes('✓ Small Model') && svg.includes('+ run here'), 'the chosen slot names the model; the other invites');
  ok(svg.includes('fb-wire fb-preview'), 'a dashed wire previews the connection');
  ok(/data-kind="server" data-id="s1"[^>]*pointer-events="none"/.test(svg), 'existing pills are inert while placing');
  ok(/aria-label="box-b: Small Model can run here\. Choose"/.test(svg), 'a lit box says it can run here');
  const g = Object.assign(fb.fbFreshUi(), { mode: 'placing', recipe: 'both', n: 1 });
  const s2 = fb.fbSvg(B, g, fb.fbLayout(B, g, 400, tw), tw, NOW);
  ok(/aria-label="box-b: cannot run Both Ways — needs 80 GB · 10 GB free"/.test(s2), "an unlit box's reason, in full");
  ok(s2.includes('fb-boxface fb-off'), 'its outline is dashed');
}

// ── 5. Start is one POST ───────────────────────────────────────────────────────────────────────────────────
{
  const B = doc();
  const ui = Object.assign(fb.fbFreshUi(), { mode: 'placing', recipe: 'small', n: 1, lb: null });
  B.recipes[1].placements.forEach((p) => ui.picks.add(fb.fbKey(p)));
  eq(fb.fbStartBody(B, ui), { recipe: 'small', placements: [{ group: 'pair', box: 'box-a', target: '1x-t' }, { group: 'pair', box: 'box-b', target: '1x-t' }],
    load_balancer: null }, 'two boxes chosen: two servers, one POST; "nothing yet" is null');
  const w = Object.assign(fb.fbFreshUi(), { mode: 'placing', recipe: 'wide', n: 2, lb: 'chat' });
  w.picks.add(fb.fbKey(B.recipes[0].placements[0]));
  eq(fb.fbStartBody(B, w), { recipe: 'wide', placements: [{ group: 'pair', target: '2x-t' }], load_balancer: 'chat' },
    'a two-box place names its group, not a box');
  eq(fb.fbNewLbName(B, 'chat'), 'chat-2', 'a new load balancer is named past the names taken');
  eq(fb.fbNewLbName(B, 'embedding'), 'embedding', '…its task word when free');
}

// ── 6. the bar ─────────────────────────────────────────────────────────────────────────────────────────────
{
  const B = doc();
  const ui = Object.assign(fb.fbFreshUi(), { mode: 'placing', recipe: 'small', n: 1, lb: 'chat' });
  let h = fb.fbBarHtml(B, ui, NOW);
  ok(/data-act="go" disabled/.test(h) && h.includes('tap a lit box, or two'), 'nothing chosen: Start waits, the bar says what to tap');
  ok(!h.includes('fb-seg'), 'one span: no switch');
  B.recipes[1].placements.forEach((p) => ui.picks.add(fb.fbKey(p)));
  h = fb.fbBarHtml(B, ui, NOW);
  ok(h.includes('>Start 2</button>') && h.includes('<b>2 servers</b>: box-a, box-b'), 'two chosen: Start 2, read back first');
  ok(h.includes('<option value="chat" selected>') && h.includes('>nothing yet</option>') && h.includes('<option value="+">+ new load balancer</option>'),
    'answers on: its task\'s load balancers, nothing yet, + new');
  ok(!h.includes('value="transcription"'), "another task's load balancer is not offered");
  const m = Object.assign(fb.fbFreshUi(), { mode: 'placing', recipe: 'both', n: 2 });
  h = fb.fbBarHtml(B, m, NOW);
  ok(h.includes('Across 2 boxes') && h.includes('1 box each') && /data-v="2" aria-pressed="true"/.test(h), 'two spans: the switch');
  const prov = doc();
  prov.recipes[0].placements[0].provision = [{ what: 'download', box: 'box-a', bytes: 116e9 }];
  const pu = Object.assign(fb.fbFreshUi(), { mode: 'placing', recipe: 'wide', n: 2 });
  pu.picks.add(fb.fbKey(prov.recipes[0].placements[0]));
  ok(fb.fbBarHtml(prov, pu, NOW).includes('first: download on box-a (116 GB)'), 'what a place needs first, in the document\'s words');
  // Phase A F2: a copy already in the head's store is VERIFIED there — the bar says verify, and no GB to download
  prov.recipes[0].placements[0].provision = [{ phase: 'verify', what: 'weights', box: 'box-a', bytes: null }];
  let pv = fb.fbBarHtml(prov, pu, NOW);
  ok(pv.includes('first: verify weights on box-a') && !/GB\)/.test(pv), 'a verify in place is said as a verify, no download size');
  // Phase A F5: a send that replaces another build of the tag on a box says so, both ids, before Start
  prov.recipes[0].placements[0].provision = [{ phase: 'send', what: 'image', box: 'box-b', bytes: 21e9, replaces: 'sha256:bb',
    replaces_said: 'box-b holds another build of img:v1 (sha256:bbbbbbbbbbbb) — replaced by box-a\'s (sha256:aaaaaaaaaaaa)' }];
  pv = fb.fbBarHtml(prov, pu, NOW);
  ok(pv.includes('first: send image on box-b (21 GB)') && pv.includes('box-b holds another build of img:v1 (sha256:bbbbbbbbbbbb) — replaced by box-a&#39;s (sha256:aaaaaaaaaaaa)'),
    'a send that replaces a build names it in the bar');
  const idle = fb.fbFreshUi();
  ok(fb.fbBarHtml(B, idle, NOW).includes('loading model weights'), 'idle: the bar follows a server in progress');
  const rm = doc();
  rm.servers[1].removing_at = NOW + 9;
  h = fb.fbBarHtml(rm, idle, NOW);
  ok(h.includes('data-act="keep" data-id="s1"') && h.includes('>Undo</button>'), 'a pending removal: Undo');
  const fl = doc();
  fl.servers[2].phase = { name: 'failed', reason: 'no room', step: null, percent: null };
  h = fb.fbBarHtml(fl, idle, NOW);
  ok(h.includes('fb-bad') && h.includes('data-act="retry" data-id="s2"'), 'a failed server: red, Retry');
  const calm = doc();
  calm.servers.splice(2, 1);
  ok(fb.fbBarHtml(calm, idle, NOW).includes('Tap anything for details'), 'nothing happening: the hint');
  ok(fb.fbBarHtml(calm, idle, NOW).includes('“Add recipe” shows where it fits'), 'the hint names the button: Add recipe');
  ok(fb.fbBarHtml(calm, Object.assign(fb.fbFreshUi(), { toast: { text: 'box-a no longer has room', bad: true } }), NOW)
    .includes('<span class="fb-msg fb-bad">box-a no longer has room</span>'), 'a refusal verbatim, in red');
  eq(fb.fbSummary(B), '3 boxes · 1 of 5 servers on · 2 load balancers', 'the header figures (the gateway is a box)');
}

// ── 7. details ─────────────────────────────────────────────────────────────────────────────────────────────
{
  const B = doc();
  const pop = (kind, id, b = B) => fb.fbPopHtml(b, Object.assign(fb.fbFreshUi(), { pop: { kind, id } }), NOW);
  let h = pop('server', 'big');
  ok(h.includes('data-act="start"') && h.includes('data-act="remove"') && !h.includes('data-act="stop"'), 'stopped: Start and Remove, no Stop');
  ok(h.includes('(one server on two boxes)'), 'it runs on two boxes as one');
  h = pop('server', 's1');
  ok(h.includes('data-act="stop"') && h.includes('data-act="remove"') && !h.includes('data-act="start"'), 'serving: Stop and Remove apart');
  ok(h.includes('<option value="chat" selected>') && h.includes('nothing — not used'), 'answers on: its load balancer, or nothing');
  ok(h.includes('<dt>Uses</dt><dd>not estimated yet</dd>'), 'a missing estimate is named, never a number');
  ok(h.includes('data-act="charts"'), 'its charts and settings are one tap away');
  h = pop('server', 'stt');
  ok(h.includes('started by the broker') && !h.includes('data-act="stop"') && !h.includes('data-act="remove"'), 'not ours: why, and neither');
  ok(!h.includes('data-act="label"'), '…and no rename');
  const split = doc();
  Object.assign(split.servers[1], { can_remove: false, remove_reason: 'written in the fleet file by hand: delete it there' });
  h = pop('server', 's1', split);
  ok(h.includes('data-act="stop"') && !h.includes('data-act="remove"') && h.includes('written in the fleet file by hand: delete it there'),
    'can stop, cannot remove: Stop, and the remove reason in its own words');
  const nostop = doc();
  Object.assign(nostop.servers[1], { can_stop: false, stop_reason: 'its switch is held by the broker' });
  h = pop('server', 's1', nostop);
  ok(!h.includes('data-act="stop"') && h.includes('data-act="remove"') && h.includes('its switch is held by the broker'),
    'cannot stop, can remove: Remove, and the stop reason');
  ok((pop('server', 'stt').match(/started by the broker/g) || []).length === 1, 'one reason for both is said once');
  const rm = doc();
  rm.servers[1].removing_at = NOW + 5;
  h = pop('server', 's1', rm);
  ok(h.includes('Undo remove') && !h.includes('data-act="stop"'), 'removing: Undo only');
  ok(/<h3><span class="fb-ttl">[^<]+<\/span> <span class="fb-badge/.test(h), "the details' head: the name in its own box, then the state badge");
  const fl = doc();
  fl.servers[2].phase = { name: 'failed', reason: 'no room', step: null, percent: null };
  ok(pop('server', 's2', fl).includes('data-act="retry"'), 'failed: Retry');
  h = pop('lb', 'chat');
  ok(h.includes('The first server with room takes the request.') && h.includes('aria-label="Move s1 up" disabled'), 'an order with arrows');
  ok(h.includes('gui <small>gw · unknown · by name only</small>'), 'attached outside the order: by name only');
  ok(!h.includes('data-act="lbDelete"'), 'a load balancer with servers cannot be deleted');
  h = pop('lb', 'transcription');
  ok(h.includes('are refused until one is added') && h.includes('data-act="lbDelete"'), 'empty: refused until added, deletable');
  h = pop('box', 'gw');
  ok(h.includes('not answering</span> — no hardware sample heard from gw'), 'a box not answering: the reason');
  ok(/data-act="storage" data-id="gw" data-v="models"/.test(h) && h.includes('fill in both'), 'a box with no folders: both to fill in');
  const st = doc();
  st.groups[0].boxes[0].storage = { models: '/data/models', images: '/data/images' };
  const hs = pop('box', 'box-a', st);
  ok(hs.includes('value="/data/models"') && hs.includes('value="/data/images"') && !hs.includes('fill in both'), "a box's folders, editable");
  ok(/<details data-fold="files">/.test(hs), 'the folders fold closed at first');
  const folded = fb.fbPopHtml(st, Object.assign(fb.fbFreshUi(), { pop: { kind: 'box', id: 'box-a' }, fold: 'files' }), NOW);
  ok(/<details data-fold="files" open>/.test(folded), 'opened, they stay open through a repaint (a poll, a save): ui.fold');
  ok(h.includes('runs the load balancers (chat, transcription)'), "the gateway's role");
  h = pop('box', 'box-a');
  ok(h.includes('40 of 100 GB in use · 60 GB free') && h.includes('<dt>Linked to</dt><dd>box-b</dd>'), "a box's memory and its link");
  h = pop('link', 'pair');
  ok(h.includes('big (off)') && h.includes('200 GB · 70 GB free'), 'the link: what runs across it, the memory together');
  // One vocabulary on screen (operator, 2026-12-04): a box group is a CLUSTER — in its band, its details, a box's.
  ok(h.includes('<dt>Cluster</dt><dd>pair</dd>') && !h.includes('<dt>Group</dt>'), 'the link details name its cluster');
  const loose = doc();
  loose.groups[0].link = null;
  const hl = pop('box', 'box-a', loose);
  ok(hl.includes('<dt>Linked to</dt><dd>box-b (same cluster, not linked)</dd>') && !hl.includes('same group'),
    'boxes of one cluster with no link: "(same cluster, not linked)"');
  eq(pop('server', 'gone'), '', 'a server no longer on the board: nothing to show');
}

// ── 8. the picker ──────────────────────────────────────────────────────────────────────────────────────────
{
  const B = doc();
  let h = fb.fbPickerHtml(B, Object.assign(fb.fbFreshUi(), { picker: {} }));
  const greyRow = h.slice(h.indexOf('data-recipe="grey"'), h.indexOf('</button>', h.indexOf('data-recipe="grey"')));
  ok(/aria-disabled="true" aria-expanded="false"/.test(greyRow), 'grey: not choosable, its reason folded');
  ok(greyRow.includes('not available</span> image not pinned yet<span class="fb-more">why</span>') && greyRow.includes('class="fb-lock"'),
    'grey: a "not available" tag with a lock, the cause\'s short label (its kind), "why"');
  ok(!greyRow.includes('no image pin'), "…the gateway's sentence behind the why, never cut to two lines");
  const opened = fb.fbPickerHtml(B, Object.assign(fb.fbFreshUi(), { picker: {}, pkWhy: 'grey' }));
  const openRow = opened.slice(opened.indexOf('data-recipe="grey"'), opened.indexOf('</button>', opened.indexOf('data-recipe="grey"')));
  ok(/aria-expanded="true"/.test(openRow) && openRow.includes('<span class="fb-why-full">not available to install yet: no image pin</span>') && openRow.includes('>hide<'),
    'why: the whole sentence, open');
  const unk = doc();
  Object.assign(unk.recipes.find((r) => r.id === 'grey'), { kind: 'a_kind_added_later', reason: 'a reason the board has no label for' });
  const uh = fb.fbPickerHtml(unk, Object.assign(fb.fbFreshUi(), { picker: {} }));
  const uRow = uh.slice(uh.indexOf('data-recipe="grey"'), uh.indexOf('</button>', uh.indexOf('data-recipe="grey"')));
  ok(uRow.includes('<span class="fb-why-full">a reason the board has no label for</span>') && !/aria-expanded/.test(uRow),
    'a kind the board does not label: the whole sentence at once, nothing hidden');
  ok(!/\.reason\.(match|split|replace|includes|startsWith|indexOf)|reason\)\.(match|split)|message\.(match|split|replace|includes|startsWith|indexOf)/.test(src),
    'the gateway\'s sentences are never parsed in the page');
  ok(/data-recipe="small" aria-disabled="false"/.test(h) && h.includes('fits box-a · box-b'), 'lit: where it fits');
  ok(h.includes('fits box-a + box-b as one · box-a'), 'two spans: the pair as one, and the box');
  ok(h.indexOf('>Chat<') < h.indexOf('>Speech-to-text<'), 'grouped by task');
  h = fb.fbPickerHtml(B, Object.assign(fb.fbFreshUi(), { picker: { lb: 'transcription' } }));
  ok(h.includes('behind transcription') && h.includes('data-recipe="ears"') && !h.includes('data-recipe="small"'), 'from a load balancer: its task only');
  ok(h.includes('<div class="fb-pk-head">Add recipe<small>'), 'the picker lists recipes and says so: "Add recipe"');
  ok(!/add a model/i.test(src), 'no "Add a model" left in the module (operator: the picker lists recipes)');
}

// ── 8b. the decision task: its name for people, and what a seat of it holds ─────────────────────────
{
  eq([fb.fbTask('chat'), fb.fbTask('transcription'), fb.fbTask('decision')], ['Chat', 'Speech-to-text', 'Decisions'], 'a task\'s words');
  eq(fb.FB_SEAT_WORDS, { chat: 'chats', transcription: 'transcriptions', decision: 'decisions' }, 'what a seat holds, by task');
  eq(fb.fbTask('someday'), 'someday', 'a task the table does not know is shown as the API names it');
}

// ── 9. writes and reads ────────────────────────────────────────────────────────────────────────────────────
(async () => {
  fb.fbState.B = doc();
  const run = async (f) => { calls.length = 0; await f(); await settle(); await settle(); return calls.filter((c) => c[1] !== '/lb/board'); };
  eq(await run(() => fb.fbAct('stop', { id: 's1' })), [['POST', '/lb/servers/s1', { enabled: false }]], 'Stop: the switch off');
  ok(calls.some((c) => c[1] === '/lb/board'), 'every write reads the board again');
  fb.fbState.inflight = null;
  eq(await run(() => fb.fbAct('start', { id: 'big' })), [['POST', '/lb/servers/big', { enabled: true }]], 'Start: the switch on');
  fb.fbState.inflight = null;
  eq(await run(() => fb.fbAct('remove', { id: 's1' })), [['DELETE', '/lb/servers/s1', null]], 'Remove: DELETE');
  fb.fbState.inflight = null;
  eq(await run(() => fb.fbAct('keep', { id: 's1' })), [['POST', '/lb/servers/s1/keep', null]], 'Undo: keep');
  fb.fbState.inflight = null;
  eq(await run(() => fb.fbAct('retry', { id: 's2' })), [['POST', '/lb/servers/s2/retry', null]], 'Retry');
  fb.fbState.inflight = null;
  eq(await run(() => fb.fbChange({ dataset: { act: 'attach', id: 's2' }, value: 'chat' })), [['POST', '/lb/servers/s2/attach', { load_balancer: 'chat' }]], 'attach');
  fb.fbState.inflight = null;
  eq(await run(() => fb.fbChange({ dataset: { act: 'attach', id: 's1' }, value: '' })), [['POST', '/lb/servers/s1/detach', null]], 'nothing — detach');
  fb.fbState.inflight = null;
  eq(await run(() => fb.fbChange({ dataset: { act: 'label', id: 's1' }, value: ' fast one ' })), [['POST', '/lb/servers/s1/label', { label: 'fast one' }]], 'rename');
  fb.fbState.inflight = null;
  eq(await run(() => fb.fbAct('lbMove', { id: 'chat', v: '0', d: '1' })), [['POST', '/lb/load-balancers/chat', { loose: ['big', 's1'] }]], 'the order, moved');
  fb.fbState.inflight = null;
  eq(await run(() => fb.fbChange({ dataset: { act: 'lbDefault', id: 'chat' } })), [['POST', '/lb/load-balancers/chat', { default: true }]], 'default');
  fb.fbState.inflight = null;
  fb.fbState.B = doc();
  Object.assign(fb.fbState.ui, { mode: 'placing', recipe: 'small', n: 1, lb: null });
  fb.fbState.ui.picks = new Set();
  answers = [{ ok: true, status: 201, body: { name: 'chat-2', task: 'chat' } }];
  eq(await run(() => fb.fbChange({ dataset: { act: 'lb' }, value: '+' })), [['POST', '/lb/load-balancers', { task: 'chat', name: 'chat-2' }]],
    '+ new load balancer: its own POST, only on that choice');
  eq(fb.fbState.ui.lb, 'chat-2', '…and it is the one chosen');
  fb.fbState.inflight = null;
  fb.fbState.B.recipes[1].placements.forEach((p) => fb.fbState.ui.picks.add(fb.fbKey(p)));
  fb.fbState.ui.lb = 'chat';
  answers = [{ ok: false, status: 409, body: { error: { message: 'nothing started: placement 2 (pair/box-b): box-b no longer has room' } } }];
  const go = await run(() => fb.fbGo());
  eq(go, [['POST', '/lb/servers', { recipe: 'small', placements: [{ group: 'pair', box: 'box-a', target: '1x-t' }, { group: 'pair', box: 'box-b', target: '1x-t' }], load_balancer: 'chat' }]],
    'Start 2: ONE POST');
  eq([fb.fbState.ui.mode, fb.fbState.ui.recipe, fb.fbState.ui.picks.size, fb.fbState.ui.lb], ['placing', 'small', 2, 'chat'],
    'a refused Start keeps the choice: the model, its places, the load balancer');
  let bar = fb.fbBarHtml(fb.fbState.B, fb.fbState.ui, NOW);
  ok(bar.includes('<b>Not started</b> — nothing started: placement 2 (pair/box-b): box-b no longer has room') && !bar.includes('refusedWhy'),
    'no kind: the API\'s whole words, at once');
  fb.fbState.inflight = null;
  answers = [{ ok: false, status: 409, body: { error: { type: 'placements_refused', kind: 'no_store', box: 'box-a',
    message: 'nothing started: placement 1 (pair): flash needs box box-a states no store: set boxes.box-a.storage.images in the fleet file; a long second reason' } } }];
  await run(() => fb.fbGo());
  bar = fb.fbBarHtml(fb.fbState.B, fb.fbState.ui, NOW);
  ok(bar.includes('<b>Not started</b> — no folder for files on the box (box-a)') && bar.includes('data-act="refusedWhy" aria-expanded="false">why<'),
    'a known kind: one line, its label and box, "why"');
  ok(!bar.includes('a long second reason'), '…the whole sentence folded');
  ok(bar.includes('data-act="folders" data-id="box-a">Set box-a’s folders<'), 'a box with no folders: linked to where they are set');
  fb.fbAct('refusedWhy', {});
  bar = fb.fbBarHtml(fb.fbState.B, fb.fbState.ui, NOW);
  ok(bar.includes('<span class="fb-full">nothing started: placement 1 (pair): flash needs box box-a states no store') && bar.includes('>hide<'), 'why: the whole words');
  fb.fbAct('folders', { id: 'box-a' });
  eq([fb.fbState.ui.pop, fb.fbState.ui.fold], [{ kind: 'box', id: 'box-a' }, 'files'], "the link opens box-a's details at its folders");
  ok(fb.fbState.ui.mode === 'placing' && fb.fbState.ui.picks.size === 2, '…and the choice is still there');
  fb.fbState.ui.pop = null;
  fb.fbAct('n', { v: '1' });
  ok(fb.fbState.ui.refused === null, 'a changed choice clears the refusal');
  fb.fbState.inflight = null;
  fb.fbState.B.recipes[1].placements.forEach((p) => fb.fbState.ui.picks.add(fb.fbKey(p)));
  answers = [{ ok: true, status: 201, body: { servers: [{ server: 'small' }, { server: 'small-2' }] } }];
  await run(() => fb.fbGo());
  eq(fb.fbState.ui.mode, 'idle', 'a taken Start ends placing; the board is read again');
  fb.fbState.inflight = null;
  answers = [{ ok: false, status: 503, body: { error: { message: 'this gateway has no fleet file' } } }];
  calls.length = 0;
  await fb.fbRefresh();
  eq([fb.fbState.B, fb.fbState.error], [null, 'this gateway has no fleet file'], 'a refused read: no picture, the reason');
  fb.fbState.inflight = null;
  fb.fbState.B = doc();
  fb.fbState.B.groups[0].boxes[0].storage = { models: '/data/models', images: '/data/images' };
  eq(await run(() => fb.fbChange({ dataset: { act: 'storage', id: 'box-a', v: 'models' }, value: ' /srv/models ' })),
    [['POST', '/lb/boxes/box-a/storage', { models: '/srv/models' }]], 'a folder changed: saved alone');
  fb.fbState.inflight = null;
  fb.fbState.B = doc();
  const dl = (other) => ({ querySelector: () => ({ value: other }) });
  eq(await run(() => fb.fbChange({ dataset: { act: 'storage', id: 'box-b', v: 'models' }, value: '/m', closest: () => dl('') })), [],
    'a box with no folders yet: nothing sent until both are filled');
  ok(/fill in the images folder too/.test(fb.fbState.ui.toast.text), '…and the bar says so');
  fb.fbState.inflight = null;
  eq(await run(() => fb.fbChange({ dataset: { act: 'storage', id: 'box-b', v: 'models' }, value: '/m', closest: () => dl('/i') })),
    [['POST', '/lb/boxes/box-b/storage', { models: '/m', images: '/i' }]], '…then both, in one write');
  fb.fbState.inflight = null;
  answers = [{ ok: false, status: 409, body: { error: { type: 'provisioning_stopping', message: 'big is still stopping its provisioning job: start it again once it has wound down' } } }];
  await run(() => fb.fbAct('start', { id: 'big' }));
  eq(fb.fbState.ui.toast, { text: 'big is still stopping its provisioning job: start it again once it has wound down', bad: true }, '409 provisioning_stopping, verbatim');
  // Escape: an open details card or picker closes first; with neither open, placing is cancelled; other keys do nothing
  fb.fbState.B = doc();
  Object.assign(fb.fbState.ui, fb.fbFreshUi(), { mode: 'placing', recipe: 'small', n: 1, pop: { kind: 'box', id: 'box-a' } });
  fb.fbEscape({ key: 'Enter' });
  ok(fb.fbState.ui.pop !== null && fb.fbState.ui.mode === 'placing', 'a key other than Escape: nothing');
  fb.fbEscape({ key: 'Escape' });
  eq([fb.fbState.ui.pop, fb.fbState.ui.mode], [null, 'placing'], 'Escape closes the details card, placing goes on');
  fb.fbState.ui.picker = {};
  fb.fbEscape({ key: 'Escape' });
  eq([fb.fbState.ui.picker, fb.fbState.ui.mode], [null, 'placing'], 'Escape closes the picker, placing goes on');
  fb.fbEscape({ key: 'Escape' });
  eq([fb.fbState.ui.mode, fb.fbState.ui.recipe], ['idle', null], 'Escape with nothing open cancels placing');
  fb.fbAct('charts', { id: 's1' });
  eq(tabs.pop(), ['s1', true], "charts & settings: selects the server's tab");
  // ── 11. replicas, and the drop that asks which load balancer ─────────────────────────────────────────────
  {
    // REPLICAS: one model dropped on two boxes is two servers (placement.py: <name>, <name>-2) of ONE model ref. The
    // gateway spreads a request NAMING the model across the ones it can ROUTE it to — attached to any load balancer
    // (load_balancers.resolve step 1, NAMED) and live (router.py `_usable`) — so the ×n and "least busy of n" count those;
    // the Replicas row lists every server of the model, each one that takes none saying why
    const R = doc();
    const rs = (n) => R.servers.find((x) => x.name === n);
    const q27 = { model_id: 'qwen27', model: 'Qwen 27B' };
    Object.assign(rs('s1'), q27, { port: 8200 });                                                    // running, on chat
    Object.assign(rs('s2'), q27, { port: 8201, load_balancer: 'chat', phase: { name: 'running', reason: '', step: null, percent: null }, busy: 1 });
    Object.assign(rs('big'), q27, { port: 8100, load_balancer: null });                               // off, on nothing
    const rui = fb.fbFreshUi();
    const pillOf = (svgText, id) => svgText.split('<g class="fb-sv').find((part) => part.includes(`data-kind="server" data-id="${id}"`)) || '';
    let rsvg = fb.fbSvg(R, rui, fb.fbLayout(R, rui, 400, tw), tw, NOW);
    for (const id of ['s1', 's2']) {
      ok(/<text class="fb-t-rep"[^>]*>×2<\/text>/.test(pillOf(rsvg, id)), `${id}: ×2 — two of the three serve on chat, the third is on no load balancer`);
      ok(pillOf(rsvg, id).includes('one of 2 replicas of Qwen 27B serving (s1 on box-a, s2 on box-b)'), `${id}'s label names the two it shares requests with`);
    }
    ok(!pillOf(rsvg, 'big').includes('fb-t-rep') && !pillOf(rsvg, 'big').includes('replicas'), 'the unrouted, stopped one: no chip — the gateway sends it nothing');
    // A REPLICA'S PILL IS TWO ROWS (design review): its name on the first, the whole pill wide (never cut for the chip
    // or the figure — three replicas of one model are told apart by name); the ×n chip and then the seats figure on the
    // second, FB_GAP apart; the chip inside the pill; stacked pills on one box never overlap; a pill with no chip stays
    // one row. A long name, a short one, and a third replica stacked on box-a, at 360 (a 390 phone's board), 400, 1440.
    const num = (t, a) => Number((t.match(new RegExp(`\\b${a}="([-\\d.]+)"`)) || [])[1]);
    const unesc = (t) => t.replace(/&#39;/g, "'").replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"');
    const rectOf = (g, re) => { const r = (g.match(re) || [''])[0]; return r && { x: num(r, 'x'), y: num(r, 'y'), w: num(r, 'width'), h: num(r, 'height') }; };
    const G = JSON.parse(JSON.stringify(R));
    const gs = (n) => G.servers.find((x) => x.name === n);
    gs('s1').label = 'qwen27-replica-on-box-a-with-a-name-longer-than-any-pill';
    gs('s2').label = 'qwen27';
    G.servers.push({ ...gs('s1'), name: 's3', label: 'qwen27-3', port: 8202, busy: 0 });
    for (const width of [360, 400, 1440]) {
      const L = fb.fbLayout(G, rui, width, tw);
      const wsvg = fb.fbSvg(G, rui, L, tw, NOW);
      const pills = {};
      for (const id of ['s1', 's2', 's3']) {
        const g = pillOf(wsvg, id);
        const box = rectOf(g, /<rect class="fb-pl"[^>]*>/);
        pills[id] = box;
        eq(box.h, 2 * fb.FB_RH - 4, `${width}px ${id}: a replica's pill is two rows`);
        const c = rectOf(g, /<g class="fb-rep"><rect[^>]*>/);
        ok(c && /×3<\/text>/.test(g), `${width}px ${id}: its ×3`);
        ok(c.x >= box.x && c.x + c.w <= box.x + box.w && c.y >= box.y + 28 && c.y + c.h <= box.y + box.h,
          `${width}px ${id}: the chip sits inside the pill, on its second row (${JSON.stringify(c)} in ${JSON.stringify(box)})`);
        const name = g.match(/<text x="([-\d.]+)" y="[-\d.]+">([^<]*)<\/text>/);
        const label = gs(id).label;
        eq(unesc(name[2]), fb.fbFit(label, box.w - 26, tw), `${width}px ${id}: the name takes the whole pill's width`);
        ok(Number(name[1]) + tw(unesc(name[2]), 500, 12) <= box.x + box.w - 6, `${width}px ${id}: the name ends inside the pill`);
        const fig = g.match(/<text class="fb-t-fig[^"]*" x="([-\d.]+)"[^>]*>([^<]*)<\/text>/);
        ok(fig && Number(fig[1]) >= c.x + c.w + 6 && Number(fig[1]) + tw(unesc(fig[2]), 500, 12) <= box.x + box.w,
          `${width}px ${id}: the figure follows the chip at least 6 px on and ends inside the pill`);
      }
      if (width === 1440) eq(unesc(pillOf(wsvg, 's2').match(/<text x="[-\d.]+" y="[-\d.]+">([^<]*)<\/text>/)[1]), 'qwen27', '1440: a short name whole');
      const [p1, p3] = [pills.s1, pills.s3];
      ok(p1.y + p1.h <= p3.y || p3.y + p3.h <= p1.y, `${width}px: two replicas stacked on box-a never overlap`);
      const one = rectOf(pillOf(wsvg, 'big'), /<rect class="fb-pl"[^>]*>/);
      eq(one.h, 28, `${width}px: a pill with no chip stays one row`);
      // a load balancer's name and its count: FB_GAP apart, as a pill's name and figure ("chat2" + "1" never reads "chat21")
      const lg = (wsvg.split('<g class="fb-lbp').find((part) => part.includes('data-id="chat"')) || '');
      const lr = rectOf(lg, /<rect class="fb-pl"[^>]*>/);
      const ln = lg.match(/<text class="fb-t-name" x="([-\d.]+)"[^>]*>([^<]*)<\/text>/);
      const lc = lg.match(/<text class="fb-t-fig" x="([-\d.]+)"[^>]*>([^<]*)<\/text>/);
      eq(unesc(ln[2]), 'chat', `${width}px: the load balancer's name whole`);
      ok(lr && Number(ln[1]) + tw(unesc(ln[2]), 600, 12.5) + 6 <= Number(lc[1]) - tw(lc[2], 500, 12),
        `${width}px: the load balancer's name ends 6 px before its count`);
    }
    // a name with no room for one letter is cut to '…' or to nothing — never drawn past its room, under the chip
    eq([fb.fbFit('qwen27', tw('q…', 500, 12), tw), fb.fbFit('qwen27', tw('…', 500, 12), tw), fb.fbFit('qwen27', tw('…', 500, 12) - 1, tw)], ['q…', '…', ''],
      'fbFit never returns more than fits');
    const css = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'fleet_board.css'), 'utf8');
    ok(!/\.fb-(t-)?rep[^{]*\{[^}]*position\s*:\s*absolute/.test(css), 'no absolute position on the chip classes');
    // A PHONE'S PAGE ENDS AT ITS PILL (re-audit 2026-12-22): under 560 px the dock is always a pill, and its reserve is
    // the pill's — the open dock's 15rem won on specificity and left 240 px of blank after the last control
    {
      const phone = (css.match(/@media \(max-width: 560px\) \{([\s\S]*?)\n\}/) || ['', ''])[1];
      ok(/body:has\(\.fb-dock\[data-pref\]\)\s*\{\s*padding-bottom:\s*3\.5rem;/.test(phone), 'the phone reserve is as specific as the open dock\'s, and later');
      ok(/body:has\(\.fb-dock\[data-pref="open"\]\)\s*\{\s*padding-bottom:\s*15rem;/.test(css.slice(0, css.indexOf('@media (max-width: 560px)'))), 'which stands before it in the sheet');
    }
    // A BOX'S MEMORY IS ITS CARD'S FIGURE (UX audit 2026-12-22): whole from 10 up, as the box's card prints it (gateway.js
    // `gb`) — "77/119", not "77.2/118.8". On a board of three columns the long figure took the room of the box's NAME
    // in its tile: it was cut to "…", or gone, and nothing on the tile said which box it was.
    {
      const M = doc();
      M.groups[0].boxes = [box('box-a', { used_gib: 77.2, memory_gib: 118.8 }), box('box-b', { used_gib: 3.44, memory_gib: 15.6 })];
      const msvg = fb.fbSvg(M, fb.fbFreshUi(), fb.fbLayout(M, fb.fbFreshUi(), 420, tw), tw, NOW);
      ok(msvg.includes('>77/119 GB<') && !msvg.includes('77.2/118.8'), 'a big box: whole numbers');
      ok(msvg.includes('>3.4/16 GB<'), 'under 10 a decimal still tells 3.4 from 3');
      ok(/aria-label="box-a, Test card, 77\.2 of 118\.8 GB used/.test(msvg), 'the exact figures stay in the tile\'s name for a screen reader');
      const mh = fb.fbDockHtml(M, null, NOW);
      ok(/77\/119 GB/.test(mh) && /3\.4\/16 GB/.test(mh), 'the dock\'s lines say the same figure');
    }
    // THE NAME WHOLE FIRST (UX audit 2026-12-22): on a board three boxes across a tile has no room for "box-a" beside
    // "77/119 GB" — the figure was drawn whole and the name took the rest ("bo…", or nothing: a tile that did not say
    // which box it was). Which box it is outranks how full it is: the name is whole, and the figure is drawn as far
    // as it still fits beside it — with its unit, without, or not at all (its meter says it too); what the line does
    // not say is the tile's hover.
    {
      // name 'box-a' = 34.375 px, '77/119 GB' = 59.4, '77/119' = 39.6 (this file's `tw`); 8 px stand between the two
      const figs = ['77/119 GB', '77/119'];
      eq(fb.fbTileLine('box-a', figs, 110, tw), { name: 'box-a', fig: '77/119 GB' }, 'room for both: the figure with its unit');
      eq(fb.fbTileLine('box-a', figs, 101, tw), { name: 'box-a', fig: '77/119' }, 'the two would touch (93.8 of 101, no gap left): the shorter form');
      eq(fb.fbTileLine('box-a', figs, 85, tw), { name: 'box-a', fig: '77/119' }, 'less: the name whole, the figure without its unit');
      eq(fb.fbTileLine('box-a', figs, 60, tw), { name: 'box-a', fig: '' }, 'less still: the name alone');
      eq(fb.fbTileLine('box-a', figs, 30, tw), { name: 'box…', fig: '' }, 'no room for the name alone: cut, never drawn past its room');
      eq(fb.fbTileLine('box-a', ['not answering', 'down'], 85, tw), { name: 'box-a', fig: 'down' }, "a state's words have a short form too");
      // …and a memory figure a third form, its share: "111/119" has no room on a board three boxes across, nor has any
      // figure on a phone's — the tile said the name alone. "94%" is what its meter draws, and fits.
      eq(fb.fbTileLine('box-a', ['111/119 GB', '111/119', '94%'], 34.375 + 8 + 19.8, tw), { name: 'box-a', fig: '94%' }, 'the share where neither count fits');
      // THE FIGURE IS MEASURED AS IT IS DRAWN (re-audit 2026-12-22): the board's figures are tabular, every digit as
      // wide as "0", and a canvas measures them proportional — "111/119" came out 15 px short and was drawn over the name
      const narrowOnes = (t, wt, sz) => [...String(t)].reduce((a, c) => a + (c === '1' ? 3 : 7), 0) * ((sz || 12) / 12);
      eq(fb.fbFigW(narrowOnes, '111/119'), fb.fbFigW(narrowOnes, '000/000'), 'a figure is as wide as its digits drawn tabular');
      eq(fb.fbTileLine('ab', ['111/119'], 14 * 12.5 / 12 + 8 + 30, narrowOnes).fig, '', 'no fit by the narrow measure: 49 px drawn, 30 px of room');
      const M = doc();
      M.groups = [{ name: 'pair', link: 'fast', root: false, boxes: [box('box-a', { used_gib: 77.2, memory_gib: 118.8 }), box('box-b', { reachable: false, reachable_reason: 'no sample heard' })] },
        { name: 'solo', link: null, root: false, boxes: [box('box-d', { used_gib: 10.1, memory_gib: 118.8 })] }, M.groups[1]];
      const mu = fb.fbFreshUi();
      const ML = fb.fbLayout(M, mu, 420, tw);
      const room = (id) => ML.box[id].x + ML.box[id].w - 8 - ML.box[id].cx;        // from the name's start to the figure's end
      ok(room('box-a') < 34.375 + 8 + 59.4 && room('box-a') >= 34.375 + 8 + 39.6, `the fixture: three across, no room for the name and the unit: ${room('box-a')}`);
      const msvg = fb.fbSvg(M, mu, ML, tw, NOW);
      const face = (id) => (msvg.match(new RegExp(`<g class="fb-face fb-boxface[^"]*">(?:<title>[^<]*</title>)?\\s*<rect class="fb-bx" x="${ML.box[id].x}"[\\s\\S]*?</g></g>`)) || [''])[0];
      ok(/<text class="fb-t-name"[^>]*>box-a<\/text>/.test(face('box-a')) && /<text class="fb-t-fig"[^>]*>77\/119<\/text>/.test(face('box-a')), 'box-a: its name whole, its figure without the unit', face('box-a'));
      ok(face('box-a').includes('<title>box-a · 77/119 GB</title>'), 'what the line does not say is the hover of the face');
      {
        const N = doc();
        N.groups = [{ name: 'pair', link: 'fast', root: false, boxes: [box('box-a', { used_gib: 111.4, memory_gib: 118.8 }), box('box-b')] },
          { name: 'solo', link: null, root: false, boxes: [box('box-d')] }, { name: 'solo2', link: null, root: false, boxes: [box('box-e')] }, N.groups[1]];
        const NL = fb.fbLayout(N, mu, 420, tw);
        const nsvg = fb.fbSvg(N, mu, NL, tw, NOW);
        ok(/>box-a<\/text>\s*<text class="fb-t-fig"[^>]*>94%<\/text>/.test(nsvg) && nsvg.includes('<title>box-a · 111/119 GB</title>'), 'four across: the share beside the whole name, the counts on hover', NL.box['box-a'].w);
      }
      // A STATE IS NEVER LEFT UNSAID (re-audit 2026-12-22: with one form a state's words were dropped where they did not
      // fit — a box not set up looked healthy): its short form beside the whole name, and the tile's own edge
      ok(/<text class="fb-t-name"[^>]*>box-b<\/text>/.test(face('box-b')) && /<text class="fb-t-fig fb-t-bad"[^>]*>down<\/text>/.test(face('box-b')), 'a box not answering: its name whole, "down" beside it', face('box-b'));
      const U = doc();
      U.groups = [{ name: 'pair', link: 'fast', root: false, boxes: [box('box-a', { setup: 'incomplete', setup_reason: 'docker: not installed' }), box('box-b', { memory_gib: null, used_gib: null })] },
        { name: 'solo', link: null, root: false, boxes: [box('box-d')] }, U.groups[1]];
      const UL = fb.fbLayout(U, mu, 420, tw);
      const usvg = fb.fbSvg(U, mu, UL, tw, NOW);
      const uface = (id) => (usvg.match(new RegExp(`<g class="fb-face fb-boxface[^"]*">(?:<title>[^<]*</title>)?\\s*<rect class="fb-bx" x="${UL.box[id].x}"[\\s\\S]*?</g></g>`)) || [''])[0];
      ok(/class="fb-face fb-boxface[^"]* fb-unset/.test(uface('box-a')) && />unset<\/text>/.test(uface('box-a')) && />box-a<\/text>/.test(uface('box-a')), 'a box not set up: marked on its edge, "unset" beside its whole name', uface('box-a'));
      ok(!/fb-unset/.test(uface('box-d')) && !/fb-unset/.test(face('box-a')), 'a set-up box is not marked');
      ok(/\.fb-unset \.fb-bx\s*\{[^}]*stroke:\s*var\(--bad\)/.test(fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'fleet_board.css'), 'utf8')), 'the sheet draws that edge in the bad colour');
      ok(/>box-b<\/text>/.test(uface('box-b')) && (/>no memory<\/text>/.test(uface('box-b')) || uface('box-b').includes('<title>box-b · memory not reported</title>')), 'no memory figure: its short form, or the hover', uface('box-b'));
      ok(face('box-b').includes('<title>box-b · not answering</title>') && /class="fb-face fb-boxface[^"]* fb-down/.test(face('box-b')), '…its whole words are the hover, and its edge is dashed red');
      const mark = (id) => (msvg.match(new RegExp(`<g class="fb-mark[^"]*" data-kind="box" data-id="${id}"[^>]*>([\\s\\S]*?)</g>`)) || [])[1] || '';
      ok(mark('box-a').startsWith('<title>box-a · 77/119 GB</title>') && mark('box-b').startsWith('<title>box-b · not answering</title>'), 'the same hover on the mark, over the face');
      // a board two boxes across (the fixture every other check here uses) says both, whole, and needs no hover
      const W2 = doc();
      const wsvg = fb.fbSvg(W2, fb.fbFreshUi(), fb.fbLayout(W2, fb.fbFreshUi(), 420, tw), tw, NOW);
      ok(wsvg.includes('>box-a</text>') && wsvg.includes('>40/100 GB</text>') && !/<title>box-a · /.test(wsvg), 'room for both: name and figure whole, no hover');
    }
    // THE BOARD IN ITS DIALOG STANDS ON THE OPAQUE PANEL (UX audit 2026-12-22): a skin's cards are a translucent material
    // (skins.css: `.fb` among them, from when the board was a tile over the wallpaper) — in the dialog the page showed
    // through it, a box's name and its graphs' captions under the board's own words. The other dialogs' ground, here too.
    ok(/\.fb-modal \.fb\s*\{[^}]*background:\s*var\(--panel\)/.test(css), 'the board in the modal is on the opaque panel, like every dialog');
    // …and its header says its figures WHOLE: the title and "+ Add recipe" on one line, the figures on their own under
    // it ("4 boxes · 3 of 4 servers on · 2 load ba…" before, cut by the button beside it)
    const sumRule = (css.match(/\.fb-sum\s*\{([^}]*)\}/) || ['', ''])[1];
    ok(/flex:\s*1 1 100%/.test(sumRule) && /order:\s*3/.test(sumRule) && !/ellipsis|nowrap/.test(sumRule), `the figures take their own line, whole: ${sumRule}`);
    ok(/\.fb-head\s*\{[^}]*flex-wrap:\s*wrap/.test(css) && /\.fb-head h2\s*\{[^}]*margin:\s*0 auto 0 0;/.test(css), 'the head wraps; the title pushes the button to the edge');
    // the replica rows' › buttons (and every .fb-mini): a 28 px hit area or more, at every width (design review, 390)
    const mini = css.match(/\.fb-mini \{[^}]*min-width:\s*(\d+)px;[^}]*height:\s*(\d+)px/);
    ok(mini && Number(mini[1]) >= 28 && Number(mini[2]) >= 28,
      '.fb-mini is at least 28 × 28 px (measured 30 × 30 at 390 and 1280 in the glass style)');
    ok(!css.includes('fb-ask'), 'no style for a drop question: the bar asks none');
    ok(pillOf(rsvg, 's1').includes('>s1</text>') && pillOf(rsvg, 's2').includes('>s2</text>'), 'each replica is still its own pill, on its own box');
    const popOf = (id) => fb.fbPopHtml(R, Object.assign(fb.fbFreshUi(), { pop: { kind: 'server', id } }), NOW);
    let rpop = popOf('s1');
    ok(rpop.includes('<dt>Replicas</dt>'), "a replica's details list its model's servers");
    ok(rpop.includes('s1 <small>box-a · port 8200 · 3 of 8 busy</small>') && rpop.includes('s2 <small>box-b · port 8201 · 1 of 8 busy</small>'),
      'the two that take requests: box, port and state');
    ok(rpop.includes('big <small>box-a + box-b · port 8100 · off · takes no requests: no load balancer</small>'), '…and the third, listed, saying why it takes none');
    ok(rpop.includes('data-act="open" data-v="server:s2"') && rpop.includes('data-v="server:big"') && !rpop.includes('data-v="server:s1"'), 'the others open from there');
    ok(rpop.includes('the gateway sends each request that names Qwen 27B to the least busy of the 2 serving'), 'how the two share the requests');
    // ONE ON ANOTHER LOAD BALANCER, serving: a request naming the model reaches it whatever load balancer it is on
    // (resolve step 1, NAMED) — counted; only chat's loose requests (step 5, Table.group) stay on chat's own
    Object.assign(rs('s2'), { load_balancer: 'chat2' });
    rs('big').phase = { name: 'off', reason: '', step: null, percent: null };
    rsvg = fb.fbSvg(R, rui, fb.fbLayout(R, rui, 400, tw), tw, NOW);
    ok(['s1', 's2'].every((id) => /<text class="fb-t-rep"[^>]*>×2<\/text>/.test(pillOf(rsvg, id))), 'serving on chat and on chat2: ×2 on both');
    ok(!pillOf(rsvg, 'big').includes('fb-t-rep'), 'the unrouted one: still none');
    rpop = popOf('s1');
    ok(rpop.includes('the gateway sends each request that names Qwen 27B to the least busy of the 2 serving'), 'both share the named requests');
    ok(rpop.includes("s2 <small>box-b · port 8201 · 1 of 8 busy · on chat2 · only requests naming the model reach it; chat&#39;s other requests do not</small>"),
      'the one on another load balancer: what it shares and what it does not');
    ok(!rpop.includes('takes no requests: it answers on'), 'never "takes no requests" for one that takes them');
    ok(popOf('s2').includes("s1 <small>box-a · port 8200 · 3 of 8 busy · on chat · only requests naming the model reach it; chat2&#39;s other requests do not</small>"),
      "seen from chat2's side: the same, the other way");
    ok(rpop.includes('big <small>box-a + box-b · port 8100 · off · takes no requests: no load balancer</small>'), 'the unrouted one: said');
    // 3 servers, 1 routable: no chip, no sentence — the row still lists all three with their reasons
    Object.assign(rs('s2'), { load_balancer: 'chat', phase: { name: 'off', reason: '', step: null, percent: null } });
    ok(popOf('s1').includes('s2 <small>box-b · port 8201 · off · takes no requests: off</small>') && !popOf('s1').includes('least busy'),
      'on the same load balancer but not serving: said, and not counted');
    rs('s2').port = null;
    ok(popOf('s1').includes('s2 <small>box-b · port not stated · off'), 'a port the document does not state is named, never guessed');
    ok(!fb.fbPopHtml(doc(), Object.assign(fb.fbFreshUi(), { pop: { kind: 'server', id: 'big' } }), NOW).includes('Replicas'), 'a model served once: no replica list');
    // A DROP BESIDE TWO OR MORE load balancers of its task asks NOTHING (operator, 2026-12-04): the bar's "answers on"
    // shows "nothing yet", Start is one tap away, and the POST names none — the server is attached later, from its details
    const two = doc();
    two.load_balancers.push({ name: 'chat2', task: 'chat', default: false, names: [], loose: [], servers: [] });
    fb.fbState.B = two;
    Object.assign(fb.fbState.ui, fb.fbFreshUi());
    fb.fbPick('small');
    eq(fb.fbState.ui.lb, null, 'two load balancers of its task: none chosen for the operator');
    ok(!('lbAsk' in fb.fbState.ui), 'no question state');
    fb.fbState.ui.picks.add(fb.fbKey(two.recipes[1].placements[0]));
    let bar = fb.fbBarHtml(two, fb.fbState.ui, NOW);
    ok(bar.includes('answers on <select data-act="lb"') && bar.includes('<option value="" selected>nothing yet</option>'), 'answers on: nothing yet');
    ok(!bar.includes('Which load balancer') && !bar.includes('choose one') && !bar.includes('value="?"') && !bar.includes('fb-ask'), 'the old question is gone');
    ok(!/data-act="go" disabled/.test(bar), 'Start is not held');
    calls.length = 0;
    fb.fbGo();
    await settle();
    ok(calls.length && calls[0][2].load_balancer === null, 'the POST names no load balancer');
    fb.fbChange({ dataset: { act: 'lb' }, value: 'chat2' });
    eq(fb.fbStartBody(two, fb.fbState.ui).load_balancer, 'chat2', 'one chosen in "answers on" is the one the POST names');
    Object.assign(fb.fbState.ui, fb.fbFreshUi());
    fb.fbPick('small', 'chat2');
    eq(fb.fbState.ui.lb, 'chat2', 'opened from a load balancer: that one');
    fb.fbState.B = doc();
    Object.assign(fb.fbState.ui, fb.fbFreshUi());
    fb.fbPick('small');
    eq(fb.fbState.ui.lb, 'chat', 'one load balancer of its task: it');
    Object.assign(fb.fbState.ui, fb.fbFreshUi());
  }
  // ── 12. THE DOCK (operator 2026-12-05: "make it small size in left column (load balancer, port details one) but
  // position fixed bottom left, allow click to open full size modal"): the board's facts in a few legible lines — each
  // load balancer with its port and how many of its servers are on, each box with its memory used of total, and the
  // failed / loading counts with a mark each (never colour alone); a pill when collapsed; nothing stood in
  {
    const B = doc();
    B.load_balancers[0].endpoint = { port: 8020 };
    const f = fb.fbDockFacts(B, NOW);
    eq(f.lbs.map((l) => [l.name, l.port, l.on, l.of, l.col]), [['chat', 8020, 1, 3, 'var(--lb-0)'], ['transcription', null, 0, 0, 'var(--lb-1)']],
      'load balancers: port (null when it has none), servers on of those answering on it, the board\'s colour');
    eq(f.boxes.map((b) => [b.name, b.used, b.total, b.hot, b.down]),
      [['box-a', 40, 100, false, false], ['box-b', 90, 100, true, false], ['gw', null, null, false, true]],
      'boxes: memory used of total (null when the document has none), above 85 % hot, not answering said');
    eq([f.on, f.of, f.bad, f.busy], [1, 5, 0, 1], 'servers on of all; failed; loading (s2 starting)');
    const bad = doc(); bad.servers[0].phase = { name: 'failed', reason: 'oom' }; bad.servers.push(srv('j', ['box-a'], null, { name: 'downloading', done: 1, total: 4 }));
    bad.servers.push(srv('w', ['box-b'], null, { name: 'waiting' }));
    const fb2 = fb.fbDockFacts(bad, NOW);
    eq([fb2.bad, fb2.busy], [1, 3], 'a failed one; a provisioning job and a waiting one count as loading');
    const gone = doc(); gone.servers[1].removing_at = NOW + 5;
    eq(fb.fbDockFacts(gone, NOW).on, 0, 'one being removed is not on');
    const h = fb.fbDockHtml(B, null, NOW);
    ok(/chat/.test(h) && /:8020/.test(h) && /1\/3/.test(h), 'the dock: chat · :8020 · 1/3 on');
    ok(/transcription/.test(h) && /no port/.test(h), 'a load balancer with no port of its own: said');
    ok(/box-a/.test(h) && /40\/100 GB/.test(h) && /fb-dk-hot/.test(h), 'a box: used/total GB, a hot one marked');
    ok(/gw/.test(h) && /not answering/.test(h), 'a box not answering: said, no number');
    // the failed / loading counts are the head's (the pill, shown above the lines too): said once, not twice
    ok(!/failed|loading/.test(h), 'the lines: load balancers and boxes only');
    const p0 = fb.fbDockPill(B, null, NOW);
    ok(/fb-dk-mk fb-dk-spin/.test(p0) && /1 loading/.test(p0) && !/failed/.test(p0), 'loading: a mark and its count; nothing failed: no failed word');
    const pill = fb.fbDockPill(bad, null, NOW);
    ok(/fb-dk-mk fb-dk-bad/.test(pill) && /1 failed/.test(pill), 'failed: the bad mark and its count');
    // it says WHAT is on: the Boxes head beside it counts boxes ("boxes on 4/4"), and a bare "3/4 on" under it read as a
    // contradiction (UX audit 2026-12-22)
    ok(/1\/7 on/.test(pill) && /fb-dk-bad/.test(pill) && /fb-dk-spin/.test(pill), 'the pill: on of all, the failed and loading marks with counts');
    ok(!/fb-dk-bad/.test(fb.fbDockPill(B, null, NOW)), 'the pill: no failed mark while nothing failed');
    ok(/reading/.test(fb.fbDockPill(null, null, NOW)) && fb.fbDockHtml(null, null, NOW) === '', 'not read yet: said, no picture');
    const err = fb.fbDockPill(null, 'HTTP 502', NOW);
    ok(/fb-dk-bad/.test(err) && /can't reach the gateway/.test(err) && !/\d+\/\d+ on/.test(err), 'a refused read: the reason, never a last-known count');
    const ev = doc(); ev.load_balancers[0].name = '<img src=x>'; ev.groups[0].boxes[0].name = '"><b>';
    const he = fb.fbDockHtml(ev, null, NOW);
    ok(!he.includes('<img') && !he.includes('"><b>'), 'the dock\'s words are escaped');
    ok(!/cluster/i.test(h + pill), 'the dock\'s own words never call a server a cluster');
    // THE BOARD'S WORDS OUTSIDE ITS MODAL (review 2026-12-05: a grid write's refusal went to #fb-bar inside the closed
    // modal and expired unseen): the toast is drawn in the dock and in the run modal's line too — one source, ui.toast
    eq(fb.fbSayHtml(null), '', 'nothing said: nothing drawn');
    ok(/class="fb-dk-say fb-dk-t-bad"/.test(fb.fbSayHtml({ text: 'no room', bad: true })) && /no room/.test(fb.fbSayHtml({ text: 'no room', bad: true })), 'a refusal: red');
    ok(!/fb-dk-t-bad/.test(fb.fbSayHtml({ text: 'Starting x', bad: false })), 'a plain answer: not red');
    ok(!fb.fbSayHtml({ text: '<img src=x>', bad: false }).includes('<img'), 'escaped');
    {
      const els = { 'fb-dock-say': { innerHTML: '' }, 'bg-modal-say': { innerHTML: '' } };
      const was = document.getElementById;
      document.getElementById = (id) => els[id] || null;
      fb.fbSay('gpt has no place on box-a now', true);
      ok(/no place on box-a/.test(els['fb-dock-say'].innerHTML) && /no place on box-a/.test(els['bg-modal-say'].innerHTML),
        'fbSay draws in the dock and in the run modal\'s line');
      fb.fbState.ui.toast = null;
      fb.fbSayPaint();
      ok(els['fb-dock-say'].innerHTML === '' && els['bg-modal-say'].innerHTML === '', 'expired: both cleared');
      document.getElementById = was;
    }
    // ON OR ON ITS WAY (review: a row whose only server sat on a powered-off box read "Scale"): the pill's own mark —
    // ok, spin, wait — is live; off, bad, unknown, a pending removal are not. The dock counts with the same marks.
    const lv = (phase, extra) => fb.fbLive(srv('x', ['box-a'], null, phase, extra), NOW);
    eq([lv({ name: 'serving' }), lv({ name: 'starting' }), lv({ name: 'waiting' }), lv({ name: 'downloading', done: 1, total: 4 })],
      [true, true, true, true], 'serving, starting, waiting, a job: live');
    eq([lv({ name: 'failed' }), lv({ name: 'stopped' }), lv({ name: 'unknown' }), lv({ name: 'box_off' }), lv({ name: 'serving' }, { removing_at: NOW + 5 })],
      [false, false, false, false, false], 'failed, stopped, unknown, a word the board does not know, one being removed: not live');
    // the modal's × (or any close) ends a placing too, as Esc does: no "placing" left behind a closed modal
    {
      const u = fb.fbFreshUi();
      Object.assign(u, { mode: 'placing', recipe: 'r', picks: new Set(['k']), pop: { kind: 'box', id: 'a' }, refused: { kind: 'x' } });
      fb.fbModalClosed(u);
      eq([u.mode, u.recipe, u.picks.size, u.pop, u.refused], ['idle', null, 0, null, null], 'closed: idle, nothing picked, nothing open');
    }
    // THE OPEN DOCK NEVER COVERS THE GRID (review 2026-12-05: 560–720 px it sat over the box cards, in a narrow Fleet
    // tile too, and the row heads scrolled under it): open only over the grid's row-head column — drawn, starting under
    // the dock, wide enough — ending where the column ends, and while no row head's words pass under it; else the pill
    {
      const dk = { left: 8, top: 700, bottom: 992 };
      const col = { left: 24, right: 232 };
      eq(fb.fbDockFits(dk, null, []), 0, 'no head column (a narrow fleet, no grid): the pill');
      eq(fb.fbDockFits(dk, { left: 24, right: 120 }, []), 0, 'a head column too narrow for the dock\'s lines: the pill');
      eq(fb.fbDockFits(dk, { left: 300, right: 520 }, []), 0, 'a column not under the dock (the Fleet tile elsewhere): the pill');
      eq(fb.fbDockFits(dk, col, [{ top: 100, bottom: 250 }, { top: 993, bottom: 1100 }]), 224, 'room, no head under it: open, as wide as the column reaches');
      eq(fb.fbDockFits(dk, col, [{ top: 650, bottom: 760 }]), 0, 'a row head passing under it: the pill until it has passed');
    }
    // THE HEIGHT THE ROOM IS TESTED WITH is an open dock's WITH ITS LINES (the Playwright audit, 2026-12-22): the markup's
    // dock is open and empty until the board is read — its head alone, 58px — and that was taken for the open height: the
    // dock opened into room for 58px, stood 200 over the row heads and folded a tick later, on every load
    {
      eq(fb.fbDockOpenH(0, true, 0, 58), 0, 'open with no lines yet: not a measure (the reserve stands)');
      eq(fb.fbDockOpenH(0, true, 6, 203), 203, 'open with its lines: measured');
      eq(fb.fbDockOpenH(203, false, 6, 28), 203, 'a pill is not measured: the last open height stands');
      eq(fb.fbDockOpenH(203, true, 5, 180), 180, 'a line fewer: measured again');
    }
    // Esc inside the modal closes the board's own details / picker / placing first, the modal only after
    eq(fb.fbDockBusy({ pop: { kind: 'box', id: 'box-a' }, picker: null, mode: 'idle' }), true, 'details open: Esc is the board\'s');
    eq(fb.fbDockBusy({ pop: null, picker: {}, mode: 'idle' }), true, 'picker open: Esc is the board\'s');
    eq(fb.fbDockBusy({ pop: null, picker: null, mode: 'placing' }), true, 'placing: Esc cancels it first');
    eq(fb.fbDockBusy({ pop: null, picker: null, mode: 'idle' }), false, 'nothing open: Esc closes the modal');
  }
  console.log(`fleet_board.node.js: ${checks} checks ok`);
})().catch((e) => { console.error(e); process.exit(1); });
