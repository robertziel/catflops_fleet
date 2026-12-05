/* THE BOX GRID's logic (vllm_lb/static/box_grid.js), no DOM: one row per model type on one box, the same under every
 * box; a cell is the server, a "+" where the row's recipe can run there, or nothing with the document's reason; the
 * modal lists what can run on a box; a start answers on its task's default load balancer — none, no start (no stand-in).
 * Run: docker run --rm -v "$PWD":/repo:ro -w /repo/lb node:22-slim node tests/box_grid.node.js */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const st = path.join(__dirname, '..', 'vllm_lb', 'static');
const board = fs.readFileSync(path.join(st, 'fleet_board.js'), 'utf8');
const src = fs.readFileSync(path.join(st, 'box_grid.js'), 'utf8');
const css = fs.readFileSync(path.join(st, 'box_grid.css'), 'utf8');
const document = { getElementById: () => null, querySelector: () => null };
const bg = new Function('document', 'fetch', `${board}\n${src}
;return { bgRowHead, bgHeadHtml, bgHeadLine, bgRows, bgCell, bgRecipesFor, bgLbOf, bgStartBody, bgPlusHtml, bgRunHtml, bgModalHtml, bgServerPill, bgStopActs, bgServing, BG_PLUS, bgLoading, bgLoadingHtml, bgJobFigure };`)(document, () => Promise.reject(new Error('no fetch')));

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };
const eq = (a, b, msg) => { assert.deepStrictEqual(a, b, msg); checks += 1; };

const box = (name, extra) => Object.assign({ name, label: null, kind_label: 'Test card', memory_gib: 120, used_gib: 20,
  reachable: true, setup: 'ready', setup_reason: '', storage: null }, extra || {});
const srv = (name, boxes, lb, phase, extra) => Object.assign({ name, label: null, recipe: null, target: null, control: 'ssh',
  boxes, group: 'pair', load_balancer: lb, phase: Object.assign({ reason: '', step: null, percent: null }, phase),
  model_id: `m-${name}`, model: 'Model M', port: null, task: 'chat', memory_gib: null, busy: null, seats: 8, removing_at: null,
  can_stop: true, can_remove: true }, extra || {});
const place = (boxes, target, span, extra) => Object.assign({ group: 'pair', boxes, target, span, port: 8200, lit: true,
  reason: '', blockers: [], alerts: [], provision: [], memory_gib: Object.fromEntries(boxes.map((b) => [b, 84])), memory_reason: '' }, extra || {});
const doc = () => ({
  gateway: 'gw',
  groups: [
    { name: 'pair', link: 'fast', root: false, boxes: [box('box-a'), box('box-b', { used_gib: 14 })] },
    { name: 'gw', link: null, root: true, boxes: [box('gw', { memory_gib: null, used_gib: null })] },
  ],
  recipes: [
    { id: 'tf27', name: 'tf27', model: 'Qwen 27B · TensorFold', task: 'chat', size_gib: 20.4, lit: true, reason: '',
      targets: { '1x-t': { span: 1, tp: 1, engine: 'TensorFold', settings: { max_num_seqs: 8, max_model_len: 131072 }, estimated: false } },
      placements: [place(['box-a'], '1x-t', 1, { provision: [{ phase: 'load', what: 'image', box: 'box-a', bytes: 12e9 }] }), place(['box-b'], '1x-t', 1)],
      blocked: [{ target: '1x-t', boxes: ['gw'], span: 1, reason: 'needs one Test box', kind: 'no_fit' }] },
    { id: 'wide', name: 'wide', model: 'Wide Flash', task: 'chat', size_gib: 163, lit: true, reason: '',
      targets: { '2x-t': { span: 2, tp: 2, engine: 'vLLM', settings: { max_num_seqs: 6, max_model_len: 262144 }, estimated: false } },
      placements: [place(['box-a', 'box-b'], '2x-t', 2, { memory_gib: { 'box-a': 102, 'box-b': 102 } })],
      blocked: [] },
    { id: 'grey', name: 'grey', model: 'Grey Next', task: 'chat', size_gib: 96, lit: false, reason: 'not available to install yet: no image pin',
      kind: 'image_pin', targets: { '2x-t': { span: 2, tp: 2, engine: 'SGLang', settings: null, estimated: false } },
      placements: [], blocked: [{ target: '2x-t', boxes: ['box-a', 'box-b'], span: 2, reason: 'not available to install yet: no image pin', kind: 'image_pin' }] },
    { id: 'ears', name: 'ears', model: 'Ears', task: 'transcription', size_gib: 3, lit: true, reason: '',
      targets: { '1x-t': { span: 1, tp: 1, engine: 'NeMo', settings: null, estimated: false } },
      placements: [place(['box-a'], '1x-t', 1)], blocked: [] },
  ],
  load_balancers: [
    { name: 'chat', task: 'chat', default: true, names: [], loose: ['tf', 'tf-2', 'pair'], servers: ['tf', 'tf-2', 'pair'] },
    { name: 'transcription', task: 'transcription', default: true, names: [], loose: [], servers: ['stt'] },
  ],
  servers: [
    srv('tf', ['box-a'], 'chat', { name: 'running' }, { recipe: 'tf27', target: '1x-t', group: 'pair', busy: 2, model: 'Qwen 27B' }),
    srv('tf-2', ['box-b'], 'chat', { name: 'starting', percent: 25 }, { recipe: 'tf27', target: '1x-t' }),
    srv('pair', ['box-a', 'box-b'], 'chat', { name: 'off' }),
    srv('stt', ['gw'], 'transcription', { name: 'idle' }, { control: 'broker', can_stop: false, can_remove: false,
      stop_reason: 'started by the broker', remove_reason: 'started by the broker', task: 'transcription' }),
    srv('loose', ['box-b'], null, { name: 'off' }, { recipe: 'tf27', target: '1x-t' }),
  ],
});


const B = doc();
// 1. ROWS: one per model type on one box; the two-box pair and the broker's lane are not rows
eq(bg.bgRows(B, ['box-a', 'box-b', 'gw']).map((r) => r.key), ['r:tf27'], 'tf, tf-2 and loose share the tf27 row');
const own = doc(); own.servers.push(srv('hand', ['box-b'], 'chat', { name: 'running' }));
eq(bg.bgRows(own, ['box-a', 'box-b']).map((r) => r.key), ['r:tf27', 's:hand'], 'a server written by hand is its own row');
eq(bg.bgRows(B, ['gw']), [], 'no row from a box the grid does not show');
const order = doc(); order.servers.push(srv('ears-1', ['box-a'], 'transcription', { name: 'running' }, { recipe: 'ears' }));
order.servers.forEach((x) => { if (x.recipe === 'tf27') x.phase.name = 'off'; });
eq(bg.bgRows(order, ['box-a', 'box-b']).map((r) => r.key), ['r:ears', 'r:tf27'], 'a model that is up comes first');
const wide = doc(); wide.servers.push(srv('ears-1', ['box-a'], 'transcription', { name: 'running' }, { recipe: 'ears' }));
wide.servers.unshift(srv('ears-0', ['box-b'], 'transcription', { name: 'running' }, { recipe: 'ears2' }));
wide.servers.find((x) => x.name === 'tf-2').phase.name = 'running';
eq(bg.bgRows(wide, ['box-a', 'box-b']).map((r) => r.key).slice(0, 1), ['r:tf27'], 'the model on the most boxes leads');
ok(!/var\(--rule\)/.test(css), '--rule is a whole border in the styles, never a colour');
// 2. CELLS
const row = bg.bgRows(B, ['box-a', 'box-b', 'gw'])[0];
ok(bg.bgCell(B, row, 'box-a').kind === 'server' && bg.bgCell(B, row, 'box-a').server.name === 'tf', 'box-a: its server');
const noB = doc(); noB.servers = noB.servers.filter((s) => s.boxes[0] !== 'box-b');
const plus = bg.bgCell(noB, row, 'box-b');
ok(plus.kind === 'plus' && plus.place.boxes[0] === 'box-b', 'box-b runs none of it and has a place: a "+" (scale out)');
const gw = bg.bgCell(B, row, 'gw');
ok(gw.kind === 'none' && gw.why === 'needs one Test box', `gw cannot: the document's reason (${gw.why})`);
// 3. THE MODAL'S LIST
const a = bg.bgRecipesFor(B, 'box-a');
eq(a.can.map((x) => x.r.id), ['tf27', 'ears'], 'box-a: the one-box recipes with a place there');
ok(!a.can.some((x) => x.r.id === 'wide' || x.r.id === 'grey'), 'a two-box recipe is not a one-box tile');
eq(bg.bgRecipesFor(B, 'gw').cannot.map((x) => [x.r.id, x.why]), [['tf27', 'needs one Test box']], "gw: what can't run, why");
const html = bg.bgModalHtml(B, 'box-a', 'ears');
ok(/Ears/.test(html) && !/Qwen 27B/.test(html), 'the search keeps every word in name, model or id');
ok(/Nothing matching can run on box-a/.test(bg.bgModalHtml(B, 'box-a', 'zzz')), 'no hit: said so');
// 4. THE START: its task's default load balancer, the place's group/box/target
const tf = B.recipes[0];
eq(bg.bgStartBody(B, tf, tf.placements[1]).body,
  { recipe: 'tf27', load_balancer: 'chat', placements: [{ group: 'pair', box: 'box-b', target: '1x-t' }] }, 'one POST body');
const shared = Object.assign({}, tf.placements[1], { shares: 'classic' });
ok(bg.bgStartBody(B, tf, shared).body.placements[0].share === true, "a place sharing the broker's lane posts share: true");
const noLb = doc(); noLb.load_balancers.forEach((l) => { l.default = false; });
const none = bg.bgStartBody(noLb, tf, tf.placements[1]);
ok(none.body === null && /no default load balancer/.test(none.why), 'no default load balancer: no start, said why (no stand-in)');
ok(/disabled/.test(bg.bgModalHtml(noLb, 'box-a', '')), 'its tile is disabled');
// 5. MARKUP: a drawn plus, a hover title, no dialog
ok(/<svg/.test(bg.bgRunHtml('box-a')) && /Run recipe/.test(bg.bgRunHtml('box-a')) && /aria-haspopup="dialog"/.test(bg.bgRunHtml('box-a')), '"+ Run recipe": an svg plus');
const busy = Object.assign({}, tf.placements[1], { warning: 'tf-2 holds the box' });
const p = bg.bgPlusHtml(tf, busy, 'box-b');
ok(/bg-waits/.test(p) && /title="[^"]*waits for the box: tf-2 holds the box/.test(p), 'a busy place: its warning on hover, it waits');
ok(!/confirm\(|alert\(/.test(src), 'no confirm / alert (operator 2026-12-05)');
ok(/Start/.test(bg.bgServerPill(B, B.servers[4])) && /Unload/.test(bg.bgServerPill(B, B.servers[1])), 'a stopped server offers Start, a starting one Unload');
ok(/\.bg-plus:focus-visible/.test(css) && /prefers-reduced-motion/.test(css), 'the plus has a focus ring; motion respects the setting');

// 6. UNLOAD (operator 2026-12-05: "missing unload button and force unload (not waiting for requests to finish)")
const up = srv('n', ['box-a'], 'chat', { name: 'running' }, { control: 'local', busy: 3 });
const acts = bg.bgStopActs(up);
ok(/data-bg="stop"/.test(acts) && />Unload</.test(acts) && /3 in flight finish first/.test(acts), 'Unload drains: the turns in flight finish first');
ok(/data-bg="force"/.test(acts) && /Force unload/.test(acts) && /cuts the 3/.test(acts), 'Force unload cuts them now');
const fin = srv('n', ['box-a'], 'chat', { name: 'finishing', reason: 'finishing 2 request(s)' }, { control: 'local', busy: 2 });
const fa = bg.bgStopActs(fin);
ok(!/data-bg="stop"/.test(fa) && /data-bg="force"/.test(fa) && /finishing/.test(fa), 'finishing: no second Unload, Force stays');
const pair = bg.bgStopActs(srv('p', ['box-a', 'box-b'], 'chat', { name: 'running' }, { control: 'ssh' }));
ok(/data-bg="stop"/.test(pair) && !/data-bg="force"/.test(pair) && /stops at once/.test(pair), 'a pair stops at once: no force to offer');
ok(bg.bgStopActs(srv('o', ['box-a'], 'chat', { name: 'off' })) === '', 'a stopped server: nothing to unload');
const bad = bg.bgStopActs(srv('f', ['box-a'], 'chat', { name: 'failed', reason: 'exit 1' }, { control: 'local' }));
ok(/data-bg="stop"/.test(bad) && !/data-bg="force"/.test(bad), 'a failed node: Unload, nothing in flight to force');
ok(bg.bgStopActs(Object.assign({}, up, { can_stop: false, stop_reason: 'the broker' })).includes('disabled'), "can't stop: disabled, the reason on hover");
ok(/Force/.test(bg.bgServerPill(B, srv('s', ['box-a'], 'chat', { name: 'running' }, { control: 'local' }))), 'the pill carries them too');
// 7. LOADING (operator 2026-12-05: "downloading weights, why no information of loading recipe status in matrix?")
const dl = srv('q', ['box-b'], 'chat', { name: 'downloading', reason: 'downloading weights org/m@abc 2%', done: 5.3e8, total: 2.19e10, unit: 'bytes' }, { control: 'local' });
ok(!bg.bgServing(dl) && bg.bgServing(srv('r', ['box-a'], 'chat', { name: 'running' })), 'only a serving server gets its engine card');
const dp = bg.bgServerPill(B, dl);
ok(/downloading weights org\/m@abc 2%/.test(dp) && /0\.5 \/ 21\.9 GB · 2%/.test(dp) && /role="progressbar"/.test(dp), 'downloading: its reason, a bar, 0.5 / 21.9 GB');
const fl = bg.bgServerPill(B, srv('q', ['box-b'], 'chat', { name: 'failed', reason: 'MODELS_DIR is not mounted' }, { control: 'local' }));
ok(/bg-why bg-bad">MODELS_DIR is not mounted/.test(fl) && !/progressbar/.test(fl), 'failed: the reason whole, no bar without figures');

// 7. ROW HEADERS (operator 2026-12-05: "make inference matrix more informative … on left no information, load balanced
// model?"): what a model row is — its name, the load balancer(s) it answers on, replicas serving N of M, the measured
// figures of the serving ones (the gateway's own, from /lb/status), and +1 where the document has a free place
const hb = doc();
hb.load_balancers[0].endpoint = { port: 8020, bind: '127.0.0.1', missing: null };
const row0 = bg.bgRows(hb, ['box-a', 'box-b'])[0];
const live = [{ server: 'tf', live: true, inflight: 3, tokens_per_s: 41.5 }, { server: 'tf-2', live: false, inflight: 0, tokens_per_s: null }];
const h0 = bg.bgRowHead(hb, row0, ['box-a', 'box-b'], live);
eq([h0.name, h0.model, h0.up, h0.of], ['tf27', 'Qwen 27B · TensorFold', 1, 3], 'name, model, 1 of 3 replicas serving');
eq(h0.lbs, [{ name: 'chat', task: 'chat', default: true, port: 8020, known: true, col: 'var(--lb-0)' }], 'answers on chat: default, its own port, its colour on the board');
eq(h0.unrouted, 1, 'one replica on no load balancer: counted, not hidden');
eq(h0.figs, { inflight: 3, seats: 8, tps: 41.5, live: 1 }, 'figures of the serving replicas only, summed');
const noTps = bg.bgRowHead(hb, row0, ['box-a', 'box-b'], [{ server: 'tf', live: true, inflight: 1, tokens_per_s: null }]);
eq(noTps.figs.tps, null, 'a serving replica with no tok/s measured: no total tok/s (never a partial sum or a zero)');
const twoUp = doc(); twoUp.servers.find((x) => x.name === 'tf-2').phase = { name: 'running' };
const h2 = bg.bgRowHead(twoUp, row0, ['box-a', 'box-b'], [{ server: 'tf', live: true, inflight: 3, tokens_per_s: 40 }, { server: 'tf-2', live: true, inflight: 1, tokens_per_s: 2 }]);
eq([h2.up, h2.figs], [2, { inflight: 4, seats: 16, tps: 42, live: 2 }], 'two serving: summed across them');
eq(bg.bgRowHead(hb, row0, ['box-a', 'box-b'], []).figs, null, 'no status read for any serving replica: no figures (not zeros)');
eq(bg.bgRowHead(hb, row0, ['box-a', 'box-b'], live).scale, null, 'tf27 runs on both its places: no +1');
const gwFree = doc(); gwFree.servers = gwFree.servers.filter((x) => x.name !== 'tf-2' && x.name !== 'loose');
const hs = bg.bgRowHead(gwFree, bg.bgRows(gwFree, ['box-a', 'box-b'])[0], ['box-a', 'box-b'], live);
eq([hs.scale.recipe.id, hs.scale.box], ['tf27', 'box-b'], '+1: the first free place the document states, in column order');
const lostLb = doc(); lostLb.servers.find((x) => x.name === 'tf').load_balancer = 'gone';
ok(bg.bgRowHead(lostLb, row0, ['box-a', 'box-b'], live).lbs.some((l) => l.name === 'gone' && l.known === false), 'a load balancer the board lacks: said, not dropped');
const hand = doc(); hand.servers.push(srv('hand', ['box-b'], 'chat', { name: 'running' }));
const hh = bg.bgRowHead(hand, { key: 's:hand', recipe: null, label: 'Model M' }, ['box-a', 'box-b'], []);
ok(hh.scale === null && hh.of === 1, 'a server written by hand: one replica, no +1 (no recipe to place)');
eq([hh.name, hh.model], ['hand', 'Model M'], 'a server written by hand: called by its name, its model under it');
const nb = bg.bgRowHead(null, { key: 's:tf', recipe: null }, ['box-a'], []);
eq([nb.name, nb.of, nb.lbs], ['tf', 0, []], 'the board not read yet: the row key alone, nothing stood in');
// the markup
const hh0 = bg.bgHeadHtml(h0, 0);
ok(/class="bg-head"/.test(hh0) && /data-row="0"/.test(hh0), 'a header per row, keyed to it');
ok(/tf27/.test(hh0) && /Qwen 27B · TensorFold/.test(hh0), 'its name and model');
ok(/chat/.test(hh0) && /default/.test(hh0) && /:8020/.test(hh0), 'its load balancer, default, port');
ok(/1 of 3/.test(hh0) && /serving/.test(hh0), 'replicas serving N of M');
const hh0t = hh0.replace(/<[^>]+>/g, '');
ok(/3\/8 in flight/.test(hh0t) && /41\.5 tok\/s/.test(hh0t), 'in flight / seats and tok/s');
ok(/1 on no load balancer/.test(hh0), 'an unrouted replica said');
ok(!/data-bg="scale"/.test(hh0), 'no +1 without a free place');
const hsh = bg.bgHeadHtml(hs, 0);
ok(/data-bg="scale"/.test(hsh) && /data-v="tf27"/.test(hsh) && /data-box="box-b"/.test(hsh) && /\+1/.test(hsh), '+1 starts the row on that place');
ok(/box-b/.test(hsh), '+1 names the box it starts on');
ok(!/tok\/s/.test(bg.bgHeadHtml(noTps, 0).replace(/<[^>]+>/g, '')), 'no measured tok/s: no number drawn (the hover says why)');
ok(!/cluster/i.test(hh0 + hsh), 'a server is never called a cluster');
const esc = bg.bgHeadHtml(bg.bgRowHead(null, { key: 's:<b>x', recipe: null }, [], []), 0);
ok(!/<b>x/.test(esc) && /&lt;b&gt;x/.test(esc), 'escaped');
// the phone's slim line above each row's cells
const line = bg.bgHeadLine(h0);
ok(/tf27/.test(line) && /1 of 3/.test(line) && /chat/.test(line), 'phone line: name · N of M · load balancer');
// the styles: sticky beside a scrolled matrix, a slim line on a narrow fleet
ok(/\.bg-heads[^{]*\{[^}]*position:\s*sticky/.test(css) && /left:\s*0/.test(css), 'the header column stays put when the matrix scrolls');
ok(/@container fleet/.test(css), 'by the fleet section\'s width (a container), not the window\'s');
ok(/data-label/.test(css) && /attr\(data-label\)/.test(css), 'narrow: the header collapses into a label line over each row\'s cells');

// 7. A SERVER ON ITS WAY UP — OR FAILED ON IT — is a loading module, not a one-line pill (operator 2026-12-05: "improve
//    loading model status … keep similar informations about loading model here too")
const ld = (phase, extra) => srv('q', ['box-a'], 'chat', phase, Object.assign({ control: 'local', recipe: 'tf27', target: '1x-t' }, extra || {}));
ok(['starting', 'waiting', 'reserving', 'finishing', 'failed', 'stalled', 'unloading'].every((n) => bg.bgLoading(ld({ name: n }))),
  'starting / waiting / reserving / finishing / failed / stalled / unloading: loading');
ok(bg.bgLoading(ld({ name: 'downloading', done: 1, total: 4, unit: 'bytes' })), 'a provisioning job: loading');
ok(['running', 'serving', 'off', 'idle'].every((n) => !bg.bgLoading(ld({ name: n }))), 'serving or stopped: not loading');
ok(!bg.bgLoading(ld({ name: 'starting' }, { removing_at: 9e9 })), 'being removed: not loading (its pill says when)');
const WHY = 'MODELS_DIR /models is not mounted in the gateway: put docker-compose.fetch.yml in COMPOSE_FILE (lb/.env), restart the gateway, then Retry <now>';
const failedJob = ld({ name: 'failed', reason: WHY, done: null, total: null, unit: null });
const fh = bg.bgLoadingHtml(B, failedJob, 0, null);
ok(fh.includes(WHY.replace('<now>', '&lt;now&gt;')), 'the failure reason whole, escaped — never clipped to one line');
ok(/class="bg-load-why"/.test(fh), 'in its own wrapped block');
ok(/data-bg="retry" data-v="q"/.test(fh) && />Retry</.test(fh), "Retry: the board's own retry (POST …/retry)");
ok(/data-bg="stop"/.test(fh) && />Unload</.test(fh), 'and Unload');
ok(!/<progress/.test(fh), 'no count, no bar');
const noRetry = bg.bgLoadingHtml(B, Object.assign({}, failedJob, { can_stop: false, stop_reason: 'the broker' }), 0, null);
ok(/data-bg="retry"[^>]*disabled title="the broker"/.test(noRetry), "can't stop: Retry disabled, the reason on hover");
const job = ld({ name: 'downloading', reason: 'downloading Qwen 27B 25%', done: 3 * 2 ** 30, total: 12 * 2 ** 30, unit: 'bytes' });
const jh = bg.bgLoadingHtml(B, job, 0, null);
ok(/<progress value="3221225472" max="12884901888"/.test(jh), 'a counted job: a bar of its own done / total');
ok(jh.includes('3.0 / 12.0 GiB') && jh.includes('25%'), `done / total in its unit and the share (${jh})`);
ok(jh.includes('downloading Qwen 27B 25%') && />downloading</.test(jh), 'its word and its sentence');
ok(!/data-bg="retry"/.test(jh), 'no Retry while it works');
eq(bg.bgJobFigure({ done: 5, total: 9, unit: 'shards' }), '5 / 9 shards', 'another unit: as stated');
eq(bg.bgJobFigure({ done: 5, total: 9, unit: null }), '5 / 9', 'no unit: the bare count');
eq(bg.bgJobFigure({ done: null, total: 9 }), null, 'nothing counted: no figure');
const chk = bg.bgLoadingHtml(B, ld({ name: 'checking', reason: 'checking box-a holds m', done: null, total: null, unit: null }), 0, null);
ok(!/<progress/.test(chk) && !/%/.test(chk.replace(/style="[^"]*"/g, '')), 'a job not counting: no bar and no invented %');
const sth = bg.bgLoadingHtml(B, ld({ name: 'starting', step: 'loading weights', percent: 40 }), 0, null);
ok(/<progress value="40" max="100"/.test(sth) && sth.includes('40%'), "a start with its percent: the board's figure as a bar");
ok(!/<progress/.test(bg.bgLoadingHtml(B, ld({ name: 'starting', step: 'compile', percent: null }), 0, null)), 'a start without one: no bar');
ok(/first: load image on box-a \(12 GB\)/.test(jh), 'what its place needs first (fbProvision of its placement)');
const extra = { since: '2 min', limit: '10 min', body: '<ol class="steps">S</ol>' };
const wh = bg.bgLoadingHtml(B, ld({ name: 'waiting' }), 0, extra);
ok(wh.includes('<ol class="steps">S</ol>'), "the status view's steps, as given");
ok(/for 2 min/.test(wh) && /limit 10 min/.test(wh), 'elapsed and the limit, when stated');
ok(!/limit/.test(bg.bgLoadingHtml(B, ld({ name: 'waiting' }), 0, { since: '2 min', limit: null, body: '' })), 'no limit stated: none drawn');
ok(/class="bg-load bg-ph-bad"/.test(fh) && /class="bg-load bg-ph-spin"/.test(jh), 'the mark tones the module');
ok(/\.bg-load-why\b[^}]*overflow-wrap:\s*anywhere/.test(css), 'the reason wraps (css)');
const said = (x) => /bg-load-said/.test(bg.bgLoadingHtml(B, ld({ name: 'starting', step: 'compile', percent: null }), 0, x));
ok(said(null) && !said({ since: null, limit: null, body: '<ol class="trail"></ol>', steps: true }),
  "a start's step is said once: by the head's own steps when they are drawn, else by its sentence");
console.log(`ok — ${checks} checks`);
