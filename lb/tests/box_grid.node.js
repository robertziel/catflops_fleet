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
;return { bgState, bgVersionOf, bgVersionStore, bgOthersHtml, bgCellTop, bgBoxServer, bgSwapOf, bgSwitchHtml, bgAct, fbState, bgWindowCheck, bgRowHead, bgHeadHtml, bgHeadLine, bgRows, bgCell, bgRecipesFor, bgLbOf, bgStartBody, bgPlusHtml, bgRunHtml, bgModalHtml, bgServerPill, bgStopActs, bgServing, BG_PLUS, bgLoading, bgLoadingHtml, bgJobFigure, bgSetupHtml, bgCardActs, bgClipFacts, bgMoreWords, bgMoreHtml, bgClipCell, bgCellOpen, bgFolded, bgFoldToggle, bgOpenStore, bgOrderStore, BG_OPEN_KEY, BG_ORDER_KEY, bgOrdered, bgMoved, bgOpenRow, bgMoveRow, bgMerged, bgCellKey, bgRowBarHtml, bgFoldBtn, bgFoldSync, bgAnnounce, bgSettingsMount, bgSettingsCell, bgKept, bgBoxesHead, bgBoxesHeadHtml };`)(document, () => Promise.reject(new Error('no fetch')));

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
    srv('tf', ['box-a'], 'chat', { name: 'running' }, { recipe: 'tf27', target: '1x-t', group: 'pair', busy: 2, model: 'Qwen 27B',
      // ITS (load balancer, model)'s WINDOW, as the board's server view carries it (lb_window.server_view)
      window: { load_balancer: 'chat', model: 'q27', context_length: 131072, problem: '', unfit: '', fixed: '',
                model_window: { model: 'q27', context_length: 131072, server: 'tf', pending: false, why: '', max: 262144, records_error: '' } } }),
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
// ORDER: never by what runs (operator 2026-12-16): fleet order, whatever starts or stops
const order = doc(); order.servers.push(srv('ears-1', ['box-a'], 'transcription', { name: 'running' }, { recipe: 'ears' }));
order.servers.forEach((x) => { if (x.recipe === 'tf27') x.phase.name = 'off'; });
eq(bg.bgRows(order, ['box-a', 'box-b']).map((r) => r.key), ['r:tf27', 'r:ears'], 'a model that is up does not jump first: the fleet\'s order');
const wide = doc(); wide.servers.push(srv('ears-1', ['box-a'], 'transcription', { name: 'running' }, { recipe: 'ears' }));
wide.servers.unshift(srv('ears-0', ['box-b'], 'transcription', { name: 'running' }, { recipe: 'ears2' }));
wide.servers.find((x) => x.name === 'tf-2').phase.name = 'running';
const wideKeys = bg.bgRows(wide, ['box-a', 'box-b']).map((r) => r.key);
eq(wideKeys[0], 'r:ears2', 'the model on the most boxes (tf27) no longer leads: the first server of the fleet does');
ok(wideKeys.indexOf('r:tf27') > 0, 'and tf27 follows');
{
  const rowsOf = (keys) => keys.map((k) => ({ key: k }));
  bg.bgOrderStore.visit = undefined;
  eq(bg.bgOrdered(rowsOf(['a', 'b', 'c'])).map((r) => r.key), ['a', 'b', 'c'], 'nothing stored: the fleet\'s order');
  bg.bgOrderStore.set(['c', 'a']);
  eq(bg.bgOrdered(rowsOf(['a', 'b', 'c'])).map((r) => r.key), ['c', 'a', 'b'], 'the stored order wins; a row it does not name goes after, in fleet order');
  eq(bg.bgOrdered(rowsOf(['d', 'a', 'b', 'c'])).map((r) => r.key), ['c', 'a', 'd', 'b'], 'unknown rows keep the fleet\'s order among themselves');
  bg.bgOrderStore.set(['gone', 'b', 'also-gone', 'a']);
  eq(bg.bgOrdered(rowsOf(['a', 'b'])).map((r) => r.key), ['b', 'a'], 'a stale key is ignored');
  eq(bg.bgOrdered([]), [], 'no rows');
  bg.bgOrderStore.set(['r:ears', 'r:tf27']);
  eq(bg.bgRows(order, ['box-a', 'box-b']).map((r) => r.key), ['r:ears', 'r:tf27'], 'bgRows returns the operator\'s order');
  bg.bgOrderStore.visit = undefined;
}
// bgMoved: pure, bounded
{
  const k = ['a', 'b', 'c', 'd'];
  eq(bg.bgMoved(k, 'a', 2), ['b', 'c', 'a', 'd'], 'moved to place 2');
  eq(bg.bgMoved(k, 'd', 0), ['d', 'a', 'b', 'c'], 'moved to the top');
  eq(bg.bgMoved(k, 'b', -5), ['b', 'a', 'c', 'd'], 'below 0: the top');
  eq(bg.bgMoved(k, 'b', 99), ['a', 'c', 'd', 'b'], 'past the end: the bottom');
  eq(bg.bgMoved(k, 'c', 2), k, 'to where it is: unchanged');
  eq(k, ['a', 'b', 'c', 'd'], 'the input is not touched');
  eq(bg.bgMoved(['a', 'b'], 'x', 1), ['a', 'x', 'b'], 'a key not in the list is inserted');
}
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
// 3b. VERSIONS: one recipe in the modal, its weights switched inside it; a running version keeps a row of its own
{
  const V = doc();
  Object.assign(V.recipes[0], { recipe: 'tf27', version: 'Original', file: 'Qwen-27B-NVFP4' });
  V.recipes.splice(1, 0, Object.assign({}, V.recipes[0], { id: 'tf27-unc', name: 'tf27-unc', version: 'Uncensored', file: 'Qwen-27B-Abliterated' }));
  const m = bg.bgModalHtml(V, 'box-a', '');
  eq((m.match(/data-bg="run"/g) || []).length, 2, 'two versions are one item (tf27, ears)');
  ok(/data-bg="run" data-v="tf27" /.test(m) && m.includes('Qwen-27B-NVFP4'), 'the original first, its file said');
  const u = bg.bgModalHtml(V, 'box-a', '', { tf27: 'tf27-unc' });
  ok(/data-bg="run" data-v="tf27-unc"/.test(u) && u.includes('<b>tf27</b><span>Qwen-27B-Abliterated</span>'), 'switched: the same recipe runs the other weights');
  ok(/data-bg="run" data-v="tf27-unc"/.test(bg.bgModalHtml(V, 'box-a', 'uncensored')), 'a search one version matches picks it');
  ok(/1 can't run on gw/.test(bg.bgModalHtml(V, 'gw', '')), 'a recipe that cannot run is one line too');
  V.recipes[1].placements = [];
  V.recipes[1].blocked = [{ target: '1x-t', boxes: ['box-a'], span: 1, reason: 'no source', kind: 'x' }];
  ok(/data-v="tf27-unc"[^>]*title="no source" disabled/.test(bg.bgModalHtml(V, 'box-a', '')), 'a version with no place here is greyed, saying why');
  V.recipes[1].placements = V.recipes[0].placements;
  V.servers.push(srv('unc', ['box-a'], 'chat', { name: 'running' }, { recipe: 'tf27-unc', target: '1x-t' }));
  V.servers = V.servers.filter((x) => x.name !== 'tf-2');
  const at = ['box-a', 'box-b'];
  const rows = bg.bgRows(V, at);
  eq(rows.map((x) => [x.key, x.recipe]), [['r:tf27', 'tf27']], 'two versions, ONE row; nobody chose: the first one up');
  const h = bg.bgRowHead(V, rows[0], at, []);
  eq([h.name, h.model, h.of], ['tf27', 'Qwen-27B-NVFP4', 3], 'the head: the recipe, the shown version file and servers');
  eq(h.versions.map((v) => [v.label, v.on, v.up]), [['Original', true, 1], ['Uncensored', false, 1]], 'its versions, which serve');
  ok(/data-bg="rowversion" data-k="tf27" data-v="tf27-unc" aria-pressed="false"/.test(bg.bgHeadHtml(h, 0)), 'the select is in the left column');
  eq(bg.bgCell(V, rows[0], 'box-a').server.name, 'tf', 'both up on one box: the cell is the shown version');
  ok(/data-bg="showserver"[^>]*data-v="unc"[^>]*>.*Uncensored .* · unc</.test(bg.bgOthersHtml(V, rows[0], 'box-a')), 'the other version up there is one line, never hidden');
  eq(bg.bgOthersHtml(V, rows[0], 'box-b'), '', 'none up there: no line');
  ok(/bg-cell-versions.*data-bg="rowversion"/.test(bg.bgCellTop(V, rows[0], 'box-b', h)), 'the select is in the cells too, for a page with no left column');
  ok(/@container fleet \(min-width: 720px\) \{ \.bg-cell-versions \{ display: none/.test(css), 'and only there');
  bg.bgAct('rowversion', { k: 'tf27', v: 'tf27-unc' });
  const u2 = bg.bgRows(V, at);
  eq(u2.map((x) => [x.key, x.recipe]), [['r:tf27', 'tf27-unc']], 'choosing keeps the row and its key: no cell is laid out again');
  eq(bg.bgCell(V, u2[0], 'box-a').server.name, 'unc', 'and shows the other version');
  const b2 = bg.bgCell(V, u2[0], 'box-b');
  eq([b2.server.name, b2.takes], ['loose', 'tf27-unc'], 'a stopped server takes the version shown');
  ok(/data-bg="start" data-v="loose" data-m="tf27-unc"/.test(bg.bgServerPill(V, b2.server, '', b2.takes)), 'when it is started');
  V.servers = V.servers.filter((x) => x.name !== 'loose');
  eq([bg.bgCell(V, u2[0], 'box-b').kind, bg.bgCell(V, u2[0], 'box-b').recipe.id], ['plus', 'tf27-unc'], 'nothing stopped: "+" runs the version shown');
  // WHAT A REVIEW FOUND (2026-12-16): nothing starts as a version nobody chose, and no server in trouble is hidden
  const S = (n, box, ph, recipe, more) => srv(n, [box], 'chat', { name: ph, reason: ph === 'failed' ? 'OOM' : '' }, Object.assign({ recipe, target: '1x-t' }, more || {}));
  const W = Object.assign({}, V);
  const rowOf = (servers, pick) => { W.servers = servers; bg.bgVersionStore.visit = pick ? { tf27: pick } : {}; return bg.bgRows(W, at)[0]; };
  let w = rowOf([S('orig', 'box-b', 'off', 'tf27'), S('u', 'box-a', 'running', 'tf27-unc')]);
  let c = bg.bgCell(W, w, 'box-b');
  eq([w.recipe, w.chosen, c.server.name, c.takes], ['tf27-unc', false, 'orig', null], 'nobody chose: a stopped server stays what it is');
  let pill = bg.bgServerPill(W, c.server, '', c.takes, c.other);
  ok(/>Original · /.test(pill) && />Start</.test(pill) && !/data-m=/.test(pill), 'said, and started as that');
  w = rowOf([S('orig', 'box-a', 'off', 'tf27'), S('u', 'box-b', 'failed', 'tf27-unc')]);
  eq([w.recipe, bg.bgCell(W, w, 'box-b').server.name], ['tf27-unc', 'u'], 'nobody chose: the failed one is shown before a stopped one');
  for (const ph of ['failed', 'unknown', 'stalled', 'idle']) {
    w = rowOf([S('u', 'box-b', ph, 'tf27-unc')], 'tf27');
    eq([bg.bgCell(W, w, 'box-b').server.name, bg.bgCell(W, w, 'box-b').takes], ['u', 'tf27'], `another version's ${ph} server is the cell's`);
    ok(/>Switch to Original</.test(bg.bgCellTop(W, w, 'box-b', null)), 'with its switch');
    const v = bg.bgRowHead(W, w, at, []).versions[1];
    ok(v.up === 0 && v.mark, `and its version a dot (${ph}: ${v.mark})`);
    ok(/bg-versions-live/.test(bg.bgHeadHtml(bg.bgRowHead(W, w, at, []), 0)), 'kept on a folded row');
  }
  w = rowOf([S('orig', 'box-b', 'off', 'tf27', { window: { load_balancer: 'chat', model: 'orig-model', context_length: 32768, own: 65536, fixed: 'orig runs 65536', problem: '', unfit: '' } })], 'tf27-unc');
  c = bg.bgCell(W, w, 'box-b'); pill = bg.bgServerPill(W, c.server, '', c.takes, c.other);
  ok(/>Start Uncensored</.test(pill) && !/orig-model|orig runs/.test(pill), 'a server about to take a version names it, and says nothing of the old one window');
  W.recipes = W.recipes.map((x) => (x.id === 'tf27-unc' ? Object.assign({}, x, { placements: [] }) : x));
  w = Object.assign({}, rowOf([S('orig', 'box-a', 'failed', 'tf27')], 'tf27-unc'));
  eq(bg.bgRowHead(W, w, ['box-b'], []).nowhere, true, 'a version with no place on any box: its cells carry the select');
  // ONE SERVER, ITS MODEL FILE SWAPPED (operator 2026-12-16): never a second model on top, never another server's settings
  W.recipes = V.recipes;
  w = rowOf([S('orig', 'box-a', 'running', 'tf27', { busy: 2 }), S('u', 'box-a', 'off', 'tf27-unc')], 'tf27-unc');
  c = bg.bgCell(W, w, 'box-a');
  eq([c.kind, c.server.name, c.takes], ['server', 'orig', 'tf27-unc'], 'the running server stays the cell, the stopped twin is not offered beside it');
  let top = bg.bgCellTop(W, w, 'box-a', null);
  ok(/Original serving|Original running/.test(top) && /data-bg="switch" data-v="orig" data-m="tf27-unc"/.test(top) && />Switch to Uncensored</.test(top), 'it says what runs, and switches it');
  ok(/title="unload orig \(Original, the 2 in flight finish first\), then load Uncensored \([^)]*\) at the same settings"/.test(top), 'the hover says what happens');
  eq(bg.bgRowHead(W, w, at, []).mid, '', 'the default tag is not offered for a model the row does not show');
  eq(bg.bgRowHead(W, w, at, []).up, 1, 'what serves is counted, whichever version');
  eq(bg.bgSwapOf(W, W.recipes.find((x) => x.id === 'tf27-unc'), 'box-a', { provision: [] }).name, 'orig', 'the Run recipe dialog swaps it too');
  eq(bg.bgSwapOf(W, W.recipes.find((x) => x.id === 'tf27-unc'), 'box-a', { provision: [{ phase: 'download' }] }).name, 'orig', 'files to fetch first: the same server, fetched then loaded');
  eq(bg.bgSwapOf(W, W.recipes.find((x) => x.id === 'tf27'), 'box-a', { provision: [] }), null, 'the same version: no swap');
  W.recipes = W.recipes.map((x) => Object.assign({}, x, { placements: x.placements.map((q) => Object.assign({}, q, { provision: [] })) }));
  ok(/unloads Original, then loads Uncensored · same settings/.test(bg.bgModalHtml(W, 'box-a', '', { tf27: 'tf27-unc' })), 'and says so');
  w = rowOf([S('orig', 'box-a', 'off', 'tf27'), S('u', 'box-a', 'off', 'tf27-unc')], 'tf27-unc');
  eq([bg.bgCell(W, w, 'box-a').server.name, bg.bgCell(W, w, 'box-a').takes], ['orig', 'tf27-unc'], 'both stopped: one server for every version, so one set of settings');
  // A LINE CLICKED shows THAT server: a failed second one's Retry and Unload stay in reach (review 2026-12-16)
  w = rowOf([S('orig', 'box-a', 'running', 'tf27'), S('F', 'box-a', 'failed', 'tf27-unc')], 'tf27-unc');
  eq(bg.bgCell(W, w, 'box-a').server.name, 'orig', 'the one that is up');
  const line = /data-bg="showserver" data-k="([^"]*)" data-v="F"/.exec(bg.bgOthersHtml(W, w, 'box-a'));
  bg.bgAct('showserver', { k: line[1], v: 'F' });
  eq(bg.bgCell(W, w, 'box-a').server.name, 'F', 'its line shows it');
  ok(/· orig</.test(bg.bgOthersHtml(W, w, 'box-a')), 'and the other one has the line');
  bg.bgAct('rowversion', { k: 'tf27', v: 'tf27-unc' });
  eq(bg.bgCell(W, w, 'box-a').server.name, 'orig', 'the select speaks for the row again');
  w = rowOf([S('orig', 'box-a', 'finishing', 'tf27', { switching: { model: 'tf27-unc', version: 'Uncensored', step: 'start', waiting: 'no <room> yet', error: '' } })], 'tf27');
  top = bg.bgCellTop(W, w, 'box-a', null);
  ok(/waiting to load Uncensored/.test(top) && /no &lt;room&gt; yet/.test(top) && /data-m="tf27"[^>]*>Switch to Original</.test(top), 'what it waits for, and the way back');
  ok(/data-bg="cancelswitch" data-v="orig"/.test(top), 'and the way out');
  w = rowOf([S('A', 'box-a', 'running', 'tf27'), S('F', 'box-a', 'off', 'tf27-unc', { switching: { model: 'tf27', version: 'Original', step: 'start', waiting: '', error: 'not started' } })], 'tf27');
  ok(/data-v="F"/.test(bg.bgOthersHtml(W, w, 'box-a')), 'a second server whose switch failed keeps its line while off');
  // IN SIGHT while it is worked on (Playwright audit 2026-12-16): its row does not move as its server goes off (the order is the operator's)
  const going = { model: 'tf27-unc', version: 'Uncensored', step: 'start', waiting: '', error: '' };
  const other = srv('z', ['box-b'], 'chat', { name: 'running' }, { recipe: 'ears', target: '1x-t' });
  w = rowOf([S('orig', 'box-a', 'off', 'tf27', { switching: going }), other], 'tf27-unc');
  eq(bg.bgRows(W, at)[0].base, 'tf27', 'and where it was');
  ok(!('stopped' in bg.bgRowHead(W, w, at, [])), 'a head no longer says "stopped": nothing folds by it (one row is open, the operator\'s)');
  w = rowOf([S('orig', 'box-a', 'off', 'tf27', { switching: { ...going, error: 'no room' } })], 'tf27-unc');
  w = rowOf([S('orig', 'box-a', 'off', 'tf27')], 'tf27-unc');
  bg.bgAct('rowversion', { k: 'tf27', v: 'tf27-unc' });
  for (const [sw, want] of [[{ model: 'tf27-unc', version: 'Uncensored', step: 'unload', error: '' }, /unloading · Uncensored next/], [{ model: 'tf27-unc', version: 'Uncensored', step: 'start', error: '' }, /unloaded · loading Uncensored/],
    [{ model: 'tf27-unc', version: 'Uncensored', step: 'start', error: 'no <room>' }, /bg-bad">no &lt;room&gt;</]]) {
    w = rowOf([S('orig', 'box-a', 'finishing', 'tf27', { switching: sw })], 'tf27-unc');
    top = bg.bgCellTop(W, w, 'box-a', null);
    ok(want.test(top) && !/data-bg="switch"/.test(top), `under way: ${sw.error || sw.step}`);
  }
  // ITS RECIPE'S LOAD BALANCER: a version started anywhere answers where the recipe already does (both are the same chat)
  W.servers = [S('u', 'box-a', 'off', 'tf27-unc', { load_balancer: 'chat2' })];
  eq(bg.bgLbOf(W, W.recipes.find((x) => x.id === 'tf27')).lb, 'chat2', 'the recipe answers on chat2: so does this one');
  W.servers = [];
  eq(bg.bgLbOf(W, W.recipes.find((x) => x.id === 'tf27')).lb, 'chat', 'nothing of it anywhere: its task default');
  bg.bgVersionStore.visit = {};
  eq(bg.bgVersionOf(V, 'tf27', 'gone'), 'tf27', 'a stored choice the recipe no longer has is not followed');
  eq(bg.bgRowHead(doc(), bg.bgRows(doc(), at)[0], at, []).versions, [], 'one model: no select');
  bg.bgVersionStore.visit = {};
}
// 4. THE START: its task's default load balancer, the place's group/box/target
const tf = B.recipes[0];
eq(bg.bgStartBody(B, tf, tf.placements[1]).body,
  { recipe: 'tf27', load_balancer: 'chat', placements: [{ group: 'pair', box: 'box-b', target: '1x-t' }] }, 'one POST body');
const shared = Object.assign({}, tf.placements[1], { shares: 'classic' });
ok(bg.bgStartBody(B, tf, shared).body.placements[0].share === true, "a place sharing the broker's lane posts share: true");
const noLb = doc(); noLb.load_balancers.forEach((l) => { l.default = false; }); noLb.servers = noLb.servers.filter((s) => !s.recipe);   // nothing of the recipe anywhere
const none = bg.bgStartBody(noLb, tf, tf.placements[1]);
ok(none.body === null && /no default load balancer/.test(none.why), 'no default load balancer: no start, said why (no stand-in)');
ok(/disabled/.test(bg.bgModalHtml(noLb, 'box-a', '')), 'its tile is disabled');
// 5. MARKUP: a drawn plus, a hover title, no dialog
ok(/<svg/.test(bg.bgRunHtml('box-a')) && /Run recipe/.test(bg.bgRunHtml('box-a')) && /aria-haspopup="dialog"/.test(bg.bgRunHtml('box-a')), '"+ Run recipe": an svg plus');
const busy = Object.assign({}, tf.placements[1], { warning: 'tf-2 holds the box' });
const p = bg.bgPlusHtml(tf, busy, 'box-b');
ok(/bg-waits/.test(p) && /title="[^"]*waits for the box: tf-2 holds the box/.test(p), 'a busy place: its warning on hover, it waits');
ok(!/confirm\(|alert\(/.test(src), 'no confirm / alert (operator 2026-12-05)');
// 5b. SCALE, NOT "RUN HERE" (operator 2026-12-05: "`Run here` replace with `scale` since it's in row that already runs
// server?"): a "+" in a row where the model is up or starting somewhere says Scale; "Run here" only while nothing of the
// row runs anywhere (its servers all stopped or failed)
const sc1 = bg.bgCell(noB, row, 'box-b');
eq(sc1.scale, true, 'tf runs on box-a: the row\'s "+" scales');
const scHtml = bg.bgPlusHtml(sc1.recipe, sc1.place, 'box-b', sc1.scale);
ok(/<span>Scale<\/span>/.test(scHtml) && !/Run here/.test(scHtml), 'its label: Scale');
ok(/title="Scale tf27 onto box-b"/.test(scHtml) && /aria-label="Scale tf27 onto box-b"/.test(scHtml), 'its title: Scale <model> onto <box>');
ok(/data-bg="scale"/.test(scHtml), 'the same start (one click, no dialog)');
const allOff = doc(); allOff.servers = allOff.servers.filter((s) => s.boxes[0] !== 'box-b');
allOff.servers.forEach((x) => { if (x.recipe === 'tf27') x.phase = { name: 'failed', reason: 'oom' }; });
const sc0 = bg.bgCell(allOff, row, 'box-b');
eq(sc0.scale, false, 'every server of the row stopped or failed: nothing to scale');
const runHtml = bg.bgPlusHtml(sc0.recipe, sc0.place, 'box-b', sc0.scale);
ok(/<span>Run here<\/span>/.test(runHtml) && /title="Run tf27 on box-b"/.test(runHtml), 'then: Run here, "Run <model> on <box>"');
const starting = doc(); starting.servers = starting.servers.filter((s) => s.name !== 'tf');
starting.servers.find((x) => x.name === 'tf-2').phase = { name: 'starting', percent: 5 };
eq(bg.bgCell(starting, row, 'box-a').scale, true, 'one still starting counts: scale');
const removing = doc(); removing.servers = removing.servers.filter((s) => s.boxes[0] !== 'box-b');
removing.servers.find((x) => x.name === 'tf').removing_at = 9e9;
eq(bg.bgCell(removing, row, 'box-b').scale, false, 'one being removed does not count');
// a server in a state the pill does not call on or on its way (unknown, a word the board does not know — a box powered
// off): nothing of the row runs, so "Run here" (review 2026-12-05: bgRowLive was a denylist)
const offBox = doc(); offBox.servers = offBox.servers.filter((s) => s.boxes[0] !== 'box-b');
offBox.servers.forEach((x) => { if (x.recipe === 'tf27') x.phase = { name: 'unknown', reason: 'box-a powered off' }; });
eq(bg.bgCell(offBox, row, 'box-b').scale, false, 'a row whose servers are unknown / on a box that is off: Run here, not Scale');
const scWait = bg.bgPlusHtml(sc1.recipe, Object.assign({}, sc1.place, { warning: 'tf-2 holds the box' }), 'box-b', true);
ok(/title="Scale tf27 onto box-b — waits for the box: tf-2 holds the box"/.test(scWait) && /<span>Scale<\/span>/.test(scWait), 'a busy place scales too, saying it waits');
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

// 8. THE SETUP, compact (operator 2026-12-05: "include setup, default but allow change all params like max concurrency
//    etc. as it used to work in previous version but adjusted to new layout"): each setting's value, the recipe's
//    tested default where it differs, and the Settings toggle that brings the old editor into this cell
const items = [{ key: 'max_num_seqs', name: 'seats', text: '4', dflt: '8', differ: true, runs: null },
  { key: 'max_model_len', name: 'context', text: '131,072', dflt: '131,072', differ: false, runs: '65,536' }];
const sh8 = bg.bgSetupHtml('q', items, false);
ok(/seats <b>4<\/b>/.test(sh8) && /context <b>131,072<\/b>/.test(sh8), `every value (${sh8})`);
ok(/class="bg-set bg-set-diff"[^>]*title="[^"]*recipe default 8/.test(sh8), 'off the recipe default: marked, the default on hover');
ok(/recipe 8/.test(sh8), 'and said in the line');
ok(!/recipe 131,072/.test(sh8), 'at its default: no second number');
ok(/runs 65,536/.test(sh8), 'what it runs with, where that differs from the wish');
ok(/data-bg="settings" data-v="q"[^>]*aria-expanded="false"/.test(sh8) && />Settings</.test(sh8), 'the Settings toggle');
ok(/aria-expanded="true"/.test(bg.bgSetupHtml('q', items, true)), 'open: said');
ok(bg.bgSetupHtml('q', [], false).includes('data-bg="settings"'), 'no setting stated: the toggle alone');
ok(bg.bgSetupHtml('q', null, false) === '', 'no setup (a server with no switch): nothing');
ok(bg.bgLoadingHtml(B, ld({ name: 'waiting' }), 0, { setup: sh8, body: '' }).includes(sh8), 'a loading module carries it');
ok(bg.bgCardActs(srv('n', ['box-a'], 'chat', { name: 'running' }, { control: 'local' }), sh8).includes(sh8), "an engine card's footer carries it");
ok(bg.bgServerPill(B, B.servers[4], sh8).includes(sh8), 'a stopped server\'s pill carries it too: Start with these settings');
ok(!bg.bgServerPill(B, B.servers[4]).includes('bg-setup'), 'no setup given: the pill alone');
// 9. LOADING (operator 2026-12-05: "downloading weights, why no information of loading recipe status in matrix?"), from
//    origin/local's first take. RE-POINTED at the merge: a loading server's cell is the loading module (`bgLoadingHtml`,
//    section 7), so its bar and reason are checked there — the bar in GiB, as the module (and the panel) count bytes.
const dl = srv('q', ['box-b'], 'chat', { name: 'downloading', reason: 'downloading weights org/m@abc 2%', done: 5.3e8, total: 2.19e10, unit: 'bytes' }, { control: 'local' });
ok(!bg.bgServing(dl) && bg.bgServing(srv('r', ['box-a'], 'chat', { name: 'running' })), 'only a serving server gets its engine card');
const dp = bg.bgLoadingHtml(B, dl, 0, null);
ok(/downloading weights org\/m@abc 2%/.test(dp) && /0\.5 \/ 20\.4 GiB · 2%/.test(dp) && /<progress/.test(dp), 'downloading: its reason, a bar, 0.5 / 20.4 GiB');
const fl = bg.bgLoadingHtml(B, srv('q', ['box-b'], 'chat', { name: 'failed', reason: 'MODELS_DIR is not mounted' }, { control: 'local' }), 0, null);
ok(/bg-load-why">MODELS_DIR is not mounted/.test(fl) && !/<progress/.test(fl), 'failed: the reason whole, no bar without figures');
const un = bg.bgServerPill(B, srv('u', ['box-b'], 'chat', { name: 'unknown', reason: 'the box did not answer' }, { control: 'local' }));
ok(/bg-why">the box did not answer/.test(un), 'a pill (not loading) with a reason: the reason whole under its line');

// 10. ROW HEADERS (operator 2026-12-05: "make inference matrix more informative … on left no information, load balanced
// model?"): what a model row is — its name, the load balancer(s) it answers on, replicas serving N of M, the measured
// figures of the serving ones (the gateway's own, from /lb/status), and +1 where the document has a free place
const hb = doc();
hb.load_balancers[0].endpoint = { port: 8020, bind: '127.0.0.1', missing: null };
const row0 = bg.bgRows(hb, ['box-a', 'box-b'])[0];
const live = [{ server: 'tf', live: true, inflight: 3, tokens_per_s: 41.5 }, { server: 'tf-2', live: false, inflight: 0, tokens_per_s: null }];
const h0 = bg.bgRowHead(hb, row0, ['box-a', 'box-b'], live);
eq([h0.name, h0.model, h0.up, h0.of], ['tf27', 'Qwen 27B · TensorFold', 1, 2], 'name, model, 1 of 2 boxes serving (one server a box)');
eq(h0.lbs, [{ name: 'chat', task: 'chat', default: true, port: 8020, known: true, col: 'var(--lb-0)', ctx: 131072, ctxBy: 'tf', ctxWhy: '', ctxPending: false, ctxModel: 'q27', ctxMax: 262144, ctxErr: '' }], 'answers on chat: default, its own port, its colour on the board, its established window');
ok(bg.bgHeadHtml(h0, 0).includes('chat · default · :8020 · 131,072 ctx'), 'the row head says each load balancer\'s established window (lb_window.py)');
ok(bg.bgHeadHtml(h0, 0).includes('runs a 131,072-token context window, as tf reports it'), 'and its hover says who established it');
{
  // THE (load balancer, model)'s WINDOW CONTROL (review 4 MUST 3): "window" on the row head; open, a number field + Set
  ok(bg.bgHeadHtml(h0, 0).includes('data-bg="winedit" data-lb="chat" data-m="q27"') && bg.bgHeadHtml(h0, 0).includes('>window</button>'),
    'a small "window" control on each chat load balancer of the row');
  bg.bgState.win = 'chat\tq27';
  const open = bg.bgHeadHtml(h0, 0);
  ok(open.includes('class="bg-win-n" type="number" min="1" max="262144" value="131072"') && open.includes('data-bg="winset" data-lb="chat" data-m="q27" data-max="262144"'),
    'open: a number field (at most the model\'s max) and Set — no dialog');
  bg.bgState.win = null;
  eq(bg.bgWindowCheck('0', 262144), 'the window is a positive whole number of tokens', 'refused in the bar: not positive');
  eq(bg.bgWindowCheck('300000', 262144), "300,000 is above this model's max_model_len, 262,144", 'refused in the bar: above the max');
  eq(bg.bgWindowCheck('65536', 262144), '', 'a window that fits: sent');
  const err = (() => { const d = doc(); d.servers.find((x) => x.name === 'tf').window.model_window.records_error = 'bad JSON'; return d; })();
  ok(bg.bgHeadHtml(bg.bgRowHead(err, row0, ['box-a', 'box-b'], live), 0).includes('windows file unreadable'), 'the unreadable records file: a notice on the row');
}
{
  const mw = (w) => { const d = doc(); d.servers.find((x) => x.name === 'tf').window.model_window = w; return d; };
  const none = mw(null);
  const hn = bg.bgRowHead(none, row0, ['box-a', 'box-b'], live);
  ok(bg.bgHeadHtml(hn, 0).includes('chat · default · no window yet'), 'nothing live: no window yet, never a number');
  const why = mw({ context_length: null, server: null, pending: false, why: 'only broker servers are live (b1): a broker\'s server never establishes it' });
  const over = mw({ context_length: 65536, server: 'tf-2', pending: false, why: 'tf has served longer, but its window cannot be known (stale report): held out — 65,536 was established by tf-2' });
  const pend = bg.bgHeadHtml(bg.bgRowHead(mw({ context_length: 65536, server: 'tf-2', pending: true, why: 'held by tf-2, a start still on its way up' }), row0, ['box-a', 'box-b'], live), 0);
  ok(pend.includes('65,536 ctx (starting)') && pend.includes('held by tf-2, a start on its way up'), 'a pending window: said as one, and by whom');
  const oh = bg.bgHeadHtml(bg.bgRowHead(over, row0, ['box-a', 'box-b'], live), 0);
  ok(oh.includes('65,536 ctx ⚠') && oh.includes('tf has served longer, but its window cannot be known (stale report)'),
    'an unreadable incumbent passed over: marked, and the hover says who and why');
  ok(bg.bgHeadHtml(bg.bgRowHead(why, row0, ['box-a', 'box-b'], live), 0).includes('no window yet: only broker servers are live (b1)'),
    'no window: the hover says why (only brokers live, a window nobody can know)');
}
{
  // CANNOT HOLD THE WINDOW (SHOULD 3): said on the stopped pill and as Start's hover before anyone presses it
  const unfit = "gui on solo cannot run load balancer chat's context window of 262,144 tokens";
  const pill = bg.bgServerPill(hb, srv('gui', ['box-a'], 'chat', { name: 'off' }, { window: { load_balancer: 'chat', context_length: 262144, serves: null, problem: '', unfit } }));
  ok(pill.includes('bg-why bg-bad') && pill.includes('data-bg="start" data-v="gui" title="gui on solo cannot run load balancer chat'), 'the unfit reason on the pill and on Start');
  const fixed = "gui would run a 131,072-token window (servers.gui.launch.max_model_len in the fleet file), and load balancer chat's is 65,536";
  const fp = bg.bgServerPill(hb, srv('gui', ['box-a'], 'chat', { name: 'off' }, { window: { load_balancer: 'chat', context_length: 65536, established_by: 'inkling', problem: '', unfit: '', fixed } }));
  ok(fp.includes('bg-why bg-bad') && fp.includes('gui would run a 131,072-token window'), 'the fixed conflict on the pill before Start');
  ok(fp.includes('data-bg="startat" data-v="gui" data-w="65536"') && fp.includes('>Start at 65,536</button>'),
    'the one-click start at the window: an explicit, labelled operator action');
  ok(!pill.includes('data-bg="startat"'), 'never offered where it cannot hold the window (unfit)');
}
{
  // OFF ITS LOAD BALANCER'S WINDOW: the pill says the routing refusal's words, both numbers (lb_window.py)
  const problem = "tf serves a 65,536-token window, and load balancer chat's is 131,072 (established by tf-2): not routed to until it runs at 131,072 (start it again)";
  const off = srv('tf', ['box-a'], 'chat', { name: 'running' }, { window: { load_balancer: 'chat', context_length: 131072, serves: 65536, problem } });
  ok(bg.bgServerPill(hb, off).includes('bg-why bg-bad') && bg.bgServerPill(hb, off).includes('65,536-token window'), 'the pill names both numbers');
  ok(bg.bgServerPill(hb, off).includes('data-bg="restartat" data-v="tf" data-w="131072"') && bg.bgServerPill(hb, off).includes('>Restart at 131,072</button>'),
    'off its window: the explicit "Restart at W"');
  ok(!bg.bgServerPill(hb, Object.assign({}, off, { control: 'broker' })).includes('restartat'), 'never for a broker\'s server');
  // SET WINDOW TO W (review 3 MUST 1): the operator's explicit, labelled move of the (load balancer, model)'s record
  const offm = srv('tf', ['box-a'], 'chat', { name: 'running' }, { window: { load_balancer: 'chat', model: 'q', context_length: 131072, serves: 65536, problem } });
  ok(bg.bgServerPill(hb, offm).includes('data-bg="setwindow" data-lb="chat" data-m="q" data-w="65536"') && bg.bgServerPill(hb, offm).includes('>Set window to 65,536</button>'),
    'off its window: "Set window to W" moves the record to what it serves');
  ok(!bg.bgServerPill(hb, Object.assign({}, offm, { control: 'broker' })).includes('setwindow'), 'never from a broker\'s server');
  const fixm = srv('gui', ['box-a'], 'chat', { name: 'off' }, { window: { load_balancer: 'chat', model: 'q', context_length: 65536, own: 131072, problem: '', unfit: '', fixed: 'its own differs' } });
  ok(bg.bgServerPill(hb, fixm).includes('data-bg="setwindow" data-lb="chat" data-m="q" data-w="131072"'), 'stopped with its own window: set the window to its own');
  ok(!bg.bgServerPill(hb, srv('tf', ['box-a'], 'chat', { name: 'running' }, { window: { load_balancer: 'chat', context_length: 131072, serves: 131072, problem: '' } })).includes('bg-bad'),
    'on its window: no reason drawn');
}
eq(h0.unrouted, 1, 'one replica on no load balancer: counted, not hidden');
eq(h0.figs, { inflight: 3, seats: 8, tps: 41.5, live: 1 }, 'figures of the serving replicas only, summed');
const noTps = bg.bgRowHead(hb, row0, ['box-a', 'box-b'], [{ server: 'tf', live: true, inflight: 1, tokens_per_s: null }]);
eq(noTps.figs.tps, null, 'a serving replica with no tok/s measured: no total tok/s (never a partial sum or a zero)');
const twoUp = doc(); twoUp.servers.find((x) => x.name === 'tf-2').phase = { name: 'running' };
const h2 = bg.bgRowHead(twoUp, row0, ['box-a', 'box-b'], [{ server: 'tf', live: true, inflight: 3, tokens_per_s: 40 }, { server: 'tf-2', live: true, inflight: 1, tokens_per_s: 2 }]);
eq([h2.up, h2.figs], [2, { inflight: 4, seats: 16, tps: 42, live: 2 }], 'two serving: summed across them');
eq(bg.bgRowHead(hb, row0, ['box-a', 'box-b'], []).figs, null, 'no status read for any serving replica: no figures (not zeros)');
{
  // A DECISION row's dock figure is the decision's own: requests a minute, never generated tok/s (it generates no text)
  const dd = doc();
  dd.recipes.forEach((r) => { r.task = 'decision'; });
  dd.servers.forEach((x) => { x.task = 'decision'; });
  const dec = (rpm) => [{ server: 'tf', live: true, inflight: 3, tokens_per_s: 0, throughput: { decision: { requests_per_min: rpm } } }];
  const dh = bg.bgRowHead(dd, bg.bgRows(dd, ['box-a', 'box-b'])[0], ['box-a', 'box-b'], dec(42.4));
  eq(dh.figs, { inflight: 3, seats: 8, rpm: 42.4, live: 1 }, 'a decision row: in flight and requests a minute, no tok/s');
  const html = bg.bgHeadHtml(dh, 0);
  ok(html.includes('<b>3</b>/8 in flight · <b>42.4</b> req/min') && !/tok\/s/.test(html), 'said as requests a minute');
  eq(bg.bgRowHead(dd, bg.bgRows(dd, ['box-a', 'box-b'])[0], ['box-a', 'box-b'], dec(null)).figs.rpm, null, 'not measured: no total, never a zero');
  ok(!/in flight · /.test(bg.bgHeadHtml(bg.bgRowHead(dd, bg.bgRows(dd, ['box-a', 'box-b'])[0], ['box-a', 'box-b'], dec(null)), 0)), 'and not drawn');
}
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
ok(/1 of 2/.test(hh0) && /serving/.test(hh0), 'replicas serving N of M');
const hh0t = hh0.replace(/<[^>]+>/g, '');
ok(/3\/8 in flight/.test(hh0t) && /41\.5 tok\/s/.test(hh0t), 'in flight / seats and tok/s');
ok(/1 on no load balancer/.test(hh0), 'an unrouted replica said');
ok(!/data-bg="scale"/.test(hh0), 'no +1 without a free place');
const hsh = bg.bgHeadHtml(hs, 0);
ok(/data-bg="scale"/.test(hsh) && /data-v="tf27"/.test(hsh) && /data-box="box-b"/.test(hsh) && /\+1/.test(hsh), '+1 starts the row on that place');
ok(/box-b/.test(hsh), '+1 names the box it starts on');
ok(/title="Scale tf27 onto box-b"/.test(hsh), 'the +1 of a row that runs: Scale <model> onto <box>');
const hOff = doc(); hOff.servers = hOff.servers.filter((x) => x.name !== 'tf-2' && x.name !== 'loose'); hOff.servers.find((x) => x.name === 'tf').phase = { name: 'off' };
const hso = bg.bgHeadHtml(bg.bgRowHead(hOff, bg.bgRows(hOff, ['box-a', 'box-b'])[0], ['box-a', 'box-b'], []), 0);
ok(/title="Run tf27 on box-b"/.test(hso) && !/Scale/.test(hso), 'nothing of the row runs: the +1 says Run <model> on <box>');
ok(!/tok\/s/.test(bg.bgHeadHtml(noTps, 0).replace(/<[^>]+>/g, '')), 'no measured tok/s: no number drawn (the hover says why)');
ok(!/cluster/i.test(hh0 + hsh), 'a server is never called a cluster');
const esc = bg.bgHeadHtml(bg.bgRowHead(null, { key: 's:<b>x', recipe: null }, [], []), 0);
ok(!/<b>x/.test(esc) && /&lt;b&gt;x/.test(esc), 'escaped');
// the phone's slim line above each row's cells
const line = bg.bgHeadLine(h0);
ok(/tf27/.test(line) && /1 of 2/.test(line) && /chat/.test(line), 'phone line: name · N of M · load balancer');
// the styles: sticky beside a scrolled matrix, a slim line on a narrow fleet
ok(/\.bg-heads[^{]*\{[^}]*position:\s*sticky/.test(css) && /left:\s*0/.test(css), 'the header column stays put when the matrix scrolls');
ok(/@container fleet/.test(css), 'by the fleet section\'s width (a container), not the window\'s');
ok(/data-label/.test(css) && /attr\(data-label\)/.test(css), 'narrow: the header collapses into a label line over each row\'s cells');
// 9. A SQUARE MATRIX THE PAGE SCROLLS OVER (operator 2026-12-05: "try to keep square matrix grid, if can't fit then
// make each scrollable" — then: "scroll on grid prevents general scroll, not good UX"): every model cell one fixed
// height; what is taller is CLIPPED — never a scroll container, so the wheel always moves the page — with a fade and a
// "Show all" that grows that cell in place (its row grows), "Show less" / Esc closing it again
ok(/--bg-cell-h:\s*\d+px/.test(css), 'one cell height, a token');
// …then (operator 2026-12-09: "how can we view more sparsed"): a row is as tall as its tallest cell, never
// more — the token is the CAP, not a fixed height, so a row of empty slots or a stopped server's note is not 680 px
ok(!/(?:^|[;{\s])height:\s*var\(--bg-cell-h\)/.test(css), 'no model cell is held at the cap: a row takes its content\'s height');
ok(/max-height:\s*var\(--bg-cell-h\)/.test(css), 'on a narrow fleet: never taller than it');
const cellRule = (css.match(/\.machine-slot > \.bg-cell\[data-row\], \.machine-slot > \.span-engines:not\(:empty\) \{([^}]*)\}/) || [])[1] || '';
ok(/overflow:\s*hidden;/.test(cellRule) && /position:\s*relative/.test(cellRule), 'a cell clips (no scroll), positioned for its bar');
ok(!/overflow:\s*hidden auto|overscroll-behavior|animation-timeline/.test(css.replace(/overscroll-behavior-x/g, '')),
  'no cell scrolls, none holds the page\'s scroll, no scroll-driven fade left');
ok(/\.bg-cell\.bg-open\s*\{[^}]*height:\s*auto[^}]*max-height:\s*none/.test(css), 'an open cell takes its content\'s height');
ok(/\.bg-more\s*\{[^}]*position:\s*absolute[^}]*linear-gradient/.test(css), 'collapsed: the bar sits on the cell\'s bottom edge over a fade');
ok(/\.bg-more\s*\{[^}]*pointer-events:\s*none/.test(css) && /\.bg-more-btn\s*\{[^}]*pointer-events:\s*auto/.test(css),
  'the fade lets a click through to what is under it; only the button takes one');
ok(/\.bg-open > \.bg-more\s*\{[^}]*position:\s*static/.test(css), 'open: the bar follows the content');
ok(/\.bg-more-btn:focus-visible/.test(css), 'the button shows its focus');
// the facts: clipped past the cap (a pixel of rounding is not "more"), and how much is hidden
eq(bg.bgClipFacts(500, 680), { clipped: false, more: 0 }, 'fits: no bar');
eq(bg.bgClipFacts(681, 680), { clipped: false, more: 0 }, 'a rounding pixel is not more');
eq(bg.bgClipFacts(900.4, 680), { clipped: true, more: 220 }, 'taller: clipped, 220 px under the edge');
// the words: a real button, its state for a screen reader, the hidden height as the figure
const w0 = bg.bgMoreWords({ clipped: true, more: 220 }, false);
eq([w0.label, w0.fig, w0.expanded], ['Show all', '+220 px', 'false'], 'collapsed words');
const w1 = bg.bgMoreWords({ clipped: true, more: 220 }, true);
eq([w1.label, w1.fig, w1.expanded], ['Show less', '', 'true'], 'open words');
ok(/Esc/.test(w1.title) && /220/.test(w0.title), 'the hover says the key and the figure');
const mh = bg.bgMoreHtml();
ok(/<button type="button" class="bg-more-btn" data-bg-more aria-expanded="false"/.test(mh), 'a real button, closed');
// one cell, synced on a fake DOM: the bar appears only when clipped (an empty cell stays :empty), its words follow
// the state in place (the focused button is never rebuilt), a fitting cell sheds its bar and its open state
{
  const mk = (cls) => {
    const set = new Set(cls || []);
    return { add: (c) => set.add(c), remove: (c) => set.delete(c), contains: (c) => set.has(c),
      toggle: (c, on) => { if (on === undefined ? !set.has(c) : on) set.add(c); else set.delete(c); return set.has(c); } };
  };
  const attrs = () => { const a = {}; return { setAttribute: (k, v) => { a[k] = String(v); }, getAttribute: (k) => (k in a ? a[k] : null) }; };
  const el = (cls, h, top) => Object.assign({ classList: mk(cls), offsetTop: top || 0, offsetHeight: h, dataset: {} }, attrs());
  document.createElement = () => {
    const bar = el(['x'], 30, 0);
    const btn = el([], 20, 0); const lab = { textContent: '' }; const fig = { textContent: '' };
    Object.defineProperty(bar, 'innerHTML', { set(v) { bar.html = v; } });
    bar.querySelector = (q) => (q === '.bg-more-btn' ? btn : q === '.bg-more-l' ? lab : q === '.bg-more-f' ? fig : null);
    bar.btn = btn; bar.lab = lab; bar.fig = fig;
    return bar;
  };
  const cell = { classList: mk(), children: [el([], 400, 0), el([], 500, 410)], scrollTop: 37, dataset: {} };
  cell.querySelector = (q) => (q === ':scope > .bg-more' ? cell.children.find((k) => k.classList.contains('bg-more')) || null : null);
  cell.appendChild = (k) => { cell.children = cell.children.filter((x) => x !== k).concat([k]); };
  cell.removeChild = (k) => { cell.children = cell.children.filter((x) => x !== k); };
  bg.bgClipCell(cell, 680);
  const bar = cell.children[cell.children.length - 1];
  ok(cell.classList.contains('bg-clipped') && bar.classList.contains('bg-more'), 'clipped: the bar is the cell\'s last child');
  ok(bar.lab.textContent === 'Show all' && bar.fig.textContent === '+230 px' && bar.btn.getAttribute('aria-expanded') === 'false',
    `the words: ${bar.lab.textContent} ${bar.fig.textContent}`);
  ok(cell.scrollTop === 0, 'a collapsed cell is shown from its top (a focus or a find may have scrolled it)');
  bg.bgCellOpen(cell, true);
  bg.bgClipCell(cell, 680);
  ok(cell.classList.contains('bg-open') && bar.lab.textContent === 'Show less' && bar.btn.getAttribute('aria-expanded') === 'true',
    'open: the same button, its words changed in place');
  ok(cell.children.filter((x) => x.classList.contains('bg-more')).length === 1, 'never a second bar');
  cell.children = [el([], 300, 0), bar];
  bg.bgClipCell(cell, 680);
  ok(!cell.classList.contains('bg-clipped') && !cell.classList.contains('bg-open') && !cell.children.includes(bar),
    'fits again: no bar, not open — an empty cell stays :empty');
  // grown by the operator's own click inside it (a queue's "Show all", Settings): it opens with it
  cell.children = [el([], 300, 0)];
  bg.bgClipCell(cell, 680);
  cell.dataset.bgGrow = '300';
  cell.children = [el([], 900, 0)];
  bg.bgClipCell(cell, 680);
  ok(cell.classList.contains('bg-open') && !('bgGrow' in cell.dataset), 'what the operator opened inside a cell opens the cell');
  bg.bgCellOpen(cell, false);
  cell.dataset.bgGrow = '900';
  cell.children = [el([], 900, 0), cell.children[1]];
  bg.bgClipCell(cell, 680);
  ok(!cell.classList.contains('bg-open'), 'a click that grew nothing does not');
}
ok(/\.bg-none\s*\{[^}]*dashed/.test(css), 'an empty cell: a dashed placeholder, not collapsed');

// 11. ONE ROW OPEN AT A TIME (operator 2026-12-16): a chevron on each row head opens that row and every other is
// COMPACT (fixed-height cells); the open key is kept in this browser (lb.gridOpen), default none: every row compact.
// Rows are dragged by a grip (lb.gridOrder), never sorted by what runs.
{
  const Bf = doc();
  const hUp = bg.bgRowHead(Bf, { key: 'r:tf27', recipe: 'tf27', label: 'tf27' }, ['box-a', 'box-b'], []);
  const Bs = doc();
  Bs.servers.forEach((x) => { if (x.recipe === 'tf27') x.phase = { name: x.name === 'tf' ? 'box off' : 'off', reason: '' }; });
  const hOff = bg.bgRowHead(Bs, { key: 'r:tf27', recipe: 'tf27', label: 'tf27' }, ['box-a', 'box-b'], []);
  // bgFolded: every row but the open one is compact — what runs does not matter
  eq(bg.bgFolded(null, 'r:tf27'), true, 'nothing open: every row compact, a running one too');
  eq(bg.bgFolded('r:tf27', 'r:tf27'), false, 'the open row');
  eq(bg.bgFolded('r:ears', 'r:tf27'), true, 'another row open: this one compact');
  eq(bg.bgFolded(null, 'r:stopped-one'), true, 'a stopped row is compact too');
  const open = bg.bgHeadHtml(hUp, 0, { key: 'r:tf27', folded: false });
  ok(/<button type="button" class="bg-fold" data-bg-fold="r:tf27" aria-expanded="true"/.test(open), 'a real button, open');
  ok(!/bg-head-folded/.test(open), 'open: the whole head');
  const shut = bg.bgHeadHtml(hOff, 0, { key: 'r:tf27', folded: true });
  ok(/aria-expanded="false"/.test(shut) && /class="bg-head bg-head-folded"/.test(shut), 'compact: the head says so');
  ok(/title="[^"]*(open|show)[^"]*"/i.test(shut), 'the hover says what a click does');
  ok(/class="bg-head"/.test(bg.bgHeadHtml(hUp, 0)), 'no fold given: the head as before');
  // THE GRIP in the head
  ok(/<button type="button" class="bg-grip" data-bg-grip="r:tf27"/.test(open) && /<button type="button" class="bg-grip" data-bg-grip="r:tf27"/.test(shut), 'a grip button on the open and the compact head');
  const gripTag = (open.match(/<button[^>]*data-bg-grip[^>]*>/) || [''])[0];
  ok(/aria-label="move tf27: arrow up or down"/.test(gripTag), 'the grip is labelled for a screen reader: it names the row and the arrows');
  ok(/title="[^"]*drag to move tf27[^"]*"/.test(gripTag), 'the grip\'s hover says drag');
  ok(!/draggable/.test(open) && !/draggable/.test(shut), 'no HTML5 draggable: a pointer drag (touch works too)');
  ok(/bg-grip-mark/.test(open), 'the six dots are drawn');
  ok(!/data-bg-grip/.test(bg.bgHeadHtml(hUp, 0)), 'no fold given (no row key): no grip');
  ok(gripTag.indexOf('data-bg-grip="r:tf27"') > -1 && open.indexOf('bg-head-name') < open.indexOf('data-bg-grip'), 'the grip sits after the name, in the head\'s top line');
  // the stores: this browser's choice, every touch wrapped
  eq([bg.BG_OPEN_KEY, bg.BG_ORDER_KEY], ['lb.gridOpen', 'lb.gridOrder'], 'one key each');
  const mem = {};
  global.localStorage = { getItem: (k) => (k in mem ? mem[k] : null), setItem: (k, v) => { mem[k] = String(v); } };
  bg.bgOpenStore.visit = undefined;
  eq(bg.bgOpenStore.get(), null, 'nothing kept: every row compact');
  bg.bgOpenStore.set('r:tf27');
  eq(mem['lb.gridOpen'], '"r:tf27"', 'kept in the browser');
  bg.bgOpenStore.visit = undefined;
  eq(bg.bgOpenStore.get(), 'r:tf27', 'a new visit reads it back');
  bg.bgOpenStore.set(null);
  bg.bgOpenStore.visit = undefined;
  eq(bg.bgOpenStore.get(), null, 'all closed is kept as well');
  mem['lb.gridOpen'] = '42'; bg.bgOpenStore.visit = undefined;
  eq(bg.bgOpenStore.get(), null, 'a kept value of the wrong type is none');
  mem['lb.gridOpen'] = '{not json'; bg.bgOpenStore.visit = undefined;
  eq(bg.bgOpenStore.get(), null, 'unreadable: none');
  bg.bgOrderStore.visit = undefined;
  mem['lb.gridOrder'] = JSON.stringify(['r:b', 'r:a']);
  eq(bg.bgOrderStore.get(), ['r:b', 'r:a'], 'the order read back');
  mem['lb.gridOrder'] = JSON.stringify(['r:b', 7]); bg.bgOrderStore.visit = undefined;
  eq(bg.bgOrderStore.get(), [], 'an order with a non-key in it is none');
  mem['lb.gridOrder'] = JSON.stringify({ a: 1 }); bg.bgOrderStore.visit = undefined;
  eq(bg.bgOrderStore.get(), [], 'an order that is not a list is none');
  global.localStorage = { getItem: () => { throw new Error('blocked'); }, setItem: () => { throw new Error('blocked'); } };
  bg.bgOpenStore.visit = undefined; bg.bgOrderStore.visit = undefined;
  eq(bg.bgOpenStore.get(), null, 'a browser that throws on reading: none');
  bg.bgOpenStore.set('r:x');
  eq(bg.bgOpenStore.get(), 'r:x', 'a browser that keeps nothing: the open row lasts the visit');
  bg.bgOrderStore.set(['r:b', 'r:a']);
  eq(bg.bgOrderStore.get(), ['r:b', 'r:a'], 'and the order');
  delete global.localStorage;
  bg.bgOpenStore.visit = undefined; bg.bgOrderStore.visit = undefined;
  eq(bg.bgOpenStore.get(), null, 'no localStorage at all: none');
  // the CSS: at EVERY width a compact cell is ONE fixed height; its head keeps its name and figures
  const outside = css.replace(/@container[^{]*\{[\s\S]*?\n\}/g, '');       // what is not inside a container block
  ok(/\.machine-slot > \.bg-cell\.bg-folded\s*\{[^}]*max-height:\s*var\(--bg-compact-h\)/.test(outside), 'a compact cell is capped at --bg-compact-h, whatever the width (not only in the matrix)');
  ok(/\.bg-cell\.bg-folded:has\(\.bg-engine\)\s*\{[^}]*height:\s*var\(--bg-compact-h\)/.test(outside), 'one with an engine card is exactly that tall');
  ok(/\.bg-cell\.bg-folded:not\(:has\(\.bg-engine, \.bg-load, \.bg-pill\)\)\s*\{[^}]*max-height:\s*var\(--bg-compact-line-h\)/.test(outside), 'one without (and without a module or a pill that holds a button) is one line');
  ok(/\.bg-cell\.bg-folded\s*\{[^}]*overflow:\s*hidden/.test(outside) && /\.bg-cell\.bg-folded\s*\{[^}]*cursor:\s*pointer/.test(outside), 'it clips and is clickable');
  ok(!/\.bg-cell\.bg-folded > \*\s*\{[^}]*display:\s*none/.test(css), 'a compact cell is no longer emptied');
  // ITEM 2: what the operator must act on is never hidden in a compact cell
  const hide = (css.match(/\.bg-cell\.bg-folded > \.bg-more,[^{]*\{[^}]*display:\s*none/) || [''])[0];
  ok(hide && !/bg-load-acts/.test(hide) && !/bg-load-why/.test(hide) && !/\.bg-pill(?![-\w])/.test(hide.replace(/\.bg-pill-setup/g, '')), 'Retry / Stop (.bg-load-acts), the failure line and the pill (Start) stay in a compact cell');
  ok(/\.bg-cell\.bg-folded \.bg-load-why\s*\{[^}]*-webkit-line-clamp:\s*2/.test(css), 'a failure line is two lines at most, kept');
  // ITEM 6: five compact tiles, EVERY WORD AND EVERY FIGURE WHOLE (UX audit 2026-12-22). Each tile's track is never
  // narrower than what the tile says (`min-content`): with five fixed shares of a 290px card a four-digit prefill
  // ("1,034") lost its last digit to the tile's own clip and KV at "100" read "10(" — a figure cut mid-number is a
  // wrong figure. So a tile no longer clips at all; "generated" is said short, the queue's "/8 seats · fits 4" and
  // KV's "· cached …" keep their first half (`.t-also`), a graph's mark is the open row's, and nothing ends in "…".
  const tileRule = (css.match(/\.bg-cell\.bg-folded \.tiles5 > \.tile\s*\{([^}]*)\}/) || ['', ''])[1];
  ok(tileRule && !/overflow:\s*hidden/.test(tileRule), `a compact tile never clips its figure: ${tileRule}`);
  const five = (css.match(/\.bg-cell\.bg-folded \.tiles5\s*\{[^}]*grid-template-columns:([^;]*);/) || ['', ''])[1];
  ok((five.match(/minmax\(min-content, [\d.]+fr\)/g) || []).length === 5 && !/repeat\(|minmax\(0/.test(five), `five tracks, each at least what its tile says: ${five}`);
  ok(/\.bg-cell\.bg-folded \.tiles5 > \.tile > \.t-head\s*\{[^}]*min-width:\s*min-content/.test(css), 'a head is as wide as its label and figure need: it is what sizes the track');
  ok(!/\.bg-cell\.bg-folded \.tiles5 \.tile \*\s*\{[^}]*min-width:\s*0/.test(css), 'nothing inside a compact tile is allowed to shrink under its text');
  ok(/\.bg-cell\.bg-folded \.tiles5 > \.tile > :is\(\.t-graph, \.t-note\)\s*\{[^}]*min-width:\s*0/.test(css), 'the graph and the note take the track\'s width, they never set it');
  ok(!/\.bg-cell\.bg-folded \.tiles5[^{]*\{[^}]*text-overflow:\s*ellipsis/.test(css), 'no compact tile text is cut with an ellipsis');
  ok(/\.bg-cell\.bg-folded \.tiles5 \.t-head\[data-short\]::before\s*\{[^}]*content:\s*attr\(data-short\)/.test(css)
    && /\.bg-cell\.bg-folded \.tiles5 \.t-head\[data-short\] > \.t-label\s*\{[^}]*display:\s*none/.test(css), 'a tile with a short label shows it in place of the long one');
  ok(/\.bg-cell\.bg-folded \.tiles5 \.t-also, \.bg-cell\.bg-folded \.tiles5 \.t-mark\s*\{[^}]*display:\s*none/.test(css), 'a unit\'s second half (KV\'s cached share, the queue\'s "seats · fits") and the graphs\' marks are the open row\'s');
  // ITEM 1: the narrow bar is shown only where the head column is gone
  ok(/\.bg-rowbar\s*\{\s*display:\s*none;\s*\}/.test(css) && /@container fleet \(max-width: 719\.98px\)\s*\{\s*\.bg-rowbar\s*\{\s*display:\s*flex/.test(css), 'the narrow bar: hidden in the matrix, shown below 720 px');
  ok(/\.bg-rowbar-mv:focus-visible/.test(css) && /\.bg-live\s*\{[^}]*clip:/.test(css), 'its buttons show their focus; the live region is for screen readers only');
  ok(/\.bg-cell\.bg-folded \.tiles5 > \.tile:nth-child\(4\)\s*\{[^}]*border-left:\s*1px solid var\(--line\)/.test(css), 'a tile\'s rule is the line colour, no --rule as a colour');
  ok(/#lb-backends\s*\{[^}]*--bg-compact-h:\s*[\d.]+rem[^}]*--bg-compact-line-h:\s*[\d.]+rem/.test(css), 'both heights are tokens, in rem');
  ok(/#lb-backends\s*\{[^}]*--bg-compact-h:\s*[\d.]+rem[^}]*--bg-compact-line-h:\s*[\d.]+rem/.test(css), 'both heights are tokens, in rem');
  // NO JUMP: a card head never wraps to a second line, its text clips instead
  ok(/\.bg-cell \.card-head\s*\{[^}]*flex-wrap:\s*nowrap/.test(css), 'a cell\'s card head stays one line');
  ok(/\.bg-cell \.t-val\s*\{[^}]*white-space:\s*nowrap/.test(css), 'a figure stays one line');
  ok(/\.bg-cell \.card-head \.box-id > \*\s*\{[^}]*white-space:\s*nowrap[^}]*text-overflow:\s*ellipsis/.test(css), 'a long name ends in an ellipsis');
  ok(/\.bg-head-lbs[^{]*\{[^}]*display:\s*none/.test(css), 'a compact head: no pills');
  ok(/\.bg-head-folded \.bg-head-plus[^{]*\{[^}]*display:\s*none/.test(css) || /\.bg-head-folded \.bg-head-plus\s*\{[^}]*display:\s*none/.test(css.replace(/,\s*\.bg-head-folded/g, ' {} .bg-head-folded')),
    'a compact head: no +1 either (its name and figures only)');
  ok(/\.bg-grip\s*\{/.test(css) && /\.bg-grip:focus-visible/.test(css) && /@media \(pointer: coarse\)\s*\{\s*\.bg-grip\s*\{[^}]*44px/.test(css), 'the grip shows its focus and is a touch target');
  // THE OPEN CLICK: one row open at a time, kept, heads and cells take their class now
  {
    const cls = () => { const set = new Set(); return { toggle: (c, on) => { if (on) set.add(c); else set.delete(c); }, contains: (c) => set.has(c) }; };
    const mkHead = (k, row) => { const attrs = { 'aria-expanded': 'false' }; const btn = { setAttribute: (n, v) => { attrs[n] = v; }, attrs };
      return { dataset: { k, row: String(row) }, classList: cls(), btn, querySelector: (q) => (q === '[data-bg-fold]' ? btn : null) }; };
    const heads = [mkHead('r:a', 0), mkHead('r:tf27', 1), mkHead('r:c', 2)];
    const cells = { '0': [{ classList: cls() }], '1': [{ classList: cls() }, { classList: cls() }], '2': [{ classList: cls() }] };
    const host = { querySelectorAll: (q) => (q === '.bg-head[data-k]' ? heads : cells[(q.match(/data-row="(\d+)"/) || [])[1]] || []) };
    const mem = {};
    global.localStorage = { getItem: (k) => (k in mem ? mem[k] : null), setItem: (k, v) => { mem[k] = String(v); } };
    bg.bgOpenStore.visit = undefined;
    const shown = (i) => ({ head: heads[i].classList.contains('bg-head-folded'), exp: heads[i].btn.attrs['aria-expanded'], cells: cells[String(i)].every((c) => c.classList.contains('bg-folded')) });
    eq(bg.bgOpenRow('r:tf27', host), 'r:tf27', 'nothing open: the click opens that row');
    eq([shown(0), shown(1), shown(2)], [{ head: true, exp: 'false', cells: true }, { head: false, exp: 'true', cells: false }, { head: true, exp: 'false', cells: true }], 'it is the only open one: the others compact, head and cells');
    eq(JSON.parse(mem['lb.gridOpen']), 'r:tf27', 'kept in this browser');
    eq(bg.bgOpenRow('r:c', host), 'r:c', 'another row clicked: it takes the opening');
    eq([shown(0).head, shown(1).head, shown(2).head, shown(1).cells, shown(2).cells], [true, true, false, true, false], 'the first one closes as it opens');
    eq(bg.bgOpenRow('r:c', host), null, 'the open row clicked again: every row compact');
    eq([shown(0).head, shown(1).head, shown(2).head], [true, true, true], 'all compact');
    eq(JSON.parse(mem['lb.gridOpen']), null, 'kept as none');
    eq(bg.bgOpenRow('r:zz'), 'r:zz', 'no host: only kept');
    bg.bgOpenStore.set(null);
    // the chevron's click answers "is it folded now?"
    const chev = { dataset: { bgFold: 'r:tf27', row: '1' } };
    eq(bg.bgFoldToggle(chev, host), false, 'the chevron on a compact row: it is open now (not folded)');
    eq(bg.bgFoldToggle(chev, host), true, 'clicked again: folded');
    // MOVING a row: from the heads drawn, kept, then painted
    bg.bgOrderStore.visit = undefined; delete mem['lb.gridOrder'];
    const hostM = { querySelectorAll: (q) => (q === '.bg-heads .bg-head[data-k]' ? heads : []) };
    eq(bg.bgMoveRow(hostM, 'r:a', 1), ['r:tf27', 'r:a', 'r:c'], 'an arrow down: one place');
    eq(JSON.parse(mem['lb.gridOrder']), ['r:tf27', 'r:a', 'r:c'], 'the order is kept');
    eq(bg.bgMoveRow(hostM, 'r:a', -5), ['r:a', 'r:tf27', 'r:c'], 'past the top: the top (the heads drawn are still the old order)');
    eq(bg.bgMoveRow(hostM, 'r:c', 0, 'r:a', false), ['r:c', 'r:a', 'r:tf27'], 'dropped on the upper half of a head: before it');
    eq(bg.bgMoveRow(hostM, 'r:a', 0, 'r:c', true), ['r:tf27', 'r:c', 'r:a'], 'dropped on the lower half: after it');
    eq(bg.bgMoveRow(hostM, 'r:nope', 1), ['r:a', 'r:tf27', 'r:c'], 'a row not drawn: nothing moves');
    eq(JSON.parse(mem['lb.gridOrder']), ['r:tf27', 'r:c', 'r:a'], 'and nothing is kept for it');
    delete global.localStorage;
    bg.bgOpenStore.visit = undefined; bg.bgOrderStore.visit = undefined;
  }
  // THE LISTENERS: the page's own events on #lb-backends reach the open click and the grip's arrows
  {
    const listeners = [];
    const heads = ['r:x', 'r:y', 'r:z'].map((k) => ({ dataset: { k, row: '0' }, classList: { toggle() {} }, querySelector: () => null }));
    const hostEl = { addEventListener: (t, fn) => listeners.push([t, fn]), querySelectorAll: (q) => (q === '.bg-heads .bg-head[data-k]' ? heads : []),
      querySelector: () => null };
    const dropHead = { dataset: { k: 'r:z' }, getBoundingClientRect: () => ({ top: 0, height: 10 }), classList: { toggle() {}, remove() {} } };
    const doc2 = { getElementById: (id) => (id === 'lb-backends' ? hostEl : null), querySelector: () => null,
      elementFromPoint: () => ({ closest: () => dropHead }) };
    const winL = [];
    global.window = { addEventListener: (t, fn) => winL.push([t, fn]), removeEventListener: (t, fn) => { const i = winL.findIndex((x) => x[0] === t && x[1] === fn); if (i >= 0) winL.splice(i, 1); } };
    global.requestAnimationFrame = () => 0;
    global.CSS = { escape: (x) => x };
    const bg2 = new Function('document', 'fetch', `${board}\n${src}\n;return { bgOpenStore, bgOrderStore };`)(doc2, () => Promise.reject(new Error('no fetch')));
    const chev = { dataset: { bgFold: 'r:x', row: '0' } };
    const target = { closest: (q) => (q === '[data-bg-fold]' ? chev : null) };
    listeners.filter(([t]) => t === 'click').forEach(([, fn]) => { try { fn({ target }); } catch (e) { /* the clip listener needs a cell */ } });
    eq(bg2.bgOpenStore.get(), 'r:x', 'a click on the chevron opens its row through the page\'s own listener');
    // a click on a compact cell (not on its button) opens its row
    const cellEl = { dataset: { cell: 'r:y|box-a', row: '0' } };
    const onCell = { closest: (q) => (/bg-folded\[data-cell\]/.test(q) ? cellEl : null) };
    listeners.filter(([t]) => t === 'click').forEach(([, fn]) => { try { fn({ target: onCell }); } catch (e) { /* as above */ } });
    eq(bg2.bgOpenStore.get(), 'r:y', 'a click on a compact cell opens its row');
    const onBtn = { closest: (q) => (/bg-folded\[data-cell\]/.test(q) ? cellEl : /^button/.test(q) ? {} : null) };
    cellEl.dataset.cell = 'r:z|box-a';
    listeners.filter(([t]) => t === 'click').forEach(([, fn]) => { try { fn({ target: onBtn }); } catch (e) { /* as above */ } });
    eq(bg2.bgOpenStore.get(), 'r:y', 'a click on a button in it does not');
    // the grip's arrows
    const grip = { dataset: { bgGrip: 'r:x' }, focus() {} };
    const key = (k) => ({ key: k, target: { closest: (q) => (q === '[data-bg-grip]' ? grip : null) }, preventDefault() { key.prevented = true; } });
    listeners.filter(([t]) => t === 'keydown').forEach(([, fn]) => fn(key('ArrowDown')));
    eq(bg2.bgOrderStore.get(), ['r:y', 'r:x', 'r:z'], 'ArrowDown on the grip moves its row one place');
    ok(key.prevented === true, 'the page does not scroll with it');
    listeners.filter(([t]) => t === 'keydown').forEach(([, fn]) => fn(key('ArrowUp')));
    eq(bg2.bgOrderStore.get(), ['r:x', 'r:y', 'r:z'], 'ArrowUp moves it back');
    const before = JSON.stringify(bg2.bgOrderStore.get());
    listeners.filter(([t]) => t === 'keydown').forEach(([, fn]) => fn({ key: 'Enter', target: { closest: () => grip }, preventDefault() {} }));
    eq(JSON.stringify(bg2.bgOrderStore.get()), before, 'another key does nothing');
    ok(listeners.some(([t]) => t === 'pointerdown'), 'the drag starts on a pointer event');
    // ITEM 9: Esc cancels a drag in progress; without it the same drag drops
    {
      const gripEl = { dataset: { bgGrip: 'r:x' } };
      hostEl.querySelectorAll = (q) => (q === '.bg-heads .bg-head[data-k]' ? heads : []);
      heads.forEach((h) => { h.querySelector = () => null; });
      heads[0].dataset.k = 'r:x'; heads[1].dataset.k = 'r:y'; heads[2].dataset.k = 'r:z';
      const down = () => listeners.filter(([t]) => t === 'pointerdown').forEach(([, fn]) => fn({ button: 0, target: { closest: (q) => (q === '[data-bg-grip]' ? gripEl : null) }, preventDefault() {}, clientY: 100, clientX: 10 }));
      const fire = (t, e) => winL.filter(([n]) => n === t).forEach(([, fn]) => fn(e));
      bg2.bgOrderStore.set(['r:x', 'r:y', 'r:z']);
      const base = winL.length;
      down();
      ok(winL.some(([t]) => t === 'keydown'), 'a drag listens for Esc');
      fire('pointermove', { clientX: 10, clientY: 150 });
      let stopped = false;
      fire('keydown', { key: 'Escape', preventDefault() {}, stopPropagation() { stopped = true; } });
      ok(stopped, 'Esc is taken (the open-cell Esc does not also run)');
      fire('pointerup', { type: 'pointerup', clientX: 10, clientY: 150 });
      eq(bg2.bgOrderStore.get(), ['r:x', 'r:y', 'r:z'], 'Esc, then the release: nothing moved');
      eq(winL.length, base, 'every window listener of the drag is gone');
      down();
      fire('pointermove', { clientX: 10, clientY: 150 });
      fire('keydown', { key: 'Enter', preventDefault() {}, stopPropagation() {} });
      fire('pointerup', { type: 'pointerup', clientX: 10, clientY: 150 });
      eq(bg2.bgOrderStore.get(), ['r:y', 'r:z', 'r:x'], 'the same drag without Esc drops the row after the head under the pointer');
      bg2.bgOrderStore.set(['r:x', 'r:y', 'r:z']);
    }
    // ITEM 5: text selected: the click ends a selection, it opens nothing; a '|' in a key does not cut it
    global.window.getSelection = () => ({ toString: () => 'some words' });
    cellEl.dataset.cell = 'r:sel|box-a';
    listeners.filter(([t]) => t === 'click').forEach(([, fn]) => { try { fn({ target: onCell }); } catch (e) { /* as above */ } });
    eq(bg2.bgOpenStore.get(), 'r:y', 'text selected in a compact cell: its click opens nothing');
    global.window.getSelection = () => ({ toString: () => '' });
    cellEl.dataset.cell = 's:odd|name|box-a';
    listeners.filter(([t]) => t === 'click').forEach(([, fn]) => { try { fn({ target: onCell }); } catch (e) { /* as above */ } });
    eq(bg2.bgOpenStore.get(), 's:odd|name', 'a key with a "|": the box is what follows the LAST one');
    // ITEM 3: the settings editor, a field or a label in a compact cell is no click on the cell
    const ignored = [];
    const onAny = { closest: (q) => (/bg-folded\[data-cell\]/.test(q) ? cellEl : (ignored.push(q), null)) };
    listeners.filter(([t]) => t === 'click').forEach(([, fn]) => { try { fn({ target: onAny }); } catch (e) { /* as above */ } });
    const ign = ignored.find((q) => /^button/.test(q)) || '';
    ok(['.bg-settings-host', 'label', 'textarea', 'input', 'select', 'a'].every((x) => ign.split(/,\s*/).includes(x)), 'the click-ignore list holds the settings editor, label, textarea, input, select, a');
    // ITEM 1 / 9: the narrow bar's move buttons; Esc in a drag; the move said
    const bar = { dataset: { k: 'r:x' }, closest: () => null };
    const mvBtn = (by, off) => ({ dataset: { bgMove: String(by) }, getAttribute: (a) => (a === 'aria-disabled' && off ? 'true' : null), closest: (q) => (q === '.bg-rowbar' ? bar : null) });
    const clickOn = (btn) => listeners.filter(([t]) => t === 'click').forEach(([, fn]) => { try { fn({ target: { closest: (q) => (q === '[data-bg-move]' ? btn : null) } }); } catch (e) { /* as above */ } });
    bg2.bgOrderStore.set(['r:x', 'r:y', 'r:z']);
    clickOn(mvBtn(1));
    eq(bg2.bgOrderStore.get(), ['r:y', 'r:x', 'r:z'], 'the bar\'s down button moves its row down');
    clickOn(mvBtn(-1));
    eq(bg2.bgOrderStore.get(), ['r:x', 'r:y', 'r:z'], 'its up button moves it back');
    clickOn(mvBtn(-1, true));
    eq(bg2.bgOrderStore.get(), ['r:x', 'r:y', 'r:z'], 'an end button (aria-disabled) moves nothing');
    delete global.window; delete global.requestAnimationFrame; delete global.CSS;
  }
  // ITEM 8: a move is MERGED into the stored order — a row not drawn now keeps its place
  {
    eq(bg.bgMerged(['a', 'x', 'b', 'c'], ['a', 'b', 'c'], ['c', 'a', 'b']), ['c', 'x', 'a', 'b'], 'the drawn rows take their places in their new order; x keeps its place (second)');
    eq(bg.bgMerged([], ['a', 'b'], ['b', 'a']), ['b', 'a'], 'nothing stored: the new order');
    eq(bg.bgMerged(['x', 'a'], ['a', 'b', 'c'], ['b', 'c', 'a']), ['x', 'b', 'c', 'a'], 'drawn rows the list does not name yet go after it');
    eq(bg.bgMerged(['a', 'a', 'b'], ['a', 'b'], ['b', 'a']), ['b', 'a'], 'a doubled key is one');
    const mem = {};
    global.localStorage = { getItem: (k) => (k in mem ? mem[k] : null), setItem: (k, v) => { mem[k] = String(v); } };
    bg.bgOrderStore.visit = undefined;
    bg.bgOrderStore.set(['a', 'gone', 'b', 'c']);
    const names = { a: 'Alpha', b: 'Beta', c: 'Gamma' };
    const heads = ['a', 'b', 'c'].map((k) => ({ dataset: { k }, querySelector: (q) => (q === '.bg-head-name' ? { textContent: names[k] } : null) }));
    const said = [];
    const live = { setAttribute() {}, set textContent(v) { said.push(v); } };
    global.CSS = { escape: (x) => x };
    const hostM = { querySelectorAll: (q) => (q === '.bg-heads .bg-head[data-k]' ? heads : []),
      parentNode: { querySelector: () => live, insertBefore() {} } };
    bg.bgMoveRow(hostM, 'a', 2);
    eq(bg.bgOrderStore.get(), ['b', 'gone', 'c', 'a'], 'a row moved to the end: the key of a row not drawn stays in its place in the list');
    eq(said, ['Alpha moved to 3 of 3'], 'the move is said to the live region');
    bg.bgMoveRow(hostM, 'a', 0);
    eq(said.length, 1, 'a move that moves nothing says nothing');
    delete global.CSS;
    bg.bgOrderStore.visit = undefined; delete global.localStorage;
  }
  // ITEM 4 / 3: opening a row keeps the clicked row on screen; the settings editor of a row that goes compact closes
  {
    const mem = {};
    global.localStorage = { getItem: (k) => (k in mem ? mem[k] : null), setItem: (k, v) => { mem[k] = String(v); } };
    const scrolls = [];
    const frames = [];
    global.window = { scrollBy: (x, y) => { scrolls.push(y); top -= y; } };
    global.requestAnimationFrame = (fn) => { frames.push(fn); return 0; };
    let top = 300;
    const anchor = { getBoundingClientRect: () => ({ top }), isConnected: true };
    const cls = () => { const set = new Set(); return { toggle: (c, on) => { if (on) set.add(c); else set.delete(c); }, contains: (c) => set.has(c) }; };
    const head = (k, row) => ({ dataset: { k, row: String(row) }, classList: cls(), querySelector: () => null });
    const hs = [head('r:a', 0), head('r:b', 1)];
    const cs = { '0': [{ classList: cls() }], '1': [{ classList: cls() }] };
    const host = { querySelectorAll: (q) => (q === '.bg-head[data-k]' ? hs : cs[(q.match(/data-row="(\d+)"/) || [])[1]] || []) };
    bg.bgOpenStore.visit = undefined;
    // the page under the anchor shrinks as the other row closes: the toggle moves it 120 px up
    const realToggle = cs['0'][0].classList.toggle;
    cs['0'][0].classList.toggle = (c, on) => { realToggle(c, on); top = 180; };
    bg.bgOpenRow('r:b', host, anchor);
    eq(scrolls, [-120], 'the clicked row moved 120 px up: the page scrolls back by 120, in the same frame');
    eq(frames.length, 1, 'and is checked again after the next frame (the clip sync)');
    frames.shift()(); frames.shift()();
    eq(scrolls, [-120], 'nothing moved since: no second scroll');
    // no anchor: nothing measured, nothing scrolled
    scrolls.length = 0; bg.bgOpenRow('r:a', host);
    eq(scrolls, [], 'no anchor: no scroll');
    // a detached anchor is left alone
    top = 300; anchor.isConnected = false; frames.length = 0;
    bg.bgOpenRow('r:b', host, anchor);
    eq(scrolls.length, 0, 'an anchor that left the page: no scroll');
    delete global.window; delete global.requestAnimationFrame; delete global.localStorage;
    bg.bgOpenStore.visit = undefined;
  }
  // ITEM 3: the settings editor and a compact row
  {
    const cls = () => { const set = new Set(); return { toggle: (c, on) => { if (on) set.add(c); else set.delete(c); }, contains: (c) => set.has(c) }; };
    const mem = {};
    global.localStorage = { getItem: (k) => (k in mem ? mem[k] : null), setItem: (k, v) => { mem[k] = String(v); } };
    const cell = { classList: cls(), dataset: { cell: 'r:a|box-a', row: '0' } };
    const wrap = { closest: () => cell };
    const grid = { querySelector: (q) => (/\.bg-engine\[data-server="tf"\]/.test(q) ? wrap : null) };
    const realGet = document.getElementById;
    const ed = { parentNode: { insertBefore() {} } };
    const realCreate = document.createElement, realQSA = document.querySelectorAll;
    document.createElement = () => ({ addEventListener() {}, after() {}, hidden: false, nextSibling: null, parentNode: null });
    document.querySelectorAll = () => [];
    document.getElementById = (id) => (id === 'lb-backends' ? grid : id === 'cluster-settings' || id === 'cluster-action' ? ed : null);
    eq(bg.bgSettingsCell('tf'), cell, 'a server\'s cell is found from its engine card');
    eq(bg.bgSettingsCell('nope'), null, 'a server not drawn has none');
    const hd = (k, row) => ({ dataset: { k, row: String(row) }, classList: cls(), querySelector: () => null });
    const hs = [hd('r:a', 0), hd('r:b', 1)];
    const host = { querySelectorAll: (q) => (q === '.bg-head[data-k]' ? hs : /data-row="0"/.test(q) ? [cell] : []) };
    bg.bgOpenStore.visit = undefined;
    bg.bgState.settings = 'tf';
    bg.bgOpenRow('r:a', host);
    eq(bg.bgState.settings, 'tf', 'its row is the open one: the editor stays');
    bg.bgOpenRow('r:b', host);
    eq(bg.bgState.settings, null, 'its row went compact: the editor is closed');
    // no editor at all: nothing to close
    bg.bgState.settings = null;
    bg.bgOpenRow('r:a', host);
    eq(bg.bgState.settings, null, 'nothing open in it: untouched');
    document.getElementById = realGet; document.createElement = realCreate; document.querySelectorAll = realQSA;
    delete global.localStorage; bg.bgOpenStore.visit = undefined;
    const sjs = src.slice(src.indexOf('function bgSettingsMount'), src.indexOf('function bgDialog'));
    ok(/classList\.contains\('bg-folded'\)\) bgState\.settings = null/.test(sjs), 'a render that finds the editor in a compact cell closes it');
    ok(/bgOpenRow\(bgCellKey\(at\)/.test(sjs), 'opening the editor opens its row');
    eq([bg.bgCellKey({ dataset: { cell: 's:a|b|box-a' } }), bg.bgCellKey({ dataset: { cell: 'r:x|box-a' } }), bg.bgCellKey({ dataset: {} })], ['s:a|b', 'r:x', ''], 'a cell\'s row key is all before the last "|"');
  }
  // ITEM 1 / 7: the narrow bar: real controls in the row's cell, a fixed label with aria-expanded for the state
  {
    const h = bg.bgRowHead(doc(), { key: 'r:tf27', recipe: 'tf27', label: 'tf27' }, ['box-a', 'box-b'], []);
    const bar = (shut, ri, n) => bg.bgRowBarHtml(h, { key: 'r:tf27', folded: shut }, ri, n);
    const open = bar(false, 1, 3), shut = bar(true, 1, 3);
    ok(/class="bg-rowbar" data-k="r:tf27"/.test(open) && /class="bg-rowbar bg-rowbar-folded" data-k="r:tf27"/.test(shut), 'the bar carries its row\'s key and says compact');
    const btn = (html) => (html.match(/<button[^>]*data-bg-fold[^>]*>/) || [''])[0];
    ok(/aria-expanded="true"/.test(btn(open)) && /aria-expanded="false"/.test(btn(shut)), 'its open button says the state in aria-expanded');
    eq(btn(open).match(/aria-label="[^"]*"/)[0], btn(shut).match(/aria-label="[^"]*"/)[0], 'its aria-label is the same open or compact');
    ok(/aria-label="details of tf27"/.test(btn(open)), 'fixed label "details of <name>"');
    ok(/<button type="button" class="bg-fold"/.test(btn(open)), 'a real, focusable button');
    ok(/data-bg-move="-1"[^>]*aria-label="move tf27 up"/.test(open) && /data-bg-move="1"[^>]*aria-label="move tf27 down"/.test(open), 'a move up and a move down button, each labelled with the row');
    ok(!/aria-disabled/.test(open), 'in the middle both moves are live');
    ok(/data-bg-move="-1" aria-disabled="true"/.test(bar(false, 0, 3)) && !/data-bg-move="1" aria-disabled/.test(bar(false, 0, 3)), 'the first row cannot go up (aria-disabled, still focusable)');
    ok(/data-bg-move="1" aria-disabled="true"/.test(bar(false, 2, 3)) && !/data-bg-move="-1" aria-disabled/.test(bar(false, 2, 3)), 'the last row cannot go down');
    ok(!/<button[^>]*disabled(?!=)/.test(open.replace(/aria-disabled/g, '')), 'no disabled attribute: the keyboard never loses its place');
    ok(open.includes(bg.bgHeadLine(h)), 'the bar says the row\'s line (name · serving · load balancer)');
    // the head's chevron too: fixed label
    const hh = (shutv) => bg.bgHeadHtml(h, 0, { key: 'r:tf27', folded: shutv });
    ok(/aria-label="details of tf27"/.test(btn(hh(true))) && /aria-label="details of tf27"/.test(btn(hh(false))), 'the head\'s chevron has the fixed label too');
    ok(btn(hh(true)).match(/title="[^"]*"/)[0] !== btn(hh(false)).match(/title="[^"]*"/)[0], 'its hover changes with the state');
    // bgCellTop leads with the bar
    ok(bg.bgCellTop(doc(), bg.bgRows(doc(), ['box-a', 'box-b'])[0], 'box-a', h, '<div class="bg-rowbar" data-k="x"></div>').startsWith('<div class="bg-rowbar"'), 'a cell\'s top starts with the bar');
    // gateway.js draws it in the first box's cell and keeps it through a repaint
    const gw = fs.readFileSync(path.join(st, 'gateway.js'), 'utf8');
    ok(/box === boxes\[0\] && typeof bgRowBarHtml === 'function' \? bgRowBarHtml\(rowHeads\[ri\]/.test(gw), 'the first box\'s cell of every row gets the bar');
    ok(/gridCellHtml\(s, r, box, rowHeads\[ri\], bar\)/.test(gw) && /bgCellTop\(B, r, box, rowHeads\[ri\], bar\)/.test(gw), 'in a cell with an engine, and one without');
    ok(/'data-bg-move'/.test(gw), 'the patcher tells two move buttons apart');
    // the open button of the bar updates with the head (bgFoldSync): aria-expanded and the hover
    const attrs = {};
    const b = { dataset: { bgName: 'tf27' }, setAttribute: (k, v) => { attrs[k] = v; } };
    bg.bgFoldSync(b, true);
    eq([attrs['aria-expanded'], /show tf27's details/.test(attrs.title)], ['false', true], 'the sync: state in aria-expanded, the hover says what a click does');
    bg.bgFoldSync(b, false);
    eq([attrs['aria-expanded'], /tf27 back to its compact line/.test(attrs.title), attrs['aria-label']], ['true', true, undefined], 'open: the hover changes, the label is never touched');
  }
  // and the paint draws from the same store: gateway.js renderMachines hands each head its row key and fold, and
  // marks that row's cells
  {
    const gw = fs.readFileSync(path.join(st, 'gateway.js'), 'utf8');
    ok(/bgFolded\(bgOpenStore\.get\(\), r\.key\)/.test(gw), 'the paint reads the one open row this browser keeps');
    ok(!/bgFoldStore/.test(gw) && !/bgFoldStore|BG_FOLD_KEY/.test(src), 'the old fold store is gone');
    ok(/bgHeadHtml\(h, ri, \{ key: rows\[ri\]\.key, folded: folded\[ri\] \}\)/.test(gw), 'each head gets its row key and fold');
    ok(/cell\.classList\.toggle\('bg-folded', folded\[ri\]\)/.test(gw), 'each cell of a compact row is marked');
  }
  ok(/\.bg-fold\s*\{[^}]*cursor:\s*pointer/.test(css) && /\.bg-fold:focus-visible/.test(css), 'the chevron is a control that shows its focus');
}
// 12. THE HEAD COLUMN ON A GLASS SKIN (operator 2026-12-09: "left column has bad design in aurora skin"): it
// is the skin's frosted material like the header, never a slab of the page's ground over the wallpaper
{
  const heads = (css.match(/\.machines\.bg-headed > \.bg-heads\s*\{([^}]*)\}/) || [])[1] || '';
  ok(heads && !/background:\s*var\(--bg\)/.test(heads), 'not the page\'s ground');
  ok(/background:\s*var\(--mat-bar\)/.test(heads) && /backdrop-filter:\s*var\(--mat-blur\)/.test(heads), 'the header\'s frosted material');
  ok(/\.bg-head-lb\s*\{[^}]*white-space:\s*normal/.test(css), 'a long pill wraps rather than clipping its figures');
}

// THE BOXES ROW'S HEAD (operator 2026-12-09: "Fill it: fleet totals (boxes on, memory used/total, W now)"):
// read off /lb/status `boxes` + `hardware`; a box with no live sample is not on, and adds no figure. The power is the
// sum of the boxes that report it, and says how many when that is not all of the boxes on.
{
  const rec = (w) => ({ figures: { gpu_power_w: w } });
  const s = { boxes: ['box-a', 'box-b', 'box-c', 'box-d'], hardware: {
    'box-a': { stale: false, mem_used_mb: 76 * 1024, mem_total_mb: 119 * 1024, recorder: rec(61) },
    'box-b': { stale: false, mem_used_mb: 70 * 1024, mem_total_mb: 119 * 1024, recorder: rec(39.4) },
    'box-c': { stale: true, mem_used_mb: null, mem_total_mb: null, recorder: rec(null) },
  } };
  eq(bg.bgBoxesHead(s), { on: 2, of: 4, used_gib: 146, total_gib: 238, watts: 100.4, watts_of: 2, live: 0, inflight: null, tok_s: null }, 'the totals');
  const html = bg.bgBoxesHeadHtml(bg.bgBoxesHead(s));
  ok(/Boxes/.test(html) && />2\/4</.test(html) && />146\/238 GiB</.test(html) && />100 W</.test(html), html);
  // it says WHAT is on — the operator's own words ("boxes on"): the dock's pill beside it counts servers ("3/4 servers
  // on"), and a bare "on 4/4" over it read as a contradiction (UX audit 2026-12-22)
  ok(/<dt>boxes on<\/dt><dd>2\/4<\/dd>/.test(html), html);
  s.hardware['box-b'].recorder = rec(null);
  const one = bg.bgBoxesHead(s);
  eq([one.watts, one.watts_of], [61, 1], 'a box on with no power reading adds none');
  ok(/61 W/.test(bg.bgBoxesHeadHtml(one)) && /1 of 2 boxes/.test(bg.bgBoxesHeadHtml(one)), 'and the line says of how many');
  const none = bg.bgBoxesHead({ boxes: ['box-a'], hardware: {} });
  eq(none, { on: 0, of: 1, used_gib: null, total_gib: null, watts: null, watts_of: 0, live: 0, inflight: null, tok_s: null }, 'nothing heard: no figure');
  ok(/>0\/1</.test(bg.bgBoxesHeadHtml(none)) && !/GiB|W</.test(bg.bgBoxesHeadHtml(none).replace(/<dt>[^<]*<\/dt>/g, '')), 'and no number made up');
  // THE FLEET'S WORK NOW (UX audit 2026-12-22: "how fast, how busy" needed four cards read): what the gateway measures
  // on the live backends, summed — requests in flight, and generated tok/s only when every text server reports it. A
  // decision server generates no text (its figure is requests a minute): it adds its requests, never a tok/s.
  const live = (server, tok, inflight, extra) => Object.assign({ server, live: true, tokens_per_s: tok, inflight }, extra);
  // (every backend carries a `throughput.decision` block, a text server's too: the TASK says which it is)
  const w = bg.bgBoxesHead({ boxes: ['box-a'], hardware: {}, backends: [live('a', 190.4, 5, { task: 'chat', throughput: { decision: { requests_per_min: 9 } } }), live('b', 125, 4),
    { server: 'c', live: false, tokens_per_s: 900, inflight: 9 }, live('d', null, 2, { task: 'decision' })] });
  eq([w.live, w.inflight, w.tok_s], [3, 11, 315.4], 'the live backends, summed; a stopped one adds nothing');
  const wh = bg.bgBoxesHeadHtml(w);
  ok(/<dt[^>]*>generating<\/dt><dd>315 tok\/s<\/dd>/.test(wh) && /<dt[^>]*>in flight<\/dt><dd>11<\/dd>/.test(wh), wh);
  const gap = bg.bgBoxesHead({ boxes: [], hardware: {}, backends: [live('a', 190, 5), live('b', null, 4)] });
  eq([gap.inflight, gap.tok_s], [9, null], 'a text server with no tok/s: no total made up');
  ok(/<dt[^>]*>generating<\/dt><dd>—<\/dd>/.test(bg.bgBoxesHeadHtml(gap)), 'and the figure says so');
  ok(/<dt[^>]*>in flight<\/dt><dd>—<\/dd>/.test(bg.bgBoxesHeadHtml(none)), 'nothing live: no figure');
}

// AN OPEN ROW SAYS ITS CARD'S TITLE AND ADDRESS WHOLE (UX audit 2026-12-22: cut raw, mid-letter — "TP=1 TensorFol").
{
  const open = css.match(/\.bg-cell:not\(\.bg-folded\) \.card\.server \.box-name,[^{]*\{([^}]*)\}/);
  assert.ok(open, 'the open row has its own title rule');
  assert.ok(/\.box-kind/.test(open[0]) && /\.box-meta/.test(open[0]), 'it covers the kind and the address');
  assert.ok(/white-space:\s*normal/.test(open[1]) && !/ellipsis|nowrap/.test(open[1]), 'they wrap, never cut');
  // …and wraps BETWEEN its parts: a part ("· TP=1 TensorFold", "· qwen27b-tf") moves to the next line whole
  assert.ok(/\.bg-cell:not\(\.bg-folded\) \.card\.server \.box-kind\s*\{[^}]*display:\s*inline-block[^}]*max-width:\s*100%/.test(css), 'a part of the title is one piece');
  checks += 4;
}

// A SERVER CARD'S HEAD IN A CELL: the diode and the state badge on one row, the title and the address under them at
// the card's FULL width (UX audit 2026-12-22: the badge shared the title's line, so "LEASED · IDLE" cut the title to
// "box-b · TP=1 TensorFold · in…" — the server's name lost to a status word). The head is one height whatever the
// badge says. A compact card's title is one line that gives way in its MIDDLE: the engine's words shorten first, the
// server's name stays whole.
{
  const rule = (sel) => (css.match(new RegExp(`${sel.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s*\\{([^}]*)\\}`)) || ['', ''])[1];
  const head = rule('.bg-cell .card.server > .card-head');
  assert.ok(/display:\s*grid/.test(head) && /grid-template-columns:\s*auto minmax\(0, 1fr\)/.test(head), `the head is a grid of two rows: ${head}`);
  assert.ok(/display:\s*contents/.test(rule('.bg-cell .card.server > .card-head > .box-id')), 'the diode and the title are the head\'s own cells');
  assert.ok(/grid-area:\s*1 \/ 2/.test(rule('.bg-cell .card.server > .card-head > .badge')) && /justify-self:\s*end/.test(rule('.bg-cell .card.server > .card-head > .badge')), 'the badge ends the first row');
  assert.ok(/grid-area:\s*2 \/ 1 \/ auto \/ -1/.test(rule('.bg-cell .card.server > .card-head > .box-id > div')), 'the title block takes the whole second row');
  const kind = rule('.bg-cell.bg-folded .card.server .box-name > .box-kind');
  const server = rule('.bg-cell.bg-folded .card.server .box-name > .box-server');
  assert.ok(/display:\s*flex/.test(rule('.bg-cell.bg-folded .card.server .box-name')), 'a compact title is a line of parts');
  // a PRIORITY, not a share: a million to one leaves the name's part of the shortfall under a layout unit (1/64 px)
  const shrink = Number((kind.match(/flex:\s*0 (\d+) auto/) || [0, 0])[1]);
  assert.ok(shrink >= 1e6 && /text-overflow:\s*ellipsis/.test(kind), `the engine's words give way first: ${kind}`);
  assert.ok(/flex:\s*0 1 auto/.test(server), `the server's name last, and only once they are gone: ${server}`);
  checks += 7;
}

// A COMPACT CARD CLOSES WITH ITS OWN EDGE (UX audit 2026-12-22: the cell cut the card 25px short — no bottom border, no
// corners, the graphs' feet gone). The CARD is the fixed height, clips inside its own border and keeps its corners
// (its hidden footer squared them); the token is what the card measures (head 70 + band 113 + padding and gaps).
{
  const card = (css.match(/\.bg-cell\.bg-folded \.bg-card > \.card\.server:not\(\.decision\)\s*\{([^}]*)\}/) || ['', ''])[1];
  assert.ok(/height:\s*var\(--bg-compact-h\)/.test(card) && /overflow:\s*hidden/.test(card), `the card is the fixed height and clips inside itself: ${card}`);
  assert.ok(/border-bottom-left-radius:\s*var\(--radius-card\)/.test(card) && /border-bottom-right-radius:\s*var\(--radius-card\)/.test(card), 'it keeps its bottom corners');
  assert.ok(/\.bg-cell\.bg-folded \.tiles5 > \.tile > \.t-note\s*\{[^}]*display:\s*none/.test(css), 'the empty note row is not drawn: a compact tile has no note');
  // …in REM: the card's words are sized in rem, and a reader whose browser text is 20px had the KV figure and the
  // graphs' feet cut by a height that stayed 214px (the re-audit, 2026-12-22). 13.375rem is 214px at the usual 16.
  assert.ok(/#lb-backends\s*\{[^}]*--bg-compact-h:\s*13\.375rem/.test(css), 'the height is the card\'s own, and grows with the reader\'s text');
  checks += 4;
}

// A ROW'S NAME IS WHOLE (UX audit 2026-12-22: "qwen…" twice in a tablet's head column), and in one column a compact
// cell is tall enough for its label line AND its graphs (they were cut at half on a phone).
{
  const name = css.match(/^\.bg-head-name \{([^}]*)\}/m);
  assert.ok(name && /overflow-wrap:\s*anywhere/.test(name[1]) && !/ellipsis|nowrap/.test(name[1]), 'the name wraps, never cut');
  const narrow = css.slice(css.lastIndexOf('@container fleet (max-width: 719.98px)'));
  const one = narrow.slice(0, narrow.indexOf('\n}'));
  assert.ok(/\.machine-slot > \.bg-cell\.bg-folded:has\(\.bg-engine\)\s*\{\s*height:\s*auto;\s*max-height:\s*none;\s*\}/.test(one), 'one column: a compact cell is its row\'s line and its card, whatever the line\'s height');
  assert.ok(!/--bg-compact-h:\s*\d/.test(one), 'no second compact height for the narrow page');
  assert.ok(/\.machine-slot > \.bg-cell\.bg-folded:not\(:has\(\.bg-engine, \.bg-load, \.bg-pill\)\) \{ max-height: none; \}/.test(one), 'a one-line cell is its row\'s line and its "+": never cut by the one-line cap');
  checks += 4;
}


// A COMPACT CELL WITH A LINE OVER ITS CARD (a version switch offered or under way) takes that line: the card is the fixed
// height, so the line pushed it out of a cell as tall as the card and the cell cut its graphs' feet and its lower edge
// (re-audit 2026-12-22: 41 px of 214). One column's cells already take their content's height.
{
  const sheet = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'box_grid.css'), 'utf8');
  ok(/\.machine-slot > \.bg-cell\.bg-folded:has\(\.bg-switch\)\s*\{\s*height:\s*auto;\s*max-height:\s*none;\s*\}/.test(sheet),
    'a compact cell holding a switch line is as tall as its line and its card');
  // A FIGURE'S CAPTION FOLLOWS ITS PANEL: `visibility: visible` on a placed caption showed it through a panel that is
  // held hidden (the first draw, a layout not placed yet) — "max 65%" alone on a blank page (re-audit 2026-12-22)
  const gw = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.css'), 'utf8');
  ok(/\.t-mark\.placed\s*\{\s*visibility:\s*inherit;\s*\}/.test(gw) && !/\.t-mark\.placed\s*\{[^}]*visibility:\s*visible/.test(gw),
    'a placed caption inherits its panel\'s visibility');
}

console.log(`ok — ${checks} checks`);
