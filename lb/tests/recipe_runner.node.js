/* THE RECIPE RUNNER's logic (vllm_lb/static/recipe_runner.js), with no DOM: it reads the board's one document
 * (GET /lb/board, fetched by fleet_board.js — no second poll) and writes through the board's own `fbSend`.
 *
 *   1. load balancer tabs: one per load balancer with the count of its servers; "Not routed" only when a server has
 *      none; each tab lists exactly its servers;
 *   2. recipes: the selected load balancer's task only; every search word must match its name, model or id; lit first;
 *      a grey recipe cannot be picked and says why;
 *   3. options: one per box for a one-box target, one per box set for a two-box target (named with its TP); a place
 *      that cannot run is disabled with the document's reason; free GB from the box's own figures; nothing pre-ticked;
 *      ticking one greys any other sharing a box;
 *   4. Start: ONE POST /lb/servers {recipe, placements, load_balancer: the tab's name} for N ticks; a refusal lands on
 *      its option row;
 *   5. "+": the server's recipe and target on boxes it does not hold, same load balancer; disabled with the reason for
 *      a server written by hand; Stop disabled with `stop_reason` when it cannot be stopped;
 *   6. words are escaped; nothing is parsed out of the gateway's sentences.
 *
 *   docker run --rm -v "$PWD/lb":/lb:ro -w /lb node:22-slim node tests/recipe_runner.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const st = path.join(__dirname, '..', 'vllm_lb', 'static');
const board = fs.readFileSync(path.join(st, 'fleet_board.js'), 'utf8');
const src = fs.readFileSync(path.join(st, 'recipe_runner.js'), 'utf8');
const css = fs.readFileSync(path.join(st, 'recipe_runner.css'), 'utf8');
const calls = [];
let answers = [];
const fetchImpl = (url, opts) => {
  calls.push([(opts || {}).method || 'GET', url, (opts || {}).body ? JSON.parse(opts.body) : null]);
  const a = answers.shift() || { ok: true, status: 200, body: url === '/lb/board' ? doc() : {} };
  return Promise.resolve({ ok: a.ok, status: a.status, json: async () => a.body });
};
const document = { getElementById: () => null, querySelector: () => null };
const nav = {};
const rr = new Function('document', 'fetch', 'setTimeout', 'clearTimeout', 'navigator', `${board}\nlet selectedCluster = null;\n${src}
;return { setSelected: (n) => { selectedCluster = n; }, rrTab, rrPortCheck, rrLbs, rrServersOf, rrRecipes, rrOptions, rrMoreOptions, rrConflicts, rrStartBody, rrPlus, rrTopHtml, rrRecipesHtml,
  rrOptionsHtml, rrStartHtml, rrState, rrAct, rrChange, rrSettingsLine, rrFresh, fbState, RR_NOT_ROUTED, RR_PATHS };`)(document, fetchImpl, () => 0, () => {}, nav);

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };
const eq = (a, b, msg) => { assert.deepStrictEqual(a, b, msg); checks += 1; };
const settle = () => new Promise((r) => setImmediate(r));
const NOW = 1000;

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

// ── 1. tabs ──────────────────────────────────────────────────────────────────────────────────────────────
{
  const B = doc();
  // lbs_counts_servers
  eq(rr.rrLbs(B).map((t) => [t.name, t.count]), [['chat', 3], ['transcription', 1], [null, 1]], 'a tab per load balancer, the count of its servers');
  // not_routed_tab_only_when_needed
  ok(rr.rrLbs(B).slice(-1)[0].key === rr.RR_NOT_ROUTED && rr.rrLbs(B).slice(-1)[0].label === 'Not routed', 'a server on no load balancer: "Not routed"');
  const routed = doc(); routed.servers.pop();
  ok(!rr.rrLbs(routed).some((t) => t.key === rr.RR_NOT_ROUTED), 'every server routed: no "Not routed" tab');
  eq(rr.rrServersOf(B, 'chat', NOW).map((r) => r.name), ['tf', 'tf-2', 'pair'], 'chat lists its own servers');
  eq(rr.rrServersOf(B, 'transcription', NOW).map((r) => r.name), ['stt'], 'transcription its own');
  eq(rr.rrServersOf(B, rr.RR_NOT_ROUTED, NOW).map((r) => r.name), ['loose'], 'Not routed: the one on none');
  // THE SERVER TAB ABOVE decides the runner's tab (legacy page: clusters.js `selectedCluster`): a decision or speech
  // server's tab opens ITS load balancer, not the default (chat) one; a tab the operator clicked stays until the server
  // selection moves again.
  {
    Object.assign(rr.rrState, rr.rrFresh());
    eq(rr.rrTab(B, rr.rrState).key, 'chat', 'no server selected: the default load balancer');
    rr.setSelected('stt');
    eq(rr.rrTab(B, rr.rrState).key, 'transcription', 'the selected server answers on transcription: its tab opens');
    rr.rrAct('tab', { v: 'chat' });
    eq(rr.rrTab(B, rr.rrState).key, 'chat', 'a tab the operator clicked stays while the selection holds');
    rr.setSelected('tf');
    eq(rr.rrTab(B, rr.rrState).key, 'chat', 'a chat server selected: chat');
    rr.setSelected('stt');
    eq(rr.rrTab(B, rr.rrState).key, 'transcription', 'the selection moved: the tab follows it');
    rr.setSelected('loose');
    eq(rr.rrTab(B, rr.rrState).key, 'chat', 'a server on no load balancer: the default one');
    rr.setSelected(null);
    Object.assign(rr.rrState, rr.rrFresh());
  }
  const st0 = Object.assign(rr.rrFresh(), { lb: 'chat' });
  const top = rr.rrTopHtml(B, st0, NOW);
  ok(/role="tab"[^>]*aria-selected="true"[^>]*data-v="chat"/.test(top), 'the chat tab is selected');
  ok(top.includes('chat · default · 1 of 3 running'), 'the tab head: its name, default, how many run');
  ok(top.includes('serving · 2 of 8 at once busy') && top.includes('box-a') && top.includes('Qwen 27B'), 'a row: state, boxes, model');
  ok(top.includes('data-act="run"') && top.includes('+ Run recipe'), '+ Run recipe');
  const none = Object.assign(doc(), { load_balancers: [], servers: [] });
  ok(rr.rrTopHtml(none, rr.rrFresh(), NOW).includes('No load balancer yet. A recipe needs one to answer on.'), 'no load balancer: said');
  const empty = doc(); empty.servers = empty.servers.filter((s) => s.load_balancer !== 'transcription');
  ok(rr.rrTopHtml(empty, Object.assign(rr.rrFresh(), { lb: 'transcription' }), NOW).includes('Nothing runs on transcription yet.'), 'an empty load balancer: said');
  ok(!rr.rrTopHtml(B, Object.assign(rr.rrFresh(), { lb: rr.RR_NOT_ROUTED }), NOW).includes('data-act="run"'), 'Not routed: no run (a run answers on a load balancer)');
  // not_routed_is_selectable_from_its_markup (review, 2026-12-04: U+0000 in data-v reached the click as U+FFFD): the key
  // is read off the rendered tab and fed back — never the constant
  const tabV = /data-act="tab" data-v="([^"]*)">Not routed/.exec(rr.rrTopHtml(B, Object.assign(rr.rrFresh(), { lb: 'chat' }), NOW));
  ok(tabV && !/[\u0000\ufffd]/.test(tabV[1]) && !/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(tabV[1]), 'the Not routed key is printable and no fleet name');
  rr.fbState.B = B;
  Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat' });
  rr.rrAct('tab', { v: tabV[1].replace(/&quot;/g, '"').replace(/&amp;/g, '&') });
  ok(/aria-selected="true" data-act="tab" data-v="[^"]*">Not routed/.test(rr.rrTopHtml(B, rr.rrState, NOW)) && rr.rrTopHtml(B, rr.rrState, NOW).includes('Not routed · answers no request'),
    'a click on Not routed selects it');
  // stop_disabled_carries_stop_reason
  const tr = rr.rrTopHtml(B, Object.assign(rr.rrFresh(), { lb: 'transcription' }), NOW);
  ok(/data-act="start" data-v="stt" disabled title="started by the broker"/.test(tr) && tr.includes('started by the broker'), 'its switch disabled with stop_reason');
  // plus_disabled_for_handwritten_with_reason
  eq(rr.rrPlus(B, B.servers[2]), { ok: false, why: 'pair was written in the fleet file, not started from a recipe' }, '"+" on a hand-written server: why not');
  eq(rr.rrPlus(B, B.servers[0]), { ok: true, why: '' }, '"+" on a recipe server');
  ok(/data-act="plus" data-v="pair" disabled title="pair was written in the fleet file, not started from a recipe"/.test(top), '…disabled in the row with the reason');
  ok(top.includes('data-act="start" data-v="pair"') && top.includes('data-act="stop" data-v="tf"'), 'off: Start; on: Stop');
  // unknown_state_offers_no_switch (design, 2026-12-04: a row whose state is unknown showed Stop)
  const U = doc();
  U.servers[2].phase = { name: 'mystery', reason: 'no probe yet', step: null, percent: null };
  const ut = rr.rrTopHtml(U, Object.assign(rr.rrFresh(), { lb: 'chat' }), NOW);
  const pairRow = ut.slice(ut.indexOf('data-server="pair"'), ut.indexOf('</li>', ut.indexOf('data-server="pair"')));
  ok(!/>(Start|Stop)<\/button>/.test(pairRow), 'state unknown: no switch at all (a disabled Stop read as "running")');
  ok(pairRow.includes('<span class="rr-why">state unknown: mystery: no probe yet</span>'), '…its reason a visible line under the row');
  const U2 = doc(); U2.servers[2].phase = { name: 'unknown', reason: '', step: null, percent: null };
  const u2 = rr.rrTopHtml(U2, Object.assign(rr.rrFresh(), { lb: 'chat' }), NOW);
  const p2 = u2.slice(u2.indexOf('data-server="pair"'), u2.indexOf('</li>', u2.indexOf('data-server="pair"')));
  ok(!/>(Start|Stop)<\/button>/.test(p2) && !p2.includes('state unknown: unknown') && !p2.includes('rr-why'), 'no reason: no switch, no line — the row head says "unknown"');
  // failed_row_says_why (live run, 2026-12-04: the row read only "failed")
  const F = doc();
  F.servers[0].phase = { name: 'failed', reason: 'intent #1 (up): the node container restarted 9 time(s) (exit 1): engine: /models/M is neither a directory', step: null, percent: null };
  const ft = rr.rrTopHtml(F, Object.assign(rr.rrFresh(), { lb: 'chat' }), NOW);
  const tfRow = ft.slice(ft.indexOf('data-server="tf"'), ft.indexOf('</li>', ft.indexOf('data-server="tf"')));
  ok(tfRow.includes('<span class="rr-why rr-failed">intent #1 (up): the node container restarted 9 time(s) (exit 1): engine: /models/M is neither a directory</span>'),
    'a failed server: its reason a whole visible line under the row');
  // plus_disabled_on_a_server_on_no_load_balancer (2026-12-04: the wizard opened with no load balancer)
  const loose = B.servers.find((x) => x.name === 'loose');
  eq(rr.rrPlus(B, loose), { ok: false, why: 'loose answers on no load balancer: move it to one first' }, '"+" on a loose recipe server: why not');
  rr.fbState.B = B;
  Object.assign(rr.rrState, rr.rrFresh(), { lb: rr.RR_NOT_ROUTED });
  rr.rrAct('plus', { v: 'loose' });
  ok(rr.rrState.wiz === null, '…and it opens nothing');
}

// ── 2. recipes ───────────────────────────────────────────────────────────────────────────────────────────
{
  const B = doc();
  // recipes_filtered_by_task
  eq(rr.rrRecipes(B, 'chat', '').map((r) => r.id), ['tf27', 'wide', 'grey'], "chat: its task's recipes, lit first");
  eq(rr.rrRecipes(B, 'transcription', '').map((r) => r.id), ['ears'], 'transcription: its own');
  const G = doc(); G.recipes.unshift(G.recipes.splice(2, 1)[0]);
  eq(rr.rrRecipes(G, 'chat', '').map((r) => r.id), ['tf27', 'wide', 'grey'], 'a grey recipe first in the library still lists after the lit ones');
  // search_matches_name_and_model
  eq(rr.rrRecipes(B, 'chat', 'tensorfold').map((r) => r.id), ['tf27'], 'by model, any case');
  eq(rr.rrRecipes(B, 'chat', 'wide').map((r) => r.id), ['wide'], 'by name');
  eq(rr.rrRecipes(B, 'chat', 'qwen zzz'), [], 'every word must match');
  const w = { mode: 'run', lb: 'chat', recipe: null, q: 'zzz', picks: new Set(), refused: null, why: null };
  ok(rr.rrRecipesHtml(B, Object.assign(rr.rrFresh(), { lb: 'chat', wiz: w })).includes('No recipe matches “zzz”.'), 'no hit: said');
  w.q = '';
  const h = rr.rrRecipesHtml(B, Object.assign(rr.rrFresh(), { lb: 'chat', wiz: w }));
  // grey_recipe_not_pickable
  ok(/data-act="recipe" data-v="grey" aria-disabled="true"/.test(h) && h.includes('not available') && h.includes('data-act="why" data-v="r:grey"'),
    'grey: not pickable, "not available · why"');
  ok(h.includes('TensorFold · 1 box') && h.includes('vLLM · 2 boxes · TP=2'), 'each row: its engine and targets');
  ok(h.includes('20.4 GB'), 'its size');
  ok(h.startsWith('<p class="rr-rcount">3 recipes</p><div class="rr-rlist">'), 'the count above the list (a cut row reads as "more below")');
  rr.fbState.B = B;
  Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat', wiz: Object.assign({}, w) });
  rr.rrAct('recipe', { v: 'grey' });
  ok(rr.rrState.wiz.recipe === null, 'a grey recipe is never picked');
  rr.rrAct('recipe', { v: 'tf27' });
  ok(rr.rrState.wiz.recipe === 'tf27' && rr.rrState.wiz.picks.size === 0, 'a lit one is picked; nothing pre-ticked');
}

// ── 2b. versions: one recipe, its weights switched inside it (operator, 2026-12-15) ─────────────────────────
{
  const two = () => {
    const B = doc();
    const tf = B.recipes[0];
    Object.assign(tf, { recipe: 'tf27', version: 'Original', file: 'Qwen-27B-NVFP4' });
    B.recipes.splice(1, 0, Object.assign({}, tf, { id: 'tf27-unc', name: 'tf27-unc', model: 'Qwen 27B Uncensored', version: 'Uncensored', file: 'Qwen-27B-Abliterated' }));
    return B;
  };
  const B = two();
  eq(rr.rrRecipes(B, 'chat', '').map((r) => r.id), ['tf27', 'wide', 'grey'], 'two versions are one recipe row');
  eq(rr.rrRecipes(B, 'chat', 'uncensored').map((r) => r.id), ['tf27-unc'], 'a search only one version matches picks that one');
  eq(rr.rrRecipes(B, 'chat', 'abliterated').map((r) => r.id), ['tf27-unc'], 'a file name is searched too');
  const st = Object.assign(rr.rrFresh(), { lb: 'chat', wiz: { mode: 'run', lb: 'chat', recipe: null, q: '', picks: new Set() } });
  ok(rr.rrRecipesHtml(B, st).includes('Original / Uncensored'), 'the row names its versions');
  st.wiz.recipe = 'tf27-unc';
  const h = rr.rrRecipesHtml(B, st);
  ok(h.includes('<b>Qwen 27B · TensorFold</b>'), 'the recipe keeps its one name');
  ok(/data-v="tf27"[^>]*aria-pressed="false"/.test(h) && /data-v="tf27-unc"[^>]*aria-pressed="true"/.test(h), 'the switch, the picked version pressed');
  ok(h.includes('Qwen-27B-Abliterated'), "the picked version's file name");
  st.wiz.mode = 'more';
  ok(!rr.rrRecipesHtml(B, st).includes('data-act="version"'), '"+" adds the same version: no switch');
  B.servers[0].recipe = 'tf27-unc';
  B.servers[2] = Object.assign(B.servers[2], { recipe: 'tf27', boxes: ['box-b'] });
  const top = rr.rrTopHtml(B, Object.assign(rr.rrFresh(), { lb: 'chat' }), NOW);
  ok(/class="rr-ver"[^>]*data-v="tf"[^>]*disabled title="Stop it first/.test(top), 'a running server: its version greyed, saying why');
  ok(/class="rr-ver"[^>]*data-v="pair"[^>]*aria-label="[^"]*">/.test(top), 'a stopped one switches');
  ok(top.includes('Qwen-27B-Abliterated'), 'a server row says its file');
  ok(!rr.rrTopHtml(doc(), Object.assign(rr.rrFresh(), { lb: 'chat' }), NOW).includes('rr-ver'), 'one model: no version select');
  rr.fbState.B = B;
  rr.rrState.wiz = Object.assign({}, st.wiz, { mode: 'run', recipe: 'tf27', picks: new Set(['x']) });
  rr.rrAct('version', { v: 'tf27-unc' });
  eq([rr.rrState.wiz.recipe, [...rr.rrState.wiz.picks]], ['tf27-unc', ['x']], 'switching keeps the ticked boxes');
  rr.rrState.wiz = null;
  calls.length = 0;
  rr.rrChange({ value: 'tf27-unc', dataset: { act: 'version', v: 'pair' } });
  eq(calls[0], ['POST', '/lb/servers/pair/version', { model: 'tf27-unc' }], "a stopped server's switch is one POST");
  calls.length = 0;
}

// ── 3. options ───────────────────────────────────────────────────────────────────────────────────────────
{
  const B = doc();
  const tf = B.recipes[0];
  // options_fit_and_blocked_with_reason
  const o = rr.rrOptions(B, tf);
  eq(o.map((x) => [x.key, x.label, x.ok]), [['1x-t@box-a', 'box-a', true], ['1x-t@box-b', 'box-b', true], ['1x-t@gw', 'gw', false]],
    'one option per box for a one-box target; a blocked one listed');
  eq(o[2].reason, 'needs one Test box', "a blocked option: the document's reason");
  // need_of_the_box: the place's estimate against the box's whole memory — never against "free" (used_gib counts what
  // a start frees, so "needs 84 · 49 free" on a place the gateway says fits reads as a contradiction)
  eq([o[0].need, o[0].of, o[1].of], [84, 120, 120], "needs (the place's estimate) of the box's memory");
  const wo = rr.rrOptions(B, B.recipes[1]);
  eq(wo.map((x) => x.label), ['box-a + box-b · TP=2'], 'a two-box target: one option for the pair, its TP');
  const wiz = { mode: 'run', lb: 'chat', recipe: 'tf27', q: '', picks: new Set(), refused: null, why: null };
  let h = rr.rrOptionsHtml(B, Object.assign(rr.rrFresh(), { lb: 'chat', wiz }));
  ok(h.includes('1 box · needs 84 of 120 GB') && !h.includes('GB free'), 'a fit, in figures: of the box, never "free"');
  ok(/data-act="pick" data-v="1x-t@gw" disabled/.test(h) && h.includes("<span class=\"rr-clamp\">can't run: needs one Test box</span>"), "a blocked option: disabled, its real reason inline (clamped), never only the cause's label");
  ok(!/checked/.test(h), 'nothing pre-ticked');
  ok(rr.rrOptionsHtml(B, Object.assign(rr.rrFresh(), { lb: 'chat', wiz: Object.assign({}, wiz, { recipe: 'wide' }) })).includes('across 2 boxes · needs 102 GB each'),
    'a two-box fit: per box');
  // conflict_greys_shared_box
  const both = doc().recipes[0];
  both.placements.push(place(['box-a', 'box-b'], '2x-t', 2));
  const bo = rr.rrOptions(B, both);
  eq(rr.rrConflicts(bo, new Set(['1x-t@box-a'])), { '2x-t@box-a+box-b': 'box-a' }, 'an option sharing a picked box is greyed, naming it');
  const CB = doc(); CB.recipes[0] = both;
  CB.recipes[0].targets['2x-t'] = { span: 2, tp: 2, engine: 'TensorFold', settings: null, estimated: false };
  rr.fbState.B = CB;
  Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat', wiz: { mode: 'run', lb: 'chat', recipe: 'tf27', q: '', picks: new Set(), refused: null, why: null } });
  rr.rrAct('pick', { v: '1x-t@box-a' });
  rr.rrAct('pick', { v: '2x-t@box-a+box-b' });
  eq([...rr.rrState.wiz.picks], ['1x-t@box-a'], 'a pick sharing a ticked box leaves the picks unchanged');
  // shared_option_says_so_and_posts_share (explicit share, 2026-12-04): a box with the broker's classic lane is an
  // option that says it shares before the tick; its Start carries share: true for that place only
  const SH = doc();
  SH.recipes[0].placements[1].shares = { server: 'box-b-classic', reason: 'box-b shares the box with box-b-classic (control: broker): written with reserve: false' };
  const so = rr.rrOptions(SH, SH.recipes[0]);
  eq([so[0].share, so[1].share && so[1].share.server], [null, 'box-b-classic'], 'the shared place carries its classic server');
  const sw = { mode: 'run', lb: 'chat', recipe: 'tf27', q: '', picks: new Set(), refused: null, why: null };
  const sh = rr.rrOptionsHtml(SH, Object.assign(rr.rrFresh(), { lb: 'chat', wiz: sw }));
  ok(sh.includes('shares the box with box-b-classic (broker) · not reserved') && /data-act="pick" data-v="1x-t@box-b"(?! disabled)/.test(sh)
    && sh.includes('data-act="why" data-v="o:1x-t@box-b"'), 'a shared box: tickable, says it shares, its why');
  sw.why = 'o:1x-t@box-b';
  ok(rr.rrOptionsHtml(SH, Object.assign(rr.rrFresh(), { lb: 'chat', wiz: sw })).includes('written with reserve: false'), '…the why opens the whole sentence');
  sw.why = null; sw.picks = new Set(['1x-t@box-b']);
  const shst = Object.assign(rr.rrFresh(), { lb: 'chat', wiz: sw });
  ok(/<label class="rr-opt rr-opt-shared">[^]*?<span class="rr-chip">shared<\/span>/.test(rr.rrOptionsHtml(SH, shst)), 'a ticked shared option is marked: the "shared" chip');
  ok(rr.rrStartHtml(SH, shst).includes('>Start 1 server on chat · shares box-b</button>'), '…and the button says it: "· shares box-b"');
  eq(rr.rrStartBody(SH.recipes[0], so.slice(0, 2), 'chat').placements,
    [{ group: 'pair', box: 'box-a', target: '1x-t' }, { group: 'pair', box: 'box-b', target: '1x-t', share: true }], 'share: true only for the shared place');
  const nofit = doc();
  nofit.recipes[0].placements = [];
  ok(rr.rrOptionsHtml(nofit, Object.assign(rr.rrFresh(), { lb: 'chat', wiz })).includes("This recipe can't run on any box now."), 'nothing fits: said');
}

// ── 4. Start ─────────────────────────────────────────────────────────────────────────────────────────────
(async () => {
  const B = doc();
  // start_body_is_placements_with_named_lb
  const o = rr.rrOptions(B, B.recipes[0]);
  eq(rr.rrStartBody(B.recipes[0], o.slice(0, 2), 'chat'),
    { recipe: 'tf27', placements: [{ group: 'pair', box: 'box-a', target: '1x-t' }, { group: 'pair', box: 'box-b', target: '1x-t' }], load_balancer: 'chat' },
    'two ticks: two servers in ONE POST, the load balancer by name');
  eq(rr.rrStartBody(B.recipes[1], rr.rrOptions(B, B.recipes[1]), 'chat').placements, [{ group: 'pair', target: '2x-t' }], 'a pair names its group');
  eq(rr.rrSettingsLine(B.recipes[0], o.slice(0, 1)), 'Tested settings: 8 at once · 128k context', 'the tested settings, from the target');
  eq(rr.rrSettingsLine(B.recipes[2], [{ target: '2x-t' }]), 'Tested settings: none stated for this target', 'none: said, no number');
  rr.fbState.B = B;
  Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat', wiz: { mode: 'run', lb: 'chat', recipe: 'tf27', q: '', picks: new Set(), refused: null, why: null } });
  ok(rr.rrStartHtml(B, rr.rrState).includes('data-act="go" disabled>Pick a box</button>'), 'nothing ticked: "Pick a box", never "0 servers"');
  rr.rrAct('pick', { v: '1x-t@box-a' });
  rr.rrAct('pick', { v: '1x-t@box-b' });
  rr.rrAct('pick', { v: '1x-t@gw' });
  eq([...rr.rrState.wiz.picks], ['1x-t@box-a', '1x-t@box-b'], 'a blocked option is never ticked');
  let s = rr.rrStartHtml(B, rr.rrState);
  ok(s.includes('>Start 2 servers on chat</button>') && s.includes('Tested settings: 8 at once · 128k context'), 'Start N servers on <lb>');
  ok(s.includes('First: load image on box-a (12 GB)'), 'what it needs first, in the document\'s words');
  calls.length = 0;
  answers = [{ ok: false, status: 409, body: { error: { type: 'placements_refused', kind: 'box_busy', box: 'box-b',
    refusals: [{ placement: 2, group: 'pair', box: 'box-b', message: 'box-b no longer has room', kind: 'box_busy', cause_box: 'box-b', status: 409 }],
    message: 'nothing started: placement 2 (pair/box-b): box-b no longer has room' } } }];
  await rr.rrAct('go', {});
  await settle(); await settle();
  eq(calls.filter((c) => c[1] !== '/lb/board'), [['POST', '/lb/servers', { recipe: 'tf27', placements: [{ group: 'pair', box: 'box-a', target: '1x-t' },
    { group: 'pair', box: 'box-b', target: '1x-t' }], load_balancer: 'chat' }]], 'Start: ONE POST');
  eq(rr.rrState.wiz.picks.size, 2, 'refused: the ticks are kept');
  const oh = rr.rrOptionsHtml(B, rr.rrState);
  ok(oh.includes('box-b no longer has room') && rr.rrStartHtml(B, rr.rrState).includes('Not started.'), 'the refusal on its option row; "Not started."');
  calls.length = 0;
  rr.rrState.wiz.busy = true;
  await rr.rrAct('go', {});
  await settle();
  eq(calls.filter((c) => c[1] !== '/lb/board'), [], 'a second Start while one is in flight posts nothing');
  rr.rrState.wiz.busy = false;
  answers = [{ ok: true, status: 201, body: { servers: [{ server: 'tf-3' }, { server: 'tf-4' }] } }];
  await rr.rrAct('go', {});
  await settle(); await settle();
  ok(rr.rrState.wiz === null, 'started: the wizard closes; the board is read again');

  // ── 5. "+" ─────────────────────────────────────────────────────────────────────────────────────────────
  // more_options_same_target_excludes_own_boxes
  eq(rr.rrMoreOptions(B, B.servers[0]).map((x) => [x.key, x.ok]), [['1x-t@box-b', true], ['1x-t@gw', false]], '"+" on tf (box-a): its target on the boxes it does not hold (one that cannot run says why)');
  const T2 = doc();
  T2.recipes[0].targets['2x-t'] = { span: 2, tp: 2, engine: 'TensorFold', settings: null, estimated: false };
  T2.recipes[0].placements.push(place(['box-b', 'box-c'], '2x-t', 2));
  eq(rr.rrMoreOptions(T2, T2.servers[0]).map((x) => x.key), ['1x-t@box-b', '1x-t@gw'], '"+" offers only the server\'s own target, never another of its recipe');
  Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat' });
  rr.rrAct('plus', { v: 'tf' });
  eq([rr.rrState.wiz.mode, rr.rrState.wiz.server, rr.rrState.wiz.recipe], ['more', 'tf', 'tf27'], '"+": the recipe preselected');
  ok(rr.rrOptionsHtml(B, rr.rrState).includes('data-v="1x-t@box-b"') && !rr.rrOptionsHtml(B, rr.rrState).includes('data-v="1x-t@box-a"'), 'its own box is not offered');
  rr.rrAct('pick', { v: '1x-t@box-b' });
  ok(rr.rrStartHtml(B, rr.rrState).includes('>Add 1 server</button>'), 'Add 1 server');
  calls.length = 0;
  answers = [{ ok: true, status: 201, body: { servers: [{ server: 'tf-3' }] } }];
  await rr.rrAct('go', {});
  await settle(); await settle();
  eq(calls.filter((c) => c[1] !== '/lb/board')[0][2], { recipe: 'tf27', placements: [{ group: 'pair', box: 'box-b', target: '1x-t' }], load_balancer: 'chat' },
    '"+": one more box, the same recipe, target and load balancer');
  rr.rrAct('plus', { v: 'pair' });
  ok(rr.rrState.wiz === null, '"+" on a hand-written server opens nothing');

  // row writes are the board's routes
  calls.length = 0;
  await rr.rrAct('stop', { v: 'tf' });
  await rr.rrAct('start', { v: 'pair' });
  await settle();
  eq(calls.filter((c) => c[1] !== '/lb/board'), [['POST', '/lb/servers/tf', { enabled: false }], ['POST', '/lb/servers/pair', { enabled: true }]], 'Stop / Start: the switch');

  // move_detach_is_its_own_option (2026-12-04: the '-' sentinel collided with a load balancer named "-")
  const sel = (v, detach) => ({ dataset: { act: 'move', v: 'tf' }, value: v, selectedOptions: [{ dataset: detach ? { detach: '1' } : {} }] });
  const D = doc(); D.load_balancers.push({ name: '-', task: 'chat', default: false, names: [], loose: [], servers: [] });
  rr.fbState.B = D;
  Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat', menu: 'tf' });
  const mh = rr.rrTopHtml(D, rr.rrState, NOW);
  ok(mh.includes('<option value="" data-detach="1">no load balancer</option>') && !mh.includes('value="-">no load'), 'detach: an empty value with its own data attribute');
  calls.length = 0;
  await rr.rrChange(sel('-', false));
  await rr.rrChange(sel('', true));
  await rr.rrChange(sel('', false));
  await settle();
  eq(calls.filter((c) => c[1] !== '/lb/board'), [['POST', '/lb/servers/tf/attach', { load_balancer: '-' }], ['POST', '/lb/servers/tf/detach', null]],
    'a load balancer named "-" is attached to; detach is its own option; the placeholder does nothing');

  // ── 7. each load balancer's own endpoint: its URLs, the client settings, its port set right there ────────────
  {
    const E = doc();
    const net = (network, base, port) => ({ network, url: `${base}:${port}`, openai_base_url: `${base}:${port}/v1`, anthropic_base_url: `${base}:${port}` });
    E.load_balancers[0].endpoint = { port: 8020, bind: '127.0.0.1', missing: null,
      networks: [net('loopback', 'http://127.0.0.1', 8020), net('docker', 'http://vllm-lb', 8020)] };
    E.load_balancers[1].endpoint = { port: null, bind: '127.0.0.1', networks: [],
      missing: 'no endpoint: set a port for transcription (it is reached only through the main port, by the model a request names)' };
    E.endpoints = { first: 8020, last: 8029, bind: '127.0.0.1', free: 8021 };
    E.servers[0].protocols = ['anthropic_messages', 'openai_chat'];
    E.servers[1].protocols = ['openai_chat'];
    rr.fbState.B = E;
    Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat' });
    const ch = rr.rrTopHtml(E, rr.rrState, NOW);
    // endpoint_urls_per_network
    ok(ch.includes('Port <b>8020</b>'), 'the tab says its port');
    ok(ch.includes('loopback') && ch.includes('http://127.0.0.1:8020') && ch.includes('docker') && ch.includes('http://vllm-lb:8020'), 'a URL per configured network');
    // client_settings_copyable
    ok(ch.includes('data-act="copy" data-v="http://127.0.0.1:8020/v1"'), 'OpenAI base URL, copyable');
    ok(ch.includes('data-act="copy" data-v="ANTHROPIC_BASE_URL=http://127.0.0.1:8020"'), "Claude Code's ANTHROPIC_BASE_URL, copyable");
    // reach_said_never_guessed
    ok(ch.includes('published on 127.0.0.1: this host and its containers only'), 'loopback: who reaches it, said');
    // protocols_models_and_no_model_behaviour
    ok(ch.includes('POST /v1/messages') && ch.includes('POST /v1/chat/completions'), 'the paths its servers answer');
    ok(ch.includes('No model named → tf → tf-2 → pair'), 'what a request naming no model walks');
    ok(ch.includes('Qwen 27B'), 'the models its servers run');
    ok(ch.includes('data-act="lbPortEdit" data-v="chat"'), 'its port can be changed');
    // a load balancer with no port: the input right there, the range's lowest free port in it
    Object.assign(rr.rrState, rr.rrFresh(), { lb: 'transcription' });
    const tr = rr.rrTopHtml(E, rr.rrState, NOW);
    ok(tr.includes('no endpoint: set a port for transcription'), 'no port: said');
    ok(/data-act="lbPort" data-v="transcription"[^>]*value="8021"/.test(tr) && tr.includes('placeholder="8020-8029"'), 'the input, prefilled with the lowest free port of the range');
    calls.length = 0;
    await rr.rrAct('lbPortSave', { v: 'transcription' });
    await settle();
    eq(calls.filter((c) => c[1] !== '/lb/board'), [['POST', '/lb/load-balancers/transcription', { port: 8021 }]], 'Save: the port, to the load balancer');
    // change_and_clear (each write refetches the board: the document under test is put back first)
    rr.fbState.B = E;
    Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat' });
    rr.rrAct('lbPortEdit', { v: 'chat' });
    const ed = rr.rrTopHtml(E, rr.rrState, NOW);
    ok(/data-act="lbPort" data-v="chat"[^>]*value="8020"/.test(ed) && ed.includes('data-act="lbPortClear"'), 'editing: the current port, and No endpoint');
    rr.rrChange({ dataset: { act: 'lbPort', v: 'chat' }, value: '8025' });
    calls.length = 0;
    await rr.rrAct('lbPortSave', { v: 'chat' });
    await settle();
    rr.fbState.B = E;
    await rr.rrAct('lbPortClear', { v: 'chat' });
    await settle();
    eq(calls.filter((c) => c[1] !== '/lb/board'), [['POST', '/lb/load-balancers/chat', { port: 8025 }], ['POST', '/lb/load-balancers/chat', { port: null }]], 'a change, then no endpoint');
    // a refused port stays in the input with the gateway's words
    rr.fbState.B = E;
    Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat' });
    rr.rrAct('lbPortEdit', { v: 'chat' });
    rr.rrChange({ dataset: { act: 'lbPort', v: 'chat' }, value: '8025' });
    answers = [{ ok: false, status: 409, body: { error: { type: 'port_unavailable', message: "load balancer chat's port 8025 cannot be listened on: Address already in use" } } }];
    await rr.rrAct('lbPortSave', { v: 'chat' });
    await settle();
    const bad = rr.rrTopHtml(E, rr.rrState, NOW);
    ok(bad.includes('value="8025"') && bad.includes('Address already in use'), "refused by the gateway: the value kept, the gateway's words said");
    answers = [];
    // new_load_balancer_takes_a_port
    rr.fbState.B = E;
    Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat' });
    rr.rrAct('newLb', {});
    const nf = rr.rrTopHtml(E, rr.rrState, NOW);
    ok(/data-act="lbNewPort"[^>]*value="8021"/.test(nf), '+ New: a port, prefilled with the lowest free one');
    calls.length = 0;
    await rr.rrAct('lbCreate', {});
    await settle();
    eq(calls.filter((c) => c[1] !== '/lb/board')[0], ['POST', '/lb/load-balancers', { task: 'chat', name: 'chat-2', port: 8021 }], 'Create: name, task and port');
    rr.fbState.B = E;
    Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat' });
    rr.rrAct('newLb', {});
    rr.rrChange({ dataset: { act: 'lbNewPort' }, value: '' });
    calls.length = 0;
    await rr.rrAct('lbCreate', {});
    await settle();
    eq(calls.filter((c) => c[1] !== '/lb/board')[0], ['POST', '/lb/load-balancers', { task: 'chat', name: 'chat-2', port: null }], 'an emptied port: no endpoint, stated');
    // no_range_no_port_field
    const R = Object.assign(doc(), { endpoints: null });
    R.load_balancers[0].endpoint = E.load_balancers[1].endpoint;
    rr.fbState.B = R;
    Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat' });
    const nr = rr.rrTopHtml(R, rr.rrState, NOW);
    ok(nr.includes('no port range is set (LB_ENDPOINT_PORTS)') && !nr.includes('data-act="lbPort"'), 'no range: said, no input');
    // port_checked_in_plain_words_before_any_write (design review 2026-12-04)
    eq([rr.rrPortCheck(E, 'abc', 'chat').startsWith('“abc” is not a port'), rr.rrPortCheck(E, '9000', 'chat'),
      rr.rrPortCheck(E, '8020', 'transcription'), rr.rrPortCheck(E, '8020', 'chat'), rr.rrPortCheck(E, '', 'chat')],
    [true, 'port 9000 is outside 8020–8029', 'port 8020 is taken by chat', '', ''], 'not a number, outside, taken — its own and empty pass');
    rr.fbState.B = E;
    Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat' });
    rr.rrAct('newLb', {});
    rr.rrChange({ dataset: { act: 'lbNewPort' }, value: 'abc' });
    calls.length = 0;
    await rr.rrAct('lbCreate', {});
    await settle();
    ok(!calls.some((c) => c[0] === 'POST') && rr.rrTopHtml(E, rr.rrState, NOW).includes('is not a port'), 'a non-number: never sent as "none", said');
    Object.assign(rr.rrState, rr.rrFresh(), { lb: 'transcription' });
    rr.rrChange({ dataset: { act: 'lbPort', v: 'transcription' }, value: '8020' });
    calls.length = 0;
    await rr.rrAct('lbPortSave', { v: 'transcription' });
    await settle();
    ok(!calls.some((c) => c[0] === 'POST') && rr.rrTopHtml(E, rr.rrState, NOW).includes('port 8020 is taken by chat'), 'a taken port: said, not sent');
    // copy_says_copied_only_when_it_was (design review 2026-12-04)
    Object.assign(rr.rrState, rr.rrFresh(), { lb: 'chat' });
    delete nav.clipboard;
    await rr.rrAct('copy', { v: 'http://127.0.0.1:8020/v1' });
    let cp = rr.rrTopHtml(E, rr.rrState, NOW);
    ok(!cp.includes('rr-copied') && cp.includes('data-act="copyHand" value="http://127.0.0.1:8020/v1"') && cp.includes('press Ctrl+C'), 'no clipboard: the text to copy by hand, never "Copied"');
    ok(cp.includes('this browser has no clipboard here') && !cp.includes('refused'), 'no clipboard API: said as that');
    nav.clipboard = { writeText: () => Promise.reject(new Error('denied')) };
    await rr.rrAct('copy', { v: 'http://127.0.0.1:8020/v1' });
    await settle();
    const rf = rr.rrTopHtml(E, rr.rrState, NOW);
    ok(!rf.includes('rr-copied') && rf.includes('data-act="copyHand"'), 'a refused copy: never "Copied", the text to copy by hand');
    ok(rf.includes('the browser refused the copy') && !rf.includes('has no clipboard'), 'a refused copy: said as a refusal, not as a missing clipboard');
    let wrote = null;
    nav.clipboard = { writeText: (t) => { wrote = t; return Promise.resolve(); } };
    await rr.rrAct('copy', { v: 'ANTHROPIC_BASE_URL=http://127.0.0.1:8020' });
    await settle();
    cp = rr.rrTopHtml(E, rr.rrState, NOW);
    ok(wrote === 'ANTHROPIC_BASE_URL=http://127.0.0.1:8020' && /rr-copy rr-copied" [^>]*data-v="ANTHROPIC_BASE_URL=http:\/\/127\.0\.0\.1:8020"/.test(cp) && !cp.includes('data-act="copyHand"'), 'copied: "Copied ✓" on that button');
    ok((cp.match(/rr-copied/g) || []).length === 1, 'only that one');
    // a_button_keeps_its_width: both labels are always in it, laid over each other; only which is visible changes
    const btns = cp.match(/<button class="rr-btn rr-copy[^"]*"[\s\S]*?<\/button>/g) || [];
    ok(btns.length >= 2 && btns.every((b) => b.includes('class="rr-copy-l"') && b.includes('class="rr-copy-d">Copied ✓</span>')), 'every copy button holds its label and "Copied ✓" both');
    ok(/\.rr-copy-l, *\.rr-copy-d *\{[^}]*grid-area: *1 *\/ *1/.test(css) && /\.rr-copy\.rr-copied \.rr-copy-l *\{[^}]*visibility: *hidden/.test(css), 'the two labels share one cell: the wider sets the width');
    delete nav.clipboard;
    // plain_labels
    const P = doc(); P.load_balancers[0].endpoint = E.load_balancers[0].endpoint; P.load_balancers[0].loose = [];
    const pl = rr.rrTopHtml(P, Object.assign(rr.rrFresh(), { lb: 'chat' }), NOW);
    ok(pl.includes('not stated by its servers') && pl.includes('no server takes it (its order is empty)'), 'plain words for no paths and an empty order');
    // the_board_is_frozen
    ok(!/fbEndpoint|fb-ep-/.test(board), 'the board carries none of it (operator: the Cluster board is frozen)');

    // urls_escaped
    const Z = doc();
    Z.load_balancers[0].endpoint = { port: 8020, bind: '127.0.0.1', missing: null, networks: [net('<x>', 'http://"a', 8020)] };
    const zt = rr.rrTopHtml(Z, Object.assign(rr.rrFresh(), { lb: 'chat' }), NOW);
    ok(!zt.includes('<x>') && !zt.includes('"a:8020'), 'a network and its URL are escaped');
    rr.fbState.B = doc();
  }

  // ── 6. escaping, no parsing ────────────────────────────────────────────────────────────────────────────
  // escapes_html
  const X = doc();
  X.servers[0].label = '<img src=x>';
  X.recipes[0].model = '<b>m</b>';
  const xt = rr.rrTopHtml(X, Object.assign(rr.rrFresh(), { lb: 'chat' }), NOW);
  ok(xt.includes('&lt;img src=x&gt;') && !xt.includes('<img src=x>'), 'a label is escaped');
  const xr = rr.rrRecipesHtml(X, Object.assign(rr.rrFresh(), { lb: 'chat', wiz: { mode: 'run', lb: 'chat', recipe: null, q: '<x>', picks: new Set() } }));
  ok(!xr.includes('<b>m</b>'), 'a model is escaped');
  ok(!/\.reason\.(match|split|replace|includes|startsWith|indexOf)|message\.(match|split|replace|includes|startsWith|indexOf)/.test(src), "the gateway's sentences are never parsed");
  ok(!/\bcluster\b/i.test(src.replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, '').replace(/cluster-[\w-]+|\bcs-model\b/g, '')), 'no "cluster" in its words (a server is a server)');
  // the decision task's path: what a load balancer's endpoint relays to a server stating `systemone`
  eq(rr.RR_PATHS.systemone, 'POST /v1/systemone', 'a decision server is called on /v1/systemone');
console.log(`recipe_runner.node.js: ${checks} checks ok`);
})().catch((e) => { console.error(e); process.exit(1); });
