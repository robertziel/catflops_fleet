/* THE DEFAULT-MODEL CONTROL in the grid's row head (vllm_lb/static/box_grid.js bgRowHead `defaults`, bgDefaultHtml,
 * bgAct 'default' / 'undefault'; lb default_model.py): "Make default" tags the row's model on the load balancer it
 * answers on, "Default ★" says it is the tag and clears it, a substitute is said in the title — no dialog.
 * Run: docker run --rm -v "$PWD":/repo:ro -w /repo/lb node:22-slim node tests/default_model.node.js */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const st = path.join(__dirname, '..', 'vllm_lb', 'static');
const board = fs.readFileSync(path.join(st, 'fleet_board.js'), 'utf8');
const src = fs.readFileSync(path.join(st, 'box_grid.js'), 'utf8');
const sent = [];
const fetch = (url, opts) => { sent.push({ url, method: opts.method, body: opts.body ? JSON.parse(opts.body) : null });
  return Promise.resolve({ ok: true, json: () => Promise.resolve({}) }); };
const document = { getElementById: () => null, querySelector: () => null };
const bg = new Function('document', 'fetch', `${board}\n${src}
;return { bgRowHead, bgHeadHtml, bgDefaultHtml, bgAct, bgRows };`)(document, fetch);

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };
const eq = (a, b, msg) => { assert.deepStrictEqual(a, b, msg); checks += 1; };

const srv = (name, model_id, extra) => Object.assign({ name, label: null, recipe: null, target: null, control: 'ssh',
  boxes: ['box-a'], group: 'g', load_balancer: 'chat', phase: { name: 'running', reason: '' }, model_id, model: model_id,
  task: 'chat', seats: 4 }, extra || {});
const doc = (dm) => ({
  gateway: 'gw',
  groups: [{ name: 'g', link: null, root: false, boxes: [{ name: 'box-a', label: null, memory_gib: 100, used_gib: 1, reachable: true, setup: 'ready' }] }],
  recipes: [],
  load_balancers: [{ name: 'chat', task: 'chat', default: true, names: [], loose: ['one'], servers: ['one', 'two'],
    endpoint: { port: 8020 }, default_model: dm }],
  servers: [srv('one', 'model-one'), srv('two', 'model-two')],
});
const rowOf = (B, mid) => bg.bgRows(B, ['box-a']).find((r) => bg.bgRowHead(B, r, ['box-a'], []).mid === mid);

// no tag: each row offers "Make default", naming what an unnamed request reaches now
const B0 = doc({ tag: null, by: null, at: null, model: 'model-one', reason: 'rule', loose: true, error: '', tag_servers: [] });
const h1 = bg.bgRowHead(B0, rowOf(B0, 'model-two'), ['box-a'], []);
eq(h1.defaults, [{ lb: 'chat', tag: null, tagged: false, orphan: false, model: 'model-one', reason: 'rule', loose: true, error: '' }], 'the load balancer\'s default, read from the board');
const make = bg.bgHeadHtml(h1, 0);
ok(make.includes('data-bg="default"') && make.includes('data-lb="chat"') && make.includes('data-v="model-two"'), 'Make default tags this row\'s model id on its load balancer');
ok(/title="make this the default model of load balancer chat[^"]*now: model-one/.test(make), 'a hover title says what it does and what is the default now');
ok(!/confirm\(|alert\(/.test(src), 'no dialog');

// tagged and serving: "Default ★", a click clears
const B1 = doc({ tag: 'Served/Two', by: 'x', at: 1, model: 'Served/Two', reason: 'tagged', loose: true, error: '', tag_servers: ['two'] });
const h2 = bg.bgRowHead(B1, rowOf(B1, 'model-two'), ['box-a'], []);
const on = bg.bgHeadHtml(h2, 0);
ok(on.includes('Default ★') && on.includes('data-bg="undefault"') && !on.includes('offline'), 'the tagged row says Default ★ — a tag by served name matched by its servers (tag_servers)');
ok(bg.bgHeadHtml(bg.bgRowHead(B1, rowOf(B1, 'model-one'), ['box-a'], []), 0).includes('Make default'), 'another row may take the tag');

// tagged and offline: the substitute is said, never silent
const B2 = doc({ tag: 'model-two', by: 'x', at: 1, model: 'model-one', reason: 'substitute', loose: true, error: '', tag_servers: ['two'] });
const sub = bg.bgHeadHtml(bg.bgRowHead(B2, rowOf(B2, 'model-two'), ['box-a'], []), 0);
ok(sub.includes('bg-default-sub') && sub.includes('offline') && sub.includes('they go to model-one'), 'offline: the substitute named in the title');

// a load balancer refusing unnamed requests offers no tag; an unreadable tag file is said
const B3 = doc({ tag: null, by: null, at: null, model: null, reason: null, loose: false, error: '', tag_servers: [] });
ok(!bg.bgHeadHtml(bg.bgRowHead(B3, rowOf(B3, 'model-one'), ['box-a'], []), 0).includes('data-bg="default"'), 'loose: refuse — nothing to tag');
const B4 = doc({ tag: null, by: null, at: null, model: 'model-one', reason: 'tag_unreadable', loose: true, error: '/s/default-model.json is unreadable', tag_servers: [] });
const unread = bg.bgHeadHtml(bg.bgRowHead(B4, rowOf(B4, 'model-one'), ['box-a'], []), 0);
ok(unread.includes('tag file unreadable') && /<button[^>]*data-bg="undefault"[^>]*data-lb="chat"/.test(unread), 'an unreadable tag file is said, with a working clear');

// a tag naming nothing attached (a removed model): every row offers to clear it — never a substitute forever, silently
const B5 = doc({ tag: 'gone-model', by: 'x', at: 1, model: 'model-one', reason: 'substitute', loose: true, error: '', tag_servers: [] });
const orphan = bg.bgHeadHtml(bg.bgRowHead(B5, rowOf(B5, 'model-one'), ['box-a'], []), 0);
ok(/<button[^>]*data-bg="undefault"/.test(orphan) && orphan.includes('gone-model'), 'an orphan tag: a clear control naming it');
ok(orphan.includes('Make default'), '…and the row may still take the tag');

// the clicks: one POST each
bg.bgAct('default', { lb: 'chat', v: 'model-two' });
bg.bgAct('undefault', { lb: 'chat' });
eq(sent.map((s) => [s.method, s.url, s.body]), [
  ['POST', '/lb/load-balancers/chat/default-model', { model: 'model-two' }],
  ['POST', '/lb/load-balancers/chat/default-model/clear', {}],
], 'tag and clear: the admin API, one POST each');

console.log(`default_model.node.js: ${checks} checks passed`);
