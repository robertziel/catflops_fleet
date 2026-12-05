/* THE SERVER TABS on the page (vllm_lb/static/clusters.js; worklog/parallel-clusters.md, "Servers, not clusters").
 * Operator (2026-10-17): "Update that to servers not clusters … Servers tab should not open separate view. Should only
 * switch server view." — ONE TAB PER SERVER in this run (its name, a state dot, the default one marked); a server tab
 * only SELECTS that server (gateway.js draws it: card, engine, requests).
 *
 *   1. a WAI-ARIA tablist: role=tab buttons, aria-selected, roving tabindex, arrow keys / Home / End, the hash;
 *   2. the tabs are KEYED by the run's names: a poll that changes nothing leaves the buttons (and the focus) alone;
 *      a changed state repaints the dot only;
 *   3. selecting a tab selects the server and asks gateway.js to draw it (`renderStatus`), on the page — never a panel;
 *   4. nothing is started or written here: a server is started from the Fleet board (fleet_board.js) — no "+", no post;
 *   5. words say "server", never "cluster", to the operator; "Cluster" is the hardware section (index.html);
 *   6. words are escaped; nothing names a box's kind (tests/test_hardware_guard.py).
 *
 *   node tests/server_tabs.node.js   (tests/test_server_tabs_page.py runs it)
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const STATIC = path.join(__dirname, '..', 'vllm_lb', 'static');
const src = fs.readFileSync(path.join(STATIC, 'clusters.js'), 'utf8');
const els = new Map();
const el = (id) => {
  const attrs = {};
  return { id, hidden: false, innerHTML: '', textContent: '', className: '', dataset: {}, tabIndex: -1, disabled: false,
    focused: 0, listeners: {}, children: [],
    addEventListener(k, f) { this.listeners[k] = f; }, setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return attrs[k]; }, focus() { this.focused += 1; }, scrollIntoView() {},
    querySelectorAll() { return []; } };
};
const byId = (id) => { if (!els.has(id)) els.set(id, el(id)); return els.get(id); };
const posted = [];
let answer = { ok: true, status: 200, body: {} };
const fetchImpl = (url, opts) => { posted.push([url, (opts || {}).method, (opts || {}).body]);
  const a = answer; return Promise.resolve({ ok: a.ok, status: a.status, json: async () => a.body }); };
const location = { hash: '', pathname: '/' };
const history = { replaceState(_, __, url) { location.hash = url.startsWith('#') ? url : ''; } };
const document = { getElementById: byId, addEventListener() {}, body: { dataset: {} } };
// gateway.js, as clusters.js meets it on the page: the status it last drew, and the one entry that redraws the page.
let drawn = 0;
const lastStatus = { servers: {} };
const renderStatus = () => { drawn += 1; };
const api = new Function('document', 'fetch', 'location', 'history', 'lastStatus', 'renderStatus',
  `${src}\n;return { renderClusters, selectTab, tabKey, tabIds: () => clTabIds.slice(),
    selected: () => selectedCluster };`)(document, fetchImpl, location, history, lastStatus, renderStatus);

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };

const pair = { name: 'pair', configured: true, state: 'running', default: true, held: true, detail: 'TP=2 pair up',
  topology: { tp: 2, boxes: ['box-a', 'box-b'], control: 'ssh', why: '', steps: [] },
  desired: { mode: 'cluster' }, loaded_model: { label: 'Model A', served_name: 'org/model-a' }, switch: '/lb/servers/pair' };
const node = { name: 'node', configured: true, state: 'off', default: false, held: false, detail: 'off',
  topology: { tp: 1, boxes: ['box-c'], control: 'local', why: '', steps: [] },
  desired: { mode: 'off', model: 'model-b' }, loaded_model: null, switch: '/lb/servers/node' };
const declared = [
  { name: 'pair', control: 'ssh', boxes: ['box-a', 'box-b'], tp: 2, model: null, boot: true, active: true, blocked_by: [], available: false, default: true },
  { name: 'node', control: 'local', boxes: ['box-c'], tp: 1, model: 'model-b', boot: false, active: true, blocked_by: [], available: false },
  { name: 'alt', control: 'ssh', boxes: ['box-a', 'box-b'], tp: 2, model: null, boot: false, active: false,
    blocked_by: [{ box: 'box-a', server: 'pair' }, { box: 'box-b', server: 'pair' }], available: false },
  { name: 'spare', control: 'local', boxes: ['box-e'], model: 'model-c', boot: false, active: false, blocked_by: [], available: true },
];
const status = { servers: { pair, node }, declared, backends: [] };

// 1 + 2. one tab per server, keyed; "+" is not among them
{
  const list = byId('tablist');
  api.renderClusters(status);
  assert.deepStrictEqual(api.tabIds(), ['tab-btn-s-pair', 'tab-btn-s-node']); checks += 1;
  ok((list.innerHTML.match(/role="tab"/g) || []).length === 2 && !/tab-btn-fleet|tab-btn-clusters|Fleet|Clusters/.test(list.innerHTML),
    `two server tabs rendered into the list, no Fleet or Clusters tab: ${list.innerHTML}`);
  const tPair = byId('tab-btn-s-pair'), tNode = byId('tab-btn-s-node');
  ok(/class="diode ok"/.test(list.innerHTML) && /class="diode off"/.test(list.innerHTML), 'a state dot per tab: running ok, off off');
  // NO "default" CHIP (operator 2026-12-05, "we don't need that?"): every server a default load balancer routes to
  // carried it — four of six tabs — so it named nothing; the default is a load balancer's setting, shown there
  ok(!/cl-default|>default</.test(list.innerHTML), 'no tab carries a default chip');
  ok(/data-server="pair"/.test(list.innerHTML) && /aria-controls="cluster-panel"/.test(list.innerHTML), 'a server tab controls the one server panel');
  ok(tPair.getAttribute('aria-selected') === 'true' && tNode.getAttribute('aria-selected') === 'false',
    'the first server is selected at load (no hash)');
  ok(tPair.tabIndex === 0 && tNode.tabIndex === -1, 'roving tabindex');
  ok(api.selected() === 'pair', 'the selection is the first server');
  const before = list.innerHTML;
  api.renderClusters(status);
  ok(list.innerHTML === before, 'a poll with the same names and states rewrites nothing');
  api.renderClusters({ ...status, servers: { pair, node: { ...node, state: 'starting' } } });
  ok(list.innerHTML === before && /diode warn/.test(tNode.innerHTML) && tNode.dataset.state === 'starting',
    'a state change repaints that tab\'s dot, not the list');
  ok(!/tab-n-add|not in this run/.test(src), 'the tabs carry no count of servers out of the run: the Fleet board shows them');
}

// 3. a server tab selects; keys and hash
{
  const tPair = byId('tab-btn-s-pair'), tNode = byId('tab-btn-s-node');
  const was = drawn;
  api.selectTab('node', false);
  ok(api.selected() === 'node' && tNode.getAttribute('aria-selected') === 'true' && tPair.getAttribute('aria-selected') === 'false', 'the node tab selects the node');
  ok(drawn === was + 1, 'selecting asks gateway.js to draw the page for it (renderStatus)');
  ok(location.hash === '#node', 'the hash keeps the selection');
  api.selectTab('add', false);
  ok(api.selected() === 'node' && tNode.getAttribute('aria-selected') === 'true' && location.hash === '#node', '"add" is no tab: nothing is selected, the page stays');
  api.tabKey({ key: 'ArrowRight', target: tNode, preventDefault() {} });
  ok(tPair.getAttribute('aria-selected') === 'true' && tPair.focused === 1, 'ArrowRight wraps to the first server and focuses it (+ is not in the tab ring)');
  api.tabKey({ key: 'End', target: tPair, preventDefault() {} });
  ok(tNode.getAttribute('aria-selected') === 'true', 'End: the last server');
  api.tabKey({ key: 'Home', target: tNode, preventDefault() {} });
  ok(tPair.getAttribute('aria-selected') === 'true' && api.selected() === 'pair' && location.hash === '#pair', 'Home: the first server');
  api.selectTab('nobody', false);
  ok(api.selected() === 'pair' && tPair.getAttribute('aria-selected') === 'true', 'an unknown name selects nothing new');
  // a server leaving the run: its tab goes, the selection falls back to the first
  api.selectTab('node', false);
  api.renderClusters({ ...status, servers: { pair } });
  assert.deepStrictEqual(api.tabIds(), ['tab-btn-s-pair']); checks += 1;
  ok(byId('tab-btn-s-pair').getAttribute('aria-selected') === 'true', 'the one remaining server is the selected tab');
  api.renderClusters({ servers: {}, declared: [] });
  assert.deepStrictEqual(api.tabIds(), []); checks += 1;
  api.renderClusters(status);
}

// 4. nothing is started or written from the tabs: the hash is always the selection
{
  location.hash = '#add';
  api.renderClusters(status);
  api.selectTab('node', false);
  ok(location.hash === '#node' && api.selected() === 'node', 'no hash is held for a modal: the hash is the selection');
  ok(!posted.length, 'the tabs post nothing: every write is the Fleet board\'s');
  ok(!/launcher|declaredInner|renderAdd|postRunAction|add-panel|cl-card|tab-btn-add|tab-add|CL_ADD/i.test(src.replace(/\/\*[\s\S]*?\*\//g, '')),
    'no + tab, no launcher hook and no declared-servers list in the tabs');
  // 5 + 6. the operator reads "server"; no hardware word
  const words = src.replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, '');
  const shown = [...words.matchAll(/(?:aria-label|title)="([^"$]*)"|>([^<`$]*cluster[^<`$]*)</gi)].map((m) => m[1] || m[2]).filter(Boolean);
  const said = shown.filter((t) => /cluster/i.test(t));
  ok(!said.length, `the operator reads "server", never "cluster": ${said.join(' | ')}`);
  ok(!/unified|discrete|gb10|rtx|radeon|box-a/i.test(src), 'no hardware word in the tabs source');
  const names = (code) => new Set([...code.matchAll(/^(?:async )?(?:function|const|let|class) ([A-Za-z_$][\w$]*)/gm)].map((m) => m[1]));
  const gw = names(fs.readFileSync(path.join(STATIC, 'gateway.js'), 'utf8'));
  const clash = [...names(src)].filter((n) => gw.has(n));
  ok(!clash.length, `top-level names clusters.js shares with gateway.js: ${clash.join(', ')}`);
  console.log(`ok ${checks} checks`);
}
