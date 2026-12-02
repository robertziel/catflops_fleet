/* A MODEL WHOSE ENGINE SIZES ITS OWN POOL (TensorFold: no pin, none taken, nothing recommended): the selector says so, the
 * form has nothing to refuse and a Start is not blocked. Found on a preview: "KV pool must be a whole
 * number" under a locked selector.
 *
 *   node tests/engine_sized_pool.node.js   (tests/test_engine_sized_pool_page.py runs it when node exists)
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const src = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.js'), 'utf8');

function load() {
  const byId = {};
  const el = () => ({ addEventListener() {}, removeAttribute() {}, setAttribute() {}, append() {},
    classList: { toggle() {}, add() {}, remove() {} }, style: {}, hidden: false, innerHTML: '',
    textContent: '', value: '', dataset: {}, querySelectorAll: () => [], querySelector: () => null,
    focus() {}, observe() {}, closest: () => null, getBoundingClientRect: () => ({}) });
  const document = {
    getElementById: (id) => (byId[id] || (byId[id] = el())),
    createElementNS: el, createElement: el, addEventListener() {},
    querySelectorAll: () => [], querySelector: () => null, activeElement: null,
    body: { style: {}, classList: { toggle() {} } },
    documentElement: { style: {}, classList: { toggle() {} } } };
  const window = { addEventListener() {}, innerWidth: 1280, innerHeight: 800, matchMedia: () => ({
    matches: false, addEventListener() {} }), localStorage: { getItem: () => null, setItem() {} } };
  const api = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout',
    'getComputedStyle', 'ResizeObserver', 'localStorage', 'navigator',
    `${src}\n;return { renderKnobs, clusterChanges, startProblem, shownOf };`)(
    document, window, () => new Promise(() => {}), { search: '', href: '' }, () => 0, () => 0,
    () => ({}), undefined, window.localStorage, { userAgent: 'node' });
  return { api, byId };
}

const TF = 'qwen3.8-flash-next-tensorfold-nvfp4';
const view = (pin, rec) => ({ configured: true, state: 'off', held: false,
  models: [{ id: TF, label: 'TF', limits: { max_model_len: 262144, max_num_seqs: [1, 16] }, kv_bytes_per_token: 15749, calibrated: false,
    launch: { cluster: { engine: 'tensorfold', speculative: false, num_speculative_tokens: 0, kv_cache_memory: null, ple_replicate: null,
      refuses: { kv_cache_memory: 'TensorFold sizes its own pool' } } } }],
  desired: { mode: 'classic', generation: 0, model_choice: TF, max_num_seqs: 6, max_model_len: 262144, max_num_batched_tokens: null,
    num_speculative_tokens: null, ple_replicate: null, kv_cache_memory: pin, kv_cache_auto: false, kv_offload_gib: null },
  limits: { max_num_seqs: [1, 48], max_model_len: [1024, 262144], max_num_batched_tokens: [2048, 65536], num_speculative_tokens: [0, 8],
    kv_cache_memory: [8000000000, 96000000000], kv_offload_gib: [0, 512], ple_replicate: [0, 1] },
  defaults: { max_num_seqs: 6, max_model_len: 262144, kv_cache_memory: null }, recommended: rec, effective: null, boxes: {} });
let checks = 0;
const ok = (v, m) => { assert.ok(v, m); checks += 1; };
const open = (c) => {
  const { api, byId } = load();
  byId['cluster-model'] = Object.assign(byId['cluster-model'] || {}, { value: TF, dataset: {} });
  ['cluster-seqs', 'cluster-context', 'cluster-spec', 'cluster-batched'].forEach((id) => { const e = api.el ? api.el(id) : null; if (e) e.value = ''; });
  api.renderKnobs(c, true, TF);
  return { api, kv: byId['cluster-kv'] };
};
{
  const c = view(null, null);
  const { api, kv } = open(c);
  ok(/sized by TensorFold/.test(kv.innerHTML), `the choice is named: ${kv.innerHTML.slice(-200)}`);
  ok(kv.value === 'engine' && kv.disabled, 'selected, and locked: no pin is taken');
  ok(api.shownOf('kv_cache_memory') === null, 'no number is shown');
  ok(!api.clusterChanges(c).some((x) => x.key === 'kv_cache_memory'), 'nothing to send');
  const p = api.startProblem(c);
  ok(!p || p.key !== 'kv_cache_memory', `a Start is not blocked by it: ${JSON.stringify(p)}`);
}
{
  const c = view(40000000000, null);          // a pin stored before this model was chosen
  const { api } = open(c);
  const ch = api.clusterChanges(c).find((x) => x.key === 'kv_cache_memory');
  ok(ch && ch.reset && ch.send === null, `a stored pin goes back to null: ${JSON.stringify(ch)}`);
}
{
  // ANOTHER MODEL STORED (a vLLM row at 28 GB), this one only PICKED: the stored model's pool is not this one's.
  const VL = 'qwen3.8-flash-next-hibrid48';
  const c = view(null, { kv_cache_memory: 28000000000 });
  c.models.push({ id: VL, label: 'VL', limits: { max_model_len: 262144, max_num_seqs: [1, 48] }, kv_bytes_per_token: 16392, calibrated: true,
    launch: { cluster: { engine: 'vllm', speculative: true, num_speculative_tokens: 4, kv_cache_memory: 28000000000, ple_replicate: true, refuses: {} } } });
  c.desired.model_choice = VL;
  c.defaults.kv_cache_memory = 28000000000;
  const { api, kv } = open(c);
  ok(kv.value === 'engine' && !/28 GB[^<]*default/.test(kv.innerHTML), `picked, not stored: ${kv.value}`);
  ok(!api.clusterChanges(c).some((x) => x.key === 'kv_cache_memory'), 'nothing to send for the pool');
  const back = load();
  back.byId['cluster-model'] = Object.assign(back.byId['cluster-model'] || {}, { value: VL, dataset: {} });
  back.api.renderKnobs(c, true, VL);
  ok(back.byId['cluster-kv'].value === '28000000000', `the stored row keeps its own pool: ${back.byId['cluster-kv'].value}`);
}
console.log(`ok · ${checks} checks`);
