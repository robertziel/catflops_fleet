/* THE CONTEXT FIELD OF AN ATTACHED SERVER IS ITS LOAD BALANCER'S ESTABLISHED WINDOW (vllm_lb/lb_window.py; operator,
 * 2026-12-05): what the other live servers of its load balancer report.
 *
 *   1. one established (`window.context_length` on its /lb/status view): the settings editor's context field is
 *      READ-ONLY at it, its note naming the load balancer and the server it was read from, and a Start sends exactly it;
 *   2. a server off its load balancer's window: the field's warning is the routing refusal's own words;
 *   3. nothing else live (`window.context_length` null) or detached (no `window`): editable, its own window;
 *   4. the pair's editor locks the same way.
 *
 *   node tests/lb_window.node.js
 */
'use strict';
const ENGINE_DECLS = JSON.parse(require('fs').readFileSync(require('path').join(__dirname, 'fixtures', 'engine-declarations.json'), 'utf8'));
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const src = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.js'), 'utf8');
const els = new Map();
const el = () => ({ addEventListener() {}, removeAttribute() {}, setAttribute() {}, append() {},
  classList: { _s: new Set(), toggle(c, on) { if (on === undefined ? !this._s.has(c) : on) this._s.add(c); else this._s.delete(c); },
    add(c) { this._s.add(c); }, remove(c) { this._s.delete(c); }, contains(c) { return this._s.has(c); } },
  style: {}, hidden: false, innerHTML: '', textContent: '', value: '', dataset: {}, disabled: false, open: false,
  title: '', querySelectorAll: () => [], querySelector: () => null, focus() {}, observe() {}, closest: () => null,
  contains: () => false, getBoundingClientRect: () => ({}) });
const byId = (id) => { if (!els.has(id)) els.set(id, el()); return els.get(id); };
const document = { getElementById: byId, createElementNS: el, createElement: el, addEventListener() {},
  querySelectorAll: () => [], querySelector: () => null, activeElement: null,
  body: { style: {}, classList: { toggle() {} } }, documentElement: { style: {}, classList: { toggle() {} } } };
const window = { addEventListener() {}, innerWidth: 1280, innerHeight: 800, matchMedia: () => ({
  matches: false, addEventListener() {} }), localStorage: { getItem: () => null, setItem() {} } };

/** What the page's fetch answers: nothing, unless a check says otherwise (an estimate, asked as a field is picked). */
let fetchImpl = () => new Promise(() => {});
const api = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout',
  'getComputedStyle', 'ResizeObserver', 'localStorage', 'navigator',
  `${src}\n;return { renderCluster, localBody, localChanges };`)(
  document, window, (...a) => fetchImpl(...a), { search: '', href: '' }, () => 0, () => 0,
  () => ({}), undefined, window.localStorage, { userAgent: 'node' });

const TWIN = 'qwen3.8-27b-nvidia-nvfp4@uncensored', ORIGINAL = 'qwen3.8-27b-nvidia-nvfp4';
const ROW = { id: ORIGINAL, label: 'Qwen3.8 27B · dense NVFP4', served_name: 'Qwen/Qwen3.8-27B', size_gib: 20.4,
  limits: { max_model_len: 262144, max_num_seqs: [1, 48] }, launch: { cluster: { engine: 'sglang', speculative_method: 'mtp', num_speculative_tokens: 4 } },
  uncensored: { path: 'Qwen3.8-27B-NVFP4_uncensored', default: true, calibration: 'c' }, unsupported: '' };
const choice = (ref, uncensored, checkpoint) => ({ ref, model_choice: ORIGINAL, uncensored, label: ROW.label, checkpoint,
  size_gib: 20.4, limits: { max_model_len: 262144, max_num_seqs: [1, 48] }, overhead_chunk: 2048, engine: 'vllm' });
const CHOICES = [choice(TWIN, true, 'Qwen3.8-27B-NVFP4_uncensored'), choice(ORIGINAL, false, 'Qwen3.8-27B-NVFP4')];
const FIT = { fit: { weights_gib: 20.4, overhead_gib: 3.4, kv_gib: 4.3, why: 'measured', budget_gib: 28.8 }, refused: '' };
const APPLIER = { listening: true, heartbeat_age_s: 12, host: 'node-a-host', applying: null,
  applied: { id: 3, at: 1, state: 'up', force: false, launch: {}, done_at: 2, exit: 0, stderr: '', refused: '' },
  container: { status: 'running', exit_code: 0, restarts: 0 }, error: '', log_tail: null };
const DESIRED = { mode: 'cluster', id: 3, force: false, model: TWIN, model_choice: ORIGINAL, uncensored: true,
  max_model_len: 131072, max_num_seqs: 4, gpu_memory_utilization: 0.9, max_num_batched_tokens: null,
  kv_cache_memory: null, kv_offload_ram_gib: null };
const TOPO = { tp: 1, boxes: ['node-a'], control: 'local', why: '', steps: ['load', 'warm up', 'serve'] };
const clusterOf = (over) => Object.assign({ name: 'node', configured: true, switch: '/lb/servers/node', topology: TOPO, state: 'running', held: true,
  detail: 'TP=1 up on node-a (intent #3 (up))', desired: DESIRED, effective: { model_choice: ORIGINAL, uncensored: true,
    max_num_seqs: 4, max_model_len: 131072, num_speculative_tokens: 0, engine: 'vllm', served_name: 'Qwen/Qwen3.8-27B',
    gpu_memory_utilization: 0.9, kv_cache_dtype: 'fp8_e4m3', prefix_caching: true },
  boxes: { 'node-a': { label: 'node-a-gpu', rank: { present: true, running: true }, hold: { blockers: [] } } },
  loaded_model: { served_name: 'Qwen/Qwen3.8-27B', spec: ORIGINAL, label: ROW.label, max_model_len: 131072 },
  models: [], limits: { max_model_len: 262144, max_num_seqs: [1, 48] }, since: 1791741000, up_since: 1791741000,
  declared: null, applier: APPLIER, choices: CHOICES, fit: FIT, loading: {}, store_error: '',
  ram_tier: { max_gib: 32, refused: '' }, engines: { vllm: ENGINE_DECLS['vllm/chat'] } }, over || {});
const node = { kind: 'cluster', url: 'http://node-a:8000', live: true, running: 0, waiting: 0, inflight: 0,
  depth_known: true, served_models: ['Qwen/Qwen3.8-27B'], max_model_len: 131072, history: {},
  throughput: { source: 'metrics', generated: { tok_s: 0 }, prompt: {}, engine_totals: {},
    kv_pool: { tokens: 168937, bytes: null, blocks: 116, block_tokens: 1568 } } };
const statusOf = (cluster) => ({ now: 1791742000, server: cluster, backends: [node], leases: [], hardware: {},
  broker: { enabled: false }, config: {}, models: { cluster: [ROW], classic: [] } });
const html = (id) => byId(id).innerHTML;
const esc = (t) => String(t).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')
  .replace(/'/g, '&#39;');
let checks = 0;

const W = { load_balancer: 'chat', context_length: 65536, established_by: 'inkling2', serves: 65536, problem: '' };

// 1. attached: read-only at the load balancer's window, the note naming it, a Start sending it.
{
  const c = clusterOf({ window: W, desired: Object.assign({}, DESIRED, { mode: 'off' }) });
  api.renderCluster(statusOf(c));
  assert.strictEqual(byId('cluster-context').disabled, true, 'the context field is read-only');
  assert.strictEqual(byId('cluster-context').value, '65536');
  assert.ok(html('cluster-context').includes('65,536'), html('cluster-context'));
  assert.strictEqual(html('cluster-context-note'), "load balancer chat&#39;s window · from inkling2");
  assert.strictEqual(byId('cluster-context-warn').hidden, true);
  assert.strictEqual(api.localBody(c, 'start').max_model_len, 65536, 'a Start sends the load balancer\'s window');
  assert.strictEqual(byId('cluster-seqs').disabled, false, 'the other fields stay editable');
  checks += 7;
}

// 2. off its window: the warning is the routing refusal's words.
{
  const problem = "node serves a 131,072-token window, and load balancer chat's is 65,536 (established by inkling2): not routed to until it runs at 65,536 (start it again)";
  api.renderCluster(statusOf(clusterOf({ window: Object.assign({}, W, { serves: 131072, problem }) })));
  assert.strictEqual(byId('cluster-context-warn').hidden, false);
  assert.strictEqual(html('cluster-context-warn'), esc(problem));
  checks += 2;
}

// 3. nothing else live, or detached: editable, its own value.
{
  byId('cluster-context').disabled = true;
  api.renderCluster(statusOf(clusterOf({ window: Object.assign({}, W, { context_length: null, established_by: null }) })));
  assert.strictEqual(byId('cluster-context').disabled, false, 'nothing else live: its own window, editable');
  checks += 1;
}
{
  byId('cluster-context').disabled = true;
  const c = clusterOf({ window: null });
  api.renderCluster(statusOf(c));
  assert.strictEqual(byId('cluster-context').disabled, false, 'a detached server keeps its own window');
  assert.strictEqual(api.localBody(clusterOf({ window: null, desired: Object.assign({}, DESIRED, { mode: 'off' }) }), 'start').max_model_len, 131072);
  checks += 2;
}

// 4. the pair's editor locks the same way.
{
  const pair = clusterOf({ name: 'pair', switch: '/lb/servers/pair', window: W, choices: undefined, fit: undefined,
    topology: { tp: 2, boxes: ['node-1', 'node-2'], control: 'ssh', why: '', steps: [] },
    desired: { mode: 'off', generation: 1, max_num_seqs: 8, max_model_len: 131072, model_choice: ORIGINAL } });
  api.renderCluster(statusOf(pair));
  assert.strictEqual(byId('cluster-context').disabled, true, 'the pair\'s context is its load balancer\'s too');
  assert.strictEqual(byId('cluster-context').value, '65536');
  assert.strictEqual(html('cluster-context-note'), "load balancer chat&#39;s window · from inkling2");
  checks += 3;
}

console.log(`lb_window.node.js: ${checks} checks passed`);
