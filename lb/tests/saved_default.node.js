/* THE LOAD CONTROLS AND THE DEPLOYMENT'S SAVED DEFAULT ON THE CLUSTER CARD (saved_default.py):
 *
 *   SAVED     where `cluster.saved_default` loads, it IS "default" on the card for ITS model: every field note says
 *             "default X · saved", "Use saved default" returns the picker and every knob to it, and a field set back to
 *             it is SENT AS ITS VALUE — null on the wire is the catalog's default, which this is not. Another model in
 *             the picker keeps the catalog's. A saved default the LB refuses at load is named, red, and is nobody's
 *             default (no fallbacks: never trimmed, never replaced by a stand-in).
 *   SAVE      "Save as default" takes the form exactly as a Start would send it — the picked row and every knob, null
 *             where the engine takes none — and is disabled while the form IS the saved default.
 *   PRESELECT a form with no stored model preselects the first model AT ITS DEFAULT CHECKPOINT (or the saved row) —
 *             never the original row under a model whose default is its twin, which listed a phantom change.
 *   RESET     "Use … default" resets the checkpoint row too, not only the numbers.
 *   NAMED     the picker names the model's default (the saved row, or its default checkpoint).
 *   ESTIMATE  the estimate of a PLE split is asked (an undeclared variable threw), and a refused estimate is said in the
 *             LB's words instead of silently showing nothing.
 *
 *   node tests/saved_default.node.js   (run by deploy/ci/gates.sh browser)
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const src = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.js'), 'utf8');
const els = new Map();
const el = () => ({ addEventListener() {}, removeAttribute() {}, setAttribute() {}, append() {}, options: [],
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
let fetched = [];
let answer = () => ({ ok: false, status: 400, json: async () => ({ error: { message: "the box's MemTotal is not observed yet" } }) });
const fetchStub = async (url) => { fetched.push(String(url)); return answer(url); };
const api = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout',
  'getComputedStyle', 'ResizeObserver', 'localStorage', 'navigator',
  `${src}\n;return { defaultOf, catalogDefaultOf, fieldNote, clusterChanges, changeList, freshRow, defaultRowOf,
    savedSelection, selectionKey, renderSavedDefault, openDefaultConfirm, askEstimate, renderClusterEstimate,
    setStatus: (s) => { lastStatus = s; }, sendOf };`)(
  document, window, fetchStub, { search: '', href: '' }, () => 0, () => 0,
  () => ({}), undefined, window.localStorage, { userAgent: 'node' });
const reset = () => els.clear();
const pick = (id, v) => { byId(id).value = String(v); byId(id).dataset.dirty = '1'; };
let checks = 0;

const DENSE = 'qwen3.8-27b-nvidia-nvfp4';
const DFLASH = 'qwen3.8-27b-dflash2';
const MODELS = [
  { id: DENSE, label: 'Qwen3.8 27B · dense NVFP4', limits: { max_model_len: 262144, max_num_seqs: [1, 48] },
    kv_bytes_per_token: 36864, calibrated: true, uncensored: { default: true },
    tuned: null,
    launch: { cluster: { engine: 'vllm', speculative: true, num_speculative_tokens: 4, kv_cache_memory: 48000000000,
      ple_replicate: null, refuses: {}, kv_cache_dtype: null } } },
  { id: DFLASH, label: 'Qwen3.8 27B · DFlash2', limits: { max_model_len: 262144, max_num_seqs: [1, 48] },
    kv_bytes_per_token: 36864, calibrated: true,
    launch: { cluster: { engine: 'vllm', speculative: true, num_speculative_tokens: 4, kv_cache_memory: 28000000000,
      ple_replicate: true, refuses: {}, kv_cache_dtype: null } } },
];
const SAVED = { model_choice: DENSE, uncensored: true, max_num_seqs: 4, max_model_len: 131072,
  max_num_batched_tokens: 16384, num_speculative_tokens: 3, ple_replicate: null, kv_cache_memory: 40000000000,
  kv_offload_gib: 0, long_prefill_token_threshold: 0, kv_cache_dtype: null };
const OFF = {
  configured: true, state: 'off', held: false, models: MODELS, switch: '/lb/servers/pair', name: 'pair',
  desired: { mode: 'classic', generation: 3, model_choice: DENSE, max_num_seqs: 6, max_model_len: 262144,
    max_num_batched_tokens: null, num_speculative_tokens: null, ple_replicate: null, kv_cache_memory: null,
    kv_cache_auto: false, kv_offload_gib: 0, long_prefill_token_threshold: 0, uncensored: true, kv_cache_dtype: null },
  limits: { max_num_seqs: [1, 48], max_model_len: [1024, 262144], max_num_batched_tokens: [2048, 65536],
    num_speculative_tokens: [0, 8], kv_cache_memory: [8000000000, 96000000000], kv_offload_gib: [0, 512],
    long_prefill_token_threshold: [0, 65536], ple_replicate: [0, 1], uncensored: [0, 1] },
  defaults: { max_num_seqs: 16, max_model_len: 262144, max_num_batched_tokens: 8192, num_speculative_tokens: 4,
    kv_cache_memory: null, kv_offload_gib: 0, ple_replicate: null },
  boxes: {}, saved_default: null,
};
const withSaved = (settings, over) => Object.assign({}, OFF, {
  saved_default: Object.assign({ settings, saved_at: 1796212800, by: 'admin', error: '' }, over || {}) });

// 1. Saved for its model: every default is the saved figure, its note says so with who and when; the catalog's stays
//    for another model, and for a key the saved default leaves null.
{
  reset();
  const c = withSaved(SAVED);
  assert.strictEqual(api.defaultOf(c, 'max_num_seqs', DENSE), 4);
  assert.strictEqual(api.defaultOf(c, 'max_num_batched_tokens', DENSE), 16384);
  assert.strictEqual(api.defaultOf(c, 'kv_cache_memory', DENSE), 40000000000);
  assert.strictEqual(api.defaultOf(c, 'uncensored', DENSE), 1);
  assert.strictEqual(api.defaultOf(c, 'max_num_batched_tokens', DFLASH), 8192, 'another model: the catalog\'s');
  assert.strictEqual(api.defaultOf(c, 'kv_cache_memory', DFLASH), 28000000000);
  assert.strictEqual(api.catalogDefaultOf(c, 'max_num_batched_tokens', DENSE), 8192);
  const note = api.fieldNote(c, 'max_num_batched_tokens', DENSE, false);
  assert.ok(note.includes('default 16,384 &middot; saved') && note.includes('by admin') && note.includes('UTC'), note);
  assert.ok(!api.fieldNote(c, 'max_num_batched_tokens', DFLASH, false).includes('saved'));
  checks += 9;
}

// 2. A field set back to the SAVED default travels as its value; to the catalog's (nothing saved) as null.
{
  reset();
  const c = Object.assign(withSaved(SAVED), { desired: Object.assign({}, OFF.desired, { max_num_batched_tokens: 8192 }) });
  byId('cluster-model').value = `${DENSE}@uncensored`;
  pick('cluster-batched', 16384);
  const ch = api.clusterChanges(c).find((x) => x.key === 'max_num_batched_tokens');
  assert.ok(ch && ch.reset && ch.send === 16384, JSON.stringify(ch));
  assert.ok(api.changeList(c, [ch]).endsWith('(default)'));
  pick('cluster-batched', 8192);
  const back = api.clusterChanges(Object.assign({}, OFF, { desired: Object.assign({}, OFF.desired,
    { max_num_batched_tokens: 16384 }) })).find((x) => x.key === 'max_num_batched_tokens');
  assert.ok(back && back.reset && back.send === null, JSON.stringify(back));
  assert.strictEqual(api.sendOf(c, 'ple_replicate', DENSE, 2, true), null, '"as the model says" is null on the wire');
  checks += 4;
}

// 3. A REFUSED saved default (a model the catalog no longer has) is nobody's default — the catalog's stays — and the
//    card names it, red, with a way to clear it.
{
  reset();
  const c = withSaved(Object.assign({}, SAVED, { model_choice: 'retired-model' }),
    { error: "the saved default no longer loads: unknown model_choice 'retired-model'" });
  byId('cluster-model').value = `${DENSE}@uncensored`;
  assert.strictEqual(api.defaultOf(c, 'max_num_batched_tokens', DENSE), 8192);
  assert.strictEqual(api.defaultRowOf(c, DENSE), `${DENSE}@uncensored`, 'the catalog\'s row, not the refused one');
  api.renderSavedDefault(c, true);
  const line = byId('cluster-saved-default');
  assert.ok(line.innerHTML.includes('Saved default refused') && line.innerHTML.includes('retired-model'), line.innerHTML);
  assert.ok(line.classList.contains('bad'));
  assert.strictEqual(byId('cluster-clear-default').hidden, false, 'a refused one can be cleared');
  checks += 5;
}

// 4. nothing stored — the first model at ITS DEFAULT CHECKPOINT (the twin here), or the saved default's row.
{
  reset();
  const rows = [
    { value: DENSE, m: MODELS[0], uncensored: false, gone: [] },
    { value: `${DENSE}@uncensored`, m: MODELS[0], uncensored: true, gone: [] },
    { value: DFLASH, m: MODELS[1], uncensored: false, gone: [] },
  ];
  assert.strictEqual(api.freshRow(OFF, rows, true), `${DENSE}@uncensored`);
  assert.strictEqual(api.freshRow(withSaved(Object.assign({}, SAVED, { model_choice: DFLASH, uncensored: false })), rows, true), DFLASH);
  assert.strictEqual(api.freshRow(OFF, rows.slice(2), true), DFLASH);
  assert.strictEqual(api.freshRow(OFF, [], true), null);
  checks += 4;
}

// 5. the reset's row is the default CHECKPOINT of the picked model — or the saved default's row.
{
  reset();
  assert.strictEqual(api.defaultRowOf(OFF, DENSE), `${DENSE}@uncensored`);
  assert.strictEqual(api.defaultRowOf(OFF, DFLASH), DFLASH);
  assert.strictEqual(api.defaultRowOf(withSaved(SAVED), DFLASH), `${DENSE}@uncensored`);
  checks += 3;
}

// 6. SAVE takes the form as a Start sends it; disabled while the form IS the saved default.
{
  reset();
  const c = withSaved(SAVED);
  byId('cluster-model').value = `${DENSE}@uncensored`;
  byId('cluster-seqs').value = '4';
  byId('cluster-context').value = '131072';
  byId('cluster-batched').value = '16384';
  byId('cluster-spec').value = '3';
  byId('cluster-kv').value = '40000000000';
  byId('cluster-offload').value = '0';
  byId('cluster-ple').value = '2';
  const sel = api.savedSelection(c);
  assert.deepStrictEqual(sel, SAVED, JSON.stringify(sel));
  api.renderSavedDefault(c, true);
  assert.strictEqual(byId('cluster-save-default').disabled, true, 'the form is the saved default');
  assert.strictEqual(byId('cluster-save-default').title, 'the form is the saved default');
  byId('cluster-seqs').value = '8';
  api.renderSavedDefault(c, true);
  // The confirm's title is set by the code that opens it: it names this machine too.
  api.setStatus({ servers: { pair: c }, backends: [] });
  api.openDefaultConfirm('save');
  assert.strictEqual(byId('cluster-default-confirm-title').textContent, "Save this as this machine's default?");
  assert.strictEqual(byId('cluster-default-confirm-go').textContent, 'Save as local default');
  api.openDefaultConfirm('clear');
  assert.strictEqual(byId('cluster-default-confirm-title').textContent, "Clear this machine's default?");
  // …and its go button says "local default" like the title and the card's Clear button:
  // "Clear the default" was the one place left that did not.
  assert.strictEqual(byId('cluster-default-confirm-go').textContent, 'Clear local default');
  assert.strictEqual(byId('cluster-save-default').disabled, false);
  assert.ok(byId('cluster-saved-default').innerHTML.includes('<b>Local default</b>')
    && byId('cluster-saved-default').innerHTML.includes('concurrency 4')
    && byId('cluster-saved-default').innerHTML.includes('saved as this machine&#39;s default by'),
    byId('cluster-saved-default').innerHTML);
  // THE OPERATOR'S WORDS: "setup on local machine" and "default after each system boot" — what the card reads with
  // nothing saved says both, and the button says local.
  api.renderSavedDefault(OFF, true);
  assert.ok(/No local default.*boot and Start use the catalog defaults/.test(byId('cluster-saved-default').innerHTML),
    byId('cluster-saved-default').innerHTML);
  // the editor's markup: server_editor.js (one definition for `/` and /legacy)
  assert.ok(require('fs').readFileSync(require('path').join(__dirname, '..', 'vllm_lb', 'static', 'server_editor.js'), 'utf8')
    .includes('>Save as local default</button>'), 'the button names the local machine');
  // locked (the pair on its way down): no button, the line only when something is stored
  api.renderSavedDefault(OFF, false);
  assert.strictEqual(byId('cluster-save-default').hidden, true);
  assert.strictEqual(byId('cluster-saved-default').hidden, true);
  checks += 7;
}

// 6b. the model's default is named under the picker — the saved row, else the picked model's default checkpoint.
{
  reset();
  const saved = api.fieldNote(withSaved(SAVED), 'model_choice', DFLASH, false);
  assert.ok(saved.includes('default Qwen3.8 27B · dense NVFP4 · uncensored &middot; saved'), saved);
  assert.ok(saved.includes('by admin'), saved);
  assert.strictEqual(api.fieldNote(OFF, 'model_choice', DENSE, false), 'default checkpoint uncensored');
  assert.strictEqual(api.fieldNote(OFF, 'model_choice', DFLASH, false), '', 'one checkpoint, nothing saved: nothing to name');
  checks += 4;
}

// 7. a PLE split is sized (no ReferenceError), and the LB's refusal is said on the card.
(async () => {
  reset();
  const c = Object.assign({}, OFF, { desired: Object.assign({}, OFF.desired, { model_choice: DFLASH, uncensored: null }) });
  api.setStatus({ servers: { pair: c }, backends: [] });
  byId('cluster-model').value = DFLASH;
  byId('cluster-seqs').value = '4';
  byId('cluster-context').value = '131072';
  byId('cluster-ple').value = '0';
  fetched = [];
  await api.askEstimate();
  assert.ok(fetched.length === 1 && fetched[0].includes('ple_replicate=false'), JSON.stringify(fetched));
  api.renderClusterEstimate(c);
  const est = byId('cluster-estimate');
  assert.strictEqual(est.hidden, false);
  assert.ok(est.innerHTML.includes('no estimate for this selection') && est.innerHTML.includes('MemTotal is not observed yet'),
    est.innerHTML);
  checks += 3;
  console.log(`saved_default.node.js: ${checks} checks passed`);
})().catch((e) => { console.error(e); process.exit(1); });
