/* THE PERFORMANCE PAGE NEVER PRINTS "Invalid Date" (vllm_lb/static/benchmarks.js `when`, `whenSpan`).
 *
 * A time the gateway recorded is seconds since the epoch. One that is missing or not a number — a record written by
 * an older gateway, a group with no minute — went through `new Date(NaN)` and the page said "Invalid Date → Invalid
 * Date" where a configuration's first and last minute stand. A time that cannot be read is said as that: "—" for one
 * time, "no range" for a span.
 *
 *   node tests/perf_time_range.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const STATIC = path.join(__dirname, '..', 'vllm_lb', 'static');
const src = require('./palette_env').withPalette(fs.readFileSync(path.join(STATIC, 'server-scope.js'), 'utf8') + '\n' + fs.readFileSync(path.join(STATIC, 'benchmarks.js'), 'utf8'));
const els = new Map();
const mk = () => ({ addEventListener() {}, setAttribute() {}, append() {}, prepend() {}, remove() {},
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, style: {}, hidden: false, innerHTML: '',
  textContent: '', value: '', dataset: {}, querySelectorAll: () => [], querySelector: () => null, observe() {},
  contains: () => false, parentNode: null });
const document = { getElementById: (id) => els.get(id) || els.set(id, mk()).get(id), createElementNS: mk, createElement: mk,
  addEventListener() {}, querySelectorAll: () => [], body: mk(), activeElement: null };
const window = { addEventListener() {}, innerWidth: 1280, innerHeight: 800, scrollTo() {},
  localStorage: { getItem: () => null, setItem() {} } };
const api = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'getComputedStyle', 'ResizeObserver',
  `${src}\n;return { when, whenSpan };`)(
  document, window, () => new Promise(() => {}), { search: '' }, () => 0, () => ({}), undefined);

let checks = 0;
for (const bad of [undefined, null, NaN, Infinity, -Infinity, 'yesterday', '', {}]) {
  assert.strictEqual(api.when(bad, true), '—', `one unreadable time (${String(bad)}) is a dash`);
  assert.ok(!/Invalid/.test(api.when(bad)), String(bad));
  assert.strictEqual(api.whenSpan(bad, 1800000000), 'no range', `a span with an unreadable start (${String(bad)})`);
  assert.strictEqual(api.whenSpan(1800000000, bad), 'no range', `a span with an unreadable end (${String(bad)})`);
  checks += 4;
}
// Math.min() of no minute is Infinity, Math.max() of none -Infinity: the group that has no minute at all
assert.strictEqual(api.whenSpan(Math.min(), Math.max()), 'no range');
const span = api.whenSpan(1800000000, 1800003600);
assert.ok(/ → /.test(span) && !/Invalid|no range/.test(span) && /\d\d:\d\d/.test(span), span);
assert.ok(/\d\d:\d\d/.test(api.when(1800000000)) && !/Invalid/.test(api.when(1800000000, true)));
const page = fs.readFileSync(path.join(STATIC, 'benchmarks.js'), 'utf8');
assert.ok(/whenSpan\(a\.first, a\.last\)/.test(page), 'a configuration\'s first → last minute is drawn through whenSpan');
checks += 4;
console.log(`ok - ${checks} checks: an unreadable time is "—", an unreadable span "no range", never "Invalid Date"`);
