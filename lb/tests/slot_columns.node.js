/* Every child of a machine slot is placed by ITS box's column and its row, never by flow order — a hidden
 * empty strip (`.rec:empty`) must not slide the next cells into the neighbouring box's column.
 *
 *   node tests/slot_columns.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const src = require('./palette_env').withPalette(fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.js'), 'utf8'));
class El {
  constructor() { this.dataset = {}; this.style = {}; this.children = []; this.classList = { toggle() {}, add() {}, remove() {} }; }
  addEventListener() {} setAttribute() {} removeAttribute() {} querySelectorAll() { return []; } querySelector() { return null; }
}
const document = { getElementById: () => new El(), createElement: () => new El(), createElementNS: () => new El(), addEventListener() {},
  querySelectorAll: () => [], querySelector: () => null, activeElement: null,
  body: { style: {}, classList: { toggle() {} } }, documentElement: { style: {}, classList: { toggle() {} } } };
const window = { addEventListener() {}, innerWidth: 1280, innerHeight: 800, matchMedia: () => ({ matches: false, addEventListener() {} }),
  localStorage: { getItem: () => null, setItem() {} } };
const api = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout', 'getComputedStyle', 'ResizeObserver',
  'localStorage', 'navigator', `${src}\n;return { slotHeadHtml, slotCellsHtml };`)(
  document, window, () => new Promise(() => {}), { search: '', href: '' }, () => 0, () => 0, () => ({}), undefined,
  window.localStorage, { userAgent: 'node' });

let checks = 0;
const ok = (v, m) => { assert.ok(v, m); checks += 1; };
/** every tag carrying a style="grid-area:r/c[/..]" -> { box, row, col, cls } */
const placed = (html) => [...html.matchAll(/<(?:article|div) class="([^"]*)"([^>]*?) style="grid-area:([^"]*)"/g)].map((m) => ({
  cls: m[1], box: (/data-box="([^"]*)"/.exec(m[2]) || [])[1], row: (/data-row="(\d+)"/.exec(m[2]) || [])[1], area: m[3].split('/') }));

// ── the pair slot: box-a + box-b, two model rows ──
{
  const group = ['box-a', 'box-b'];
  const all = placed(api.slotHeadHtml(group) + api.slotCellsHtml(group, 2).join(''));
  const col = { 'box-a': '1', 'box-b': '2' };
  const per = all.filter((p) => p.box);
  ok(per.length === 2 + 2 + 4 + 2, `every per-box child is placed: ${per.length}`);
  per.forEach((p) => ok(p.area[1] === col[p.box], `${p.cls} of ${p.box} sits in column ${col[p.box]}, not ${p.area[1]}`));
  const rowOf = (re, box) => all.find((p) => re.test(p.cls) && p.box === box).area[0];
  ok(rowOf(/card/, 'box-b') === '1' && rowOf(/rec/, 'box-b') === '2', 'card row 1, strip row 2');
  ok(all.find((p) => p.row === '0' && p.box === 'box-b').area[0] === '3', 'model row 0 -> grid row 3');
  ok(all.find((p) => p.row === '1' && p.box === 'box-a').area[0] === '4', 'model row 1 -> grid row 4');
  ok(rowOf(/bg-run-cell/, 'box-a') === '6' && rowOf(/bg-run-cell/, 'box-b') === '6', 'run cells at rows + 4');
  const span = all.find((p) => /span-engines/.test(p.cls));
  ok(span.area.join('/') === '5/1/auto/-1', `multi-box row spans the slot: ${span.area.join('/')}`);
}
// ── a one-box slot: column 1, rows 1..n ──
{
  const all = placed(api.slotHeadHtml(['box-a']) + api.slotCellsHtml(['box-a'], 1).join(''));
  ok(all.filter((p) => p.box).every((p) => p.area[1] === '1'), 'one box: column 1');
  ok(all.filter((p) => p.box).map((p) => p.area[0]).join() === '1,2,3,5', 'one box: rows 1,2,3,5');
}
console.log(`slot_columns.node.js: ${checks} checks ok`);
