/* THE GRID IS UPDATED IN PLACE (operator 2026-12-16: "it refreshes page or what?"): gateway.js `patchChildren` brings a
 * drawn element to its new markup keeping every node that is still the same one, so a figure that moves never replaces
 * the button beside it (a click half made, the keyboard's focus and the hover live on the element).
 *
 *   node tests/grid_patch.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const src = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.js'), 'utf8');
const a = src.indexOf('const PATCH_KEYS');
const b = src.indexOf('/** `paint` for what the reader clicks', a);
assert.ok(a > 0 && b > a, 'gateway.js holds patchChildren');
const { patchChildren } = new Function(`${src.slice(a, b)};return { patchChildren };`)();

/** The few DOM parts patchChildren uses, with the DOM's own rule that a node inserted elsewhere leaves its old parent. */
class Node {
  constructor(type, name) { this.nodeType = type; this.nodeName = name; this.childNodes = []; this.parentNode = null; this.nodeValue = null; this.at = new Map(); }
  get firstChild() { return this.childNodes[0] || null; }
  get nextSibling() { const k = this.parentNode ? this.parentNode.childNodes : []; return k[k.indexOf(this) + 1] || null; }
  get attributes() { return [...this.at].map(([name, value]) => ({ name, value })); }
  getAttribute(k) { return this.at.has(k) ? this.at.get(k) : null; }
  hasAttribute(k) { return this.at.has(k); }
  setAttribute(k, v) { this.at.set(k, String(v)); }
  removeAttribute(k) { this.at.delete(k); }
  removeChild(c) { const i = this.childNodes.indexOf(c); assert.ok(i >= 0, 'removes only its own child'); this.childNodes.splice(i, 1); c.parentNode = null; return c; }
  insertBefore(c, ref) {
    if (c.parentNode) c.parentNode.removeChild(c);
    const i = ref ? this.childNodes.indexOf(ref) : this.childNodes.length;
    assert.ok(i >= 0, 'inserts before its own child');
    this.childNodes.splice(i, 0, c); c.parentNode = this; return c;
  }
}
const h = (name, attrs, ...kids) => {
  const n = new Node(1, name.toUpperCase());
  Object.entries(attrs || {}).forEach(([k, v]) => n.setAttribute(k, v));
  kids.forEach((k) => { const c = typeof k === 'string' ? Object.assign(new Node(3, '#text'), { nodeValue: k }) : k; n.insertBefore(c, null); });
  return n;
};
const show = (n) => (n.nodeType === 3 ? n.nodeValue
  : `<${[n.nodeName, ...n.attributes.map((x) => `${x.name}=${x.value}`).sort()].join(' ')}>${n.childNodes.map(show).join('')}</>`);
let checks = 0;
const eq = (x, y, m) => { assert.deepStrictEqual(x, y, m); checks += 1; };
const btn = (act, v, text, more) => h('button', Object.assign({ 'data-bg': act, 'data-v': v }, more), text);

{ // a figure moves, a control is added before and one goes: the button that stays is the same element
  const stop = btn('stop', 'a', 'Stop', { title: 'old' });
  const el = h('div', {}, h('b', {}, '1'), btn('gone', 'a', 'x'), stop);
  const want = () => h('div', {}, h('b', {}, '2'), btn('new', 'a', 'New'), btn('stop', 'a', 'Stop now', { title: 'new' }));
  patchChildren(el, want());
  eq(show(el), show(want()), 'it reads as the new markup');
  eq(el.childNodes[2] === stop, true, 'the button kept is the same element');
}
{ // the same place, another server: never the same button
  const old = btn('stop', 'a', 'Stop');
  const el = h('div', {}, old);
  patchChildren(el, h('div', {}, btn('stop', 'b', 'Stop')));
  eq([el.childNodes.length, el.childNodes[0] === old, el.childNodes[0].getAttribute('data-v')], [1, false, 'b'],
    'a press begun on one server never lands on another');
}
{ // controls that change places, and everything going
  const el = h('div', {}, btn('x', '1', 'a'), btn('x', '2', 'b'), btn('x', '3', 'c'));
  const want = () => h('div', {}, btn('x', '3', 'c'), btn('x', '1', 'a'));
  patchChildren(el, want());
  eq(show(el), show(want()), 'a new order is drawn as asked');
  patchChildren(el, h('div', {}));
  eq(el.childNodes.length, 0, 'nothing wanted: nothing left');
}
{ // what the reader opened stays open; an attribute gone goes
  const el = h('div', {}, h('details', { open: '', class: 'a' }, 't'));
  patchChildren(el, h('div', {}, h('details', {}, 't')));
  eq(show(el.childNodes[0]), '<DETAILS open=>t</>', 'an opened fold stays open, its class is brought up to date');
}
{ // rows that change places: every one stays the same element
  const el = h('div', {}, btn('x', '1', 'a'), btn('x', '2', 'b'), btn('x', '3', 'c'));
  const [one, two, three] = el.childNodes;
  patchChildren(el, h('div', {}, btn('x', '3', 'c'), btn('x', '1', 'a'), btn('x', '2', 'b')));
  eq([el.childNodes[0] === three, el.childNodes[1] === one, el.childNodes[2] === two, el.childNodes.length], [true, true, true, 3], 'moved, not rebuilt');
}
{ // another window or another load balancer is another control: what was typed or pressed for one is never the other's
  const field = h('span', { 'data-lb': 'chat', 'data-m': 'm' }, h('input', {}));
  const at = h('button', { 'data-bg': 'startat', 'data-v': 'a', 'data-w': '32768' }, 'Start at 32,768');
  const el = h('div', {}, field, at);
  patchChildren(el, h('div', {}, h('span', { 'data-lb': 'agents', 'data-m': 'm' }, h('input', {})), h('button', { 'data-bg': 'startat', 'data-v': 'a', 'data-w': '131072' }, 'Start at 131,072')));
  eq([el.childNodes[0] === field, el.childNodes[1] === at, el.childNodes.length], [false, false, 2], 'both are new elements');
}
{ // a graph slides because it is drawn anew; one that did not change is left alone
  const svg = (d) => { const n = h('svg', { d }); n.nodeName = 'svg'; n.outerHTML = `<svg d=${d}>`; return n; };
  const old = svg('1');
  const el = h('div', {}, old);
  patchChildren(el, h('div', {}, svg('1')));
  eq(el.childNodes[0] === old, true, 'the same drawing stays');
  patchChildren(el, h('div', {}, svg('2')));
  eq([el.childNodes.length, el.childNodes[0] === old, el.childNodes[0].getAttribute('d')], [1, false, '2'], 'a new sample is a new drawing');
}
console.log(`ok — ${checks} checks`);
