/* THE CLUSTER'S START / STOP IS A 1 S HOLD (5 s was too long to wait on).
 *
 *   1. the hold the page arms on #cluster-toggle is CLUSTER_HOLD_MS, and that is 1000 ms;
 *   2. every title on the button says the same 1 s — read from CLUSTER_HOLD_MS, never a second literal;
 *   3. the pill printed on the button in the editor's markup (server_editor.js) says "hold 1 s";
 *   4. a held 1 s button says "Hold…" (no count that never moves); "too early" keeps "1 s" on one line.
 *
 *   node tests/cluster_hold.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const STATIC = path.join(__dirname, '..', 'vllm_lb', 'static');
const src = fs.readFileSync(path.join(STATIC, 'gateway.js'), 'utf8');
// The editor's markup is server_editor.js's (one definition for `/` and /legacy, operator 2026-12-05): pinned there.
const html = fs.readFileSync(path.join(STATIC, 'server_editor.js'), 'utf8');

// 1. one constant, 1000 ms, and the toggle's hold is armed with it
const m = src.match(/^const CLUSTER_HOLD_MS = (\d+);$/m);
assert.ok(m, 'gateway.js declares CLUSTER_HOLD_MS');
assert.strictEqual(Number(m[1]), 1000, 'the cluster Start / Stop is a 1 s hold');
assert.ok(/holdButton\(\$\('cluster-toggle'\), CLUSTER_HOLD_MS, toggleCluster\)/.test(src),
  'the toggle is armed with CLUSTER_HOLD_MS');

// 2. no title on the toggle names a number of seconds of its own
const titles = src.split('\n').filter((l) => /Press and hold/.test(l) && !/start\.title|swarm/i.test(l));
assert.ok(titles.length >= 6, `the toggle's titles are found (${titles.length})`);
for (const t of titles) {
  assert.ok(!/Press and hold \d/.test(t), `a title reads its seconds from CLUSTER_HOLD_MS: ${t.trim()}`);
}

// 3. the pill on the button
const pill = html.match(/id="cluster-toggle"[\s\S]*?<span class="hold-pill">([^<]*)<\/span>/);
assert.ok(pill, 'the toggle has its pill');
assert.strictEqual(pill[1], 'hold 1 s', 'the pill says the 1 s hold');

// 4. the words on a held button: no count that never moves on a 1 s hold; the unit never wraps off its number
const fn = (name) => new Function(`${src.match(new RegExp(`^function ${name}\\([^]*?^}`, 'm'))[0]}; return ${name};`)();
const holdCountdown = fn('holdCountdown');
const holdTooEarly = fn('holdTooEarly');
assert.strictEqual(holdCountdown(500, 1000), 'Hold…', 'a 1 s hold says "Hold…", not a "1" that never changes');
assert.strictEqual(holdCountdown(500, 3000), 'Hold… 3', 'a 3 s hold still counts its seconds');
assert.strictEqual(holdCountdown(2100, 3000), 'Hold… 1');
assert.strictEqual(holdTooEarly(1000), 'Let go too early — hold for 1\u00a0s', 'number and unit kept together');

console.log('cluster_hold: ok');
