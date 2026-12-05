/* THE README PICTURES' FAIL-LOUD RULES (deploy/readme-images/checks.mjs), no browser: a page snapshot with any problem —
 * another skin, a console error, a box or serving engine missing, nothing streaming, no Scale control, an empty state —
 * is refused with every problem named; and the film's concat list holds each frame until the next, refusing time that
 * runs backwards or a film of too few frames. Here (lb/tests) so CI's browser gate runs it with the panel's other files.
 * Run: docker run --rm -v "$PWD":/repo:ro -w /repo/lb node:22-slim node tests/readme_images_checks.node.js */
'use strict';
const assert = require('assert');
const path = require('path');

(async () => {
  const c = await import(path.join(__dirname, '..', '..', 'deploy', 'readme-images', 'checks.mjs'));
  const want = { boxes: ['box-a', 'box-b'], serving: 2, scale: true };
  const good = { skin: c.SKIN, errors: [], boxes: ['box-a', 'box-b'], serving: 2, inflight: 3, scale: true, empty: [] };

  assert.deepStrictEqual(c.problems(good, want), []);
  assert.doesNotThrow(() => c.assertPage('panel', good, want));

  const bad = { skin: 'paper', errors: ['TypeError: x'], boxes: ['box-a'], serving: 1, inflight: 0, scale: false,
                empty: ['not set up'] };
  const p = c.problems(bad, want);
  assert.strictEqual(p.length, 7, p.join('\n'));
  for (const w of ['skin is "paper"', 'console: TypeError', 'no card for box-b', '1 serving engine cards',
                   'nothing is streaming', 'Scale control', 'empty state: not set up']) {
    assert.ok(p.some((line) => line.includes(w)), `${w} named`);
  }
  assert.throws(() => c.assertPage('panel', bad, want), /panel: 7 problem\(s\)/);
  assert.deepStrictEqual(c.problems({ ...good, scale: false }, { ...want, scale: false }), [],
    'after the film has Scaled, no Scale control is asked for');

  const stamps = Array.from({ length: 10 }, (_, i) => 100 + i * 0.5);
  const list = c.concatList(stamps, 1.2);
  assert.ok(list.startsWith('file 00000.png\nduration 0.500\n'));
  assert.ok(list.endsWith('file 00009.png\nduration 1.200\nfile 00009.png\n'), 'the last frame named again');
  assert.strictEqual(Number(c.filmSeconds(list).toFixed(3)), 5.7);
  assert.throws(() => c.concatList(stamps.slice(0, 9)), /only 9 frames/);
  assert.throws(() => c.concatList([...stamps.slice(0, 5), 99, ...stamps.slice(5)]), /frame 5 is earlier than frame 4/);
  console.log('readme_images_checks: ok');
})().catch((e) => { console.error(e); process.exit(1); });
