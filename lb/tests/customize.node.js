/* THE CUSTOMIZE SWITCH (vllm_lb/static/customize.js) under node: the mode's state machine over a fake skin API and a
 * fake POST — enter, pick (shown at once, never saved), reset (the gateway's default, Aurora), cancel (the committed
 * look back), done (ONE revision, only when something changed), a 409 (the newest shown, the mode kept open), any other
 * refusal said in the gateway's words with the draft kept, a network failure said too — and the carousel's keys.
 * The DOM half is the Playwright audit's (it drives the real page by mouse and keyboard).
 *
 *   docker run --rm -v "$PWD":/repo:ro -w /repo/lb node:22-slim node tests/customize.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const STATIC = path.join(__dirname, '..', 'vllm_lb', 'static');
const src = fs.readFileSync(path.join(STATIC, 'customize.js'), 'utf8');
const { CZ } = new Function('document', 'window', `${src}\n;return { CZ };`)(undefined, undefined);
let checks = 0;

/** fleetSkin's shape: what was previewed, reverted and shown, in order. */
function fakeSkin(revision = 0, skin = 'aurora') {
  const log = [];
  let look = { revision, doc: { skin }, default: { skin: 'aurora' } };
  return {
    log,
    appearance: () => look,
    get: () => look.doc.skin,
    preview: (doc) => log.push(['preview', doc.skin]),
    revert: () => log.push(['revert', look.doc.skin]),
    show: (rev, doc) => { if (rev >= look.revision) look = { ...look, revision: rev, doc }; log.push(['show', rev, doc.skin]); },
  };
}
const answering = (status, body, sent) => async (url, b) => { sent.push([url, b]); return { status, body }; };

(async () => {
  // ── the carousel's keys ────────────────────────────────────────────────────────────────────────────────────────
  const keys = ['light', 'dark', 'auto', 'aurora', 'matrix'];
  assert.strictEqual(CZ.step(keys, 'auto', 'ArrowRight'), 'aurora');
  assert.strictEqual(CZ.step(keys, 'auto', 'ArrowLeft'), 'dark');
  assert.strictEqual(CZ.step(keys, 'matrix', 'ArrowRight'), 'matrix', 'clamped at the end');
  assert.strictEqual(CZ.step(keys, 'light', 'ArrowLeft'), 'light', 'clamped at the start');
  assert.strictEqual(CZ.step(keys, 'dark', 'Home'), 'light');
  assert.strictEqual(CZ.step(keys, 'dark', 'End'), 'matrix');
  assert.strictEqual(CZ.step(keys, 'dark', 'Enter'), null, 'not the carousel\'s key');
  checks += 7;
  // a saved skin no file has (the "Choose a skin" notice opens this): no card is checked, yet the radiogroup is
  // reachable — the first card takes Tab, the counter says none is picked, an arrow picks the first
  assert.strictEqual(CZ.tabbable(keys, 'auto'), 'auto');
  assert.strictEqual(CZ.tabbable(keys, 'ocean'), 'light', 'the first card is the Tab stop');
  assert.strictEqual(CZ.counter(keys, 'aurora'), '4 / 5');
  assert.strictEqual(CZ.counter(keys, 'ocean'), '– / 5');
  assert.strictEqual(CZ.step(keys, 'ocean', 'ArrowRight'), 'light');
  assert.strictEqual(CZ.step(keys, 'ocean', 'End'), 'matrix');
  checks += 6;
  assert.deepStrictEqual(CZ.changed({ skin: 'a' }, { skin: 'b' }), { skin: 'b' });
  assert.strictEqual(CZ.changed({ skin: 'a' }, { skin: 'a' }), null);
  assert.strictEqual(CZ.said(403, { error: { type: 'admin_only', message: 'POST /lb/appearance is an admin\'s' } }),
    '403 · POST /lb/appearance is an admin\'s');
  assert.strictEqual(CZ.said(500, null), '500 · no reason given');
  checks += 4;

  // ── enter, pick, done: one revision, the saved one shown ──────────────────────────────────────────────────────
  {
    const skin = fakeSkin(3, 'aurora');
    const sent = [];
    const m = new CZ.Model(skin, answering(200, { revision: 4, doc: { skin: 'matrix' } }, sent));
    assert.throws(() => m.pick('dark'), /outside the mode/);
    m.enter();
    assert.ok(m.on);
    m.pick('dark');
    m.pick('matrix');
    assert.deepStrictEqual(skin.log, [['preview', 'dark'], ['preview', 'matrix']], 'shown at once, nothing saved');
    assert.strictEqual(sent.length, 0);
    const r = await m.done();
    assert.deepStrictEqual(r, { saved: true, revision: 4 });
    assert.deepStrictEqual(sent, [['/lb/appearance', { base: 3, doc: { skin: 'matrix' } }]]);
    assert.deepStrictEqual(skin.log.at(-1), ['show', 4, 'matrix']);
    assert.ok(!m.on && m.draft === null && m.message === '');
    checks += 8;
  }

  // ── done with nothing changed: no request at all ─────────────────────────────────────────────────────────────────
  {
    const skin = fakeSkin(1, 'vibe');
    const sent = [];
    const m = new CZ.Model(skin, answering(200, {}, sent));
    m.enter();
    m.pick('light');
    m.pick('vibe');
    assert.deepStrictEqual(await m.done(), { saved: false });
    assert.strictEqual(sent.length, 0);
    assert.ok(!m.on);
    checks += 3;
  }

  // ── reset is the gateway's default, as a draft; cancel puts the committed look back ──────────────────────────────
  {
    const skin = fakeSkin(2, 'light');
    const m = new CZ.Model(skin, answering(200, {}, []));
    m.enter();
    m.reset();
    assert.deepStrictEqual(m.draft, { skin: 'aurora' });
    assert.deepStrictEqual(skin.log, [['preview', 'aurora']]);
    m.cancel();
    assert.deepStrictEqual(skin.log.at(-1), ['revert', 'light']);
    assert.ok(!m.on && m.draft === null);
    checks += 4;
  }

  // ── a 409: someone saved since; their revision is shown, the mode stays open on it ──────────────────────────────
  {
    const skin = fakeSkin(1, 'aurora');
    const m = new CZ.Model(skin, answering(409, { error: { type: 'appearance_conflict', message: 'x' }, revision: 2, doc: { skin: 'light' } }, []));
    m.enter();
    m.pick('matrix');
    assert.deepStrictEqual(await m.done(), { saved: false });
    assert.deepStrictEqual(skin.log.at(-1), ['show', 2, 'light']);
    assert.ok(m.on);
    assert.deepStrictEqual(m.draft, { skin: 'light' });
    assert.match(m.message, /revision 2 was saved since this page loaded and is shown now; pick again/);
    checks += 5;
  }

  // ── any other refusal (a member's 403): said in the gateway's words, the draft kept and still shown ───────────────
  {
    const skin = fakeSkin(0, 'aurora');
    const m = new CZ.Model(skin, answering(403, { error: { type: 'admin_only', message: 'POST /lb/appearance is an admin\'s, not a member\'s' } }, []));
    m.enter();
    m.pick('dark');
    assert.deepStrictEqual(await m.done(), { saved: false });
    assert.ok(m.on);
    assert.deepStrictEqual(m.draft, { skin: 'dark' });
    assert.strictEqual(m.message, 'not saved — 403 · POST /lb/appearance is an admin\'s, not a member\'s');
    assert.ok(!skin.log.some((e) => e[0] === 'show' || e[0] === 'revert'), 'nothing reverted behind the message');
    checks += 5;
  }

  // ── the network fails: said, the mode kept ───────────────────────────────────────────────────────────────────────
  {
    const skin = fakeSkin(0, 'aurora');
    const m = new CZ.Model(skin, async () => { throw new Error('Failed to fetch'); });
    m.enter();
    m.pick('dark');
    assert.deepStrictEqual(await m.done(), { saved: false });
    assert.ok(m.on && !m.saving);
    assert.strictEqual(m.message, 'not saved — Failed to fetch');
    checks += 3;
  }

  console.log(`ok — ${checks} customize checks`);
})().catch((e) => { console.error(e); process.exit(1); });
