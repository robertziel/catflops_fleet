/* THE RECIPE RUNNER ON A REAL GATEWAY (Playwright, run by runner_live.sh in the pinned Playwright image on the gateway's
 * host network). The demo audit (tests/demo/runner_audit.mjs) proves the page against a stand-in whose Start is always
 * refused; this one proves the whole way down on real boxes: a recipe run from the runner starts a server that answers,
 * "+" adds a second one on the other box behind the same load balancer, both take a burst, both stop, both leave.
 *
 * Every input is the operator's, all required (runner_live.sh refuses a missing one by name — nothing is guessed):
 *   RUNNER_URL     the gateway, as this host reaches it
 *   RUNNER_LB      the load balancer the servers answer on (its tab)
 *   RUNNER_RECIPE  a recipe id with a one-box target that fits on both boxes
 *   RUNNER_BOX_1   the box "+ Run recipe" starts on
 *   RUNNER_BOX_2   the box "+" adds
 *   RUNNER_MODEL   the model name a client sends for that recipe (the name /v1/models lists)
 * and one the operator MAY set:
 *   RUNNER_BOX_2_HOLD  why BOX_2 is not to be used (e.g. "operator 2026-12-04: keep the second box image-free; one-box
 *                      recipes only"): A6 and A7 are then printed NOT RUN with this reason — never run, never counted as
 *                      passes — and A0 only reports BOX_2's state. "+" on a second box stays proven on the demo
 *                      (tests/demo/runner_audit.mjs clicks an enabled "+" and checks its one POST)
 *   RUNNER_ALLOW_DOWNLOAD=yes  the operator lets a checkpoint `download` step run (a hand-staged folder missing on its
 *                      box, fetched from its pinned source); without it A0 refuses one, as it always refuses a `build`
 *
 *   A0  preflight: both boxes are open placements of the recipe with no build or download step, nothing in flight on
 *       them and no multi-box server on them running — otherwise EXIT 2 printing the board's reason (not a skip, not a pass)
 *   A1  the RUNNER_LB tab is selected and lists as many rows as the board attaches to it
 *   A2  the search narrows to the recipe; BOX_1 is tickable; a blocked option says why
 *   A3  Start sends exactly ONE POST /lb/servers and gets 201
 *   A4  the new row goes through a non-serving phase to "serving"
 *   A5  a chat completion naming RUNNER_MODEL returns 200 with content
 *   A6  "+" on that row offers BOX_2 only; "Add 1 server" gets 201; the second row reaches "serving"
 *   A7  16 concurrent completions are all 200 and each of the two servers was used
 *   A8  Stop on each row: the board reads both off with busy null; each row offers Start
 *   A9  a completion naming RUNNER_MODEL now gets the gateway's refusal, not a 200
 *   A10 (finally) every server this run created is stopped and deleted, and the server list equals the one found
 *
 * One line per step on stdout ("STEP …", and a progress line every minute while a server loads) — the supervisor reads
 * that, so a silent log means stuck. Screenshots at A2, A4, A6, A8, 390 and 1440 px wide, into the dir argv[2].
 * Exits 0 all pass, 1 any failure, 2 the preflight refused.
 */
import { chromium } from '/pw/node_modules/playwright/index.mjs';

const env = (k) => { const v = process.env[k]; if (!v) { console.log(`A0 FAIL  ${k} is not set`); process.exit(2); } return v; };
const URL0 = env('RUNNER_URL').replace(/\/$/, '');
const LB = env('RUNNER_LB');
const RECIPE = env('RUNNER_RECIPE');
const BOX1 = env('RUNNER_BOX_1');
const BOX2 = env('RUNNER_BOX_2');
const MODEL = env('RUNNER_MODEL');
const HOLD = process.env.RUNNER_BOX_2_HOLD || '';
const ALLOW_DOWNLOAD = process.env.RUNNER_ALLOW_DOWNLOAD === 'yes';
const out = process.argv[2] || '/out';
// How long a real box may take to load the recipe's weights and warm up, and how long a deleted server may take to
// leave the board (its undo window): test bounds, not deployment facts.
const SERVE_MS = (ALLOW_DOWNLOAD ? 120 : 30) * 60e3;   // a fetch of ~20 GB over a shared link before the load
const GONE_MS = 10 * 60e3;
const BAD_PHASES = ['failed', 'error', 'crashed'];

const t0 = Date.now();
const say = (s) => console.log(`[${((Date.now() - t0) / 1000).toFixed(0).padStart(5)}s] ${s}`);
const rows = [];
const ok = (cond, what) => { rows.push([!!cond, what]); say(`${cond ? 'PASS' : 'FAIL'}  ${what}`); return !!cond; };
const step = (s) => say(`STEP ${s}`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function api(method, path, body) {
  const r = await fetch(URL0 + path, { method, headers: { 'content-type': 'application/json' },
    body: body == null ? undefined : JSON.stringify(body) });
  const text = await r.text();
  let json = null;
  try { json = JSON.parse(text); } catch { /* not JSON: kept as text */ }
  return { status: r.status, json, text };
}
const board = async () => (await api('GET', '/lb/board')).json;
const status = async () => (await api('GET', '/lb/status')).json;
const server = (B, name) => B.servers.find((s) => s.name === name);
const complete = (max_tokens) => api('POST', '/v1/chat/completions', { model: MODEL, max_tokens,
  messages: [{ role: 'user', content: 'Answer with one word: what colour is the sky on a clear day?' }] });
const content = (r) => ((((r.json || {}).choices || [])[0] || {}).message || {}).content || '';

// ── A0 preflight ─────────────────────────────────────────────────────────────────────────────────────────────────
step('A0 preflight');
const B0 = await board();
const S0 = await status();
const refuse = (why) => { console.log(`A0 FAIL  ${why}`); process.exit(2); };
const recipe = B0.recipes.find((r) => r.id === RECIPE);
if (!recipe) refuse(`the board has no recipe ${RECIPE}`);
if (!recipe.lit) refuse(`${RECIPE} is not available: ${recipe.reason}`);
for (const box of [BOX1, BOX2]) {
  const p = recipe.placements.find((x) => x.boxes.length === 1 && x.boxes[0] === box);
  if (box === BOX2 && HOLD) {
    say(`A0 note  ${BOX2} held (${HOLD}): ${p ? `open${p.shares ? `, shares ${p.shares.server}` : ''}, steps ${(p.provision || []).map((x) => x.phase).join(', ') || 'none'}` : (recipe.blocked.find((b) => b.boxes.includes(box)) || {}).reason || 'not listed'} — not used`);
    continue;
  }
  if (!p) refuse(`${RECIPE} has no open one-box placement on ${box}: ${(recipe.blocked.find((b) => b.boxes.includes(box)) || {}).reason || 'not listed'}`);
  const bad = (p.provision || []).filter((s) => s.phase === 'build' || (s.phase === 'download' && !ALLOW_DOWNLOAD) || s.refused);
  if (bad.length) refuse(`${box}'s first step would ${bad.map((s) => `${s.phase} ${s.image || s.item}: ${s.why}`).join('; ')}`);
}
const used = HOLD ? [BOX1] : [BOX1, BOX2];
const busy = (S0.backends || []).filter((b) => used.includes(b.box) && (b.inflight || b.running || b.waiting));
if (busy.length) refuse(`work in flight on ${busy.map((b) => `${b.server}@${b.box} (${b.inflight} in flight)`).join(', ')}`);
const spanning = B0.servers.filter((s) => (s.boxes || []).length > 1 && s.boxes.some((b) => used.includes(b))
  && (s.phase || {}).name !== 'off');
if (spanning.length) refuse(`${spanning.map((s) => `${s.name} is ${s.phase.name}`).join(', ')} on ${BOX1}/${BOX2}`);
const before = B0.servers.map((s) => s.name).sort();
say(`A0 PASS  ${RECIPE} open on ${used.join(' and ')}, no build/download, nothing in flight; servers: ${before.join(', ')}`);

const created = [];
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 1100 } });
// Never reach a tracker (operator rule): the gateway page loads none, and this keeps it so.
await page.route(/(googletagmanager|google-analytics|analytics\.google|doubleclick)\./, (r) => r.abort());
const errs = [];
page.on('pageerror', (e) => errs.push(String(e)));
const posts = [];
page.on('request', (r) => { if (r.method() === 'POST' && new URL(r.url()).pathname === '/lb/servers') posts.push(r.postData()); });

const shot = async (name) => {
  for (const width of [390, 1440]) {
    await page.setViewportSize({ width, height: 1100 });
    await page.waitForTimeout(300);
    await page.evaluate(() => { const e = document.getElementById('recipe-runner'); scrollTo(0, e.getBoundingClientRect().top + scrollY - 60); });
    await page.waitForTimeout(150);
    await page.screenshot({ path: `${out}/live-${name}-${width}.png` });
  }
  await page.setViewportSize({ width: 1440, height: 1100 });
};
const rowState = (name) => page.evaluate((n) => document.querySelector(`#rr-top .rr-row[data-server="${CSS.escape(n)}"] .rr-state`)?.textContent || '', name);
const tickable = () => page.evaluate(() => [...document.querySelectorAll('#rr-options input[data-act="pick"]')]
  .map((i) => ({ v: i.dataset.v, off: i.disabled, say: i.closest('.rr-opt').querySelector('.rr-osay')?.textContent || '' })));
const keyOn = (box) => page.evaluate(([id, b]) => {
  const r = fbState.B.recipes.find((x) => x.id === id);
  const p = r && r.placements.find((x) => x.boxes.length === 1 && x.boxes[0] === b);
  return p ? fbKey(p) : null;
}, [RECIPE, box]);

/** Wait for `name` to serve: the board's phase and the row's words; a phase seen before it is the loading. */
async function serves(name) {
  const seen = new Set();
  let last = 0;
  const end = Date.now() + SERVE_MS;
  while (Date.now() < end) {
    const s = server(await board(), name);
    const ph = (s && s.phase) || {};
    const text = await rowState(name);
    if (text.startsWith('serving')) return { seen: [...seen], text };
    if (BAD_PHASES.includes(ph.name)) return { seen: [...seen, ph.name], text, bad: `${ph.name}: ${ph.reason}` };
    seen.add(ph.name);
    if (Date.now() - last > 60e3) { last = Date.now(); say(`STEP … ${name}: ${ph.name}${ph.percent != null ? ` ${ph.percent}%` : ''} · row "${text}"`); }
    await sleep(3000);
  }
  return { seen: [...seen], text: await rowState(name), bad: `not serving after ${SERVE_MS / 60e3} min` };
}

let exit = 0;
try {
  await page.goto(`${URL0}/`);
  await page.waitForSelector('#rr-top .rr-tab', { timeout: 30000 });

  step('A1 tab');
  await page.click(`#rr-top .rr-tab[data-v="${LB}"]`);
  await page.waitForTimeout(300);
  const tabRows = await page.locator('#rr-top .rr-row').count();
  const want = B0.servers.filter((s) => s.load_balancer === LB).length;
  ok(await page.locator(`#rr-top .rr-tab[data-v="${LB}"][aria-selected="true"]`).count() === 1 && tabRows === want,
    `A1 ${LB} tab selected, ${tabRows} rows = the board's ${want}`);

  step('A2 search');
  await page.click('#rr-top [data-act="run"]');
  await page.waitForTimeout(300);
  const all = await page.locator('#rr-recipes [data-act="recipe"]').count();
  await page.fill('#rr-q', recipe.name);
  await page.waitForTimeout(300);
  const narrowed = await page.locator('#rr-recipes [data-act="recipe"]').count();
  const there = await page.locator(`#rr-recipes [data-act="recipe"][data-v="${RECIPE}"]`).count();
  ok(there === 1 && narrowed <= all && narrowed >= 1, `A2 the search narrows to ${RECIPE} (${all} → ${narrowed})`);
  await page.click(`#rr-recipes [data-act="recipe"][data-v="${RECIPE}"]`);
  await page.waitForTimeout(300);
  const k1 = await keyOn(BOX1);
  const opts = await tickable();
  const o1 = opts.find((o) => o.v === k1);
  ok(o1 && !o1.off, `A2 ${BOX1} is tickable ("${o1 ? o1.say : 'not listed'}")`);
  const blocked = opts.filter((o) => o.off);
  ok(blocked.length && blocked.every((o) => /can't run: /.test(o.say)), `A2 a blocked option says why ("${(blocked[0] || {}).say || 'none blocked'}")`);
  await shot('A2');

  step('A3 start');
  await page.click(`#rr-options input[data-v="${k1}"]`);
  const sharesOn = /shares the box with .+ \(broker\) · not reserved/.test((o1 || {}).say || '');
  const goLabel = (await page.locator('#rr-start [data-act="go"]').textContent()).trim();
  posts.length = 0;
  const [res] = await Promise.all([
    page.waitForResponse((r) => r.request().method() === 'POST' && new URL(r.url()).pathname === '/lb/servers', { timeout: 120000 }),
    page.click('#rr-start [data-act="go"]'),
  ]);
  const body = await res.json().catch(() => ({}));
  (body.servers || []).forEach((x) => created.push(x.server));
  await page.waitForTimeout(1000);
  const sentBody = posts.length === 1 ? JSON.parse(posts[0]) : null;
  const sentShare = !!(sentBody && sentBody.placements[0].share === true);
  ok(posts.length === 1 && res.status() === 201 && sentShare === sharesOn,
    `A3 "${goLabel}": one POST ${posts[0] || ''} → ${res.status()} ${JSON.stringify(body).slice(0, 160)}`);
  const s1 = created[0];
  if (!s1) throw new Error('A3: no server was started — nothing further can be tested');

  step(`A4 ${s1} loads`);
  const w1 = await serves(s1);
  ok(!w1.bad && w1.seen.some((p) => p !== 'running'), `A4 ${s1}: ${w1.seen.join(' → ')} → "${w1.text}"${w1.bad ? ` — ${w1.bad}` : ''}`);
  await shot('A4');
  if (w1.bad) throw new Error(`A4: ${s1} ${w1.bad}`);

  step('A5 completion');
  const t5 = Date.now();
  const c1 = await complete(1024);
  const secs = (Date.now() - t5) / 1000;
  const toks = ((c1.json || {}).usage || {}).completion_tokens;
  ok(c1.status === 200 && content(c1).trim().length > 0,
    `A5 ${MODEL} → ${c1.status} "${(content(c1) || c1.text).trim().slice(0, 80)}" · ${toks == null ? 'no usage reported' : `${toks} tokens in ${secs.toFixed(1)} s = ${(toks / secs).toFixed(1)} tok/s (end to end)`}`);

  if (!HOLD) {
  step(`A6 + on ${s1}`);
  await page.click(`#rr-top .rr-row[data-server="${s1}"] [data-act="plus"]`);
  await page.waitForTimeout(400);
  const k2 = await keyOn(BOX2);
  const more = await tickable();
  const open = more.filter((o) => !o.off).map((o) => o.v);
  ok(open.length === 1 && open[0] === k2, `A6 "+" offers ${BOX2} only (${open.join(', ') || 'none'})`);
  await page.click(`#rr-options input[data-v="${k2}"]`);
  const label = (await page.locator('#rr-start [data-act="go"]').textContent()).trim();
  posts.length = 0;
  const [res2] = await Promise.all([
    page.waitForResponse((r) => r.request().method() === 'POST' && new URL(r.url()).pathname === '/lb/servers', { timeout: 120000 }),
    page.click('#rr-start [data-act="go"]'),
  ]);
  const body2 = await res2.json().catch(() => ({}));
  (body2.servers || []).forEach((x) => created.push(x.server));
  ok(label.startsWith('Add 1 server') && posts.length === 1 && res2.status() === 201, `A6 "${label}" → ${res2.status()} ${JSON.stringify(body2).slice(0, 160)}`);
  const s2 = created[1];
  if (!s2) throw new Error('A6: no second server was started');
  const w2 = await serves(s2);
  const lb2 = (server(await board(), s2) || {}).load_balancer;
  ok(!w2.bad && lb2 === LB, `A6 ${s2} on ${lb2}: ${w2.seen.join(' → ')} → "${w2.text}"${w2.bad ? ` — ${w2.bad}` : ''}`);
  await shot('A6');
  if (w2.bad) throw new Error(`A6: ${s2} ${w2.bad}`);

  step('A7 burst of 16');
  const since = Date.now() / 1000;
  const burst = await Promise.all(Array.from({ length: 16 }, () => complete(64)));
  await sleep(2000);
  const used = Object.fromEntries((await status()).backends.filter((b) => [s1, s2].includes(b.server)).map((b) => [b.server, b.last_used_at]));
  ok(burst.every((r) => r.status === 200), `A7 16 completions: ${burst.map((r) => r.status).join(' ')}`);
  ok([s1, s2].every((n) => used[n] && used[n] >= since), `A7 both servers used (${[s1, s2].map((n) => `${n} ${used[n] ? (used[n] - since).toFixed(1) + ' s' : 'never'}`).join(', ')})`);

  }
  const mine = created.slice();
  step(`A8 stop ${mine.join(', ')}`);
  for (const n of mine) {
    await page.click(`#rr-top .rr-row[data-server="${n}"] [data-act="stop"]`);
    await page.waitForTimeout(1500);
  }
  let off = [];
  for (const end = Date.now() + 5 * 60e3; Date.now() < end;) {
    const B = await board();
    off = mine.map((n) => server(B, n)).map((s) => ({ n: s.name, ph: s.phase.name, busy: s.busy }));
    if (off.every((x) => x.ph === 'off' && x.busy == null)) break;
    await sleep(3000);
  }
  await page.waitForTimeout(2500);
  const starts = await Promise.all(mine.map((n) => page.locator(`#rr-top .rr-row[data-server="${n}"] [data-act="start"]`).count()));
  ok(off.every((x) => x.ph === 'off' && x.busy == null) && starts.every((c) => c === 1),
    `A8 ${off.map((x) => `${x.n} ${x.ph} busy ${x.busy}`).join(', ')}; Start offered: ${starts.join(', ')}`);
  await shot('A8');

  step('A9 refused');
  const c9 = await complete(16);
  ok(c9.status !== 200, `A9 ${MODEL} after Stop → ${c9.status} ${c9.text.slice(0, 140)}`);
} catch (e) {
  ok(false, `aborted: ${e.message}`);
} finally {
  if (HOLD) {   // said whatever happened before: held steps are never silently absent from the report
    say(`NOT RUN  A6 "+" on ${BOX2} — ${HOLD}`);
    say(`NOT RUN  A7 burst across two servers — ${HOLD}`);
  }
  step('A10 cleanup');
  for (const n of created) {
    const s = server(await board(), n);
    if (!s) continue;
    if (s.phase.name !== 'off') say(`stop ${n}: ${(await api('POST', `/lb/servers/${encodeURIComponent(n)}`, { enabled: false })).status}`);
    say(`delete ${n}: ${(await api('DELETE', `/lb/servers/${encodeURIComponent(n)}`)).status}`);
  }
  let left = [];
  for (const end = Date.now() + GONE_MS; Date.now() < end;) {
    const names = (await board()).servers.map((s) => s.name);
    left = created.filter((n) => names.includes(n));
    if (!left.length) break;
    await sleep(5000);
  }
  const after = (await board()).servers.map((s) => s.name).sort();
  ok(!left.length && JSON.stringify(after) === JSON.stringify(before),
    `A10 ${created.join(', ') || 'nothing'} deleted; servers ${JSON.stringify(after) === JSON.stringify(before) ? 'as found' : `now ${after.join(', ')} (were ${before.join(', ')})`}`);
  ok(errs.length === 0, `no page errors${errs.length ? ': ' + errs.join(' | ') : ''}`);
  await browser.close();
  const bad = rows.filter((r) => !r[0]).length;
  say(`${rows.length - bad}/${rows.length} pass`);
  exit = bad ? 1 : 0;
}
process.exit(exit);
