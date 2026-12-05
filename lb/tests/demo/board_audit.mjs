/* THE FLEET BOARD'S UX AUDIT (Playwright, run by board_audit.sh inside the pinned Playwright image, in demo-lb's
 * network namespace) — the servers tile's one SVG card (vllm_lb/static/fleet_board.js), end to end, against the demo
 * started with DEMO_FLEET=fleet.board.demo.yml: an ssh pair, two one-host nodes on one box, two load balancers.
 * NO HOST IS REACHED: the demo's ssh is the stand-in and no recipe image is inventoried, so a Start is REFUSED — which
 * is the answer the board has to show verbatim.
 *
 * For each of 1440 and 390 px wide, light and dark (the Glass style), from a fresh page:
 *   card        one card ≤ 420 px, centred on a wide screen, never stretched; no horizontal page overflow; the old
 *               load-balancer cards and the tabs' "+" are gone
 *   details     a load balancer, a server, a box and the link open their details — a popover on a wide screen, a bottom
 *               sheet under 560 px — inside the viewport, the focus on ×; Esc closes with the focus back on the mark;
 *               a tap on the phone's scrim closes the sheet
 *   remove      (light) Remove is DELETE /lb/servers/<n>; the details and the bar offer Undo; Undo is POST …/keep
 *   folders     (light) a box's "Where files are kept" is editable: a box with none yet asks for both; a folder the
 *               loader refuses is the gateway's words in the bar; a good pair is POST /lb/boxes/<box>/storage and the
 *               board reads it back
 *   fleet       the boxes' section titled Fleet, the board (its own tile under the tabs) titled Cluster; a band "cluster <name>"
 *   picker      "+ Add recipe": lit and grey rows, the focus on the first lit row, ↓ moves, a grey row cannot be chosen
 *   placing     a two-box model lights the pair as one; one place → chosen, the focus on Start; "answers on" is the
 *               task's one load balancer; another task's load balancer refuses in the bar; grey boxes say why
 *   picker why  a grey row: a "not available" tag with a lock, a short label per cause kind, the gateway's whole
 *               sentence behind "why" (a tap); no grey row's label runs past one line
 *   start       ONE POST /lb/servers with placements[] and the load balancer; refused: "Not started — <label>" in
 *               one line, the choice kept, "why" opens the gateway's whole words, a box's missing folders linked to
 *               its "Where files are kept"; Cancel ends placing
 *   grey box    the board shows its cause's label; a tap opens its details with the whole reason
 *   keyboard    the tab order is the reading order; focus on a server dims what is not on its load balancer; Enter opens
 *   phone       pills ≥ 28 px tall
 *   console     no error (the expected 409 of a refused write is the browser logging the gateway's answer)
 *
 *   DEMO_FLEET=fleet.board.demo.yml lb/tests/demo/up.sh && lb/tests/demo/board_audit.sh <screenshot dir> ; lb/tests/demo/down.sh
 *
 * Prints one line per check; exits 1 on any failure.
 */
import { chromium } from '/pw/node_modules/playwright/index.mjs';
const out = process.argv[2] || '/out';
const rows = [];
const ok = (cond, what) => { rows.push([!!cond, what]); console.log(`${cond ? 'PASS' : 'FAIL'}  ${what}`); };
const browser = await chromium.launch();
async function open(width, scheme) {
  const ctx = await browser.newContext({ viewport: { width, height: 900 }, colorScheme: scheme });
  // the Auto skin follows the context's colour scheme (the light or dark base), previewed — the gateway's saved skin is
  // never changed by an audit
  await ctx.addInitScript(() => document.addEventListener('DOMContentLoaded', () => window.fleetSkin.preview({ skin: 'auto' })));
  const page = await ctx.newPage();
  const errs = [];
  // the refused Start's 409 is the browser logging the gateway's expected refusal (asserted below), not a page error
  page.on('console', (m) => { if (m.type() === 'error' && !/status of 409 \(Conflict\)/.test(m.text())) errs.push(m.text()); });
  page.on('pageerror', (e) => errs.push(String(e)));
  const writes = [];
  page.on('request', (r) => { if (r.method() !== 'GET' && r.url().includes('/lb/')) writes.push(`${r.method()} ${new URL(r.url()).pathname} ${r.postData() || ''}`); });
  await page.goto('http://127.0.0.1:8010/');
  await page.waitForSelector('#fb-net [data-kind="lb"]', { timeout: 15000 });
  await page.waitForTimeout(800);
  return { ctx, page, errs, writes };
}
const shot = async (page, name) => {
  const r = await page.evaluate(() => { const b = document.getElementById('fleet-board').getBoundingClientRect(); return { y: b.y + scrollY, h: b.height }; });
  await page.screenshot({ path: `${out}/${name}`, fullPage: true, clip: { x: 0, y: Math.max(0, r.y - 40), width: page.viewportSize().width, height: Math.min(1100, r.h + 520) } });
};
const viewShot = (page, name) => page.screenshot({ path: `${out}/${name}` });

for (const [width, scheme] of [[1440, 'light'], [1440, 'dark'], [390, 'light'], [390, 'dark']]) {
  const tag = `${width}-${scheme}`;
  const { ctx, page, errs, writes } = await open(width, scheme);
  const geo = await page.evaluate(() => { const b = document.getElementById('fleet-board').getBoundingClientRect();
    return { w: b.width, x: b.x, vw: innerWidth, sw: document.documentElement.scrollWidth }; });
  ok(geo.w <= 420 && geo.w >= Math.min(370, geo.vw - 24), `${tag}: one card ${geo.w}px (≤ 420)`);
  if (width > 600) ok(Math.abs(geo.x + geo.w / 2 - geo.vw / 2) < 40 || geo.x > 0, `${tag}: placed, not stretched`);
  ok(geo.sw <= geo.vw, `${tag}: no horizontal overflow (${geo.sw} ≤ ${geo.vw})`);
  ok(await page.locator('#lb-board').count() === 0 && await page.locator('#launcher-open').count() === 0, `${tag}: the old cards and the tabs' + are gone`);
  const fl = await page.evaluate(() => { const sec = document.getElementById('cluster-section'); const b = document.getElementById('fleet-board');
    const tabs = document.getElementById('server-tabs');
    return { inTabs: tabs.contains(b), inSection: sec.contains(b), section: sec.querySelector('summary h2').textContent,
      board: (b.querySelector('.fb-head h2') || {}).textContent || '', label: b.getAttribute('aria-label'),
      band: [...document.querySelectorAll('#fb-net text')].map((t) => t.textContent).find((t) => t.startsWith('cluster ')) || '' }; });
  ok(fl.inTabs && !fl.inSection && fl.section === 'Fleet' && fl.board === 'Cluster' && fl.label === 'Cluster',
    `${tag}: names swapped, layout kept — the boxes' section Fleet, the board (in the tabs tile) Cluster (${JSON.stringify(fl)})`);
  ok(/^cluster \S+( · linked)?$/.test(fl.band), `${tag}: a box group's band says "${fl.band}"`);
  await shot(page, `audit-${tag}-idle.png`);

  // details: a load balancer
  await page.click('#fb-net [data-kind="lb"][data-id="chat"]');
  await page.waitForTimeout(300);
  const pop = await page.evaluate(() => { const p = document.getElementById('fb-pop'); const b = p.getBoundingClientRect();
    return { hidden: p.hidden, sheet: p.classList.contains('fb-sheet'), left: b.left, right: b.right, text: p.textContent, focus: document.activeElement.className }; });
  ok(!pop.hidden && pop.text.includes('Apps call it'), `${tag}: a load balancer's details open`);
  ok(width < 560 ? pop.sheet : !pop.sheet, `${tag}: ${width < 560 ? 'bottom sheet' : 'popover'}`);
  ok(pop.left >= 0 && pop.right <= width, `${tag}: the details stay inside the viewport`);
  ok(pop.focus === 'fb-x', `${tag}: focus lands on ×`);
  await shot(page, `audit-${tag}-lb.png`);
  if (width < 560) await viewShot(page, `audit-${tag}-lb-view.png`);
  await page.keyboard.press('Escape');
  await page.waitForTimeout(200);
  ok(await page.evaluate(() => document.getElementById('fb-pop').hidden && document.activeElement.dataset.id === 'chat'), `${tag}: Esc closes; focus back on the mark`);

  // details: a server; Remove then Undo
  await page.click('#fb-net [data-kind="server"][data-id="gui"]');
  await page.waitForTimeout(300);
  const st = await page.evaluate(() => [...document.querySelectorAll('#fb-pop [data-act]')].map((b) => b.dataset.act));
  ok(st.includes('remove') && st.includes('attach'), `${tag}: a server's details: ${st.join(', ')}`);
  await shot(page, `audit-${tag}-server.png`);
  if (width < 560) await viewShot(page, `audit-${tag}-server-view.png`);
  if (scheme === 'light') {
    await page.click('#fb-pop [data-act="remove"]');
    await page.waitForTimeout(1500);
    ok(await page.locator('#fb-pop [data-act="keep"]').count() === 1, `${tag}: Remove → the details offer Undo remove`);
    await page.keyboard.press('Escape');
    await page.waitForTimeout(200);
    const undo = await page.locator('#fb-bar [data-act="keep"]').count();
    ok(undo === 1, `${tag}: Remove → the bar offers Undo`);
    ok(writes.some((w) => w.startsWith('DELETE /lb/servers/gui')), `${tag}: Remove is DELETE /lb/servers/gui`);
    await shot(page, `audit-${tag}-removing.png`);
    await page.click('#fb-bar [data-act="keep"]');
    await page.waitForTimeout(1500);
    ok(writes.some((w) => w.startsWith('POST /lb/servers/gui/keep')), `${tag}: Undo is POST …/keep`);
    ok(await page.evaluate(() => !document.querySelector('#fb-net .fb-st-removing')), `${tag}: undone — no pill removing`);
  }
  await page.keyboard.press('Escape');

  // a box, the link
  await page.click('#fb-net [data-kind="box"][data-id="box-a"] .fb-hit');
  await page.waitForTimeout(300);
  ok(await page.evaluate(() => document.getElementById('fb-pop').textContent.includes('Where files are kept')), `${tag}: a box's details`);
  // a box's folders: the one box fact the board writes (a fresh box per light run: neither has folders in the demo)
  if (scheme === 'light') {
    const box = width > 600 ? 'box-a' : 'box-b';
    await page.keyboard.press('Escape');
    await page.click(`#fb-net [data-kind="box"][data-id="${box}"] .fb-hit`);
    await page.waitForTimeout(300);
    await page.click('#fb-pop details summary');
    const inp = (v) => `#fb-pop input[data-act="storage"][data-v="${v}"]`;
    ok(await page.locator(inp('models')).isEditable() && await page.locator(inp('images')).isEditable(), `${tag}: ${box}'s folders are editable`);
    await page.fill(inp('models'), 'relative/models');
    await page.locator(inp('models')).press('Tab');
    await page.waitForTimeout(300);
    const say = () => page.evaluate(() => document.getElementById('fb-bar').textContent);
    ok(/fill in the images folder too/.test(await say()) && !writes.some((w) => w.includes('/storage')), `${tag}: a box with no folders yet asks for both, posts nothing`);
    await page.fill(inp('images'), '/srv/images');
    await page.locator(inp('images')).press('Tab');
    await page.waitForTimeout(1200);
    const refused = await page.evaluate(() => document.querySelector('#fb-bar .fb-bad')?.textContent || '');
    ok(refused.includes(`${box}.storage.models`), `${tag}: a folder the loader refuses — its words in red: "${refused.slice(0, 90)}…"`);
    await page.fill(inp('models'), '/srv/models');
    await page.locator(inp('models')).press('Tab');
    await page.waitForTimeout(1500);
    const sent = writes.filter((w) => w.startsWith(`POST /lb/boxes/${box}/storage`));
    ok(sent.length === 2 && sent[1].includes('"models":"/srv/models"') && sent[1].includes('"images":"/srv/images"'), `${tag}: saved as POST /lb/boxes/${box}/storage {models, images}`);
    const back = await page.evaluate(async (b) => { const B = await (await fetch('/lb/board')).json();
      return B.groups.flatMap((g) => g.boxes).find((x) => x.name === b).storage; }, box);
    ok(back && back.models === '/srv/models' && back.images === '/srv/images', `${tag}: the board reads the folders back from the fleet file`);
    ok(/folders saved to the fleet file/.test(await say()), `${tag}: the bar says where it was saved`);
    await page.click('#fb-pop .fb-x').catch(() => {});
    await page.click(`#fb-net [data-kind="box"][data-id="${box}"] .fb-hit`);
    await page.waitForTimeout(300);
    await page.click('#fb-pop details summary');
    await page.locator(inp('images')).focus();
    await page.locator(inp('images')).blur();
    await page.waitForTimeout(2600);
    ok(await page.evaluate(() => document.querySelector('#fb-pop details[data-fold="files"]')?.open === true
      && !document.getElementById('fb-pop').textContent.includes('No folders set')),
      `${tag}: the folders stay open through a poll's repaint, the note now the saved box's`);
    await shot(page, `audit-${tag}-folders.png`);
    await page.keyboard.press('Escape');
    await page.click(`#fb-net [data-kind="box"][data-id="box-a"] .fb-hit`);
    await page.waitForTimeout(300);
  }
  if (width < 560) { await page.click('#fb-scrim', { position: { x: 10, y: 10 } }); await page.waitForTimeout(200);
    ok(await page.evaluate(() => document.getElementById('fb-pop').hidden), `${tag}: a tap on the scrim closes the sheet`); }
  await page.click('#fb-net [data-kind="link"]');
  await page.waitForTimeout(300);
  ok(await page.evaluate(() => document.getElementById('fb-pop').textContent.includes('fast direct cable')), `${tag}: the link's details (one tap moves from box to link)`);
  await page.keyboard.press('Escape');

  // the picker, placing, Start
  await page.click('#fb-add');
  await page.waitForTimeout(300);
  const pk = await page.evaluate(() => { const p = document.getElementById('fb-picker'); const b = p.getBoundingClientRect();
    return { hidden: p.hidden, lit: p.querySelectorAll('.fb-pk-row[aria-disabled="false"]').length, grey: p.querySelectorAll('.fb-pk-row[aria-disabled="true"]').length,
      left: b.left, right: b.right, focus: document.activeElement.dataset.recipe || '' }; });
  ok(!pk.hidden && pk.lit >= 1 && pk.grey >= 1, `${tag}: picker: ${pk.lit} lit, ${pk.grey} grey`);
  ok(pk.left >= 0 && pk.right <= width, `${tag}: the picker stays inside the viewport`);
  ok(pk.focus !== '', `${tag}: focus on the first lit row`);
  await page.keyboard.press('ArrowDown');
  ok(await page.evaluate(() => document.activeElement.classList.contains('fb-pk-row')), `${tag}: ↓ moves in the picker`);
  await shot(page, `audit-${tag}-picker.png`);
  if (width < 560) await viewShot(page, `audit-${tag}-picker-view.png`);
  const greyId = await page.evaluate(() => document.querySelector('#fb-picker .fb-pk-row[aria-disabled="true"]').dataset.recipe);
  await page.click(`#fb-picker [data-recipe="${greyId}"]`, { force: true });
  ok(await page.evaluate(() => !document.getElementById('fb-picker').hidden && document.getElementById('fb-add').hidden === false), `${tag}: a grey row is not choosable`);
  const gr = await page.evaluate((id) => { const r = document.querySelector(`#fb-picker [data-recipe="${id}"]`);
    return { exp: r.getAttribute('aria-expanded'), full: r.querySelector('.fb-why-full')?.textContent || '', tag: !!r.querySelector('.fb-tag .fb-lock') }; }, greyId);
  ok(gr.tag && gr.exp === 'true' && gr.full.length > 20, `${tag}: a tap on a grey row opens the gateway's whole reason ("${gr.full.slice(0, 60)}…")`);
  const lines = await page.evaluate(() => [...document.querySelectorAll('#fb-picker .fb-pk-off')].map((r) => {
    const w = r.querySelector('.fb-why'); return { open: r.getAttribute('aria-expanded'), h: w.getBoundingClientRect().height,
      lh: parseFloat(getComputedStyle(w).lineHeight) || 16, labelled: !!r.querySelector('.fb-more') }; }));
  const shut = lines.filter((l) => l.open === 'false');
  ok(shut.length >= 1 && shut.every((l) => l.labelled && l.h <= l.lh * 1.6), `${tag}: every folded grey row says its cause in one line (${shut.length} rows)`);
  if (width < 560) await viewShot(page, `audit-${tag}-picker-why.png`);
  await page.click(`#fb-picker [data-recipe="${greyId}"]`, { force: true });
  const litId = await page.evaluate(() => document.querySelector('#fb-picker .fb-pk-row[aria-disabled="false"]').dataset.recipe);
  await page.click(`#fb-picker [data-recipe="${litId}"]`);
  await page.waitForTimeout(300);
  const pl = await page.evaluate(() => ({ lit: document.querySelectorAll('#fb-net .fb-face.fb-lit').length, ghost: document.querySelector('#fb-net .fb-ghost text')?.textContent,
    off: document.querySelectorAll('#fb-net .fb-face.fb-off').length, why: [...document.querySelectorAll('#fb-net .fb-t-why')].map((t) => t.textContent).join(' | '),
    go: document.querySelector('#fb-bar [data-act="go"]')?.disabled, sel: document.querySelector('#fb-bar select')?.value, focus: document.activeElement.dataset.act,
    sw: document.documentElement.scrollWidth }));
  ok(pl.lit === 2 && /✓|run across/.test(pl.ghost || ''), `${tag}: placing a two-box model lights the pair as one (${pl.ghost})`);
  ok(pl.go === false && pl.focus === 'go', `${tag}: one place fits → already chosen, focus on Start`);
  ok(pl.sel === 'chat', `${tag}: answers on: the one chat load balancer, preselected`);
  ok(/needs other boxes/.test(pl.why) && !/…/.test(pl.why) && pl.off >= 1, `${tag}: a grey box shows its cause's label, whole (${pl.why.slice(0, 60)})`);
  ok(pl.sw <= width, `${tag}: placing: no horizontal overflow`);
  await shot(page, `audit-${tag}-placing.png`);
  await page.click('#fb-net .fb-lbp[data-id="transcription"]');
  await page.waitForTimeout(200);
  ok(await page.evaluate(() => document.querySelector('#fb-bar .fb-bad')?.textContent.includes('takes Speech-to-text only')), `${tag}: another task's load balancer refuses, in the bar`);
  await page.click('#fb-net [data-kind="box"][data-id="apu-box"] .fb-hit');
  await page.waitForTimeout(300);
  const nh = await page.evaluate(() => document.querySelector('#fb-pop .fb-not-here')?.textContent || '');
  ok(/cannot run here — needs 2 linked/.test(nh), `${tag}: a tap on a grey box: its details say why, whole ("${nh.slice(0, 70)}")`);
  await page.keyboard.press('Escape');
  await page.waitForTimeout(200);
  await page.click('#fb-bar [data-act="go"]');
  await page.waitForTimeout(1500);
  const after = await page.evaluate(() => { const bad = document.querySelector('#fb-bar .fb-bad'); const b = bad?.getBoundingClientRect();
    return { bad: bad?.textContent || '', h: b ? b.height : 0, lh: bad ? parseFloat(getComputedStyle(bad).lineHeight) || 18 : 18,
      placing: !!document.querySelector('#fb-bar [data-act="go"]'), why: !!document.querySelector('#fb-bar [data-act="refusedWhy"]'),
      folders: document.querySelector('#fb-bar [data-act="folders"]')?.dataset.id || null }; });
  ok(writes.some((w) => w.startsWith('POST /lb/servers {"recipe"') && w.includes('"placements":[{"group":"pair"') && w.includes('"load_balancer":"chat"')),
    `${tag}: Start is ONE POST /lb/servers with placements and the load balancer`);
  ok(/^Not started — /.test(after.bad) && after.why && after.h <= after.lh * 2.2, `${tag}: refused — one short line with "why": "${after.bad}" (${Math.round(after.h)} px)`);
  ok(after.placing, `${tag}: the choice is kept after a refusal (still placing, Start offered again)`);
  await shot(page, `audit-${tag}-refused.png`);
  if (width < 560) await viewShot(page, `audit-${tag}-refused-view.png`);
  await page.click('#fb-bar [data-act="refusedWhy"]');
  await page.waitForTimeout(200);
  const full = await page.evaluate(() => document.querySelector('#fb-bar .fb-full')?.textContent || '');
  ok(full.startsWith('nothing started: placement 1 (pair)'), `${tag}: why — the gateway's whole words ("${full.slice(0, 60)}…")`);
  if (after.folders) {
    await page.click('#fb-bar [data-act="folders"]');
    await page.waitForTimeout(400);
    ok(await page.evaluate((b) => { const p = document.getElementById('fb-pop'); return !p.hidden && p.textContent.includes(b)
      && p.querySelector('details[data-fold="files"]')?.open === true; }, after.folders),
      `${tag}: a box with no folders — the link opens ${after.folders}'s "Where files are kept"`);
    await page.keyboard.press('Escape');
    await page.waitForTimeout(200);
  }
  await page.click('#fb-bar [data-act="cancel"]');
  await page.waitForTimeout(200);

  // keyboard: tab order is reading order; Enter opens
  await page.evaluate(() => document.getElementById('fb-add').focus());
  const order = [];
  for (let i = 0; i < 9; i++) { await page.keyboard.press('Tab'); order.push(await page.evaluate(() => { const a = document.activeElement; return a.dataset && a.dataset.kind ? `${a.dataset.kind}:${a.dataset.id}` : a.id || a.tagName; })); }
  ok(order.slice(0, 8).join(' ') === 'lb:chat lb:transcription box:apu-box server:gui server:stt box:box-a server:pair link:pair', `${tag}: tab order = reading order (${order.join(' ')})`);
  await page.evaluate(() => document.querySelector('#fb-net [data-kind="server"][data-id="stt"]').focus());
  const dim = await page.evaluate(() => document.querySelectorAll('#fb-net .fb-dim').length);
  ok(dim > 0, `${tag}: focus on a server dims what is not on its load balancer (${dim})`);
  await page.keyboard.press('Enter');
  await page.waitForTimeout(200);
  ok(await page.evaluate(() => !document.getElementById('fb-pop').hidden), `${tag}: Enter opens the details`);
  await page.keyboard.press('Escape');
  if (width < 560) {
    const t = await page.evaluate(() => [...document.querySelectorAll('#fb-net .fb-sv .fb-pl')].map((r) => r.getBoundingClientRect().height));
    ok(t.every((h) => h >= 28), `${tag}: pills are ≥ 28 px tall (${Math.min(...t)})`);
  }
  ok(errs.length === 0, `${tag}: no console errors${errs.length ? ': ' + errs.join(' | ') : ''}`);
  await ctx.close();
}
await browser.close();
const bad = rows.filter((r) => !r[0]).length;
console.log(`${rows.length - bad}/${rows.length} pass`);
process.exit(bad ? 1 : 0);
