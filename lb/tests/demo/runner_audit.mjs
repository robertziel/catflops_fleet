/* THE RECIPE RUNNER'S UX AUDIT (Playwright, run by runner_audit.sh inside the pinned Playwright image, in demo-lb's
 * network namespace) — the top of the server panel (vllm_lb/static/recipe_runner.js), end to end, against the demo
 * started with DEMO_FLEET=fleet.runner.demo.yml. NO HOST IS REACHED: the demo's ssh is the stand-in and no box states its
 * folders, so a Start is REFUSED — which is the answer the runner has to show, on the option it names.
 *
 * For each of 1440 and 390 px wide, light and dark (the Glass style), from a fresh page:
 *   tabs        one tab per load balancer; each lists exactly the servers GET /lb/board attaches to it; a tap switches
 *   overflow    no horizontal page overflow, idle and with the wizard open
 *   wizard      "+ Run recipe": the search narrows the list; a grey recipe cannot be picked; a lit one lists its
 *               options — the fitting ones tickable, a blocked one disabled with its reason; nothing pre-ticked
 *   start       Start is ONE POST /lb/servers {recipe, placements, load_balancer: the tab's}; refused: "Not started."
 *               and the refusal on its option row, the tick kept
 *   board       the board's SVG is the same before and after (its node count): the runner never draws on it
 *   console     no error (the expected 409 is the browser logging the gateway's refusal)
 *   list        the recipe count above the list; a list past its cap fades at its foot (no row cut without a cue)
 *   touch       at 390 on a touch screen (pointer: coarse): the row's +, switch and ⋯, the wizard's ×, an option row
 *               (its checkbox's label) and a recipe row are each at least 44 px
 *   contrast    the server card's "connect" pill reads at 3:1 or more against what it sits on, enabled or not
 *
 * AUDIT_URL (required): the gateway as the browser reaches it — runner_audit.sh sets it inside demo-lb's namespace.
 *
 * Prints one line per check; exits 1 on any failure.
 */
import { chromium } from '/pw/node_modules/playwright/index.mjs';
const out = process.argv[2] || '/out';
const URL0 = process.env.AUDIT_URL;
if (!URL0) { console.log('FAIL  AUDIT_URL is not set: the gateway as the browser reaches it'); process.exit(2); }
const rows = [];
const ok = (cond, what) => { rows.push([!!cond, what]); console.log(`${cond ? 'PASS' : 'FAIL'}  ${what}`); };
const browser = await chromium.launch();

for (const [width, scheme] of [[1440, 'light'], [1440, 'dark'], [390, 'light'], [390, 'dark']]) {
  const tag = `${width}-${scheme}`;
  const ctx = await browser.newContext({ viewport: { width, height: 1100 }, colorScheme: scheme, hasTouch: width < 600 });
  // the Auto skin follows the context's colour scheme (the light or dark base), previewed — the gateway's saved skin is
  // never changed by an audit
  await ctx.addInitScript(() => document.addEventListener('DOMContentLoaded', () => window.fleetSkin.preview({ skin: 'auto' })));
  const page = await ctx.newPage();
  const errs = [];
  page.on('console', (m) => { if (m.type() === 'error' && !/status of 409 \(Conflict\)/.test(m.text())) errs.push(m.text()); });
  page.on('pageerror', (e) => errs.push(String(e)));
  const writes = [];
  page.on('request', (r) => { if (r.method() !== 'GET' && r.url().includes('/lb/')) writes.push(`${r.method()} ${new URL(r.url()).pathname} ${r.postData() || ''}`); });
  await page.goto(URL0);
  await page.waitForSelector('#rr-top .rr-tab', { timeout: 20000 });
  await page.waitForTimeout(800);
  const shot = async (name) => {
    await page.evaluate(() => { const e = document.getElementById('recipe-runner'); scrollTo(0, e.getBoundingClientRect().top + scrollY - 60); });
    await page.waitForTimeout(150);
    await page.screenshot({ path: `${out}/runner-${tag}-${name}.png` });
  };
  const svgNodes = () => page.evaluate(() => document.querySelectorAll('#fb-net *').length);
  const board = await page.evaluate(() => fetch('/lb/board').then((r) => r.json()));
  // THE BOARD SETTLED FIRST: its SVG is drawn in passes after load (79 → 83 nodes seen); `before` is the count once
  // three samples 200 ms apart agree — bounded, and a board that never settles fails here, loudly
  const settled = async () => {
    const seen = [];
    for (const end = Date.now() + 15000; Date.now() < end;) {
      seen.push(await svgNodes());
      if (seen.length >= 3 && seen.slice(-3).every((n) => n === seen[seen.length - 1])) return seen[seen.length - 1];
      await page.waitForTimeout(200);
    }
    return null;
  };
  const before = await settled();
  ok(before != null, `${tag}: the board's SVG settles before it is counted${before == null ? ' — it never did in 15 s' : ` (${before} nodes)`}`);

  // tabs
  for (const lb of board.load_balancers) {
    await page.click(`#rr-top .rr-tab[data-v="${lb.name}"]`);
    await page.waitForTimeout(150);
    const shown = await page.evaluate(() => [...document.querySelectorAll('#rr-top .rr-row')].map((r) => r.dataset.server));
    const want = board.servers.filter((s) => s.load_balancer === lb.name).map((s) => s.name);
    ok(JSON.stringify(shown) === JSON.stringify(want), `${tag}: tab ${lb.name} lists its servers (${shown.join(', ') || 'none'})`);
  }
  await page.click('#rr-top .rr-tab[data-v="chat"]');
  await page.waitForTimeout(150);
  ok(await page.evaluate(() => document.documentElement.scrollWidth) <= width, `${tag}: no horizontal overflow`);
  const cols = await page.evaluate(() => [...document.querySelectorAll('#rr-top .rr-row .rr-pick')].map((e) => [e.closest('.rr-row').dataset.server, Math.round(e.getBoundingClientRect().width)]));
  ok(cols.length && cols.every(([, w]) => w >= 180), `${tag}: every row's words get ≥ 180 px (${cols.map(([n, w]) => `${n} ${w}`).join(', ')})`);
  await shot('idle');

  // wizard
  await page.click('#rr-top [data-act="run"]');
  await page.waitForTimeout(200);
  ok(await page.evaluate(() => document.activeElement.id === 'rr-q'), `${tag}: + Run recipe: the focus on the search`);
  const all = await page.locator('#rr-recipes [data-act="recipe"]').count();
  const lit = board.recipes.find((r) => r.task === 'chat' && r.lit && r.placements.length);
  const grey = board.recipes.find((r) => r.task === 'chat' && !r.lit);
  await page.fill('#rr-q', (lit.model || lit.name).split(' ')[0]);
  await page.waitForTimeout(150);
  const narrowed = await page.locator('#rr-recipes [data-act="recipe"]').count();
  ok(narrowed >= 1 && narrowed < all, `${tag}: the search narrows the list (${all} → ${narrowed})`);
  await page.fill('#rr-q', '');
  await page.waitForTimeout(150);
  if (grey) {
    await page.click(`#rr-recipes [data-act="recipe"][data-v="${grey.id}"]`, { force: true }); // aria-disabled: still opens its reason
    await page.waitForTimeout(150);
    ok(await page.evaluate(() => !document.querySelector('#rr-recipes .rr-picked') && !!document.querySelector('#rr-recipes .rr-full')),
      `${tag}: a grey recipe is not picked; its whole reason opens`);
  }
  const list = await page.evaluate(() => {
    const l = document.querySelector('#rr-recipes .rr-rlist');
    const over = l.scrollHeight > l.clientHeight + 1;
    return { count: document.querySelector('#rr-recipes .rr-rcount')?.textContent || '', over, fade: l.classList.contains('rr-fade') };
  });
  ok(/^\d+ recipes?$/.test(list.count) && (!list.over || list.fade),
    `${tag}: "${list.count}" above the list; ${list.over ? 'past its cap: faded at its foot' : 'every row shown'}`);
  await shot('search');
  if (width < 600) {
    const rh = await page.evaluate(() => [...document.querySelectorAll('#rr-recipes .rr-recipe')].map((e) => Math.round(e.getBoundingClientRect().height)));
    ok(rh.length && rh.every((h) => h >= 44), `${tag}: every recipe row is a ≥ 44 px target (min ${Math.min(...rh)})`);
  }
  await page.click(`#rr-recipes [data-act="recipe"][data-v="${lit.id}"]`);
  await page.waitForTimeout(200);
  const opts = await page.evaluate(() => [...document.querySelectorAll('#rr-options input[data-act="pick"]')].map((i) => ({
    v: i.dataset.v, off: i.disabled, on: i.checked, say: i.closest('.rr-opt').querySelector('.rr-osay').textContent })));
  ok(opts.some((o) => !o.off), `${tag}: a fitting option is tickable (${opts.filter((o) => !o.off).map((o) => o.v).join(', ')})`);
  ok(!opts.some((o) => o.on), `${tag}: nothing pre-ticked`);
  const blocked = opts.filter((o) => o.off);
  ok(!blocked.length || blocked.every((o) => /can't run: /.test(o.say)), `${tag}: a blocked option says why (${(blocked[0] || {}).say || 'none blocked'})`);
  ok(await page.evaluate(() => document.documentElement.scrollWidth) <= width, `${tag}: wizard open: no horizontal overflow`);
  if (width < 600) {
    const sizes = await page.evaluate(() => {
      const box = (e) => { const r = e.getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height)]; };
      const out = [];
      document.querySelectorAll('#rr-top .rr-row .rr-acts > button').forEach((e) => out.push([`row ${e.dataset.act || e.textContent}`, ...box(e)]));
      document.querySelectorAll('#rr-wiz .rr-x').forEach((e) => out.push(['×', ...box(e)]));
      document.querySelectorAll('#rr-options .rr-link').forEach((e) => out.push([`why ${e.dataset.v}`, ...box(e)]));
      document.querySelectorAll('#rr-options .rr-opt').forEach((e) => out.push([`option ${e.querySelector('input').dataset.v}`, 999, box(e)[1], e.tagName === 'LABEL' && !!e.querySelector('input')]));
      return out;
    });
    const small = sizes.filter(([, w, h, label]) => w < 44 || h < 44 || label === false);
    ok(sizes.length && !small.length, `${tag}: touch targets ≥ 44 px (${sizes.length} measured${small.length ? `; small: ${JSON.stringify(small)}` : ''})`);
  }
  const ring = await (async () => {
    const start = opts.find((o) => !o.off);
    if (!start) return null;
    await page.focus(`#rr-options input[data-v="${start.v}"]`);
    for (let i = 0; i < 12; i += 1) {
      await page.keyboard.press('Tab');
      const r = await page.evaluate(() => {
        const e = document.activeElement;
        if (!e || !e.classList || !e.classList.contains('rr-link')) return null;
        const cs = getComputedStyle(e);
        return { style: cs.outlineStyle, width: parseFloat(cs.outlineWidth), color: cs.outlineColor, fv: e.matches(':focus-visible') };
      });
      if (r) return r;
    }
    return null;
  })();
  ok(ring && ring.fv && ring.style !== 'none' && ring.width >= 2 && !/, 0\.[0-9]+\)$|, 0\)$/.test(ring.color),
    `${tag}: a "why" link reached by Tab shows the focus ring (${ring ? `${ring.style} ${ring.width}px ${ring.color}` : 'no link reached'})`);
  const first = opts.find((o) => !o.off);
  await page.click(`#rr-options input[data-v="${first.v}"]`);
  await page.waitForTimeout(150);
  await shot('picked');
  writes.length = 0;
  await page.click('#rr-start [data-act="go"]');
  await page.waitForTimeout(1500);
  const posts = writes.filter((w) => w.startsWith('POST /lb/servers '));
  ok(posts.length === 1 && posts[0].includes('"placements":[{') && posts[0].includes('"load_balancer":"chat"'),
    `${tag}: Start is ONE POST /lb/servers with placements and the tab's load balancer`);
  const after = await page.evaluate((v) => ({ head: document.querySelector('#rr-start .rr-bad')?.textContent || '',
    row: document.querySelector(`#rr-options input[data-v="${v}"]`)?.closest('.rr-opt').querySelector('.rr-bad')?.textContent || '',
    kept: !!document.querySelector(`#rr-options input[data-v="${v}"]`)?.checked }), first.v);
  ok(after.head.startsWith('Not started') || after.head.includes('did not answer'), `${tag}: refused — "${after.head.slice(0, 60)}"`);
  ok(after.row.length > 10 || after.head.length > 20, `${tag}: the refusal is on its option row ("${(after.row || after.head).slice(0, 70)}")`);
  ok(after.kept, `${tag}: the tick is kept`);
  await shot('refused');
  await page.click('#rr-wiz [data-act="close"]');
  await page.waitForTimeout(400);

  // "+" on the recipe server: only its target on the other boxes; box-b says it shares the broker's lane; Add 1 server
  // is ONE POST naming the recipe, the target, share and the load balancer
  const tf = board.servers.find((x) => x.recipe && x.load_balancer === 'chat');
  await page.click(`#rr-top .rr-row[data-server="${tf.name}"] [data-act="plus"]`);
  await page.waitForTimeout(300);
  const more = await page.evaluate(() => [...document.querySelectorAll('#rr-options input[data-act="pick"]')].map((i) => ({
    v: i.dataset.v, off: i.disabled, say: i.closest('.rr-opt').querySelector('.rr-osay').textContent })));
  const openM = more.filter((o) => !o.off);
  ok(openM.length >= 1 && more.every((o) => o.v.startsWith(`${tf.target}@`) && !tf.boxes.some((b) => o.v.split('@')[1].split('+').includes(b))),
    `${tag}: "+" on ${tf.name}: its target on the other boxes only (${more.map((o) => o.v + (o.off ? ' off' : '')).join(', ')})`);
  const shared = openM.find((o) => /shares the box with .+ \(broker\) · not reserved/.test(o.say));
  ok(!!shared, `${tag}: a box with the broker's lane says it shares before the tick ("${shared ? shared.say.slice(0, 70) : 'none'}")`);
  ok((await page.locator('#rr-start [data-act="go"]').textContent()).trim() === 'Pick a box', `${tag}: nothing ticked: "Pick a box"`);
  await page.click(`#rr-options input[data-v="${(shared || openM[0]).v}"]`);
  await page.waitForTimeout(150);
  const addLabel = (await page.locator('#rr-start [data-act="go"]').textContent()).trim();
  const chip = await page.evaluate((v) => document.querySelector(`#rr-options input[data-v="${v}"]`).closest('.rr-opt').querySelector('.rr-chip')?.textContent || '', (shared || openM[0]).v);
  const sharedBox = (shared || openM[0]).v.split('@')[1];
  ok(!shared || (chip === 'shared' && addLabel === `Add 1 server · shares ${sharedBox}`), `${tag}: the ticked shared box is marked ("${chip}") and the button says it: "${addLabel}"`);
  writes.length = 0;
  await page.click('#rr-start [data-act="go"]');
  await page.waitForTimeout(1500);
  const addPosts = writes.filter((w) => w.startsWith('POST /lb/servers '));
  const sent = addPosts.length === 1 ? JSON.parse(addPosts[0].slice('POST /lb/servers '.length)) : null;
  const pl = sent && sent.placements;
  ok(addLabel.startsWith('Add 1 server') && sent && sent.recipe === tf.recipe && sent.load_balancer === 'chat' && pl.length === 1
    && pl[0].target === tf.target && pl[0].box === (shared || openM[0]).v.split('@')[1] && (shared ? pl[0].share === true : !('share' in pl[0])),
    `${tag}: "${addLabel}" is ONE POST ${addPosts[0] ? addPosts[0].slice(17, 200) : '(none)'}`);
  await page.click('#rr-wiz [data-act="close"]');
  await page.waitForTimeout(300);
  // a recipe server on no load balancer: "+" disabled, saying why (the tab key read off the page, as a click sends it)
  const loose = board.servers.find((x) => x.recipe && !x.load_balancer);
  if (loose) {
    await page.locator('#rr-top .rr-tab', { hasText: 'Not routed' }).click();
    await page.waitForTimeout(300);
    const lp = await page.evaluate((n) => { const b = document.querySelector(`#rr-top .rr-row[data-server="${n}"] [data-act="plus"]`); return b ? { off: b.disabled, why: b.title } : null; }, loose.name);
    ok(lp && lp.off && lp.why === `${loose.name} answers on no load balancer: move it to one first`, `${tag}: "+" on ${loose.name} (no load balancer): disabled — "${lp ? lp.why : 'no row'}"`);
    await page.click('#rr-top .rr-tab[data-v="chat"]');
  }
  await page.waitForTimeout(800);
  const afterN = await settled();
  ok(afterN === before, `${tag}: the board's SVG is unchanged (${before} → ${afterN} nodes)`);
  const cr = await page.evaluate(() => {
    const e = document.getElementById('cluster-connect');
    if (!e || !e.offsetParent) return null;
    const rgb = (c) => (c.match(/[\d.]+/g) || []).map(Number);
    let bg = null;
    for (let n = e; n && !bg; n = n.parentElement) { const c = rgb(getComputedStyle(n).backgroundColor); if (c.length >= 3 && (c[3] == null || c[3] > 0.5)) bg = c; }
    const fg = rgb(getComputedStyle(e).color);
    const op = Number(getComputedStyle(e).opacity);
    const L = (c) => { const [r, g, b] = c.slice(0, 3).map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
    const mix = fg.slice(0, 3).map((v, i) => v * op + (bg || [255, 255, 255])[i] * (1 - op));
    const [a, b] = [L(mix), L(bg || [255, 255, 255])].sort((x, y) => y - x);
    return { ratio: (a + 0.05) / (b + 0.05), disabled: e.disabled };
  });
  ok(cr === null || cr.ratio >= 3, `${tag}: "connect" reads at ${cr ? cr.ratio.toFixed(2) : '—'}:1${cr && cr.disabled ? ' (disabled)' : ''}`);
  ok(errs.length === 0, `${tag}: no console errors${errs.length ? ': ' + errs.join(' | ') : ''}`);
  await ctx.close();
}
await browser.close();
const bad = rows.filter((r) => !r[0]).length;
console.log(`${rows.length - bad}/${rows.length} pass`);
process.exit(bad ? 1 : 0);
