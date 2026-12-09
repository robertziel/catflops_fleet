// THE README'S SCREENSHOTS, on the staged demo (build): each a PNG in RAW/ (build encodes them), and every word each one
// shows in RAW/<name>.txt (build's word check). Every shot is guarded first (lib.mjs `guard`: skin, console, boxes,
// serving engines, traffic, no empty state) — one problem and nothing is written for any of them.
//
//   panel        the main page at work, 1440 px wide at 2x: boxes, the grid's first row of engines opened whole
//                with their live requests
//   board        the dock's board, opened full size (its dialog only)
//   recorder     the first drop's box's flight recorder, expanded (its dialog only)
//   phone        the main page on a phone, 390 px at 3x
//   layout-<t>   each Layout template (static/layouts/index.json), 1440 x 900 at 1x
"use strict";

import fs from "node:fs";
import { open, load, guard, snapshot, scene } from "./lib.mjs";

const RAW = process.env.RAW;
if (!RAW) throw new Error("capture: RAW is required");
const words = (page, name) => page.evaluate(() => document.body.innerText).then((t) => fs.writeFileSync(`${RAW}/${name}.txt`, t));

async function shot(name, viewport, scale, steps) {
  const { browser, page, errors } = await open(viewport, scale);
  try {
    await load(page);
    await guard(name, page, errors);
    const clip = steps ? await steps(page) : undefined;
    const after = await snapshot(page, errors);
    if (after.errors.length) throw new Error(`${name}: console: ${after.errors.join("; ")}`);
    await page.screenshot({ path: `${RAW}/${name}.png`, ...(clip ? { clip } : {}) });
    await words(page, name);
    console.log(`capture: ${name}`);
  } finally {
    await browser.close();
  }
}

/** What a dialog draws: the union of its children's boxes — the <dialog> itself may span the viewport (its backdrop's
 *  box), and a close button may stand outside its panel. */
const drawn = (d) => d.evaluate((el) => {
  const rs = [...el.children].map((c) => c.getBoundingClientRect()).filter((r) => r.width && r.height);
  if (!rs.length) return null;
  const x = Math.min(...rs.map((r) => r.left)), y = Math.min(...rs.map((r) => r.top));
  return { x, y, width: Math.max(...rs.map((r) => r.right)) - x, height: Math.max(...rs.map((r) => r.bottom)) - y };
});

/** The union of two boxes with a margin, inside the viewport. */
function around(a, b, pad, vw) {
  const x = Math.max(0, Math.min(a.x, b.x) - pad);
  const y = Math.max(0, Math.min(a.y, b.y) - pad);
  return { x, y, width: Math.min(vw, Math.max(a.x + a.width, b.x + b.width) + pad) - x,
           height: Math.max(a.y + a.height, b.y + b.height) + pad - y };
}

async function main() {
  await shot("panel", { width: 1440, height: 1730 }, 2, async (page) => {
    // the first row's engines shown whole ("Show all"): their live requests streaming, as an operator opens them
    for (const more of await page.locator('.bg-cell[data-row="0"] .bg-more-btn').all()) await more.click();
    await page.waitForTimeout(1500);
    if (!(await page.locator('.bg-cell[data-row="0"] .rq-kill').count())) throw new Error("panel: no live request shown");
    return undefined;
  });
  await shot("board", { width: 1440, height: 900 }, 2, async (page) => {
    await page.locator("#fb-dock-open").click();
    const d = page.locator("#fb-modal[open]");
    await d.waitFor();
    await page.waitForTimeout(1500);                         // drawn at its real width (fbModalOpen)
    const r = await drawn(d);
    if (!r || r.width < 300) throw new Error(`board: the dialog draws ${r ? r.width : 0} px wide`);
    return around(r, r, 16, 1440);
  });
  const box = scene.drops[0].box;
  await shot("recorder", { width: 1440, height: 1000 }, 2, async (page) => {
    // the box's flight recorder opened under its card, then expanded: every figure's last hour and last ten minutes
    const slot = page.locator(`.machine-slot[data-box="${box}"]`);
    await slot.locator(".rec-strip").click();
    await slot.locator(".rec-expand").click();
    const d = page.locator("dialog[open]");
    await d.waitFor();
    await page.waitForTimeout(1200);
    const title = await d.innerText();
    if (!title.includes(`Flight recorder · ${box}`)) throw new Error(`recorder: the dialog is not ${box}'s recorder`);
    // the stage waited for a full hour (scene.json recorder_s): a chart still "filling" is a recorder not yet recorded
    if (/filling ·/.test(title)) throw new Error(`recorder: ${box}'s hour is still filling — the stage's recorder_s did not hold`);
    const r = await drawn(d);
    if (!r || r.width < 300) throw new Error(`recorder: the dialog draws ${r ? r.width : 0} px wide`);
    return around(r, r, 16, 1440);
  });
  await shot("phone", { width: 390, height: 844 }, 3);
  for (const t of ["default", "compact", "wall", "column"]) {
    await shot(`layout-${t}`, { width: 1440, height: 900 }, 1, async (page) => {
      await page.locator("#layout-button").click();
      await page.locator(`.ly-template[data-template="${t}"]`).click();
      await page.keyboard.press("Escape");
      await page.waitForTimeout(1500);
      const chosen = await page.locator("#layout-button").innerText();
      if (!chosen.toLowerCase().includes(t)) throw new Error(`layout-${t}: the header says ${JSON.stringify(chosen)}`);
      return undefined;
    });
  }
}

main().catch((e) => {
  console.error(`capture: ${e.message}`);
  process.exit(1);
});
