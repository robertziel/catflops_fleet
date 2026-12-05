// THE README'S FILM, on the staged demo (build): the panel used as an operator uses it, frame by frame — Chromium's own
// screencast, one PNG per repaint with its time, into FRAMES/ with an ffmpeg concat list (checks.mjs `concatList`);
// every word shown into RAW/film.txt. A drawn cursor (lib.mjs) shows where each click lands.
//
//   1. the fleet at work: requests streaming, figures moving — then down to the grid's engines
//   2. Scale: the "+" of the scene's Scale recipe on its free box; the new cell's start, step by step, until it serves
//      (the load's quiet middle is cut: `unfilmed`, its time taken out)
//   3. the dock's board, opened full size, closed
//   4. the new server's box: its flight recorder opened under its card, then expanded
// Guarded before the first frame (lib.mjs `guard`) and after the last; a console error at any point fails the film.
"use strict";

import fs from "node:fs";
import { open, load, guard, scaleButton, scene, CURSOR } from "./lib.mjs";
import { concatList, filmSeconds } from "./checks.mjs";

const { FRAMES, RAW } = process.env;
if (!FRAMES || !RAW) throw new Error("film: FRAMES and RAW are required");
const VIEW = { width: 1440, height: 900 };
const READ_MS = 1600;

async function settled(page, locator) {
  let last = null;
  for (let i = 0; i < 50; i++) {
    const r = await locator.boundingBox();
    if (!r) throw new Error("film: the target has no box");
    if (last && r.x === last.x && r.y === last.y) return r;
    last = r;
    await page.waitForTimeout(150);
  }
  throw new Error("film: the target never stopped moving");
}

async function main() {
  const { browser, ctx, page, errors } = await open(VIEW, 1);
  await ctx.addInitScript(CURSOR);
  await load(page);
  await guard("film", page, errors);
  fs.mkdirSync(FRAMES, { recursive: true });
  const frames = [];
  const seen = new Set();
  // CUT WINDOWS, on the screencast's own clock (epoch seconds, as CDP stamps a frame): a frame painted inside one is
  // dropped, every later frame moved earlier by the windows before it — by its paint time, never its arrival, so a frame
  // painted before a cut and delivered after it keeps its place
  const cuts = [];
  const raw = [];
  const cdp = await ctx.newCDPSession(page);
  cdp.on("Page.screencastFrame", ({ data, metadata, sessionId }) => {
    cdp.send("Page.screencastFrameAck", { sessionId }).catch(() => {});
    raw.push([Buffer.from(data, "base64"), metadata.timestamp]);
  });
  const read = async () => seen.add(await page.evaluate(() => document.body.innerText));
  const pause = async (ms = READ_MS) => { await page.waitForTimeout(ms); await read(); };
  const point = async (locator) => {
    await locator.scrollIntoViewIfNeeded();
    const r = await settled(page, locator);
    const [x, y] = [r.x + r.width / 2, r.y + r.height / 2];
    await page.evaluate(([cx, cy]) => {
      const c = document.getElementById("film-cursor");
      c.hidePopover(); c.showPopover();                      // newest in the top layer: above a dialog opened since
      c.style.left = `${cx}px`; c.style.top = `${cy}px`;
    }, [x, y]);
    await page.mouse.move(x, y);
    await page.waitForTimeout(550);
    const on = await locator.evaluate((el, [cx, cy]) => el.contains(document.elementFromPoint(cx, cy)), [x, y]);
    if (!on) throw new Error("film: the drawn cursor is not on its target");
  };
  const click = async (locator) => { await point(locator); await read(); await locator.click(); };
  const unfilmed = async (wait) => {
    const from = Date.now() / 1000;
    try { await wait(); } finally { cuts.push([from, Date.now() / 1000]); }
  };
  const scroll = async (dy, steps = 6) => {
    for (let i = 0; i < steps; i++) { await page.mouse.wheel(0, dy / steps); await page.waitForTimeout(90); }
  };

  await cdp.send("Page.startScreencast", { format: "png", maxWidth: VIEW.width, maxHeight: VIEW.height });
  // 1 · the fleet at work
  await page.mouse.move(720, 420);
  await pause(1400);
  await scroll(430);
  await pause(1000);
  // 2 · Scale onto the free box, its start step by step, until it serves
  const cell = page.locator(`.bg-cell[data-row="0"][data-box="${scene.scale.box}"]`);
  await click(scaleButton(page));
  await unfilmed(() => cell.locator(".bg-load").first().waitFor({ timeout: 20000 }));   // its start, step by step
  await pause(2000);
  await unfilmed(() => cell.locator("article.card.server.ok").waitFor({ timeout: 60000 }));
  await pause(1800);
  // 3 · the board, full size
  await scroll(-430);
  await pause(300);
  await click(page.locator("#fb-dock-open"));
  await page.locator("#fb-modal[open]").waitFor();
  await pause(2000);
  await click(page.locator("#fb-modal-close"));
  await pause(300);
  // 4 · the new server's box: its flight recorder, opened under its card and expanded
  const slot = page.locator(`.machine-slot[data-box="${scene.scale.box}"]`);
  await click(slot.locator(".rec-strip"));
  await pause(500);
  await click(slot.locator(".rec-expand"));
  await page.locator("dialog[open]").waitFor();
  await pause(2400);
  await cdp.send("Page.stopScreencast");
  await cdp.detach();
  await guard("film (after)", page, errors, { serving: scene.drops.length + 1, scale: false });
  await browser.close();

  for (const [png, at] of raw.sort((x, y) => x[1] - y[1])) {     // in paint order: a frame may arrive late
    if (cuts.some(([a, b]) => at >= a && at < b)) continue;
    frames.push([png, at - cuts.filter(([, b]) => b <= at).reduce((t, [a, b]) => t + (b - a), 0)]);
  }
  const list = concatList(frames.map(([, at]) => at), 1.2);
  frames.forEach(([png], i) => fs.writeFileSync(`${FRAMES}/${String(i).padStart(5, "0")}.png`, png));
  fs.writeFileSync(`${FRAMES}/list.txt`, list);
  fs.writeFileSync(`${RAW}/film.txt`, [...seen].join("\n"));
  console.log(`film: ${frames.length} frames, ${filmSeconds(list).toFixed(1)} s`);
}

main().catch((e) => {
  console.error(`film: ${e.message}`);
  process.exit(1);
});
