// What capture.mjs and film.mjs share: the browser on the demo stage, the page read into a snapshot for checks.mjs, and
// the drawn cursor the film shows. Run inside the pinned Playwright image (build), in demo-lb's network namespace: the
// panel is http://127.0.0.1:8010/ there — the demo's gateway, never another.
"use strict";

import { createRequire } from "node:module";
import fs from "node:fs";
import { assertPage } from "./checks.mjs";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");                 // NODE_PATH: the labelled volume build installs it into

export const PANEL = "http://127.0.0.1:8010/";
export const scene = JSON.parse(fs.readFileSync(process.env.SCENE, "utf8"));
const fleetBoxes = JSON.parse(process.env.SCENE_BOXES);      // the scene fleet's boxes, in its order (build reads them)

/** The words the panel uses for a box or server it has no data for: none may show on a README picture. */
export const EMPTY_STATES = ["no hardware broadcast", "not set up", "not answering", "no hardware sample",
  "memory not reported", "is not reachable"];

/** The browser, every page's console errors and page errors collected from the first navigation. */
export async function open(viewport, scale = 1) {
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport, deviceScaleFactor: scale });
  const page = await ctx.newPage();
  const errors = [];
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  page.on("pageerror", (e) => errors.push(e.message));
  return { browser, ctx, page, errors };
}

/** The panel loaded and drawn: the grid's engine cards in, fonts ready. */
export async function load(page) {
  await page.goto(PANEL, { waitUntil: "networkidle" });
  await page.locator(".bg-cell .bg-engine article.card.server").first().waitFor({ timeout: 30000 });
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(2500);                          // two status polls: every tile has its live figures
}

/** The page read for checks.mjs `problems`. */
export async function snapshot(page, errors) {
  const s = await page.evaluate(({ empties, rec }) => ({
    skin: document.documentElement.dataset.skinKey,
    boxes: [...document.querySelectorAll(".machine-slot[data-box]")]
      .filter((el) => el.querySelector(rec)).map((el) => el.dataset.box),
    serving: document.querySelectorAll(".bg-cell .bg-engine article.card.server.ok").length,
    inflight: document.querySelectorAll(".rq-kill").length,
    scale: !!document.querySelector(".bg-plus[data-bg='scale']"),
    empty: empties.filter((w) => document.body.innerText.includes(w)),
  }), { empties: EMPTY_STATES, rec: ".rec-strip" });
  return { ...s, errors: [...errors] };
}

/** Fails loudly (checks.mjs) unless the page shows the whole scene: every box, every drop serving, traffic, its Scale. */
export async function guard(name, page, errors, { serving = scene.drops.length, scale = true } = {}) {
  assertPage(name, await snapshot(page, errors), { boxes: fleetBoxes, serving, scale });
}

/** The film's Scale control: the "+" of the scene's Scale recipe in its box's cell. */
export function scaleButton(page) {
  return page.locator(`.bg-plus[data-bg="scale"][data-v="${scene.scale.recipe}"][data-box="${scene.scale.box}"]`);
}

/** A drawn pointer (the screencast shows no system cursor): an init script, in the top layer above dialogs. */
export const CURSOR = () => {
  const c = document.createElement("div");
  c.id = "film-cursor";
  c.setAttribute("popover", "manual");
  c.style.cssText = "position:fixed;margin:0;padding:0;border:0;background:none;overflow:visible;width:26px;"
    + "height:26px;left:720px;top:420px;pointer-events:none;transition:left .5s ease,top .5s ease";
  c.innerHTML = '<svg width="26" height="26" viewBox="0 0 24 24"><path d="M5 2l14 11-7 1 4 7-3 1-4-7-4 5z" '
    + 'fill="#fff" stroke="#111" stroke-width="1.4"/></svg>';
  addEventListener("DOMContentLoaded", () => { document.body.append(c); c.showPopover(); });
};
