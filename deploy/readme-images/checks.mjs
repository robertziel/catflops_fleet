// THE README PICTURES' FAIL-LOUD RULES — pure (no browser, no DOM): capture.mjs and film.mjs read the page into a
// SNAPSHOT and ask `problems` what is wrong with it; lb/tests/readme_images_checks.node.js runs them on hand-made snapshots.
//
// WHY A PICTURE IS REFUSED. A README image is read as "this is what the panel looks like at work". So one taken on a page
// with a console error, in another skin than the default Aurora, with a box or a serving engine missing, with nothing
// streaming, or without the control the film clicks, is wrong in a way nobody downstream can see — the build stops and
// writes NO image (build: docs/images/ is written only after every capture passed). No rule is relaxed to let a picture
// through: a rule that is wrong for the panel is changed here, with the reason.
"use strict";

/** The skin the README shows: the gateway's default Appearance (vllm_lb/appearance.py, skin.js). */
export const SKIN = "aurora";

/**
 * What is wrong with the page `snap` for the scene `want` — [] when nothing is.
 *   snap: {skin, errors: [text], boxes: [name], serving: n, inflight: n, scale: bool, empty: [what]}
 *     skin      <html data-skin-key>, errors  console errors and page errors since load,
 *     boxes     the boxes whose card and recorder strip are drawn, serving  engine cards serving in the grid,
 *     inflight  live request rows, scale  the film's Scale control is there, empty  empty states shown where the
 *     scene has data (said by the page's own words).
 *   want: {boxes: [name], serving: n, scale: bool}
 */
export function problems(snap, want) {
  const out = [];
  if (snap.skin !== SKIN) out.push(`skin is ${JSON.stringify(snap.skin)}, not ${SKIN} (the default Appearance)`);
  for (const e of snap.errors || []) out.push(`console: ${e}`);
  const missing = (want.boxes || []).filter((b) => !(snap.boxes || []).includes(b));
  if (missing.length) out.push(`no card for ${missing.join(", ")}`);
  if ((snap.serving || 0) < want.serving) out.push(`${snap.serving || 0} serving engine cards, the scene runs ${want.serving}`);
  if (!(snap.inflight > 0)) out.push("no live request on the page: nothing is streaming");
  if (want.scale && !snap.scale) out.push("the film's Scale control is not on the page");
  for (const e of snap.empty || []) out.push(`empty state: ${e}`);
  return out;
}

/** Throws with every problem, one per line, naming the shot — never a partial pass. */
export function assertPage(name, snap, want) {
  const p = problems(snap, want);
  if (p.length) throw new Error(`${name}: ${p.length} problem(s):\n  ${p.join("\n  ")}`);
}

/**
 * The ffmpeg concat list for frames shot at `stamps` (seconds, rising): each frame held until the next, the last held
 * `holdS` — and the last file named again, as the concat demuxer needs to honour its duration. Throws on fewer than
 * `minFrames` frames or on time going backwards (a film that would play wrong).
 */
export function concatList(stamps, holdS = 2, minFrames = 10) {
  if (stamps.length < minFrames) throw new Error(`only ${stamps.length} frames (at least ${minFrames})`);
  const name = (i) => `${String(i).padStart(5, "0")}.png`;
  let list = "";
  stamps.forEach((at, i) => {
    const next = i + 1 < stamps.length ? stamps[i + 1] : at + holdS;
    if (next < at) throw new Error(`frame ${i + 1} is earlier than frame ${i}`);
    list += `file ${name(i)}\nduration ${Math.max(next - at, 0.01).toFixed(3)}\n`;
  });
  return `${list}file ${name(stamps.length - 1)}\n`;
}

/** The film's length in seconds from its concat list's durations. */
export function filmSeconds(list) {
  return [...list.matchAll(/^duration ([\d.]+)$/gm)].reduce((s, m) => s + Number(m[1]), 0);
}
