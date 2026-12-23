/* ON A PHONE EVERY CONTROL IS A FINGER TALL (44px) — the panel's own rule (health.css, observe.css, recorder.css,
 * box_grid.css each say it for their controls), pinned here for the five that were left under it.
 *
 * Measured with touch emulation, by HIT AREA (the Playwright audit, 2026-12-22, 390px): "Legacy view" 63×27 and
 * "Layout" 62×27 in the header, the Fleet section's fold line 28 tall, each compact "+ Scale" cell 39, the cluster
 * dock's pill 28. Nine controls of 45.
 *
 * Two ways to make one a finger tall, and which is used where:
 *   * a control that is a ROW of the page grows (`min-height: 44px`): the section's fold line, a "+" cell;
 *   * a control that is a small CHIP keeps its look and gets an invisible hit area 44px tall, centred on it
 *     (`::after`, absolutely placed: part of the control for a tap, nothing drawn) — the header's two chips stand in a
 *     44px line already (the Customize switch beside them), and the dock's pill floats over the page.
 * By width or by pointer (`(max-width: …), (pointer: coarse)`): a narrow window on a desk gets it too, as the other
 * sheets do.
 *
 *   docker run --rm -v "$PWD":/repo:ro -w /repo/lb node:22-slim node tests/touch_targets.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const STATIC = path.join(__dirname, '..', 'vllm_lb', 'static');
const sheet = (name) => fs.readFileSync(path.join(STATIC, name), 'utf8');
let checks = 0;
const ok = (c, m) => { assert.ok(c, m); checks++; };

/** Every `@media <query> { … }` block of a sheet whose query is `query`, bodies joined (a block's rules have no
 *  nested at-rule in these sheets, so its end is the first "}" at the start of a line, or the one closing a one-liner). */
function media(css, query) {
  const out = [];
  let from = 0;
  for (;;) {
    const at = css.indexOf(`@media ${query} {`, from);
    if (at < 0) break;
    let depth = 0; let i = css.indexOf('{', at);
    const start = i + 1;
    for (; i < css.length; i++) {
      if (css[i] === '{') depth++;
      else if (css[i] === '}') { depth--; if (!depth) break; }
    }
    out.push(css.slice(start, i));
    from = i;
  }
  return out.join('\n');
}
const TOUCH = '(max-width: 600px), (pointer: coarse)';
/** An invisible hit area: nothing drawn, absolutely placed, 44px tall and centred on its control. */
const hitArea = (rule) => /content:\s*""/.test(rule) && /position:\s*absolute/.test(rule) && /height:\s*44px/.test(rule)
  && /top:\s*50%/.test(rule) && /translateY\(-50%\)/.test(rule) && !/background|border/.test(rule);
const ruleOf = (css, sel) => (css.match(new RegExp(`(?:^|[\\n}])\\s*${sel.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s*\\{([^}]*)\\}`)) || ['', ''])[1];

// ── 1. the header's two chips: their look kept, a 44px hit area ───────────────────────────────────────────────
{
  const g = media(sheet('gateway.css'), TOUCH);
  ok(g, `gateway.css has a ${TOUCH} block`);
  ok(/position:\s*relative/.test(ruleOf(g, '.ly-open, .page-link')), 'the chips anchor their hit area');
  ok(hitArea(ruleOf(g, '.ly-open::after, .page-link::after')), `a 44px hit area on each: ${ruleOf(g, '.ly-open::after, .page-link::after')}`);
  // ── 2. a section's fold line is a row: it grows ──
  ok(/min-height:\s*44px/.test(ruleOf(g, '.section > summary')), 'a section\'s fold line is a finger tall');
}

// ── 3. a compact "+" cell is a row: it grows, and one column never cuts it ────────────────────────────────────
{
  const b = sheet('box_grid.css');
  const t = media(b, '(max-width: 719.98px), (pointer: coarse)');
  ok(/\.bg-cell\.bg-folded \.bg-plus\s*\{[^}]*min-height:\s*44px/.test(t), 'a compact "+" is a finger tall on a phone');
  const narrow = b.slice(b.lastIndexOf('@container fleet (max-width: 719.98px)'));
  const one = narrow.slice(0, narrow.indexOf('\n}'));
  ok(/\.machine-slot > \.bg-cell\.bg-folded:not\(:has\(\.bg-engine, \.bg-load, \.bg-pill\)\)\s*\{\s*max-height:\s*none;\s*\}/.test(one),
    'one column: a cell that is its row\'s line and a "+" is as tall as they are (the one-line cap cut the "+")');
}

// ── 4. the dock's pill: its look kept, a 44px hit area — on a phone always (it is always the pill there) ───────
{
  const f = sheet('fleet_board.css');
  ok(/\.fb-dock-open\s*\{[^}]*position:\s*relative/.test(f), 'the dock\'s button anchors its hit area');
  const phone = media(f, '(max-width: 560px)');
  ok(hitArea(ruleOf(phone, '.fb-dock .fb-dock-open::after')), 'a phone: the pill has a 44px hit area');
  const coarse = media(f, '(pointer: coarse)');
  ok(hitArea(ruleOf(coarse, '.fb-dock[data-fold="pill"] .fb-dock-open::after')), 'a touch screen of any width: the pill has it too');
}

// AN OVERLAY THAT TAKES NO TAP IS NO HIT AREA: none of the three is switched off for the pointer. (What a tap really
// lands on — the overlay's size on the page, a clipping ancestor — is measured in a browser by the audit, not here:
// these checks pin the declarations.)
{
  const all = sheet('gateway.css') + sheet('fleet_board.css');
  const afters = [...all.matchAll(/([^{}]*(?:\.ly-open|\.page-link|\.fb-dock-open)::after[^{}]*)\{([^}]*)\}/g)];
  ok(afters.length >= 3, `the overlays are declared: ${afters.length}`);
  ok(afters.every((m) => !/pointer-events\s*:\s*none/.test(m[2])), 'no overlay ignores the pointer');
}

console.log(`ok — ${checks} checks`);
