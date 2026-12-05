/* THE PAGE SCROLLS UNDER THE WHEEL (operator 2026-12-05: "scroll on grid prevents general scroll, not good UX"): on `/`
 * nothing the page shows in its flow is a vertical scroll container — a wheel, trackpad or touch over a grid cell, its
 * requests queue, a loading module's log, the settings editor's preset row or the Activity list moves the PAGE. What
 * is taller than its place is clipped with a fade and a "Show all" control that grows it in place (box_grid.js
 * `bgClipSync`, the queue's own "Show all", Activity's expander). Overlays (a modal, a popover list) may scroll: they
 * are not in the page's flow and the page behind a modal is inert.
 *
 * Reads the stylesheets as text: every rule whose selector names one of these places must not make it scroll on the
 * y axis (`overflow` / `overflow-y` auto or scroll) nor contain the page's scroll (`overscroll-behavior` on both axes
 * or on y).
 *
 * Run: docker run --rm -v "$PWD":/repo:ro -w /repo/lb node:22-slim node tests/page_scroll.node.js */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const st = path.join(__dirname, '..', 'vllm_lb', 'static');
const read = (f) => fs.readFileSync(path.join(st, f), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };

/** Every innermost rule of a sheet as [selector, body] — an at-rule's own `{` is never part of a selector. */
const rules = (css) => [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map((m) => [m[1].trim(), m[2]]);
/** Does this body make its element a vertical scroller, or hold the page's scroll at its edge? */
const scrollsY = (body) => {
  const o = body.match(/(?:^|;)\s*overflow:\s*([a-z]+)(?:\s+([a-z]+))?/);
  const oy = body.match(/(?:^|;)\s*overflow-y:\s*([a-z]+)/);
  const y = oy ? oy[1] : o ? (o[2] || o[1]) : null;
  return y === 'auto' || y === 'scroll';
};
const trapsY = (body) => /overscroll-behavior(?:-y)?:\s*(contain|none)/.test(body);

const PLACES = [
  ['box_grid.css', /\.bg-cell|\.span-engines/, 'a grid cell'],
  ['box_grid.css', /\.cp-log/, 'a loading module\'s log in a cell'],
  ['box_grid.css', /\.bg-settings-host/, 'the settings editor in a cell'],
  ['gateway.css', /\.rq-cell/, 'a cell\'s requests queue'],
  ['health.css', /\.ev-list/, 'the Activity list'],
];
PLACES.forEach(([file, sel, what]) => {
  const hits = rules(read(file)).filter(([s]) => sel.test(s));
  ok(hits.length > 0, `${file}: rules for ${what} exist`);
  hits.forEach(([s, body]) => {
    ok(!scrollsY(body), `${file}: ${what} is no vertical scroller — "${s}" { ${body.trim()} }`);
    ok(!trapsY(body), `${file}: ${what} never holds the page's scroll — "${s}"`);
  });
});

// a cell's queue: the base `.rq-scroll` (/legacy's slim card) is a scroller; inside a grid cell it is not, in either
// state and in its finished fold — each of those has its own rule that turns the y axis off
const gw = rules(read('gateway.css'));
const body = (sel) => (gw.find(([s]) => s === sel) || [null, ''])[1];
ok(/overflow-y:\s*hidden/.test(body('.rq-cell .rq-scroll')), 'collapsed queue: y off');
ok(/overflow-y:\s*hidden/.test(body('.rq-cell.rq-open .rq-scroll')) && /max-height:\s*none/.test(body('.rq-cell.rq-open .rq-scroll')),
  'opened queue: every row, uncapped, no inner scroll — the cell grows instead');
ok(/overflow-y:\s*hidden/.test(body('.rq-cell .rq-recent .rq-scroll')) && /max-height:\s*none/.test(body('.rq-cell .rq-recent .rq-scroll')),
  'the finished fold in a cell: no inner scroll');
ok(/overscroll-behavior:\s*auto/.test(body('.rq-cell .rq-scroll')), 'the base rule\'s contain is undone inside a cell');

console.log(`ok — ${checks} checks`);
