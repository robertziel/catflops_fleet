/* THE BOX GRID — servers as modules under the box they run on (operator 2026-12-05: "move recipe runner to grid too.
 * Just make it nice UX UI svg plus button with "Run recipe" etc. on such grid click opens modal with available recipes
 * on that box to run. One row is one model type so we can scale by simply clicking plus on box nearby").
 *
 *   COLUMNS   the Fleet section's boxes (gateway.js `renderMachines`): each box's card and recorder strip on top.
 *   ROWS      one per MODEL TYPE running anywhere on one box (a recipe; a server written by hand is its own row), in
 *             the board's order — the same rows under every box, so a model reads across the grid.
 *   A CELL    the server of that row on that box — its engine card when it is up (gateway.js `serverCard`), else its
 *             name, state and Start / Stop — or, where the row's recipe can run on that box and nothing of it runs
 *             there, a "+" that starts it there (scale out: one click, the box nearby); else empty, its reason the
 *             hover title.
 *   LAST ROW  "+ Run recipe" under every box: a modal of the recipes that can run on that box, each started with one
 *             click on the default load balancer of its task.
 *
 * ONE DOCUMENT, ONE WRITER: it reads the board's GET /lb/board (fleet_board.js `fbState.B`, no second poll) and writes
 * through `fbSend` — a busy place's start WAITS for its box (inform.WAIT), no dialog. Nothing is worked out here: a
 * place, a reason, a load balancer are the document's; a fact it lacks is said as missing, never stood in for (no
 * fallbacks). The pure half (bgRows … bgStartBody) takes the document; tests/box_grid.node.js runs it with no DOM.
 */
'use strict';

const bgE = (v) => String(v == null ? '' : v).replace(/[&<>"']/g,
  (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

/** The plus mark, drawn (no glyph: it is the grid's one control and must read at any style's font). */
const BG_PLUS = '<svg class="bg-plus-mark" viewBox="0 0 24 24" aria-hidden="true" focusable="false">'
  + '<circle cx="12" cy="12" r="11" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="3 2.4"/>'
  + '<path d="M12 7v10M7 12h10" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>';

/** A server's row key: its recipe, else its own name (a server written by hand is one of a kind). */
const bgKey = (s) => (s.recipe ? `r:${s.recipe}` : `s:${s.name}`);

/** The servers the grid lays out: one box, not the broker's classic lanes (a classic server is the broker's, started
 *  by no one here). */
function bgServers(B) {
  return (Array.isArray(B && B.servers) ? B.servers : [])
    .filter((s) => Array.isArray(s.boxes) && s.boxes.length === 1 && s.control !== 'broker');
}

/** THE ROWS: one per model type on `boxes`, in the board's order — {key, recipe, label}. */
function bgRows(B, boxes) {
  const out = [];
  bgServers(B).forEach((s) => {
    if (!boxes.includes(s.boxes[0]) || out.some((r) => r.key === bgKey(s))) return;
    const r = s.recipe ? fbRecipe(B, s.recipe) : null;
    out.push({ key: bgKey(s), recipe: s.recipe || null, label: (r && (r.name || r.model)) || s.model || s.name });
  });
  // a model that is up anywhere first (its engine cards line up at the top), then the stopped ones — stable within each
  const up = (row) => bgServers(B).some((s) => bgKey(s) === row.key && boxes.includes(s.boxes[0])
    && !['off', 'idle', 'failed', 'stalled'].includes((s.phase || {}).name));
  // within each: the model on the most boxes first — a model scaled across boxes reads as the grid's top line
  const wide = (row) => bgServers(B).filter((s) => bgKey(s) === row.key && boxes.includes(s.boxes[0])).length;
  const by = (list) => list.map((row, i) => [row, i]).sort((a, b) => wide(b[0]) - wide(a[0]) || a[1] - b[1]).map((x) => x[0]);
  return by(out.filter(up)).concat(by(out.filter((row) => !up(row))));
}

/** The one-box place of recipe `r` on `box` (the document's placement), else null. */
function bgPlace(r, box) {
  return ((r && r.placements) || []).find((p) => p.span === 1 && Array.isArray(p.boxes) && p.boxes[0] === box) || null;
}

/** Why recipe `r` cannot run on `box`, in the document's words ("" when it can, or when nothing says). */
function bgWhyNot(r, box) {
  const b = ((r && r.blocked) || []).find((x) => x.span === 1 && Array.isArray(x.boxes) && x.boxes[0] === box);
  return b ? b.reason || '' : '';
}

/** THE CELL of row `row` under `box`: {kind: 'server', server} | {kind: 'plus', recipe, place} | {kind: 'none', why}. */
function bgCell(B, row, box) {
  const s = bgServers(B).find((x) => x.boxes[0] === box && bgKey(x) === row.key);
  if (s) return { kind: 'server', server: s };
  const r = row.recipe ? fbRecipe(B, row.recipe) : null;
  if (!r) return { kind: 'none', why: 'a server written by hand: started from its own entry' };
  const place = bgPlace(r, box);
  if (place && r.lit !== false) return { kind: 'plus', recipe: r, place };
  return { kind: 'none', why: bgWhyNot(r, box) || r.reason || `${r.name || r.id} has no place on ${box}` };
}

/** THE MODAL'S LIST for `box`: every recipe with a one-box place there ({r, place}), then those that cannot run there
 *  with the document's reason ({r, why}). */
function bgRecipesFor(B, box) {
  const can = [];
  const cannot = [];
  fbRecipes(B).forEach((r) => {
    const place = bgPlace(r, box);
    if (place && r.lit !== false) can.push({ r, place });
    else {
      // only a recipe with a one-box target is a box's tile: a two-box recipe is started from the Recipe runner
      const oneBox = Object.values(r.targets || {}).some((t) => t && t.span === 1);
      const why = bgWhyNot(r, box) || (r.lit === false && oneBox ? r.reason : '');
      if (why) cannot.push({ r, why });
    }
  });
  return { can, cannot };
}

/** The load balancer a start of recipe `r` answers on: the default of its task — or null with why (no stand-in). */
function bgLbOf(B, r) {
  const lb = fbLbs(B).find((l) => l.default && l.task === r.task);
  return lb ? { lb: lb.name, why: '' } : { lb: null, why: `no default load balancer for ${r.task || 'its'} requests: make one the default under Recipe runner` };
}

/** THE START: POST /lb/servers for recipe `r` at `place` — null with why when it has nowhere to answer. */
function bgStartBody(B, r, place) {
  const { lb, why } = bgLbOf(B, r);
  if (!lb) return { body: null, why };
  return { body: { recipe: r.id, load_balancer: lb, placements: [Object.assign({ group: place.group, box: place.boxes[0],
    target: place.target }, place.shares ? { share: true } : {})] }, why: '' };
}

/** THE ROW'S HEADER (operator 2026-12-05: "make inference matrix more informative, column is assigned per box which is
 *  fine, but on left no information, load balanced model?"): what a model row IS, read across its boxes —
 *    name / model  the recipe's name and model (a server written by hand: its model, else its name);
 *    lbs           every load balancer its servers answer on, with whether it is its task's default and its own port
 *                  (`endpoint.port`, null when it has none) — one the board does not list is kept, `known: false`;
 *    unrouted      how many of its servers answer on NO load balancer (they take no request: said, not hidden);
 *    up / of       replicas serving (the board's serving phase, FB_ON) out of the row's servers on these boxes;
 *    figs          the serving replicas' MEASURED figures, summed — in flight (the gateway's own count, /lb/status
 *                  `backends[].inflight`), seats (the board's), generated tok/s (`tokens_per_s`) — only from replicas
 *                  /lb/status calls live; tok/s null unless every one of them has it (a partial sum reads as the
 *                  whole, a missing one as zero: neither is said). null when none is serving and live;
 *    scale         the "+1": the first free place the DOCUMENT states for the row's recipe in column order — the same
 *                  place the row's own "+" cell offers (a free one before one that waits for its box) — else null.
 *                  No placement is worked out here.
 *  `B` null (the board not read yet): the row key's name alone, nothing stood in. `backends`: /lb/status `backends`. */
function bgRowHead(B, row, boxes, backends) {
  const name0 = row.label || String(row.key || '').slice(2);
  if (!B) return { name: name0, model: '', lbs: [], unrouted: 0, up: 0, of: 0, figs: null, scale: null };
  const rs = bgServers(B).filter((s) => bgKey(s) === row.key && boxes.includes(s.boxes[0]));
  const r = row.recipe ? fbRecipe(B, row.recipe) : null;
  const model = (r && r.model) || (rs[0] && rs[0].model) || '';
  const lbs = [];
  rs.forEach((s) => {
    if (!s.load_balancer || lbs.some((l) => l.name === s.load_balancer)) return;
    const l = fbLbs(B).find((x) => x.name === s.load_balancer);
    lbs.push(l ? { name: l.name, task: l.task || null, default: !!l.default, port: l.endpoint && l.endpoint.port != null ? l.endpoint.port : null, known: true, col: fbLbCol(B, l.name) }
      : { name: s.load_balancer, task: null, default: false, port: null, known: false, col: 'var(--ink-faint)' });
  });
  const serving = rs.filter((s) => FB_ON.includes((s.phase || {}).name));
  const live = serving.map((s) => ({ s, b: (Array.isArray(backends) ? backends : []).find((x) => x.server === s.name && x.live) }))
    .filter((x) => x.b);
  const figs = live.length ? {
    inflight: live.reduce((a, x) => a + (Number(x.b.inflight) || 0), 0),
    seats: live.reduce((a, x) => a + (Number(x.s.seats) || 0), 0),
    tps: live.every((x) => typeof x.b.tokens_per_s === 'number') ? Math.round(live.reduce((a, x) => a + x.b.tokens_per_s, 0) * 10) / 10 : null,
    live: live.length,
  } : null;
  const plus = boxes.map((box) => ({ box, c: bgCell(B, row, box) })).filter((x) => x.c.kind === 'plus');
  const pick = plus.find((x) => !x.c.place.warning) || plus[0];
  // a recipe's row is called by the recipe; a server written by hand by its own name (its row label is its model)
  const name = r ? r.name || r.id : (rs[0] && (rs[0].label || rs[0].name)) || name0;
  return { name, model: model === name ? '' : model,
    lbs, unrouted: rs.filter((s) => !s.load_balancer).length, up: serving.length, of: rs.length, figs,
    scale: pick ? { recipe: pick.c.recipe, box: pick.box, place: pick.c.place } : null };
}

// ── markup (pure) ────────────────────────────────────────────────────────────────────────────────

/** A load balancer as the header says it: "chat · default · :8020" (the dot its colour on the board, fbLbCol). */
const bgLbWords = (l) => `${l.name}${l.known ? '' : ' (not on the board)'}${l.default ? ' · default' : ''}${l.port != null ? ` · :${l.port}` : ''}`;

/** THE HEADER'S MARKUP for row `ri` (`h`: bgRowHead). Figures only where measured; the +1 a plain button (no dialog). */
function bgHeadHtml(h, ri) {
  const lbs = h.lbs.map((l) => `<span class="bg-head-lb" title="${bgE(l.known ? `answers on load balancer ${l.name}${l.default
    ? ` — the default for ${fbTask(l.task)} requests` : ''}${l.port != null ? `, its own port ${l.port}` : ', no port of its own'}` : `load balancer ${l.name} is not on the board`)}">`
    + `<i class="bg-lb-dot" style="background:${bgE(l.col)}" aria-hidden="true"></i>${bgE(bgLbWords(l))}</span>`).join('')
    + (h.unrouted ? `<span class="bg-head-lb bg-head-none" title="a server on no load balancer takes no request">${h.unrouted} on no load balancer</span>` : '');
  const reps = h.of ? `<span class="bg-head-reps${h.up ? '' : ' bg-head-zero'}" title="replicas serving, of this model's servers on these boxes">${h.up} of ${h.of} serving</span>` : '';
  const f = h.figs;
  const figs = f ? `<span class="bg-head-figs" title="${bgE(`measured by the gateway on the ${f.live} serving ${f.live === 1 ? 'replica' : 'replicas'}${f.tps == null ? ' — tok/s not reported by every one of them, so no total' : ''}`)}">`
    + `<b>${f.inflight}</b>${f.seats ? `/${f.seats}` : ''} in flight${f.tps != null ? ` · <b>${f.tps}</b> tok/s` : ''}</span>` : '';
  const sc = h.scale;
  const tip = sc ? (sc.place.warning ? `Run one more ${h.name} on ${sc.box} — waits for the box: ${sc.place.warning}` : `Run one more ${h.name} on ${sc.box}`) : '';
  const plus = sc ? `<button class="bg-btn bg-head-plus${sc.place.warning ? ' bg-waits' : ''}" type="button" data-bg="scale" data-v="${bgE(sc.recipe.id)}" data-box="${bgE(sc.box)}" title="${bgE(tip)}" aria-label="${bgE(tip)}">+1 <small>${bgE(sc.box)}</small></button>` : '';
  return `<div class="bg-head" data-row="${ri}"><b class="bg-head-name" title="${bgE(h.name)}">${bgE(h.name)}</b>`
    + (h.model ? `<span class="bg-head-model" title="${bgE(h.model)}">${bgE(h.model)}</span>` : '')
    + (lbs ? `<span class="bg-head-lbs">${lbs}</span>` : '')
    + (reps || figs || plus ? `<span class="bg-head-meta">${reps}${figs}${plus}</span>` : '') + '</div>';
}

/** THE PHONE'S LINE over each of the row's cells (the header column folded away): name · N of M serving · its load
 *  balancer(s). Text only — it is drawn by CSS from the cell's `data-label`. */
function bgHeadLine(h) {
  return [h.name, h.of ? `${h.up} of ${h.of} serving` : '', h.lbs.map((l) => l.name).join(', ')].filter(Boolean).join(' · ');
}

/** UNLOAD (operator 2026-12-05: "missing unload button and force unload (not waiting for requests to finish)"):
 *  Unload is the switch's ordinary Stop — a node on one box takes no new turn and lets the ones in flight finish first
 *  (cluster.py `plan_local` "finishing", up to the gateway's finishing limit); Force unload posts `force: true`, which
 *  cuts them now. A pair's Stop already comes down at once: no force to offer. While a node finishes, Unload is not
 *  offered again — Force stays. Nothing to unload (stopped, unknown, being removed): "". No dialog: the hover says it. */
function bgStopActs(s) {
  const ph = fbPhase(s, fbNow());
  if (ph.cls === 'stopped' || ph.cls === 'unknown' || s.removing_at) return '';
  const id = bgE(s.name);
  const no = s.can_stop === false ? ` disabled title="${bgE(s.stop_reason || '')}"` : '';
  const local = s.control === 'local';
  const finishing = (s.phase || {}).name === 'finishing';
  const n = typeof s.busy === 'number' ? s.busy : null;
  const turns = n == null ? 'the requests' : `the ${n}`;
  const unload = finishing ? `<span class="bg-finishing" title="${bgE(ph.text)}">finishing…</span>`
    : `<button class="bg-btn" type="button" data-bg="stop" data-v="${id}"${no || ` title="${bgE(local
      ? `Unload ${s.name}: new requests go elsewhere; ${n == null ? 'those' : n} in flight finish first`
      : `Unload ${s.name}: it stops at once`)}"`}>Unload</button>`;
  // a failed or stalled node serves nothing: nothing in flight to cut, Unload alone
  const force = local && ph.cls !== 'failed' && !['failed', 'stalled'].includes((s.phase || {}).name) ? `<button class="bg-btn bg-force" type="button" data-bg="force" data-v="${id}"${no || ` title="${bgE(
    `Force unload ${s.name}: cuts ${turns} in flight now`)}"`}>Force unload</button>` : '';
  return `<span class="bg-acts">${unload}${force}</span>`;
}

/** Whether server `s` is serving by the board's phase — the grid draws its engine card only then. */
function bgServing(s) {
  return fbPhase(s, fbNow()).cls === 'serving';
}

/** HOW FAR a loading server is, from its phase's own figures: done / total in its unit (bytes as GB) and the bar's
 *  fraction — "" when the phase states no total (no bar is drawn from a guess). */
function bgProgressHtml(s) {
  const p = s.phase || {};
  if (typeof p.done !== 'number' || typeof p.total !== 'number' || p.total <= 0) return '';
  const f = Math.min(1, Math.max(0, p.done / p.total));
  const gb = (v) => (v / 1e9).toFixed(1);
  const said = p.unit === 'bytes' ? `${gb(p.done)} / ${gb(p.total)} GB` : `${p.done} / ${p.total}${p.unit ? ` ${p.unit}` : ''}`;
  return `<div class="bg-progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(f * 100)}" aria-label="${bgE(said)}">`
    + `<i style="width:${(f * 100).toFixed(1)}%"></i></div><span class="bg-progress-said">${bgE(said)} · ${Math.round(f * 100)}%</span>`;
}

/** A server not answering yet: its name, its state in the board's words, Start — or Unload / Force unload. */
function bgServerPill(B, s) {
  const ph = fbPhase(s, fbNow());
  const can = s.can_stop !== false;
  const start = ph.cls === 'stopped' && !s.removing_at
    ? `<button class="bg-btn" type="button" data-bg="start" data-v="${bgE(s.name)}"${can ? '' : ` disabled title="${bgE(s.stop_reason || '')}"`}>Start</button>` : '';
  return `<div class="bg-pill bg-ph-${bgE(ph.mark)}"><i class="rr-dot rr-${bgE(ph.mark)}" aria-hidden="true"></i>`
    // with its reason drawn whole below, the line says the phase's word alone (not the reason twice)
    + `<b>${bgE(s.label || s.name)}</b><span class="bg-state" title="${bgE(ph.text)}">${bgE(ph.cls !== 'stopped' && (s.phase || {}).reason ? (s.phase.name || ph.word) : ph.text)}</span>`
    + start + bgStopActs(s)
    // a server on its way up or down says how and how far, whole, under its line (the state cell is one clipped line)
    + (ph.cls !== 'stopped' && (s.phase || {}).reason ? `<p class="bg-why${ph.cls === 'failed' ? ' bg-bad' : ''}">${bgE(s.phase.reason)}</p>` : '')
    + bgProgressHtml(s) + '</div>';
}

/* ── A SERVER ON ITS WAY UP (operator 2026-12-05: "improve loading model status, reuse left column in previous version
 *  we used to load … keep similar informations about loading model here too") ─────────────────────────────────────
 * The page's older column — the Recipe runner's rows and the selected server's card under them (recipe_runner.js
 * `rrRowHtml`, gateway.js `clusterStateRow` / `renderStartup` / `renderApplier`) — is where a loading server said what
 * it was doing: its state word, the step strip with the current step marked, the load passes, the head's own trail, the
 * failure whole with Retry. In the grid the same server was one line ("Not answering", Unload). This module is that
 * column's content, drawn in the server's cell from the SAME helpers: the board's half here (its phase as `fbPhase`
 * reads it, a provisioning job's own done / total, the failure reason, the board's Retry, `fbProvision` of its place),
 * the status view's half (`extra`: the strip, the facts, the trail, the clock) from gateway.js `gridLoadingHtml`, which
 * calls the panel's own builders. Nothing is computed twice and nothing is estimated: no count, no bar. */

/** The phases a cell draws as the loading module: anything on the way up, coming down, or failed on it — not serving,
 *  not stopped, not being removed (its pill counts that down). A provisioning job's phase (`done` present) always. */
function bgLoading(s) {
  const n = (s.phase || {}).name;
  if (!n || s.removing_at) return false;
  return !FB_ON.includes(n) && !FB_OFF.includes(n) && n !== 'unknown';
}

/** A provisioning job's count as words: "3.0 / 12.0 GiB" for bytes, else the count in its stated unit — null while it
 *  counts nothing (then no bar is drawn: never an invented share). */
function bgJobFigure(p) {
  const { done, total, unit } = p || {};
  if (typeof done !== 'number' || typeof total !== 'number' || !(total > 0)) return null;
  if (unit === 'bytes') return `${(done / 2 ** 30).toFixed(1)} / ${(total / 2 ** 30).toFixed(1)} GiB`;
  return `${done} / ${total}${unit ? ` ${unit}` : ''}`;
}

/** The bar: a job's done / total, or a start's own percent (`phase.percent`, the board's figure) — '' when neither. */
function bgLoadBar(s) {
  const p = s.phase || {};
  const fig = bgJobFigure(p);
  if (fig != null) {
    const pc = Math.round(Math.min(1, Math.max(0, p.done / p.total)) * 100);
    return `<div class="bg-load-bar"><progress value="${bgE(p.done)}" max="${bgE(p.total)}" aria-label="${bgE(`${p.name}: ${fig}`)}"></progress>`
      + `<span>${bgE(fig)} · ${pc}%</span></div>`;
  }
  if (p.name === 'starting' && typeof p.percent === 'number') {
    const pc = Math.round(Math.min(100, Math.max(0, p.percent)));
    return `<div class="bg-load-bar"><progress value="${pc}" max="100" aria-label="starting: ${pc}%"></progress><span>${pc}%</span></div>`;
  }
  return '';
}

/** What the server's place still needs first — `fbProvision` of its placement on its box (the board's words), or ''. */
function bgFirst(B, s) {
  const r = s.recipe ? fbRecipe(B, s.recipe) : null;
  const all = ((r && r.placements) || []).filter((p) => p.span === 1 && Array.isArray(p.boxes) && p.boxes[0] === s.boxes[0]);
  const place = all.find((p) => p.target === s.target) || all[0];
  return place ? fbProvision([place]).replace(/^ · /, '') : '';
}

/** THE LOADING MODULE of server `s` (bgLoading true): its name, its state word and how long it has been in it; the bar
 *  when something counts; its sentence, or a failure's reason whole; the status view's steps (`extra.body`); what it
 *  needs first; Retry (failed or stalled — the board's own POST …/retry) and Unload / Force unload. `extra` (gateway.js
 *  `gridLoadingHtml`): {since, limit, body, steps} — the elapsed time, the limit the gateway states, the panel's
 *  markup, whether it carries the head's own steps; null when the status view has none. */
function bgLoadingHtml(B, s, now, extra) {
  const ph = fbPhase(s, now);
  const p = s.phase || {};
  const x = extra || {};
  const bad = ph.cls === 'failed';
  const clock = x.since ? `<span class="bg-load-clock" title="${bgE(`in this state for ${x.since}${x.limit
    ? `; the gateway's limit for it is ${x.limit}` : ''}`)}">for ${bgE(x.since)}${x.limit ? ` · limit ${bgE(x.limit)}` : ''}</span>` : '';
  // the sentence: a job's or a wait's own words — a failure's reason is its own block below, never this clipped line.
  // A start whose head's own steps are drawn (`extra.steps`) says its step there: not twice.
  const said = !bad && ph.text && ph.text !== ph.word && !(x.steps && p.name === 'starting')
    ? `<p class="bg-load-said">${bgE(ph.text)}</p>` : '';
  const why = bad && p.reason ? `<p class="bg-load-why">${bgE(p.reason)}</p>` : '';
  const first = bgFirst(B, s);
  const no = s.can_stop === false ? ` disabled title="${bgE(s.stop_reason || '')}"` : '';
  const retry = bad ? `<button class="bg-btn bg-retry" type="button" data-bg="retry" data-v="${bgE(s.name)}"${no
    || ` title="${bgE(`Retry ${s.name}: ask it up again`)}"`}>Retry</button>` : '';
  return `<div class="bg-load bg-ph-${bgE(ph.mark)}">`
    + `<div class="bg-load-head"><i class="rr-dot rr-${bgE(ph.mark)}" aria-hidden="true"></i><b>${bgE(s.label || s.name)}</b>`
    + `<span class="bg-load-word">${bgE(ph.word)}</span>${clock}</div>`
    // a failure's reason right under the head: the one thing to read before acting on it
    + bgLoadBar(s) + said + why + (x.body || '')
    + (first ? `<p class="bg-load-first" title="what its place needs before it can run">${bgE(first)}</p>` : '')
    + `<div class="bg-load-acts">${retry}${bgStopActs(s)}</div></div>`;
}

/** Under an engine card in the grid: its name and Unload / Force unload, one slim line. */
function bgCardActs(s) {
  const acts = bgStopActs(s);
  return acts ? `<div class="bg-card-acts"><span>${bgE(s.label || s.name)}</span>${acts}</div>` : '';
}

/** A "+" cell: start row's recipe on this box. A busy place says so on hover (it waits for the box). */
function bgPlusHtml(r, place, box) {
  const label = r.name || r.model || r.id;
  const tip = place.warning ? `${label} on ${box} — waits for the box: ${place.warning}` : `Run ${label} on ${box}`;
  return `<button class="bg-plus${place.warning ? ' bg-waits' : ''}" type="button" data-bg="scale" data-v="${bgE(r.id)}" data-box="${bgE(box)}" title="${bgE(tip)}" aria-label="${bgE(tip)}">`
    + `${BG_PLUS}<span>Run here</span></button>`;
}

/** The last row's tile: open the modal of what can run on this box. */
function bgRunHtml(box) {
  return `<button class="bg-plus bg-run" type="button" data-bg="open" data-box="${bgE(box)}" aria-haspopup="dialog" aria-label="Run a recipe on ${bgE(box)}">`
    + `${BG_PLUS}<span>Run recipe</span></button>`;
}

/** The modal's body for `box`, filtered by `q` (every word in the recipe's name, model or id). */
function bgModalHtml(B, box, q) {
  const words = String(q || '').toLowerCase().split(/\s+/).filter(Boolean);
  const hit = (r) => words.every((w) => `${r.name || ''} ${r.model || ''} ${r.id}`.toLowerCase().includes(w));
  const { can, cannot } = bgRecipesFor(B, box);
  const item = ({ r, place }) => {
    const { why } = bgLbOf(B, r);
    const said = why || (place.warning ? `waits for the box — ${place.warning}` : `${fbTask(r.task)}${r.size_gib != null ? ` · ${r.size_gib} GiB` : ''}`);
    return `<li><button class="bg-item${place.warning ? ' bg-waits' : ''}" type="button" data-bg="run" data-v="${bgE(r.id)}" data-box="${bgE(box)}"${why ? ' disabled' : ''}>`
      + `<b>${bgE(r.name || r.id)}</b><span>${bgE(r.model || '')}</span><small title="${bgE(said)}">${bgE(said)}</small></button></li>`;
  };
  const shown = can.filter((x) => hit(x.r));
  const grey = cannot.filter((x) => hit(x.r));
  return (shown.length ? `<ul class="bg-list">${shown.map(item).join('')}</ul>` : `<p class="bg-empty">Nothing ${words.length ? 'matching ' : ''}can run on ${bgE(box)} now.</p>`)
    + (grey.length ? `<details class="bg-cannot"><summary>${grey.length} can't run on ${bgE(box)}</summary><ul class="bg-list">${grey.map(({ r, why }) =>
      `<li class="bg-cant"><b>${bgE(r.name || r.id)}</b><small>${bgE(why)}</small></li>`).join('')}</ul></details>` : '');
}

// ── the DOM half ─────────────────────────────────────────────────────────────────────────────────

const bgState = { box: null, q: '', busy: false };

function bgDialog() {
  let d = document.getElementById('bg-modal');
  if (d) return d;
  d = document.createElement('dialog');
  d.id = 'bg-modal';
  d.className = 'bg-modal';
  d.setAttribute('aria-labelledby', 'bg-modal-title');
  d.innerHTML = '<form method="dialog" class="bg-modal-head"><h2 id="bg-modal-title"></h2>'
    + '<button class="bg-close" value="close" aria-label="Close">×</button></form>'
    + '<input id="bg-q" class="bg-q" type="search" placeholder="Search recipes…" aria-label="Search recipes" autocomplete="off" spellcheck="false">'
    + '<div id="bg-modal-body" class="bg-modal-body" aria-live="polite"></div><p id="bg-modal-say" class="bg-say" role="status"></p>';
  document.body.appendChild(d);
  d.addEventListener('click', (e) => {
    if (e.target === d) { d.close(); return; }             // a click on the backdrop closes it
    const t = e.target.closest('[data-bg]');
    if (t) bgAct(t.dataset.bg, t.dataset);
  });
  d.addEventListener('close', () => { bgState.box = null; });
  d.querySelector('#bg-q').addEventListener('input', (e) => { bgState.q = e.target.value; bgModalPaint(); });
  return d;
}

function bgModalPaint() {
  const d = document.getElementById('bg-modal');
  if (!d || !bgState.box) return;
  const B = fbState.B;
  d.querySelector('#bg-modal-title').textContent = `Run a recipe on ${bgState.box}`;
  d.querySelector('#bg-modal-body').innerHTML = B ? bgModalHtml(B, bgState.box, bgState.q)
    : `<p class="bg-empty">${bgE(fbState.error ? `Can't read the fleet: ${fbState.error}` : 'reading the fleet…')}</p>`;
}

/** Start recipe `id` on `box` (the modal's item, or a row's "+"). */
function bgStart(id, box) {
  const B = fbState.B;
  const r = B && fbRecipe(B, id);
  const place = r && bgPlace(r, box);
  if (!place) return fbSay(`${id} has no place on ${box} now`, true);
  const { body, why } = bgStartBody(B, r, place);
  if (!body) return fbSay(why, true);
  bgState.busy = true;
  return fbSend('POST', '/lb/servers', body, (j) => `Starting ${((j && j.servers) || []).map((x) => x.server).join(', ')} on ${box}`)
    .then((j) => {
      bgState.busy = false;
      const d = document.getElementById('bg-modal');
      if (j && d && d.open) d.close();
      if (typeof renderStatus === 'function' && typeof lastStatus !== 'undefined' && lastStatus) renderStatus(lastStatus);
    });
}

function bgAct(act, d) {
  if (act === 'open') {
    bgState.box = d.box; bgState.q = '';
    const dlg = bgDialog();
    dlg.querySelector('#bg-q').value = '';
    bgModalPaint();
    if (!dlg.open) dlg.showModal();
    dlg.querySelector('#bg-q').focus();
    return undefined;
  }
  if (act === 'run' || act === 'scale') return bgState.busy ? undefined : bgStart(d.v, d.box);
  const srv = `/lb/servers/${encodeURIComponent(d.v)}`;
  if (act === 'start') return fbSend('POST', srv, { enabled: true }, `${d.v} starting`);
  // the board's own retry (fleet_board.js `fbAct` 'retry': POST /lb/servers/<name>/retry) — one write, not a second copy
  if (act === 'retry') return fbAct('retry', { id: d.v });
  if (act === 'stop') return fbSend('POST', srv, { enabled: false }, `${d.v} unloading · requests in flight finish first`);
  if (act === 'force') return fbSend('POST', srv, { enabled: false, force: true }, `${d.v} unloading now · requests in flight cut`);
  return undefined;
}

(() => {
  const host = typeof document !== 'undefined' && document.getElementById ? document.getElementById('lb-backends') : null;
  if (!host || !host.addEventListener) return;
  host.addEventListener('click', (e) => {
    const t = e.target.closest('[data-bg]');
    if (t && !t.disabled) bgAct(t.dataset.bg, t.dataset);
  });
})();
