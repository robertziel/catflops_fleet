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
 *   VERSIONS  a recipe may launch several weights (the original, an uncensored edit: lb/vllm_lb/recipes.py). The modal
 *             and the grid list it ONCE: one row, its version chosen in the row's head (`bgVersionOf`: this browser's
 *             choice, no request; operator, 2026-12-16: "can't we simply add type select in left column? Instead of
 *             duplicating rows"). Its server on a box is ONE, its model file swapped at the same settings: stopped, its
 *             Start loads the chosen version; up, "Switch to …" unloads it and loads that one (`bgSwitchHtml`).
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

/** The fold chevron: down while the row is open, turned to point right while it is folded (box_grid.css). */
const BG_FOLD_CHEV = '<svg class="bg-fold-chev" viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M3 6l5 5 5-5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';

/** The grip: six dots, drawn. */
const BG_GRIP = '<svg class="bg-grip-mark" viewBox="0 0 12 16" aria-hidden="true" focusable="false">'
  + [3, 8, 13].map((y) => `<circle cx="3.5" cy="${y}" r="1.4"/><circle cx="8.5" cy="${y}" r="1.4"/>`).join('') + '</svg>';

/** The recipe a model id is launched by, whichever version of it that is — its own id where the board says no other. */
const bgBase = (B, id) => { const r = B && id ? fbRecipe(B, id) : null; return (r && r.recipe) || id; };

/** A server's row key: its recipe (every version's the same), else its own name (one written by hand is one of a kind). */
const bgKey = (s, B) => (s.recipe ? `r:${bgBase(B, s.recipe)}` : `s:${s.name}`);

/** This browser's version of each recipe's row (localStorage `lb.gridVersion`: {recipe: model id}), kept as the folds
 *  are (bgKept): a browser that keeps nothing keeps it for the visit. */
const BG_VERSION_KEY = 'lb.gridVersion';
const bgVersionStore = {
  visit: {},
  read() {
    try {
      const v = typeof localStorage !== 'undefined' ? JSON.parse(localStorage.getItem(BG_VERSION_KEY) || '{}') : {};
      return v && typeof v === 'object' && !Array.isArray(v) ? v : {};
    } catch (e) { return {}; }
  },
  get(base) { return base in this.visit ? this.visit[base] : this.read()[base]; },
  set(base, id) {
    this.visit[base] = id;
    try { localStorage.setItem(BG_VERSION_KEY, JSON.stringify(Object.assign(this.read(), { [base]: id }))); } catch (e) { /* the visit's */ }
  },
};

/** THE VERSION A RECIPE'S ROW SHOWS: the operator's choice (`chosen`) while the recipe has it; nobody chose: the first
 *  one that is up anywhere, else one whose server is not simply stopped (failed, not answering: what the operator must
 *  see), else the first one a server has, else the recipe's own. Pure. */
function bgVersionOf(B, base, chosen) {
  const own = fbRecipe(B, base);
  const ids = own ? fbVersions(B, own).map((v) => v.id) : [base];
  if (ids.includes(chosen)) return chosen;
  const has = (test) => ids.find((id) => bgServers(B).some((s) => s.recipe === id && test(s)));
  return has((s) => !BG_DOWN.includes((s.phase || {}).name)) || has((s) => !BG_STOPPED.includes((s.phase || {}).name)) || has(() => true) || base;
}

/** THE PHASES OF A STOPPED SERVER: switched off, or its box powered off. */
const BG_STOPPED = ['off', 'box off'];
/** THE PHASES OF A SERVER THAT IS NOT UP, nor on its way. */
const BG_DOWN = ['off', 'box off', 'idle', 'failed', 'stalled', 'unknown'];

/** Is a version switch of `s` under way (one that failed is not)? */
const bgSwitching = (s) => !!(s.switching && !s.switching.error);

/** ONE ROW OPEN AT A TIME (operator 2026-12-16: "make only one details open one row at a time, not open rows show only
 *  basic graphs and details in fixed height to make dashboard table more compact"): the open row's cells carry every
 *  detail; every other row is COMPACT — each cell one fixed height (box_grid.css `--bg-compact-h`): its server's head,
 *  its speed graphs, a switch under way. `open`: the row key this browser keeps open (`bgOpenStore`), or null. Pure. */
function bgFolded(open, key) {
  return key !== open;
}

/** A value this browser keeps (localStorage `name`), read through `ok` — a browser that keeps nothing keeps it for the
 *  visit (the same rule as the dock's fold, fleet_board.js `fbDockStore`). */
function bgKept(name, ok, none) {
  return {
    visit: undefined,
    get() {
      if (this.visit !== undefined) return this.visit;
      try {
        const v = typeof localStorage !== 'undefined' ? JSON.parse(localStorage.getItem(name) || 'null') : null;
        return ok(v) ? v : none;
      } catch (e) { return none; }
    },
    set(v) {
      this.visit = v;
      try { localStorage.setItem(name, JSON.stringify(v)); } catch (e) { /* the visit's */ }
    },
  };
}

/** The open row's key (localStorage `lb.gridOpen`); null: every row compact. */
const BG_OPEN_KEY = 'lb.gridOpen';
const bgOpenStore = bgKept(BG_OPEN_KEY, (v) => typeof v === 'string', null);

/** THE ORDER OF THE ROWS (operator 2026-12-16: "make rows draggable by user instead of setting up automatically order"):
 *  the row keys as the operator dragged them (localStorage `lb.gridOrder`). Never sorted by what runs: a row stays
 *  where the operator put it whatever starts or stops. */
const BG_ORDER_KEY = 'lb.gridOrder';
const bgOrderStore = bgKept(BG_ORDER_KEY, (v) => Array.isArray(v) && v.every((x) => typeof x === 'string'), []);

/** `rows` in the operator's order: the ones it names first, as it names them; any other where the fleet lists it,
 *  after them (a new recipe joins at the end). Pure but for the store. */
function bgOrdered(rows) {
  const at = new Map(bgOrderStore.get().map((k, i) => [k, i]));
  return rows.map((r, i) => [r, at.has(r.key) ? at.get(r.key) : at.size + i]).sort((a, b) => a[1] - b[1]).map((x) => x[0]);
}

/** Row `key` moved to place `to` among `keys` (the rows as drawn). Pure. */
function bgMoved(keys, key, to) {
  const rest = keys.filter((k) => k !== key);
  const at = Math.max(0, Math.min(rest.length, to));
  return [...rest.slice(0, at), key, ...rest.slice(at)];
}

/** The stored order with the drawn rows' new order MERGED in: `drawn` (the rows as drawn now) take, in their new
 *  order, the places they hold in `stored` (a drawn row the list does not name yet goes after it); a key of a row not
 *  drawn now (another box set, a recipe not on the board at the moment) keeps its place. Pure. */
function bgMerged(stored, drawn, next) {
  const full = [...stored.filter((k, i) => stored.indexOf(k) === i), ...drawn.filter((k) => !stored.includes(k))];
  const at = new Set(drawn);
  const order = next.slice();
  return full.map((k) => (at.has(k) ? order.shift() : k));
}

/** Draw the grid again from the last status (a row opened, moved). */
function bgRepaint() {
  if (typeof renderStatus === 'function' && typeof lastStatus !== 'undefined' && lastStatus) renderStatus(lastStatus);
}

/** The row key of a cell: its `data-cell` is "<row key>|<box>" — a key may hold a '|', a box name does not. */
function bgCellKey(cell) {
  const id = String((cell && cell.dataset && cell.dataset.cell) || '');
  const i = id.lastIndexOf('|');
  return i < 0 ? id : id.slice(0, i);
}

/** A name as a selector's quoted value. */
const bgQ = (name) => ((typeof CSS !== 'undefined' && CSS.escape) ? CSS.escape(name) : String(name).replace(/"/g, '\\"'));

/** The open/close button's words: its hover says what a press does, its label never changes (the state is
 *  `aria-expanded`'s — a label that flips with it reads twice to a screen reader). */
function bgFoldSync(btn, shut) {
  btn.setAttribute('aria-expanded', shut ? 'false' : 'true');
  const nm = btn.dataset && btn.dataset.bgName;
  if (nm && btn.setAttribute) btn.setAttribute('title', shut ? `show ${nm}'s details (the open row closes)` : `${nm} back to its compact line`);
}

/** THE CHEVRON'S CLICK (or a click on a compact cell): row `key` open, every other compact — or, open already, every
 *  row compact. Applied at once to the heads, bars and cells drawn; the next paint draws the same from the store.
 *  `anchor`: the element that was clicked — it stays where it was on the screen (the row that closes above it shrinks
 *  the page under it), measured before and put back in the same frame, once more after the frame's clip sync. The
 *  settings editor of a row that goes compact is closed: a compact cell clips it. */
function bgOpenRow(key, host, anchor) {
  const open = bgOpenStore.get() === key ? null : key;
  bgOpenStore.set(open);
  if (host) {
    const top = anchor && anchor.getBoundingClientRect ? anchor.getBoundingClientRect().top : null;
    host.querySelectorAll('.bg-head[data-k]').forEach((h) => {
      const shut = h.dataset.k !== open;
      h.classList.toggle('bg-head-folded', shut);
      const btn = h.querySelector('[data-bg-fold]');
      if (btn) bgFoldSync(btn, shut);
      host.querySelectorAll(`.bg-cell[data-row="${h.dataset.row}"]`).forEach((c) => c.classList.toggle('bg-folded', shut));
    });
    host.querySelectorAll('.bg-rowbar[data-k]').forEach((bar) => {
      const shut = bar.dataset.k !== open;
      bar.classList.toggle('bg-rowbar-folded', shut);
      const btn = bar.querySelector('[data-bg-fold]');
      if (btn) bgFoldSync(btn, shut);
    });
    const sc = bgState.settings ? bgSettingsCell(bgState.settings) : null;
    if (sc && sc.classList.contains('bg-folded')) { bgState.settings = null; if (typeof bgSettingsMount === 'function') bgSettingsMount(); }
    if (top !== null && typeof window !== 'undefined' && window.scrollBy) {
      const hold = () => {
        if (anchor.isConnected === false) return;
        const d = anchor.getBoundingClientRect().top - top;
        if (Math.abs(d) >= 1) window.scrollBy(0, d);
      };
      hold();
      if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => requestAnimationFrame(hold));
    }
  }
  return open;
}

/** The fold chevron's click (kept under its old name: the chevron is the row's open/close). */
function bgFoldToggle(btn, host) {
  return bgOpenRow(btn.dataset.bgFold, host, btn) !== btn.dataset.bgFold;
}

/** A line said to a screen reader (a polite live region beside the grid, made once). */
function bgAnnounce(host, text) {
  if (!host || !host.parentNode || typeof document === 'undefined' || !document.createElement) return;
  let live = host.parentNode.querySelector ? host.parentNode.querySelector(':scope > .bg-live') : null;
  if (!live) {
    live = document.createElement('div');
    live.className = 'bg-live';
    live.setAttribute('role', 'status');
    live.setAttribute('aria-live', 'polite');
    host.parentNode.insertBefore(live, host.nextSibling);
  }
  live.textContent = text;
}

/** Row `key` moved by `by` places (the arrow keys, the bar's buttons) or to before / after row `target` (a drop): kept
 *  (merged into the stored order, bgMerged), drawn, and said. */
function bgMoveRow(host, key, by, target, after) {
  const heads = [...host.querySelectorAll('.bg-heads .bg-head[data-k]')];
  const keys = heads.map((h) => h.dataset.k);
  const from = keys.indexOf(key);
  if (from < 0) return keys;
  let to = from + (by || 0);
  if (target !== undefined) {
    const rest = keys.filter((k) => k !== key);
    to = rest.indexOf(target) + (after ? 1 : 0);
  }
  const next = bgMoved(keys, key, to);
  bgOrderStore.set(bgMerged(bgOrderStore.get(), keys, next));
  bgRepaint();
  const at = next.indexOf(key);
  if (at !== from) {
    const nm = heads[from].querySelector ? heads[from].querySelector('.bg-head-name') : null;
    bgAnnounce(host, `${(nm && nm.textContent) || key} moved to ${at + 1} of ${next.length}`);
  }
  return next;
}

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
    const key = bgKey(s, B);
    if (!boxes.includes(s.boxes[0]) || out.some((r) => r.key === key)) return;
    const base = s.recipe ? bgBase(B, s.recipe) : null;
    const r = base ? fbRecipe(B, base) : null;
    const chosen = base ? bgVersionStore.get(base) : undefined;
    const recipe = base ? bgVersionOf(B, base, chosen) : null;
    // `chosen`: the operator picked this version — only then does a stopped server of another one take it at its Start
    out.push({ key, base, recipe, chosen: !!recipe && recipe === chosen, label: (r && (r.name || r.model)) || s.model || s.name });
  });
  return bgOrdered(out);                 // the operator's order (bgOrderStore), never what runs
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

/** WHETHER ROW `row` RUNS ANYWHERE (operator 2026-12-05: "`Run here` replace with `scale` since it's in row that already
 *  runs server?"): at least one of its servers — on any box the document names, not only the grid's columns — is up or
 *  on its way up (serving, starting, waiting for its box, provisioning). Stopped, idle, failed, stalled or being removed
 *  do not count: a "+" beside only those starts the model afresh, it scales nothing. Read from the document's phases
 *  alone (the same names fleet_board.js draws by), nothing guessed. */
function bgRowLive(B, row) {
  // the pill's own "on or on its way" (fleet_board.js fbLive), never a list of what is not: an unknown phase or a box
  // powered off does not make the row's "+" say Scale
  const now = fbNow();
  return fbServers(B).some((s) => bgKey(s, B) === row.key && fbLive(s, now));
}

const bgAtRest = (s) => BG_STOPPED.includes((s.phase || {}).name) && !s.switching;      // off, and no switch to speak of

/** THE ONE SERVER a row has on `box` — a recipe's versions are one server whose model file is swapped, at the same
 *  settings (operator, 2026-12-16: "settings should be unified, we just swap model file"): the one that is up (the
 *  chosen version's first), else one in trouble, else the first listed; null when the box has none. */
function bgBoxServer(B, row, box) {
  const here = bgServers(B).filter((x) => x.boxes[0] === box && bgKey(x, B) === row.key);
  const up = here.filter((x) => !BG_DOWN.includes((x.phase || {}).name));
  const ill = here.filter((x) => !bgAtRest(x));
  const first = (list) => list.find((x) => x.recipe === row.recipe) || list[0];
  const asked = ill.find((x) => x.name === bgState.shown[`${row.key} ${box}`]);      // a line of `bgOthersHtml` clicked
  if (asked) return asked;
  return first(up) || first(ill) || here.find((x) => !x.removing_at) || here[0] || null;
}

/** Any other server of the row on `box` that is not simply stopped (two were started there): one line each. */
function bgOthers(B, row, box) {
  const s = bgBoxServer(B, row, box);
  return bgServers(B).filter((x) => x !== s && x.boxes[0] === box && bgKey(x, B) === row.key && !bgAtRest(x));
}

/** Those lines: "Original running · qwen4-tf" — a click shows that server, its card and its buttons, in the cell. */
function bgOthersHtml(B, row, box) {
  return bgOthers(B, row, box).map((s) => {
    const r = fbRecipe(B, s.recipe);
    const words = `${(r && r.version) || s.recipe} ${fbPhase(s, fbNow()).word}`;
    return `<button class="bg-other" type="button" data-bg="showserver" data-k="${bgE(`${row.key} ${box}`)}" data-v="${bgE(s.name)}" title="${bgE(`show ${s.name}`)}">`
      + `<i class="rr-dot rr-${bgE(fbPhase(s, fbNow()).mark)}" aria-hidden="true"></i>${bgE(words)} · ${bgE(s.label || s.name)}</button>`;
  }).join('');
}

/** THE SWITCH of a cell whose server is up as another version than the one chosen (`takes`): one click unloads it and
 *  loads the chosen one in its place (servers_api.py `version`, restart) — never a second model on top of it. Under way:
 *  its step; stopped half way: why. */
function bgSwitchHtml(B, s, takes, chosen) {
  const sw = s.switching;
  if (sw) {
    if (sw.error) return `<p class="bg-switch bg-bad">${bgE(sw.error)}</p>`;
    // the operator changed their mind: the version now chosen takes the place of the one on its way
    const back = chosen && chosen !== sw.model ? fbRecipe(B, chosen) : null;
    return `<div class="bg-switch"><span${sw.waiting ? ` title="${bgE(sw.waiting)}"` : ''}><i class="rr-dot rr-spin" aria-hidden="true"></i>${bgE(sw.step === 'start' ? `unloaded · ${sw.waiting ? 'waiting to load' : 'loading'} ${sw.version}` : `unloading · ${sw.version} next`)}</span>`
      + (back ? `<button class="bg-btn" type="button" data-bg="switch" data-v="${bgE(s.name)}" data-m="${bgE(back.id)}" title="${bgE(`load ${back.version} (${back.file}) instead of ${sw.version}`)}">Switch to ${bgE(back.version)}</button>` : '')
      // it may wait for as long as its box does not answer: the way out
      + `<button class="bg-btn" type="button" data-bg="cancelswitch" data-v="${bgE(s.name)}" title="${bgE(`${s.name} stays unloaded`)}">Cancel</button>`
      + (sw.waiting ? `<p class="bg-why">${bgE(sw.waiting)}</p>` : '') + '</div>';
  }
  const to = takes ? fbRecipe(B, takes) : null;
  if (!to || s.removing_at || BG_STOPPED.includes((s.phase || {}).name)) return '';
  const own = fbRecipe(B, s.recipe) || {};
  const n = typeof s.busy === 'number' && s.busy > 0 ? `, the ${s.busy} in flight finish first` : '';
  return `<div class="bg-switch"><span>${bgE(`${own.version || s.recipe} ${fbPhase(s, fbNow()).word}`)}</span>`
    + `<button class="bg-btn" type="button" data-bg="switch" data-v="${bgE(s.name)}" data-m="${bgE(to.id)}"${s.can_stop === false ? ` disabled title="${bgE(s.stop_reason || '')}"`
      : ` title="${bgE(`unload ${s.name} (${own.version || s.recipe}${n}), then load ${to.version} (${to.file}) at the same settings`)}"`}>Switch to ${bgE(to.version)}</button></div>`;
}

/** THE CELL of row `row` under `box`: {kind: 'server', server} | {kind: 'plus', recipe, place, scale} | {kind: 'none', why}.
 *  `takes`: the version the operator chose, its server being another one — its Start or its switch loads it. `other`: not
 *  the version shown, and nobody chose: said, and started as what it is.
 *  `scale`: the row already runs elsewhere (bgRowLive) — the "+" says Scale, else Run here. */
function bgCell(B, row, box) {
  const s = bgBoxServer(B, row, box);
  if (s) {
    const differs = !!row.recipe && s.recipe !== row.recipe;
    return { kind: 'server', server: s, takes: differs && row.chosen ? row.recipe : null, other: differs && !row.chosen };
  }
  const r = row.recipe ? fbRecipe(B, row.recipe) : null;
  if (!r) return { kind: 'none', why: 'a server written by hand: started from its own entry' };
  const place = bgPlace(r, box);
  if (place && r.lit !== false) return { kind: 'plus', recipe: r, place, scale: bgRowLive(B, row) };
  return { kind: 'none', why: bgWhyNot(r, box) || r.reason || `${r.name || r.id} has no place on ${box}` };
}

/** THE SERVER A START OF RECIPE `r` ON `box` SWAPS ITS VERSION INTO, or null: the recipe's server there runs (or last
 *  ran) another version, and this one's files are ready. One whose files must be fetched first is its own start. */
function bgSwapOf(B, r, box, place) {
  if (!r || fbVersions(B, r).length < 2) return null;     // files to fetch: the switch fetches them first
  const s = bgBoxServer(B, { key: `r:${bgBase(B, r.id)}`, recipe: r.id }, box);
  return s && s.recipe !== r.id && !s.removing_at ? s : null;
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

/** The name every version of recipe `r` goes by: its own model's row's. */
const bgRecipeName = (B, r) => { const own = fbVersions(B, r)[0] || r; return own.name || own.id; };

/** THE MODAL'S ITEMS, one per recipe: `rows` (bgRecipesFor's `can` or `cannot`) grouped by the recipe they are versions
 *  of, in order — [{key, rows}]. */
function bgByRecipe(rows) {
  const out = [];
  rows.forEach((x) => {
    const key = x.r.recipe == null ? x.r.id : x.r.recipe;
    const at = out.find((g) => g.key === key);
    if (at) at.rows.push(x); else out.push({ key, rows: [x] });
  });
  return out;
}

/** A VERSION SWITCH: a button per version of `r`, `r`'s own pressed, `act`'s attributes on each (`attrs(v)`); '' for a
 *  recipe of one model. `off(v)`: why version `v` cannot be chosen, '' when it can — its hover title. */
function bgVersionSwitch(B, r, attrs, off) {
  const vs = fbVersions(B, r);
  if (vs.length < 2) return '';
  return `<span class="fb-seg bg-versions" role="group" aria-label="Version">${vs.map((v) => {
    const why = v.id === r.id ? '' : off(v);
    return `<button type="button" ${attrs(v)} aria-pressed="${v.id === r.id}" title="${bgE(why || v.file || '')}"${why ? ' disabled' : ''}>${bgE(v.version)}</button>`;
  }).join('')}</span>`;
}

/** The load balancer a start of recipe `r` answers on: the default of its task — or null with why (no stand-in). */
function bgLbOf(B, r) {
  // THE ONE ITS RECIPE ANSWERS BEHIND already (one recipe, one load balancer), else its task's default
  const mine = fbServers(B).find((s) => s.recipe && s.load_balancer && bgBase(B, s.recipe) === bgBase(B, r.id));
  if (mine) return { lb: mine.load_balancer, why: '' };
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
 *                  whole, a missing one as zero: neither is said); a DECISION row has `rpm` (requests a minute,
 *                  `throughput.decision`) in place of tok/s. null when none is serving and live;
 *    defaults      per load balancer it answers on (the board's `load_balancers[].default_model`, lb default_model.py):
 *                  whether THIS row's model is that load balancer's tagged default (`tagged`), and what a request naming
 *                  no model reaches there now (`model`, `reason`: tagged | substitute | rule) — the row head's
 *                  "Make default" / "Default ★" control. `mid`: the model id a tag names (its servers' `model_id`).
 *    scale         the "+1": the first free place the DOCUMENT states for the row's recipe in column order — the same
 *                  place the row's own "+" cell offers (a free one before one that waits for its box) — else null.
 *                  No placement is worked out here.
 *  `B` null (the board not read yet): the row key's name alone, nothing stood in. `backends`: /lb/status `backends`. */
function bgRowHead(B, row, boxes, backends) {
  const name0 = row.label || String(row.key || '').slice(2);
  if (!B) return { name: name0, model: '', lbs: [], unrouted: 0, up: 0, of: 0, figs: null, scale: null, defaults: [], mid: '' };
  const rs = boxes.flatMap((box) => [bgBoxServer(B, row, box), ...bgOthers(B, row, box)]).filter(Boolean);
  // what is said of a MODEL (its load balancers' windows, the default tag) is the shown version's: none has it, not said
  const own = row.recipe ? rs.filter((s) => s.recipe === row.recipe) : rs;
  const said = own.length ? own : rs;
  const all = bgServers(B).filter((s) => bgKey(s, B) === row.key && boxes.includes(s.boxes[0]));
  const r = row.recipe ? fbRecipe(B, row.recipe) : null;
  const model = (r && r.model) || (rs[0] && rs[0].model) || '';
  const lbs = [];
  said.forEach((s) => {
    if (!s.load_balancer || lbs.some((l) => l.name === s.load_balancer)) return;
    const l = fbLbs(B).find((x) => x.name === s.load_balancer);
    // THIS ROW'S WINDOW ON THAT LOAD BALANCER (lb_window.py: per load balancer AND model — a row is one model): the
    // (load balancer, model)'s, as its servers' views carry it (`window.model_window`); null = none established
    const mw = (own.map((x) => x.window).find((w) => w && w.load_balancer === s.load_balancer && w.model_window) || {}).model_window || null;
    lbs.push(l ? { name: l.name, task: l.task || null, default: !!l.default, port: l.endpoint && l.endpoint.port != null ? l.endpoint.port : null, known: true, col: fbLbCol(B, l.name),
      ctx: mw && typeof mw.context_length === 'number' ? mw.context_length : null,
      ctxBy: mw ? mw.server || null : null, ctxWhy: mw ? mw.why || '' : '', ctxPending: !!(mw && mw.pending),
      ctxModel: mw ? mw.model || null : null, ctxMax: mw && typeof mw.max === 'number' ? mw.max : null, ctxErr: mw ? mw.records_error || '' : '' }
      : { name: s.load_balancer, task: null, default: false, port: null, known: false, col: 'var(--ink-faint)', ctx: null, ctxBy: null, ctxWhy: '', ctxPending: false, ctxModel: null, ctxMax: null, ctxErr: '' });
  });
  const serving = rs.filter((s) => FB_ON.includes((s.phase || {}).name));
  const live = serving.map((s) => ({ s, b: (Array.isArray(backends) ? backends : []).find((x) => x.server === s.name && x.live) }))
    .filter((x) => x.b);
  // A DECISION server generates no text: its figure is requests a minute (`throughput.decision`), never tok/s
  const task = (r && r.task) || (rs[0] && rs[0].task) || null;
  const rate = task === 'decision'
    ? { rpm: live.every((x) => typeof ((x.b.throughput || {}).decision || {}).requests_per_min === 'number')
      ? Math.round(live.reduce((a, x) => a + x.b.throughput.decision.requests_per_min, 0) * 10) / 10 : null }
    : { tps: live.every((x) => typeof x.b.tokens_per_s === 'number') ? Math.round(live.reduce((a, x) => a + x.b.tokens_per_s, 0) * 10) / 10 : null };
  const figs = live.length ? Object.assign({
    inflight: live.reduce((a, x) => a + (Number(x.b.inflight) || 0), 0),
    seats: live.reduce((a, x) => a + (Number(x.s.seats) || 0), 0),
    live: live.length,
  }, rate) : null;
  const plus = boxes.map((box) => ({ box, c: bgCell(B, row, box) })).filter((x) => x.c.kind === 'plus');
  const pick = plus.find((x) => !x.c.place.warning) || plus[0];
  // a recipe's row is called by the recipe; a server written by hand by its own name (its row label is its model)
  // — and every version of it by the recipe's one name, its version and its weights' file said beside it
  const name = r ? bgRecipeName(B, r) : (rs[0] && (rs[0].label || rs[0].name)) || name0;
  const mids = [...new Set(own.map((s) => s.model_id).filter(Boolean))];
  // THE TAG is matched BY SERVER (`tag_servers`: the gateway's own name resolution — a tag by served name, ref or id),
  // never by comparing strings here; a tag no attached server serves or can run is an ORPHAN (a removed model)
  const defaults = lbs.filter((l) => l.known).map((l) => {
    const dm = (fbLbs(B).find((x) => x.name === l.name) || {}).default_model || null;
    const on = (dm && Array.isArray(dm.tag_servers)) ? dm.tag_servers : [];
    return dm ? { lb: l.name, tag: dm.tag, tagged: !!dm.tag && own.some((s) => on.includes(s.name)),
      orphan: !!dm.tag && on.length === 0, model: dm.model, reason: dm.reason,
      loose: dm.loose !== false, error: dm.error || '' } : null;
  }).filter(Boolean);
  // ITS VERSIONS, the one shown pressed, each with how many of its servers serve on these boxes, and the state of one
  // that is neither serving nor simply stopped (its dot)
  const markOf = (id) => { const s = all.find((x) => x.recipe === id && !BG_STOPPED.includes((x.phase || {}).name)); return s ? fbPhase(s, fbNow()).mark : ''; };
  const versions = !r ? [] : fbVersions(B, r).length < 2 ? [] : fbVersions(B, r).map((v) => ({ id: v.id, label: v.version, file: v.file || '', on: v.id === r.id,
    up: all.filter((s) => s.recipe === v.id && FB_ON.includes((s.phase || {}).name)).length }))
    .map((v) => Object.assign(v, { mark: v.up ? 'ok' : markOf(v.id) }));
  // the shown version can be drawn on no box: its cells would hold nothing, so they carry the select (narrow page)
  const nowhere = versions.length > 0 && boxes.every((box) => bgCell(B, row, box).kind === 'none');
  return { name, nowhere, version: (r && r.version) || '', versions, base: row.base || '', model: r && r.version && r.file ? r.file : model === name ? '' : model, defaults, mid: mids[0] || '',
    lbs, unrouted: all.filter((s) => !s.load_balancer).length, up: serving.length, of: rs.length, figs,
    scale: pick ? { recipe: pick.c.recipe, box: pick.box, place: pick.c.place, live: pick.c.scale } : null };
}

// ── markup (pure) ────────────────────────────────────────────────────────────────────────────────

/** A load balancer as the header says it: "chat · default · :8020" (the dot its colour on the board, fbLbCol). */
const bgLbWords = (l) => `${l.ctxErr ? 'windows file unreadable ⚠ · ' : ''}${l.name}${l.known ? '' : ' (not on the board)'}${l.default ? ' · default' : ''}${l.port != null ? ` · :${l.port}` : ''}${l.ctx != null ? ` · ${l.ctx.toLocaleString('en-US')} ctx${l.ctxPending ? ' (starting)' : ''}${l.ctxWhy && !l.ctxPending ? ' ⚠' : ''}` : l.known && l.task === 'chat' ? ' · no window yet' : ''}`;

/** THE DEFAULT-MODEL CONTROL of one load balancer in a row head (`d`: one of bgRowHead's `defaults`; `mid` the row's
 *  model id): "Default ★" where this row's model is the tag (a click clears it), "Make default" otherwise (a click tags
 *  it) — one click, no dialog, the hover title says what it does (operator 2026-12-05). A substitute is said in the
 *  title and the star's class: the tag stays, the request goes to the model named, until the tagged one is back. */
function bgDefaultHtml(d, mid) {
  if (!d) return '';
  // THE TAG FILE UNREADABLE: requests go by the loose order (said on every answer: `tag_unreadable`); the clear starts
  // a new file — the one write the gateway takes then
  if (d.error) {
    return `<button class="bg-btn bg-default bg-default-err" type="button" data-bg="undefault" data-lb="${bgE(d.lb)}" title="${bgE(
      `the default-model tag file cannot be read (${d.error}); requests naming no model go by ${d.lb}'s loose order${d.model ? ` (now ${d.model})` : ''} · click to clear it and start a new one`)}">tag file unreadable · clear</button>`;
  }
  // AN ORPHAN TAG (names nothing attached): offered for clearing on every row, so it never substitutes forever unseen
  const orphan = d.orphan ? `<button class="bg-btn bg-default bg-default-sub" type="button" data-bg="undefault" data-lb="${bgE(d.lb)}" title="${bgE(
    `the default of ${d.lb} is tagged ${d.tag}, which no server attached to it serves or can run — requests go to ${d.model || 'nothing'} (the first ready server of its loose order) · click to clear the tag`)}">tag ${bgE(d.tag)} · clear</button>` : '';
  if (!mid) return orphan;
  if (d.tagged) {
    const sub = d.reason === 'substitute';
    const tip = `the default model of load balancer ${d.lb}: requests naming no model (or "default") come here`
      + (sub ? ` — offline now, so they go to ${d.model || 'nothing'} (the first ready server of its loose order) until it is back` : '')
      + ' · click to clear the tag';
    return `<button class="bg-btn bg-default bg-default-on${sub ? ' bg-default-sub' : ''}" type="button" data-bg="undefault" data-lb="${bgE(d.lb)}" title="${bgE(tip)}">Default ★${sub ? ' <small>offline</small>' : ''}</button>`;
  }
  if (!d.loose) return orphan;
  const tip = `make this the default model of load balancer ${d.lb}: requests naming no model (or "default") come here while it serves`
    + (d.model ? ` · now: ${d.model}${d.tag ? ` (tagged ${d.tag}${d.reason === 'substitute' ? ', offline' : ''})` : ''}` : '');
  return `${orphan}<button class="bg-btn bg-default" type="button" data-bg="default" data-lb="${bgE(d.lb)}" data-v="${bgE(mid)}" title="${bgE(tip)}">Make default</button>`;
}

/** THE (LOAD BALANCER, MODEL)'s WINDOW CONTROL (lb_window.py, review 4): "window" on the row head of each chat load
 *  balancer the row answers on — open (`bgState.win`), a number field (at most the model's max, `ctxMax`) and Set: one
 *  admin POST (/lb/load-balancers/<lb>/window), the bar naming who is held out now. No dialog; the hover says it. */
function bgWindowHtml(l) {
  if (!l.known || l.task !== 'chat' || !l.ctxModel || l.ctxErr) return '';
  const key = `${l.name}\t${l.ctxModel}`;
  const now = l.ctx != null ? l.ctx.toLocaleString('en-US') : 'none';
  if (bgState.win !== key) {
    return `<button class="bg-btn bg-win" type="button" data-bg="winedit" data-lb="${bgE(l.name)}" data-m="${bgE(l.ctxModel)}" title="${bgE(
      `set load balancer ${l.name}'s context window for ${l.ctxModel} (now ${now}${l.ctxMax != null ? `; at most ${l.ctxMax.toLocaleString('en-US')}, its max_model_len` : ''}) — every server of it is held to it; those serving another are held out`)}">window</button>`;
  }
  return `<span class="bg-win-edit" data-lb="${bgE(l.name)}" data-m="${bgE(l.ctxModel)}"><input class="bg-win-n" type="number" min="1"${l.ctxMax != null ? ` max="${l.ctxMax}"` : ''} value="${l.ctx != null ? l.ctx : ''}" aria-label="${bgE(`${l.name} window for ${l.ctxModel}, tokens`)}">`
    + `<button class="bg-btn" type="button" data-bg="winset" data-lb="${bgE(l.name)}" data-m="${bgE(l.ctxModel)}"${l.ctxMax != null ? ` data-max="${l.ctxMax}"` : ''} title="${bgE(`set ${l.name}'s window for ${l.ctxModel} to this many tokens`)}">Set</button>`
    + `<button class="bg-btn" type="button" data-bg="winedit" data-lb="${bgE(l.name)}" data-m="${bgE(l.ctxModel)}" title="close">×</button></span>`;
}

/** Why `text` is no window to set for a model whose max is `max` ("" = it is one): said in the bar, nothing sent. */
function bgWindowCheck(text, max) {
  const n = Number(text);
  if (!Number.isInteger(n) || n <= 0) return 'the window is a positive whole number of tokens';
  if (typeof max === 'number' && n > max) return `${n.toLocaleString('en-US')} is above this model's max_model_len, ${max.toLocaleString('en-US')}`;
  return '';
}

/** What the bar says after a set: the window, and who is held out now (the answer's `held_out`). */
const bgWindowSaid = (d, n) => (j) => `${d.lb}: window for ${d.m} set to ${n.toLocaleString('en-US')}`
  + ((j && j.held_out && j.held_out.length) ? ` · held out now: ${j.held_out.map((x) => `${x.server} (${x.serves == null ? 'unknown' : x.serves.toLocaleString('en-US')})`).join(', ')}` : ' · nobody held out');

/** THE BOXES ROW'S HEAD (operator 2026-12-09: "Fill it: fleet totals (boxes on, memory used/total, W now)"): the
 *  fleet in three figures, off /lb/status — `boxes` (every box the fleet file declares) and `hardware` (each box's
 *  sample). A box is ON while its sample is live (not `stale`); a stale or unheard box adds no figure. Memory is the
 *  boxes on that state both used and total (MiB, as hw.py reads them through the box's memory model); the power is
 *  the recorder's latest averaged GPU draw summed over the boxes that report one — `watts_of` says how many, so a
 *  sum over fewer than the boxes on never reads as the fleet's. Nothing heard: nulls, drawn as "—", never a guess. */
function bgBoxesHead(s) {
  const boxes = (s && Array.isArray(s.boxes)) ? s.boxes : [];
  const hw = (s && s.hardware) || {};
  const num = (v) => typeof v === 'number' && Number.isFinite(v);
  const on = boxes.filter((b) => hw[b] && !hw[b].stale);
  const mem = on.filter((b) => num(hw[b].mem_used_mb) && num(hw[b].mem_total_mb));
  const watt = on.map((b) => ((hw[b].recorder || {}).figures || {}).gpu_power_w).filter(num);
  const gib = (k) => (mem.length ? Math.round(mem.reduce((a, b) => a + hw[b][k], 0) / 1024) : null);
  // THE FLEET'S WORK NOW: what the gateway measures on its live backends (/lb/status `backends`), summed. Requests in
  // flight of every live one; generated tok/s of the TEXT servers only (a decision server — the backend's `task` —
  // generates none: its figure is requests a minute) and only when every one of them reports it — a total with a
  // server missing is not a total.
  const live = (Array.isArray(s && s.backends) ? s.backends : []).filter((x) => x && x.live);
  const text = live.filter((x) => x.task !== 'decision');
  return { on: on.length, of: boxes.length, used_gib: gib('mem_used_mb'), total_gib: gib('mem_total_mb'),
    watts: watt.length ? Math.round(watt.reduce((a, w) => a + w, 0) * 10) / 10 : null, watts_of: watt.length,
    live: live.length, inflight: live.length ? live.reduce((a, x) => a + (Number(x.inflight) || 0), 0) : null,
    tok_s: text.length && text.every((x) => num(x.tokens_per_s)) ? Math.round(text.reduce((a, x) => a + x.tokens_per_s, 0) * 10) / 10 : null };
}

/** The BOXES head's html: its cap, then the three totals as a definition list (label over figure, like a tile). */
function bgBoxesHeadHtml(t) {
  const fig = (v) => (v == null ? '—' : v);
  const mem = t.used_gib == null ? '—' : `${t.used_gib}/${t.total_gib} GiB`;
  const w = t.watts == null ? '—' : `${Math.round(t.watts)} W`;
  const wOf = t.watts != null && t.watts_of < t.on ? `<span class="bg-ft-of">${t.watts_of} of ${t.on} boxes</span>` : '';
  const gen = t.tok_s == null ? '—' : `${Math.round(t.tok_s).toLocaleString('en-US')} tok/s`;
  const live = `measured by the gateway on the ${t.live} live ${t.live === 1 ? 'server' : 'servers'}`;
  return `<div class="bg-hcap bg-boxes-head">Boxes<dl class="bg-fleet-totals">`
    + `<div><dt title="${bgE(`generated tokens a second, ${live}; no total unless every text server reports it`)}">generating</dt><dd>${gen}</dd></div>`
    + `<div><dt title="${bgE(`requests in flight, ${live}`)}">in flight</dt><dd>${fig(t.inflight)}</dd></div>`
    + `<div><dt>boxes on</dt><dd>${fig(t.on)}/${fig(t.of)}</dd></div>`
    + `<div><dt>memory</dt><dd>${mem}</dd></div>`
    + `<div><dt title="the GPUs' averaged draw, summed over the boxes that report it">GPU power now</dt><dd>${w}</dd>${wOf}</div>`
    + '</dl></div>';
}

/** THE VERSION SELECT of a row (`h`: bgRowHead), a dot on each version that serves; '' for a recipe of one model. */
function bgRowVersions(h) {
  if (!(h.versions || []).length) return '';
  // `bg-versions-live`: a version not shown is up or in trouble — the select stays on a folded row (box_grid.css)
  return `<span class="fb-seg bg-versions${h.versions.some((v) => !v.on && v.mark) ? ' bg-versions-live' : ''}" role="group" aria-label="${bgE(`${h.name}: version shown`)}">${h.versions.map((v) =>
    `<button type="button" data-bg="rowversion" data-k="${bgE(h.base)}" data-v="${bgE(v.id)}" aria-pressed="${v.on}" title="${bgE(`${v.file}${v.up ? ` · ${v.up} serving` : ''}`)}">${v.mark ? `<i class="rr-dot rr-${bgE(v.mark)}" aria-hidden="true"></i>` : ''}${bgE(v.label)}</button>`).join('')}</span>`;
}

/** What a cell of the row shows over its server: the version select where the page is too narrow for the left column
 *  (box_grid.css `.bg-cell-versions`), then its switch (`bgSwitchHtml`) and any other server of the row up on that box (`bgOthersHtml`). */
const bgCellTop = (B, row, box, h, bar) => {
  const sel = h ? bgRowVersions(h) : '';
  const c = bgCell(B, row, box);
  return (bar || '') + (sel ? `<div class="bg-cell-versions">${sel}</div>` : '') + (c.kind === 'server' ? bgSwitchHtml(B, c.server, c.takes, row.chosen ? row.recipe : null) : '') + bgOthersHtml(B, row, box);
};

/** The open / close button of a row (its head's, and the narrow bar's): the label is fixed, `aria-expanded` is the state. */
function bgFoldBtn(name, key, shut, extra) {
  return `<button type="button" class="bg-fold" data-bg-fold="${bgE(key)}" aria-expanded="${shut ? 'false' : 'true'}" data-bg-name="${bgE(name)}"${extra || ''}`
    + ` title="${bgE(shut ? `show ${name}'s details (the open row closes)` : `${name} back to its compact line`)}" aria-label="${bgE(`details of ${name}`)}">${BG_FOLD_CHEV}</button>`;
}

/** The up / down arrows' drawing (the bar's move buttons). */
const BG_ARROW = (up) => `<svg class="bg-fold-chev" viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="${up ? 'M3 10l5-5 5 5' : 'M3 6l5 5 5-5'}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

/** THE NARROW BAR of row `ri` of `n` (the head column is hidden below 720 px of the Fleet section): what the cell's
 *  `data-label` line said, with the row's real controls — open / close, move up, move down. Drawn in the row's first
 *  cell (box_grid.css shows it only where the column is gone). `h`: bgRowHead; `fold`: {key, folded}. Move buttons at
 *  the ends stay focusable (`aria-disabled`): a focus never falls out of the row it moved. */
function bgRowBarHtml(h, fold, ri, n) {
  const nm = h.name;
  const mv = (by, end) => `<button type="button" class="bg-rowbar-mv" data-bg-move="${by}"${end ? ' aria-disabled="true"' : ''}`
    + ` title="${bgE(`move ${nm} ${by < 0 ? 'up' : 'down'} one row`)}" aria-label="${bgE(`move ${nm} ${by < 0 ? 'up' : 'down'}`)}">${BG_ARROW(by < 0)}</button>`;
  const line = bgHeadLine(h);
  const shut = !!fold.folded;
  return `<div class="bg-rowbar${shut ? ' bg-rowbar-folded' : ''}" data-k="${bgE(fold.key)}">${bgFoldBtn(nm, fold.key, shut)}`
    + `<span class="bg-rowbar-label" title="${bgE(line)}">${bgE(line)}</span>${mv(-1, ri === 0)}${mv(1, ri === n - 1)}</div>`;
}

/** THE HEADER'S MARKUP for row `ri` (`h`: bgRowHead). Figures only where measured; the +1 a plain button (no dialog).
 *  `fold` ({key, folded}): the row's fold chevron before its name — folded, the head keeps its name and figures and
 *  drops its load balancer pills and controls (box_grid.css). No `fold`: no chevron. */
function bgHeadHtml(h, ri, fold) {
  const lbs = h.lbs.map((l) => `<span class="bg-head-lb" title="${bgE(l.known ? `answers on load balancer ${l.name}${l.default
    ? ` — the default for ${fbTask(l.task)} requests` : ''}${l.port != null ? `, its own port ${l.port}` : ', no port of its own'}${l.ctx != null ? `; every server of this model on it runs a ${l.ctx.toLocaleString('en-US')}-token context window, ${l.ctxPending ? `held by ${l.ctxBy}, a start on its way up` : `as ${l.ctxBy} reports it`}${l.ctxWhy && !l.ctxPending ? ` — ${l.ctxWhy}` : ''}` : l.task === 'chat' ? `; no window yet: ${l.ctxWhy || 'nothing on it is live — the first to serve sets it'}` : ''}` : `load balancer ${l.name} is not on the board`)}">`
    + `<i class="bg-lb-dot" style="background:${bgE(l.col)}" aria-hidden="true"></i>${bgE(bgLbWords(l))}</span>`).join('')
    + (h.unrouted ? `<span class="bg-head-lb bg-head-none" title="a server on no load balancer takes no request">${h.unrouted} on no load balancer</span>` : '')
    + h.lbs.map(bgWindowHtml).join('')
    + (h.defaults || []).map((d) => bgDefaultHtml(d, h.mid)).join('');
  const reps = h.of ? `<span class="bg-head-reps${h.up ? '' : ' bg-head-zero'}" title="replicas serving, of this model's servers on these boxes">${h.up} of ${h.of} serving</span>` : '';
  const f = h.figs;
  const dec = f && 'rpm' in f;                     // a decision row: requests a minute, not generated tok/s
  const unit = dec ? 'req/min' : 'tok/s';
  const rate = dec ? f.rpm : (f || {}).tps;
  const figs = f ? `<span class="bg-head-figs" title="${bgE(`measured by the gateway on the ${f.live} serving ${f.live === 1 ? 'replica' : 'replicas'}${rate == null ? ` — ${unit} not reported by every one of them, so no total` : ''}`)}">`
    + `<b>${f.inflight}</b>${f.seats ? `/${f.seats}` : ''} in flight${rate != null ? ` · <b>${rate}</b> ${unit}` : ''}</span>` : '';
  const sc = h.scale;
  // the +1 says what it does as the row's "+" cell does (bgPlusTip): Scale while the row runs, else Run
  const tip = sc ? bgPlusTip(h.name, sc.box, sc.place, sc.live) : '';
  const plus = sc ? `<button class="bg-btn bg-head-plus${sc.place.warning ? ' bg-waits' : ''}" type="button" data-bg="scale" data-v="${bgE(sc.recipe.id)}" data-box="${bgE(sc.box)}" title="${bgE(tip)}" aria-label="${bgE(tip)}">+1 <small>${bgE(sc.box)}</small></button>` : '';
  const shut = !!(fold && fold.folded);
  const chev = fold ? bgFoldBtn(h.name, fold.key, shut, ` data-row="${ri}"`) : '';
  // THE GRIP: drag the row by it, or its arrow keys move it one place (kept in this browser, bgOrderStore)
  const grip = fold ? `<button type="button" class="bg-grip" data-bg-grip="${bgE(fold.key)}" title="${bgE(`drag to move ${h.name} · ↑ ↓ move it one row`)}" aria-label="${bgE(`move ${h.name}: arrow up or down`)}">${BG_GRIP}</button>` : '';
  return `<div class="bg-head${shut ? ' bg-head-folded' : ''}"${fold ? ` data-k="${bgE(fold.key)}"` : ''} data-row="${ri}"><span class="bg-head-top">${chev}<b class="bg-head-name" title="${bgE(h.name)}">${bgE(h.name)}</b>${grip}</span>`
    + bgRowVersions(h)
    + (h.model ? `<span class="bg-head-model" title="${bgE(h.model)}">${bgE(h.model)}</span>` : '')
    + (lbs ? `<span class="bg-head-lbs">${lbs}</span>` : '')
    + (reps || figs || plus ? `<span class="bg-head-meta">${reps}${figs}${plus}</span>` : '') + '</div>';
}

/** THE PHONE'S LINE over each of the row's cells (the header column folded away): name · N of M serving · its load
 *  balancer(s). Text only — it is drawn by CSS from the cell's `data-label`. */
function bgHeadLine(h) {
  return [h.version ? `${h.name} ${h.version}` : h.name, h.of ? `${h.up} of ${h.of} serving` : '', h.lbs.map((l) => l.name).join(', ')].filter(Boolean).join(' · ');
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

/** Whether server `s` serves a window other than its load balancer's (board `window.problem`, lb_window.py): live, but
 *  not routed to — the grid draws its pill with the reason, not an engine card that looks like it takes requests. */
const bgOffWindow = (s) => !!(s && s.window && s.window.problem);
/** Why stopped server `s` could not start at its (load balancer, model)'s window — its own window differs (board
 *  `window.fixed`, the refusal's words) or it cannot hold it (`window.unfit`) — "" when it
 *  could: said on its pill and as Start's hover hint before anyone presses it (the Start is refused 409 the same way). */
const bgUnfit = (s) => (s && s.window && (s.window.fixed || s.window.unfit)) || '';

/** LIVE OFF ITS (load balancer, model)'s WINDOW and this gateway's to start (not a broker's): "Restart at W", the
 *  operator's explicit choice — a plain Restart would bring it back at its own window, refused 409 the same way. */
function bgRestartAt(s) {
  const w = s.window || {};
  if (!bgOffWindow(s) || s.control === 'broker' || typeof w.context_length !== 'number' || w.unfit) return '';
  const n = w.context_length.toLocaleString('en-US');
  return `<button class="bg-btn" type="button" data-bg="restartat" data-v="${bgE(s.name)}" data-w="${w.context_length}" title="${bgE(`restart ${s.name} with max_model_len ${n}, the window ${w.established_by || 'its load balancer'} established for this model — it drains, then comes back at ${n}; its stored settings become ${n}`)}">Restart at ${bgE(n)}</button>`;
}

/** "SET WINDOW TO W" (lb_window.py, review 3): the operator's explicit, labelled move of the (load balancer, model)'s
 *  RECORDED window to the one this server runs — live off it (`serves`), or stopped with its own refused (`own`). One
 *  admin POST, said in the bar; never a dialog. Not from a broker's server (its window is the broker's). */
function bgSetWindow(s) {
  const w = s.window || {};
  if (s.control === 'broker' || !w.load_balancer || !w.model) return '';
  const to = bgOffWindow(s) && typeof w.serves === 'number' ? w.serves
    : (w.fixed && typeof w.own === 'number' ? w.own : null);
  if (to === null || to === w.context_length) return '';
  const n = to.toLocaleString('en-US');
  return `<button class="bg-btn" type="button" data-bg="setwindow" data-lb="${bgE(w.load_balancer)}" data-m="${bgE(w.model)}" data-w="${to}" title="${bgE(`set load balancer ${w.load_balancer}'s window for ${w.model} to ${n} (now ${typeof w.context_length === 'number' ? w.context_length.toLocaleString('en-US') : 'none'}) — every server of it is held to ${n} from now on; those serving another are held out`)}">Set window to ${bgE(n)}</button>`;
}

/** Whether server `s` is serving by the board's phase — the grid draws its engine card only then. */
function bgServing(s) {
  return fbPhase(s, fbNow()).cls === 'serving';
}

/** A server not answering and not loading (stopped, unknown, being removed — a loading one is `bgLoadingHtml`'s): its
 *  name, its state in the board's words, Start — or Unload / Force unload; a reason it states whole under the line;
 *  under it its setup line (`setup`, `bgSetupHtml`) when given. A counted phase is always a provisioning job, so the
 *  loading module draws its bar (`bgLoadBar`): the pill has none. */
function bgServerPill(B, s, setup, takes, other) {
  const ph = fbPhase(s, fbNow());
  const can = s.can_stop !== false;
  // about to take another version: what is said of its window is the model it ran's, not the one it will start
  const unfit = ph.cls === 'stopped' && !takes ? bgUnfit(s) : '';
  const to = takes ? fbRecipe(B, takes) : null;
  const own = other && s.recipe ? fbRecipe(B, s.recipe) : null;        // not the version its row shows: said
  const start = ph.cls === 'stopped' && !s.removing_at && !(s.switching && !s.switching.error)
    ? `<button class="bg-btn" type="button" data-bg="start" data-v="${bgE(s.name)}"${takes ? ` data-m="${bgE(takes)}"` : ''}${!can ? ` disabled title="${bgE(s.stop_reason || '')}"` : unfit ? ` title="${bgE(unfit)}"` : to ? ` title="${bgE(`start ${s.name} as ${to.version} (${to.file}), at the same settings`)}"` : ''}>Start${to ? ` ${bgE(to.version)}` : ''}</button>` : '';
  // ITS OWN WINDOW DIFFERS (board `window.fixed`): beside Start, the explicit choice — start it at the window, labelled
  const w = s.window || {};
  const at = start && can && !takes && w.fixed && typeof w.context_length === 'number' && !w.unfit
    ? `<button class="bg-btn" type="button" data-bg="startat" data-v="${bgE(s.name)}" data-w="${w.context_length}" title="${bgE(`start ${s.name} with max_model_len ${w.context_length.toLocaleString('en-US')} — ${w.pending ? 'the window a start on its way up holds' : `the window ${w.established_by || 'its load balancer'} established`} for this model — its stored settings become ${w.context_length.toLocaleString('en-US')} (the operator's choice, said here)`)}">Start at ${bgE(w.context_length.toLocaleString('en-US'))}</button>` : '';
  return `<div class="bg-pill bg-ph-${bgE(ph.mark)}"><i class="rr-dot rr-${bgE(ph.mark)}" aria-hidden="true"></i>`
    // with its reason drawn whole below, the line says the phase's word alone (not the reason twice)
    + `<b>${bgE(s.label || s.name)}</b><span class="bg-state" title="${bgE(ph.text)}">${own && own.version ? `${bgE(own.version)} · ` : ''}${bgE(ph.cls !== 'stopped' && (s.phase || {}).reason ? (s.phase.name || ph.word) : ph.text)}</span>`
    + start + at + bgRestartAt(s) + (takes ? '' : bgSetWindow(s)) + bgStopActs(s)
    + (ph.cls !== 'stopped' && (s.phase || {}).reason ? `<p class="bg-why${ph.cls === 'failed' ? ' bg-bad' : ''}">${bgE(s.phase.reason)}</p>` : '')
    // OFF ITS LOAD BALANCER'S WINDOW (lb_window.py): live, and not routed to — the routing refusal's words, both numbers
    + (bgOffWindow(s) ? `<p class="bg-why bg-bad">${bgE(s.window.problem)}</p>` : '')
    // CANNOT HOLD ITS LOAD BALANCER'S WINDOW (lb_window.py): said before anyone presses Start
    + (unfit ? `<p class="bg-why bg-bad">${bgE(unfit)}</p>` : '')
    + '</div>' + (setup ? `<div class="bg-pill-setup">${setup}</div>` : '');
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
 *  `gridLoadingHtml`): {since, limit, body, steps, setup} — the elapsed time, the limit the gateway states, the
 *  panel's markup, whether it carries the head's own steps, the setup line; null when the status view has none. */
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
    + (x.setup || '')
    + `<div class="bg-load-acts">${retry}${bgStopActs(s)}</div></div>`;
}

/** THE SETUP, one compact line (operator 2026-12-05: "include setup, default but allow change all params like max
 *  concurrency etc. as it used to work in previous version but adjusted to new layout"): each setting the server is
 *  wished at — `items` from gateway.js `gridSetupItems`, in the panel's own words — and, where it is off the recipe's
 *  tested default, that default beside it (marked; the hover says both); where a running engine runs with something
 *  else, that too. Then "Settings", which brings the old editor — every field, its limits, its estimate, Apply &
 *  restart / Start — into this cell (`bgSettingsToggle`). null items (no switch: a broker lane): ''. */
function bgSetupHtml(name, items, open) {
  if (!Array.isArray(items)) return '';
  const one = (x) => {
    const said = `${x.name} ${x.text}${x.dflt == null ? ' — the recipe states no default'
      : x.differ ? ` — recipe default ${x.dflt}` : ' — the recipe\'s default'}${x.runs ? ` · runs ${x.runs}` : ''}`;
    return `<span class="bg-set${x.differ ? ' bg-set-diff' : ''}" title="${bgE(said)}">${bgE(x.name)} <b>${bgE(x.text)}</b>`
      + `${x.differ ? ` <s>recipe ${bgE(x.dflt)}</s>` : ''}${x.runs ? ` <i>runs ${bgE(x.runs)}</i>` : ''}</span>`;
  };
  return `<div class="bg-setup">${items.map(one).join('')}<button class="bg-btn bg-set-btn" type="button" data-bg="settings" `
    + `data-v="${bgE(name)}" aria-expanded="${open ? 'true' : 'false'}" title="${bgE(`${open ? 'Close' : 'Change'} ${name}'s settings here`)}">Settings</button></div>`;
}

/** Under an engine card in the grid: its setup line (`setup`, `bgSetupHtml`), then its name and Unload / Force unload. */
function bgCardActs(s, setup) {
  const acts = bgStopActs(s);
  return (setup ? `<div class="bg-card-setup">${setup}</div>` : '')
    + (acts ? `<div class="bg-card-acts"><span>${bgE(s.label || s.name)}</span>${acts}</div>` : '');
}

/** What a "+" (or the row head's +1) says on hover: "Scale <model> onto <box>" when the row already runs (`scale`), else
 *  "Run <model> on <box>"; a busy place adds that it waits for its box. */
function bgPlusTip(label, box, place, scale) {
  const what = scale ? `Scale ${label} onto ${box}` : `Run ${label} on ${box}`;
  return place.warning ? `${what} — waits for the box: ${place.warning}` : what;
}

/** A "+" cell: start row's recipe on this box. `scale` (bgCell): the row runs elsewhere already, so the label is Scale —
 *  one more replica of a model that is up; "Run here" only while nothing of the row runs. The start is the same POST
 *  either way. A busy place says so on hover (it waits for the box). */
function bgPlusHtml(r, place, box, scale) {
  const tip = bgPlusTip(r.name || r.model || r.id, box, place, !!scale);
  return `<button class="bg-plus${place.warning ? ' bg-waits' : ''}" type="button" data-bg="scale" data-v="${bgE(r.id)}" data-box="${bgE(box)}" title="${bgE(tip)}" aria-label="${bgE(tip)}">`
    + `${BG_PLUS}<span>${scale ? 'Scale' : 'Run here'}</span></button>`;
}

/** The last row's tile: open the modal of what can run on this box. */
function bgRunHtml(box) {
  return `<button class="bg-plus bg-run" type="button" data-bg="open" data-box="${bgE(box)}" aria-haspopup="dialog" aria-label="Run a recipe on ${bgE(box)}">`
    + `${BG_PLUS}<span>Run recipe</span></button>`;
}

/** The modal's body for `box`, filtered by `q` (every word in the recipe's name, model, id, version or file): one item a
 *  recipe, its versions switched in it. `chosen`: recipe → the version's id the operator switched to; nobody chose, the
 *  first that can run here and matches the search. */
function bgModalHtml(B, box, q, chosen) {
  const words = String(q || '').toLowerCase().split(/\s+/).filter(Boolean);
  const hit = (r) => words.every((w) => `${r.name || ''} ${r.model || ''} ${r.id} ${r.version || ''} ${r.file || ''}`.toLowerCase().includes(w));
  const { can, cannot } = bgRecipesFor(B, box);
  const item = ({ key, rows }) => {
    const { r, place } = rows.find((x) => x.r.id === (chosen || {})[key]) || rows.find((x) => hit(x.r));
    const { why } = bgLbOf(B, r);
    const runs = (v) => can.some((x) => x.r.id === v.id);
    const sw = bgVersionSwitch(B, r, (v) => `data-bg="pickversion" data-v="${bgE(v.id)}" data-k="${bgE(key)}"`,
      (v) => (runs(v) ? '' : bgWhyNot(v, box) || v.reason || `no place on ${box}`));
    const swap = bgSwapOf(B, r, box, place);
    const was = swap ? (fbRecipe(B, swap.recipe) || {}).version || swap.recipe : '';
    const said = why || (swap ? `${BG_STOPPED.includes((swap.phase || {}).name) ? `starts ${swap.name} as` : `unloads ${was}, then loads`} ${r.version}${((place || {}).provision || []).length ? ' (fetched first)' : ''} · same settings` : place.warning ? `waits for the box — ${place.warning}` : `${fbTask(r.task)}${r.size_gib != null ? ` · ${r.size_gib} GiB` : ''}`);
    return `<li><button class="bg-item${place.warning ? ' bg-waits' : ''}" type="button" data-bg="run" data-v="${bgE(r.id)}" data-box="${bgE(box)}"${why ? ' disabled' : ''}>`
      + `<b>${bgE(bgRecipeName(B, r))}</b><span>${bgE((r.version && r.file) || r.model || '')}</span><small title="${bgE(said)}">${bgE(said)}</small></button>${sw}</li>`;
  };
  const shown = bgByRecipe(can).filter((g) => g.rows.some((x) => hit(x.r)));
  // a recipe with a version that runs here is offered above, its other versions greyed in its switch
  const offered = bgByRecipe(can).map((g) => g.key);
  const grey = bgByRecipe(cannot).filter((g) => !offered.includes(g.key) && g.rows.some((x) => hit(x.r))).map((g) => g.rows[0]);
  return (shown.length ? `<ul class="bg-list">${shown.map(item).join('')}</ul>` : `<p class="bg-empty">Nothing ${words.length ? 'matching ' : ''}can run on ${bgE(box)} now.</p>`)
    + (grey.length ? `<details class="bg-cannot"><summary>${grey.length} can't run on ${bgE(box)}</summary><ul class="bg-list">${grey.map(({ r, why }) =>
      `<li class="bg-cant"><b>${bgE(bgRecipeName(B, r))}</b><small>${bgE(why)}</small></li>`).join('')}</ul></details>` : '');
}

// ── the DOM half ─────────────────────────────────────────────────────────────────────────────────

//: `settings`: the server whose settings editor is open in its grid cell (`bgSettingsToggle`), or null — kept across
//: repaints, like a queue's open state.
const bgState = { box: null, q: '', busy: false, settings: null, win: null, versions: {}, shown: {} };

/* ── THE SETTINGS EDITOR IN A CELL (operator 2026-12-05: "include setup, default but allow change all params like max
 *  concurrency etc. as it used to work in previous version but adjusted to new layout") ─────────────────────────────
 * The editor IS the old panel's: `#cluster-settings` (every field, its limits and notes, the estimate GET
 * /lb/servers/<name>/estimate on edit, Apply & restart / Save for next start with its inline confirm, the defaults)
 * and `#cluster-action` (Start / Stop held, the force line, the refusal), one definition in server_editor.js, at home
 * in `#server-editor` — hidden on `/`, in the panel on /legacy — gateway.js draws and wires them by id for the
 * SELECTED server. Opening Settings in a cell selects that server (clusters.js `selectTab`) and MOVES those two
 * elements into the cell: the same nodes, their listeners and ids with them, so every rule, limit, body and endpoint
 * is the one the panel always used — no second form. Closing (or selecting another server) puts them back where a line
 * says where they went. One editor exists, so one cell holds it at a time. */
let bgHome = null;                                   // {settings, action, away}: the editor's nodes and its home's marker

function bgEditor() {
  if (bgHome) return bgHome;
  // THE EDITOR'S HOME is `#server-editor` (server_editor.js): on `/` a hidden one, the panel having moved to /legacy
  // (operator 2026-12-05). The grid cannot offer Settings without it: a missing part is refused by name, never a cell
  // whose Settings button quietly opens nothing.
  const settings = document.getElementById('cluster-settings');
  const action = document.getElementById('cluster-action');
  const missing = [!settings && '#cluster-settings', !action && '#cluster-action'].filter(Boolean);
  if (missing.length) throw new Error(`the grid's Settings has no editor to borrow: ${missing.join(' and ')} missing (server_editor.js fills #server-editor)`);
  const away = document.createElement('p');
  away.className = 'bg-settings-away';
  away.hidden = true;
  settings.parentNode.insertBefore(away, settings);
  away.addEventListener('click', (e) => { const t = e.target.closest('[data-bg]'); if (t) bgAct(t.dataset.bg, t.dataset); });
  bgHome = { settings, action, away };
  return bgHome;
}

/** The grid cell holding server `name` (its engine card, or the module / pill that stands for it); null: not drawn. */
function bgSettingsCell(name) {
  const grid = document.getElementById('lb-backends');
  if (!grid) return null;
  const q = bgQ(name);
  const at = grid.querySelector(`.bg-engine[data-server="${q}"]`) || grid.querySelector(`.bg-cell [data-bg="settings"][data-v="${q}"]`);
  return at ? at.closest('.bg-cell') : null;
}

/** The cell holding server `name`'s card or module, and the host the editor goes in — created once, a sibling of
 *  what the grid repaints (an engine's card; a loading module's body: gateway.js `paintCell`), so no poll removes it. */
function bgHostFor(name) {
  const grid = document.getElementById('lb-backends');
  if (!grid) return null;
  const q = bgQ(name);
  const wrap = grid.querySelector(`.bg-engine[data-server="${q}"]`);
  if (wrap) {
    let host = wrap.querySelector(':scope > .bg-settings-host');
    if (!host) {
      host = document.createElement('div');
      host.className = 'bg-settings-host';
      wrap.insertBefore(host, wrap.children[1] || null);    // under the card, over its requests
    }
    return host;
  }
  const toggle = grid.querySelector(`.bg-cell [data-bg="settings"][data-v="${q}"]`);
  const cell = toggle ? toggle.closest('.bg-cell') : null;
  if (!cell) return null;
  let host = cell.querySelector(':scope > .bg-settings-host');
  if (!host) {
    const body = document.createElement('div');
    body.className = 'bg-cell-body';
    // the cell's clip bar (`bgClipCell`) stays the cell's own, last: it is not the cell's painted content
    const bar = cell.querySelector(':scope > .bg-more');
    [...cell.childNodes].filter((n) => n !== bar).forEach((n) => body.appendChild(n));
    cell.insertBefore(body, bar);
    host = document.createElement('div');
    host.className = 'bg-settings-host';
    cell.insertBefore(host, bar);
    if (typeof painted !== 'undefined') painted.delete(cell);  // the cell's html is its body's now
  }
  return host;
}

/** Put the editor where it belongs after a render (gateway.js `renderMachines` ends with this): in the open server's
 *  cell while that server is the selected one, else home. Another server selected elsewhere closes it — the editor
 *  edits the selected server, never one cell's while showing another's. Nothing moves when it already sits right (a
 *  field being typed in keeps its focus across polls). */
function bgSettingsMount() {
  const h = bgEditor();
  if (!h) return;
  const name = bgState.settings;
  const sel = typeof selectedCluster === 'string' ? selectedCluster : null;
  if (name && sel !== name) bgState.settings = null;
  const at = bgState.settings ? bgSettingsCell(bgState.settings) : null;
  if (at && at.classList.contains('bg-folded')) bgState.settings = null;      // a compact cell clips it: only the open row holds the editor
  const host = bgState.settings ? bgHostFor(bgState.settings) : null;
  if (!host) {
    if (h.settings.parentNode !== h.away.parentNode || h.away.nextSibling !== h.settings) h.away.after(h.settings, h.action);
    h.away.hidden = true;
  } else if (h.settings.parentNode !== host) {
    host.append(h.settings, h.action);
    h.settings.open = true;
  }
  // the hosts the editor left (another cell's, a closed one's) go, once it has moved out of them
  document.querySelectorAll('#lb-backends .bg-settings-host').forEach((x) => { if (x !== host && !x.firstChild) x.remove(); });
  if (!host) return;
  h.away.hidden = false;
  h.away.innerHTML = `Settings and Start / Stop of <b>${bgE(name)}</b> are open in its grid cell `
    + `<button class="bg-btn" type="button" data-bg="settings" data-v="${bgE(name)}">Bring here</button>`;
}

/** Open (or close) server `name`'s settings in its cell: select it — the panel's editor then draws it — and move it. */
function bgSettingsToggle(name) {
  bgState.settings = bgState.settings === name ? null : name;
  const at = bgState.settings ? bgSettingsCell(bgState.settings) : null;
  if (at && at.classList.contains('bg-folded')) bgOpenRow(bgCellKey(at), document.getElementById('lb-backends'), at);   // its row opens: the editor needs the room
  const sel = typeof selectedCluster === 'string' ? selectedCluster : null;
  if (bgState.settings && sel !== name && typeof selectTab === 'function') selectTab(name);   // renders the status
  else if (typeof renderStatus === 'function' && typeof lastStatus !== 'undefined' && lastStatus) renderStatus(lastStatus);
  else bgSettingsMount();
}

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
  patch(d.querySelector('#bg-modal-body'), B ? bgModalHtml(B, bgState.box, bgState.q, bgState.versions)
    : `<p class="bg-empty">${bgE(fbState.error ? `Can't read the fleet: ${fbState.error}` : 'reading the fleet…')}</p>`);
}

/** Start recipe `id` on `box` (the modal's item, or a row's "+"). */
function bgStart(id, box) {
  const B = fbState.B;
  const r = B && fbRecipe(B, id);
  const place = r && bgPlace(r, box);
  if (!place) return fbSay(`${id} has no place on ${box} now`, true);
  // ANOTHER VERSION OF IT HAS THE BOX: that server swaps its model file — never a second model beside it
  const swap = bgSwapOf(B, r, box, place);
  if (swap) {
    return bgSwap(swap.name, r).then((j) => {
      const d = document.getElementById('bg-modal');
      if (j && d && d.open) d.close();
    });
  }
  const { body, why } = bgStartBody(B, r, place);
  if (!body) return fbSay(why, true);
  bgState.busy = true;
  return fbSend('POST', '/lb/servers', body, (j) => `Starting ${((j && j.servers) || []).map((x) => x.server).join(', ')} on ${box}`)
    .then((j) => {
      bgState.busy = false;
      if (j && r.recipe) bgVersionStore.set(r.recipe, r.id);   // taken: its row shows the version just started
      const d = document.getElementById('bg-modal');
      if (j && d && d.open) d.close();
      if (typeof renderStatus === 'function' && typeof lastStatus !== 'undefined' && lastStatus) renderStatus(lastStatus);
    });
}

/** SERVER `name` BECOMES VERSION `to`, at the settings it has: unloaded if it is up, then loaded — one POST the gateway
 *  carries through (servers_api.py `version`, restart), whatever happens to this page. */
function bgSwap(name, to) {
  bgState.busy = true;
  return fbSend('POST', `/lb/servers/${encodeURIComponent(name)}/version`, { model: to.id, restart: true }, `${name}: ${to.version} next`)
    .then((j) => {
      bgState.busy = false;
      if (j && to.recipe) bgVersionStore.set(to.recipe, to.id);
      if (typeof renderStatus === 'function' && typeof lastStatus !== 'undefined' && lastStatus) renderStatus(lastStatus);
      return j;
    });
}

function bgAct(act, d) {
  if (act === 'open') {
    bgState.box = d.box; bgState.q = ''; bgState.versions = {};
    const dlg = bgDialog();
    dlg.querySelector('#bg-q').value = '';
    bgModalPaint();
    if (!dlg.open) dlg.showModal();
    dlg.querySelector('#bg-q').focus();
    return undefined;
  }
  if (act === 'run' || act === 'scale') return bgState.busy ? undefined : bgStart(d.v, d.box);
  if (act === 'pickversion') { bgState.versions[d.k] = d.v; return bgModalPaint(); }
  if (act === 'rowversion') {
    // the row's version: what this browser shows, drawn at once — nothing is sent
    bgVersionStore.set(d.k, d.v);
    bgState.shown = {};                    // the row speaks again for its cells
    if (typeof renderStatus === 'function' && typeof lastStatus !== 'undefined' && lastStatus) renderStatus(lastStatus);
    return undefined;
  }
  if (act === 'showserver') {
    bgState.shown[d.k] = d.v;
    if (typeof renderStatus === 'function' && typeof lastStatus !== 'undefined' && lastStatus) renderStatus(lastStatus);
    return undefined;
  }
  if (act === 'settings') return bgSettingsToggle(d.v);
  // THE DEFAULT-MODEL TAG (lb default_model.py): one POST, said in the bar — never a dialog
  if (act === 'default') return fbSend('POST', `/lb/load-balancers/${encodeURIComponent(d.lb)}/default-model`, { model: d.v }, `${d.v} is the default of ${d.lb}`);
  if (act === 'undefault') return fbSend('POST', `/lb/load-balancers/${encodeURIComponent(d.lb)}/default-model/clear`, {}, `${d.lb}: default tag cleared · its loose order decides`);
  const srv = `/lb/servers/${encodeURIComponent(d.v)}`;
  if (act === 'cancelswitch') return fbSend('POST', srv, { enabled: false }, `${d.v}: switch cancelled, it stays unloaded`);
  if (act === 'switch' || (act === 'start' && d.m)) {
    const to = fbRecipe(fbState.B || {}, d.m);
    return !to || bgState.busy ? undefined : bgSwap(d.v, to);
  }
  if (act === 'start') return fbSend('POST', srv, { enabled: true }, `${d.v} starting`);
  // THE OPERATOR'S OWN "Start at W" (lb_window.py): a server whose own window differs from its (load balancer, model)'s
  // is started at that window only by this labelled click — never sent in silence by Start
  if (act === 'restartat') return fbSend('POST', srv, { enabled: true, restart: true, max_model_len: Number(d.w) }, `${d.v} restarting at ${Number(d.w).toLocaleString('en-US')}`);
  // THE OPERATOR SETS THE (load balancer, model)'s WINDOW (lb_window.py): one admin POST, said in the bar
  if (act === 'setwindow') return fbSend('POST', `/lb/load-balancers/${encodeURIComponent(d.lb)}/window`, { model: d.m, context_length: Number(d.w) }, bgWindowSaid(d, Number(d.w)));
  if (act === 'winedit') {
    const key = `${d.lb}\t${d.m}`;
    bgState.win = bgState.win === key ? null : key;
    if (typeof renderStatus === 'function' && typeof lastStatus !== 'undefined' && lastStatus) renderStatus(lastStatus);
    return undefined;
  }
  if (act === 'winset') {
    const host = typeof document !== 'undefined' && document.querySelector ? document.querySelector('.bg-win-edit .bg-win-n') : null;
    const text = host ? host.value : '';
    const bad = bgWindowCheck(text, d.max != null ? Number(d.max) : null);
    if (bad) return fbSay(bad, true);
    bgState.win = null;
    return fbSend('POST', `/lb/load-balancers/${encodeURIComponent(d.lb)}/window`, { model: d.m, context_length: Number(text) }, bgWindowSaid(d, Number(text)));
  }
  if (act === 'startat') return fbSend('POST', srv, { enabled: true, max_model_len: Number(d.w) }, `${d.v} starting at ${Number(d.w).toLocaleString('en-US')}`);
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

// ── THE CLIPPED CELL (operator 2026-12-05: "scroll on grid prevents general scroll, not good UX") ──────────────────
// A model cell is one fixed height (box_grid.css `--bg-cell-h`: the square matrix the operator asked to keep) and was
// its own scroll container — a wheel over a cell scrolled the cell, and cells cover most of the page. Now a cell is
// never a scroll container: what is taller is clipped under a fade carrying "Show all · +N px", and that button grows
// THIS cell in place (its row grows; the other rows keep their squares). Chosen over "scrollable only while focused"
// because any inner scroller, however brief, takes the wheel from the page again, and over a dialog because the
// operator wants none (hover titles, clicks that act). Closed by "Show less" or Esc inside the cell — NOT by blur: a
// cell collapsing the moment the operator clicks elsewhere would move the page under the pointer. A Tab onto a
// control under the edge opens the cell (a keyboard never lands on something it cannot see), and a click inside a cell
// that grows it (the queue's "Show all", Settings) opens it with that growth.
// The open state is the cell element's own class: cells are kept across polls (gateway.js `renderMachines` rebuilds
// them only when the model rows change), and a rebuilt cell starts closed, as a new row should.

/** The cells that are capped (box_grid.css): the model rows' cells and the multi-box row's. */
const BG_CLIP_SEL = '.machine-slot > .bg-cell[data-row]:not(.bg-folded), .machine-slot > .span-engines';
const BG_MORE_CHEV = '<svg class="bg-more-chev" viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M3 6l5 5 5-5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';

/** Is content `contentH` px tall clipped by a cap of `capH`, and by how much? A pixel of rounding is not "more". */
function bgClipFacts(contentH, capH) {
  const more = Math.round(contentH - capH);
  return more > 1 ? { clipped: true, more } : { clipped: false, more: 0 };
}

/** The bar's words for those facts, open or not: the label, the hidden height as the figure, aria-expanded, the hover. */
function bgMoreWords(f, open) {
  return open
    ? { label: 'Show less', fig: '', expanded: 'true', title: 'back to the row\'s height (Esc inside the cell)' }
    : { label: 'Show all', fig: `+${f.more} px`, expanded: 'false', title: `${f.more} px of this cell are under its edge: show them here` };
}

/** The bar, built once per cell; `bgClipCell` changes its words in place (a focused button is never rebuilt). */
function bgMoreHtml() {
  return `<button type="button" class="bg-more-btn" data-bg-more aria-expanded="false"><span class="bg-more-l"></span>`
    + `<span class="bg-more-f"></span>${BG_MORE_CHEV}</button>`;
}

/** Open or close one cell. */
function bgCellOpen(cell, open) {
  cell.classList.toggle('bg-open', !!open);
}

/** How tall a cell's content is, its bar left out: the lowest bottom of its pieces, measured from the cell's top (the
 *  cell is positioned, box_grid.css, so it is their offsetParent). */
function bgContentH(cell) {
  let h = 0;
  for (const k of cell.children) if (!k.classList.contains('bg-more')) h = Math.max(h, k.offsetTop + k.offsetHeight);
  return h;
}

/** ONE CELL, made to match its content: clipped or not, its bar present only while clipped (an empty cell stays
 *  `:empty`, which the grid's rules read), the bar's words, a fitting cell closed. A cell grown by the operator's own
 *  click (`dataset.bgGrow`: its content height before the click) opens with it. */
function bgClipCell(cell, capH) {
  const contentH = bgContentH(cell);
  const f = bgClipFacts(contentH, capH);
  const grew = cell.dataset.bgGrow !== undefined ? contentH > Number(cell.dataset.bgGrow) + 1 : false;
  delete cell.dataset.bgGrow;
  let bar = cell.querySelector(':scope > .bg-more');
  cell.classList.toggle('bg-clipped', f.clipped);
  if (!f.clipped) {
    bgCellOpen(cell, false);
    if (bar) cell.removeChild(bar);
    return f;
  }
  if (grew) bgCellOpen(cell, true);
  if (!bar) {
    bar = document.createElement('div');
    bar.classList.add('bg-more');
    bar.innerHTML = bgMoreHtml();
  }
  if (cell.children[cell.children.length - 1] !== bar) cell.appendChild(bar);   // last: after whatever a paint added
  const open = cell.classList.contains('bg-open');
  const w = bgMoreWords(f, open);
  const btn = bar.querySelector('.bg-more-btn');
  const lab = bar.querySelector('.bg-more-l');
  const fig = bar.querySelector('.bg-more-f');
  if (lab.textContent !== w.label) lab.textContent = w.label;
  if (fig.textContent !== w.fig) fig.textContent = w.fig;
  if (btn.getAttribute('aria-expanded') !== w.expanded) btn.setAttribute('aria-expanded', w.expanded);
  if (btn.getAttribute('title') !== w.title) btn.setAttribute('title', w.title);
  if (!open && cell.scrollTop) cell.scrollTop = 0;     // a hidden overflow a focus or a find scrolled: shown from its top
  return f;
}

/** The cap every cell has: the `--bg-cell-h` token (box_grid.css). Missing, the grid's rules did not load — said, not
 *  guessed. */
function bgCap(cell) {
  const v = parseFloat(getComputedStyle(cell).getPropertyValue('--bg-cell-h'));
  if (!(v > 0)) throw new Error('box_grid.css --bg-cell-h is not set: the grid cells have no height to clip to');
  return v;
}

/** Every capped cell of the grid, matched to its content. */
function bgClipSync() {
  const grid = document.getElementById('lb-backends');
  if (!grid) return;
  // a compact cell is its fixed height, no "Show all": its bar and its open state go
  grid.querySelectorAll('.machine-slot > .bg-cell.bg-folded').forEach((cell) => {
    const bar = cell.querySelector(':scope > .bg-more');
    if (bar) cell.removeChild(bar);
    cell.classList.remove('bg-clipped', 'bg-open');
  });
  grid.querySelectorAll(BG_CLIP_SEL).forEach((cell) => {
    bgClipCell(cell, bgCap(cell));
    if (bgClipRO) for (const k of cell.children) bgClipRO.observe(k);
  });
}

/** One sync per frame, whatever asked: a repaint (MutationObserver), a piece that changed size (ResizeObserver: a
 *  queue opened, a row arrived, a detail unfolded), the window. */
let bgClipQueued = false;
function bgClipSchedule() {
  if (bgClipQueued) return;
  bgClipQueued = true;
  requestAnimationFrame(() => { bgClipQueued = false; bgClipSync(); });
}
const bgClipRO = typeof ResizeObserver === 'function' ? new ResizeObserver(() => bgClipSchedule()) : null;

(() => {
  const host = typeof document !== 'undefined' && document.getElementById ? document.getElementById('lb-backends') : null;
  if (!host || !host.addEventListener) return;
  const cellOf = (el) => (el && el.closest ? el.closest(BG_CLIP_SEL) : null);
  host.addEventListener('click', (e) => {
    const btn = e.target.closest && e.target.closest('[data-bg-fold]');
    if (btn) { bgFoldToggle(btn, host); bgClipSchedule(); return; }
    // a move button of the narrow bar
    const mv = e.target.closest && e.target.closest('[data-bg-move]');
    if (mv) {
      const bar = mv.closest('.bg-rowbar');
      if (bar && mv.getAttribute('aria-disabled') !== 'true') moveBy(bar.dataset.k, Number(mv.dataset.bgMove), `.bg-rowbar[data-k="${CSS.escape(bar.dataset.k)}"] [data-bg-move="${mv.dataset.bgMove}"]`);
      return;
    }
    // a click on a compact cell (not on a control of it, not ending a text selection) opens its row
    const cell = e.target.closest && e.target.closest('.machine-slot > .bg-cell.bg-folded[data-cell]');
    if (cell && !e.target.closest('button, a, input, select, textarea, label, summary, [role="button"], .bg-settings-host')) {
      const sel = typeof window !== 'undefined' && window.getSelection ? String(window.getSelection()) : '';
      if (sel) return;
      bgOpenRow(bgCellKey(cell), host, cell);
      bgClipSchedule();
    }
  });
  // a row moved: kept and drawn; its control keeps the focus (found again by `again`) and the move is said
  const moveBy = (key, by, again) => {
    bgMoveRow(host, key, by);
    const el = host.querySelector(again);
    if (el) { el.focus(); if (el.scrollIntoView) el.scrollIntoView({ block: 'nearest' }); }
  };
  // THE GRIP: a row dragged by it (mouse, pen or touch: pointer events) onto another row's head goes before or after
  // it — the upper or the lower half of that head, marked while it is dragged
  let dragged = null;
  const clear = () => host.querySelectorAll('.bg-drop-before, .bg-drop-after, .bg-dragging').forEach((x) => x.classList.remove('bg-drop-before', 'bg-drop-after', 'bg-dragging'));
  const headAt = (x, y) => { const el = document.elementFromPoint(x, y); return el && el.closest ? el.closest('.bg-heads .bg-head[data-k]') : null; };
  // tracked on the WINDOW while it lasts: a status repaint may redraw the heads under the pointer (the grip it began on
  // included), and the drag must not end with it. Near the window's top or bottom edge the page scrolls, so a row can
  // be carried past an open row taller than the window.
  let edge = 0;
  const scrollStep = () => {
    if (!dragged || !edge) { edge = 0; return; }
    window.scrollBy(0, edge);
    requestAnimationFrame(scrollStep);
  };
  const onMove = (e) => {
    if (!dragged) return;
    if (!dragged.moved && Math.abs(e.clientY - dragged.y) < 4) return;      // a click is not a drag
    if (!dragged.moved) {
      dragged.moved = true;
      const own = host.querySelector(`.bg-heads .bg-head[data-k="${CSS.escape(dragged.key)}"]`);
      if (own) own.classList.add('bg-dragging');
    }
    dragged.x = e.clientX;
    dragged.y2 = e.clientY;
    const was = edge;
    edge = e.clientY < 56 ? -14 : e.clientY > window.innerHeight - 56 ? 14 : 0;
    if (edge && !was) requestAnimationFrame(scrollStep);
    const h = headAt(e.clientX, e.clientY);
    host.querySelectorAll('.bg-drop-before, .bg-drop-after').forEach((x) => { if (x !== h) x.classList.remove('bg-drop-before', 'bg-drop-after'); });
    if (!h || h.dataset.k === dragged.key) return;
    const r = h.getBoundingClientRect();
    const after = e.clientY > r.top + r.height / 2;
    h.classList.toggle('bg-drop-after', after);
    h.classList.toggle('bg-drop-before', !after);
  };
  // Esc cancels the drag in progress: nothing moves (`end` drops only on a pointerup)
  const onKey = (e) => {
    if (e.key !== 'Escape' || !dragged) return;
    e.preventDefault();
    e.stopPropagation();
    end(e);
  };
  const end = (e) => {
    window.removeEventListener('pointermove', onMove);
    window.removeEventListener('pointerup', end);
    window.removeEventListener('pointercancel', end);
    window.removeEventListener('keydown', onKey, true);
    edge = 0;
    if (!dragged) return;
    const was = dragged;
    dragged = null;
    const h = was.moved && e.type === 'pointerup' ? headAt(e.clientX, e.clientY) : null;
    let after = false;
    if (h) { const r = h.getBoundingClientRect(); after = e.clientY > r.top + r.height / 2; }
    clear();
    if (h && h.dataset.k !== was.key) bgMoveRow(host, was.key, 0, h.dataset.k, after);
  };
  host.addEventListener('pointerdown', (e) => {
    const grip = e.button === 0 && e.target.closest ? e.target.closest('[data-bg-grip]') : null;
    if (!grip) return;
    e.preventDefault();                       // no text selection while it is dragged
    dragged = { key: grip.dataset.bgGrip, moved: false, y: e.clientY };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', end);
    window.addEventListener('pointercancel', end);
    window.addEventListener('keydown', onKey, true);
  });
  host.addEventListener('keydown', (e) => {
    const grip = e.target.closest && e.target.closest('[data-bg-grip]');
    if (!grip || (e.key !== 'ArrowUp' && e.key !== 'ArrowDown')) return;
    e.preventDefault();
    const key = grip.dataset.bgGrip;
    moveBy(key, e.key === 'ArrowUp' ? -1 : 1, `[data-bg-grip="${CSS.escape(key)}"]`);
  });
  // capture: measured BEFORE the click's own handler (the queue's toggle, Settings) grows the cell
  host.addEventListener('click', (e) => {
    const more = e.target.closest('[data-bg-more]');
    const cell = cellOf(e.target);
    if (!cell) return;
    if (more) {
      const open = !cell.classList.contains('bg-open');
      bgCellOpen(cell, open);
      bgClipCell(cell, bgCap(cell));
      // closed from below: the button keeps its place on screen rather than the page jumping past the cell
      if (!open && more.scrollIntoView) more.scrollIntoView({ block: 'nearest' });
      return;
    }
    if (e.target.closest('button, summary, [role="button"]') && !cell.classList.contains('bg-open')) {
      cell.dataset.bgGrow = String(bgContentH(cell));
      bgClipSchedule();
    }
  }, true);
  // a Tab onto a control under the edge (or the fade) opens its cell: the keyboard never lands on what it cannot see
  host.addEventListener('focusin', (e) => {
    const cell = cellOf(e.target);
    if (!cell || !cell.classList.contains('bg-clipped') || cell.classList.contains('bg-open') || e.target.closest('.bg-more')) return;
    const fade = cell.querySelector(':scope > .bg-more');
    const edge = fade ? fade.getBoundingClientRect().top : cell.getBoundingClientRect().bottom;
    if (e.target.getBoundingClientRect().bottom > edge + 1 || cell.scrollTop) {
      bgCellOpen(cell, true);
      bgClipCell(cell, bgCap(cell));
      cell.scrollTop = 0;
      if (e.target.scrollIntoView) e.target.scrollIntoView({ block: 'nearest' });
    }
  });
  // Esc inside an open cell closes it, its button keeping the focus — unless a control inside took the key (the
  // settings editor, a held kill ×, a picker)
  host.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || e.defaultPrevented) return;
    const cell = cellOf(e.target);
    if (!cell || !cell.classList.contains('bg-open') || e.target.closest('.bg-settings-host') || e.target.cancelHold) return;
    bgCellOpen(cell, false);
    bgClipCell(cell, bgCap(cell));
    const btn = cell.querySelector(':scope > .bg-more .bg-more-btn');
    if (btn) { btn.focus(); if (btn.scrollIntoView) btn.scrollIntoView({ block: 'nearest' }); }
  });
  if (typeof MutationObserver === 'function') new MutationObserver(() => bgClipSchedule()).observe(host, { childList: true, subtree: true });
  window.addEventListener('resize', () => bgClipSchedule());
})();
