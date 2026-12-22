/* THE FLEET BOARD (the accepted board design, 2026-12-03): the fleet as ONE compact card — the
 * gateway with its load balancers on top, a wire per load balancer, the boxes in their groups below, one pill per
 * server — drawn as inline SVG from GET /lb/board alone, and every change made from it through the API's own routes.
 *
 * WHY IT LOOKS LIKE THIS (operator, 2026-12-03): "design better interactive for average human, use svg elements,
 * visualise network better, make it a small compact thing that doesn't take much space, click to open more details.
 * When user selects model, show what box it can run on, allow select two or add to existing to add as another load
 * balancer server." And on the design: the PHONE view is the board — one card ≈ 390–420 px wide at EVERY width; a
 * desktop only centres it, never stretches it (FB_MAX_W).
 *
 *   CLICK, NEVER DRAG   any mark (load balancer, box, link, server) → its details: a popover beside it on a wide
 *                       screen, a bottom sheet under 560 px. Same mark again, ×, Esc or a tap outside closes; the
 *                       focus goes back to the mark.
 *   ADD RECIPE          the header's button (or "+ Add recipe" in a load balancer) opens the picker: every recipe,
 *                       lit when some place fits it, else grey with the board's ONE reason. Picking one is PLACING:
 *                       the board itself answers where it can run — a lit box gets a dashed "+ run here" slot, a
 *                       two-box model one slot across the linked pair, a box it cannot use states WHY in its slot row
 *                       (recipes[].blocked[], the server's words). Two lit boxes chosen = two servers, ONE POST with
 *                       `placements` (all or nothing). "answers on" picks the load balancer BEFORE Start
 *                       (`load_balancer`: a name, or null for "nothing yet"); a new one only on the explicit
 *                       "+ new load balancer" (its own POST /lb/load-balancers) — a drop never makes one.
 *   STOP ≠ REMOVE       every server has both: Stop is its switch's off (the pill turns hollow, the entry stays, one
 *                       tap starts it again); Remove is DELETE with a 10 s Undo (…/keep) the gateway keeps.
 *   STATE NEVER BY COLOUR ALONE   a mark and a figure per state (fbPhase): filled dot serving, dashed ring waiting,
 *                       spinning arc + fill downloading / copying / loading n%, hollow ring off, triangle failed,
 *                       half-faded removing.
 *
 * NOTHING IS WORKED OUT HERE: lit / grey, every reason, how many boxes a place spans (`span`), a server's figures
 * and whether it can be stopped are the document's. A fact the document lacks is said as missing ("not answering",
 * "not estimated yet"), never a number standing in for it; a board that cannot be read is replaced by the reason
 * and a Retry — no last-known picture (no fallbacks, AGENTS.md). Nothing optimistic: a pill is drawn only from a
 * document, so a Start shows the moment the gateway has it.
 *
 * COLOUR ROLES: the panel's own tokens (gateway.css, every skin re-values them): --accent is "you can act here" and
 * nothing else is blue; --ok serving; --warn in progress, a box above 85 %, "not used"; --bad failed / refused /
 * Remove; --lb-0..3 tell the load balancers apart (index = their order).
 *
 * KEYBOARD: every mark is a button (tabindex 0, a full-sentence aria-label); Enter / Space = tap; Esc closes the
 * details, else cancels placing; ↑ ↓ in the picker; the tab order is the reading order — the load balancers, the
 * gateway and its servers, then each box followed by its servers. Hover OR focus on a load balancer or a server dims
 * everything not on that load balancer. A live redraw keeps the focus, is held while a pointer is down (a click is
 * never swallowed), and rewrites nothing that did not change.
 *
 * SHAPE: the pure half (fbPhase, fbLayout, fbSvg, fbBarHtml, fbPopHtml, fbPickerHtml, fbStartBody, …) takes the
 * document, this tab's `ui` and a text measure, and returns geometry or markup — tests/fleet_board.node.js runs it
 * with no DOM. The DOM half mounts into #fleet-board when the page has one — inside the board's modal (#fb-modal),
 * opened from the dock at the bottom-left (THE DOCK, below; operator 2026-12-05): the drawing is unchanged, only where it
 * lives moved. gateway.js calls `renderFleetBoard` with
 * every status it takes from /lb/stream: that is the board's clock (a fresh GET /lb/board at most every FB_GAP_MS).
 */
'use strict';

/** The card's widest: the phone layout, centred on a wide screen (operator, 2026-12-03). */
const FB_MAX_W = 420;
/** Under this viewport width details and the picker are a bottom sheet over a scrim, else a popover. */
const FB_SHEET_W = 560;
/** The least time between two board reads the stream's ticks ask for (an action reads at once). */
const FB_GAP_MS = 2000;
/** How long a sentence stays in the bar: a refusal longer, so it can be read. */
const FB_SAY_MS = 5000;
const FB_SAY_BAD_MS = 9000;
/** A server pill's height and row pitch (the phone's, at every width: touch targets). */
const FB_PH = 28;
const FB_RH = FB_PH + 4;
/** The least room between a pill's name, its ×n chip and its figure — a load balancer's name and its count too. */
const FB_GAP = 6;
/** A box above this share of its memory in use wears the warn colour on its meter. */
const FB_HOT = 0.85;

/** A task's words for people; a task this table does not know is shown as the API names it. */
const FB_TASKS = { chat: 'Chat', transcription: 'Speech-to-text', decision: 'Decisions' };
/** What a seat of a task holds, for people ("At once"): a task this table does not know is counted as chats. */
const FB_SEAT_WORDS = { chat: 'chats', transcription: 'transcriptions', decision: 'decisions' };
const fbTask = (t) => (t == null ? 'no task stated' : FB_TASKS[t] || String(t));
/** The server states, by what the pill shows (the cluster loop's states, cluster_loop.py; a broker server is
 *  serving / idle). A state none of these lists is shown in its own word, with a neutral mark. */
const FB_ON = ['running', 'serving'];
const FB_OFF = ['off', 'idle'];
const FB_BAD = ['failed', 'stalled'];
const FB_WAIT = ['waiting', 'reserving', 'checking', 'freeing', 'draining', 'finishing', 'restarting', 'blocked'];
/** A server being PROVISIONED (provision.py: before its first start, what it needs fetched or sent to its boxes)
 *  speaks through its job's phase, which always carries `done` / `total` (null while nothing is counted) and its
 *  sentence (`reason`: "downloading <model> 34%", "copying … to <box>", "sending the image to <box> 3/9 GiB" …). The
 *  pill is drawn from those fields alone — never by parsing the phase's name or words per kind — so a new kind of
 *  step shows the moment the gateway names it: its word, its sentence, and n% with a fill while it counts. */
const fbIsJob = (p) => Object.prototype.hasOwnProperty.call(p, 'done');

/** WHY A MODEL CANNOT BE PLACED OR STARTED, in a few plain words per machine KIND (the gateway's causes.py: a closed
 *  set, each kind stated by the code that wrote the sentence — tests/test_causes.py pins that this table labels
 *  exactly that set). The board shows the label first and the gateway's whole sentence behind "why"; the sentence is
 *  never parsed here. A kind this table does not know (or none) shows the whole sentence, so nothing is hidden. */
const FB_KINDS = {
  no_fit: 'needs other boxes',
  untested: 'no tested settings yet',
  image_pin: 'image not pinned yet',
  no_source: 'no download source yet',
  box_unwired: 'box address missing from the fleet file',
  box_busy: 'boxes in use',
  box_setup: 'box setup not finished',
  store_foreign: 'another model in its folder',
  no_store: 'no folder for files on the box',
  no_disk_bound: 'no disk limit in the fleet file',
  disk_unmeasured: 'disk space not measured yet',
  disk_full: 'disk full',
  unreachable: 'box not answering',
  no_image: 'no image for this hardware',
};
/** A cause's short label — null when its kind is unknown (the caller then shows the whole sentence). */
const fbCause = (kind) => (kind != null && Object.prototype.hasOwnProperty.call(FB_KINDS, kind) ? FB_KINDS[kind] : null);

/** The SVG's text sizes, px — the ones fbTw measures a label at to fit and cut it, and fleet_board.css's --fb-fs-svg*
 *  (design review: nothing on the phone under 12 px). */
const FB_TS = { name: 12.5, text: 12 };

const fbEsc = (v) => String(v == null ? '' : v).replace(/[&<>"']/g,
  (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fbPlural = (n, noun, many = `${noun}s`) => `${n} ${n === 1 ? noun : many}`;
const fbGb = (v) => (v == null ? null : `${Math.round(v * 10) / 10}`);
/** A place's identity: its target on its boxes (both the document's). */
const fbKey = (e) => `${e.target}@${e.boxes.join('+')}`;
/** The name a server is shown by: its board label (POST …/label), else its fleet name. */
const fbName = (s) => s.label || s.name;
/** Where a wire meets a pill: its middle, or its name row's on a two-row replica pill (fbLayout `two`). */
const fbMid = (q) => (q.two ? q.y + FB_PH / 2 : q.y + q.h / 2);
/** Seconds until a pending removal lands (`removing_at` is the gateway's epoch seconds). */
const fbLeft = (s, now) => Math.max(0, Math.ceil(s.removing_at - now));

// ── what a server's pill says ────────────────────────────────────────────────────────────────────────────────

/** A server's state as the pill draws it: `cls` (its outline), `mark` (ok · wait · spin · bad · off), `figure` (the
 *  pill's right-hand word), `text` (the sentence in its details and its aria-label), `word` (its badge), `progress`
 *  (0..1 while a counted start runs, else null). `now`: epoch seconds. */
function fbPhase(s, now) {
  const p = s.phase || {};
  const name = p.name || 'unknown';
  const why = p.reason ? `: ${p.reason}` : '';
  if (s.removing_at) {
    const n = fbLeft(s, now);
    return { cls: 'removing', mark: 'off', figure: `${n} s`, text: `removing in ${n} s`, word: 'removing', progress: null };
  }
  // A PROVISIONING JOB's phase (provision.py: {name, reason, done, total, unit}, the key `done` always there) is read
  // from its fields, never from a table of names: a count fills the pill with n%, anything else is its own word and
  // sentence — so a phase added later (the image step's preparing / storing / loading / sending) draws at once. It is
  // work going on (spin), never "waiting"; checked before the server's own words, so a job's "starting" keeps its
  // sentence rather than read as the engine's start.
  if (fbIsJob(p) && !FB_BAD.includes(name)) {
    const pc = typeof p.done === 'number' && typeof p.total === 'number' && p.total > 0 ? Math.round(p.done / p.total * 100) : null;
    return { cls: 'busy', mark: 'spin', figure: pc == null ? name : `${pc}%`, word: name,
      text: p.reason || name, progress: pc == null ? null : Math.min(1, Math.max(0, pc / 100)) };
  }
  if (FB_ON.includes(name)) {
    const busy = s.busy == null ? '–' : s.busy;
    const load = s.seats ? `${busy}/${s.seats}` : '';
    return { cls: 'serving', mark: 'ok', figure: s.load_balancer ? load : 'not used', word: 'serving', progress: null,
      text: s.seats ? `serving · ${s.busy == null ? 'no load reported yet' : `${s.busy} of ${s.seats} at once busy`}`
        : 'serving' };
  }
  if (name === 'starting') {
    const pc = typeof p.percent === 'number' ? Math.round(p.percent) : null;
    return { cls: 'busy', mark: 'spin', figure: pc == null ? 'loading' : `${pc}%`, word: 'starting',
      progress: pc == null ? null : Math.min(1, Math.max(0, pc / 100)),
      text: `starting${p.step ? ` — ${p.step}` : ''}${pc == null ? '' : ` · ${pc}%`}` };
  }
  if (FB_WAIT.includes(name)) return { cls: 'busy', mark: 'wait', figure: name, text: name + why, word: name, progress: null };
  if (FB_OFF.includes(name)) {
    return { cls: 'stopped', mark: 'off', figure: name === 'idle' ? 'idle' : 'off', word: name === 'idle' ? 'idle' : 'stopped',
      text: name === 'idle' ? 'not answering requests' : 'stopped', progress: null };
  }
  if (FB_BAD.includes(name)) return { cls: 'failed', mark: 'bad', figure: name, text: name + why, word: name, progress: null };
  return { cls: 'unknown', mark: 'off', figure: name, text: name + why, word: name, progress: null };
}

/** ON OR ON ITS WAY: the pill's own mark (fbPhase) is ok, spin or wait — never a list of states that are NOT, so an
 *  unknown phase, a word the board does not know (a box powered off) or a pending removal is not live. One helper for
 *  the dock's counts and the grid's Scale (box_grid.js `bgRowLive`). */
const FB_LIVE_MARKS = ['ok', 'spin', 'wait'];
const fbLive = (s, now) => FB_LIVE_MARKS.includes(fbPhase(s, now).mark);

/** The state mark at (cx, cy). */
function fbIcon(mark, cx, cy) {
  if (mark === 'ok') return `<circle class="fb-ic-ok" cx="${cx}" cy="${cy}" r="4.5"/>`;
  if (mark === 'wait') return `<circle class="fb-ic-wait" cx="${cx}" cy="${cy}" r="4.5"/>`;
  if (mark === 'spin') return `<circle class="fb-ic-spin" cx="${cx}" cy="${cy}" r="4.5"/>`;
  if (mark === 'bad') return `<path class="fb-ic-bad" d="M${cx} ${cy - 5.5}l5.5 10h-11z"/>`;
  return `<circle class="fb-ic-off" cx="${cx}" cy="${cy}" r="4"/>`;
}

// ── the document, read for one view ──────────────────────────────────────────────────────────────────────────

const fbLbs = (B) => (Array.isArray(B.load_balancers) ? B.load_balancers : []);
const fbServers = (B) => (Array.isArray(B.servers) ? B.servers : []);
const fbRecipes = (B) => (Array.isArray(B.recipes) ? B.recipes : []);
const fbGroups = (B) => (Array.isArray(B.groups) ? B.groups : []);
const fbBoxes = (B) => fbGroups(B).flatMap((g) => g.boxes || []);
const fbBox = (B, name) => fbBoxes(B).find((b) => b.name === name) || null;
/** THE VERSIONS of recipe row `r` — every row of the same recipe (`recipe`), the recipe's own model first; [r] alone for a
 *  recipe of one model. The weights differ (the original, an uncensored edit), the launch is one. */
const fbVersions = (B, r) => (r.recipe == null ? [r] : fbRecipes(B).filter((x) => x.recipe === r.recipe));
/** ONE ROW PER RECIPE from rows `rs` (a filtered list): its name is the recipe's own model's; picking it picks the
 *  version it stands for — the first of `rs` that can run, else the first. */
function fbGrouped(B, rs) {
  const seen = new Set();
  return rs.filter((r) => { const k = r.recipe == null ? r.id : r.recipe; return seen.has(k) ? false : seen.add(k); })
    .map((r) => { const same = rs.filter((x) => x.id === r.id || (r.recipe != null && x.recipe === r.recipe)); return same.find((x) => x.lit) || r; });
}
/** The recipe's name, whichever version `r` is: its own model's. */
const fbRecipeName = (B, r) => fbPickName(fbVersions(B, r)[0] || r);
/** "Original / Uncensored", for a recipe's row; '' for one model. */
const fbVersionWords = (B, r) => { const vs = fbVersions(B, r); return vs.length > 1 ? vs.map((v) => v.version).join(' / ') : ''; };
/** THE VERSION SWITCH: one button a version, the picked one pressed, and its file's name under it; '' for one model. */
function fbVersionHtml(B, r) {
  const vs = fbVersions(B, r);
  if (vs.length < 2) return '';
  return `<span class="fb-seg" role="group" aria-label="Version">${vs.map((v) => `<button type="button" data-act="version" data-v="${fbEsc(v.id)}" aria-pressed="${v.id === r.id}"${v.lit ? '' : ` disabled title="${fbEsc(v.reason || '')}"`}>${fbEsc(v.version)}</button>`).join('')}</span><span class="fb-file">${fbEsc(r.file || '')}</span>`;
}
const fbRecipe = (B, id) => fbRecipes(B).find((r) => r.id === id) || null;
/** The REPLICAS of `s`'s model: every server of the same model ref (`model_id`, any box) — a model dropped on two boxes
 *  is two servers, `<name>` and `<name>-2` (placement.py). `s` alone when it names no model. Not all of them take
 *  requests: fbRoutable is the set the gateway spreads them across, fbIdleWhy says why one is not in it. */
const fbReplicas = (B, s) => (s.model_id ? fbServers(B).filter((x) => x.model_id === s.model_id) : [s]);
/** The replicas the gateway CAN send a request naming `s`'s model to — the gateway's own set, not the model's: a
 *  named request goes to every server serving that model on ANY load balancer (load_balancers.py `resolve` step 1,
 *  NAMED: candidates with `load_balancer is not None`, whichever), and the router picks the least busy of the live
 *  ones (router.py `_usable` = `b.live`, the candidates `pick` chooses from). The board states live as a serving
 *  phase (FB_ON: board.py `_servers`). Only a load balancer's LOOSE requests (step 5, `Table.group`) stay on its own
 *  servers — said on the row (fbShareWhy). [] when `s` itself takes none. */
const fbRoutable = (B, s) => (fbIdleWhy(s) ? [] : fbReplicas(B, s).filter((x) => !fbIdleWhy(x)));
/** Why replica `x` takes no requests at all ('' when it takes them): on no load balancer, or not serving (its phase
 *  word). */
function fbIdleWhy(x) {
  if (!x.load_balancer) return 'no load balancer';
  const ph = (x.phase || {}).name;
  return FB_ON.includes(ph) ? '' : (ph || 'state not stated');
}
/** What a serving replica `x` on another load balancer than `s` shares with it ('' on the same one): the requests
 *  naming the model (resolve step 1), not `s`'s load balancer's loose ones (step 5, Table.group). */
const fbShareWhy = (x, s) => (s.load_balancer && x.load_balancer !== s.load_balancer
  ? `on ${x.load_balancer} · only requests naming the model reach it; ${s.load_balancer}'s other requests do not` : '');
/** A replica's state in words for its details row: "2 of 8 busy" while it serves with stated seats, else its figure. */
function fbBusyWords(x, now) {
  if (FB_ON.includes((x.phase || {}).name) && x.seats && x.load_balancer) return `${x.busy == null ? '–' : x.busy} of ${x.seats} busy`;
  return fbPhase(x, now).figure;
}
const fbLbIdx = (B, name) => fbLbs(B).findIndex((l) => l.name === name);
const fbLbCol = (B, name) => `var(--lb-${Math.max(0, fbLbIdx(B, name)) % 4})`;
/** How many boxes one server spans, per place the recipe can start on now — widest first. */
const fbSpans = (r) => [...new Set((r.placements || []).map((p) => p.span))].sort((a, b) => b - a);
/** The places of span `n`: where it can start (`pl`) and where not, with why (`bl`; a place with no target is
 *  asked of every span). */
function fbEntries(r, n) {
  return { pl: (r.placements || []).filter((p) => p.span === n),
    bl: (r.blocked || []).filter((b) => b.span === n || b.span == null) };
}
/** Box name → {p: place} or {b: blocked} for the recipe being placed at span `n` (a place first). */
function fbVerdicts(r, n) {
  const v = {};
  const { pl, bl } = fbEntries(r, n);
  pl.forEach((p) => p.boxes.forEach((b) => { v[b] = { p }; }));
  bl.forEach((b) => b.boxes.forEach((x) => { if (!v[x]) v[x] = { b }; }));
  return v;
}
/** A box's memory figure, or what is missing. */
/** A box's memory figure as its card prints it (gateway.js `gb`): whole from 10 up, one decimal under — "77/119", not
 *  "77.2/118.8". On a board of three columns the longer figure took the room of the box's NAME in its tile (cut to
 *  "…", or gone: UX audit 2026-12-22). The exact figures stay in the tile's aria-label and in the box's details. */
const fbMemFig = (v) => (v >= 10 ? `${Math.round(v)}` : fbGb(v));
const fbMem = (b) => (b && b.memory_gib != null && b.used_gib != null ? `${fbMemFig(b.used_gib)}/${fbMemFig(b.memory_gib)} GB` : null);
/** Whether a box is answering: its hardware sender heard lately (the document's `reachable`). */
const fbDown = (b) => !!b && b.reachable === false;
/** A box whose setup has not passed (box_setup.py: incomplete, refused, unreachable, pending) — said on its tile
 *  before anything else, the refusal behind it (Phase A F10): it is what the operator fixes. */
const FB_SETUP_SAID = ['incomplete', 'refused', 'unreachable', 'pending'];
const fbSetupBad = (b) => !!b && FB_SETUP_SAID.includes(b.setup);
const fbSetupWords = (b) => `setup ${b.setup}${b.setup_reason ? ` — ${b.setup_reason}` : ''}`;

/** A new, empty view of this tab: idle, nothing open. */
function fbFreshUi() {
  // fold: the details' disclosure the operator opened ('files': a box's folders) — kept here, not in the DOM, because a
  // repaint (a poll, a save's answer) rewrites the details and would snap it shut under the operator's hand
  // pkWhy: the grey picker row whose whole reason is open; refused: the last refused Start ({kind, box, message,
  // open}) — kept, with the choice, until the choice changes
  return { mode: 'idle', recipe: null, picks: new Set(), lb: null, n: 1, pop: null, picker: null, toast: null, why: null,
    fold: null, pkWhy: null, refused: null };
}

// ── layout: real pixels for the card's width ─────────────────────────────────────────────────────────────────

/** Geometry for document `B` in view `ui` at width `W`; `tw(text, weight, size)` measures text. Top to bottom, the
 *  way a request travels: the gateway strip (its load balancers, then its own servers), one wire lane per load
 *  balancer, the groups' bands with their boxes side by side. A server on two boxes is ONE pill spanning them in the
 *  same row of each; one free row is always kept, so picking a model never moves the board. */
function fbLayout(B, ui, W, tw) {
  const P = 2;
  const ph = FB_PH;
  const rh = FB_RH;
  const L = { W, lb: {}, sv: {}, box: {}, links: [], ghosts: [], whys: [], rails: {}, verdict: {}, order: [] };
  const lbs = fbLbs(B);
  const servers = fbServers(B);
  const placing = ui.mode === 'placing';
  const r = placing ? fbRecipe(B, ui.recipe) : null;
  const verdict = r ? fbVerdicts(r, ui.n) : {};
  L.verdict = verdict;
  const gw = B.gateway;
  // THE GATEWAY STRIP
  const sx = P;
  const sy = 2;
  const sw = W - 2 * P;
  let x = sx + 10;
  let y = sy + 24;
  const flow = (w) => {
    if (x + w > sx + sw - 8 && x > sx + 10) { x = sx + 10; y += rh; }
    const o = { x, y, w: Math.min(w, sw - 20), h: ph };
    x += o.w + 6;
    return o;
  };
  lbs.forEach((l) => { L.lb[l.name] = flow(Math.ceil(tw(l.name, 600, FB_TS.name) + tw(String((l.servers || []).length), 500, FB_TS.text)) + 32 + FB_GAP); });
  x += 6;
  const onGw = servers.filter((s) => s.boxes && s.boxes.length === 1 && s.boxes[0] === gw);
  onGw.forEach((s) => { L.sv[s.name] = Object.assign(flow(tw(fbName(s)) + 30), { compact: true, strip: true }); });
  const gv = verdict[gw];
  if (gv && gv.p) L.ghosts.push(Object.assign(flow(ui.picks.has(fbKey(gv.p)) ? tw(fbPickName(r), 600) + 30 : 84), { p: gv.p, strip: true }));
  const sh = y + ph + 6 - sy;
  L.strip = { x: sx, y: sy, w: sw, h: sh, box: fbBox(B, gw) || { name: gw }, why: gv && gv.b ? fbBlockText(gv.b) : null };
  L.lane = (i) => sy + sh + 6 + i * 6;
  const gy = sy + sh + 8 + lbs.length * 6;
  // THE GROUPS: every group's boxes but the gateway (it is the strip); a group left empty is not drawn
  const groups = fbGroups(B).map((g) => ({ g, boxes: (g.boxes || []).filter((b) => b.name !== gw) }))
    .filter((o) => o.boxes.length);
  const nb = groups.reduce((a, o) => a + o.boxes.length, 0);
  const gap = 22;
  const ggap = 8;
  const unit = (sw - (groups.length - 1) * ggap - groups.reduce((a, o) => a + 12 + (o.boxes.length - 1) * gap, 0))
    / Math.max(1, nb);
  let gx = sx;
  const next = {};
  L.groups = [];
  groups.forEach((o) => {
    const gwid = 12 + o.boxes.length * unit + (o.boxes.length - 1) * gap;
    o.boxes.forEach((b, i) => { L.box[b.name] = { x: gx + 6 + i * (unit + gap), y: gy + 16, w: unit, b, g: o.g }; next[b.name] = 0; });
    if (o.g.link) for (let i = 0; i + 1 < o.boxes.length; i++) L.links.push({ g: o.g, a: L.box[o.boxes[i].name], b: L.box[o.boxes[i + 1].name] });
    L.groups.push({ g: o.g, x: gx, y: gy, w: gwid });
    gx += gwid + ggap;
  });
  // RAILS: one per load balancer with a server headed in the box (and the one the server being added joins)
  const railLbs = {};
  const addRail = (b, lb) => { if (lb == null || !L.box[b]) return; (railLbs[b] = railLbs[b] || new Set()).add(lb); };
  servers.forEach((s) => addRail((s.boxes || [])[0], s.load_balancer));
  if (r) fbEntries(r, ui.n).pl.forEach((p) => { if (ui.picks.has(fbKey(p))) addRail(p.boxes[0], ui.lb); });
  Object.keys(L.box).forEach((b) => {
    const list = [...(railLbs[b] || [])].sort((a, c) => fbLbIdx(B, a) - fbLbIdx(B, c));
    L.rails[b] = {};
    list.forEach((n, k) => { L.rails[b][n] = L.box[b].x + 6 + k * 5; });
    L.box[b].cx = L.box[b].x + 6 + Math.max(1, list.length) * 5 + 3;
  });
  // ROWS: a server on two boxes takes the same row in both
  const rowY = (b, row) => L.box[b].y + 32 + row * rh;
  const lastRow = {};
  const put = (boxes, span = 1) => {
    const row = Math.max(...boxes.map((b) => next[b]));
    boxes.forEach((b) => { next[b] = row + span; lastRow[b] = row + span - 1; });
    const a = L.box[boxes[0]];
    const z = L.box[boxes[boxes.length - 1]];
    return { x: a.cx, y: rowY(boxes[0], row), w: z.x + z.w - 6 - a.cx, h: ph + (span - 1) * rh };
  };
  // A REPLICA'S PILL (a ×n chip: fbRoutable) is TWO ROWS — its name on the first, the whole pill wide; the chip and its
  // figure on the second — so replicas of one model are told apart by name on a narrow tile; the box grows to hold it
  servers.forEach((s) => {
    const bs = (s.boxes || []).filter((b) => L.box[b]);
    if (!bs.length || L.sv[s.name] || bs.length !== (s.boxes || []).length) return;
    const two = fbRoutable(B, s).length > 1;
    L.sv[s.name] = Object.assign(put(bs, two ? 2 : 1), two ? { two: true } : {});
  });
  if (r) {
    const { pl, bl } = fbEntries(r, ui.n);
    pl.forEach((p) => { if (p.boxes.every((b) => L.box[b])) L.ghosts.push(Object.assign(put(p.boxes), { p })); });
    bl.forEach((b) => {
      const bs = b.boxes.filter((x) => L.box[x] && verdict[x] && verdict[x].b === b);
      if (bs.length) L.whys.push(Object.assign(put(bs), { b }));
    });
  }
  const rows = Math.max(1, ...Object.values(next)) + (r ? 0 : 1);
  const bh = 32 + rows * rh + 2;
  Object.keys(L.box).forEach((b) => { L.box[b].h = bh; L.box[b].free = lastRow[b] == null ? 0 : lastRow[b] + 1; });
  L.groups.forEach((o) => { o.h = 16 + bh + 6; });
  L.H = gy + 16 + bh + 6 + 2;
  return L;
}

/** What a grey box says on the board while placing: its cause's label, else (a kind not known) the sentence — whole in
 *  the box's details (a tap) and its aria-label. */
const fbBlockText = (b) => fbCause(b.kind) || b.reason;

/** The name of the recipe being placed, as the picker shows it. */
const fbPickName = (r) => (r ? r.model || r.name : '');

/** Text cut to `max` px with an ellipsis. */
function fbFit(t, max, tw, wt = 500, sz = FB_TS.text) {
  t = String(t);
  if (tw(t, wt, sz) <= max) return t;
  let s = t;
  while (s.length > 1 && tw(`${s}…`, wt, sz) > max) s = s.slice(0, -1);
  if (tw(`${s}…`, wt, sz) <= max) return `${s}…`;
  return tw('…', wt, sz) <= max ? '…' : '';    // not one letter fits: never drawn past `max`, over what follows it
}

/** A box tile's one line in `room` px: its NAME whole first, then its figure as far as it still fits beside the name —
 *  `figs` are the figure's forms, longest first (a memory figure with its unit, then without); none fitting, no figure
 *  is drawn (the tile's meter and its edge still say it, its hover says the words). Which box it is outranks how full
 *  it is: before, the figure was drawn whole and the name took the rest — "bo…", or nothing, on a board three boxes
 *  across (UX audit 2026-12-22). A name with no room even alone is cut (fbFit), never drawn past its room. `room` is
 *  the line's: from the name's start to the figure's right edge; FB_FIG_GAP stands between the two. */
function fbTileLine(name, figs, room, tw) {
  const nameW = tw(name, 600, FB_TS.name);
  if (nameW > room) return { name: fbFit(name, room, tw, 600, FB_TS.name), fig: '' };
  const fig = figs.find((f) => nameW + FB_FIG_GAP + fbFigW(tw, f) <= room);
  return { name, fig: fig || '' };
}
/** The width a figure is DRAWN at. The board's figures are tabular (fleet_board.css `.fb-net .fb-t-fig`): every digit
 *  is as wide as "0" — and the canvas `tw` measures on sets them proportional, so "111/119" measured 15 px short of
 *  what was drawn and a fit computed from it put the figure over the name beside it (re-audit 2026-12-22). */
const fbFigW = (tw, f) => tw(String(f).replace(/\d/g, '0'), 500, FB_TS.text);
/** The room kept between a tile's name and its figure, px: the two never read as one word. */
const FB_FIG_GAP = 8;

// ── the network, as SVG markup ───────────────────────────────────────────────────────────────────────────────

/** The SVG's inner markup for `B` in `ui` with layout `L`. Drawn in two layers: the ground (bands, cables, the
 *  boxes' faces, links, wires) and, over it, the MARKS in reading order — so Tab walks the load balancers, the gateway
 *  and its servers, then each box followed by its own servers. A box's mark is its name row and its free space (a
 *  hit area that never covers a pill); while placing, it is the whole box and the pills are inert. */
function fbSvg(B, ui, L, tw, now) {
  const g = [];
  const m = [];
  const placing = ui.mode === 'placing';
  const r = placing ? fbRecipe(B, ui.recipe) : null;
  const lbs = fbLbs(B);
  const selKey = ui.pop ? `${ui.pop.kind}:${ui.pop.id}` : '';
  const sel = (k) => (k === selKey ? ' fb-sel' : '');
  const vcls = (name) => {
    if (!placing) return '';
    const v = L.verdict[name];
    return v && v.p ? ` fb-lit${ui.picks.has(fbKey(v.p)) ? ' fb-picked' : ''}` : ' fb-off';
  };
  const boxAria = (b, extra) => {
    if (!placing) {
      const mem = fbMem(b);
      return `${b.name}${b.kind_label ? `, ${b.kind_label}` : ''}${fbSetupBad(b) ? `, setup ${b.setup}${b.setup_reason ? ` (${b.setup_reason})` : ''}` : ''}, ${fbDown(b) ? `not answering${b.reachable_reason ? ` (${b.reachable_reason})` : ''}`
        : mem ? `${fbGb(b.used_gib)} of ${fbGb(b.memory_gib)} GB used` : 'memory not reported'}${extra || ''}. Details`;
    }
    const v = L.verdict[b.name];
    if (v && v.p) {
      const mates = v.p.boxes.filter((x) => x !== b.name);
      return `${b.name}: ${fbPickName(r)} can run here${mates.length ? ` together with ${mates.join(', ')}` : ''}. ${ui.picks.has(fbKey(v.p)) ? 'Chosen' : 'Choose'}`;
    }
    return `${b.name}: cannot run ${fbPickName(r)} — ${v ? v.b.reason : 'the board states no place for it here'}`;
  };
  const meter = (b, x, y, w) => {
    if (!fbMem(b) || !b.memory_gib) return '';
    const f = Math.min(1, Math.max(0, b.used_gib / b.memory_gib));
    return `<rect class="fb-meter-bg" x="${x}" y="${y}" width="${w}" height="3" rx="1.5"/><rect class="fb-meter${f > FB_HOT ? ' fb-hot' : ''}" x="${x}" y="${y}" width="${Math.max(0, w * f)}" height="3" rx="1.5"/>`;
  };
  // a tile is narrow: its figure is two short words; the state and the refusal are its hover (a <title> on its mark
  // AND its face, so the whole tile shows it — between its pills too), label and details
  const figure = (b) => (fbSetupBad(b) ? 'not set up' : fbDown(b) ? 'not answering' : fbMem(b) || 'memory not reported');
  // the figure's forms for a tile's line (fbTileLine), longest first: a memory figure also without its unit — the
  // gateway strip's figure above carries the unit, the box's details the exact numbers; a state's words have one form
  // …and a state's words a short one: a state is never left unsaid for want of room (re-audit 2026-12-22 — with one
  // form "not set up" was dropped on a board three boxes across and the box looked healthy). Its whole words are the
  // tile's hover, its label and its details; its edge says it at any width (`fb-down`, `fb-unset`).
  const short = { 'not set up': 'unset', 'not answering': 'down', 'memory not reported': 'no memory' };
  // …and a memory figure a third, its share ("94%" — what the meter under it draws): on a board three boxes across
  // "111/119" has no room beside a name, and on a phone's no count has.
  const figures = (b) => {
    const f = figure(b);
    if (f !== fbMem(b)) return [f, short[f]];
    return [f, f.replace(/ GB$/, '')].concat(b.memory_gib > 0 ? [`${Math.round((100 * b.used_gib) / b.memory_gib)}%`] : []);
  };
  const edge = (b) => `${fbDown(b) ? ' fb-down' : ''}${fbSetupBad(b) ? ' fb-unset' : ''}`;
  const bad = (b) => fbSetupBad(b) || fbDown(b);
  // a tile's hover: the refusal of a box that is not set up; else what its line (`drawn`) does not say whole
  const hover = (b, drawn) => (fbSetupBad(b) ? `<title>${fbEsc(fbSetupWords(b))}</title>`
    : drawn && (drawn.name !== b.name || drawn.fig !== figure(b)) ? `<title>${fbEsc(`${b.name} · ${figure(b)}`)}</title>` : '');
  const lines = {};   // box → its tile's line as drawn (the mark's hover is the face's)

  // GROUND: bands, cables. A band is a box group — a CLUSTER (operator, 2026-12-04: the FLEET is every box, a cluster
  // a smaller group of boxes in it), labelled "cluster <name>", "· linked" when its boxes share a fast link.
  L.groups.forEach((o) => {
    g.push(`<rect class="fb-band" x="${o.x}" y="${o.y}" width="${o.w}" height="${o.h}" rx="12"/>`);
    g.push(`<text class="fb-t-faint" x="${o.x + o.w - 9}" y="${o.y + 12}" text-anchor="end">cluster ${fbEsc(o.g.name)}${o.g.link ? ' · linked' : ''}</text>`);
  });
  const st = L.strip;
  Object.values(L.box).forEach((b) => { g.push(`<path class="fb-cable" d="M${b.x + b.w / 2} ${st.y + st.h + 1}V${b.y - 1}"/>`); });
  // the gateway's face
  const gb = st.box;
  const gfig = figure(gb);
  g.push(`<g class="fb-face fb-strip${vcls(gb.name)}${edge(gb)}${sel(`box:${gb.name}`)}">${hover(gb)}
    <rect class="fb-bx" x="${st.x}" y="${st.y}" width="${st.w}" height="${st.h}" rx="12"/>
    <text class="fb-t-name" x="${st.x + 10}" y="${st.y + 16}">${fbEsc(fbFit(gb.name, st.w / 2 - 20, tw, 600, FB_TS.name))}<tspan class="${st.why ? 'fb-t-why' : 'fb-t-faint'}"> · ${fbEsc(fbFit(st.why || 'load balancers', st.w / 2 - 30, tw, 400, FB_TS.text))}</tspan></text>
    <text class="fb-t-fig${bad(gb) ? ' fb-t-bad' : ''}" x="${st.x + st.w - 10}" y="${st.y + 16}" text-anchor="end">${fbEsc(gfig)}</text>
    ${meter(gb, st.x + st.w - 10 - fbFigW(tw, gfig) - 46, st.y + 11, 38)}</g>`);
  // the boxes' faces
  Object.keys(L.box).forEach((k) => {
    const b = L.box[k];
    const bb = b.b;
    const v = L.verdict[k];
    // the name whole first, the figure as far as it fits beside it (fbTileLine): the line runs from the name's start —
    // further in on a tile with two rails — to the figure's right edge
    const line = fbTileLine(bb.name, figures(bb), b.x + b.w - 8 - b.cx, tw);
    lines[k] = line;
    g.push(`<g class="fb-face fb-boxface${vcls(k)}${edge(bb)}${sel(`box:${k}`)}">${hover(bb, line)}
      <rect class="fb-bx" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="10"/>
      <g${placing && !(v && v.p) ? ' class="fb-fade"' : ''}><text class="fb-t-name" x="${b.cx}" y="${b.y + 16}">${fbEsc(line.name)}</text>
      ${line.fig ? `<text class="fb-t-fig${bad(bb) ? ' fb-t-bad' : ''}" x="${b.x + b.w - 8}" y="${b.y + 16}" text-anchor="end">${fbEsc(line.fig)}</text>` : ''}
      ${meter(bb, b.cx, b.y + 22, b.x + b.w - 8 - b.cx)}</g></g>`);
  });
  // WIRES: one bus per load balancer; a drop into each box's rail, a stub to each of its servers
  lbs.forEach((l, i) => {
    const p = L.lb[l.name];
    const ly = L.lane(i);
    const px = p.x + 13;
    const xs = [px];
    const d = [`M${px} ${p.y + p.h}V${ly}`];
    const dp = [];
    const perBox = {};
    fbServers(B).filter((s) => s.load_balancer === l.name).forEach((s) => {
      const q = L.sv[s.name];
      if (!q) return;
      if (q.strip) { const xx = q.x + q.w / 2; xs.push(xx); d.push(`M${xx} ${ly}V${q.y + q.h}`); } else (perBox[s.boxes[0]] = perBox[s.boxes[0]] || []).push(q);
    });
    Object.keys(perBox).forEach((b) => {
      const xx = L.rails[b][l.name];
      const qs = perBox[b];
      xs.push(xx);
      d.push(`M${xx} ${ly}V${Math.max(...qs.map((q) => fbMid(q)))}`);
      qs.forEach((q) => d.push(`M${xx} ${fbMid(q)}H${q.x}`));
    });
    if (placing && ui.lb === l.name) {
      L.ghosts.filter((gh) => ui.picks.has(fbKey(gh.p))).forEach((gh) => {
        if (gh.strip) { const xx = gh.x + gh.w / 2; xs.push(xx); dp.push(`M${xx} ${ly}V${gh.y + gh.h}`); } else {
          const xx = L.rails[gh.p.boxes[0]][l.name];
          xs.push(xx);
          dp.push(`M${xx} ${ly}V${gh.y + gh.h / 2}H${gh.x}`);
        }
      });
    }
    d.push(`M${Math.min(...xs)} ${ly}H${Math.max(...xs)}`);
    g.push(`<path class="fb-wire" data-lb="${fbEsc(l.name)}" stroke="${fbLbCol(B, l.name)}" d="${d.join('')}"/>`);
    if (dp.length) g.push(`<path class="fb-wire fb-preview" data-lb="${fbEsc(l.name)}" stroke="${fbLbCol(B, l.name)}" d="${dp.join('')}"/>`);
  });

  // MARKS, in reading order
  lbs.forEach((l) => {
    const p = L.lb[l.name];
    const col = fbLbCol(B, l.name);
    const match = placing && r && r.task === l.task;
    const chosen = placing && ui.lb === l.name;
    const cls = placing ? (match ? ` fb-lit${chosen ? ' fb-chosen' : ''}` : ' fb-dim') : '';
    const n = (l.servers || []).length;
    const aria = placing ? (match ? `Load balancer ${l.name}: ${chosen ? 'chosen' : 'put the new server behind it'}` : `Load balancer ${l.name} takes ${fbTask(l.task)} only`)
      : `Load balancer ${l.name}, ${fbTask(l.task)}, ${fbPlural(n, 'server')}. Details`;
    m.push(`<g class="fb-lbp${cls}${sel(`lb:${l.name}`)}" data-kind="lb" data-id="${fbEsc(l.name)}" data-lb="${fbEsc(l.name)}" tabindex="0" role="button" aria-label="${fbEsc(aria)}" style="color:${col}">
      <rect class="fb-pl" x="${p.x}" y="${p.y}" width="${p.w}" height="${p.h}" rx="${p.h / 2}" stroke="${col}"/>
      ${chosen ? `<path d="M${p.x + 9} ${p.y + p.h / 2}h8M${p.x + 13} ${p.y + p.h / 2 - 4}v8" stroke="${col}" stroke-width="2" stroke-linecap="round"/>`
    : `<circle cx="${p.x + 13}" cy="${p.y + p.h / 2}" r="4.5" fill="${col}"/>`}
      <text class="fb-t-name" x="${p.x + 23}" y="${p.y + p.h / 2 + 4}">${fbEsc(fbFit(l.name, p.w - 23 - tw(String(n), 500, FB_TS.text) - 9 - FB_GAP, tw, 600, FB_TS.name))}</text>
      <text class="fb-t-fig" x="${p.x + p.w - 9}" y="${p.y + p.h / 2 + 4}" text-anchor="end">${n}</text></g>`);
  });
  const hitBox = (kind, id, aria, extraCls, rects, ring, title) => `<g class="fb-mark${extraCls}" data-kind="${kind}" data-id="${fbEsc(id)}" tabindex="0" role="button" aria-label="${fbEsc(aria)}">${title || ''}${rects.map((q) => `<rect class="fb-hit" x="${q.x}" y="${q.y}" width="${q.w}" height="${Math.max(0, q.h)}"/>`).join('')}<rect class="fb-ring" x="${ring.x}" y="${ring.y}" width="${ring.w}" height="${ring.h}" rx="${ring.rx}"/></g>`;
  // the gateway: its name row (the pills below it are marks of their own; while placing, its slot picks it too)
  m.push(hitBox('box', gb.name, boxAria(gb, ', runs the load balancers'), `${vcls(gb.name)}${sel(`box:${gb.name}`)}`,
    [{ x: st.x, y: st.y, w: st.w, h: 22 }], { x: st.x, y: st.y, w: st.w, h: st.h, rx: 12 }, hover(gb)));
  const pill = (s) => {
    const q = L.sv[s.name];
    if (!q) return;
    const ph = fbPhase(s, now);
    const fig = q.compact ? '' : ph.figure;
    const fw = fig ? tw(fig, 500, FB_TS.text) + 8 : 0;
    // ONE OF A MODEL'S REPLICAS: a ×n chip, and who the others are in its label. On a box tile its pill is two rows
    // (fbLayout `two`): the name on the first, the whole pill wide; the chip and then the figure on the second, FB_GAP
    // apart. On the gateway strip (one row, no figure) the chip ends the row and the name is ellipsized into the rest.
    // Either way the chip never leaves the pill, so stacked pills cannot collide.
    const reps = fbRoutable(B, s);
    const rep = reps.length > 1 ? `×${reps.length}` : '';
    const rw = rep ? tw(rep, 700, FB_TS.text) + 6 : 0;
    const my = q.two ? q.y + FB_PH / 2 : q.y + q.h / 2;
    const ry = q.y + q.h - FB_PH / 2;
    const chipX = q.two ? q.x + 20 : q.x + q.w - 6 - rw;
    const chip = rep ? `<g class="fb-rep"><rect x="${chipX}" y="${(q.two ? ry : my) - 7}" width="${rw}" height="14" rx="7"/><text class="fb-t-rep" x="${chipX + rw / 2}" y="${(q.two ? ry : my) + 4}" text-anchor="middle">${rep}</text></g>` : '';
    const nameW = q.two ? q.w - 26 : rep ? chipX - 3 - (q.x + 20) : q.w - 26 - fw;
    const figAt = q.two ? `x="${chipX + rw + FB_GAP}" y="${ry + 4}"` : `x="${q.x + q.w - 9}" y="${my + 4}" text-anchor="end"`;
    const dimmed = placing && !(s.boxes || []).every((b) => L.verdict[b] && L.verdict[b].p);
    const id = fbEsc(s.name);
    const prog = ph.progress != null ? `<clipPath id="fb-c-${id}"><rect x="${q.x}" y="${q.y}" width="${q.w}" height="${q.h}" rx="${FB_PH / 2}"/></clipPath><rect class="fb-prog" clip-path="url(#fb-c-${id})" x="${q.x}" y="${q.y}" width="${q.w * ph.progress}" height="${q.h}"/>` : '';
    const aria = `Server ${fbName(s)}, ${s.model || 'model not stated'}, ${ph.text}, on ${(s.boxes || []).join(' and ')}, ${s.load_balancer ? `answers on ${s.load_balancer}` : 'not behind a load balancer'}${rep ? `, one of ${reps.length} replicas of ${s.model || s.model_id} serving (${reps.map((x) => `${fbName(x)} on ${(x.boxes || []).join(' and ')}`).join(', ')})` : ''}. Details`;
    m.push(`<g class="fb-sv fb-st-${ph.cls}${q.strip ? ' fb-strip-sv' : ''}${dimmed ? ' fb-fade' : ''}${sel(`server:${s.name}`)}" data-kind="server" data-id="${id}" data-lb="${fbEsc(s.load_balancer || '')}" ${placing ? 'pointer-events="none"' : 'tabindex="0" role="button"'} aria-label="${fbEsc(aria)}">
      <rect class="fb-pl" x="${q.x}" y="${q.y}" width="${q.w}" height="${q.h}" rx="${FB_PH / 2}"/>${prog}
      ${fbIcon(ph.mark, q.x + 11, my)}
      <text x="${q.x + 20}" y="${my + 4}">${fbEsc(fbFit(fbName(s), nameW, tw))}</text>
      ${fig ? `<text class="fb-t-fig${fig === 'not used' ? ' fb-unused' : ''}" ${figAt}>${fbEsc(fig)}</text>` : ''}${chip}</g>`);
  };
  const servers = fbServers(B);
  servers.filter((s) => L.sv[s.name] && L.sv[s.name].strip).forEach(pill);
  L.groups.forEach((o) => {
    const names = Object.keys(L.box).filter((k) => L.box[k].g === o.g);
    names.forEach((k, i) => {
      const b = L.box[k];
      const freeY = b.y + 32 + b.free * FB_RH - 2;
      const rects = placing ? [{ x: b.x, y: b.y, w: b.w, h: b.h }]
        : [{ x: b.x, y: b.y, w: b.w, h: 28 }, { x: b.x, y: freeY, w: b.w, h: b.y + b.h - freeY }];
      m.push(hitBox('box', k, boxAria(b.b), `${vcls(k)}${sel(`box:${k}`)}`, rects, { x: b.x, y: b.y, w: b.w, h: b.h, rx: 10 }, hover(b.b, lines[k])));
      servers.filter((s) => L.sv[s.name] && !L.sv[s.name].strip && s.boxes[0] === k).forEach(pill);
      const ln = L.links.find((x) => x.a === b);
      if (ln && names[i + 1]) {
        const x1 = ln.a.x + ln.a.w;
        const x2 = ln.b.x;
        const yy = ln.a.y + 12;
        m.push(`<g class="fb-lnk${sel(`link:${o.g.name}`)}" data-kind="link" data-id="${fbEsc(o.g.name)}" tabindex="0" role="button" aria-label="${fbEsc(`${ln.a.b.name} and ${ln.b.b.name} are linked. Details`)}">
          <rect class="fb-hit fb-lhit" x="${x1 - 2}" y="${yy - 14}" width="${x2 - x1 + 4}" height="28" rx="6"/>
          <path class="fb-link" d="M${x1 + 3} ${yy - 3}H${x2 - 3}M${x1 + 3} ${yy + 3}H${x2 - 3}"/>
          <rect class="fb-port" x="${x1 - 2}" y="${yy - 6}" width="5" height="12" rx="1.5"/><rect class="fb-port" x="${x2 - 3}" y="${yy - 6}" width="5" height="12" rx="1.5"/></g>`);
      }
    });
  });
  // where the picked model can go (a tap there picks that box) — and, in full contrast, why it cannot
  L.ghosts.forEach((gh) => {
    const on = ui.picks.has(fbKey(gh.p));
    const my = gh.y + gh.h / 2;
    const label = on ? `✓ ${fbPickName(r)}` : gh.p.boxes.length > 1 ? '+ run across both boxes' : '+ run here';
    m.push(`<g class="fb-ghost${on ? ' fb-on' : ''}" data-kind="box" data-id="${fbEsc(gh.p.boxes[0])}" aria-hidden="true"><rect class="fb-pl" x="${gh.x}" y="${gh.y}" width="${gh.w}" height="${gh.h}" rx="${gh.h / 2}"/>
      <text x="${gh.x + gh.w / 2}" y="${my + 4}" text-anchor="middle">${fbEsc(fbFit(label, gh.w - 14, tw, 600))}</text></g>`);
  });
  L.whys.forEach((w) => m.push(`<text class="fb-t-why" x="${w.x + 2}" y="${w.y + w.h / 2 + 4}" aria-hidden="true">${fbEsc(fbFit(fbBlockText(w.b), w.w - 4, tw, 400, FB_TS.text))}</text>`));
  return g.join('') + m.join('');
}

// ── the header and the bar ───────────────────────────────────────────────────────────────────────────────────

/** The header's one line of figures. */
function fbSummary(B) {
  const nb = fbBoxes(B).length;
  const sv = fbServers(B);
  const on = sv.filter((s) => FB_ON.includes((s.phase || {}).name)).length;
  return `${fbPlural(nb, 'box', 'boxes')} · ${on} of ${fbPlural(sv.length, 'server')} on · ${fbPlural(fbLbs(B).length, 'load balancer')}`;
}

// ── the dock ─────────────────────────────────────────────────────────────────────────────────────────────────
/* THE DOCK (operator 2026-12-05: "make it small size in left column (load balancer, port details one) but position
 * fixed bottom left, allow click to open full size modal"): the board itself lives in a modal (#fb-modal); what stays
 * on the page is a small fixed card at the bottom-left, as wide as the grid's left column, that opens it.
 *
 * WHY A SUMMARY AND NOT A SHRUNK BOARD: the board is drawn for ~420 px; in a ~13rem column a scaled copy puts its 12 px
 * words at ~6 px — a picture nobody can read, and a second SVG to keep in step. The dock says the same facts at a size
 * that reads: each load balancer with its port and how many of its servers are on, each box's memory used of total,
 * and the failed / loading counts — each with a mark (triangle failed, dashed ring loading), never colour alone.
 * Collapsed (this browser's choice) and on a phone it is one pill: on of all, plus the failed / loading marks.
 *
 * Read from the same document as the board (fbState.B), nothing worked out: a figure the document lacks is said as
 * missing ("no port", "not answering"), and a board that cannot be read shows its reason — never a last-known count. */

/** The dock's facts: {lbs: [{name, port, on, of, col}], boxes: [{name, used, total, hot, down}], on, of, bad, busy}.
 *  `on` serving (fbPhase mark ok, a pending removal not), `bad` failed, `busy` on its way up (starting, waiting,
 *  provisioning: marks spin / wait). An LB's `of` is the servers that answer on it (`load_balancer`). */
function fbDockFacts(B, now) {
  const sv = fbServers(B);
  const mark = (s) => fbPhase(s, now).mark;
  const lbs = fbLbs(B).map((l) => {
    const on = sv.filter((s) => s.load_balancer === l.name);
    return { name: l.name, port: l.endpoint && l.endpoint.port != null ? l.endpoint.port : null,
      on: on.filter((s) => mark(s) === 'ok').length, of: on.length, col: fbLbCol(B, l.name) };
  });
  const boxes = fbBoxes(B).map((b) => {
    const has = b.memory_gib != null && b.used_gib != null;
    return { name: b.name, used: has ? b.used_gib : null, total: has ? b.memory_gib : null,
      hot: has && b.memory_gib > 0 && b.used_gib / b.memory_gib > FB_HOT, down: fbDown(b) };
  });
  return { lbs, boxes, on: sv.filter((s) => mark(s) === 'ok').length, of: sv.length,
    bad: sv.filter((s) => mark(s) === 'bad').length, busy: sv.filter((s) => fbLive(s, now) && mark(s) !== 'ok').length };
}

/** The failed and loading counts, each with its mark ("" for a zero). */
const fbDockMarks = (f) => (f.bad ? `<span class="fb-dk-n fb-dk-t-bad"><i class="fb-dk-mk fb-dk-bad" aria-hidden="true"></i>${f.bad} failed</span>` : '')
  + (f.busy ? `<span class="fb-dk-n fb-dk-t-warn"><i class="fb-dk-mk fb-dk-spin" aria-hidden="true"></i>${f.busy} loading</span>` : '');

/** The pill (collapsed, and the open dock's head line): servers on of all and the marks; the reason when the board
 *  cannot be read; "reading…" before the first document. It says WHAT is on: the grid's Boxes head beside it counts
 *  boxes ("boxes on 4/4"), and a bare "3/4 on" under that read as the two disagreeing (UX audit 2026-12-22). */
function fbDockPill(B, error, now) {
  if (!B) {
    return error ? `<span class="fb-dk-n fb-dk-t-bad"><i class="fb-dk-mk fb-dk-bad" aria-hidden="true"></i>can't reach the gateway</span>`
      : '<span class="fb-dk-faint">reading…</span>';
  }
  const f = fbDockFacts(B, now);
  return `<span class="fb-dk-n"><i class="fb-dk-mk fb-dk-ok" aria-hidden="true"></i>${f.on}/${f.of} on</span>${fbDockMarks(f)}`;
}

/** The open dock's lines under its head (whose pill has the on / failed / loading counts): the load balancers
 *  (dot · name · :port · on/of), then the boxes (name · used/total GB, a meter). "" before a document (the pill says
 *  why). */
function fbDockHtml(B, error, now) {
  if (!B) return '';
  const f = fbDockFacts(B, now);
  const lbs = f.lbs.map((l) => `<span class="fb-dk-row"><i class="fb-dk-dot" style="background:${fbEsc(l.col)}" aria-hidden="true"></i>`
    + `<span class="fb-dk-name">${fbEsc(l.name)}</span><span class="fb-dk-port${l.port == null ? ' fb-dk-faint' : ''}">${l.port == null ? 'no port' : `:${fbEsc(l.port)}`}</span>`
    + `<span class="fb-dk-fig">${l.on}/${l.of}</span></span>`).join('');
  const boxes = f.boxes.map((b) => {
    const pc = b.used != null && b.total > 0 ? Math.min(100, Math.round(b.used / b.total * 100)) : null;
    const fig = b.down ? '<span class="fb-dk-fig fb-dk-t-bad">not answering</span>'
      : b.used == null ? '<span class="fb-dk-fig fb-dk-faint">no memory figure</span>'
        : `<span class="fb-dk-fig${b.hot ? ' fb-dk-t-warn' : ''}">${fbMemFig(b.used)}/${fbMemFig(b.total)} GB</span>`;
    return `<span class="fb-dk-row fb-dk-box${b.hot ? ' fb-dk-hot' : ''}"><span class="fb-dk-name">${fbEsc(b.name)}</span>${fig}`
      + (pc != null && !b.down ? `<i class="fb-dk-meter" aria-hidden="true"><i style="width:${pc}%"></i></i>` : '') + '</span>';
  }).join('');
  return `<span class="fb-dk-group">${lbs}</span><span class="fb-dk-group">${boxes}</span>`;
}

/** Whether Esc inside the modal belongs to the board (its details, its picker, a placing to cancel — fbEscape) rather
 *  than closing the modal: the board's own layer closes first, the modal on the next Esc. */
const fbDockBusy = (ui) => !!(ui.pop || ui.picker || ui.mode === 'placing');

/** The places chosen for the recipe being placed. */
function fbPicks(B, ui) {
  const r = fbRecipe(B, ui.recipe);
  return r ? fbEntries(r, ui.n).pl.filter((p) => ui.picks.has(fbKey(p))) : [];
}

/** What a place still needs before it can run, in the document's words (provision: each step — its phase, what, its
 *  box —, the bytes moved, and a send that REPLACES another build of the tag on a box, both ids: Phase A F5). A verify
 *  in place moves no bytes, so it adds no GB (F2). */
function fbProvision(picks) {
  const steps = picks.flatMap((p) => p.provision || []);
  if (!steps.length) return '';
  const bytes = steps.reduce((a, s) => a + (typeof s.bytes === 'number' ? s.bytes : 0), 0);
  const what = [...new Set(steps.map((s) => `${s.phase ? `${s.phase} ` : ''}${s.what} on ${s.box}`))].join(', ');
  const replaced = steps.filter((s) => s.replaces_said).map((s) => ` · ${s.replaces_said}`).join('');
  return ` · first: ${what}${bytes ? ` (${fbGb(bytes / 1e9)} GB)` : ''}${replaced}`;
}

/** The bar: the one sentence about what is happening, and its one or two buttons. `now`: epoch seconds. */
function fbBarHtml(B, ui, now) {
  if (ui.mode === 'placing') {
    const r = fbRecipe(B, ui.recipe);
    if (!r) return '<span class="fb-msg fb-bad">the model being placed is no longer on the board</span><button class="fb-btn" type="button" data-act="cancel">Cancel</button>';
    const picks = fbPicks(B, ui);
    const spans = fbSpans(r);
    const lbs = fbLbs(B).filter((l) => l.task === r.task);
    const npl = fbEntries(r, ui.n).pl.length;
    const msg = ui.refused ? fbRefusedHtml(ui.refused)
      : ui.why ? `<span class="fb-bad">${fbEsc(ui.why)}</span>`
      : picks.length ? `<b>${fbPlural(picks.length, 'server')}</b>: ${fbEsc(picks.map((p) => p.boxes.join(' + ')).join(', '))}${fbEsc(fbProvision(picks))}`
        : `<b>${fbEsc(fbPickName(r))}</b>${r.size_gib != null ? ` · ${fbGb(r.size_gib)} GB` : ''} — ${ui.n > 1 ? 'tap the linked boxes' : npl > 1 ? 'tap a lit box, or two' : 'tap the lit box'}`;
    let h = `<span class="fb-msg">${msg}</span>${fbVersionHtml(B, r)}`;
    if (spans.length > 1) {
      h += `<span class="fb-seg" role="group" aria-label="How many boxes per server">${spans.map((n) => `<button type="button" data-act="n" data-v="${n}" aria-pressed="${ui.n === n}">${n > 1 ? `Across ${n} boxes` : '1 box each'}</button>`).join('')}</span>`;
    }
    h += `<label class="fb-on">answers on <select data-act="lb" aria-label="Load balancer the new server answers on">${lbs.map((l) => `<option value="${fbEsc(l.name)}"${ui.lb === l.name ? ' selected' : ''}>${fbEsc(l.name)}</option>`).join('')}
      <option value=""${ui.lb ? '' : ' selected'}>nothing yet</option><option value="+">+ new load balancer</option></select></label>
      <button class="fb-btn fb-pri" type="button" data-act="go"${picks.length ? '' : ' disabled'}>Start${picks.length > 1 ? ` ${picks.length}` : ''}</button><button class="fb-btn" type="button" data-act="cancel">Cancel</button>`;
    return h;
  }
  const sv = fbServers(B);
  const t = ui.toast;
  const going = sv.find((s) => s.removing_at);
  const moving = sv.find((s) => fbPhase(s, now).cls === 'busy');
  const failed = sv.find((s) => fbPhase(s, now).cls === 'failed');
  if (going) return `<span class="fb-msg"><b>${fbEsc(fbName(going))}</b> · ${fbEsc(fbPhase(going, now).text)}</span><button class="fb-btn" type="button" data-act="keep" data-id="${fbEsc(going.name)}">Undo</button>`;
  if (t && t.bad) return `<span class="fb-msg fb-bad">${fbEsc(t.text)}</span>`;
  if (moving) return `<span class="fb-msg"><b>${fbEsc(fbName(moving))}</b> on ${fbEsc(moving.boxes.join(' + '))}${moving.load_balancer ? ` → ${fbEsc(moving.load_balancer)}` : ''} · ${fbEsc(fbPhase(moving, now).text)}</span>`;
  if (failed) return `<span class="fb-msg fb-bad"><b>${fbEsc(fbName(failed))}</b> ${fbEsc(fbPhase(failed, now).text)}</span>${failed.can_stop ? `<button class="fb-btn" type="button" data-act="retry" data-id="${fbEsc(failed.name)}">Retry</button>` : ''}`;
  if (t) return `<span class="fb-msg">${fbEsc(t.text)}</span>`;
  return '<span class="fb-msg fb-hint">Tap anything for details · “Add recipe” shows where it fits</span>';
}

/** A refused Start, in the bar: "Not started — <the cause's label>", "why" opening the gateway's whole sentence, and a
 *  box's missing folders linked to its "Where files are kept". A kind the board does not label: the whole sentence. */
function fbRefusedHtml(f) {
  const label = fbCause(f.kind);
  if (!label) return `<span class="fb-bad"><b>Not started</b> — ${fbEsc(f.message)}</span>`;
  const where = f.kind === 'no_store' && f.box
    ? `<button class="fb-link" type="button" data-act="folders" data-id="${fbEsc(f.box)}">Set ${fbEsc(f.box)}’s folders</button>` : '';
  return `<span class="fb-bad"><b>Not started</b> — ${fbEsc(label)}${f.box ? ` (${fbEsc(f.box)})` : ''}</span><button class="fb-link" type="button" data-act="refusedWhy" aria-expanded="${!!f.open}">${f.open ? 'hide' : 'why'}</button>${where}${f.open ? `<span class="fb-full">${fbEsc(f.message)}</span>` : ''}`;
}

/** POST /lb/servers for the places chosen: ONE call, `placements` (all or nothing), the load balancer chosen
 *  before Start — a name, or null for "nothing yet". A one-box place names its box; a wider one its group. */
function fbStartBody(B, ui) {
  const picks = fbPicks(B, ui);
  return { recipe: ui.recipe,
    placements: picks.map((p) => Object.assign({ group: p.group }, p.span === 1 ? { box: p.boxes[0] } : {}, { target: p.target })),
    load_balancer: ui.lb || null };
}

/** A new load balancer's name for task `task`: the task's own word, then -2, -3 … past every name taken. */
function fbNewLbName(B, task) {
  const taken = new Set(fbLbs(B).map((l) => l.name));
  let name = String(task);
  for (let i = 2; taken.has(name); i++) name = `${task}-${i}`;
  return name;
}

// ── details ──────────────────────────────────────────────────────────────────────────────────────────────────

/** A load balancer's order as the document states it: its `loose` entries (a name, or names walked as one), then
 *  the servers attached outside the order — reached by name only. */
function fbOrder(l) {
  const loose = Array.isArray(l.loose) ? l.loose : [];
  const inOrder = new Set(loose.flat());
  return { loose, byName: (l.servers || []).filter((n) => !inOrder.has(n)) };
}

/** A server's REPLICAS in its details (fbReplicas): every server of its model, each with its box, its port and its
 *  state — one the gateway sends nothing saying why (fbIdleWhy), one on another load balancer what it shares
 *  (fbShareWhy) — the others one tap away; and, when two or more
 *  take requests (fbRoutable), how the gateway shares them. '' for a model served once. */
function fbReplicasHtml(B, s, now) {
  const reps = fbReplicas(B, s);
  if (reps.length < 2) return '';
  const model = s.model || s.model_id;
  const live = fbRoutable(B, s);
  const why = (x) => { const w = fbIdleWhy(x); const sh = w ? '' : fbShareWhy(x, s);
    return w ? ` · takes no requests: ${fbEsc(w)}` : sh ? ` · ${fbEsc(sh)}` : ''; };
  return `<dt>Replicas</dt><dd><ol class="fb-reps">${reps.map((x) => `<li><span>${fbEsc(fbName(x))} <small>${fbEsc((x.boxes || []).join(' + '))} · ${x.port != null ? `port ${fbEsc(x.port)}` : 'port not stated'} · ${fbEsc(fbBusyWords(x, now))}${why(x)}</small></span>${x.name === s.name ? ''
    : `<button class="fb-mini" type="button" data-act="open" data-v="server:${fbEsc(x.name)}" aria-label="Open ${fbEsc(fbName(x))}">›</button>`}</li>`).join('')}</ol>
    ${live.length > 1 ? `<p class="fb-note">the gateway sends each request that names ${fbEsc(model)} to the least busy of the ${live.length} serving</p>` : ''}</dd>`;
}

/** The open element's details: header, facts, actions (each the API's own route). */
function fbPopHtml(B, ui, now) {
  if (!ui.pop) return '';
  const { kind, id } = ui.pop;
  const head = (t, k, badge) => `<h3><span class="fb-ttl">${fbEsc(t)}</span> ${badge || ''}<span class="fb-kind">${fbEsc(k)}</span><button class="fb-x" type="button" data-act="close" aria-label="Close">×</button></h3>`;
  const sv = fbServers(B);
  if (kind === 'server') {
    const s = sv.find((x) => x.name === id);
    if (!s) return '';
    const ph = fbPhase(s, now);
    const bc = { serving: 'fb-b-ok', failed: 'fb-b-bad', stopped: 'fb-b-off', unknown: 'fb-b-off', removing: 'fb-b-off' }[ph.cls] || 'fb-b-warn';
    const lbs = fbLbs(B).filter((l) => s.task == null || l.task === s.task);
    const mem = s.memory_gib ? Object.entries(s.memory_gib).map(([b, v]) => `${fbGb(v)} GB on ${b}`).join(', ') : 'not estimated yet';
    let h = head(fbName(s), 'server', `<span class="fb-badge ${bc}">${fbEsc(ph.word)}</span>`) + `<dl>
      <dt>Model</dt><dd>${fbEsc(s.model || s.model_id || 'not stated by the gateway')}</dd>
      <dt>Runs on</dt><dd>${fbEsc((s.boxes || []).join(' + '))}${(s.boxes || []).length > 1 ? ' (one server on two boxes)' : ''}</dd>
      ${fbReplicasHtml(B, s, now)}
      <dt>Right now</dt><dd>${fbEsc(ph.text)}</dd>
      <dt>Answers on</dt><dd><select data-act="attach" data-id="${fbEsc(s.name)}" aria-label="Load balancer ${fbEsc(fbName(s))} answers on">${lbs.map((l) => `<option value="${fbEsc(l.name)}"${s.load_balancer === l.name ? ' selected' : ''}>${fbEsc(l.name)}</option>`).join('')}<option value=""${s.load_balancer ? '' : ' selected'}>nothing — not used</option></select></dd></dl>`;
    // stop and remove each say why they cannot, in their own words (one reason for both is said once)
    if (!s.can_stop && s.stop_reason) h += `<p class="fb-note">${fbEsc(s.stop_reason)}</p>`;
    if (!s.can_remove && s.remove_reason && !(!s.can_stop && s.remove_reason === s.stop_reason)) h += `<p class="fb-note">${fbEsc(s.remove_reason)}</p>`;
    h += '<div class="fb-acts">';
    const sid = fbEsc(s.name);
    if (s.removing_at) h += `<button class="fb-btn" type="button" data-act="keep" data-id="${sid}">Undo remove</button>`;
    else {
      if (s.can_stop && ph.cls === 'failed') h += `<button class="fb-btn fb-pri" type="button" data-act="retry" data-id="${sid}">Retry</button>`;
      if (s.can_stop && (ph.cls === 'stopped' || ph.cls === 'unknown')) h += `<button class="fb-btn fb-pri" type="button" data-act="start" data-id="${sid}">Start</button>`;
      if (s.can_stop && ph.cls !== 'stopped' && ph.cls !== 'failed') h += `<button class="fb-btn" type="button" data-act="stop" data-id="${sid}">Stop</button>`;
      if (s.can_remove) h += `<button class="fb-btn fb-danger" type="button" data-act="remove" data-id="${sid}">Remove</button>`;
    }
    h += `<button class="fb-btn" type="button" data-act="charts" data-id="${sid}">Charts &amp; settings</button></div>`;
    h += `<details><summary>More</summary><dl>
      ${s.can_stop ? `<dt>Name</dt><dd><input type="text" value="${fbEsc(fbName(s))}" data-act="label" data-id="${sid}" aria-label="Name of ${fbEsc(fbName(s))} on the board"></dd>` : ''}
      <dt>At once</dt><dd>${s.seats ? `${s.seats} ${FB_SEAT_WORDS[s.task] || 'chats'}` : 'not stated yet'}</dd>
      <dt>Uses</dt><dd>${fbEsc(mem)}</dd></dl></details>`;
    return h;
  }
  if (kind === 'lb') {
    const l = fbLbs(B).find((x) => x.name === id);
    if (!l) return '';
    const lid = fbEsc(l.name);
    const n = (l.servers || []).length;
    let h = head(l.name, 'load balancer', `<span class="fb-badge fb-b-off">${fbEsc(fbTask(l.task))}</span>`) + `<dl>
      <dt>Apps call it</dt><dd><code>${lid}</code> <button class="fb-mini" type="button" data-act="copy" data-v="${lid}">Copy</button></dd>
      ${(l.names || []).length ? `<dt>Also</dt><dd>${(l.names || []).map((x) => `<code>${fbEsc(x)}</code>`).join(' ')}</dd>` : ''}</dl>`;
    if (n) {
      const { loose, byName } = fbOrder(l);
      const label = (e) => (Array.isArray(e) ? e.join(' + ') : e);
      const fig = (name) => { const s = sv.find((x) => x.name === name); return s ? `${s.boxes.join(' + ')} · ${fbPhase(s, now).figure}` : ''; };
      h += `<p class="fb-note">${loose.length > 1 ? 'The first server with room takes the request.' : 'One server answers every request that names no model.'}</p><ol>`
        + loose.map((e, i) => `<li><span>${fbEsc(label(e))} <small>${fbEsc(Array.isArray(e) ? '' : fig(e))}</small></span>${loose.length > 1 ? `<button class="fb-mini" type="button" data-act="lbMove" data-id="${lid}" data-v="${i}" data-d="-1" aria-label="Move ${fbEsc(label(e))} up"${i ? '' : ' disabled'}>↑</button><button class="fb-mini" type="button" data-act="lbMove" data-id="${lid}" data-v="${i}" data-d="1" aria-label="Move ${fbEsc(label(e))} down"${i < loose.length - 1 ? '' : ' disabled'}>↓</button>` : ''}</li>`).join('')
        + byName.map((x) => `<li><span>${fbEsc(x)} <small>${fbEsc(fig(x))} · by name only</small></span></li>`).join('') + '</ol>';
    } else h += `<p class="fb-note">No server behind it yet. Requests to <code>${lid}</code> are refused until one is added.</p>`;
    h += `<p class="fb-note"><label><input type="checkbox" data-act="lbDefault" data-id="${lid}"${l.default ? ' checked disabled' : ''}> ${fbEsc(fbTask(l.task))} requests that name no model come here</label></p>
      <div class="fb-acts"><button class="fb-btn fb-pri" type="button" data-act="addTo" data-id="${lid}">+ Add recipe</button>${n ? '' : `<button class="fb-btn fb-danger" type="button" data-act="lbDelete" data-id="${lid}">Delete</button>`}</div>`;
    return h;
  }
  if (kind === 'box') {
    const g = fbGroups(B).find((x) => (x.boxes || []).some((b) => b.name === id));
    const b = g ? g.boxes.find((x) => x.name === id) : null;
    if (!b) return '';
    const on = sv.filter((s) => (s.boxes || []).includes(id));
    const mates = g.boxes.filter((x) => x.name !== id).map((x) => x.name);
    // placing: a box the model cannot run on says why here, whole (the board shows only the cause's label on it)
    const placingR = ui.mode === 'placing' ? fbRecipe(B, ui.recipe) : null;
    const verdict = placingR ? fbVerdicts(placingR, ui.n)[id] : null;
    const notHere = placingR && !(verdict && verdict.p)
      ? `<p class="fb-note fb-not-here"><b>${fbEsc(fbPickName(placingR))}</b> cannot run here — ${fbEsc(verdict ? verdict.b.reason : 'the board states no place for it here')}</p>` : '';
    let h = `${head(b.name, id === B.gateway ? 'gateway box' : 'box')}${notHere}<dl>
      <dt>Kind</dt><dd>${fbEsc(b.kind_label || 'not stated in the fleet file')}</dd>
      <dt>Memory</dt><dd>${fbDown(b) ? `<span class="fb-t-bad">not answering</span> — ${fbEsc(b.reachable_reason || '')}` : fbMem(b) ? `${fbGb(b.used_gib)} of ${fbGb(b.memory_gib)} GB in use · ${fbGb(b.memory_gib - b.used_gib)} GB free` : 'not reported'}</dd>
      ${mates.length ? `<dt>Linked to</dt><dd>${fbEsc(mates.join(', '))}${g.link ? '' : ' (same cluster, not linked)'}</dd>` : ''}
      ${id === B.gateway ? `<dt>Role</dt><dd>runs the load balancers (${fbLbs(B).map((l) => fbEsc(l.name)).join(', ') || 'none yet'})</dd>` : ''}
      ${b.setup ? `<dt>Setup</dt><dd>${fbEsc(b.setup)}${b.setup_reason ? ` — ${fbEsc(b.setup_reason)}` : ''}</dd>` : ''}</dl>`;
    h += on.length ? `<ol>${on.map((s) => `<li><span>${fbEsc(fbName(s))} <small>${fbEsc(s.model || '')}</small></span><small>${fbEsc(fbPhase(s, now).figure)}</small><button class="fb-mini" type="button" data-act="open" data-v="server:${fbEsc(s.name)}" aria-label="Open ${fbEsc(fbName(s))}">›</button></li>`).join('')}</ol>`
      : '<p class="fb-note">Nothing runs here. “Add recipe” shows what fits.</p>';
    h += `<details data-fold="files"${ui.fold === 'files' ? ' open' : ''}><summary>Where files are kept</summary><dl>
      <dt>Models</dt><dd><input type="text" value="${fbEsc(b.storage ? b.storage.models : '')}" placeholder="not set yet" data-act="storage" data-id="${fbEsc(b.name)}" data-v="models" aria-label="Models folder on ${fbEsc(b.name)}"></dd>
      <dt>Images</dt><dd><input type="text" value="${fbEsc(b.storage ? b.storage.images : '')}" placeholder="not set yet" data-act="storage" data-id="${fbEsc(b.name)}" data-v="images" aria-label="Images folder on ${fbEsc(b.name)}"></dd></dl>
      <p class="fb-note">${b.storage ? '' : 'No folders set for this box yet: fill in both. '}A model already in its folder is not fetched again. Saved to the fleet file; everything else about this box is set there.</p></details>`;
    return h;
  }
  if (kind === 'link') {
    const g = fbGroups(B).find((x) => x.name === id);
    if (!g) return '';
    const names = g.boxes.map((b) => b.name);
    const span = sv.filter((s) => (s.boxes || []).length > 1 && s.boxes.every((b) => names.includes(b)));
    const known = g.boxes.every((b) => fbMem(b));
    return `${head(names.join(' + '), 'linked boxes')}<p class="fb-note">These boxes are joined by a fast direct cable, so a model too large for one box can run across them as one server.</p>
      <dl><dt>Cluster</dt><dd>${fbEsc(g.name)}</dd><dt>Together</dt><dd>${known ? `${fbGb(g.boxes.reduce((a, b) => a + b.memory_gib, 0))} GB · ${fbGb(g.boxes.reduce((a, b) => a + b.memory_gib - b.used_gib, 0))} GB free` : 'not every box reports its memory'}</dd>
      <dt>Across them</dt><dd>${span.length ? span.map((s) => `${fbEsc(fbName(s))} (${fbEsc(fbPhase(s, now).figure)})`).join(', ') : 'nothing yet'}</dd></dl>
      <p class="fb-note">Which boxes are linked is set in the fleet file.</p>`;
  }
  return '';
}

/** The picker: every recipe by task — lit (where it fits) or grey with the document's one reason; grey rows are
 *  not choosable. `ui.picker.lb`: opened from a load balancer, so only its task. */
function fbPickerHtml(B, ui) {
  if (!ui.picker) return '';
  const forLb = ui.picker.lb ? fbLbs(B).find((l) => l.name === ui.picker.lb) : null;
  let h = `<div class="fb-pk-head">Add recipe${forLb ? `<small>behind ${fbEsc(forLb.name)}</small>` : ''}<button class="fb-x" type="button" data-act="close" aria-label="Close">×</button></div>`;
  const tasks = [...new Set(fbRecipes(B).map((r) => r.task))];
  let rows = 0;
  tasks.forEach((task) => {
    if (forLb && forLb.task !== task) return;
    const rs = fbGrouped(B, fbRecipes(B).filter((r) => r.task === task));
    h += `<div class="fb-pk-group">${fbEsc(fbTask(task))}</div>`;
    rs.forEach((r) => {
      rows += 1;
      const spans = fbSpans(r);
      const fits = (r.placements || []).map((p) => p.boxes.join(' + ') + (spans.length > 1 && p.span > 1 ? ' as one' : ''));
      if ((r.placements || []).length) {
        h += `<button class="fb-pk-row" type="button" data-recipe="${fbEsc(r.id)}" aria-disabled="false"><span class="fb-nm">${fbEsc(fbRecipeName(B, r))}</span><span class="fb-sz">${r.size_gib != null ? `${fbGb(r.size_gib)} GB` : ''}</span>
        <span class="fb-why">${fbVersionWords(B, r) ? `${fbEsc(fbVersionWords(B, r))} · ` : ''}fits ${fbEsc(fits.slice(0, 3).join(' · '))}</span></button>`;
        return;
      }
      // NOT AVAILABLE: a tag, the cause's label (its kind) and "why" — a tap opens the gateway's whole sentence; a kind
      // the board does not label shows that sentence at once, whole
      const c = fbRowCause(r);
      const label = fbCause(c.kind);
      const open = ui.pkWhy === r.id;
      h += `<button class="fb-pk-row fb-pk-off" type="button" data-recipe="${fbEsc(r.id)}" aria-disabled="true"${label ? ` aria-expanded="${open}"` : ''}><span class="fb-nm">${fbEsc(fbRecipeName(B, r))}</span><span class="fb-sz">${r.size_gib != null ? `${fbGb(r.size_gib)} GB` : ''}</span>
        <span class="fb-why"><span class="fb-tag"><svg class="fb-lock" viewBox="0 0 10 12" aria-hidden="true"><path d="M2.5 5V3.5a2.5 2.5 0 0 1 5 0V5"/><rect x="1" y="5" width="8" height="6.5" rx="1.2"/></svg>not available</span>${label
          ? ` ${fbEsc(c.prefix + label)}<span class="fb-more">${open ? 'hide' : 'why'}</span></span>${open ? `<span class="fb-why-full">${fbEsc(c.text)}</span>` : ''}`
          : `</span><span class="fb-why-full">${fbEsc(c.text)}</span>`}</button>`;
    });
  });
  if (!rows) h += `<p class="fb-note">${forLb ? `No model of ${fbEsc(fbTask(forLb.task))} is in the recipe library.` : 'The recipe library has no model this gateway can start.'}</p>`;
  return h;
}

/** Why a picker row cannot be chosen: `{kind, text, prefix}` — a grey recipe's own reason, or (lit, no place free now)
 *  its first place's, said as "no room right now — …". */
function fbRowCause(r) {
  if (!r.lit) return { kind: r.kind, text: r.reason, prefix: '' };
  const b = (r.blocked || [])[0];
  return b ? { kind: b.kind, text: `no room right now — ${b.reason}`, prefix: 'no room right now — ' }
    : { kind: null, text: 'no place free right now', prefix: '' };
}

// ── the DOM half ─────────────────────────────────────────────────────────────────────────────────────────────

/** This tab's board: the last document (null when it could not be read: `error` says why), the view, the opener a
 *  closed popover hands the focus back to. */
const fbState = { B: null, error: null, ui: fbFreshUi(), opener: null, read: 0, inflight: null, again: false,
  down: false, dirty: false, sayTimer: null };
const fbEl = (id) => (typeof document !== 'undefined' && document && document.getElementById ? document.getElementById(id) : null);
const fbNow = () => Date.now() / 1000;

/** What else a page draws from the board's document (registered by its own script), called after every read. */
const fbReadHooks = [];

/** Read GET /lb/board — at most one at a time; a read asked for meanwhile runs after it. A refused or failed read
 *  REPLACES the picture with its reason (no last-known board). */
function fbRefresh() {
  if (fbState.inflight) { fbState.again = true; return fbState.inflight; }
  fbState.read = Date.now();
  fbState.inflight = fetch('/lb/board', { headers: { Accept: 'application/json' } })
    .then(async (r) => {
      let j = null;
      try { j = await r.json(); } catch (e) { /* the status is the word */ }
      if (!r.ok) throw new Error((j && j.error && j.error.message) || `GET /lb/board answered HTTP ${r.status}`);
      return j;
    })
    .then((doc) => { fbState.B = doc; fbState.error = null; }, (e) => { fbState.B = null; fbState.error = e.message || String(e); })
    .finally(() => {
      fbState.inflight = null;
      fbRender();
      // whatever else a page draws from the same document is drawn at once, not a status tick later (review 2026-12-05):
      // it registers here — the board names none of them
      fbReadHooks.forEach((f) => f());
      if (fbState.again) { fbState.again = false; fbRefresh(); }
    });
  return fbState.inflight;
}

/** gateway.js, on every status the stream hands it: the board's clock. The document is read on every page that loads
 *  this file — the board and the grid on `/`, the Recipe runner on /legacy (operator 2026-12-05: the runner moved
 *  there, the board stayed); drawing the board is `fbRender`'s, and it draws only where the board is. */
function renderFleetBoard() {
  if (Date.now() - fbState.read >= FB_GAP_MS) fbRefresh();
}

/** One write through the API: its answer, or the refusal in the API's own words in the bar (red, FB_SAY_BAD_MS).
 *  The board is read again either way. */
/** What a refusal the operator may override (`overridable`) is sent again with — NO dialog (operator 2026-12-05:
 *  "just info, not alert"; the warning is a hover title on the place and its button): a drop waits for its place to be
 *  free (inform.WAIT), a switch starts anyway. null: not overridable, said as a refusal. */
function overridableRetry(err, isDrop) {
  if (!err || err.overridable !== true) return null;
  return isDrop ? 'wait' : 'anyway';
}

/** The warnings a Start went past, said after its own words. */
function warnedText(j) {
  const w = (j && j.warnings) || [];
  return w.length ? ` — started anyway: ${w.join('; ')}` : '';
}

async function fbSend(method, url, body, okText, onRefused) {
  // onRefused(error): the caller says the refusal itself (a refused Start keeps the choice, fbGo) — else the bar does
  let ok = false;
  let j = null;
  const refused = (err) => (onRefused ? onRefused(err) : fbSay(err.message, true));
  try {
    const r = await fetch(url, { method, headers: { 'Content-Type': 'application/json' }, body: body == null ? undefined : JSON.stringify(body) });
    try { j = await r.json(); } catch (e) { /* no body */ }
    ok = r.ok;
    // INFORM, NEVER REFUSE (lb inform.py): a guard's refusal the operator may override is sent again at once — a drop
    // (POST /lb/servers) waits for its place, a switch starts anyway; the warnings travel in the answer
    if (!ok && method === 'POST' && body && !body.anyway && !body.wait) {
      const choice = overridableRetry(j && j.error, url === '/lb/servers');
      if (choice) return fbSend(method, url, Object.assign({}, body, { [choice]: true }), okText, onRefused);
    }
    if (ok && j && j.waiting) {
      fbSay('Queued — starts once the box is free');
      fbRefresh();
      return j;
    }
    if (!ok) refused(Object.assign({}, (j && j.error) || {}, { message: (j && j.error && j.error.message) || `${method} ${url} answered HTTP ${r.status}` }));
    else if (okText) fbSay((typeof okText === 'function' ? okText(j) : okText) + warnedText(j), !!(j && j.warnings && j.warnings.length));
  } catch (e) {
    refused({ message: `${method} ${url}: ${e.message || e}` });
  }
  fbRefresh();
  return ok ? (j || {}) : null;
}

function fbSay(text, bad) {
  fbState.ui.toast = { text, bad: !!bad };
  clearTimeout(fbState.sayTimer);
  fbState.sayTimer = setTimeout(() => { fbState.ui.toast = null; fbRender(); fbSayPaint(); }, bad ? FB_SAY_BAD_MS : FB_SAY_MS);
  fbRender();
  fbSayPaint();
}

/** THE BOARD'S WORDS OUTSIDE ITS MODAL (review 2026-12-05): the grid's writes (box_grid.js bgStart / bgAct) say their
 *  answer through fbSay, whose bar (#fb-bar) is inside the board's modal — closed while the operator works the grid,
 *  so a refusal expired unseen. The same toast (one source: `ui.toast`) is drawn in the dock's status line and in the
 *  run modal's (#bg-modal-say) too; "" when nothing is said. */
function fbSayHtml(t) {
  return t ? `<span class="fb-dk-say${t.bad ? ' fb-dk-t-bad' : ''}">${fbEsc(t.text)}</span>` : '';
}
function fbSayPaint() {
  const h = fbSayHtml(fbState.ui.toast);
  ['fb-dock-say', 'bg-modal-say'].forEach((id) => { const el = fbEl(id); if (el && el.innerHTML !== h) el.innerHTML = h; });
}

const fbSrv = (n) => `/lb/servers/${encodeURIComponent(n)}`;

/** A button's action (`data-act`) — every write is the API's own route. */
function fbAct(act, d) {
  const ui = fbState.ui;
  const B = fbState.B || {};
  const id = d.id;
  if (act === 'close') return fbClose();
  if (act === 'cancel') return fbCancel();
  if (act === 'go') return fbGo();
  if (act === 'refusedWhy') { if (ui.refused) ui.refused.open = !ui.refused.open; return fbRender(); }
  if (act === 'folders') { ui.fold = 'files'; return fbOpen('box', id, fbState.opener); }
  if (act === 'retryRead') return fbRefresh();
  if (act === 'version') {
    ui.recipe = d.v; ui.picks.clear(); ui.why = null; ui.refused = null;
    const spans = fbSpans(fbRecipe(B, d.v));
    if (!spans.includes(ui.n)) ui.n = spans[0];
    return fbRender();
  }
  if (act === 'n') {
    ui.n = +d.v; ui.picks.clear(); ui.why = null; ui.refused = null;
    const now = fbEntries(fbRecipe(B, ui.recipe), ui.n).pl;
    if (now.length === 1) ui.picks.add(fbKey(now[0]));
    return fbRender();
  }
  if (act === 'open') { const [k, ...rest] = String(d.v).split(':'); return fbOpen(k, rest.join(':'), fbState.opener); }
  if (act === 'addTo') { ui.pop = null; ui.picker = { lb: id }; fbRender(); return fbFocusFirstRow(); }
  if (act === 'copy') {
    if (typeof navigator !== 'undefined' && navigator.clipboard) navigator.clipboard.writeText(d.v).catch(() => {});
    return fbSay(`Copied “${d.v}”`);
  }
  if (act === 'charts') { fbClose(); if (typeof selectTab === 'function') selectTab(id, true); return undefined; }
  if (act === 'stop') return fbSend('POST', fbSrv(id), { enabled: false }, `${id} stopped · its memory is free again`);
  if (act === 'start') return fbSend('POST', fbSrv(id), { enabled: true }, `${id} starting`);
  if (act === 'retry') return fbSend('POST', `${fbSrv(id)}/retry`, null, `${id} asked up again`);
  if (act === 'remove') return fbSend('DELETE', fbSrv(id), null);
  if (act === 'keep') return fbSend('POST', `${fbSrv(id)}/keep`, null, `${id} stays`);
  if (act === 'lbMove') {
    const l = fbLbs(B).find((x) => x.name === id);
    const loose = fbOrder(l).loose.slice();
    const i = +d.v;
    const j = i + +d.d;
    if (j < 0 || j >= loose.length) return undefined;
    [loose[i], loose[j]] = [loose[j], loose[i]];
    return fbSend('POST', `/lb/load-balancers/${encodeURIComponent(id)}`, { loose });
  }
  if (act === 'lbDelete') {
    return fbSend('DELETE', `/lb/load-balancers/${encodeURIComponent(id)}`, null, `Load balancer ${id} deleted`)
      .then((ok) => { if (ok) { ui.pop = null; fbRender(); } });
  }
  return undefined;
}

/** A field's change (`data-act`): the load balancer while placing, a server's load balancer, a default, a name. */
function fbChange(t) {
  const ui = fbState.ui;
  const B = fbState.B || {};
  const { act, id } = t.dataset || {};
  if (act === 'lb') {
    if (t.value === '+') {
      const r = fbRecipe(B, ui.recipe);
      const name = fbNewLbName(B, r.task);
      return fbSend('POST', '/lb/load-balancers', { task: r.task, name }, `New load balancer “${name}” — apps call it by that name`)
        .then((ok) => { if (ok) ui.lb = name; fbRender(); });
    }
    ui.lb = t.value || null;
    ui.refused = null;
    return fbRender();
  }
  if (act === 'attach') {
    return t.value ? fbSend('POST', `${fbSrv(id)}/attach`, { load_balancer: t.value }, `${id} now answers on ${t.value}`)
      : fbSend('POST', `${fbSrv(id)}/detach`, null, `${id} is not used until it is put behind a load balancer`);
  }
  // a box's folder: saved to the fleet file (POST /lb/boxes/<box>/storage); a box with none yet waits for both
  if (act === 'storage') {
    const b = fbBox(B, id);
    const value = String(t.value).trim();
    const other = t.dataset.v === 'models' ? 'images' : 'models';
    const body = { [t.dataset.v]: value };
    if (!(b && b.storage)) {
      const o = t.closest ? t.closest('dl').querySelector(`[data-v="${other}"]`) : null;
      const ov = o ? String(o.value).trim() : '';
      if (!ov) return fbSay(`${id}: fill in the ${other} folder too — a box's folders are saved together the first time`);
      body[other] = ov;
    }
    return fbSend('POST', `/lb/boxes/${encodeURIComponent(id)}/storage`, body, `${id}: folders saved to the fleet file`);
  }
  if (act === 'lbDefault') return fbSend('POST', `/lb/load-balancers/${encodeURIComponent(id)}`, { default: true });
  if (act === 'label') { const label = String(t.value).trim(); return fbSend('POST', `${fbSrv(id)}/label`, { label }, `Shown as ${label}`); }
  return undefined;
}

/** Start: ONE POST for every place chosen (fbStartBody). Placing ends; the pills come from the next document. */
function fbGo() {
  const ui = fbState.ui;
  const body = fbStartBody(fbState.B || {}, ui);
  if (!body.placements.length) return undefined;
  ui.refused = null;
  // a REFUSED Start keeps the choice (the model, its places, the load balancer) and says its cause in one line — the
  // gateway's `kind` labelled, its whole sentence behind "why", a box's missing folders one tap from where they are set
  return fbSend('POST', '/lb/servers', body, (j) => {
    Object.assign(ui, { mode: 'idle', recipe: null, picks: new Set(), why: null, refused: null });
    const names = ((j && j.servers) || []).map((x) => x.server);
    return `Starting ${names.join(', ')}${body.load_balancer ? ` → ${body.load_balancer}` : ' · not used until it is put behind a load balancer'}`;
  }, (err) => {
    ui.refused = { kind: err.kind == null ? null : err.kind, box: err.box || null, message: err.message, open: false };
    fbRender();
  });
}

/** A grey picker row's "why": its whole reason open, or closed again; the focus stays on the row. */
function fbWhyRow(id) {
  const ui = fbState.ui;
  ui.pkWhy = ui.pkWhy === id ? null : id;
  fbRender();
  const row = document.querySelector(`#fb-picker [data-recipe="${CSS.escape(id)}"]`);
  if (row && row.focus) row.focus({ preventScroll: true });
}

/** Escape: an open details card or picker closes first; with neither open, placing is cancelled. */
function fbEscape(e) {
  if (e.key !== 'Escape') return;
  if (fbState.ui.pop || fbState.ui.picker) fbClose(); else if (fbState.ui.mode === 'placing') fbCancel();
}

/** A placing ended (Esc, Cancel, the modal closed): idle, nothing picked, no refusal left. */
const fbEndPlacing = (ui) => Object.assign(ui, { mode: 'idle', recipe: null, picks: new Set(), why: null, refused: null });

/** The board's modal closed — by Esc, the backdrop or its × (which fbDockBusy does not hold back): what was open on the
 *  board closes with it and a placing ends, as Esc's would — never a "placing" left behind a closed modal. */
function fbModalClosed(ui) {
  if (ui.pop || ui.picker) { ui.pop = null; ui.picker = null; ui.fold = null; }
  if (ui.mode === 'placing') fbEndPlacing(ui);
}

function fbCancel() {
  fbEndPlacing(fbState.ui);
  fbRender();
  const add = fbEl('fb-add');
  if (add && add.focus) add.focus({ preventScroll: true });
}

/** Picking a lit recipe: placing. Exactly one place it fits → already chosen, Start one tap away. */
function fbPick(recipeId, lbName) {
  const B = fbState.B || {};
  const r = fbRecipe(B, recipeId);
  if (!r || !r.lit || !(r.placements || []).length) return;
  const lbs = fbLbs(B).filter((l) => l.task === r.task);
  const spans = fbSpans(r);
  Object.assign(fbState.ui, { mode: 'placing', recipe: recipeId, picks: new Set(), n: spans[0],
    lb: lbName || (lbs.length === 1 ? lbs[0].name : null), pop: null, picker: null, why: null, refused: null });
  const now = fbEntries(r, fbState.ui.n).pl;
  if (now.length === 1) fbState.ui.picks.add(fbKey(now[0]));
  fbRender();
  const go = document.querySelector('#fb-bar [data-act="go"]');
  if (go && !go.disabled) go.focus({ preventScroll: true });
}

/** A tap on a box while placing: chosen / unchosen — or, where it cannot run, its details open with the whole
 *  reason (the board itself shows only the reason's short label there). */
function fbToggleBox(name, from) {
  const ui = fbState.ui;
  const r = fbRecipe(fbState.B || {}, ui.recipe);
  if (!r) return undefined;
  const v = fbVerdicts(r, ui.n)[name];
  if (!(v && v.p)) { ui.why = null; return fbOpen('box', name, from); }
  const k = fbKey(v.p);
  if (ui.picks.has(k)) ui.picks.delete(k); else ui.picks.add(k);
  ui.why = null; ui.refused = null;
  return fbRender();
}

function fbOpen(kind, id, from) {
  fbState.opener = from || document.activeElement;
  Object.assign(fbState.ui, { picker: null, pop: { kind, id } });
  fbRender();
  const x = document.querySelector('#fb-pop .fb-x');
  if (x) x.focus({ preventScroll: true });
}

function fbClose() {
  const ui = fbState.ui;
  const had = ui.pop || ui.picker;
  ui.pop = null; ui.picker = null; ui.fold = null;
  fbRender();
  const o = fbState.opener;
  if (had && o) {
    const svg = fbEl('fb-net');
    const k = o.dataset && o.dataset.kind && svg ? svg.querySelector(`[data-kind="${o.dataset.kind}"][data-id="${CSS.escape(o.dataset.id)}"][tabindex]`) : o;
    if (k && k.focus) k.focus({ preventScroll: true });
  }
}

function fbFocusFirstRow() {
  const f = document.querySelector('#fb-picker .fb-pk-row:not([aria-disabled="true"])') || document.querySelector('#fb-picker .fb-x');
  if (f) f.focus({ preventScroll: true });
}

/** A tap (or Enter / Space) on a mark. */
function fbHit(g) {
  const { kind, id } = g.dataset;
  const ui = fbState.ui;
  const B = fbState.B || {};
  if (ui.mode === 'placing') {
    if (kind === 'box') return fbToggleBox(id, g);
    if (kind === 'lb') {
      const l = fbLbs(B).find((x) => x.name === id);
      const r = fbRecipe(B, ui.recipe);
      if (l && r && l.task !== r.task) ui.why = `${id} takes ${fbTask(l.task)} only`; else { ui.lb = ui.lb === id ? null : id; ui.why = null; ui.refused = null; }
      return fbRender();
    }
    return undefined;
  }
  if (ui.pop && ui.pop.kind === kind && ui.pop.id === id) return fbClose();
  return fbOpen(kind, id, g);
}

// text measure: the page's own font, on a canvas
let fbCv = null;
function fbTw(t, wt = 500, sz = FB_TS.text) {
  if (!fbCv) {
    const c = document.createElement('canvas');
    fbCv = { ctx: c.getContext('2d'), font: getComputedStyle(fbEl('fleet-board')).fontFamily };
  }
  fbCv.ctx.font = `${wt} ${sz}px ${fbCv.font}`;
  return fbCv.ctx.measureText(String(t)).width;
}

/** Markup set only when it changed: an unchanged part keeps its focus and its clicks. */
const fbSet = (el, h) => { if (el && el._fb !== h) { el._fb = h; el.innerHTML = h; } };
const fbNarrow = () => typeof innerWidth === 'number' && innerWidth < FB_SHEET_W;

/** Draw everything from fbState. Held while a pointer is down (drawn at its release). */
function fbRender() {
  const host = fbEl('fleet-board');
  if (!host || typeof document === 'undefined') return;
  if (fbState.down) { fbState.dirty = true; return; }
  const svg = fbEl('fb-net');
  const bar = fbEl('fb-bar');
  const pop = fbEl('fb-pop');
  const picker = fbEl('fb-picker');
  const scrim = fbEl('fb-scrim');
  const stage = fbEl('fb-stage');
  const sum = fbEl('fb-sum');
  const add = fbEl('fb-add');
  const fail = fbEl('fb-fail');
  const a = document.activeElement;
  const key = a && a.closest && a.closest('#fb-net') && a.dataset ? `[data-kind="${a.dataset.kind}"][data-id="${CSS.escape(a.dataset.id || '')}"][tabindex]` : null;
  const act = a && a.dataset && a.dataset.act && !a.matches('input,select') && (bar.contains(a) || pop.contains(a))
    ? { host: bar.contains(a) ? bar : pop, sel: `[data-act="${a.dataset.act}"]${a.dataset.v ? `[data-v="${CSS.escape(a.dataset.v)}"]` : ''}${a.dataset.d ? `[data-d="${a.dataset.d}"]` : ''}` } : null;
  const B = fbState.B;
  const ui = fbState.ui;
  const now = fbNow();
  host.hidden = false;
  if (!B) {
    // NO DOCUMENT, NO PICTURE: the reason and a Retry, never the last board seen
    stage.hidden = true; bar.hidden = true; add.hidden = true; pop.hidden = true; picker.hidden = true; scrim.hidden = true;
    sum.textContent = '';
    fail.hidden = false;
    fbSet(fail, fbState.error ? `<span class="fb-bad">Can't reach the gateway — ${fbEsc(fbState.error)}</span><button class="fb-btn" type="button" data-act="retryRead">Retry</button>`
      : '<span class="fb-hint">reading the board…</span>');
    fbDockPaint();
    return;
  }
  fail.hidden = true; stage.hidden = false; bar.hidden = false;
  if (ui.mode === 'placing' && !fbRecipe(B, ui.recipe)) Object.assign(ui, { mode: 'idle', recipe: null, picks: new Set() });
  sum.textContent = fbSummary(B);
  add.hidden = ui.mode === 'placing';
  // the SVG's own width (the stage's less its padding): one viewBox unit is one CSS pixel, so a 28 px pill is 28 px
  const W = Math.max(260, Math.floor(svg.getBoundingClientRect().width));
  const L = fbLayout(B, ui, W, fbTw);
  svg.setAttribute('viewBox', `0 0 ${W} ${L.H}`);
  svg.style.height = `${L.H}px`;
  fbSet(svg, fbSvg(B, ui, L, fbTw, now));
  if (!(bar.contains(a) && a.matches && a.matches('select'))) fbSet(bar, fbBarHtml(B, ui, now));
  if (ui.pop && !fbPopHtml(B, ui, now)) ui.pop = null;
  if (!ui.pop) pop.hidden = true;
  else if (!(pop.contains(a) && a.matches && a.matches('input,select'))) {
    fbSet(pop, fbPopHtml(B, ui, now));
    pop.hidden = false;
    fbPlace(pop, svg.querySelector(`[data-kind="${ui.pop.kind}"][data-id="${CSS.escape(ui.pop.id)}"][tabindex]`));
  }
  if (!ui.picker) picker.hidden = true;
  else {
    fbSet(picker, fbPickerHtml(B, ui));
    picker.hidden = false;
    picker.classList.toggle('fb-sheet', fbNarrow());
    if (!fbNarrow()) fbPlace(picker, add, true);
  }
  scrim.hidden = !((ui.pop || ui.picker) && fbNarrow());
  fbDockPaint();
  if (key) { const e = svg.querySelector(key); if (e && e !== a) e.focus({ preventScroll: true }); } else if (act) { const e = act.host.querySelector(act.sel); if (e && e !== a) e.focus({ preventScroll: true }); }
}

// ── the dock and the board's modal (the DOM half of THE DOCK, above) ─────────────────────────────────────────────

/** The dock's fold, this browser's choice (its storage, key `lb.boardDock`: "pill" | "open"); every touch wrapped — a
 *  browser that keeps nothing shows the dock open and folds it for the visit only. */
const FB_DOCK_KEY = 'lb.boardDock';
const fbDockStore = {
  get() { try { return typeof localStorage !== 'undefined' ? localStorage.getItem(FB_DOCK_KEY) : null; } catch (e) { return null; } },
  set(v) { try { localStorage.setItem(FB_DOCK_KEY, v); } catch (e) { /* this browser keeps nothing: the fold lasts the visit */ } },
};

/** THE OPEN DOCK NEVER COVERS THE GRID (review 2026-12-05: at 560–720 px it sat over the box cards, over a Fleet tile
 *  in a narrow column too, and in the matrix the row heads scrolled under it). It is open only in the room the grid
 *  leaves it — the row-head column (box_grid.css `.bg-heads`, drawn from 720 px of the Fleet section; `col`: its left /
 *  right, null when not drawn) starting under the dock's left edge, and as wide as FB_DOCK_MIN_W from there — and while
 *  no row head's words (`heads`: their top / bottom) pass under it; else the pill, until they have passed. `dk`: where
 *  the open dock would stand (its left, top, bottom). Answers the open dock's width (it ends where the column ends, so
 *  it never reaches the first box), or 0 for the pill. Pure. */
const FB_DOCK_MIN_W = 140;
const FB_DOCK_GUTTER = 40;
function fbDockFits(dk, col, heads) {
  if (!col || col.left > dk.left + FB_DOCK_GUTTER) return 0;
  const w = Math.floor(col.right - dk.left);
  if (w < FB_DOCK_MIN_W) return 0;
  return heads.some((h) => h.bottom > dk.top && h.top < dk.bottom) ? 0 : w;
}

/** THE OPEN DOCK'S HEIGHT, as the room is tested with it: the last one measured on a dock that was OPEN AND HAD ITS
 *  LINES (`lines`: how many its body holds). The markup's dock is open and empty until the board's document is read —
 *  its head line alone, 58px — and that was taken for the open height: the room for 58px was there, the dock opened
 *  to its real 200 over the row heads, and the next tick folded it again; on every load (the Playwright audit,
 *  2026-12-22). A pill is no measure either. Pure. */
const fbDockOpenH = (last, open, lines, h) => (open && lines > 0 ? h : last);

/** The operator's fold (`lb.boardDock`), and the room the page leaves now: the dock drawn open only with both. The
 *  open dock's height is the last one measured (`fbDockOpenH`; the page's reserve, 15rem, before any). */
const fbDock = { fold: 'open', openH: 0 };
function fbDockRoom() {
  const dock = fbEl('fb-dock');
  if (!dock || typeof window === 'undefined') return;
  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
  const r = dock.getBoundingClientRect();
  const body = fbEl('fb-dock-body');
  fbDock.openH = fbDockOpenH(fbDock.openH, dock.dataset.fold === 'open', body ? body.childElementCount : 0, r.height);
  const dk = { left: r.left, top: r.bottom - (fbDock.openH || 15 * rem), bottom: r.bottom };
  const hs = document.querySelector('#lb-backends.bg-headed > .bg-heads');
  const col = hs && hs.getClientRects().length && getComputedStyle(hs).display !== 'none' ? hs.getBoundingClientRect() : null;
  // a head's words: its own lines, not its grid area (a head stretches the whole row's height)
  const heads = col ? [...hs.querySelectorAll('.bg-head > *, .bg-hcap')].map((e) => e.getBoundingClientRect()).filter((x) => x.height > 0) : [];
  const w = fbDockFits(dk, col, heads);
  const fold = fbDock.fold === 'pill' || !w ? 'pill' : 'open';
  if (dock.dataset.room !== (w ? 'yes' : 'none')) dock.dataset.room = w ? 'yes' : 'none';
  if (w) dock.style.setProperty('--fb-dock-w', `${w}px`);
  if (dock.dataset.fold !== fold) dock.dataset.fold = fold;
  if (dock.dataset.pref !== fbDock.fold) dock.dataset.pref = fbDock.fold;
}
let fbDockQueued = false;
const fbDockSchedule = () => {
  if (fbDockQueued || typeof requestAnimationFrame !== 'function') return;
  fbDockQueued = true;
  requestAnimationFrame(() => { fbDockQueued = false; fbDockRoom(); fbDockPaint(); });
};

/** Draw the dock from fbState (called by every fbRender): its pill, its lines, the fold's state. */
function fbDockPaint() {
  const dock = fbEl('fb-dock');
  if (!dock) return;
  const now = fbNow();
  fbSet(fbEl('fb-dock-pill'), fbDockPill(fbState.B, fbState.error, now));
  fbSet(fbEl('fb-dock-body'), fbDockHtml(fbState.B, fbState.error, now));
  const fold = fbDock.fold === 'pill';
  const t = fbEl('fb-dock-fold');
  if (t) {
    t.setAttribute('aria-expanded', String(!fold));
    t.setAttribute('aria-label', fold ? 'Unfold' : 'Fold');
    t.title = fold ? 'Unfold: load balancers, boxes' : 'Fold to a pill';
  }
  const open = fbEl('fb-dock-open');
  // the button's name says what it opens and what the dock shows now; its lines are read as its description
  // (index.html aria-describedby="fb-dock-body": a label replaces a button's content as its name)
  if (open) open.setAttribute('aria-label', `Open the board, full size: ${(fbEl('fb-dock-pill') || {}).textContent || ''}`);
  fbSayPaint();
}

/** Open the board in its modal: shown first, then drawn at its real width (a closed dialog has none). */
function fbModalOpen() {
  const d = fbEl('fb-modal');
  if (!d || d.open) return;
  d.showModal();
  fbRender();
}

/** A popover beside its anchor, kept inside the viewport; a bottom sheet on a narrow screen. */
function fbPlace(el, anchor, right) {
  const narrow = fbNarrow();
  el.classList.toggle('fb-sheet', narrow);
  if (narrow) { el.style.left = ''; el.style.top = ''; return; }
  const host = fbEl('fleet-board');
  const f = host.getBoundingClientRect();
  const an = (anchor || host).getBoundingClientRect();
  const w = el.offsetWidth;
  const hgt = el.offsetHeight;
  const minL = 6 - f.left;
  const maxL = innerWidth - 6 - w - f.left;
  let left = right ? an.right - f.left - w : an.left - f.left;
  let top = an.bottom - f.top + 6;
  if (!right && an.height > 80) { top = an.top - f.top + 30; left = an.left - f.left + 24; }
  if (an.bottom + 6 + hgt > innerHeight - 6 && an.top - 6 - hgt > 6 && !(an.height > 80)) top = an.top - f.top - 6 - hgt;
  left = Math.min(Math.max(minL, left), Math.max(minL, maxL));
  el.style.left = `${left}px`;
  el.style.top = `${top}px`;
}

/** Hover or focus on a load balancer or a server: everything not on that load balancer dims. */
function fbDimTo(lb) {
  const svg = fbEl('fb-net');
  if (!svg || fbState.ui.mode === 'placing') return;
  svg.querySelectorAll('.fb-wire,.fb-sv,.fb-lbp').forEach((x) => x.classList.toggle('fb-dim', lb != null && x.dataset.lb !== lb));
}

(() => {
  const host = fbEl('fleet-board');
  if (!host || !host.addEventListener) return;
  const svg = fbEl('fb-net');
  const picker = fbEl('fb-picker');
  svg.addEventListener('click', (e) => { const g = e.target.closest('[data-kind]'); if (g) fbHit(g); });
  svg.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    const g = e.target.closest('[data-kind]');
    if (g) { e.preventDefault(); fbHit(g); }
  });
  svg.addEventListener('pointerover', (e) => { const g = e.target.closest('[data-lb]'); if (g && g.dataset.lb) fbDimTo(g.dataset.lb); });
  svg.addEventListener('pointerout', () => fbDimTo(null));
  svg.addEventListener('focusin', (e) => { const g = e.target.closest('[data-lb]'); fbDimTo(g && g.dataset.lb ? g.dataset.lb : null); });
  svg.addEventListener('focusout', () => fbDimTo(null));
  fbEl('fb-add').addEventListener('click', (e) => {
    fbState.opener = e.currentTarget;
    fbState.ui.pop = null;
    fbState.ui.picker = fbState.ui.picker ? null : {};
    fbRender();
    if (fbState.ui.picker) fbFocusFirstRow();
  });
  picker.addEventListener('click', (e) => {
    const r = e.target.closest('[data-recipe]');
    if (r) {
      // a lit row places; a grey one opens (or closes) its whole reason — it is never chosen
      if (r.getAttribute('aria-disabled') !== 'true') fbPick(r.dataset.recipe, fbState.ui.picker && fbState.ui.picker.lb);
      else fbWhyRow(r.dataset.recipe);
      return;
    }
    if (e.target.closest('[data-act="close"]')) fbClose();
  });
  picker.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    const rows = [...picker.querySelectorAll('.fb-pk-row')];
    const i = rows.indexOf(document.activeElement);
    const n = rows[(i + (e.key === 'ArrowDown' ? 1 : rows.length - 1)) % rows.length];
    if (n) { e.preventDefault(); n.focus(); }
  });
  fbEl('fb-scrim').addEventListener('click', fbClose);
  host.addEventListener('click', (e) => {
    const b = e.target.closest('button[data-act]');
    if (b && !b.disabled && !picker.contains(b)) fbAct(b.dataset.act, b.dataset);
  });
  // a disclosure opened or closed in the details: remembered for the next repaint (fbFreshUi `fold`)
  host.addEventListener('toggle', (e) => {
    const d = e.target;
    if (!(d && d.dataset && d.dataset.fold)) return;
    fbState.ui.fold = d.open ? d.dataset.fold : null;
    // the DOM already IS the details with this fold (the operator's own click did it): record that as drawn, so the
    // next repaint rewrites the details only when the facts change — never under a folder being typed
    const pop = fbEl('fb-pop');
    if (pop && pop.contains(d) && fbState.B) pop._fb = fbPopHtml(fbState.B, fbState.ui, fbNow());
  }, true);
  host.addEventListener('change', (e) => { if (e.target.dataset && e.target.dataset.act) fbChange(e.target); });
  document.addEventListener('keydown', fbEscape);
  document.addEventListener('pointerdown', (e) => {
    if ((fbState.ui.pop || fbState.ui.picker) && !e.target.closest('#fb-pop,#fb-picker,#fb-bar,#fb-add,#fb-net [data-kind]')) fbClose();
  });
  // a redraw between press and release would swallow the click: held while a pointer is down
  addEventListener('pointerdown', () => { fbState.down = true; }, true);
  ['pointerup', 'pointercancel'].forEach((ev) => addEventListener(ev, () => {
    fbState.down = false;
    if (fbState.dirty) { fbState.dirty = false; setTimeout(fbRender); }
  }, true));
  // a pending removal counts down between documents
  setInterval(() => { if (fbState.B && fbServers(fbState.B).some((s) => s.removing_at)) fbRender(); }, 1000);
  if (typeof ResizeObserver === 'function') new ResizeObserver(() => fbRender()).observe(fbEl('fb-stage'));
  fbRender();
  fbRefresh();
})();

// THE DOCK AND THE MODAL: the dock opens the modal; the fold is remembered; Esc and a backdrop click close the modal
// (the board's own layer first), and the focus returns to the dock.
(() => {
  const dock = fbEl('fb-dock');
  const d = fbEl('fb-modal');
  if (!dock || !d || !d.addEventListener) return;
  if (fbDockStore.get() === 'pill') { fbDock.fold = 'pill'; dock.dataset.fold = 'pill'; }
  fbEl('fb-dock-open').addEventListener('click', fbModalOpen);
  fbEl('fb-dock-fold').addEventListener('click', () => {
    fbDock.fold = fbDock.fold === 'pill' ? 'open' : 'pill';
    fbDockStore.set(fbDock.fold);
    fbDockRoom();
    fbDockPaint();
  });
  // the room the grid leaves the open dock changes as the page scrolls, resizes and the grid repaints
  window.addEventListener('scroll', fbDockSchedule, { passive: true });
  window.addEventListener('resize', fbDockSchedule);
  const grid = fbEl('lb-backends');
  if (grid && typeof MutationObserver === 'function') new MutationObserver(fbDockSchedule).observe(grid, { childList: true, attributes: true, attributeFilter: ['class'] });
  // …and the grid's painter says when it has repainted (gateway.js `renderMachines` ends in fbDockSchedule): a row
  // head's lines arrive with a later status INSIDE the heads column — no child of the grid added, no size changed (a
  // row is one fixed height) — and stood behind an open dock that had measured the column empty, until the page was
  // scrolled (UX audit 2026-12-22).
  fbDockRoom();
  fbEl('fb-modal-close').addEventListener('click', () => d.close());
  // Esc: the board's details / picker / placing close first (fbEscape, on the document, still runs) — the modal stays
  d.addEventListener('keydown', (e) => { if (e.key === 'Escape' && fbDockBusy(fbState.ui)) e.preventDefault(); }, true);
  d.addEventListener('cancel', (e) => { if (fbDockBusy(fbState.ui)) e.preventDefault(); });
  // the backdrop: a press AND its release on the dialog itself (outside the card) — a drag out of the card never closes
  let downOnSelf = false;
  d.addEventListener('pointerdown', (e) => { downOnSelf = e.target === d || e.target.classList.contains('fb-modal-bar'); });
  d.addEventListener('click', (e) => {
    if (downOnSelf && (e.target === d || e.target.classList.contains('fb-modal-bar')) && !fbDockBusy(fbState.ui)) d.close();
    downOnSelf = false;
  });
  d.addEventListener('close', () => {
    // what was open on the board closes with it (no details left floating for the next open), a placing ends
    fbModalClosed(fbState.ui);
    fbRender();
    const o = fbEl('fb-dock-open');
    if (o && o.focus) o.focus({ preventScroll: true });
  });
  fbDockPaint();
})();
