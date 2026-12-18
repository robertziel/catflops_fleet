/* THE RECIPE RUNNER (operator, 2026-12-04): the top of the server panel — where a recipe is run.
 *
 * WHY (operator, 2026-12-04): "THIS IS WHERE ASKED BY ME CHANGES MUST BE MADE!!! Let's rename it to a recipe runner
 * wizard" — and: "switch load balancers on top and servers assigned to each, run new etc. But don't overcomplicate that,
 * it must be simple. When selecting model it should show options what it can be run on, allow select one or multiple
 * options if want to run multiple servers in parallel, or in running server make + to add more box to run that recipe".
 * The board (fleet_board.js) is the visualisation, frozen: nothing here changes it.
 *
 *   TABS        one per load balancer (its servers counted), "+ New"; "Not routed" only while a server answers on
 *               none, so nothing disappears. The selected tab lists ITS servers: state (the board's own words,
 *               fbPhase), boxes, model; Stop / Start, "+" and "⋯" (Remove with its Undo, move to a load balancer). A
 *               tap on a row selects that server: its state, settings and graphs below, as a server tab does.
 *   RUN RECIPE  three steps: 1 a recipe of the tab's task (search: every word in its name, model or id; a grey one
 *               says why and cannot be picked); 2 WHERE — every option it can run on, one per box for a one-box target
 *               and one per box set for a two-box target (its TP), each a checkbox with its fit in figures or why not
 *               (disabled); nothing pre-ticked; an option sharing a ticked box is greyed; a box carrying the
 *               broker's classic lane says so ("shares the box with … · not reserved") and its tick posts share: true
 *               (written reserve: false — the user's choice, said before it); 3 Start — its tested
 *               settings, what it needs first, ONE POST /lb/servers {recipe, placements, load_balancer: the tab's name}
 *               for every tick (all or nothing). A refusal lands on its option row; the ticks are kept.
 *   "+"         on a recipe server's row: the same steps with its recipe preselected — its target on the boxes it does
 *               not hold, the same load balancer. A server written by hand has no recipe: "+" is disabled, saying so.
 *
 * ONE DOCUMENT, ONE WRITER: it reads the board's GET /lb/board (fleet_board.js fetches it — no second poll) and writes
 * through the board's `fbSend`; it names the board's own helpers (fbPhase, fbCause, fbProvision, …) rather than a
 * second copy of them. Nothing is worked out here: a fit, a reason, a memory figure are the document's; a fact it lacks
 * is said as missing, never a number standing in for it (no fallbacks, AGENTS.md).
 *
 * SHAPE: the pure half (rrLbs … rrStartHtml) takes the document and this tab's state and returns data or markup —
 * tests/recipe_runner.node.js runs it with no DOM. The DOM half draws into #recipe-runner; gateway.js calls `rrRender`
 * with every status it takes (the board's clock).
 */
'use strict';

/** The tab key of the servers that answer on no load balancer: printable (it round-trips through data-v — a U+0000
 *  came back from the click as U+FFFD) and never a load balancer's name (a fleet name starts with a letter or digit). */
const RR_NOT_ROUTED = '-not-routed';

/** A fresh view: the tab (undefined: the default load balancer's), the wizard, the open "⋯", the new-LB form, the
 *  port being set ({lb, value, err}: null = none being edited), the text just copied ({v}) or to copy by hand
 *  ({text, why}). */
function rrFresh() {
  return { lb: undefined, seen: null, wiz: null, menu: null, newLb: null, port: null, copied: null, copyHand: null };
}
const rrState = rrFresh();

// ── the document, read for the runner ────────────────────────────────────────────────────────────────────────

/** The tabs: each load balancer with the count of its servers, then "Not routed" when a server answers on none. */
function rrLbs(B) {
  const sv = fbServers(B);
  const tabs = fbLbs(B).map((l) => ({ key: l.name, name: l.name, task: l.task, default: !!l.default,
    count: sv.filter((s) => s.load_balancer === l.name).length }));
  const loose = sv.filter((s) => !rrRouted(B, s)).length;
  if (loose) tabs.push({ key: RR_NOT_ROUTED, name: null, task: null, default: false, count: loose, label: 'Not routed' });
  return tabs;
}
const rrRouted = (B, s) => !!s.load_balancer && fbLbs(B).some((l) => l.name === s.load_balancer);

/** The tab shown: the one chosen while it still exists, else the load balancer of the server selected above (the server
 *  tabs, clusters.js `selectedCluster`: a decision or speech server's tab opens ITS load balancer, never the chat one),
 *  else the default load balancer, else the first. A tab the operator clicked holds until the server selection moves. */
function rrTab(B, st) {
  const tabs = rrLbs(B);
  const sel = typeof selectedCluster === 'string' ? selectedCluster : null;
  if (sel !== null && st.seen !== sel) { st.seen = sel; st.lb = undefined; }
  const server = sel === null ? null : fbServers(B).find((s) => s.name === sel);
  return tabs.find((t) => t.key === st.lb) || (server && tabs.find((t) => t.key === server.load_balancer))
    || tabs.find((t) => t.default) || tabs[0] || null;
}

/** The rows of tab `key`: each server with its state as the board says it, and whether "+" can add a box to it. */
function rrServersOf(B, key, now) {
  return fbServers(B).filter((s) => (key === RR_NOT_ROUTED ? !rrRouted(B, s) : s.load_balancer === key))
    .map((s) => ({ s, name: s.name, label: fbName(s), phase: fbPhase(s, now), plus: rrPlus(B, s) }));
}

/** Can "+" add a box to server `s`: a recipe server only — one written by hand has no recipe to run again — that
 *  answers on a load balancer (the new server joins it). */
function rrPlus(B, s) {
  if (!s.recipe) return { ok: false, why: `${s.name} was written in the fleet file, not started from a recipe` };
  if (!fbRecipe(B, s.recipe)) return { ok: false, why: `${s.name}'s recipe ${s.recipe} is not in the recipe library` };
  // one more server answers where this one does: on none, there is nowhere to attach it (a run names its load balancer)
  if (!rrRouted(B, s)) return { ok: false, why: `${s.name} answers on no load balancer: move it to one first` };
  return { ok: true, why: '' };
}

/** The recipes tab `key` can run: its load balancer's task only (Not routed: none — a run answers on a load
 *  balancer); every word of `q` must be in its name, model or id; lit first, the library's order kept. */
function rrRecipes(B, key, q) {
  const lb = fbLbs(B).find((l) => l.name === key);
  if (!lb) return [];
  const words = String(q || '').toLowerCase().split(/\s+/).filter(Boolean);
  const rs = fbRecipes(B).filter((r) => r.task === lb.task).filter((r) => {
    const hay = [r.name, r.model, r.id, r.version, r.file].filter((x) => x != null).join(' ').toLowerCase();
    return words.every((w) => hay.includes(w));
  });
  // ONE ROW A RECIPE, its versions switched inside it (operator, 2026-12-15): a search that only one version matches
  // ("uncensored") leaves that one standing for the recipe, so it is the one picked
  return rrLitFirst(fbGrouped(B, rs));
}
const rrLitFirst = (rs) => [...rs.filter((r) => r.lit), ...rs.filter((r) => !r.lit)];

/** The recipe row server `s` runs — its version — or null (written by hand, or no longer in the library). */
const rrServed = (B, s) => (s.recipe ? fbRecipe(B, s.recipe) : null);

/** Can server `s` switch version here: {versions, ok, why} — null where its recipe has one model. Only a stopped
 *  one-box server does (servers_api.py `version`). */
function rrSwitchable(B, x) {
  const r = rrServed(B, x.s);
  const versions = r ? fbVersions(B, r) : [];
  if (versions.length < 2) return null;
  if ((x.s.boxes || []).length > 1) return { r, versions, ok: false, why: 'A server across two boxes keeps its version' };
  if (x.s.removing_at) return { r, versions, ok: false, why: 'Being removed' };
  return { r, versions, ok: x.phase.cls === 'stopped', why: x.phase.cls === 'stopped' ? '' : 'Stop it first to switch version' };
}

/** A recipe's engine and targets in a few words: "TensorFold · 1 box", "vLLM · 2 boxes · TP=2". */
function rrRecipeWords(r) {
  const ts = Object.values(r.targets || {});
  if (!ts.length) return '';
  const engines = [...new Set(ts.map((t) => t.engine))].join(' / ');
  const shapes = [...new Set(ts.map((t) => (t.span > 1 ? `${t.span} boxes · TP=${t.tp}` : '1 box')))].join(', ');
  return `${engines} · ${shapes}`;
}

/** A box's whole memory, GB (the document's) — what a place's need is read against; null when the box states none. */
function rrOf(B, name) {
  const b = fbBox(B, name);
  return b && b.memory_gib != null ? b.memory_gib : null;
}

/** Every option recipe `r` can be run on: the places it can start (`ok`, with the GB it needs per box and the box's
 *  memory) then the blocked ones with the document's reason and kind — one per box of a one-box target, one per box
 *  set of a wider one (named with its TP). */
function rrOptions(B, r) {
  const out = [];
  const seen = new Set();
  const tp = (t) => ((r.targets || {})[t] || {}).tp;
  const label = (boxes, span, t) => `${boxes.join(' + ')}${span > 1 ? ` · TP=${tp(t) == null ? '?' : tp(t)}` : ''}`;
  const add = (o) => { if (!seen.has(o.key)) { seen.add(o.key); out.push(o); } };
  (r.placements || []).forEach((p) => {
    const need = Object.values(p.memory_gib || {}).filter((v) => v != null);
    add({ key: fbKey(p), target: p.target, span: p.span, group: p.group, boxes: p.boxes, label: label(p.boxes, p.span, p.target),
      ok: true, place: p, need: need.length ? Math.max(...need) : null, of: p.boxes.length === 1 ? rrOf(B, p.boxes[0]) : null,
      memory_reason: p.memory_reason || '', share: p.shares || null, warning: p.warning || '' });
  });
  (r.blocked || []).forEach((b) => add({ key: fbKey(b), target: b.target, span: b.span, group: null, boxes: b.boxes,
    label: label(b.boxes, b.span, b.target), ok: false, reason: b.reason, kind: b.kind == null ? null : b.kind }));
  return out;
}

/** "+" on server `s`: its recipe's options of its own target, on boxes it does not hold. */
function rrMoreOptions(B, s) {
  const r = fbRecipe(B, s.recipe);
  if (!r) return [];
  return rrOptions(B, r).filter((o) => o.target === s.target && !o.boxes.some((b) => (s.boxes || []).includes(b)));
}

/** The options greyed by the ticks: option key → the ticked box it shares (a box runs one of them). */
function rrConflicts(options, picks) {
  const held = {};
  options.filter((o) => picks.has(o.key)).forEach((o) => o.boxes.forEach((b) => { held[b] = true; }));
  const out = {};
  options.forEach((o) => {
    if (picks.has(o.key)) return;
    const b = o.boxes.find((x) => held[x]);
    if (b) out[o.key] = b;
  });
  return out;
}

/** ONE POST /lb/servers for every tick: a one-box option names its box, a wider one its group; the load balancer by
 *  name (the tab's) — so the gateway never has to pick one. */
function rrStartBody(r, picks, lb) {
  return { recipe: r.id,
    placements: picks.map((o) => Object.assign({ group: o.group }, o.span === 1 ? { box: o.boxes[0] } : {}, { target: o.target },
      o.share ? { share: true } : {})),   // the row said it shares the broker's lane, and the user ticked it
    load_balancer: lb };
}

/** The tested settings of the ticked options' targets, as the recipe states them. */
function rrSettingsLine(r, picks) {
  const ts = [...new Set(picks.map((o) => o.target))];
  if (!ts.length) return '';
  const said = ts.map((t) => {
    const s = ((r.targets || {})[t] || {}).settings;
    if (!s) return null;
    const parts = [];
    if (s.max_num_seqs != null) parts.push(`${s.max_num_seqs} at once`);
    if (s.max_model_len != null) parts.push(`${Math.round(s.max_model_len / 1024)}k context`);
    return parts.join(' · ') || null;
  });
  if (said.every((x) => x == null)) return 'Tested settings: none stated for this target';
  return `Tested settings: ${said.map((x) => x || 'none stated').join('; ')}`;
}

/** The wizard's recipe and options for state `st` (null without a recipe). */
function rrWizData(B, st) {
  const w = st.wiz;
  if (!w || !w.recipe) return null;
  const r = fbRecipe(B, w.recipe);
  if (!r) return null;
  const server = w.mode === 'more' ? fbServers(B).find((s) => s.name === w.server) : null;
  const options = w.mode === 'more' ? (server ? rrMoreOptions(B, server) : []) : rrOptions(B, r);
  const picks = options.filter((o) => o.ok && w.picks.has(o.key));
  return { r, server, options, picks, conflicts: rrConflicts(options, w.picks) };
}

// ── markup ───────────────────────────────────────────────────────────────────────────────────────────────────

const rrE = fbEsc;
const rrN = (n, one, many) => `${n} ${n === 1 ? one : many}`;

/** The tabs, the new-load-balancer form, the selected tab's servers and "+ Run recipe". */
function rrTopHtml(B, st, now) {
  const tabs = rrLbs(B);
  const tab = rrTab(B, st);
  let h = '';
  if (!fbLbs(B).length) {
    h += '<p class="rr-empty">No load balancer yet. A recipe needs one to answer on.</p>';
    if (!st.newLb) h += '<button class="rr-btn" type="button" data-act="newLb">New load balancer</button>';
  }
  if (tabs.length) {
    h += `<div class="rr-tabs" role="tablist" aria-label="Load balancers">${tabs.map((t) => `<button class="rr-tab" role="tab" type="button" aria-selected="${tab && t.key === tab.key}" data-act="tab" data-v="${rrE(t.key)}">${rrE(t.label || t.name)} <span class="rr-count">${t.count}</span></button>`).join('')}${fbLbs(B).length ? '<button class="rr-tab rr-new" type="button" data-act="newLb">+ New</button>' : ''}</div>`;
  }
  if (st.newLb) h += rrNewLbHtml(B, st);
  // STARTS QUEUED UNTIL THEIR PLACE IS FREE (lb inform.WAIT): what each waits on, droppable
  const waiting = B.waiting || [];
  if (waiting.length) {
    h += `<ul class="rr-rows rr-waiting">${waiting.map((x) => `<li class="rr-row"><span>⏳ ${rrE(x.recipe || x.id)} — ${rrE(x.error ? `refused: ${x.error}` : `waits: ${(x.waits_on || []).join('; ')}`)}</span> <button class="rr-btn" type="button" data-act="dropWait" data-v="${rrE(x.id)}">Drop</button></li>`).join('')}</ul>`;
  }
  if (!tab) return h;
  const rows = rrServersOf(B, tab.key, now);
  const on = rows.filter((x) => x.phase.cls === 'serving').length;
  h += `<p class="rr-head">${tab.name ? `${rrE(tab.name)}${tab.default ? ' · default' : ''}` : 'Not routed · answers no request'} · ${on} of ${rows.length} running</p>`;
  if (tab.name) h += rrEndpointHtml(B, st, tab.name);
  if (!rows.length) h += `<p class="rr-empty">Nothing runs on ${rrE(tab.name)} yet.</p>`;
  else h += `<ul class="rr-rows">${rows.map((x) => rrRowHtml(B, st, x, tab)).join('')}</ul>`;
  if (tab.name) h += `<button class="rr-btn rr-pri" type="button" data-act="run" data-v="${rrE(tab.name)}"${st.wiz ? ' aria-pressed="true"' : ''}>+ Run recipe</button>`;
  return h;
}

/** One server's row: its mark, name, state; boxes and model; "+", its switch, "⋯". */
function rrRowHtml(B, st, x, tab) {
  const s = x.s;
  const ph = x.phase;
  const sel = typeof selectedCluster === 'string' && selectedCluster === s.name;
  const id = rrE(s.name);
  const off = s.can_stop === false ? ` disabled title="${rrE(s.stop_reason || '')}"` : '';
  let why = s.can_stop === false && s.stop_reason ? `<span class="rr-why">${rrE(s.stop_reason)}</span>` : '';
  let sw = '';
  if (s.removing_at) sw = `<button class="rr-btn" type="button" data-act="keep" data-v="${id}">Undo</button>`;
  else if (ph.cls === 'unknown') {
    // A STATE NOBODY KNOWS offers no switch (a disabled Stop read as "running"); the row head already says it, and
    // the reason, when there is one, is a line under the row (2026-12-04)
    const said = ph.text === 'unknown' ? '' : ph.text;
    if (said) why = `<span class="rr-why">state unknown: ${rrE(said)}</span>`;
  } else if (ph.cls === 'stopped') sw = `<button class="rr-btn" type="button" data-act="start" data-v="${id}"${off}>Start</button>`;
  else sw = `<button class="rr-btn" type="button" data-act="stop" data-v="${id}"${off}>Stop</button>`;
  if (ph.cls === 'failed' && s.phase && s.phase.reason) {
    // A FAILED SERVER SAYS WHY, whole, under its row (the state cell is one clipped line): the restart count, exit
    // code and the node's own last error line, as its loop read them (2026-12-04)
    why = `<span class="rr-why rr-failed">${rrE(s.phase.reason)}</span>`;
  }
  const plus = `<button class="rr-btn rr-plus" type="button" data-act="plus" data-v="${id}"${x.plus.ok ? '' : ` disabled title="${rrE(x.plus.why)}"`} aria-label="Add a box running ${id}'s recipe">+</button>`;
  const more = `<button class="rr-btn rr-more" type="button" data-act="menu" data-v="${id}" aria-label="More for ${id}" aria-expanded="${st.menu === s.name}">⋯</button>`;
  // ITS VERSION: one recipe, several weights — a select while it is stopped, greyed with why while it is not
  const sv = rrSwitchable(B, x);
  const ver = !sv ? '' : `<select class="rr-ver" data-act="version" data-v="${id}" aria-label="Version ${id} runs"${sv.ok ? '' : ` disabled title="${rrE(sv.why)}"`}>${sv.versions.map((v) => `<option value="${rrE(v.id)}"${v.id === s.recipe ? ' selected' : ''}>${rrE(v.version)}</option>`).join('')}</select>`;
  const model = sv ? `${fbRecipeName(B, sv.r)}${sv.r.file ? ` · ${sv.r.file}` : ''}` : s.model;
  let menu = '';
  if (st.menu === s.name) {
    const others = fbLbs(B).filter((l) => l.name !== s.load_balancer && (s.task == null || l.task === s.task));
    menu = `<div class="rr-menu">${s.can_remove === false ? `<span class="rr-why">${rrE(s.remove_reason || '')}</span>` : `<button class="rr-btn rr-danger" type="button" data-act="remove" data-v="${id}">Remove</button>`}
      <label>Move to <select data-act="move" data-v="${id}" aria-label="Load balancer ${id} answers on"><option value="" selected>—</option>${others.map((l) => `<option value="${rrE(l.name)}">${rrE(l.name)}</option>`).join('')}${s.load_balancer ? '<option value="" data-detach="1">no load balancer</option>' : ''}</select></label></div>`;
  }
  return `<li class="rr-row${sel ? ' rr-sel' : ''}" data-server="${id}"><button class="rr-pick" type="button" data-act="select" data-v="${id}" aria-current="${sel}">
    <i class="rr-dot rr-${ph.mark}" aria-hidden="true"></i><b>${rrE(x.label)}</b><span class="rr-state">${rrE(ph.text)}</span>
    <span class="rr-sub">${rrE((s.boxes || []).join(' + '))}${model ? ` · ${rrE(model)}` : ''}</span></button>
    <span class="rr-acts">${ver}${plus}${sw}${more}</span>${why}${menu}</li>`;
}

/** The port shown in load balancer `name`'s input: the one being typed, else its own, else the range's lowest free. */
function rrPortValue(B, st, name) {
  if (st.port && st.port.lb === name) return st.port.value;
  const l = fbLbs(B).find((x) => x.name === name);
  const own = l && l.endpoint ? l.endpoint.port : null;
  if (own != null) return String(own);
  return B.endpoints && B.endpoints.free != null ? String(B.endpoints.free) : '';
}

/** WHY A TYPED PORT CANNOT BE SENT, in plain words — checked against the document's range and every other load
 *  balancer's port before any write ('' when it may be sent; the gateway's own refusal stays the last word). Empty is
 *  "no endpoint", stated. `self`: the load balancer it is for (its own port is never "taken"). */
function rrPortCheck(B, raw, self) {
  const v = String(raw).trim();
  if (v === '') return '';
  const E = B.endpoints;
  const span = E ? `${E.first}–${E.last}` : '';
  if (!/^[0-9]+$/.test(v)) return `“${v}” is not a port: type a number${span ? ` from ${span}` : ''}, or leave it empty for no endpoint`;
  const n = Number(v);
  if (E && (n < E.first || n > E.last)) return `port ${n} is outside ${span}`;
  const holder = fbLbs(B).find((l) => l.name !== self && l.endpoint && l.endpoint.port === n);
  if (holder) return `port ${n} is taken by ${holder.name}`;
  return '';
}

/** A port as the API takes it — a whole number, or null for none (an emptied field). Only ever called on a value
 *  `rrPortCheck` passed: a non-number never reaches here, so it is never sent as "none". */
const rrPortBody = (v) => (String(v).trim() === '' ? null : Number(String(v).trim()));

/** THE PATH each API family is called on (vllm_lb/protocols.py) — what a load balancer's endpoint relays to a server
 *  stating it. A family this table lacks is shown by its own name, never dropped. */
const RR_PATHS = { anthropic_messages: 'POST /v1/messages', openai_chat: 'POST /v1/chat/completions',
  openai_transcriptions: 'POST /v1/audio/transcriptions', systemone: 'POST /v1/systemone' };

/** WHO REACHES an endpoint published on `bind` (lb/.env LB_ENDPOINT_BIND) — the address said, never guessed past it. */
function rrReach(bind) {
  if (bind === '127.0.0.1' || bind === '::1' || /^127\./.test(bind || '')) return `published on ${bind}: this host and its containers only`;
  if (bind === '0.0.0.0' || bind === '::') return `published on ${bind}: every interface of this host — no sign-in`;
  return `published on ${bind}: anyone who reaches that address — no sign-in`;
}

/** One copy button: says what it copies; "Copied ✓" in its place for a moment after a copy that worked. BOTH labels
 *  are always in it, laid over each other in one grid cell (recipe_runner.css), and only which one is visible changes —
 *  so the button keeps the width of the wider and its neighbour never slides (design recheck 2026-12-04). */
function rrCopyBtn(st, value, label) {
  const done = st.copied && st.copied.v === value;
  return `<button class="rr-btn rr-copy${done ? ' rr-copied' : ''}" type="button" data-act="copy" data-v="${rrE(value)}" aria-live="polite"><span class="rr-copy-l">${rrE(label)}</span><span class="rr-copy-d">Copied ✓</span></button>`;
}

/** THE TAB'S ENDPOINT (vllm_lb/endpoints.py; `l.endpoint` as GET /lb/board states it): its port and who reaches it,
 *  per configured network the URL with the two client settings to copy, the paths and models its servers answer and
 *  what a request naming no model walks — or why it has no port. Below it the port, set RIGHT THERE: an input when it
 *  has none or is being changed (the range's lowest free port in it; Save, and for one that has a port, No
 *  endpoint), a Change button otherwise. No range on the gateway: said, no input. A copy the browser refused (no
 *  clipboard over plain http) shows the text selected in a read-only field to copy by hand — never "Copied". */
function rrEndpointHtml(B, st, name) {
  const l = fbLbs(B).find((x) => x.name === name);
  if (!l || !l.endpoint) return '';
  const e = l.endpoint;
  const E = B.endpoints;
  const id = rrE(name);
  const sv = fbServers(B).filter((s) => s.load_balancer === name);
  const paths = [...new Set(sv.flatMap((s) => (Array.isArray(s.protocols) ? s.protocols : [])).map((p) => RR_PATHS[p] || p))];
  const unstated = sv.filter((s) => s.protocols == null).map(fbName);
  const models = [...new Set(sv.map((s) => s.model).filter(Boolean))];
  const loose = Array.isArray(l.loose) ? l.loose : [];
  const walk = l.loose == null ? 'refused — name a model'
    : loose.length ? loose.map((x) => (Array.isArray(x) ? x.join(' + ') : x)).join(' → ') : 'no server takes it (its order is empty)';
  let h = '<div class="rr-endpoint">';
  if (e.port == null) h += `<p class="rr-ep-missing">${rrE(e.missing)}</p>`;
  else {
    h += `<p class="rr-ep-port">Port <b>${rrE(e.port)}</b> · ${rrE(rrReach(e.bind))}</p>`;
    h += e.networks.length ? `<ul class="rr-ep-nets">${e.networks.map((n) => `<li><span class="rr-ep-net">${rrE(n.network)}</span> <code>${rrE(n.url)}</code>
      <span class="rr-ep-copy">${rrCopyBtn(st, n.openai_base_url, 'Copy OpenAI base URL')}${rrCopyBtn(st, `ANTHROPIC_BASE_URL=${n.anthropic_base_url}`, 'Copy ANTHROPIC_BASE_URL')}</span></li>`).join('')}</ul>`
      : '<p class="rr-why">no network configured (LB_ENDPOINT_URLS)</p>';
    const hand = st.copyHand;
    if (hand && e.networks.some((n) => [n.openai_base_url, `ANTHROPIC_BASE_URL=${n.anthropic_base_url}`].includes(hand.text))) {
      const why = hand.why === 'refused' ? 'the browser refused the copy' : 'this browser has no clipboard here (a page over plain http has none)';
      h += `<div class="rr-ep-hand"><input type="text" readonly data-act="copyHand" value="${rrE(hand.text)}" aria-label="Text to copy">
        <span class="rr-why">${why} — press Ctrl+C (⌘C on a Mac) to copy it</span></div>`;
    }
  }
  h += `<dl class="rr-ep-facts"><dt>Paths</dt><dd>${paths.length ? paths.map((p) => `<code>${rrE(p)}</code>`).join(' ') : 'not stated by its servers'}${unstated.length && paths.length ? ` <small>· not stated by ${rrE(unstated.join(', '))}</small>` : ''} <small>· GET /v1/models</small></dd>
    <dt>Models</dt><dd>${models.length ? models.map((m) => rrE(m)).join(', ') : 'none yet'}</dd></dl>
    <p class="rr-why">No model named → ${rrE(walk)}</p>`;
  if (e.port == null || (st.port && st.port.lb === name)) {
    const editing = !!(st.port && st.port.lb === name);
    if (!E) h += '<p class="rr-why">no port range is set (LB_ENDPOINT_PORTS): a load balancer cannot have its own port here</p>';
    else {
      h += `<div class="rr-port"><label>Port <input type="text" inputmode="numeric" data-act="lbPort" data-v="${id}" placeholder="${rrE(E.first)}-${rrE(E.last)}" value="${rrE(rrPortValue(B, st, name))}" spellcheck="false" autocomplete="off" aria-label="${id}'s own port, ${rrE(E.first)} to ${rrE(E.last)}"></label>
        <span class="rr-row-btns"><button class="rr-btn rr-pri" type="button" data-act="lbPortSave" data-v="${id}">Save</button>${editing ? `<button class="rr-btn" type="button" data-act="lbPortCancel" data-v="${id}">Cancel</button>` : ''}${e.port != null ? `<button class="rr-btn" type="button" data-act="lbPortClear" data-v="${id}">No endpoint</button>` : ''}</span>
        ${editing && st.port.err ? `<p class="rr-bad">${rrE(st.port.err)}</p>` : ''}</div>`;
    }
  } else h += `<button class="rr-btn" type="button" data-act="lbPortEdit" data-v="${id}">Change port</button>`;
  return h + '</div>';
}

/** The new load balancer's form: a name, a task (the tasks the recipes and the load balancers name) and its port. */
function rrNewLbHtml(B, st) {
  const tasks = [...new Set([...fbRecipes(B).map((r) => r.task), ...fbLbs(B).map((l) => l.task)].filter((t) => t != null))];
  return `<div class="rr-newlb"><label>Name <input type="text" data-act="lbName" value="${rrE(st.newLb.name)}" spellcheck="false" autocomplete="off"></label>
    <label>Task <select data-act="lbTask">${tasks.map((t) => `<option value="${rrE(t)}"${t === st.newLb.task ? ' selected' : ''}>${rrE(fbTask(t))}</option>`).join('')}</select></label>
    ${B.endpoints ? `<label>Port <input type="text" inputmode="numeric" data-act="lbNewPort" placeholder="${rrE(B.endpoints.first)}-${rrE(B.endpoints.last)}" value="${rrE(st.newLb.port)}" spellcheck="false" autocomplete="off" aria-label="Its own port, ${rrE(B.endpoints.first)} to ${rrE(B.endpoints.last)}; empty for none"></label>` : ''}
    <span class="rr-row-btns"><button class="rr-btn rr-pri" type="button" data-act="lbCreate"${st.newLb.name.trim() ? '' : ' disabled'}>Create</button>
    <button class="rr-btn" type="button" data-act="lbCancel">Cancel</button></span>${st.newLb.err ? `<p class="rr-bad">${rrE(st.newLb.err)}</p>` : ''}</div>`;
}

/** The wizard's head. */
function rrWizHeadHtml(B, st) {
  const w = st.wiz;
  const title = w.mode === 'more' ? `Add a box to ${rrE(w.server)} <small>(same recipe, same load balancer)</small>` : `Run recipe on ${rrE(w.lb)}`;
  return `<h3 class="rr-title">${title}</h3><button class="rr-x" type="button" data-act="close" aria-label="Close">×</button>`;
}

/** The picked recipe's version: the switch while running one, its label for "+" (one more of what the server runs). */
function rrVersionHtml(B, r, mode) {
  if (mode === 'run') return fbVersionHtml(B, r) && `<span class="rr-versions">${fbVersionHtml(B, r)}</span>`;
  return r.version ? `<span class="rr-versions">${rrE(r.version)}<span class="fb-file">${rrE(r.file || '')}</span></span>` : '';
}

/** Step 1: the recipe list under the search — or the recipe picked. */
function rrRecipesHtml(B, st) {
  const w = st.wiz;
  if (w.recipe) {
    const r = fbRecipe(B, w.recipe);
    if (!r) return '<p class="rr-bad">The recipe picked is no longer in the library.</p>';
    return `<p class="rr-picked"><b>${rrE(fbRecipeName(B, r))}</b>${r.size_gib != null ? ` · ${fbGb(r.size_gib)} GB` : ''}<span class="rr-sub">${rrE(rrRecipeWords(r))}</span>${w.mode === 'run' ? '<button class="rr-link" type="button" data-act="recipe" data-v="">change</button>' : ''}${rrVersionHtml(B, r, w.mode)}</p>`;
  }
  const rs = rrRecipes(B, w.lb, w.q);
  if (!rs.length) return w.q ? `<p class="rr-empty">No recipe matches “${rrE(w.q)}”.</p>` : `<p class="rr-empty">No recipe of ${rrE(fbTask((fbLbs(B).find((l) => l.name === w.lb) || {}).task))} is in the recipe library.</p>`;
  // THE COUNT, then the list: a list taller than its cap scrolls, its last row faded (rrFade) — so a row cut by the
  // cap reads as "more below", never as the end (design, 2026-12-04)
  return `<p class="rr-rcount">${rrN(rs.length, 'recipe', 'recipes')}</p><div class="rr-rlist">${rs.map((r) => {
    const open = w.why === `r:${r.id}`;
    const label = fbCause(r.kind);
    const sz = r.size_gib != null ? `<span class="rr-sz">${fbGb(r.size_gib)} GB</span>` : '';
    if (r.lit) {
      return `<button class="rr-recipe" type="button" data-act="recipe" data-v="${rrE(r.id)}" aria-disabled="false"><b>${rrE(fbRecipeName(B, r))}</b>${sz}<span class="rr-sub">${rrE([rrRecipeWords(r), fbVersionWords(B, r)].filter(Boolean).join(' · '))}</span></button>`;
    }
    return `<div class="rr-recipe rr-off"><button class="rr-rname" type="button" data-act="recipe" data-v="${rrE(r.id)}" aria-disabled="true"><b>${rrE(fbRecipeName(B, r))}</b>${sz}<span class="rr-sub">${rrE(rrRecipeWords(r))}</span></button>
      <span class="rr-why">not available · ${rrE(label || r.reason)} <button class="rr-link" type="button" data-act="why" data-v="r:${rrE(r.id)}" aria-expanded="${open}">${open ? 'hide' : 'why'}</button></span>${open ? `<span class="rr-full">${rrE(r.reason)}</span>` : ''}</div>`;
  }).join('')}</div>`;
}

/** Step 2: every option as a checkbox — its fit in figures, or why not (disabled). */
function rrOptionsHtml(B, st) {
  const d = rrWizData(B, st);
  if (!d) return '<p class="rr-empty">Pick a recipe first.</p>';
  const w = st.wiz;
  const refusedOn = (w.refused && w.refused.byKey) || {};
  let h = '';
  if (!d.options.some((o) => o.ok)) h += `<p class="rr-empty">${w.mode === 'more' ? `No other box can run ${rrE(fbPickName(d.r))} now.` : "This recipe can't run on any box now."}</p>`;
  h += d.options.map((o) => {
    const clash = d.conflicts[o.key];
    const on = o.ok && w.picks.has(o.key);
    const off = !o.ok || (!!clash && !on);
    const open = w.why === `o:${o.key}`;
    let say;
    if (!o.ok) {
      const label = fbCause(o.kind);
      // THE REAL REASON leads, inline — clamped to two lines, "why" opens it whole (design, 2026-12-04: the cause's
      // label alone read "needs other boxes" where the reason said which box it needs)
      say = open ? `can't run: <span class="rr-full">${rrE(o.reason)}</span> <button class="rr-link" type="button" data-act="why" data-v="o:${rrE(o.key)}" aria-expanded="true">hide</button>`
        : `<span class="rr-clamp">can't run: ${rrE(o.reason || label)}</span><button class="rr-link" type="button" data-act="why" data-v="o:${rrE(o.key)}" aria-expanded="false">why</button>`;
    } else if (clash) say = `${rrE(clash)} is already picked`;
    // INFORM, NEVER REFUSE (lb inform.py): a busy place is a subtle mark, its reason a hover title (operator 2026-12-05:
    // "small subtle info on button hover is enough") — Start queues it until the box is free, no dialog
    else if (o.warning) say = `<span class="rr-wait" title="${rrE(o.warning)}">waits for the box</span>`;
    else if (o.need == null) say = `${o.span > 1 ? `across ${o.span} boxes` : '1 box'} · ${rrE(o.memory_reason || 'memory not estimated yet')}`;
    else if (o.span > 1) say = `across ${o.span} boxes · needs ${fbGb(o.need)} GB each`;
    else say = `1 box · needs ${fbGb(o.need)}${o.of == null ? ' GB · the box states no memory' : ` of ${fbGb(o.of)} GB`}`;
    // A SHARED BOX says so BEFORE the tick (explicit share, 2026-12-04): the broker's classic server stays on it, and
    // this one is written reserve: false — the user's choice, never one made for them
    if (o.ok && !clash && o.share) {
      say = `shares the box with ${rrE(o.share.server)} (broker) · not reserved <button class="rr-link" type="button" data-act="why" data-v="o:${rrE(o.key)}" aria-expanded="${open}">${open ? 'hide' : 'why'}</button> · ${say}${open ? `<span class="rr-full">${rrE(o.share.reason)}</span>` : ''}`;
    }
    const bad = refusedOn[o.key];
    const shared = on && !!o.share;   // a ticked shared box is marked, not just ticked (design, 2026-12-04)
    return `<label class="rr-opt${off ? ' rr-opt-off' : ''}${shared ? ' rr-opt-shared' : ''}"><input type="checkbox" data-act="pick" data-v="${rrE(o.key)}"${on ? ' checked' : ''}${off ? ' disabled' : ''}>
      <span class="rr-oname">${rrE(o.label)}${shared ? ' <span class="rr-chip">shared</span>' : ''}</span><span class="rr-osay">${say}</span>${bad ? `<span class="rr-bad">${rrE(bad)}</span>` : ''}</label>`;
  }).join('');
  return h;
}

/** Step 3: the tested settings, what it needs first, Start (N servers) — or the refusal. */
function rrStartHtml(B, st) {
  const d = rrWizData(B, st);
  const w = st.wiz;
  if (!d) return '';
  const n = d.picks.length;
  const prov = fbProvision(d.picks.map((o) => o.place));
  // the boxes a tick shares with the broker's lane, said ON the button that writes them (design, 2026-12-04)
  const shares = d.picks.filter((o) => o.share).map((o) => o.boxes.join(' + '));
  const tail = shares.length ? ` · shares ${rrE(shares.join(', '))}` : '';
  const label = !n ? 'Pick a box'
    : `${w.mode === 'more' ? `Add ${rrN(n, 'server', 'servers')}` : `Start ${rrN(n, 'server', 'servers')} on ${rrE(w.lb)}`}${tail}`;
  let h = '';
  if (n) h += `<p class="rr-line">${rrE(rrSettingsLine(d.r, d.picks))}</p>`;
  if (prov) h += `<p class="rr-line">${rrE(`First: ${prov.replace(/^ · first: /, '')}`)}</p>`;
  if (w.refused) h += `<p class="rr-bad"><b>${rrE(w.refused.head)}</b>${w.refused.rest ? ` ${rrE(w.refused.rest)}` : ''}</p>`;
  const waits = d.picks.filter((o) => o.warning).map((o) => o.warning);
  const tip = waits.length ? ` title="${rrE(`Starts once free — ${waits.join(' · ')}`)}"` : '';
  h += `<div class="rr-go"><button class="rr-btn rr-pri" type="button" data-act="go"${tip}${n && !w.busy ? '' : ' disabled'}>${label}</button><button class="rr-btn" type="button" data-act="close">Cancel</button></div>`;
  return h;
}

// ── actions ──────────────────────────────────────────────────────────────────────────────────────────────────

const rrSrv = (n) => `/lb/servers/${encodeURIComponent(n)}`;
/** After a write: draw once the board's read (started by fbSend) has landed. */
const rrAfter = (p) => Promise.resolve(p).then((x) => Promise.resolve(fbState.inflight).then(() => { rrRender(); return x; }));

/** A button's action (`data-act`, `data-v`). Every write is the board's own route through fbSend. */
function rrAct(act, d) {
  const B = fbState.B || {};
  const st = rrState;
  const v = d.v;
  const w = st.wiz;
  if (act === 'tab') { st.lb = v; st.wiz = null; st.menu = null; return rrRender(); }
  if (act === 'dropWait') return fbSend('DELETE', `/lb/waiting-starts/${encodeURIComponent(v)}`, null, 'Queued start dropped');
  if (act === 'select') { if (typeof selectTab === 'function') selectTab(v, false); return rrRender(); }
  if (act === 'menu') { st.menu = st.menu === v ? null : v; return rrRender(); }
  if (act === 'newLb') {
    const tab = rrTab(B, st);
    const task = (tab && tab.task) || (fbRecipes(B)[0] || {}).task || '';
    const free = B.endpoints && B.endpoints.free != null ? String(B.endpoints.free) : '';
    st.newLb = { name: task ? fbNewLbName(B, task) : '', task, port: free, err: '' };
    return rrRender();
  }
  if (act === 'lbCancel') { st.newLb = null; return rrRender(); }
  if (act === 'lbCreate') {
    const { name, task, port } = st.newLb;
    const body = { task, name: name.trim() };
    if (B.endpoints) {                                    // no range on the gateway: no port to state
      const bad = rrPortCheck(B, port, null);
      if (bad) { st.newLb.err = bad; return rrRender(); }
      body.port = rrPortBody(port);
    }
    return rrAfter(fbSend('POST', '/lb/load-balancers', body, `New load balancer “${name.trim()}”${body.port != null ? ` on port ${body.port}` : ''}`,
      (err) => { st.newLb.err = err.message; rrRender(); }).then((j) => { if (j) { st.newLb = null; st.lb = name.trim(); } }));
  }
  if (act === 'copy') return rrCopy(v);
  if (act === 'lbPortEdit') { st.port = { lb: v, value: rrPortValue(B, st, v), err: '' }; return rrRender(); }
  if (act === 'lbPortCancel') { st.port = null; return rrRender(); }
  if (act === 'lbPortSave' || act === 'lbPortClear') {
    const was = rrPortValue(B, st, v);
    const bad = act === 'lbPortClear' ? '' : rrPortCheck(B, was, v);
    if (bad) { st.port = { lb: v, value: was, err: bad }; return rrRender(); }
    const port = act === 'lbPortClear' ? null : rrPortBody(was);
    return rrAfter(fbSend('POST', `/lb/load-balancers/${encodeURIComponent(v)}`, { port },
      port == null ? `${v} has no endpoint of its own` : `${v} answers on port ${port}`,
      (err) => { st.port = { lb: v, value: act === 'lbPortClear' ? '' : was, err: err.message }; rrRender(); })
      .then((j) => { if (j) st.port = null; }));
  }
  if (act === 'run') { st.wiz = { mode: 'run', lb: v, recipe: null, q: '', picks: new Set(), refused: null, why: null, busy: false }; st.menu = null; rrRender(); return rrFocus('#rr-q'); }
  if (act === 'plus') {
    const s = fbServers(B).find((x) => x.name === v);
    if (!s || !rrPlus(B, s).ok) return undefined;
    st.wiz = { mode: 'more', server: s.name, lb: s.load_balancer || null, recipe: s.recipe, q: '', picks: new Set(), refused: null, why: null, busy: false };
    st.menu = null;
    return rrRender();
  }
  if (act === 'close') { st.wiz = null; return rrRender(); }
  if (act === 'why' && w) { w.why = w.why === v ? null : v; return rrRender(); }
  if (act === 'recipe' && w) {
    if (!v) { w.recipe = null; w.picks = new Set(); w.refused = null; rrRender(); return rrFocus('#rr-q'); }
    const r = fbRecipe(B, v);
    if (!r || !r.lit) { w.why = w.why === `r:${v}` ? null : `r:${v}`; return rrRender(); }
    w.recipe = v; w.picks = new Set(); w.refused = null; w.why = null;
    return rrRender();
  }
  if (act === 'version' && w) {
    const r = fbRecipe(B, v);
    if (!r || !r.lit || w.mode !== 'run') return undefined;
    w.recipe = v; w.refused = null; w.why = null;          // the ticks stay: the same boxes, judged for this version
    return rrRender();
  }
  if (act === 'pick' && w) {
    const dd = rrWizData(B, st);
    const o = dd && dd.options.find((x) => x.key === v);
    if (!o || !o.ok) return rrRender();
    if (w.picks.has(v)) w.picks.delete(v);
    else if (!dd.conflicts[v]) w.picks.add(v);
    w.refused = null;
    return rrRender();
  }
  if (act === 'go' && w) {
    const dd = rrWizData(B, st);
    if (!dd || !dd.picks.length || w.busy || !w.lb) return undefined;
    const picks = dd.picks;
    const body = rrStartBody(dd.r, picks, w.lb);
    w.busy = true; w.refused = null;
    rrRender();
    return rrAfter(fbSend('POST', '/lb/servers', body, (j) => `Starting ${((j && j.servers) || []).map((x) => x.server).join(', ')} → ${body.load_balancer}`,
      (err) => {
        // ALL OR NOTHING was refused: each refusal on the option it names (its 1-based placement), the ticks kept
        const byKey = {};
        (err.refusals || []).forEach((f) => { const o = picks[f.placement - 1]; if (o) byKey[o.key] = f.message; });
        const head = err.type === 'box_not_ready' && err.box ? `${err.box} did not answer — nothing started.` : 'Not started.';
        w.refused = { head, rest: Object.keys(byKey).length ? '' : err.message, byKey };
      }).then((j) => { w.busy = false; if (j && st.wiz === w) st.wiz = null; }));
  }
  if (act === 'stop') return rrAfter(fbSend('POST', rrSrv(v), { enabled: false }, `${v} stopped · its memory is free again`));
  if (act === 'start') return rrAfter(fbSend('POST', rrSrv(v), { enabled: true }, `${v} starting`));
  if (act === 'remove') { st.menu = null; return rrAfter(fbSend('DELETE', rrSrv(v), null)); }
  if (act === 'keep') return rrAfter(fbSend('POST', `${rrSrv(v)}/keep`, null, `${v} stays`));
  return undefined;
}

/** COPY `text`: "Copied ✓" on its button for RR_COPIED_MS once the clipboard took it. No clipboard (a page over plain
 *  http on the LAN has none) or a refusal: the text in a read-only field, selected, with "press Ctrl/⌘+C" — the user
 *  copies it; "Copied" is never said for a copy that did not happen. */
const RR_COPIED_MS = 1500;
function rrCopy(text) {
  const st = rrState;
  // `why`: 'absent' — no clipboard API at all; 'refused' — writeText rejected (permission, focus): said apart
  const hand = (why) => {
    st.copied = null; st.copyHand = { text, why }; rrRender();
    const f = typeof document !== 'undefined' && document.querySelector ? document.querySelector('#recipe-runner [data-act="copyHand"]') : null;
    if (f && f.select) { f.focus(); f.select(); }
  };
  const clip = typeof navigator !== 'undefined' && navigator && navigator.clipboard && navigator.clipboard.writeText;
  if (!clip) return Promise.resolve(hand('absent'));
  return navigator.clipboard.writeText(text).then(() => {
    st.copyHand = null;
    st.copied = { v: text };
    rrRender();
    setTimeout(() => { if (st.copied && st.copied.v === text) { st.copied = null; rrRender(); } }, RR_COPIED_MS);
  }, () => hand('refused'));
}

/** A field's change: the search, a new load balancer's name or task, a move to another load balancer. */
function rrChange(t) {
  const st = rrState;
  const act = t.dataset && t.dataset.act;
  if (act === 'q' && st.wiz) { st.wiz.q = t.value; st.wiz.why = null; return rrRender(); }
  if (act === 'lbName' && st.newLb) { st.newLb.name = t.value; st.newLb.err = ''; return rrRender(); }
  if (act === 'lbTask' && st.newLb) { st.newLb.task = t.value; return rrRender(); }
  if (act === 'lbNewPort' && st.newLb) { st.newLb.port = t.value; st.newLb.err = ''; return rrRender(); }
  if (act === 'lbPort') { st.port = { lb: t.dataset.v, value: t.value, err: '' }; return rrRender(); }
  if (act === 'version') {
    const n = t.dataset.v;
    const to = fbRecipe(fbState.B || {}, t.value);
    if (!to) return undefined;
    return rrAfter(fbSend('POST', `${rrSrv(n)}/version`, { model: to.id }, `${n} now runs ${to.version} (${to.file}) at its next Start`));
  }
  if (act === 'move') {
    const n = t.dataset.v;
    st.menu = null;
    const o = t.selectedOptions && t.selectedOptions[0];
    if (o && o.dataset && o.dataset.detach) return rrAfter(fbSend('POST', `${rrSrv(n)}/detach`, null, `${n} answers on no load balancer`));
    if (t.value) return rrAfter(fbSend('POST', `${rrSrv(n)}/attach`, { load_balancer: t.value }, `${n} now answers on ${t.value}`));
  }
  return undefined;
}

// ── the DOM half ─────────────────────────────────────────────────────────────────────────────────────────────

const rrEl = (id) => (typeof document !== 'undefined' && document && document.getElementById ? document.getElementById(id) : null);
const rrSet = (el, h) => { if (el && el._rr !== h) { el._rr = h; el.innerHTML = h; } };
function rrFocus(sel) {
  const e = typeof document !== 'undefined' && document.querySelector ? document.querySelector(sel) : null;
  if (e && e.focus) e.focus({ preventScroll: true });
}

/** The recipe list's "more below" cue: faded at its foot while rows lie below the fold, plain once scrolled to the end. */
function rrFade() {
  const l = typeof document !== 'undefined' && document.querySelector ? document.querySelector('#rr-recipes .rr-rlist') : null;
  if (l && l.classList) l.classList.toggle('rr-fade', l.scrollTop + l.clientHeight < l.scrollHeight - 1);
}

/** WHAT A WRITE DID, in the runner (`#rr-say`): the board's toast (fleet_board.js `fbSay` — a start, a stop, a refusal in
 *  the API's own words), which the Cluster board's bar shows on the main page. On /legacy there is no board (operator
 *  2026-12-05: the runner moved, the board stayed), so the runner says it, or a write there would answer in silence. */
function rrSayLine() {
  const say = rrEl('rr-say');
  if (!say) return;
  const t = fbState.ui && fbState.ui.toast;
  say.hidden = !t;
  rrSet(say, t ? rrE(t.text) : '');
  if (say.classList) say.classList.toggle('rr-say-bad', !!(t && t.bad));
}

/** Draw the runner from the board's last document. Called with every status gateway.js takes, and after each write. */
function rrRender() {
  const host = rrEl('recipe-runner');
  if (!host) return;
  rrSayLine();
  const B = fbState.B;
  const top = rrEl('rr-top');
  const wiz = rrEl('rr-wiz');
  const a = document.activeElement;
  if (!B) {
    // NO DOCUMENT, NO LIST: the reason, never a list drawn from a stale one
    rrSet(top, fbState.error ? `<p class="rr-bad">Can't read the fleet: ${rrE(fbState.error)}</p>` : '<p class="rr-empty">reading the fleet…</p>');
    wiz.hidden = true;
    return;
  }
  const keep = a && a.dataset && a.dataset.act && host.contains(a) && !a.matches('input[type="search"],input[type="text"]')
    ? `[data-act="${a.dataset.act}"]${a.dataset.v != null ? `[data-v="${CSS.escape(a.dataset.v)}"]` : ''}` : null;
  if (!(top.contains(a) && a.matches && a.matches('select,input[type="text"]'))) rrSet(top, rrTopHtml(B, rrState, fbNow()));
  const w = rrState.wiz;
  if (w && w.lb && !fbLbs(B).some((l) => l.name === w.lb)) rrState.wiz = null;
  wiz.hidden = !rrState.wiz;
  if (rrState.wiz) {
    rrSet(rrEl('rr-wiz-head'), rrWizHeadHtml(B, rrState));
    const q = rrEl('rr-q');
    const searching = rrState.wiz.mode === 'run' && !rrState.wiz.recipe;
    q.hidden = !searching;
    if (a !== q && q.value !== rrState.wiz.q) q.value = rrState.wiz.q;
    rrSet(rrEl('rr-recipes'), rrRecipesHtml(B, rrState));
    rrFade();
    rrSet(rrEl('rr-options'), rrOptionsHtml(B, rrState));
    rrSet(rrEl('rr-start'), rrStartHtml(B, rrState));
  }
  if (keep && document.activeElement !== a) { const e = host.querySelector(keep); if (e && e.focus) e.focus({ preventScroll: true }); }
}
// a board read redraws the runner at once (fleet_board.js `fbReadHooks`), not a status tick behind the document
if (typeof fbReadHooks !== 'undefined') fbReadHooks.push(rrRender);

(() => {
  const host = rrEl('recipe-runner');
  if (!host || !host.addEventListener) return;
  host.addEventListener('click', (e) => {
    const b = e.target.closest('button[data-act]');
    if (b && !b.disabled && b.getAttribute('aria-disabled') !== 'true') { rrAct(b.dataset.act, b.dataset); return; }
    if (b && b.getAttribute('aria-disabled') === 'true') rrAct(b.dataset.act, b.dataset);   // a grey recipe: its why
  });
  host.addEventListener('change', (e) => {
    const t = e.target;
    if (t.dataset && t.dataset.act === 'pick') return rrAct('pick', t.dataset);
    if (t.dataset && (t.dataset.act === 'move' || t.dataset.act === 'lbTask')) return rrChange(t);
    return undefined;
  });
  host.addEventListener('scroll', (e) => { if (e.target.classList && e.target.classList.contains('rr-rlist')) rrFade(); }, true);
  host.addEventListener('input', (e) => { const t = e.target; if (t.dataset && ['q', 'lbName', 'lbNewPort', 'lbPort'].includes(t.dataset.act)) rrChange(t); });
  host.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && rrState.wiz) { rrState.wiz = null; rrRender(); rrFocus('#recipe-runner [data-act="run"]'); return; }
    if (e.key === 'Enter' && e.target && e.target.id === 'rr-q') {
      e.preventDefault();
      const r = host.querySelector('#rr-recipes .rr-recipe[aria-disabled="false"]');
      if (r) rrAct('recipe', r.dataset);
    }
    if (e.key === 'ArrowDown' && e.target && e.target.id === 'rr-q') {
      e.preventDefault();
      rrFocus('#rr-recipes button');
    }
  });
  rrRender();
})();
