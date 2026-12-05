/* THE SERVERS OF THIS RUN, as the page's tabs (worklog/parallel-clusters.md, "Servers, not clusters").
 *
 *   WORDS         to the operator a running engine is a SERVER; every box is the FLEET (the section above the tabs)
 *                 and a CLUSTER is a group of boxes in it (a box_group). The code, the API fields and the ids keep `cluster` for the engine — the
 *                 domain's name (status.servers, /lb/servers/<name>); renaming it is its own change.
 *   the TABS      ONE TAB PER SERVER in this run (its name, a state dot, the default one marked). A server tab only
 *                 SELECTS that server: gateway.js draws it (its card, its engine, its requests) in the one server
 *                 panel — there is no separate view. WAI-ARIA tablist: aria-selected, roving tabindex, arrow keys,
 *                 Home/End; the hash keeps the selection (`#<name>`).
 *   STARTING      not here: a server is started from the Fleet board above the tabs (fleet_board.js, "+ Add recipe").
 *   the SELECTION `selectedCluster`: which server gateway.js's `theCluster` means (its detail card, its switch, its head's
 *                 engine card, its requests). Set by a tab, or the first server of the run.
 *   KEYED RENDER  the tab buttons are rebuilt only when the run's names change; a changed state repaints its dot; so a
 *                 poll drops no focus.
 *   DEFAULT       the server a request naming no model goes to (fleet `default: true`) is marked on its tab.
 *
 * Self-contained (its own escape, no gateway.js helper at load): tests/server_tabs.node.js loads it alone. Loaded before
 * gateway.js, which hands it every status it polls (`renderClusters`) and redraws on a selection (`renderStatus`).
 */
'use strict';

const CL_TONE = { off: 'off', running: 'ok', failed: 'bad', stalled: 'warn', unknown: 'warn' };
const clEsc = (v) => String(v == null ? '' : v).replace(/[&<>"']/g,
  (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const clById = (id) => document.getElementById(id);
/** The DEFAULT server's chip (`default: true` in the view / the declared row): where an unnamed request goes. */
const clDefault = (c) => (c && c.default
  ? '<span class="cl-default" title="a request naming no model, or a name no server serves, goes here">default</span>' : '');
const clTabId = (name) => `tab-btn-s-${name}`;

/** The server gateway.js's detail card, engine card and requests draw (`theCluster`); null = the first of the run. */
let selectedCluster = null;
/** The run's server names, in order, as last rendered — the tab order. */
let clNames = [];
/** The tab ids in order: a server's per name. */
let clTabIds = [];
/** The selection, set from outside the tabs (gateway.js). */
function selectCluster(name) { selectedCluster = name; }

// ── the tabs ──────────────────────────────────────────────────────────────────────────────────────

/** The aria state of every tab from `selectedCluster`, and the hash (`#<name>`). */
function paintTabs(focus) {
  const current = clTabId(selectedCluster);
  clTabIds.forEach((id) => {
    const btn = clById(id);
    if (!btn) return;
    const on = id === current;
    btn.setAttribute('aria-selected', on ? 'true' : 'false');
    btn.tabIndex = on ? 0 : -1;
    if (on && focus && btn.focus) btn.focus();
  });
  try {
    const want = selectedCluster ? `#${selectedCluster}` : '';
    if (typeof location !== 'undefined' && location && (location.hash || '') !== want) {
      if (typeof history !== 'undefined' && history.replaceState) history.replaceState(null, '', want || location.pathname || '/');
      else location.hash = want;
    }
  } catch (e) { /* no location to keep */ }
}

/** Select a server's tab by name: the page then shows that server. An unknown name: nothing. */
function selectTab(name, focus) {
  if (!clNames.includes(name)) return;
  const changed = selectedCluster !== name;
  selectedCluster = name;
  // gateway.js draws the selected server from the status it last polled — the one entry, so nothing is drawn twice.
  if (changed && typeof renderStatus === 'function' && typeof lastStatus !== 'undefined' && lastStatus) renderStatus(lastStatus);
  paintTabs(focus);
}

/** Arrow keys move between tabs and select (WAI-ARIA tabs, automatic activation); Home/End to the ends. */
function tabKey(e) {
  const i = clTabIds.indexOf(String(e.target && e.target.id || ''));
  if (i < 0) return;
  const n = clTabIds.length;
  const next = { ArrowRight: (i + 1) % n, ArrowLeft: (i + n - 1) % n, Home: 0, End: n - 1 }[e.key];
  if (next == null) return;
  if (e.preventDefault) e.preventDefault();
  selectTab(clNames[next], true);
}

/** One server's tab: its state dot, its name, the default mark. */
function serverTab(c) {
  const state = String(c.state || 'unknown');
  return `<button id="${clTabId(c.name)}" role="tab" type="button" aria-selected="false" aria-controls="cluster-panel" tabindex="-1" `
    + `data-server="${clEsc(c.name)}" data-state="${clEsc(state)}">`
    + `<i class="diode ${CL_TONE[state] || 'warn'}" aria-hidden="true"></i>${clEsc(c.name)}${clDefault(c)}</button>`;
}

/** The server tabs, keyed by the run's names: rebuilt when the names change, each repainted when its markup did. */
function renderTabs(list) {
  const host = clById('tablist');
  if (!host) return;
  const names = list.map((c) => c.name);
  const sig = names.join('\u0001');
  if (host.dataset.names !== sig) {
    host.innerHTML = list.map(serverTab).join('');
    host.dataset.names = sig;
  } else {
    list.forEach((c) => {
      const btn = clById(clTabId(c.name));
      if (!btn) return;
      const html = serverTab(c);
      if (btn.dataset.sig === html) return;
      btn.dataset.sig = html;
      const state = String(c.state || 'unknown');
      btn.dataset.state = state;
      btn.innerHTML = `<i class="diode ${CL_TONE[state] || 'warn'}" aria-hidden="true"></i>${clEsc(c.name)}${clDefault(c)}`;
    });
  }
  list.forEach((c) => { const btn = clById(clTabId(c.name)); if (btn && !btn.dataset.sig) btn.dataset.sig = serverTab(c); });
  clNames = names;
  clTabIds = names.map(clTabId);
  if (!names.includes(selectedCluster)) selectedCluster = names[0] || null;
  paintTabs(false);
}

/** Every status gateway.js polls: the tabs from /lb/status.servers (the run's order). */
function renderClusters(s) {
  const views = (s || {}).servers;
  renderTabs(views && typeof views === 'object' ? Object.values(views) : []);
}


(() => {
  const list = clById('tablist');
  if (list && list.addEventListener) {
    list.addEventListener('click', (e) => {
      const b = e.target && e.target.closest ? e.target.closest('[role="tab"]') : null;
      if (b) selectTab(b.dataset.server, false);
    });
    list.addEventListener('keydown', tabKey);
  }
  // The hash at load: `#<name>` is the selection to keep once the run's names are known (`renderTabs` keeps it if the
  // run has it).
  let hash = '';
  try { hash = String((typeof location !== 'undefined' && location && location.hash) || '').replace('#', ''); } catch (e) { hash = ''; }
  if (hash) selectedCluster = decodeURIComponent(hash);
  paintTabs(false);
})();
