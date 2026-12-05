/* THE SERVER EDITOR — ONE DEFINITION FOR BOTH PAGES (operator, 2026-12-05: "anything below this part move to separate
 * `/legacy` view").
 *
 *   WHAT IT IS    the selected server's settings (`#cluster-settings`: every field, its limits and notes, the estimate,
 *                 Apply & restart / Save for next start with its inline confirm, the defaults), the measured
 *                 recommendation line over them (`#cluster-recommended`) and its ONE primary action
 *                 (`#cluster-action`: Start / Stop held, Clear KV, the force line, the refusal). gateway.js draws and
 *                 wires them by id for the SELECTED server (clusters.js `selectedCluster`).
 *   WHERE IT IS   in `#server-editor`, a home both pages carry: on `/` a HIDDEN home the grid's per-cell Settings
 *                 borrows (box_grid.js `bgEditor` MOVES `#cluster-settings` and `#cluster-action` into the cell and
 *                 back — the same nodes, their listeners and ids with them); on `/legacy` inside the selected server's
 *                 panel, where it always stood. The markup was the panel's (index.html, before the split); kept here
 *                 so the two pages can never carry two different editors.
 *   NO HOME       a page that loads this file without `#server-editor` is refused here, by name — a grid Settings that
 *                 quietly opens nothing would be the failure found later.
 *
 * Loaded BEFORE gateway.js (it wires these elements at load). Self-contained: tests/legacy_split.node.js requires it.
 */
'use strict';

/** The editor's markup, as the panel carried it — its comments say what each part is and which gateway.js render
 *  draws it. */
const SERVER_EDITOR_HTML = `
<!-- What the ranks' KV pool actually holds, measured — the page offers this concurrency when
     the operator has chosen none, so it must be able to say where the number came from. Also
     where a clamped write explains itself, whether or not the settings are folded away. -->
<span id="cluster-recommended" class="cluster-hint" hidden></span>

<!-- THE ENGINE SETTINGS the pair is launched with, one field per vLLM variable: its value, its
     default and — while a pair runs — what it RUNS with when that differs from what is stored
     (\`cluster.effective\` vs \`cluster.desired\`). A switched-on cluster applies a change by restarting
     the pair in place; a stopped one saves it for its next Start. The notes under the fields are
     data — the default, what the running pair has; a warning under a pick the start's memory check
     would refuse is numbers too (the cost per unit, where it is checked), with the sentence it
     replaced in its \`title\`.

     Open while Start is offered — model and concurrency are the app's two choosers — and folded
     behind its summary while the cluster is on. Every field is in this one flat group, in reading
     order: nothing is a disclosure further in (gateway.js \`renderSettingsDisclosure\`).

     PICKING ANOTHER MODEL FILLS THIS WHOLE GROUP with that model's own measured-best start input
     (library/measurements.json \`launch.cluster.tuned\`, 2026-10-05) — its concurrency, context, prefill budget,
     drafter depth, pool and PLE placement — and each note says "measured" with the run it came from
     in its \`title\`. A model nobody has A/B'd shows the gateway's configured defaults, as every model
     did before. -->
<details id="cluster-settings" class="cluster-settings">
  <summary id="cluster-settings-summary">Settings</summary>
  <div class="choosers">
    <!-- A RECIPE SERVER runs its recipe: said here as text, the Model picker hidden (server_editor.js
         \`editorRecipeLine\`); the picker stays for a server written by hand. -->
    <p id="rr-recipe-said" class="rr-recipe-said" hidden></p>
    <!-- THE MODEL PICKER is a select-only combobox (WAI-ARIA APG), not a native <select>: the trigger
         shows the picked checkpoint — name, engine and twin badges, its figures as chips — and the
         listbox under it the rows grouped by model family, the ✓ row, the row the pair RUNS, and a
         row missing on a box greyed with the box named (operator, 2026-10-10: "Let's not use standard
         select, use UX UI"; a native dropdown held nine 120-character lines). The <select> STAYS, read
         by a screen reader never (aria-hidden, out of the tab order) and by the page always: it is the
         state holder — value \`<id>\` or \`<id>@uncensored\`, the 'change' event, dataset.dirty — so
         pickedRow, clusterChanges and the Start body read exactly what they read before (gateway.js
         \`renderModelChoice\`, \`pickerKeydown\`). One accessible control, the combobox, carries the label. -->
    <div class="chooser cs-model">
      <label id="cluster-model-label" for="cluster-model-button">Model</label>
      <div id="cluster-model-picker" class="model-picker">
        <button id="cluster-model-button" class="mp-button" type="button" role="combobox" aria-haspopup="listbox"
                aria-expanded="false" aria-controls="cluster-model-list" aria-labelledby="cluster-model-label"
                aria-describedby="cluster-model-note"></button>
        <div id="cluster-model-list" class="mp-list" role="listbox" aria-labelledby="cluster-model-label" hidden></div>
      </div>
      <select id="cluster-model" class="vh" aria-hidden="true" tabindex="-1"></select>
      <span id="cluster-model-note" class="cs-note" hidden></span>
      <!-- THE ESTIMATE, the operator's explicit choice (docs/design/engines.md): shown only for a model never
           measured on these cards, unchecked on every pick; a Start sends \`estimated: true\` only when checked. -->
      <label id="cluster-estimated-row" class="cs-note" hidden><input id="cluster-estimated" type="checkbox">
        start sized by the estimate — <span id="cluster-estimated-why"></span></label>
    </div>
    <!-- The scheduler's four, joined: one block, a hairline between rows. -->
    <div class="cs-group">
    <div class="chooser cs-field">
      <div class="cs-head"><label for="cluster-seqs">Concurrency</label> <span class="cs-var">max_num_seqs</span></div>
      <div class="cs-control">
        <select id="cluster-seqs" aria-describedby="cluster-seqs-note cluster-recommended cluster-seqs-warn"></select>
        <input id="cluster-seqs-custom" class="cs-custom" type="number" inputmode="numeric" min="1" max="48" step="1"
               aria-label="custom value for seqs" hidden>
        <span class="cs-unit">seqs</span>
      </div>
      <span id="cluster-seqs-note" class="cs-note"></span>
      <!-- What the start gate charges per seat above the model's own anchor: words AND tooltip are written
           by gateway.js from the estimate of the model in the picker ("not measured" for one nobody
           calibrated) — the same for the prefill budget and the PLE split below. -->
      <span id="cluster-seqs-warn" class="cs-warn" hidden></span>
    </div>
    <div class="chooser cs-field">
      <div class="cs-head"><label for="cluster-batched">Prefill budget</label> <span class="cs-var">max_num_batched_tokens</span></div>
      <div class="cs-control">
        <select id="cluster-batched" aria-describedby="cluster-batched-note cluster-batched-warn"></select>
        <input id="cluster-batched-custom" class="cs-custom" type="number" inputmode="numeric" min="2048" max="65536" step="1"
               aria-label="custom value for batched" hidden>
        <span class="cs-unit">tokens/step</span>
      </div>
      <span id="cluster-batched-note" class="cs-note"></span>
      <span id="cluster-batched-warn" class="cs-warn" hidden></span>
    </div>
    <div class="chooser cs-field">
      <div class="cs-head"><label for="cluster-context">Context</label> <span class="cs-var">max_model_len</span></div>
      <div class="cs-control">
        <select id="cluster-context" aria-describedby="cluster-context-note cluster-context-warn"></select>
        <span class="cs-unit">tokens</span>
      </div>
      <span id="cluster-context-note" class="cs-note"></span>
      <!-- A node whose window is not the one its fleet file declares: the fleet's, beside the node's. -->
      <span id="cluster-context-warn" class="cs-warn" hidden></span>
    </div>
    <!-- A node the LB requests sets the share of its card vLLM may take; the pair pins its KV pool instead. -->
    <div id="cluster-util-row" class="chooser cs-field" hidden>
      <div class="cs-head"><label for="cluster-util">GPU memory</label> <span class="cs-var">gpu_memory_utilization</span></div>
      <div class="cs-control">
        <select id="cluster-util" aria-describedby="cluster-util-note cluster-fit"></select>
        <span class="cs-unit">of the card</span>
      </div>
      <span id="cluster-util-note" class="cs-note"></span>
    </div>
    <div class="chooser cs-field">
      <div class="cs-head"><label for="cluster-spec">Speculative tokens</label> <span class="cs-var">num_speculative_tokens</span></div>
      <div class="cs-control">
        <select id="cluster-spec" aria-describedby="cluster-spec-note"></select>
        <span class="cs-unit">drafts/step</span>
      </div>
      <span id="cluster-spec-note" class="cs-note"></span>
    </div>
    </div>
    <!-- The memory's three, joined the same way: the pool, where the PLE table sits, the disk tier. -->
    <div class="cs-group">
    <div class="chooser cs-field">
      <div class="cs-head"><label for="cluster-kv">KV pool</label> <span class="cs-var">kv_cache_memory</span></div>
      <div class="cs-control">
        <select id="cluster-kv" aria-describedby="cluster-kv-note cluster-kv-warn"
                title="the KV pool per rank, pinned at launch; auto is sized at each Start to the RAM the boxes have left, keeping broker_parrot's floor under load"></select>
        <span id="cluster-kv-unit" class="cs-unit">per rank</span>
      </div>
      <span id="cluster-kv-note" class="cs-note"></span>
      <span id="cluster-kv-warn" class="cs-warn" hidden
            title="the pool is pinned and allocated up front, so every extra GiB is one the box must have free at launch; the estimate beside each box says what this pool needs and what the box has">pinned at launch &middot; must be free on every box</span>
    </div>
    <!-- The pool's element type (kv_cache_dtype): the options are what THIS server's engine image runs on its cards
         (cluster.kv_cache_dtypes), a refused one disabled with the image's words; hidden for an LB that publishes none. -->
    <div class="chooser cs-field" id="cluster-dtype-row" hidden>
      <div class="cs-head"><label for="cluster-dtype">KV type</label> <span class="cs-var">kv_cache_dtype</span></div>
      <div class="cs-control">
        <select id="cluster-dtype" aria-describedby="cluster-dtype-note"
                title="the KV cache's element type: what the engine image accepts on this server's cards; applied by a restart"></select>
      </div>
      <span id="cluster-dtype-note" class="cs-note"></span>
    </div>
    <div class="chooser cs-field">
      <div class="cs-head"><label for="cluster-ple">PLE table</label> <span class="cs-var">ple_replicate</span></div>
      <div class="cs-control">
        <select id="cluster-ple" aria-describedby="cluster-ple-note cluster-ple-warn"></select>
      </div>
      <span id="cluster-ple-note" class="cs-note"></span>
      <span id="cluster-ple-warn" class="cs-warn" hidden></span>
    </div>
    <div class="chooser cs-field">
      <div class="cs-head"><label for="cluster-offload">KV offload</label> <span id="cluster-offload-var" class="cs-var">kv_offload_gib</span></div>
      <div class="cs-control">
        <select id="cluster-offload" aria-describedby="cluster-offload-note cluster-offload-warn"></select>
        <span id="cluster-offload-unit" class="cs-unit">NVMe</span>
      </div>
      <span id="cluster-offload-note" class="cs-note"></span>
      <span id="cluster-offload-warn" class="cs-warn" hidden
            title="untested on this fleet: the config parses and the disk is writable, but no engine has ever started with it; if it fails at init BOTH ranks fail and the pair does not come up, which is why off is the default"><b>untested on this fleet</b> &middot; an init failure takes both ranks down</span>
    </div>
    </div>
    <!-- The settings only an engine's declaration names (fleet.py NodeEngine; gateway.js renderDeclaredRows). -->
    <div id="cluster-engine-fields" class="cs-group" hidden></div>
  </div>
  <!-- A node this LB only observes: what it says it runs with that has no field above — its engine, GPU memory
       fraction, KV cache dtype, prefix caching, checkpoint and served name, each marked against its fleet file
       where that declares it too — and what only the fleet file says (image, parsers), under those words
       (gateway.js \`renderObservedSettings\`). -->
  <!-- A node the LB requests: what the selection needs on the card, in the fleet's numbers — or its refusal. -->
  <p id="cluster-fit" class="cs-facts cs-fit" aria-live="polite" hidden></p>
  <p id="cluster-node-facts" class="cs-facts" hidden></p>
  <p id="cluster-node-declared" class="cs-facts" hidden></p>
  <!-- What the selection costs on each box, while it can still be changed (M8) — under the
       choosers, as in the app; once the pair has launched, what each box really gave up beside it. -->
  <div id="cluster-estimate" class="cluster-estimate" aria-live="polite"
       aria-label="estimated memory per box for this selection" hidden></div>
  <!-- Apply & restart while the cluster is switched on, Save for next start while it is off: the
       button says which, and the line beside it lists exactly what it would send. -->
  <div class="cs-actions">
    <button id="cluster-apply" class="cluster-apply" type="button" hidden disabled>Apply &amp; restart</button>
    <!-- Fills the fields with their defaults, as an edit: nothing is sent until the button above is. -->
    <button id="cluster-defaults" class="cs-defaults" type="button" hidden disabled>Use catalog defaults</button>
    <span id="cluster-changes" class="cs-changes" aria-live="polite"></span>
  </div>
  <!-- THE DEPLOYMENT'S SAVED DEFAULT (saved_default.py): the form kept as this server's default on the
       gateway's machine — what every field's "default" means, what "Use saved default" returns to, and the next
       start at every gateway boot while the pair is off. It starts nothing. Both buttons confirm inline; a default
       the LB refuses at load is named here, never replaced (gateway.js \`renderSavedDefault\`). -->
  <div class="cs-saved">
    <p id="cluster-saved-default" class="cs-saved-line" hidden></p>
    <div class="cs-saved-buttons">
      <button id="cluster-save-default" class="cs-defaults" type="button" hidden disabled>Save as local default</button>
      <button id="cluster-clear-default" class="cs-defaults cs-clear" type="button" hidden>Clear local default</button>
    </div>
    <p id="cluster-saved-say" class="cs-saved-say" role="status" hidden></p>
  </div>
  <div id="cluster-default-confirm" class="cluster-confirm" role="alertdialog" aria-modal="false"
       aria-labelledby="cluster-default-confirm-title" aria-describedby="cluster-default-confirm-text" hidden>
    <b id="cluster-default-confirm-title">Save this as this machine's default?</b>
    <p id="cluster-default-confirm-text"></p>
    <div class="cc-buttons">
      <button id="cluster-default-confirm-go" class="cc-go" type="button">Save as local default</button>
      <button id="cluster-default-confirm-cancel" class="cc-cancel" type="button">Cancel</button>
    </div>
  </div>
  <!-- A restart drops what the pair is serving and costs a cold start, so it is confirmed in words
       that say so — inline, so the panel keeps polling underneath. -->
  <div id="cluster-confirm" class="cluster-confirm" role="alertdialog" aria-modal="false"
       aria-labelledby="cluster-confirm-title" aria-describedby="cluster-confirm-text" hidden>
    <b id="cluster-confirm-title">Restart the pair at these settings?</b>
    <p id="cluster-confirm-text"></p>
    <div class="cc-buttons">
      <button id="cluster-confirm-go" class="cc-go" type="button">Restart the pair</button>
      <button id="cluster-confirm-cancel" class="cc-cancel" type="button">Cancel</button>
    </div>
  </div>
  <span id="cluster-hint" class="cluster-hint" hidden>locked until off</span>
</details>

<!-- THE ONE PRIMARY ACTION for the state: Stop exactly while the switch is on, Start otherwise.
     Press and HOLD for CLUSTER_HOLD_MS — the track along its bottom fills, then it is sent; let go
     earlier and nothing is (gateway.js \`holdButton\`). Its label and tint are set per poll. -->
<div id="cluster-action" class="cp-action">
  <!-- A local node's RAM estimate beside a running pair (cluster_run \`_beside_problem\`): an alert, Start proceeds. -->
  <p id="cluster-alert" class="cp-alert" role="status" hidden></p>
  <button id="cluster-toggle" class="hold start" type="button">
    <span class="hold-fill" aria-hidden="true"></span>
    <i class="hold-icon" aria-hidden="true"></i>
    <span class="hold-label">Start server</span>
    <span class="hold-pill">hold 1 s</span>
    <span class="hold-track" aria-hidden="true"><i></i></span>
  </button>
  <p id="cluster-caption" class="cp-caption" hidden></p>
  <!-- CLEAR KV (kv_retention.py): drop what the selected server caches, in the scope picked in the boxes (all, or
       by last use: kv_scope.py). Drawn only where its engine takes one; a scope it cannot drop is a struck box. -->
  <div class="kv-scope" hidden>
    <select id="kv-clear-scope" aria-label="What Clear KV drops"></select>
  </div>
  <p id="kv-clear-why" class="cp-caption" hidden></p>
  <button id="kv-clear" class="hold kv-clear" type="button" hidden>
    <span class="hold-fill" aria-hidden="true"></span>
    <span class="hold-label">Clear KV</span>
    <span class="hold-pill">hold 3 s</span>
    <span class="hold-track" aria-hidden="true"><i></i></span>
  </button>
  <p id="kv-clear-say" class="cp-caption" role="status" hidden></p>
  <!-- A node the LB requests that is finishing what it serves before a restart or a stop: send the same wish now,
       cutting those requests (\`force\`). -->
  <button id="cluster-force" class="cs-force" type="button" hidden>Cut them now</button>
  <div id="cluster-error" class="cluster-error" role="alert" hidden></div>
</div>
`;

/** THE MODEL LINE OF A RECIPE SERVER: the Model card-select stays for a server written by hand (several models to pick
 *  from); a recipe server runs its recipe — said as text, the picker hidden. The editor's own rule, so it runs on both
 *  pages (it was recipe_runner.js `rrModelChooser` until the runner moved to /legacy, 2026-12-05). `B` is the board's
 *  document (fleet_board.js `fbState.B`), `selected` the selected server's name (clusters.js `selectedCluster`); with
 *  no document yet nothing is changed — the picker stays as drawn until the board says what the server runs. */
function editorRecipeLine(B, selected) {
  const pick = document.querySelector('#cluster-settings .cs-model');
  const said = document.getElementById('rr-recipe-said');
  if (!B || !pick || !said) return;
  const s = typeof selected === 'string' ? fbServers(B).find((x) => x.name === selected) : null;
  const r = s && s.recipe ? fbRecipe(B, s.recipe) : null;
  pick.hidden = !!(s && s.recipe);
  said.hidden = !(s && s.recipe);
  const html = s && s.recipe ? `<span class="rr-said-k">Recipe</span> <b>${fbEsc(r ? fbPickName(r) : s.recipe)}</b>${s.target ? ` · ${fbEsc(s.target)}` : ''}` : '';
  if (said.innerHTML !== html) said.innerHTML = html;
}

/** Put the editor into the page's home for it: `#server-editor`, or a refusal naming it. */
function mountServerEditor(doc) {
  const host = doc.getElementById('server-editor');
  if (!host) throw new Error('server_editor.js: this page has no #server-editor — the server editor has no home here');
  host.innerHTML = SERVER_EDITOR_HTML;
  return host;
}

if (typeof document !== 'undefined' && document && document.getElementById) mountServerEditor(document);
if (typeof module !== 'undefined') module.exports = { SERVER_EDITOR_HTML, mountServerEditor, editorRecipeLine };
