/* SGLANG'S KV TIERS ON THE ENGINE CARD — host RAM and disk (HiCache), checked where gateway.js draws them, under node.
 *
 * Operator, 2026-12-02, over a screenshot of the pair's card: "Why ain't seeing disk KV here ?" The pair ran its disk
 * tier (64 GiB a rank) and the card showed nothing of it. What this pins (the block's figures are throughput.py
 * `kv_disk` / `kv_offload`, from tests/fixtures/sglang-metrics-2026-12-02-hicache-gen401.txt):
 *
 *   * the RAM tier SGLang counts in TOKENS fills the "kv · ram" tile: "99 % · 84.3k tok", used / size exact in the
 *     hover — the engine's own count, so no "derived" hover, and no GiB it never stated;
 *   * a "kv · disk" row under the tiles, one cell a figure, every cell a number with its unit: the tier's size per rank
 *     (the cluster's `kv_offload_gib`), its use, tokens written, hits out of RAM and out of disk with their rates, tokens
 *     read back, misses (their reasons in the hover), prefetches forfeited, tokens dropped;
 *   * a figure the engine does not state is "—", dimmed, its reason in its hover — the disk's USE always, a counter not
 *     created yet until it is; never a 0;
 *   * a tier ON (`kv_offload_gib` > 0) whose engine reports no disk family says so in the row, naming what is missing;
 *   * a tier OFF (no block, no `kv_offload_gib`) draws no row;
 *   * the row's cells are a grid of fixed cells, so its height follows the card's width, never the data.
 *
 *   node tests/kv_disk_tier.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const src = require('./palette_env').withPalette(fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.js'), 'utf8'));
const css = fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.css'), 'utf8');

const el = () => ({ addEventListener() {}, removeAttribute() {}, setAttribute() {}, append() {},
  classList: { toggle() {}, add() {}, remove() {} }, style: {}, hidden: false, innerHTML: '',
  textContent: '', value: '', dataset: {}, querySelectorAll: () => [], querySelector: () => null,
  focus() {}, observe() {}, closest: () => null, getBoundingClientRect: () => ({}) });
const document = { getElementById: el, createElementNS: el, createElement: el, addEventListener() {},
  querySelectorAll: () => [], querySelector: () => null, body: { style: {}, classList: { toggle() {} } },
  documentElement: { style: {}, classList: { toggle() {} } } };
const window = { addEventListener() {}, innerWidth: 1280, innerHeight: 800, matchMedia: () => ({
  matches: false, addEventListener() {} }), localStorage: { getItem: () => null, setItem() {} } };
const api = new Function('document', 'window', 'fetch', 'location', 'setInterval', 'setTimeout',
  'getComputedStyle', 'ResizeObserver', 'localStorage', 'navigator',
  `${src}\n;return { setTimeAxis, serverCard, kvRamTile, kvDiskRow };`)(
  document, window, () => new Promise(() => {}), { search: '', href: '' }, () => 0, () => 0,
  () => ({}), undefined, window.localStorage, { userAgent: 'node' });
api.setTimeAxis({ config: { probe_interval_s: 5 } });

let checks = 0;
const ok = (c, m, d) => { assert.ok(c, `${m}${d === undefined ? '' : ` — ${JSON.stringify(d)}`}`); checks++; };

const NOT_EXPOSED = 'not exposed by this server';
const USED_WHY = 'SGLang publishes no byte count of its disk tier: the file backend\'s LRUFileEvictor keeps it in-process '
  + 'and get_stats returns None';
/* The capture's figures, the second read moved as test_sglang_hicache.py moves it. */
const OFFLOAD = {
  tier_gib: null, tier_tokens: 84288, used_tokens: 83584, used_gib: null,
  reload: { bytes_s: null, window_s: null, why: NOT_EXPOSED, copy_gbps: null, copy_why: NOT_EXPOSED },
  store: { bytes_s: 1e8, window_s: 5, why: null, copy_gbps: 0.861, copy_why: null },
  occupancy_pct: 99.16476, occupancy_why: null, occupancy_derived: null,
};
const DISK = {
  written: { tokens: 93648, tok_s: 2000, window_s: 5, why: null },
  read: { tokens: null, tok_s: null, window_s: null, why: NOT_EXPOSED },
  hits: { ram: { tokens: 6400, tok_s: 1280, window_s: 5, why: null },
          disk: { tokens: 1280, tok_s: 256, window_s: 5, why: null } },
  found: { tokens: null, why: NOT_EXPOSED },
  misses: { tokens: 640, why: null, by_reason: { below_threshold: 0, host_capacity: 640, device_capacity: 0,
                                                 storage_transfer: 0, shrunk: 0, dropped: 0 } },
  forfeited: { tokens: 63040, why: null },
  dropped: { tokens: 0, why: null },
  used_bytes: null, used_why: USED_WHY,
};
const pair = (offload, disk) => ({
  kind: 'cluster', url: 'http://head:8100', live: true, running: 2, waiting: 0, inflight: 2, depth_known: true,
  served_models: ['Qwen/Qwen3.8-27B-SGLang'], max_model_len: 262144,
  throughput: { source: 'metrics', generated: { tok_s: 40 }, prompt: { tok_s: 900, computed_tok_s: 300 },
                kv_pool: { tokens: 2418368, bytes: 39623589888 }, kv_offload: offload, kv_disk: disk },
  history: { at: [100, 105], running: [2, 2], depth: [2, 2], gen_tok_s: [40, 40], kv_pct: [20, 21],
             kv_ram_pct: [99, 99.16476], kv_store_bytes_s: [null, 1e8], kv_reload_bytes_s: [null, null] },
});
const status = (gib) => ({ now: 106, cluster: { configured: true, state: 'running', topology: { tp: 2 },
                                                effective: gib === undefined ? {} : { kv_offload_gib: gib } } });

const tileOf = (html, label) => {
  const i = html.indexOf(`<span class="t-label">${label}</span>`);
  if (i < 0) return null;
  const start = html.lastIndexOf('<div class="tile', i);
  const next = html.indexOf('<div class="tile', i);
  return html.slice(start, next < 0 ? undefined : next);
};
const valOf = (t) => (t.match(/<b class="t-val"[^>]*>([^<]*)/) || [])[1];
const valAttrs = (t) => (t.match(/<b class="t-val"([^>]*)>/) || [])[1] || '';
const unitOf = (t) => (t.match(/<span class="t-unit">([^<]*)/) || [])[1];
/** The disk row's cells: [label, value, dim?, title]. */
const cellsOf = (html) => {
  const row = (html.match(/<div class="tier-row"[^>]*>(.*?)<\/div>/s) || [])[1];
  if (row == null) return null;
  // the hover is the whole value, then its reason: the reason alone is what follows "<label> <value> · "
  return [...row.matchAll(/<span class="stat( dim)?" title="([^"]*)"><span>([^<]*)<\/span><b>([^<]*)<\/b><\/span>/g)]
    .map(([, dim, title, k, v]) => {
      const whole = `${k} ${v}`;
      ok(title.startsWith(whole), 'every cell\'s hover starts with its whole value', [title, whole]);
      return [k, v, !!dim, title.slice(whole.length).replace(/^ · /, '')];
    });
};
const cell = (cells, k) => cells.find(([label]) => label === k);
const unescape = (t) => t.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, '&');

// ── the RAM tier SGLang counts in tokens ────────────────────────────────────────────────────────────────────────────
{
  const html = api.serverCard(status(64), pair(OFFLOAD, DISK));
  ok(/class="tiles tiles6"/.test(html), 'the RAM tier is a tile beside KV', html.match(/class="tiles tiles\d"/));
  const ram = tileOf(html, 'kv · ram');
  ok(valOf(ram) === '99' && unitOf(ram) === '% · 84.3k tok', 'headed in the engine\'s own unit: tokens',
     [valOf(ram), unitOf(ram)]);
  ok(!/derived/.test(valAttrs(ram)) && /title="83,584 \/ 84,288 tok · the engine&#39;s own count"/.test(valAttrs(ram)),
     'measured: the hover gives used / size exact and says it is the engine\'s own count', valAttrs(ram));
}

// ── the disk row: every figure with its unit ────────────────────────────────────────────────────────────────────────
{
  const html = api.serverCard(status(64), pair(OFFLOAD, DISK));
  const cells = cellsOf(html);
  ok(cells && cells.length === 9, 'one row of nine cells under the tiles', cells);
  ok(html.indexOf('class="tier-row"') > html.indexOf('class="tiles tiles6"'), 'under the tiles');
  ok(cells[0][0] === 'kv · disk' && cells[0][1] === '64 GiB / rank' && !cells[0][2], 'headed by the tier\'s size', cells[0]);
  ok(cells.map(([k]) => k).join('|') === 'kv · disk|used|written|RAM hits|disk hits|read|misses|forfeited|dropped',
     'in order: size, use, the flow in, the hits, the flow out, what went wrong', cells.map(([k]) => k));
  const used = cell(cells, 'used');
  ok(used[1] === '—' && used[2] && unescape(used[3]) === USED_WHY, 'the use is not published: "—", dim, why', used);
  ok(cell(cells, 'written')[1] === '93.6k · 2,000 tok/s', 'written: tokens and rate', cell(cells, 'written'));
  ok(cell(cells, 'RAM hits')[1] === '6.4k · 1,280 tok/s', 'hits out of RAM', cell(cells, 'RAM hits'));
  ok(cell(cells, 'disk hits')[1] === '1.3k · 256 tok/s', 'hits out of disk', cell(cells, 'disk hits'));
  const read = cell(cells, 'read');
  ok(read[1] === '—' && read[2] && read[3] === NOT_EXPOSED, 'read back: not created yet, "—" with why — never 0', read);
  const miss = cell(cells, 'misses');
  ok(miss[1] === '640 tok' && miss[3] === '640 host capacity', 'misses, their reasons in the hover', miss);
  ok(cell(cells, 'forfeited')[1] === '63.0k tok', 'prefetches forfeited before their lookup', cell(cells, 'forfeited'));
  ok(cell(cells, 'dropped')[1] === '0 tok' && !cell(cells, 'dropped')[2], 'a measured 0 is a 0, not dim',
     cell(cells, 'dropped'));
}

// ── a rate not measured yet: the total stands, the rate is "—" ──────────────────────────────────────────────────────
{
  const first = { ...DISK, written: { tokens: 83648, tok_s: null, window_s: null, why: 'first sample' } };
  const w = cell(cellsOf(api.kvDiskRow(pair(OFFLOAD, first), status(64).cluster)), 'written');
  ok(w[1] === '83.6k · — tok/s' && w[3] === 'first sample', 'the total, and "—" for the rate with why', w);
}

// ── the tier ON, but the engine reports none of it ──────────────────────────────────────────────────────────────────
{
  const html = api.serverCard(status(64), pair(null, null));
  const cells = cellsOf(html);
  ok(cells && cells[0][1] === '64 GiB / rank', 'the configured tier still heads its row', cells);
  const fig = cell(cells, 'figures');
  ok(fig && fig[1] === '—' && fig[2] && /kv_disk/.test(fig[3]), 'and says its figures are missing, naming them', fig);
}

// ── a block the engine reports, but no size the cluster states (a node only observed) ──────────────────────────────
{
  const cells = cellsOf(api.serverCard(status(undefined), pair(OFFLOAD, DISK)));
  ok(cells[0][1] === '—' && cells[0][2] && /kv_offload_gib/.test(cells[0][3]), 'no size: "—" naming the key', cells[0]);
}

// ── the tier OFF: nothing ──────────────────────────────────────────────────────────────────────────────────────────
{
  ok(!/tier-row/.test(api.serverCard(status(0), pair(null, null))), 'kv_offload_gib 0 and no block: no row');
  ok(!/tier-row/.test(api.serverCard(status(undefined), pair(null, null))), 'no key and no block: no row');
  const old = pair(null, null);
  delete old.throughput.kv_disk;
  ok(!/tier-row/.test(api.serverCard(status(undefined), old)), 'an older LB: no row');
}

// ── a fixed grid: its height follows the width, never the data ─────────────────────────────────────────────────────
{
  ok(/\.tier-row\s*\{[^}]*display:\s*grid[^}]*grid-template-columns:\s*repeat\(auto-fill,\s*minmax\(/.test(css),
     '.tier-row is a grid of fixed cells');
  ok(/\.tier-row > \.stat\s*\{[^}]*text-overflow:\s*ellipsis/.test(css), 'a long value is cut in its cell, not wrapped');
}

console.log(`kv_disk_tier: ${checks} checks ok`);
