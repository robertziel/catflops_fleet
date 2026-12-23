/* THE KV TILE SHOWS WHAT REQUESTS HOLD AND WHAT THE PREFIX CACHE HOLDS — checked where gateway.js draws it, under node.
 *
 * Operator, 2026-11-29, over the tile reading "44 % · 0.98M / 2.23M" while the pair's pool was full: "KV equals sum of
 * requests context in our panel so it's clearly not attention state cached", then "Let's show both? not one?". What
 * this pins:
 *
 *   * the head: in use and cached — "44% · cached 56%", the in-use share coloured on the load scale as before;
 *   * ONE graph of the one pool, 0-100 %: `history.kv_pct` from the base on the load scale, `kv_cached_pct` stacked on
 *     it as a second area in one quiet colour (reuse, not load), the room above them free;
 *   * a KV tier in the host's RAM: the axis past the VRAM pool by the tier's bytes, a dashed VRAM line at 100 %, the
 *     tier's fill (`kv_ram_pct`) as area above it — a spill out of VRAM shows;
 *   * the note: the engine's own used + cached / pool · free (`throughput.kv_cache`) — "0.98+1.25/2.23M · 1.2k free";
 *   * an engine that publishes no cache count (vLLM, TensorFold): "cached —" with the reason from
 *     `throughput.kv_cache.cached_why` in its title, the cached graph a gap — never an estimate.
 *
 *   docker run --rm -v "$PWD":/repo:ro -w /repo/lb node:22-slim node tests/kv_cached.node.js
 */
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const src = require('./palette_env').withPalette(fs.readFileSync(path.join(__dirname, '..', 'vllm_lb', 'static', 'gateway.js'), 'utf8'));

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
  `${src}\n;return { setTimeAxis, kvTile, scaleColor, rateColor, SPARKLINE_H };`)(
  document, window, () => new Promise(() => {}), { search: '', href: '' }, () => 0, () => 0,
  () => ({}), undefined, window.localStorage, { userAgent: 'node' });
api.setTimeAxis({ config: { probe_interval_s: 5 } });

let checks = 0;
const ok = (c, m, d) => { assert.ok(c, `${m}${d === undefined ? '' : ` — ${JSON.stringify(d)}`}`); checks++; };
const text = (html) => html.replace(/<[^>]+>/g, ' ').replace(/&middot;/g, '·').replace(/\s+/g, ' ').trim();

// The pair's live read, 2026-11-29: 979,929 in use + 1,251,177 cached + 1,244 free of 2,232,350.
const POOL = 2232350;
const s = { now: 120, config: { probe_interval_s: 5 }, servers: { pair: { effective: { model_choice: 'm' } } } };
const pair = (pool, cache) => ({ kind: 'cluster', server: 'pair', live: true, throughput: { kv_pool: pool, kv_cache: cache } });
const POOL_BLOCK = { tokens: POOL, bytes: null, blocks: null, block_tokens: null };
const sg = pair(POOL_BLOCK, { used: 979929, cached: 1251177, free: 1244, cached_why: null });
const hist = { at: [100, 105, 110, 115, 120], kv_pct: [40, 41, 43, 44, 43.9], kv_cached_pct: [50, 52, 55, 56, 56.0] };

const html = api.kvTile(s, sg, hist);
const t = text(html);
ok(/kv 44 ?% · cached 56%/.test(t), 'the head names both shares', t);
// the cached share is ONE span from its "·" on (class t-also): a compact grid card drops it whole and keeps "44 %",
// never a dangling "% ·" (UX audit 2026-12-22: the compact tile read "% · c…")
ok(/<span class="t-unit">%<span class="t-also"> · <span[^>]*>cached 56%<\/span><\/span><\/span>/.test(html), 'the unit, then the cached share as one droppable span', html);
ok(t.includes('0.98+1.25/2.23M · 1.2k free'), 'the note: used + cached / pool · free', t);
// THE ENGINE'S OWN COUNTS, not the rounded share: at kv_pct 43.9 the derived free would be 1,171 — still "1.2k" — so
// pin it where they part: kv_pct 44.0 derives -1,062 (clamped to 0 before), the engine says 1,244.
const t44 = text(api.kvTile(s, sg, { ...hist, kv_pct: [40, 41, 43, 44, 44.0] }));
ok(t44.includes('· 1.2k free'), 'free is the engine\'s count, not pool − rounded share − cached', t44);
// ONE POOL, ONE GRAPH (operator: "is that one memory pool? If so can't we simply have one graph with two area"): the
// cache is an area stacked on the in-use one — its top at in use + cached (43.9 + 56.0 = 99.9 %), its base at in use.
ok((html.match(/class="t-graph"/g) || []).length === 1 && !html.includes('t-pair'), 'one graph for the one pool', html);
const band = (html.match(/class="sparkline-stack" d="([^"]+)"/) || [])[1] || '';
const y = (v) => (1 + (api.SPARKLINE_H - 2) * (1 - v / 100)).toFixed(2);
ok(band.includes(`100.00 ${y(99.9)}`) && band.includes(`100.00 ${y(43.9)}`), 'the cache band spans in use → in use + cached', band);
ok(html.indexOf('sparkline-stack') < html.lastIndexOf('stroke-width="1.5"'), 'the in-use line is drawn over the band', html);
ok(html.includes(`fill="${api.rateColor(0.4)}"`) && !html.includes(api.scaleColor(0.56)), 'the cache wears one quiet colour, never the load scale', html);
ok(html.includes(`color:${api.scaleColor(0.439)}`), 'the in-use share wears the load scale as before', html);

// vLLM: no cache count — "cached —", the engine's reason in the title, the cached graph a gap.
const WHY = 'vLLM publishes no count of its cached-but-unreferenced blocks (kv_cache_usage_perc counts them free)';
const vl = pair(POOL_BLOCK, { used: null, cached: null, free: null, cached_why: WHY });
const vhtml = api.kvTile(s, vl, { at: hist.at, kv_pct: hist.kv_pct, kv_cached_pct: [null, null, null, null, null] });
const vt = text(vhtml);
ok(/kv 44 ?% · cached —/.test(vt), 'no cache count: a dash, never a number', vt);
ok(vhtml.includes(`title="${WHY}"`), 'the reason rides in the title', vhtml);
ok(vt.includes('0.98M / 2.23M') && !vt.includes(' + '), 'the note keeps what requests hold, no cached figure', vt);
ok(!/cached \d/.test(vt), 'no estimate of the cache anywhere', vt);
ok(!vhtml.includes('sparkline-stack'), 'no cache count: no band', vhtml);

// TensorFold: no pool figure AND no cache count — the reason still rides in (`kv_cache` is its own block).
const TF_WHY = 'its prompt cache is per stream and publishes no token count of what it keeps';
const thtml = api.kvTile(s, pair(null, { used: null, cached: null, free: null, cached_why: TF_WHY }), { at: hist.at, kv_pct: hist.kv_pct, kv_cached_pct: [null, null, null, null, null] });
ok(/cached —/.test(text(thtml)) && thtml.includes(`title="${TF_WHY}"`), 'TensorFold: the gap carries its reason', thtml);
// …and a gap whose reason did not arrive shows none: the page never writes a reason of its own.
const nhtml = api.kvTile(s, pair(POOL_BLOCK, null), { at: hist.at, kv_pct: hist.kv_pct, kv_cached_pct: [null, null, null, null, null] });
ok(/<span>cached —<\/span>/.test(nhtml), 'no reason sent: none invented', nhtml);

// A KV TIER IN THE HOST'S RAM (operator: "If we can offload from normal ram than add vram line, so we can see when it
// spills outside of vram"): the axis runs past the VRAM pool by the tier's size, in the engine's own bytes — 32 GiB
// over a 28 GB pool is 122.7 % more — a dashed VRAM line at 100 %, and the tier's fill as area ABOVE it.
const TIER = 32, POOL_BYTES = 28e9;
const tierPct = (100 * TIER * 2 ** 30) / POOL_BYTES;
const off = { tier_gib: TIER, occupancy_pct: 50, used_gib: 16, reload: {}, store: {} };
const vt2 = { kind: 'cluster', server: 'pair', live: true, throughput: {
  kv_pool: { ...POOL_BLOCK, bytes: POOL_BYTES }, kv_cache: { used: null, cached: null, free: null, cached_why: WHY }, kv_offload: off } };
const ohtml = api.kvTile(s, vt2, { at: hist.at, kv_pct: hist.kv_pct, kv_cached_pct: [null, null, null, null, null],
  kv_ram_pct: [10, 20, 30, 40, 50] });
const top = 100 + tierPct;
const yy = (v) => (1 + (api.SPARKLINE_H - 2) * (1 - v / top)).toFixed(2);
ok(new RegExp(`class="sparkline-target"[^>]*y1="${yy(100)}"`).test(ohtml), 'the VRAM line at 100 % of the pool', ohtml);
const spill = (ohtml.match(/class="sparkline-spill" d="([^"]+)"/) || [])[1] || '';
ok(spill.includes(`100.00 ${yy(100 + 0.5 * tierPct)}`) && spill.includes(`100.00 ${yy(100)}`), 'the tier fills above the VRAM line', spill);
ok(ohtml.includes(`fill="${api.scaleColor(0.6)}"`), 'a spill wears the load scale\'s warn colour', ohtml);
ok(ohtml.includes('max 44%'), 'the graph\'s label stays a percent of the pool', ohtml);
// No tier, or a pool whose bytes are unread: no VRAM line, no spill — never a converted guess.
ok(!html.includes('sparkline-spill') && !html.includes('sparkline-target'), 'no tier: no VRAM line', html);
const nob = api.kvTile(s, { ...vt2, throughput: { ...vt2.throughput, kv_pool: POOL_BLOCK } }, { ...hist, kv_ram_pct: [10, 20, 30, 40, 50] });
ok(!nob.includes('sparkline-spill'), 'pool bytes unread: no tier drawn', nob);

console.log(`ok ${checks}`);
