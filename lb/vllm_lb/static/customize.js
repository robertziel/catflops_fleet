/* THE CUSTOMIZE SWITCH — the panel's one place to change how it looks (operator, 2026-12-05: "copy customisation button
 * and system, though for now change only skin").
 *
 *   THE SWITCH   in every page's header (#customize-slot): four tiles and a track, `role="switch"`. On, the page is
 *                being customized: a bar opens under the header with what to do, one button per SECTION, and Reset /
 *                Cancel / Done. Off again (the switch, or Done) saves; Cancel or Esc drops the changes.
 *   SECTIONS     `CZ_SECTIONS`: today one, the Skin — a carousel of cards, every skin drawn small from its own colours,
 *                corners and wallpaper (Light · Dark · Auto first, then the other skins as the gateway lists them). The
 *                next sections (a font, a text size, a wallpaper — keys appearance.py's document would gain) are new
 *                entries here, each owning its part of the draft; nothing else changes.
 *   LIVE         a card picked is shown on the page at once (fleetSkin.preview) — nothing is saved until Done; Cancel
 *                puts the committed look back (fleetSkin.revert). The cards are one radio group: Tab lands on the
 *                picked card, ← → Home End pick the one beside it; ‹ › page the track while it has somewhere to go; the
 *                head counts the pick ("4 / 6").
 *   SAVED        Done POSTs ONE revision (POST /lb/appearance {base, doc}) — the gateway's, so every browser and device
 *                shows it — and only when the draft differs from what is shown. A 409 (someone saved since this page
 *                loaded) shows the newest and says so; any other refusal is said in the bar in the gateway's words
 *                (a member's 403, a skin no file has), and the mode stays open on the draft. Never a silent drop.
 *   A PROBLEM    a saved skin no file has any more (skin.js) is a notice under the header, with "Choose a skin", which
 *                opens the switch on the Skin section.
 *   A MEMBER     <html data-role="member"> (access.js): the switch is not drawn (customize.css) — the look is the
 *                admin's; the gateway refuses a member's save anyway (roles.member_may).
 *
 * The pure half (`CZ`) has no DOM and is what tests/customize.node.js exercises; the DOM half mounts at
 * DOMContentLoaded. Vanilla, no library: the LB ships no third-party script.
 */
'use strict';

const CZ_URL = '/lb/appearance';
const CZ_REDUCED = '(prefers-reduced-motion: reduce)';

// ── the pure half ─────────────────────────────────────────────────────────────────────────────────

/** A carousel's keys: ← → Home End move the pick, clamped at the ends; any other key is not the carousel's (null). */
function czStep(keys, picked, key) {
  const i = keys.indexOf(picked);
  const last = keys.length - 1;
  const to = { ArrowRight: Math.min(i + 1, last), ArrowLeft: Math.max(i - 1, 0), Home: 0, End: last };
  return key in to ? keys[to[key]] : null;
}

/** The card that takes Tab: the picked one — or, when the pick is no card (a saved skin no file has, the screen the
 *  "Choose a skin" notice opens), the first, so the radiogroup is never skipped by the keyboard. */
function czTabbable(keys, picked) {
  return keys.includes(picked) ? picked : keys[0];
}

/** The carousel's counter: "<n> / <N>", or "– / <N>" when the pick is no card. */
function czCounter(keys, picked) {
  const i = keys.indexOf(picked);
  return `${i < 0 ? '–' : i + 1} / ${keys.length}`;
}

/** The draft as it stands against the committed doc: what Done would save (null when nothing changed). */
function czChanged(committed, draft) {
  return Object.keys(draft).some((k) => draft[k] !== committed[k]) ? draft : null;
}

/** A refused save in one line: "<status> · <the gateway's message>". */
function czSaid(status, body) {
  const err = body && body.error;
  return `${status} · ${err && err.message ? err.message : (err && err.type) || 'no reason given'}`;
}

/** The mode's state machine — enter, pick, reset, cancel, done — over a skin API (fleetSkin's shape) and a `post`
 *  (url, body) → {status, body}. No DOM: the view reads it and calls it. */
class CzModel {
  constructor(skin, post) {
    this.skin = skin; this.post = post;
    this.on = false; this.draft = null; this.saving = false; this.message = '';
  }

  enter() {
    if (this.on) return;
    this.on = true; this.message = '';
    this.draft = { ...this.skin.appearance().doc };
  }

  /** Pick a skin (or auto): the page shows it at once. */
  pick(key) {
    if (!this.on) throw new Error('customize: pick() outside the mode');
    this.draft = { ...this.draft, skin: key };
    this.skin.preview(this.draft);
  }

  /** Reset: the gateway's default look (Aurora), as a draft — saved by Done like any pick. */
  reset() { this.pick(this.skin.appearance().default.skin); }

  cancel() {
    if (!this.on) return;
    this.on = false; this.draft = null; this.message = '';
    this.skin.revert();
  }

  /** Done: save the draft when it changed (one revision), then leave. Returns {saved, revision?}; a refusal keeps the
   *  mode open with the reason in `message` — the draft still shown, nothing dropped. */
  async done() {
    if (!this.on || this.saving) return { saved: false };
    const look = this.skin.appearance();
    const change = czChanged(look.doc, this.draft);
    if (!change) { this.on = false; this.draft = null; this.message = ''; return { saved: false }; }
    this.saving = true; this.message = '';
    let r;
    try {
      r = await this.post(CZ_URL, { base: look.revision, doc: change });
    } catch (e) {
      this.saving = false;
      this.message = `not saved — ${String((e && e.message) || e)}`;
      return { saved: false };
    }
    this.saving = false;
    if (r.status === 200) {
      this.skin.show(r.body.revision, r.body.doc);
      this.on = false; this.draft = null;
      return { saved: true, revision: r.body.revision };
    }
    if (r.status === 409 && r.body && typeof r.body.revision === 'number') {
      // someone saved since this page loaded: their revision is shown, the mode stays open to choose again
      this.skin.show(r.body.revision, r.body.doc);
      this.draft = { ...r.body.doc };
      this.message = `not saved — revision ${r.body.revision} was saved since this page loaded and is shown now; pick again`;
      return { saved: false };
    }
    this.message = `not saved — ${czSaid(r.status, r.body)}`;
    return { saved: false };
  }
}

const CZ = { URL: CZ_URL, step: czStep, tabbable: czTabbable, counter: czCounter, changed: czChanged, said: czSaid, Model: CzModel };

// ── the DOM half ──────────────────────────────────────────────────────────────────────────────────

function czEl(doc, tag, cls, text) {
  const e = doc.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function czButton(doc, cls, text, label) {
  const b = czEl(doc, 'button', cls, text);
  b.type = 'button';
  if (label) { b.setAttribute('aria-label', label); b.title = label; }
  return b;
}

/** One skin drawn small: its ground (and wallpaper), a panel, two ink lines and an accent pill, in its corners. */
function czPreview(doc, s) {
  const RADIUS = { none: '0px', sharp: '4px', soft: '10px', round: '16px' };
  const pv = czEl(doc, 'span', 'sk-pv');
  pv.setAttribute('aria-hidden', 'true');
  const set = { '--pv-bg': s.swatch['--bg'], '--pv-panel': s.swatch['--panel'], '--pv-ink': s.swatch['--ink'],
    '--pv-dim': s.swatch['--ink-dim'], '--pv-accent': s.swatch['--accent'], '--pv-line': s.swatch['--line'],
    '--pv-radius': RADIUS[s.style.radius] };
  Object.entries(set).forEach(([k, v]) => pv.style.setProperty(k, v));
  if (s.backgrounds.length) pv.style.backgroundImage = `url("${s.backgrounds[0].url}")`;
  const panel = czEl(doc, 'span', 'sk-pv-panel');
  panel.append(czEl(doc, 'span', 'sk-pv-title', 'Aa'), czEl(doc, 'span', 'sk-pv-line'),
    czEl(doc, 'span', 'sk-pv-line short'), czEl(doc, 'span', 'sk-pv-pill'));
  pv.append(panel);
  return pv;
}

/** THE SKIN SECTION: its button in the bar and its carousel. `model` holds the draft. */
class CzSkinSection {
  constructor(doc, win, model) { this.doc = doc; this.win = win; this.model = model; this.title = 'Skin'; }

  /** The carousel, rebuilt from the skins the page carries (fleetSkin.skins). */
  render(host) {
    const doc = this.doc;
    const skin = this.model.skin;
    const keys = skin.choices;
    const picked = this.model.draft.skin;
    const car = czEl(doc, 'section', 'sk-car');
    car.id = 'sk-car';
    car.setAttribute('aria-labelledby', 'sk-car-h');
    const head = czEl(doc, 'div', 'sk-car-head');
    const h = czEl(doc, 'h2', 'sk-car-title', 'Skin');
    h.id = 'sk-car-h';
    const count = czEl(doc, 'span', 'sk-car-count', czCounter(keys, picked));
    count.setAttribute('aria-hidden', 'true');
    head.append(h, count, czEl(doc, 'span', 'sk-car-note', 'every browser and device shows the skin saved here'));
    const row = czEl(doc, 'div', 'sk-car-row');
    const prev = czButton(doc, 'sk-car-nav', '‹', 'previous skins');
    const next = czButton(doc, 'sk-car-nav', '›', 'next skins');
    prev.dataset.page = 'prev'; next.dataset.page = 'next';
    const track = czEl(doc, 'div', 'sk-car-track');
    track.setAttribute('role', 'radiogroup');
    track.setAttribute('aria-labelledby', 'sk-car-h');
    keys.forEach((key) => {
      const on = key === picked;
      const card = czButton(doc, `sk-card${on ? ' on' : ''}`);
      card.setAttribute('role', 'radio');
      card.setAttribute('aria-checked', String(on));
      card.tabIndex = key === czTabbable(keys, picked) ? 0 : -1;
      card.dataset.look = key;
      if (key === 'auto') {
        const both = czEl(doc, 'span', 'sk-pv sk-pv-auto');
        both.setAttribute('aria-hidden', 'true');
        skin.skins.filter((s) => s.key === 'light' || s.key === 'dark').forEach((s) => both.append(czPreview(doc, s)));
        card.append(both);
      } else {
        card.append(czPreview(doc, skin.skins.find((s) => s.key === key)));
      }
      const name = czEl(doc, 'span', 'sk-card-name');
      if (on) { const tick = czEl(doc, 'span', 'sk-card-tick', '✓'); tick.setAttribute('aria-hidden', 'true'); name.append(tick); }
      name.append(doc.createTextNode(skin.label(key)));
      card.append(name);
      card.addEventListener('click', () => this.pick(host, key));
      track.append(card);
    });
    track.addEventListener('keydown', (e) => {
      const key = czStep(keys, this.model.draft.skin, e.key);
      if (key === null) return;
      e.preventDefault();
      this.pick(host, key);
    });
    const still = () => this.win.matchMedia && this.win.matchMedia(CZ_REDUCED).matches;
    const page = (dir) => track.scrollBy({ left: dir * track.clientWidth * 0.8, behavior: still() ? 'auto' : 'smooth' });
    prev.addEventListener('click', () => page(-1));
    next.addEventListener('click', () => page(1));
    const ends = () => {
      const scrolls = track.scrollWidth > track.clientWidth + 1;
      prev.hidden = next.hidden = !scrolls;
      prev.disabled = track.scrollLeft <= 1;
      next.disabled = track.scrollLeft + track.clientWidth >= track.scrollWidth - 1;
    };
    track.addEventListener('scroll', ends, { passive: true });
    row.append(prev, track, next);
    car.append(head, row);
    host.replaceChildren(car);
    ends();
    // the picked card in view — the track alone scrolls (scrollIntoView would scroll the page too, sideways on a phone)
    const card = track.querySelector('.sk-card.on');
    if (card && track.scrollTo) {
      track.scrollTo({ left: card.offsetLeft - (track.clientWidth - card.offsetWidth) / 2, behavior: 'auto' });
    }
    if (this.onResize) this.win.removeEventListener('resize', this.onResize);
    this.onResize = ends;
    this.win.addEventListener('resize', ends, { passive: true });
    return track;
  }

  pick(host, key) {
    this.model.pick(key);
    const track = this.render(host);
    const card = track.querySelector(`[data-look="${key}"]`);
    if (card) card.focus();
  }
}

/** The switch, the bar and the notice, on one page. */
class Customize {
  constructor(doc, win, skin, post) {
    this.doc = doc; this.win = win;
    this.model = new CzModel(skin, post);
    this.sections = [new CzSkinSection(doc, win, this.model)];
    this.open = null;      // the section whose panel is open
  }

  mount() {
    const doc = this.doc;
    const slot = doc.getElementById('customize-slot');
    const bar = doc.getElementById('cz-bar');
    if (!slot || !bar) throw new Error('customize.js: the page has no #customize-slot or #cz-bar');
    this.bar = bar;
    const sw = czButton(doc, 'cz-switch');
    sw.id = 'cz-switch';
    sw.setAttribute('role', 'switch');
    sw.setAttribute('aria-checked', 'false');
    sw.setAttribute('aria-controls', 'cz-bar');
    sw.title = 'Customize how the panel looks';
    const ico = czEl(doc, 'span', 'cz-ico'); ico.setAttribute('aria-hidden', 'true');
    const track = czEl(doc, 'span', 'cz-track'); track.setAttribute('aria-hidden', 'true');
    track.append(czEl(doc, 'span', 'cz-thumb'));
    sw.append(ico, czEl(doc, 'span', 'cz-switch-label', 'Customize'), track);
    sw.addEventListener('click', () => (this.model.on ? this.finish(true) : this.enter()));
    slot.replaceChildren(sw);
    this.sw = sw;
    doc.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this.model.on) { e.preventDefault(); this.finish(false); }
    });
    this.notice();
  }

  enter(section) {
    this.model.enter();
    this.open = section || this.sections[0];
    this.render();
  }

  /** Done (save) or Cancel: the bar closes on success; a refusal keeps it open with the reason. */
  async finish(save) {
    if (!save) { this.model.cancel(); this.render(); this.sw.focus(); return; }
    this.render();
    const r = await this.model.done();
    this.render();
    if (!this.model.on) {
      this.sw.focus();
      if (r.saved) this.flash(`Saved · ${this.model.skin.label(this.model.skin.get())} · revision ${r.revision}`);
    }
  }

  flash(text) {
    const f = this.doc.getElementById('cz-flash');
    if (!f) return;
    f.textContent = text;
    f.hidden = false;
    this.win.clearTimeout(this._flash);
    this._flash = this.win.setTimeout(() => { f.hidden = true; }, 4000);
  }

  render() {
    const doc = this.doc;
    const on = this.model.on;
    this.sw.setAttribute('aria-checked', String(on));
    this.bar.hidden = !on;
    if (!on) { this.bar.replaceChildren(); return; }
    const hint = czEl(doc, 'p', 'cz-hint', 'Pick a skin — the page shows it as you choose. Done keeps it for every browser; Cancel or Esc puts the old one back.');
    const tabs = czEl(doc, 'div', 'cz-sections');
    const panel = czEl(doc, 'div', 'cz-panel');
    this.sections.forEach((s) => {
      const b = czButton(doc, `cz-look${this.open === s ? ' on' : ''}`);
      b.setAttribute('aria-expanded', String(this.open === s));
      b.setAttribute('aria-controls', 'sk-car');
      const dot = czEl(doc, 'span', 'cz-look-dot'); dot.setAttribute('aria-hidden', 'true');
      b.append(dot, doc.createTextNode(` ${s.title}`));
      b.addEventListener('click', () => { this.open = this.open === s ? null : s; this.render(); });
      tabs.append(b);
    });
    const acts = czEl(doc, 'div', 'cz-actions');
    const reset = czButton(doc, 'cz-act', 'Reset');
    reset.title = `the gateway's default look (${this.model.skin.label(this.model.skin.appearance().default.skin)})`;
    const cancel = czButton(doc, 'cz-act', 'Cancel');
    const done = czButton(doc, 'cz-act cz-primary', this.model.saving ? 'Saving…' : 'Done');
    [reset, cancel, done].forEach((b) => { b.disabled = this.model.saving; });
    reset.addEventListener('click', () => { this.model.reset(); this.render(); });
    cancel.addEventListener('click', () => this.finish(false));
    done.addEventListener('click', () => this.finish(true));
    acts.append(reset, cancel, done);
    const msg = czEl(doc, 'p', 'cz-msg', this.model.message);
    msg.setAttribute('role', 'status');
    msg.hidden = !this.model.message;
    this.bar.replaceChildren(hint, tabs, acts, msg, panel);
    if (this.open) this.open.render(panel);
  }

  /** A saved skin no file has any more: said under the header, with the way to choose again. */
  notice() {
    const n = this.doc.getElementById('skin-notice');
    if (!n) throw new Error('customize.js: the page has no #skin-notice');
    const problems = this.model.skin.problems();
    n.hidden = !problems.length;
    n.replaceChildren();
    problems.forEach((p) => {
      const line = czEl(this.doc, 'div', 'sk-note', SK.said(p));
      const act = czButton(this.doc, 'cz-act', 'Choose a skin');
      act.addEventListener('click', () => this.enter(this.sections[0]));
      line.append(' ', act);
      n.append(line);
    });
  }
}

// ── boot ──────────────────────────────────────────────────────────────────────────────────────────
if (typeof document !== 'undefined' && document && document.addEventListener && typeof window !== 'undefined'
    && window.fleetSkin) {
  const post = async (url, body) => {
    const r = await fetch(url, { method: 'POST', credentials: 'same-origin', cache: 'no-store',
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    let parsed = null;
    try { parsed = await r.json(); } catch (e) { parsed = { error: { message: `HTTP ${r.status}, no JSON answer` } }; }
    return { status: r.status, body: parsed };
  };
  const boot = () => {
    const cz = new Customize(document, window, window.fleetSkin, post);
    window.fleetCustomize = cz;
    cz.mount();
    document.addEventListener('fleet:skin', () => cz.notice());
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
}
