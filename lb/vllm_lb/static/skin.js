/* THE PANEL'S SKIN, applied before first paint (operator, 2026-12-05: "copy customisation button and system … change only
 * skin … make aurora default").
 *
 *   THE SKINS       every skin is a file of vllm_lb/library/skins/ (vllm_lb/skins.py). The gateway writes them into
 *                   every page's <head>: their list in <meta name="skins"> ([{key, label, base, style, swatch,
 *                   backgrounds}]), their colours and style in <style id="skins-css"> — a base skin's on
 *                   :root[data-skin="<base>"], any other's on :root[data-skin-key="<key>"].
 *   THE APPEARANCE  which skin shows is the GATEWAY'S, not this browser's: <meta name="appearance"> {revision, doc:
 *                   {skin}, default} — a revision kept in lb/state (vllm_lb/appearance.py) that every browser and device
 *                   shares; Aurora until someone chooses. The retired style switch's per-browser choice (localStorage
 *                   `lb.style`) is forgotten here at the first page: the gateway's Appearance decides.
 *   SHOWN AS        <html data-skin=<its base> data-skin-key=<key> data-skin-choice=<the doc's skin>>, so every rule for
 *                   its base applies too (skins.css's light block); color-scheme follows the base; the skin's first
 *                   wallpaper goes on <html> as --wallpaper + data-wallpaper. "auto" shows the light or dark base as
 *                   the system is set, and follows it when it changes.
 *   LOUD, NEVER SILENT  a page without its meta, a malformed list or Appearance, is broken: thrown, never "no skins". A
 *                   saved skin no file has any more (removed since it was saved) is a PROBLEM — in the console, on
 *                   <html data-appearance-error> and in the event (customize.js shows it as a notice with the way to
 *                   choose again); the page shows the dark base meanwhile and never picks another skin for anyone.
 *   COLOURS IN JS   every apply fires `fleet:skin` on document: palette.js drops its cached tokens, gateway.js and
 *                   benchmarks.js redraw what they computed from them.
 *
 * Loaded render-blocking in <head> of every gateway page, after the stylesheets. The pure half (`SK`) has no DOM and is
 * what tests/skin.node.js exercises; the API the Customize switch drives is window.fleetSkin. Vanilla, no library.
 */
'use strict';

const SK_BASES = ['light', 'dark'];
const SK_AUTO = 'auto';
const SK_SHOWN_ON_ERROR = 'dark';   // what a saved skin no file has any more shows, with the error on <html>
const SK_RETIRED_KEY = 'lb.style';  // the retired style switch's per-browser choice
const skFail = (msg) => { throw new Error(`skin.js: ${msg}`); };

// ── the pure half ─────────────────────────────────────────────────────────────────────────────────

/** A skins list as the page carries it, every entry checked — a malformed one is thrown, never "no skins". */
function skCheck(list) {
  if (!Array.isArray(list)) skFail('skins must be a list of {key, label, base, swatch, backgrounds}');
  list.forEach((s) => {
    if (!s || typeof s.key !== 'string' || typeof s.label !== 'string' || !SK_BASES.includes(s.base)) {
      skFail(`bad skin ${JSON.stringify(s)}`);
    }
    if (s.key === SK_AUTO) skFail(`no skin may be called ${SK_AUTO}`);
    if (!Array.isArray(s.backgrounds)) skFail(`skin ${s.key} has no backgrounds list`);
    if (!s.swatch || typeof s.swatch !== 'object') skFail(`skin ${s.key} has no swatch`);
  });
  SK_BASES.forEach((b) => { if (!list.some((s) => s.key === b)) skFail(`the page lists no ${b} skin (skins/${b}.yml)`); });
  return list;
}

/** An Appearance as the page carries it: {revision, doc: {skin}, default: {skin}} — anything else is thrown. */
function skCheckLook(look) {
  if (!look || typeof look.revision !== 'number' || !look.doc || typeof look.doc.skin !== 'string'
      || !look.default || typeof look.default.skin !== 'string') {
    skFail(`bad appearance ${JSON.stringify(look)}`);
  }
  return look;
}

/** The switch's order: light, dark, auto, then the other skins as the list has them. */
function skChoices(list) {
  return SK_BASES.concat([SK_AUTO], list.filter((s) => !SK_BASES.includes(s.key)).map((s) => s.key));
}

const skFind = (list, key) => list.find((s) => s.key === key) || null;

/** What `doc` shows on this page: {shown (a skin), key (the one asked for), problems: [{kind, skin}]}. A saved skin no
 *  file has is a problem, and the dark base is shown — never another skin. */
function skResolve(list, doc, prefersDark) {
  const key = doc.skin === SK_AUTO ? (prefersDark ? 'dark' : 'light') : doc.skin;
  const found = skFind(list, key);
  return { shown: found || skFind(list, SK_SHOWN_ON_ERROR), key, problems: found ? [] : [{ kind: 'skin', skin: key }] };
}

/** A problem as one line (the console, data-appearance-error, the notice). */
function skSaid(p) {
  return `saved skin "${p.skin}" is no skin file any more — showing the ${SK_SHOWN_ON_ERROR} base until a skin is chosen`;
}

/** The label a choice carries in the switch. */
function skLabel(list, choice) {
  if (choice === SK_AUTO) return 'Auto';
  const s = skFind(list, choice);
  if (!s) skFail(`no skin ${choice}`);
  return s.label;
}

/** `doc` onto <html>: the attributes, the colour scheme, the wallpaper, the error. Returns the event's detail. */
function skApply(root, list, doc, prefersDark) {
  const r = skResolve(list, doc, prefersDark);
  const errors = r.problems.map(skSaid);
  root.setAttribute('data-skin', r.shown.base);
  root.setAttribute('data-skin-key', r.shown.key);
  root.setAttribute('data-skin-choice', doc.skin);
  root.style.colorScheme = r.shown.base;
  const bg = r.shown.backgrounds[0] || null;
  if (bg) {
    root.style.setProperty('--wallpaper', `url("${bg.url}")`);
    root.setAttribute('data-wallpaper', bg.file);
  } else {
    root.style.removeProperty('--wallpaper');
    root.removeAttribute('data-wallpaper');
  }
  if (errors.length) root.setAttribute('data-appearance-error', errors.join('; '));
  else root.removeAttribute('data-appearance-error');
  return { choice: doc.skin, skin: r.shown.key, errors, problems: r.problems };
}

/** The page's meta tag as JSON: a page without it is broken — thrown. */
function skMeta(doc, name) {
  const tag = doc.querySelector(`meta[name="${name}"]`);
  if (!tag) skFail(`the page has no <meta name="${name}">`);
  const text = tag.getAttribute('content');
  if (!text) skFail(`<meta name="${name}"> is empty: the gateway writes it into every page it serves (appearance.py)`);
  return JSON.parse(text);
}

const SK = { BASES: SK_BASES, AUTO: SK_AUTO, SHOWN_ON_ERROR: SK_SHOWN_ON_ERROR, RETIRED_KEY: SK_RETIRED_KEY,
  check: skCheck, checkLook: skCheckLook, choices: skChoices, resolve: skResolve, said: skSaid, label: skLabel,
  apply: skApply, meta: skMeta };

// ── the DOM half: the page's skin, and the API the Customize switch drives ────────────────────────

/** The page's skin state. `show` commits a revision the server answered; `preview` shows a doc without committing it
 *  (the Customize switch's live preview); `revert` goes back to the committed one. Every apply fires `fleet:skin`. */
class SkinPage {
  constructor(doc, win, list, look) {
    this.doc = doc; this.win = win;
    this.list = skCheck(list);
    this.look = skCheckLook(look);
    this.shownDoc = this.look.doc;
    this.mq = win.matchMedia ? win.matchMedia('(prefers-color-scheme: dark)') : null;
    if (this.mq && this.mq.addEventListener) {
      this.mq.addEventListener('change', () => { if (this.shownDoc.skin === SK_AUTO) this.apply(this.shownDoc); });
    }
  }

  get choices() { return skChoices(this.list); }
  get skins() { return this.list.slice(); }
  label(choice) { return skLabel(this.list, choice); }
  get() { return this.look.doc.skin; }
  appearance() { return { revision: this.look.revision, doc: this.look.doc, default: this.look.default }; }
  problems() { return skResolve(this.list, this.look.doc, !!(this.mq && this.mq.matches)).problems; }

  apply(doc) {
    this.shownDoc = doc;
    const detail = skApply(this.doc.documentElement, this.list, doc, !!(this.mq && this.mq.matches));
    if (detail.errors.length) this.win.console.error(`appearance (revision ${this.look.revision}): ${detail.errors.join('; ')}`);
    this.doc.dispatchEvent(new this.win.CustomEvent('fleet:skin', { detail: { ...detail, revision: this.look.revision } }));
    return detail;
  }

  /** Show `doc` without committing it. A key the page lists no skin for is refused — a preview never shows a stand-in. */
  preview(doc) {
    if (doc.skin !== SK_AUTO && !skFind(this.list, doc.skin)) skFail(`no skin ${doc.skin} to preview`);
    return this.apply(doc);
  }

  /** Back to the committed revision (Cancel). */
  revert() { return this.apply(this.look.doc); }

  /** Commit a revision the server answered: the newer wins, an older one is ignored. */
  show(revision, doc) {
    if (typeof revision !== 'number' || !doc || typeof doc.skin !== 'string') skFail('show(revision, doc)');
    if (revision < this.look.revision) return null;
    this.look = { revision, doc, default: this.look.default };
    return this.apply(doc);
  }
}

// ── boot ──────────────────────────────────────────────────────────────────────────────────────────
// At once in <head> (the node harness hands no document, and runs nothing).
if (typeof document !== 'undefined' && document && document.documentElement && document.querySelector) {
  try { window.localStorage.removeItem(SK_RETIRED_KEY); } catch (e) { /* this browser keeps nothing: nothing to forget */ }
  window.fleetSkin = new SkinPage(document, window, skMeta(document, 'skins'), skMeta(document, 'appearance'));
  window.fleetSkin.revert();
}
