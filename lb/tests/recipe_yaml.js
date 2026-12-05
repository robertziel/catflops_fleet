'use strict';
/* THE RECIPE FILES READ BY THE NODE TESTS (library/recipes/<model-id>/recipe.yml; one file a model since 2026-12-03, one directory since 2026-12-04). node:22-slim has no YAML
 * library and the panel tests take no dependency, so this reads the one subset `yaml.safe_dump` writes for a recipe:
 * block mappings, block sequences of scalars, `{}` / `[]`, plain / single- / double-quoted scalars, null, booleans and
 * numbers, `#` comment lines. Anything else THROWS naming file:line — a recipe written with a construct this does not
 * know is never read as something else. The LB reads the same files with PyYAML (vllm_lb/recipes.py). */
const fs = require('fs');

function scalar(text, where) {
  const t = text.trim();
  if (t === '' || t === 'null' || t === '~') return null;
  if (t === '{}') return {};
  if (t === '[]') return [];
  if (t === 'true') return true;
  if (t === 'false') return false;
  if (/^-?\d+$/.test(t)) return Number(t);
  if (/^-?\d+\.\d+(e[-+]?\d+)?$/i.test(t)) return Number(t);
  if (t.startsWith('"')) {
    if (!t.endsWith('"') || t.length < 2) throw new Error(`${where}: an unterminated double-quoted scalar`);
    return JSON.parse(t);                       // safe_dump's double-quoted escapes (\" \\ \n) are JSON's
  }
  if (t.startsWith("'")) {
    if (!t.endsWith("'") || t.length < 2) throw new Error(`${where}: an unterminated single-quoted scalar`);
    return t.slice(1, -1).replace(/''/g, "'");
  }
  if (/^[[{&*!|>%@`]/.test(t)) throw new Error(`${where}: ${JSON.stringify(t)} is YAML this reader does not take`);
  return t;
}

function splitKey(body, where) {
  if (body.startsWith('"') || body.startsWith("'")) {
    const q = body[0];
    let i = 1;
    for (; i < body.length; i += 1) {
      if (body[i] === '\\' && q === '"') { i += 1; continue; }
      if (body[i] === q) break;
    }
    if (body[i + 1] !== ':') throw new Error(`${where}: a quoted key with no ':' after it`);
    return [scalar(body.slice(0, i + 1), where), body.slice(i + 2)];
  }
  const m = /^([^:#]+?):(?:\s|$)(.*)$/.exec(body);
  if (!m) throw new Error(`${where}: ${JSON.stringify(body)} is not a 'key: value' line`);
  return [m[1], m[2]];
}

module.exports = function readRecipe(file) {
  const lines = fs.readFileSync(file, 'utf8').split('\n')
    .map((raw, i) => ({ raw, n: i + 1 }))
    .filter(({ raw }) => raw.trim() !== '' && !raw.trimStart().startsWith('#'))
    .map(({ raw, n }) => ({ indent: raw.length - raw.trimStart().length, body: raw.trim(), where: `${file}:${n}` }));
  let at = 0;
  function block(indent) {
    const first = lines[at];
    if (first.body.startsWith('- ') || first.body === '-') {
      const out = [];
      while (at < lines.length && lines[at].indent === indent && lines[at].body.startsWith('-')) {
        const { body, where } = lines[at];
        if (/^-\s*[^'"]*:\s/.test(body) || body.endsWith(':')) throw new Error(`${where}: a sequence of mappings is not read here`);
        out.push(scalar(body.slice(1), where));
        at += 1;
      }
      return out;
    }
    const out = {};
    while (at < lines.length && lines[at].indent === indent) {
      const { body, where } = lines[at];
      const [key, rest] = splitKey(body, where);
      if (Object.prototype.hasOwnProperty.call(out, key)) throw new Error(`${where}: ${key} is stated twice`);
      at += 1;
      if (rest.trim() !== '') { out[key] = scalar(rest, where); continue; }
      const next = lines[at];
      // A block sequence may sit at its key's own indent (safe_dump's style) or deeper; a mapping only deeper.
      if (next && (next.indent > indent || (next.indent === indent && next.body.startsWith('-')))) {
        out[key] = block(next.indent);
      } else {
        out[key] = null;
      }
    }
    if (at < lines.length && lines[at].indent > indent) throw new Error(`${lines[at].where}: indented under nothing`);
    return out;
  }
  const doc = block(0);
  if (at !== lines.length) throw new Error(`${lines[at].where}: not read`);
  return doc;
};
