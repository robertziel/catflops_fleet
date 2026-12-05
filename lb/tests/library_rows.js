'use strict';
/* THE SHIPPED MODEL LIBRARY AS ROWS, for the panel's node tests: library/models.json merged by id with its recipe's
 * launch (library/recipes/<model-id>/recipe.yml; with the measured overhead from library/measurements.json) and the recipe's
 * per-hardware `targets` (the tuned settings live there since 2026-12-03, not in measurements) — the row shape the retired
 * catalog.json had, minus the deployment's folders (vllm_lb/catalog.py `document` is the LB's own assembler; the page
 * only ever sees its view in /lb/status). */
const fs = require('fs');
const path = require('path');

const LIBRARY = path.join(__dirname, '..', 'vllm_lb', 'library');
const read = (name) => JSON.parse(fs.readFileSync(path.join(LIBRARY, name), 'utf8'));
const readRecipe = require('./recipe_yaml.js');
const RECIPES = path.join(LIBRARY, 'recipes');

module.exports = function libraryRows() {
  const recipes = Object.fromEntries(fs.readdirSync(RECIPES, { withFileTypes: true })
    .filter((d) => d.isDirectory() && !d.name.startsWith('.')).map((d) => d.name).sort()
    .map((id) => readRecipe(path.join(RECIPES, id, 'recipe.yml'))).map((r) => [r.model, r]));
  const measured = Object.fromEntries(read('measurements.json').measurements.map((r) => [r.model, r]));
  return read('models.json').models.map((m) => {
    const recipe = recipes[m.id] || { launch: {}, targets: {} };
    const meas = measured[m.id] || {};
    const launch = {};
    for (const [mode, p] of Object.entries(recipe.launch)) launch[mode] = { ...p, ...((meas.launch || {})[mode] || {}) };
    return { ...m, launch, targets: recipe.targets, node_engine: recipe.node_engine, memory: meas.memory,
             engine_memory: meas.engine_memory };
  });
};
