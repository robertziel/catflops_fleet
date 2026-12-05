# Changelog

## 2026-12-04

- `1x-gb10` kv_cache_memory 56 → 54 GiB (the operator's choice, 2026-12-04): TensorFold's startup reserve (12.8 GiB on a GB10) now counts in the fit, and 56 + 28 + 12.8 is past a 95 GiB node bound.
- A recipe directory of its own: `library/recipes/qwen3.8-27b-tensorfold-nvfp4.yml` moved to `qwen3.8-27b-tensorfold-nvfp4/recipe.yml` unchanged, with the standard files (README.md, NOTICE, tests/; a standalone where a one-box target has tested settings), ready to be extracted as its own repository.

## 2026-12-03

- Its own recipe file with per-hardware targets: the `library/recipes.json` row split out, the tuned knobs moved into its targets' settings.
