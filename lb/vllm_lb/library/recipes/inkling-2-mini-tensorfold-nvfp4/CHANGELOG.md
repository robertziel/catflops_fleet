# Changelog

## 2026-12-15

- Version `Uncensored`: inkling-2-mini-derisked-tensorfold-nvfp4, launched at the same settings as the original and run at them on this fleet
  (library/measurements.json). It replaces that model's own recipe directory.

## 2026-12-04 (measured)

- Measured on one GB10 of this fleet at the target's own settings (8 x 262,144, fp8 KV, DFlash2, vision, thinking): loaded in 57.9 s; 8 concurrent 7,215-token prompts x 1,500 generated tokens all answered 200 in 54-77 s; peak 65.23 GiB. `1x-gb10` kv_cache_memory 37 → 40 GiB (the engine's own 4.91 GiB a stream x 8 = 39.28, rounded up; the page's 4.59 is under it), `estimated: false`; library/measurements.json gains its engine_memory, 26.0 GiB beside the streams, so a Start is no longer refused. Its /metrics + /health pass `python -m vllm_lb.stats_check`.

## 2026-12-04 (mia-ai.net)

- Compared with the published recipe, https://mia-ai.net/models/Inkling-2-Mini-DGX-Spark-TensorFold (one DGX Spark): the same build (its repository's head 3c1c460c = this image's RECIPE_REF), the same checkpoint and drafter revisions (7a67ae23, 4f9088ea), the same serving defaults (8 x 262,144, fp8 KV, TF_INKLING2_* kernels on, 9 GiB reserve, thinking, vision, DFlash2). Changed: `1x-gb10` kv_cache_memory 35 → 37 GiB, the page's stated active KV (36.7 GiB = 4.59 x 8) rounded up, replacing the repository's provisional formula; its sources cite the page and its published decode/prefill figures.

## 2026-12-04

- A `1x-gb10` target at the MiaAI-Lab recipe's own settings (@ 3c1c460c: 8 streams x 262,144, fp8 KV, DFlash2, vision), estimated until measured on this fleet; the recipe launches its node build `inkling2` (was `launch.fleet: true`). Its DFlash2 drafter has a source: incoai/Inkling-2-Mini-DFlash2 @ 4f9088ea.
- A recipe directory of its own: `library/recipes/inkling-2-mini-tensorfold-nvfp4.yml` moved to `inkling-2-mini-tensorfold-nvfp4/recipe.yml` unchanged, with the standard files (README.md, NOTICE, tests/; a standalone where a one-box target has tested settings), ready to be extracted as its own repository.

## 2026-12-03

- Its own recipe file with per-hardware targets: the `library/recipes.json` row split out, the tuned knobs moved into its targets' settings.
