# Changelog

## 2026-12-09

- The recipe directory of qwen4-35b-a3b-tensorfold-nvfp4, scaffolded (`python -m vllm_lb.recipe_dirs new`).
- Target `1x-gb10`: 4 streams at 131,072 (the Strix Halo recipe's window), DFlash2, engine build `qwen4nv12` (the drowzeys v1.2 release binary),
  measured on one GB10.
