# Changelog

## 2026-12-15

- Version `Uncensored`: qwen4-35b-a3b-uncensored-tensorfold-nvfp4, launched at the same settings as the original and run at them on this fleet
  (library/measurements.json). It replaces that model's own recipe directory.
  Its files as published need one step: the original's `config.json` in place of its own, whose `layer_types` the
  engine refuses.

## 2026-12-09

- The recipe directory of qwen4-35b-a3b-tensorfold-nvfp4, scaffolded (`python -m vllm_lb.recipe_dirs new`).
- Target `1x-gb10`: 4 streams at 131,072 (the Strix Halo recipe's window), DFlash2, engine build `qwen4nv12` (the drowzeys v1.2 release binary),
  measured on one GB10.
