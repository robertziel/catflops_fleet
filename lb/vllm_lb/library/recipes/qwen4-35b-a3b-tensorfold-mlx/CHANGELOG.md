# Changelog

## 2026-12-15

- Version `Uncensored`: qwen4-35b-a3b-uncensored-tensorfold-mlx, launched at the same settings as the original and run at them on this fleet
  (library/measurements.json). It replaces that model's own recipe directory.
  Its files as published need one step: copy the 5 files of `tokenizer-compat/` to the checkpoint folder's root.

## 2026-12-08

- The recipe directory of qwen4-35b-a3b-tensorfold-mlx, scaffolded (`python -m vllm_lb.recipe_dirs new`).
