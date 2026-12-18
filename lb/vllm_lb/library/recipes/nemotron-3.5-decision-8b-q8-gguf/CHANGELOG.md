# Changelog

## 2026-12-17

- First recipe of a decision model on llama.cpp: Nemotron 3.5 Decision 8B (Q8_0 GGUF) on one Radeon 8060S, answering
  `POST /v1/systemone` (a probability per option, no text). The one GGUF file is fetched alone from its community conversion.
  Q8_0 over BF16: a short decision takes 485 ms on Vulkan against BF16's 2,568 ms. Window 16,384 and ONE seat: llama.cpp fills
  each batch from slot 0 upwards, so with 4 slots the later ones waited (p95 438 to 498 s), and one seat gave the same
  0.063 decisions/s with the slowest at 78 s. Engine memory 16.4 GiB, measured 2026-12-18.
