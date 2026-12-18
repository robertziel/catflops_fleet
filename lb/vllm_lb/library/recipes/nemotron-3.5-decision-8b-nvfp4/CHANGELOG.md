# Changelog

## 2026-12-17

- First recipe of a decision model: Nemotron 3.5 Decision 8B (NVFP4) on one GB10 through vLLM, answering `POST /v1/systemone`
  (a probability per option, no text). Window 32,768 and prefill chunk 32,768 are the model card's launch flags; the memory
  fraction is unstated until it is measured on a box, so a Start is refused until then.
- Measured on one GB10: the whole engine holds 20.4 GiB at 4 seats (the model has no KV cache); `gpu_memory_utilization` 0.3 only drives vLLM's start check. The settings are stated, and a Start is offered. No 32,768-token prompt was sent in the measurement.
