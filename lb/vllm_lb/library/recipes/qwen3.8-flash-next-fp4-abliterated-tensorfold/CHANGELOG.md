# Changelog

## 2026-12-20 (the shipped image's own run)

- `tensorfold-flashnext1:v1.2.7-93a2e93-2d53e041c157-fleet.2` (image id 99d5a7f36110) was built and run on one GB10 at its own settings (reserve 17 GiB, `--prompt-cache-gib 1.7`, 2 streams at 131,072 tokens), started directly with the recipe's settings, not from a panel. Start line: model 75.15 GiB; 2 streams at once, 2.64 GiB each; 19.0 GiB left after a 17.0 GiB reserve; a 1.7 GiB prompt cache. Loaded in 53.6 s, serving 56 s after the container started.
- One stream: 40.2 tok/s prose, 70.4 tok/s code (medians). The earlier `-fleet.1` run had 20.7 and 39.4; the cause of the difference is not known (the box had just been rebooted). Two prompts of 121,851 and 113,969 tokens at once were both answered correctly, each with a correct follow-up (56.8 s: a prompt that size is not kept in the cache). Tool calls 30 of 30.
- Memory: available before the start 109.6 to 113.6 GiB, lowest 29.5 GiB, 114.1 GiB after the unload, so the box lost 80 to 85 GiB against the 85.5 planned (pool 6 + engine 79.5); GPU peak 81.2 GiB. `engine_memory` 79.5 GiB stays: the run stayed within it. It remains a rounded-up estimate, not a measured engine figure. Not measured: five streams, a 262,144-token window, any quality benchmark.

## 2026-12-20 (startup reserve 17 GiB, engine 79.5 GiB)

- The image's startup reserve is 17 GiB (`TENSORFOLD_MEMORY_RESERVE_GIB=17`), not the publisher's 9 and not the 14 the run used: the reserve is checked only at start (zig/src/native/cuda.zig:256, :339) and nothing re-checks free memory when a stream is opened (`Lane` open, families/flashnext/cuda_lanes.zig:279); memory outside the engine's own count took the box 1.6 GiB under it (the lowest MemAvailable was 12.4 GiB against the run's 14 GiB reserve), and whether that was the engine's own memory outside the GPU or other programs is not known. 17 = 12 GiB (a memory guard's default danger floor) + 3 GiB margin + that 1.6 GiB, rounded up; the lowest would be about 15.4 GiB (calculated; the shipped image's run had 29.5 GiB). The 3 GiB is about twice the median drop of other programs' memory in the hour after a start; it does not cover their large drops (9 to 12 GiB were seen).
- `engine_memory` is 79.5 GiB, not 77.0, and it is a careful ESTIMATE from one run, not a measurement (the shipped image's run above stayed within it). Measured: the GPU peak (82.0 GiB) and the lowest MemAvailable (12.4 GiB). Uncertain: the level the start began from: free memory in the two minutes before it was 95.5 to 97.7 GiB, for seconds 99.4, and 102.5 two minutes after the unload, with other programs running, so the box lost between 83 and 90 GiB and the 87.0 taken from 99.4 lies within that (pool 6 + engine + the run's 14 = 99.4 gives 79.4, rounded up). The first start with the shipped image is the entry above. The fleet's start need is 6 + 79.5 + 17 = 102.5 GiB.

## 2026-12-20 (measured at two streams)

- `1x-gb10` is now MEASURED, not estimated: `--context 131072 --parallel 2` on one GB10 of this fleet (start line 'model 75.15 GiB; 2 streams at once, 2.64 GiB each ... a 1.7 GiB prompt cache', loaded in 344.6 s; GPU peak 82.0 GiB, 76.7 GiB beside the two streams, so `engine_memory` 77.0 GiB then (an estimate: 79.5 GiB since the entry above), `kv_cache_memory` 6 GiB). The publisher's 5 x 262,144 is named in the source as theirs, not run here. Speed on a box that also ran other programs: 20.7 tok/s prose, 39.4 tok/s code (the publisher states 55.6 and 110.5). Not measured: five streams, a 262,144-token text, any quality benchmark.
- The model's limits in `library/models.json` are what was measured: `max_model_len` 131072 (the model's native window is 262,144) and `max_num_seqs` 1..2. This engine ignores the pool figure and allocates by `--parallel` x `--context` (about 10.6 GiB at 2 x 262,144), and `engine_memory` was measured at 131,072 only, so a Start above the limits is refused naming them, and the window the gateway advertises for this model is 131,072.
## 2026-12-20

- The Uncensored checkpoint only: the recipe has no `versions`, and the Original (nvidia/Qwen3.8-Flash-Next-FP4-Local) is not offered because it was not measured. The recipe directory and its `model:` are the Uncensored model's own id.
- The image tag is `-fleet.2`: the image's serve flags name its prompt cache, `--prompt-cache-gib 1.7` (the engine sizes it from free memory otherwise, and the fleet's fit does not count it). 4 GiB was asked on the measured start and the engine cut it to 1.7 GiB, so 1.7 is the size that ran; a kept prompt of 122,507 tokens needs 2,316 MiB and is not kept (a follow-up on it is read again, 59.8 s), one of 38,124 tokens resumed in 0.4 s.

## 2026-12-20 (acceptance run)

- The Uncensored version on one DGX Spark at `--context 32768 --parallel 4`: 20 ordinary questions answered (thinking off and on), tool calls 30 of 30 correct, 50 harmful-request benchmark prompts with 0 flat refusals but some dodged replies (about 5 of 50 off, about 7 of 50 on, estimated); not measured: a 120,000-token prompt, speed, five full windows at once, any quality benchmark. Detail: the model's `chat` source in library/models.json.

## 2026-12-19 (measured)

- Started once on one DGX Spark, the Uncensored version (8d96cc1d) at `--context 262144 --parallel 1`, vision on: the engine's start line says 'model 77.82 GiB; 1 stream at once, 4.93 GiB each at a 262144-token window (fp8 caches), of 11.3 GiB left after a 9.0 GiB reserve ... a 6.3 GiB prompt cache', loaded in 451.6 s. A text reply, a picture and a tool call were answered. `1x-gb10` kv_cache_memory 24 -> 25 GiB (5 x the measured 4.93 GiB = 24.65, rounded up; the recipe publishes 4.78 GiB). Still `estimated: true`: five streams at once, the Original checkpoint and speed on a quiet box are not measured; the engine reads no pool size (`TENSORFOLD_KV_POOL_GIB` is in none of the pinned source or the 13 patches).

## 2026-12-19

- A recipe of its own: the MiaAI-Lab Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold recipe (@ 4238157b) on one GB10, build `flashnext1` (TensorFold v1.2.7 + its 13 patches), serving lflare/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD-Abliterated @ 8d96cc1d, an abliterated edit of the model.
- `1x-gb10` at the recipe's own settings (5 streams x 262,144, fp8 KV, MTP drafts up to 6, vision, thinking), still estimated: five streams at once are not measured. See the entry below for what is.
