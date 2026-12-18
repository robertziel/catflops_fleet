# Decision speed: Nemotron 3.5 Decision 8B against Qwen4-35B-A3B

Measured 2026-12-17/18. Median of 3 repetitions unless a row says otherwise; raw results in `raw/`.

## Result

**Same box (one GB10), thinking off.** Milliseconds per decision, the whole round trip; decisions per second over the run.

| Evidence | At once | Nemotron NVFP4 (A) median / p95 | Qwen4 NVFP4 (B) median / p95 | Nemotron / s | Qwen4 / s |
|---|---|---|---|---|---|
| short, about 400 tokens | 1 | 57 / 72 | 221 / 253 | 17.4 | 4.5 |
| short | 4 | 166 / 206 | 760 / 834 | 23.8 | 5.3 |
| long, about 11,500 tokens | 1 | 2,168 / 3,600 | 2,815 / 3,786 | 0.41 | 0.33 |
| long | 4 | 10,375 / 11,939 | 11,931 / 12,932 | 0.38 | 0.34 |

**Right answers**, 2,000 labelled questions with short evidence, one run, 4 at once:

| | Nemotron NVFP4 (A) | Qwen4 NVFP4 (B), thinking off | Nemotron Q8_0 (D) |
|---|---|---|---|
| all | 1,361 (68.1 %) | 1,315 (65.8 %) | 1,361 (68.1 %) |
| yes/no (600) | 487 | 481 | |
| choice (600) | 408 | 398 | |
| score 0-3 (800) | 466 | 436 | |

- A against B, paired on the same questions: 389 right only for A, 343 only for B, exact McNemar p = 0.10. This set
  does not show that one is more accurate.
- Nemotron's two files agree: NVFP4 and Q8_0 pick the same option on 1,857 of 2,000. On the first 500, BF16 gets 316,
  Q8_0 313 and NVFP4 304 right; BF16 and Q8_0 agree on 495.
- Long evidence, 30 questions, right answers over the repetitions: Nemotron (A and D) 19 or 20, Qwen4 on the GB10 (B)
  15 to 20, Qwen4 on the Radeon box (C) 16 to 21.

**Qwen4 with thinking on**, 30 short questions:

| Box | At once | Median | p95 | Right | No answer (3 runs) |
|---|---|---|---|---|---|
| GB10 (B) | 1 | 2,812 | 28,770 | 18 | 1 |
| GB10 (B) | 4 | 5,995 | 29,615 | 17 | 3 |
| Radeon 8060S (C) | 1 | 6,658 | 62,589 | 17 | 6 |
| Radeon 8060S (C) | 4 | 15,941 | 87,416 | 17 | 6 |

**The Radeon 8060S box**, in its normal shared use (load average 12 to 51 on 32 threads), so not comparable with the
GB10 rows:

| Evidence | At once | Qwen4 MLX 4-bit (C) median / p95 | Nemotron Q8_0, llama.cpp (D) median / p95 | Qwen4 / s | Nemotron / s |
|---|---|---|---|---|---|
| short | 1 | 505 / 898 | 419 / 582 | 1.88 | 2.39 |
| short | 4 | 1,799 / 4,914 | 1,537 / 1,944 | 1.85 | 2.58 |
| long | 1 | 10,805 / 24,135 | 14,496 / 23,316 | 0.081 | 0.061 |
| long | 4 | 22,180 / 139,127 | see below | 0.084 | 0.066 |

**llama.cpp with several slots and long questions.** Its server fills each batch from slot 0 upwards in a fixed order
and a decision's question must fit whole into one batch. With 4 slots and 4 long questions at once, slots 2 and 3
waited until the others ran dry: p95 438 to 498 s over 7 runs, also with `--no-cache-prompt` (3 runs) and with a
65,536-token batch (1 run). With one slot the gateway queues in front of it: 4 at once, the slowest 78 s, 0.063
decisions/s (12 questions, 1 run). The recipe runs one slot.

## Caching and conditions

- Nemotron on vLLM keeps no KV cache ("the model has no KV cache"), so there is no prefix caching.
- Qwen4: prompt cache off on the GB10 (`--prompt-cache-gib 0`); 4 GiB on the Radeon box, where every prompt opens
  with its run's name, so no run reuses another's.
- llama.cpp: its slots keep the last prompt; the runs above with `--no-cache-prompt` show the same times.
- GB10: nothing else ran on the box during A and B; GPU clock 2,151 MHz or more under load; available memory never
  below 77 GiB. Box logs every 5 s in `raw/logs/`.
- Radeon box: two first takes that overlapped a test run on the same box are in `raw/set-aside/`, replaced by repeats.

## What is asked

- Source: [LocalLLaMA/typed-decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) (Apache-2.0,
  synthetic), its test split: 400 records with five labelled questions each (a choice, a yes/no or a score).
  `make_cases.py` builds the same cases every time and checks the file's sha256.
- Short evidence: the record itself. Long evidence: the same record among others, about 11,000 tokens, with the
  question naming the record it is about.
- One question a request, for both models. `decide.py` asks them and times each request's whole round trip.
- Qwen4 is told to reply with one option code. A reply that is not one of the codes counts as wrong (`no_answer`).
- Every run's prompts open with the run's own name, so no run is answered from an earlier run's prompt cache.

## The files in `raw/`

`<system>.<evidence>.p<requests at once>.r<repetition>.jsonl`. The first line is the run's summary, every other line one
decision. `load_before` and `load_after` are the engine box's 1-minute load average (32 threads on the AMD box).

| System | Model | Box |
|---|---|---|
| `A` | Nemotron 3.5 Decision 8B NVFP4, vLLM 0.35 (`/v1/systemone`), 4 seats | one GB10 box |
| `B.think-off`, `B.think-on` | Qwen4-35B-A3B NVFP4, TensorFold with DFlash2 drafts, 4 streams | the same GB10 box |
| `C.think-off`, `C.think-on` | Qwen4-35B-A3B, MLX 4-bit, TensorFold | one Radeon 8060S box, in its normal shared use |
| `D`, `D-nocache`, `D-batch64k`, `D-1slot` | Nemotron Q8_0 GGUF, llama.cpp b13409 Vulkan, window 16,384, 4 slots (1 in `D-1slot`) | the same Radeon box |
| `D-bf16` | Nemotron BF16 GGUF, llama.cpp b13409 ROCm, first 500 accuracy questions | the same Radeon box |
