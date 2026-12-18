"""THE INFERENCE-STATS CHECK — does a running server give the panel the figures every server of its kind must give?

The standard (docs/design/recipes.md "Inference stats"): an inference server's stats reach the gateway by ONE path, the
gateway PULLING the server's own `GET /metrics` (Prometheus text, in its engine's vocabulary) every probe, and `GET
/health` where an engine's figures need both (engine_metrics.HEALTH_READERS). Nothing is pushed, nothing is guessed: a
family a build does not write is null on the panel, with why. This module is that rule applied to ONE scrape, so a
recipe's smoke test (recipe_template/smoke.sh) finds a server that cannot feed the panel — before an operator reads its
blank or frozen tiles as fake numbers (operator 2026-12-04).

    python -m vllm_lb.stats_check --metrics <file> [--health <file>] [--task chat|transcription|decision]

Reads the files (`-` = stdin), parses with the gateway's own parser (engine_metrics.parse_metrics, with_health), prints
each REQUIRED figure as `key: value` or `key: null — why`, and exits 1 when any is null or the scrape speaks no engine
vocabulary. Stdlib only: it runs in the gateway's image, as tests/check.sh does.
"""
from __future__ import annotations

import argparse
import sys

from vllm_lb import engine_metrics

#: THE FIGURES EVERY SERVER OF A KIND MUST GIVE — canonical keys (engine_metrics.SCRAPE_KEYS), by what its scrape is:
#: a chat engine (engine_metrics.CHAT_ENGINES) feeds the queue (running, waiting), the prompt and generated rates
#: (counters that move WHILE the work happens) and the KV fill; a transcription engine its queue, answers and audio; a
#: decision engine (it generates no text and keeps no KV worth showing) its queue and the prompt tokens it
#: read — the figures vLLM and llama.cpp both write.
REQUIRED = {
    "chat": ("running", "waiting", "prompt_tokens_total", "gen_tokens_total", "kv_cache_usage"),
    "transcription": ("running", "waiting", "requests_finished_total", "audio_seconds_total"),
    "decision": ("running", "waiting", "prompt_tokens_total"),
}

#: The engine's own words for a key it never writes, where the vocabulary states them.
_UNAVAILABLE = {
    engine_metrics.ENGINE_SGLANG: engine_metrics.SGLANG_UNAVAILABLE,
    engine_metrics.ENGINE_TENSORFOLD: engine_metrics.TENSORFOLD_UNAVAILABLE,
    engine_metrics.ENGINE_TRANSCRIPTION: engine_metrics.TRANSCRIPTION_UNAVAILABLE,
    engine_metrics.ENGINE_LLAMACPP: engine_metrics.LLAMACPP_UNAVAILABLE,
}


def _why(engine: str, key: str) -> str:
    stated = _UNAVAILABLE.get(engine, {}).get(key)
    return stated if stated else f"this build of {engine} writes no family the gateway reads as {key}"


def check(text: str, health: bytes | None, out, task: str | None = None) -> int:
    """Print the verdict on one scrape to `out`; 0 when every required figure has a value, else 1 — and 2 for a `task`
    the scrape's engine does not serve. The KIND of server is its `task` (the server's, never the scrape's: vLLM serves
    a chat model and a decision one under one vocabulary); without it, the engine's first (`engine_metrics.ENGINE_TASKS`)."""
    engine = engine_metrics.engine_of(text)
    if engine is None:
        print("stats: the scrape speaks no engine vocabulary the gateway reads "
              f"({', '.join(p for p, _, _ in engine_metrics.VOCABULARIES)}) — nothing would reach the panel", file=out)
        return 1
    served = engine_metrics.ENGINE_TASKS[engine]
    if task is not None and task not in served:
        print(f"stats: engine {engine} answers {' or '.join(served)}, not {task}: the check of a {task} server needs "
              f"the scrape of an engine that serves one", file=out)
        return 2
    scrape = engine_metrics.with_health(engine_metrics.parse_metrics(text), health)
    kind = task or served[0]
    print(f"engine: {engine} ({kind})", file=out)
    missing = 0
    for key in REQUIRED[kind]:
        value = scrape.get(key)
        if value is None:
            missing += 1
            print(f"{key}: null — {_why(engine, key)}", file=out)
        else:
            print(f"{key}: {value}", file=out)
    print(f"stats: {'OK' if not missing else f'{missing} required figure(s) null'}", file=out)
    return 1 if missing else 0


def _read(path: str | None) -> bytes | None:
    if path is None:
        return None
    if path == "-":
        return sys.stdin.buffer.read()
    with open(path, "rb") as fh:
        return fh.read()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vllm_lb.stats_check", description=__doc__.split("\n\n")[0])
    ap.add_argument("--metrics", required=True, help="the server's GET /metrics body (a file, or - for stdin)")
    ap.add_argument("--health", help="its GET /health body, for an engine whose figures need it (a file, or -)")
    ap.add_argument("--task", choices=sorted(REQUIRED), help="what the server answers; without it, its engine's first task")
    args = ap.parse_args(argv)
    text = (_read(args.metrics) or b"").decode("utf-8", "replace")
    return check(text, _read(args.health), sys.stdout, args.task)


if __name__ == "__main__":
    sys.exit(main())
