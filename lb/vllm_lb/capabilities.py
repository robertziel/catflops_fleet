"""WHAT A SERVER SOFTWARE SERVES — the checkpoint formats, model architectures and quant formats one BUILD of an engine
loads (library/images/<engine>.yml `builds.<build>`), or a node engine that has no build loads (library/engines/<engine>.yml).

Until 2026-12-03 these three facts were the ENGINE's (library/engines/<engine>.yml): one list for every build of it. But a
build is its own source tree: TensorFold's native build is the Flash-Next engine made for the NVFP4 (modelopt)
checkpoint, its Python 0.6.6 build is made for the MLX one, and its Inkling 2 build is another model's tree altogether
(worklog/tensorfold-spike.md; deploy/images/tensorfold). An engine-wide list said yes to a model on a build that was
never made for it: an MLX checkpoint on the native build, a modelopt one on the Python build. So each BUILD states what
it serves, each fact `{value, source}`, and the resolver checks a model against the build it would launch
(engine_library.model_problem, resolve.py check 2).

What a build serves means what it is BUILT FOR (lead ruling, 2026-12-03): the formats, architectures and quant formats
its source tree and patches are made to load, each sourced — a build prepared for a model and not started yet states
that model, its source saying it has not run (tensorfold inkling2, sglang fleet.5, vllm deepseek-v4-b12x). Whether a
combination has RUN lives in one place: measurements.json, keyed engine × accelerator × TP — a Start of an unmeasured
target is refused by default (resolve.py `sizing`), never assumed measured because its build says it serves the model.

WHERE A BUILD STATES ITS WINDOW (`window_in_models`, served_window.py) is the fourth fact, per build for the same
reason: TensorFold's native server lists ids and no max_model_len, while its other builds are other servers whose
listings have not been read — so a head's window is read off the build its launch named, never an engine-wide guess.

An engine with no image matrix — a one-host node engine whose image is the fleet file's `launch.image` (faster-whisper,
NeMo) — has no build to state them on: its own engine file states them, read by this same reader. One home per engine.

This module is the shared shape both readers use (images.py, engine_library.py), beneath both, so neither imports the
other's loader to read it (as hardware/facts.py is for the hardware libraries).
"""
from __future__ import annotations

from dataclasses import dataclass

from vllm_lb.hardware import Fact, read_fact

#: The capability facts, each with the kind of value it holds (hardware/facts.py `fact`).
FACTS = {"formats": "words", "architectures": "names", "quant_formats": "words", "window_in_models": "bool"}


@dataclass(frozen=True)
class Capabilities:
    """What one build (or one build-less node engine) serves, each fact with its source. `who` is how a refusal
    names it ("tensorfold build native", "faster-whisper (faster-whisper)")."""

    who: str
    formats: Fact
    architectures: Fact
    quant_formats: Fact
    #: WHERE ITS SERVER STATES THE WINDOW it serves (served_window.py): true = its /v1/models carries max_model_len;
    #: false = it does not, and the window is the one it was LAUNCHED with; null = not established.
    window_in_models: Fact

    def view(self) -> dict:
        return {k: getattr(self, k).view() for k in FACTS}


def read(where: str, raw: dict, who: str) -> Capabilities:
    """The capability facts of `raw` (a mapping already holding them) — or ValueError naming `where`."""
    return Capabilities(who, **{k: read_fact(f"{where}.{k}", raw[k], kind) for k, kind in FACTS.items()})
