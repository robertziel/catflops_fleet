"""WHAT EACH ENGINE IS, as data (library/engines/<engine>.yml) — and the check a model gets against what it serves.

The engine redesign (docs/design/engines.md, operator-approved 2026-10-30) gives an ENGINE two halves:

  behaviour     CODE, one class or table per engine, as before: the command tp-rank builds (`vllm_cmd`,
                `sglang_cmd`, `tensorfold_cmd`), the knobs it refuses (catalog.ENGINE_REFUSES), its flags
                (catalog.VLLM_FLAGS, TENSORFOLD_*), a one-host node's fit (fleet.NodeEngine), its metrics
                (engine_metrics.py);
  data          one YAML file per engine (this module reads them): its name and the figures of its disk tier.

WHAT IT SERVES — the checkpoint FORMATS it loads (hf, ctranslate2, nemo), the model ARCHITECTURES (a Hugging Face
config.json's `architectures`), the QUANT FORMATS it has a method for (`none` = unquantised) — is each BUILD's since
2026-12-03 (capabilities.py; library/images/<engine>.yml `builds.<build>`): an engine-wide list said yes to combinations
no build of it had run. An engine file of an engine WITH an image matrix that still states one is REFUSED, naming the
build line it moved to (the repo's retired-key pattern: a moved key is never silently ignored). A one-host node
engine with no matrix (its image is the fleet file's `launch.image`: faster-whisper, NeMo) has no build to state them
on: its own file states them. The KV dtypes are the images' (kv_cache_dtypes.json) — one place, not restated.

`model_problem` is the check a model gets against a BUILD (or a build-less node engine) before any image is asked for:
"" when it serves it, else the first refusal, naming the build and the missing piece. A model whose architectures were
never read (null) is REFUSED, naming the tool that reads them (`python -m vllm_lb.model_facts <checkpoint>`) — never
waved through: an unknown is not a yes (AGENTS.md: no fallbacks). A format whose capabilities state an EMPTY
architecture list (a CTranslate2 conversion, a .nemo archive name none) is checked by its format alone — the file says
so, with its source.

A new engine is this file's YAML, its matrix's builds and its behaviour class (docs/guides/bring-your-own-hardware.md).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from vllm_lb import capabilities, images, yamlfile
from vllm_lb.capabilities import Capabilities
from vllm_lb.hardware import Fact, read_fact, read_keys

#: The engine capability library this repo ships: one YAML file per engine, named by the catalog's engine word.
ENGINES_DIR = Path(__file__).resolve().parent / "library" / "engines"
#: What the KV DISK TIER of an engine that writes it itself runs at (optional; `Engine.tier_fact` refuses where
#: unstated): its page in tokens, where the launch profile names none, and the RAM a GB of its buffer takes, at most.
_TIER_FACTS = {"tier_page": "count", "tier_ram_factor": "number", "tier_host_reserve_gib": "number"}
#: How a model's architectures are read when they are missing (vllm_lb/model_facts.py).
FACTS_TOOL = "python -m vllm_lb.model_facts <checkpoint folder>"


@dataclass(frozen=True)
class Engine:
    """One engine: its name, its disk tier's figures and — only where it has no image matrix — what it serves
    (`capabilities`; None for an engine whose builds state it, library/images/<engine>.yml)."""

    key: str
    name: str
    capabilities: Capabilities | None
    tier: Mapping[str, Fact]

    def tier_fact(self, key: str):
        """The tier figure `key` (`_TIER_FACTS`) — or ValueError naming the engine that does not state it."""
        found = self.tier.get(key)
        if found is None or found.value is None:
            raise ValueError(f"engine {self.key} states no {key} (vllm_lb/library/engines/{self.key}.yml): "
                             f"its disk tier is not established")
        return found.value

    def view(self) -> dict:
        return {"key": self.key, "name": self.name,
                "capabilities": self.capabilities.view() if self.capabilities is not None else None}


def _engine(key: str, raw, source: str, has_builds: bool) -> Engine:
    read_keys(f"{source}: the engine", raw, ("name", "facts"))
    if not isinstance(raw["name"], str) or not raw["name"].strip():
        raise ValueError(f"{source}: name must be the engine's name")
    if has_builds and isinstance(raw["facts"], dict):
        for k in capabilities.FACTS:
            if k in raw["facts"]:
                raise ValueError(f"{source}: facts.{k} moved — what {key} serves is stated per build, in "
                                 f"vllm_lb/library/images/{key}.yml builds.<build>.{k} (2026-12-03); remove it here")
    required = () if has_builds else tuple(capabilities.FACTS)
    facts = read_keys(f"{source}: facts", raw["facts"], required, tuple(_TIER_FACTS))
    name = raw["name"].strip()
    return Engine(key=key, name=name,
                  capabilities=None if has_builds else capabilities.read(f"{source}: facts", facts, f"{key} ({name})"),
                  tier=MappingProxyType({k: read_fact(f"{source}: facts.{k}", facts[k], kind)
                                         for k, kind in _TIER_FACTS.items() if k in facts}))


def load_engines(directory: str | Path, images_dir: str | Path = images.IMAGES_DIR) -> Mapping[str, Engine]:
    """Every engine in `directory` (`<engine>.yml`), validated — or ValueError naming the file and the value. An
    engine with a matrix in `images_dir` (`<engine>.yml` there) states what it serves per build, not here."""
    files = sorted(Path(directory).glob("*.yml"))
    if not files:
        raise ValueError(f"{directory}: no engine (<engine>.yml) there")
    matrices = {f.stem for f in Path(images_dir).glob("*.yml")}
    return MappingProxyType({f.stem: _engine(f.stem, yamlfile.read(f), f.name, f.stem in matrices) for f in files})


@functools.cache
def engines() -> Mapping[str, Engine]:
    """The library this repo ships (ENGINES_DIR), read once."""
    return load_engines(ENGINES_DIR)


def engine(key: str, library: Mapping[str, Engine] | None = None) -> Engine:
    """The engine `key` names — or ValueError naming every one there is."""
    lib = engines() if library is None else library
    found = lib.get(key) if isinstance(key, str) else None
    if found is None:
        raise ValueError(f"no engine {key!r}: the engines are {', '.join(sorted(lib))} "
                         f"(vllm_lb/library/engines/<engine>.yml)")
    return found


def _lists(c: Capabilities, attr: str, value: str, what: str) -> str:
    f: Fact = getattr(c, attr)
    if not f.known:
        return f"{c.who} states no {what} ({f.source}), so {value!r} cannot be checked against it"
    if value not in f.value:
        return f"{c.who} serves no {what} {value!r}: it lists {', '.join(f.value) or 'none'} ({f.source})"
    return ""


def model_problem(subject, *, fmt: str | None, architectures, quant_format: str | None) -> str:
    """"" when `subject` — a BUILD (images.Build) or a build-less node Engine — serves a checkpoint of format `fmt`,
    these `architectures` (None = never read) and this `quant_format`; otherwise the first refusal, naming the build
    and the missing piece. An Engine with builds is refused: what it serves is its builds' to say."""
    e = subject.capabilities
    if e is None:
        return (f"{subject.key} states what it serves per build (vllm_lb/library/images/{subject.key}.yml "
                f"builds.<build>): check the model against the build it launches")
    if fmt is None:
        return f"the checkpoint's format was never read: run `{FACTS_TOOL}` on a box that holds it"
    why = _lists(e, "formats", fmt, "checkpoint format")
    if why:
        return why
    if not e.architectures.known:
        return f"{e.who} states no architectures ({e.architectures.source})"
    if e.architectures.value:
        if architectures is None:
            return (f"the model's architectures were never read from its config.json: run `{FACTS_TOOL}` on a box "
                    f"that holds it")
        if not set(architectures) & set(e.architectures.value):
            return (f"{e.who} serves none of the architectures {', '.join(architectures) or 'none'}: it "
                    f"lists {', '.join(e.architectures.value)} ({e.architectures.source})")
    return _lists(e, "quant_formats", quant_format, "quant format") if quant_format is not None else (
        "the model's quant format was never read: run `" + FACTS_TOOL + "` on a box that holds it")
