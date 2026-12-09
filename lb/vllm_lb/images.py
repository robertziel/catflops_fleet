"""THE IMAGE MATRIX — which container image runs an engine's BUILD on an ACCELERATOR for a CPU PLATFORM
(library/images/<engine>.yml, one file per engine).

Until 2026-10-30 every catalog row pinned its own `launch.<mode>.image`: the image a model ran was glued to the one
machine it was first started on, and a second kind of card had no way to say "the same model, its image for MY
kernels". The engine redesign (docs/design/engines.md) makes the image a function of three things the deployment
already states, and nothing else:

  engine × build      the recipe's (a model's engine settings name its engine and which BUILD of it — a build is one
                      image recipe: its base and the patches it carries, e.g. vLLM `fleet`, SGLang `fleet.4`)
  accelerator         the cluster's cards' (hardware/accelerators/<key>.yml, through each card type)
  platform            the cluster's boxes' (the fleet file's `platform`)

`image_for` answers with the ONE entry for that combination, or raises `ImageMissing` naming the combination and the
ones the matrix does have for that build. Never a nearest match: an sm_121a image handed to an sm_120 card fails at
its first kernel, far from here (accelerator.py says why the two are separate keys).

A BUILD states what it is (`source`) and one thing it can do that the engine alone does not say: `kv_evict`, whether
it drops cached KV by LAST USE on request (SGLang's kv-evict-lru patch serves POST /cache/evict from build fleet.5 on;
kv_engines.py asks this, never assumes it of an engine). Required on every build: `false` is said, not defaulted.
And `protocols`: the API families its server answers (protocols.py), `{value, source}` — required, never assumed of an
engine either: TensorFold's Python build has no /v1/messages, its native builds do.

And what it SERVES (capabilities.py, 2026-12-03): the checkpoint `formats`, model `architectures` and `quant_formats` it
is BUILT FOR — the engine-wide lists these replaced said yes to a model on a build never made for it; whether a
combination RAN is measurements.json's, keyed engine × accelerator × TP — and its `links`: how two boxes
running it have been joined (`roce`, `ethernet`; hardware/facts.py LINKS), null with why where it never ran on two.
Each `{value, source}`, required: a build line without one is refused naming it.

The file shape is ONE ENTRY PER LINE, keys in a fixed order (build, accelerator, platform, image, source): the deploy
build scripts read a tag from these lines with grep on a host that has no YAML parser (deploy/images/build.sh),
and tests/test_images.py holds every entry to that shape so the two readers can never disagree.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from vllm_lb import capabilities, protocols, yamlfile
from vllm_lb.capabilities import Capabilities
from vllm_lb.hardware import PLATFORMS, Fact, accelerators, read_fact, read_keys

#: The image matrix this repo ships: one YAML file per engine, named by the catalog's engine word.
IMAGES_DIR = Path(__file__).resolve().parent / "library" / "images"
#: An entry's keys, in the one order a line states them (the deploy scripts' grep relies on it).
ENTRY_KEYS = ("build", "accelerator", "platform", "image", "source")
#: A build's keys.
BUILD_KEYS = ("source", "kv_evict", "protocols", *capabilities.FACTS, "links")
#: Stated by a build whose engine's start keeps memory free beside what it loads (TensorFold: `startup_reserve`, read
#: by `startup_reserve_gib`); an engine whose start keeps none states none.
BUILD_OPTIONAL = ("startup_reserve",)


class ImageMissing(ValueError):
    """No image for an engine build on an accelerator and platform: the refusal names the missing combination."""


@dataclass(frozen=True)
class ImageEntry:
    """One cell of the matrix: the image a build of `engine` runs on `accelerator` for `platform`, and its source."""

    engine: str
    build: str
    accelerator: str
    platform: str
    image: str
    source: str

    def view(self) -> dict:
        return {"engine": self.engine, "build": self.build, "accelerator": self.accelerator,
                "platform": self.platform, "image": self.image, "source": self.source}


@dataclass(frozen=True)
class Build:
    """One build of an engine: what it is, whether it drops cached KV by last use (`kv_evict`), the API families
    its server answers (`protocols`), what checkpoints it serves (`capabilities`) and the links two boxes running it
    have been joined over (`links`) — each a sourced fact."""

    name: str
    source: str
    kv_evict: bool
    protocols: Fact
    capabilities: Capabilities
    links: Fact
    #: What its start keeps FREE beside what it loads (kind "reserve": facts.STOCK_RESERVE or GiB) — None where unstated.
    startup_reserve: Fact | None = None


@dataclass(frozen=True)
class EngineImages:
    """One engine's matrix: its builds (name → Build) and every entry."""

    engine: str
    builds: Mapping[str, Build]
    entries: tuple[ImageEntry, ...]


def _text(where: str, v) -> str:
    if not isinstance(v, str) or not v.strip() or v != v.strip():
        raise ValueError(f"{where} must be a non-empty string without surrounding space, got {v!r}")
    return v


def _engine(engine: str, raw, source: str, accs) -> EngineImages:
    read_keys(f"{source}: the matrix", raw, ("builds", "images"))
    builds_raw = raw["builds"]
    if not isinstance(builds_raw, dict) or not builds_raw:
        raise ValueError(f"{source}: builds must name at least one build of {engine}")
    builds = {}
    for name, b in builds_raw.items():
        where = f"{source}: builds.{name}"
        read_keys(where, b, BUILD_KEYS, BUILD_OPTIONAL)
        if not isinstance(b["kv_evict"], bool):
            raise ValueError(f"{where}.kv_evict must be true or false (does it drop cached KV by last use), "
                             f"got {b['kv_evict']!r}")
        name = _text(f"{source}: a build's name", name)
        spoken = read_fact(f"{where}.protocols", b["protocols"], "words")
        protocols.read(f"{where}.protocols.value", list(spoken.value) if spoken.known else None)
        builds[name] = Build(name, _text(f"{where}.source", b["source"]), b["kv_evict"], spoken,
                             capabilities.read(where, b, f"{engine} build {name}"),
                             read_fact(f"{where}.links", b["links"], "links"),
                             read_fact(f"{where}.startup_reserve", b["startup_reserve"], "reserve")
                             if "startup_reserve" in b else None)
    if not isinstance(raw["images"], list) or not raw["images"]:
        raise ValueError(f"{source}: images must list at least one entry")
    entries, seen = [], set()
    for i, e in enumerate(raw["images"]):
        w = f"{source}: images[{i}]"
        read_keys(w, e, ENTRY_KEYS)
        entry = ImageEntry(engine, *(_text(f"{w}.{k}", e[k]) for k in ENTRY_KEYS))
        if entry.build not in builds:
            raise ValueError(f"{w}: build {entry.build!r} is not one of this file's builds: {', '.join(builds)}")
        if entry.accelerator not in accs:
            raise ValueError(f"{w}: no accelerator {entry.accelerator!r}: the accelerators are "
                             f"{', '.join(sorted(accs))} (vllm_lb/hardware/accelerators/<key>.yml)")
        if entry.platform not in PLATFORMS:
            raise ValueError(f"{w}: platform must be one of {', '.join(PLATFORMS)}, got {entry.platform!r}")
        platforms = accs[entry.accelerator].platforms
        if platforms.known and entry.platform not in platforms.value:
            raise ValueError(f"{w}: {entry.accelerator} never comes in a {entry.platform} host: it lists "
                             f"{', '.join(platforms.value)} ({platforms.source})")
        cell = (entry.build, entry.accelerator, entry.platform)
        if cell in seen:
            raise ValueError(f"{w}: {' × '.join(cell)} is stated twice — one image per combination")
        seen.add(cell)
        entries.append(entry)
    return EngineImages(engine, MappingProxyType(builds), tuple(entries))


def load_images(directory: str | Path, accelerator_library=None) -> Mapping[str, EngineImages]:
    """Every engine's matrix in `directory` (`<engine>.yml`), validated against the accelerator library — or
    ValueError naming the file and the value."""
    files = sorted(Path(directory).glob("*.yml"))
    if not files:
        raise ValueError(f"{directory}: no image matrix (<engine>.yml) there")
    accs = accelerators() if accelerator_library is None else accelerator_library
    return MappingProxyType({f.stem: _engine(f.stem, yamlfile.read(f), f.name, accs) for f in files})


@functools.cache
def images() -> Mapping[str, EngineImages]:
    """The matrix this repo ships (IMAGES_DIR), read once."""
    return load_images(IMAGES_DIR)


def build_of(engine: str, build: str, library: Mapping[str, EngineImages] | None = None) -> Build:
    """`engine`'s build `build` — or ImageMissing naming the builds it has."""
    lib = images() if library is None else library
    m = lib.get(engine)
    if m is None:
        raise ImageMissing(f"no image matrix for engine {engine!r} (vllm_lb/library/images/<engine>.yml); the "
                           f"matrices are {', '.join(sorted(lib))}")
    if build not in m.builds:
        raise ImageMissing(f"{engine} has no build {build!r}: its builds are {', '.join(m.builds)} "
                           f"(vllm_lb/library/images/{engine}.yml)")
    return m.builds[build]


def startup_reserve_gib(engine: str, architectures, card, library: Mapping[str, EngineImages] | None = None
                        ) -> tuple[float, str]:
    """THE MEMORY A START OF `engine` KEEPS FREE beside what it loads, for a model of `architectures` on a card of type
    `card` — `(GiB, why)`: the LARGEST reserve among the engine's builds that serve one of those architectures AND have
    an image for the card's accelerator (a build that cannot run on the card bounds nothing).

    WHY BY THE MODEL'S BUILDS AND NOT THE LAUNCH'S IMAGE: a fleet launch pins its image by id, which names no build
    (an id the matrix never lists), while the builds that can serve the model are known — and the largest of their
    reserves bounds whichever of them runs. WHY THE CARD'S `memory_gb` AS GiB: the stock rule is a tenth of the
    memory's total (MemTotal on a unified box, cudaMemGetInfo's total on a discrete card); a DRAM capacity is binary
    (hardware/profiles.py `gpu_memory`), so the nameplate in GiB is at least the total the engine reads and the tenth an
    upper bound of its reserve. ValueError where no build serves the model, a serving build states no reserve, or the
    card states no memory — never a reserve assumed."""
    from vllm_lb.hardware.facts import STOCK_RESERVE
    lib = images() if library is None else library
    m = lib.get(engine)
    if m is None:
        raise ImageMissing(f"no image matrix for engine {engine!r} (vllm_lb/library/images/<engine>.yml)")
    archs = set(architectures or ())
    # ONLY BUILDS THAT CAN RUN ON THIS CARD: a build with no image for the card's accelerator never starts there, so
    # its reserve bounds nothing (2026-12-09: a GB10-only build's tenth-of-memory rule refused a Radeon server).
    on_card = {e.build for e in m.entries if e.accelerator == card.accelerator.key}
    serving = [b for b in m.builds.values() if b.name in on_card and b.capabilities.architectures.known
               and archs & set(b.capabilities.architectures.value)]
    if not serving:
        raise ValueError(f"no {engine} build serves {', '.join(sorted(archs)) or 'an unknown architecture'} "
                         f"on {card.key}'s accelerator {card.accelerator.key} (vllm_lb/library/images/{engine}.yml), "
                         f"so its startup reserve is unknown")
    found = []
    for b in serving:
        r = b.startup_reserve
        if r is None or not r.known:
            raise ValueError(f"{engine} build {b.name} states no startup_reserve (vllm_lb/library/images/{engine}.yml"
                             f"{': ' + r.source if r is not None else ''}): what its start keeps free is unknown")
        if r.value == STOCK_RESERVE:
            total = card.memory_gb
            if not total.known:
                raise ValueError(f"{engine} build {b.name} keeps a tenth of the memory free and {card.key} states no "
                                 f"memory_gb ({total.source})")
            found.append((max(4.0, total.value / 10), f"{b.name}: max(4 GiB, a tenth of {total.value:g} GiB)"))
        else:
            found.append((float(r.value), f"{b.name}: its image's TENSORFOLD_MEMORY_RESERVE_GIB {r.value:g}"))
    gib, why = max(found)
    return gib, why


def evicts_by_last_use(engine: str, build: str) -> bool:
    """Does `engine`'s build `build` drop cached KV by last use on request (`kv_evict`)?"""
    return build_of(engine, build).kv_evict


def image_for(engine: str, build: str, accelerator: str, platform: str,
              library: Mapping[str, EngineImages] | None = None) -> ImageEntry:
    """The image for `engine`'s `build` on `accelerator` for `platform` — or ImageMissing naming the missing
    combination and what the matrix holds for that build."""
    lib = images() if library is None else library
    build_of(engine, build, lib)
    entries = lib[engine].entries
    for e in entries:
        if (e.build, e.accelerator, e.platform) == (build, accelerator, platform):
            return e
    have = [f"{e.accelerator} × {e.platform}" for e in entries if e.build == build]
    raise ImageMissing(f"no image of {engine} build {build} for {accelerator} × {platform}: it is built for "
                       f"{', '.join(have) or 'nothing'} (vllm_lb/library/images/{engine}.yml) — build it for this "
                       f"accelerator and add the entry")
