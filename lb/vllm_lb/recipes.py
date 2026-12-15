"""THE RECIPES — how each library model is launched, and on which hardware shapes, with the settings stated for each
(library/recipes/<model-id>/recipe.yml, each in a recipe directory of its own; docs/design/recipes.md is the standard).

WHY A FILE PER MODEL WITH TARGETS. Until 2026-12-03 a model's launch lived in three places: library/recipes.json (the
engine, build, parsers, flags — and the KV dtype, the pool pin and the PLE placement), library/measurements.json
(`launch.cluster.tuned`: the seats, the context, the budget, the depth) and the fleet file (the prefill budget every row
that stated none ran at). None of them said WHICH HARDWARE the settings were for: the one tuned block of a row measured
on the GB10 pair was what a Start of it on a one-card RTX 5090 got too. A recipe answers both questions in one file:

  launch    how it is launched, independent of the hardware — the recipes.json row, verbatim, MINUS every knob a Start
            takes (those are a target's) and minus `engine_args.roce` (how two boxes are joined is the fleet's: the box
            group's `link`, which tp-rank reads as CLUSTER_LINK — a recipe stating it is refused).
  targets   `<boxes>x-<type>`: one hardware SHAPE (a hardware type from vllm_lb/hardware/types, how many boxes, cards a
            box, the links it may run over) and the settings stated for it — EVERY knob of a Start (`CLUSTER_KNOBS`), a
            null only where the engine refuses the knob (catalog.ENGINE_REFUSES: it is not sent) or a PLE placement for
            a model with no PLE table — each non-null knob with its `source`. `settings: null` says nothing was tested
            on that shape, and the target is offered unlit, "no tested settings for 1 box".

ONE HOME PER VALUE (lead ruling R2, 2026-12-03). A target's settings are the ONE home of a model's tuned launch knobs:
measurements.json keeps its covers, footprints and overheads (what `estimated: false` cites) and no `tuned`; the recipe's
`launch` states no KV dtype, pin, PLE placement or tuned block. Each old key is refused naming where it lives now, so an
edit written to the old place is never silently ignored. Blueprints are untouched: they are deployment CHOICES for the
setup wizard (2026-10-30), and the hibrid48 blueprint's 12 × 131,072 and this library's 2x-gb10 target's 6 × 262,144
are two different things with two homes.

ONE RESOLVER. `target_for` is the one place a deployment's cluster target (accelerator × TP) is matched to a recipe
target; `catalog.document` merges that target's settings into the cluster LaunchProfile it assembles (`profile_settings`),
so `DesiredStore.defaults_for`, `TunedSetup`, the launch and the estimate all read the target through the catalog —
re-pointed, not reimplemented. A deployment whose cluster target matches none of a recipe's targets gets the profile
UNLIT with that reason: no settings are borrowed from another shape (that would be a fallback).

THE LIBRARY CHECK (`check_library`: every test run, lb/tests/test_recipes.py, and at boot through catalog.document) —
each refusal names the file and what is wrong:
  1. its directory is named by its `model`, and models.json has it;
  2. the build's capabilities serve the model's format, architectures and quant format (engine_library.model_problem);
  3. a target's key is `{boxes}x-{type}`, boxes 1 or 2 (tp-rank is two-rank), one box ⇔ no link, the link one both the
     type and the build have run over;
  4. the image matrix has the engine × build × the type's accelerator and platform;
  6. the weights fit the target's boxes × cards (the type's nameplate memory), else the GiB are named;
  7. the launch meets the engine's own rules (catalog._profile on the assembled profile: TENSORFOLD_REQUIRED_ARGS,
     ENGINE_REFUSES, the tuned caps);
  8. the settings state every knob of the target's Start (CLUSTER_KNOBS for two boxes, NODE_KNOBS for one — a local
     node's, held to its node engine's own reading: fleet.NodeEngine.reads / requires), a null only where the engine
     refuses it, `estimated: false`
     only with a measurement covering the shape, seats and context within the model's own limits, the variant one the
     model has a source for.
VERSIONS (operator, 2026-12-15: "since only model changed, can't we have one recipe that allows load multiple model
versions"). Weights that differ only in what was trained into them (the original, an uncensored edit of it) launch
alike, so they are ONE recipe: `version` labels the recipe's own model and `versions.<model-id>` each other one, with
its server-name stem. Every launch key and setting is the recipe's, stated once. A version keeps its own models.json row
— its served name, source, licence — and its own measurement, because those ARE different: a request for the original
never reaches another version. `load` gives each version a Recipe of its own under its model id (`Recipe.base` names the
directory it is from), so a fleet entry, a Start and the catalog read a version as they read any recipe. A version is
held to the same library check, so `estimated` must be true of every version: one not measured yet is measured first.

Check 5 — whether a target can be PLACED — is runtime state, never a refusal: `unlit` says "not available to install yet"
and why (the image pin incomplete, a checkpoint role with no source). A one-box target is placed like a two-box one:
its recipe server runs as a local node of the recipe's node build (`launch.node.build`) on that box.

The fleet file's `checkpoints.<id>` paths are untouched here: refusing them for a role that has a source (one place for
a checkpoint's location) needs the standard store layout and the fetch, which land with provisioning (S14), not with the
recipes.

Stdlib only at import: the deploy suite (python:3.12-slim, no PyYAML) imports SCHEMA to hold docs/design/recipes.md to
it, so the YAML reader and the catalog are imported where a file is read.
"""
from __future__ import annotations

import functools
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from vllm_lb.causes import Why, joined

#: WHERE THE RECIPES ARE: the env var naming the recipes root — a directory of recipe directories, one a model,
#: each `<model-id>/recipe.yml` with its standard files (docs/design/recipes.md "A recipe directory"). Required, no
#: default: the shipped library (lb/vllm_lb/library/recipes) is one root, a recipes repository mounted into the LB is
#: another, and which one a deployment runs is its wiring (lb/.env), never assumed here.
ROOT_ENV = "LB_RECIPES_ROOT"
#: The one file of a recipe directory the gateway launches from; the rest is the standard (vllm_lb/recipe_dirs.py).
RECIPE_FILE = "recipe.yml"
#: The image pins (deploy/images/<engine>/<build>.<accelerator>.env) and the one script that judges them
#: (`build.sh … pin`: complete | incomplete: why). A checkout has them; an LB image built from lb/ alone does not, and
#: then every target is unlit naming that — never assumed complete.
PINS_DIR = Path(__file__).resolve().parents[2] / "deploy" / "images"

#: THE SCHEMA: every key of a recipe and of a target, all required — a null is stated, never defaulted.
RECIPE_KEYS = ("model", "name", "version", "versions", "node_engine", "node_draft_checkpoint", "launch", "overrides", "targets")
#: A VERSION of a recipe (`versions.<model-id>`): other weights of the same model, launched exactly as the recipe states.
VERSION_KEYS = ("label", "name")
TARGET_KEYS = ("type", "boxes", "cards_per_box", "link", "variant", "settings", "source", "estimated")
SCHEMA: Mapping[str, tuple[str, ...]] = MappingProxyType({"recipe": RECIPE_KEYS, "target": TARGET_KEYS})

#: THE KNOBS OF A CLUSTER START, in the order the switch takes them (`cluster.DesiredStore.set`): seats and context
#: (always numbers in the switch), then every engine knob the POST /lb/servers/<name> body names. Every one is stated
#: in a target's settings, and in a cluster blueprint's knobs (vllm_lb/blueprints.py reads this tuple).
CLUSTER_KNOBS = ("max_num_seqs", "max_model_len", "max_num_batched_tokens", "num_speculative_tokens", "kv_cache_dtype",
                 "kv_cache_memory", "ple_replicate", "kv_offload_gib", "long_prefill_token_threshold")
#: THE KNOBS OF A ONE-BOX START — a local node's: the launch keys its intent moves (fleet.MOVABLE, but the model: a
#: recipe server serves its recipe's) and the parsers (fleet.OPTIONAL_FIXED), each stated in a one-box target's
#: settings, a null where the node engine reads none of it (fleet.NodeEngine.reads) or leaves it to its own default.
NODE_KNOBS = ("max_model_len", "max_num_seqs", "gpu_memory_utilization", "max_num_batched_tokens", "kv_cache_memory",
              "kv_offload_ram_gib", "kv_cache_dtype", "max_queue", "compute_type", "reasoning_parser",
              "tool_call_parser")
#: The launch block a one-box target's node runs (`launch.node`): its build of the recipe's `node_engine`, and nothing
#: else — the figures are the target's. Read out of `launch` into `Recipe.node_build`: it is no ServingMode of the
#: catalog's profiles.
NODE_LAUNCH, NODE_LAUNCH_KEYS = "node", ("build",)
#: A MODEL THE FLEET LAUNCHES (`launch.fleet: true`): data with one meaning — the fleet file's server entry (its image
#: and launch block) runs this model, and the recipe states no launch of its own. Stated, never implied by an empty
#: `launch: {}` — a scaffold's empty launch is a recipe not yet written, and `recipe_dirs check` refuses it. Read out
#: of `launch` into `Recipe.fleet_launch`: no serving mode, `true` only, and beside no other launch.
FLEET_LAUNCH = "fleet"
#: tp-rank launches one rank on each of TWO boxes (D9): a target of more boxes could never start.
MAX_BOXES = 2
#: vLLM's own KV dtype word — no --kv-cache-dtype sent. A value only a vLLM launch takes; every other engine needs a
#: dtype it is told (tp-rank has no default for SGLang or TensorFold).
VLLM_AUTO_KV = "auto"

_WHERE_SETTINGS = "library/recipes/<model-id>/recipe.yml targets.<boxes>x-<type>.settings"
#: Launch keys that moved into a target's settings, each refused in `launch.<mode>` naming its home.
MOVED_LAUNCH_KEYS = {
    "kv_cache_dtype": _WHERE_SETTINGS + ".kv_cache_dtype",
    "kv_cache_memory": _WHERE_SETTINGS + ".kv_cache_memory",
    "ple_replicate": _WHERE_SETTINGS + ".ple_replicate (a launch states it only where its engine refuses the knob: "
                     "how that engine itself places the table)",
    "tuned": _WHERE_SETTINGS + " (max_num_seqs, max_model_len, max_num_batched_tokens, num_speculative_tokens)",
    "image": "the image matrix (library/images/<engine>.yml): a recipe names its `build`",
    "draft_path": "the fleet file's checkpoints.<id>.draft",
    "overhead_gib": "library/measurements.json (`launch.<mode>.overhead_gib`)",
}
#: engine_args keys that are not the recipe's.
MOVED_ENGINE_ARGS = {
    "kv_cache_dtype": _WHERE_SETTINGS + ".kv_cache_dtype",
    "roce": ("the box group's `link` (box_groups.<group>.link) — how two boxes are joined is the fleet's; tp-rank "
             "reads it as CLUSTER_LINK and turns it into the native engine's RoCE gather"),
}
#: The recipe's own blocks, where a fleet server row once carried them: each refused on the row naming its recipe home.
_RECIPE_LAUNCH = "library/recipes/<model-id>/recipe.yml launch"


def moved_off_a_server(where: str, row: Mapping[str, Any]) -> str:
    """WHY A FLEET SERVER ROW MAY NOT CARRY A LAUNCH ("" when it carries none): `engine_args` and `launch.<mode>` are a model's
    RECIPE (2026-12-03), and the tuned knobs its targets' settings — never a deployment's. The fleet loader refuses the
    row in these words: the same homes `parse` names in a recipe (MOVED_LAUNCH_KEYS, MOVED_ENGINE_ARGS), one place."""
    args = row.get("engine_args")
    if args is not None:
        for k, home in MOVED_ENGINE_ARGS.items():
            if isinstance(args, Mapping) and k in args:
                return f"{where}.engine_args.{k} moved to {home}"
        return f"{where}.engine_args moved to {_RECIPE_LAUNCH}.<mode>.engine_args"
    # A local node's own `launch:` (image, limits, parsers: its boot default) is the fleet's and stays; a launch keyed by
    # a serving mode (`launch.cluster`, `launch.classic`) is a recipe's.
    from vllm_lb.catalog import SERVING_MODES
    launch = row.get("launch")
    modes = [m for m in SERVING_MODES if isinstance(launch, Mapping) and m in launch]
    for mode in modes:
        p = launch[mode]
        for k, home in MOVED_LAUNCH_KEYS.items():
            if isinstance(p, Mapping) and k in p:
                return f"{where}.launch.{mode}.{k} moved to {home}"
    if modes:
        return (f"{where}.launch.{modes[0]} moved to {_RECIPE_LAUNCH}.{modes[0]} (a server names its model; the recipe "
                f"says how it launches)")
    return ""


#: A server-name stem (`name`): a fleet server name (fleet.py `_NAME`), lowercase, short enough to take a `-N`.
_STEM = re.compile(r"[a-z0-9][a-z0-9-]{0,47}")
#: A named setting's value (a parser, a KV dtype, a compute type): what an env-file line can carry as it is.
_NAME = re.compile(r"[A-Za-z0-9._-]+")
#: The launch keys whose value is a NAME the node's env carries as one line (a parser, the compute type): held to
#: `_NAME` wherever they are stated — a target's settings, every launch.<mode>, every overrides.<accelerator> — one
#: rule, so a line break or a space never rides in through one path the other checks.
_NAMED_KEYS = ("tool_call_parser", "reasoning_parser", "compute_type")


def _name(r: "_Reader", path: tuple, v: Any) -> None:
    """A string stated where a name goes is `_NAME` and nothing else — refused naming file:line and its key."""
    if isinstance(v, str) and not _NAME.fullmatch(v):
        raise r.fail(path, f"must be a name, {_NAME.pattern}, got {v!r}")


def _names(r: "_Reader", path: tuple, block: Mapping) -> None:
    """The named keys of a launch block. An empty string is a launch profile's own "none" (catalog: no parser sent,
    `tool_call_parser: ''` on a TensorFold launch) — no line rides in on it; anything else is a name."""
    for k in _NAMED_KEYS:
        if block.get(k) != "":
            _name(r, (*path, k), block.get(k))
_TARGET_KEY = re.compile(r"(?P<boxes>[0-9]+)x-(?P<type>[a-z0-9][a-z0-9-]*)")


@dataclass(frozen=True)
class Target:
    """One hardware shape a recipe runs on, and the settings stated for it (module docstring)."""

    key: str
    type: str
    boxes: int
    cards_per_box: int
    #: The links its boxes may be joined over (hardware/facts.py LINKS); None for one box.
    link: tuple[str, ...] | None
    #: The checkpoint variant it serves (`uncensored`); None serves the base weights.
    variant: str | None
    #: knob → value — every CLUSTER_KNOB (two boxes) or NODE_KNOB (one box, a local node), None where the engine refuses
    #: it — or None: nothing tested on this shape.
    settings: Mapping[str, Any] | None
    #: knob → where its value comes from (a key may name several knobs, comma-separated) — or, with no settings, why.
    source: Mapping[str, str] | str
    estimated: bool

    @property
    def tp(self) -> int:
        """The tensor-parallel size this shape runs: every card of every box."""
        return self.boxes * self.cards_per_box

    def source_of(self, knob: str) -> str:
        """Where `knob`'s value comes from; "" for a null knob or a target with no settings."""
        if not isinstance(self.source, Mapping):
            return ""
        for keys, text in self.source.items():
            if knob in _knob_list(keys):
                return text
        return ""

    def view(self) -> dict:
        return {"key": self.key, "type": self.type, "boxes": self.boxes, "cards_per_box": self.cards_per_box,
                "link": list(self.link) if self.link is not None else None, "variant": self.variant,
                "settings": dict(self.settings) if self.settings is not None else None,
                "source": dict(self.source) if isinstance(self.source, Mapping) else self.source,
                "estimated": self.estimated}


@dataclass(frozen=True)
class Version:
    """Other weights a recipe launches (module docstring, VERSIONS): what they are called, and their server-name stem."""

    label: str
    name: str


@dataclass(frozen=True)
class Recipe:
    """One library/recipes/<model-id>/recipe.yml, read (`parse`) — its shape only; `check_library` judges it."""

    model: str
    name: str
    node_engine: str | None
    node_draft_checkpoint: bool
    launch: Mapping[str, Any]
    overrides: Mapping[str, Any]
    targets: Mapping[str, Target]
    file: str
    #: The build of `node_engine` a one-box target's local node runs (`launch.node.build`); None: no one-box launch.
    node_build: str | None = None
    #: `launch.fleet: true` — the fleet file's server entry runs it; False: the recipe states its own launch.
    fleet_launch: bool = False
    #: What this model is called among the recipe's versions ("Original"); None: the recipe has one model only.
    version: str | None = None
    #: model id → the OTHER versions the recipe file states ({} on a recipe of one model, and on a version's own).
    versions: Mapping[str, Version] = MappingProxyType({})
    #: The model id whose directory states this recipe, for a version; "" where that is its own.
    version_of: str = ""

    @property
    def base(self) -> str:
        """The model id whose recipe directory states this launch — the one id every version of it shares."""
        return self.version_of or self.model

    def expanded(self) -> "list[Recipe]":
        """This recipe, then one for each of its versions: the same launch and targets under the version's model."""
        return [self, *(replace(self, model=mid, name=v.name, version=v.label, versions=MappingProxyType({}),
                                version_of=self.model) for mid, v in self.versions.items())]

    @property
    def cluster(self) -> Mapping[str, Any] | None:
        """The cluster launch (`launch.cluster`), or None for a model only a node or the broker launches."""
        return self.launch.get("cluster")

    @property
    def cluster_engine(self) -> str | None:
        """The engine its cluster launch runs (vLLM when the launch names none, as catalog._profile reads it)."""
        if self.cluster is None:
            return None
        from vllm_lb.catalog import VLLM
        return self.cluster.get("engine", VLLM)

    @property
    def startable(self) -> bool:
        """Can a server be started from it — does it launch a cluster (two-box targets) or a node (one-box)?"""
        return self.cluster is not None or self.node_build is not None

    def engine_of(self, target: Target) -> str | None:
        """The engine `target` runs: a one-box target's local node runs `node_engine`, a two-box one the cluster's."""
        return self.node_engine if target.boxes == 1 else self.cluster_engine

    def build_of(self, target: Target) -> str:
        """The image-matrix build `target` runs (`launch.node.build` for one box, `launch.cluster.build` for two)."""
        return (self.node_build or "") if target.boxes == 1 else str((self.cluster or {}).get("build", ""))

    def needs_draft(self) -> bool:
        """Does a launch of it need a drafter that is its own checkpoint (DFlash2; a node's TensorFold drafter)?"""
        return self.node_draft_checkpoint or any(bool((p or {}).get("draft_checkpoint")) for p in self.launch.values())


def _whole(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _knob_list(key: str) -> list[str]:
    return [k.strip() for k in str(key).split(",")]


# ── reading ──────────────────────────────────────────────────────────────────────────────────────


def _key_lines(text: str) -> dict[tuple, int]:
    """Every mapping key's path → its 1-based line in `text`, so a refusal names file:line (the strict reader keeps
    no marks). Only called once the text has parsed."""
    import yaml

    from vllm_lb.yamlfile import _StrictLoader
    out: dict[tuple, int] = {}

    def walk(node, path):
        if isinstance(node, yaml.MappingNode):
            for k, v in node.value:
                key = k.value
                out[(*path, key)] = k.start_mark.line + 1
                walk(v, (*path, key))
    walk(yaml.compose(text, Loader=_StrictLoader), ())
    return out


class _Reader:
    """Reads one recipe's mapping, every refusal naming `file:line` of the key at fault."""

    def __init__(self, where: str, lines: dict[tuple, int]):
        self.where, self.lines = where, lines

    def at(self, path: tuple) -> str:
        line = self.lines.get(path)
        while line is None and path:
            path = path[:-1]
            line = self.lines.get(path)
        return f"{self.where}:{line}" if line else self.where

    def fail(self, path: tuple, why: str) -> ValueError:
        return ValueError(f"{self.at(path)}: {'.'.join(map(str, path)) or 'the recipe'}: {why}")

    def keys(self, path: tuple, raw: Any, required) -> dict:
        if not isinstance(raw, dict):
            raise self.fail(path, f"must be a mapping, got {type(raw).__name__}")
        for k in raw:
            if k not in required:
                raise self.fail((*path, k), f"unknown key — {'.'.join(map(str, path)) or 'a recipe'} takes "
                                            f"{', '.join(required)} (docs/design/recipes.md)")
        missing = [k for k in required if k not in raw]
        if missing:
            raise self.fail(path, f"missing {', '.join(missing)} — every key is stated (null where there is none), "
                                  f"none is filled in")
        return raw


def _refuses(launch: Mapping[str, Any], knob: str) -> bool:
    """Does this launch's engine refuse the operator's `knob` (catalog.ENGINE_REFUSES)? Then a `ple_replicate` in the
    launch is how that ENGINE places the PLE table (SGLang shards it by TP: a fact the memory estimate reads), not a
    setting — the target's knob stays null. Where the engine takes the knob, the placement is the target's alone."""
    from vllm_lb.catalog import ENGINE_REFUSES, VLLM
    return knob in ENGINE_REFUSES.get(launch.get("engine", VLLM), {})


def parse(stem: str, text: str, where: str) -> Recipe:
    """One recipe file's text (`stem` = its recipe directory's name) — its SHAPE only: keys, types, moved keys refused.
    ValueError naming `where:line`."""
    from vllm_lb import yamlfile
    raw = yamlfile.parse(text, where)
    r = _Reader(where, _key_lines(text))
    r.keys((), raw, RECIPE_KEYS)
    model = raw["model"]
    if not isinstance(model, str) or model != stem:
        raise r.fail(("model",), f"{model!r} is not its directory's name {stem!r}: a recipe is "
                                 f"library/recipes/<model-id>/recipe.yml, its directory named by the model it "
                                 f"launches")
    if not isinstance(raw["name"], str) or not _STEM.fullmatch(raw["name"]):
        raise r.fail(("name",), f"the server-name stem must match {_STEM.pattern}, got {raw['name']!r}")
    version, versions = _versions(r, raw)
    if raw["node_engine"] is not None and not isinstance(raw["node_engine"], str):
        raise r.fail(("node_engine",), f"must be an engine name or null, got {raw['node_engine']!r}")
    if not isinstance(raw["node_draft_checkpoint"], bool):
        raise r.fail(("node_draft_checkpoint",), "must be true or false")
    launch = raw["launch"]
    if not isinstance(launch, dict):
        raise r.fail(("launch",), "must map serving modes to their launch (launch.fleet: true when the fleet "
                                  "file's server entry runs it)")
    launch = dict(launch)
    fleet_launch = False
    if FLEET_LAUNCH in launch:
        value = launch.pop(FLEET_LAUNCH)
        if value is not True:
            raise r.fail(("launch", FLEET_LAUNCH), f"must be true (the fleet file's server entry runs it), got "
                                                 f"{value!r}")
        if launch:
            raise r.fail(("launch", FLEET_LAUNCH), f"the fleet file's server entry runs it, so the recipe states no "
                                                 f"launch of its own, got {', '.join(launch)}")
        fleet_launch = True
    node_build = None
    if NODE_LAUNCH in launch:
        node = r.keys(("launch", NODE_LAUNCH), launch.pop(NODE_LAUNCH), NODE_LAUNCH_KEYS)
        if raw["node_engine"] is None:
            raise r.fail(("launch", NODE_LAUNCH), "a node launch runs the recipe's node_engine, and it names none")
        if not isinstance(node["build"], str) or not node["build"]:
            raise r.fail(("launch", NODE_LAUNCH, "build"), f"must name a build of {raw['node_engine']} (the image "
                                                         f"matrix, library/images/{raw['node_engine']}.yml)")
        node_build = node["build"]
    for mode, p in launch.items():
        if not isinstance(p, dict):
            raise r.fail(("launch", mode), "must be a mapping")
        _names(r, ("launch", mode), p)
        for k, home in MOVED_LAUNCH_KEYS.items():
            if k in p and not (k == "ple_replicate" and _refuses(p, k)):
                raise r.fail(("launch", mode, k), f"moved to {home}")
        for k, home in MOVED_ENGINE_ARGS.items():
            if k in (p.get("engine_args") or {}):
                raise r.fail(("launch", mode, "engine_args", k), f"moved to {home}")
    if not isinstance(raw["overrides"], dict):
        raise r.fail(("overrides",), "must map an accelerator to the launch keys that apply on it alone ({} for none)")
    for acc, keys in raw["overrides"].items():
        if isinstance(keys, dict):
            _names(r, ("overrides", acc), keys)
    if not isinstance(raw["targets"], dict):
        raise r.fail(("targets",), "must map `<boxes>x-<type>` to a target ({} for a model with no cluster launch)")
    targets = {key: _target(r, key, t) for key, t in raw["targets"].items()}
    for key, t in targets.items():
        if t.boxes > 1 and "cluster" not in launch:
            raise r.fail(("targets", key), "a target of two boxes starts the recipe's cluster launch, and it has none "
                                           "(launch.cluster)")
        if t.boxes == 1 and t.settings is not None and node_build is None:
            raise r.fail(("targets", key), "a one-box target starts a local node of the recipe's node build, and it "
                                           "names none (launch.node.build)")
    return Recipe(model=model, name=raw["name"], node_engine=raw["node_engine"],
                  node_draft_checkpoint=raw["node_draft_checkpoint"], launch=MappingProxyType(dict(launch)),
                  overrides=MappingProxyType(dict(raw["overrides"])), targets=MappingProxyType(targets), file=where,
                  node_build=node_build, fleet_launch=fleet_launch, version=version, versions=versions)


#: A version's label: printable and short — a switch's button.
_VERSION_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9 .+-]{0,23}")


def version_slug(label: str) -> str:
    """A version's label as a file name part (targets/<target>.<slug>.env): "Uncensored" → "uncensored"."""
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def _versions(r: _Reader, raw: Mapping[str, Any]) -> tuple[str | None, Mapping[str, Version]]:
    """`version` and `versions`: a label for the recipe's own model exactly when it has others, each other one a
    models.json id with its own label and server-name stem — no two alike, so a switch never shows two same words."""
    own, others = raw["version"], raw["versions"]
    if not isinstance(others, dict):
        raise r.fail(("versions",), "must map each other version's model id to its label and name ({} for a recipe of "
                                    "one model)")
    if (own is None) != (not others):
        raise r.fail(("version",), "labels the recipe's own model among its versions: state it exactly when `versions` "
                                   "names others, else null")
    out, labels, stems = {}, {}, {raw["name"]: raw["model"]}
    if own is not None:
        _version_label(r, ("version",), own)
        labels[version_slug(own)] = raw["model"]
    for mid, v in others.items():
        path = ("versions", mid)
        if not isinstance(mid, str) or mid == raw["model"]:
            raise r.fail(path, "is the recipe's own model: `version` labels that one")
        r.keys(path, v, VERSION_KEYS)
        _version_label(r, (*path, "label"), v["label"])
        if not isinstance(v["name"], str) or not _STEM.fullmatch(v["name"]):
            raise r.fail((*path, "name"), f"the server-name stem must match {_STEM.pattern}, got {v['name']!r}")
        for key, value, seen in (("label", version_slug(v["label"]), labels), ("name", v["name"], stems)):
            if value in seen:
                raise r.fail((*path, key), f"{v[key]!r} is already {seen[value]}'s")
            seen[value] = mid
        out[mid] = Version(v["label"], v["name"])
    return own, MappingProxyType(out)


def _version_label(r: _Reader, path: tuple, v: Any) -> None:
    if not isinstance(v, str) or not _VERSION_LABEL.fullmatch(v):
        raise r.fail(path, f"must be a short label ({_VERSION_LABEL.pattern}), got {v!r}")


def _target(r: _Reader, key: str, raw: Any) -> Target:
    path = ("targets", key)
    t = r.keys(path, raw, TARGET_KEYS)
    m = _TARGET_KEY.fullmatch(str(key))
    if m is None:
        raise r.fail(path, "a target's key is `<boxes>x-<type>`: how many boxes, and a hardware type's key")
    for k in ("boxes", "cards_per_box"):
        if not (isinstance(t[k], int) and not isinstance(t[k], bool) and t[k] >= 1):
            raise r.fail((*path, k), f"must be a whole number from 1, got {t[k]!r}")
    if not isinstance(t["type"], str):
        raise r.fail((*path, "type"), f"must name a hardware type, got {t['type']!r}")
    if key != f"{t['boxes']}x-{t['type']}":
        raise r.fail(path, f"the key must be {t['boxes']}x-{t['type']} — its boxes and type, said once in its name too")
    link = t["link"]
    if link is not None and not (isinstance(link, list) and link and all(isinstance(x, str) for x in link)):
        raise r.fail((*path, "link"), f"must list the links its boxes may be joined over, or be null for one box, "
                                      f"got {link!r}")
    if t["variant"] is not None and not isinstance(t["variant"], str):
        raise r.fail((*path, "variant"), f"must name a checkpoint variant or be null (the base weights), got "
                                         f"{t['variant']!r}")
    if not isinstance(t["estimated"], bool):
        raise r.fail((*path, "estimated"), "must be true or false")
    settings, source = t["settings"], t["source"]
    if settings is None:
        if not isinstance(source, str) or not source.strip():
            raise r.fail((*path, "source"), "a target with no settings says why in its source (a sentence)")
        return Target(key, t["type"], t["boxes"], t["cards_per_box"], tuple(link) if link else None, t["variant"],
                      None, source, t["estimated"])
    if not isinstance(settings, dict):
        raise r.fail((*path, "settings"), "must map every knob of a Start to its value, or be null (nothing tested)")
    knobs, start = (NODE_KNOBS, "one-box Start") if t["boxes"] == 1 else (CLUSTER_KNOBS, "cluster Start")
    missing = [k for k in knobs if k not in settings]
    unknown = [str(k) for k in settings if k not in knobs]
    if unknown:
        raise r.fail((*path, "settings", unknown[0]), f"is no knob of a {start} ({', '.join(knobs)})")
    if missing:
        raise r.fail((*path, "settings"), f"missing {', '.join(missing)} — every knob is stated: a value, or null "
                                          f"where the engine refuses it")
    for k, v in settings.items():
        # A NAMED knob (a parser, a dtype, a compute type, `auto`) is written into env files — a recipe directory's
        # targets/<t>.env, a node's node.env — so it is a name and nothing else: a line break would add lines.
        _name(r, (*path, "settings", k), v)
    if not isinstance(source, dict) or not source:
        raise r.fail((*path, "source"), "must map each stated knob (or several, comma-separated) to where its value "
                                        "comes from")
    covered: dict[str, str] = {}
    for keys, text in source.items():
        if not isinstance(text, str) or not text.strip():
            raise r.fail((*path, "source", keys), "must say where the value comes from")
        for k in _knob_list(keys):
            if k not in knobs:
                raise r.fail((*path, "source", keys), f"{k!r} is no knob of a {start}")
            if k in covered:
                raise r.fail((*path, "source", keys), f"{k} is sourced twice")
            if settings[k] is None:
                raise r.fail((*path, "source", keys), f"{k} is null (refused by the engine, not sent): it has no "
                                                      f"value to source")
            covered[k] = text
    unsourced = [k for k in knobs if settings[k] is not None and k not in covered]
    if unsourced:
        raise r.fail((*path, "source"), f"no source for {', '.join(unsourced)} — every stated figure says where it "
                                        f"comes from")
    return Target(key, t["type"], t["boxes"], t["cards_per_box"], tuple(link) if link else None, t["variant"],
                  MappingProxyType(dict(settings)), MappingProxyType(dict(source)), t["estimated"])


def root(env: Mapping[str, str] | None = None) -> Path:
    """THE RECIPES ROOT this process reads: the directory LB_RECIPES_ROOT names (`ROOT_ENV`) in `env` (the process
    environment when None). ValueError naming the var when it is unset or empty, and naming the path when it is no
    directory — never a default root. The boot (vllm_lb/__main__.py) calls it, so a gateway without one never starts."""
    import os
    raw = (os.environ if env is None else env).get(ROOT_ENV, "").strip()
    if not raw:
        raise ValueError(f"{ROOT_ENV} is not set: name the recipes root (a directory of <model-id>/recipe.yml "
                         f"directories — the shipped one is lb/vllm_lb/library/recipes) in lb/.env (lb/.env.example)")
    d = Path(raw)
    if not d.is_dir():
        raise ValueError(f"{ROOT_ENV}={raw}: no such directory (a recipes root holds one <model-id>/ directory a recipe)")
    return d


def label(directory: Path, model_id: str, name: str = RECIPE_FILE) -> str:
    """How a refusal names a file of a recipe: `<root's name>/<model-id>/<file>` — `recipes/<id>/recipe.yml` for the
    shipped root — so a message reads the same on every host, whatever the root's absolute path."""
    return f"{Path(directory).name}/{model_id}/{name}"


def _retired(d: Path) -> None:
    """THE RETIRED LAYOUTS, each refused naming its replacement, never silently ignored (an edit made there would
    otherwise vanish from what the gateway runs): library/recipes.json (until 2026-12-03) and a flat
    library/recipes/<model-id>.yml (until 2026-12-04: a recipe is a directory now, ready to be its own repository)."""
    retired = d.with_name("recipes.json")
    if retired.exists():
        raise ValueError(f"library/recipes.json is retired (2026-12-03): each row is "
                         f"library/recipes/<model-id>/recipe.yml with its targets — port any local edit there and "
                         f"remove {retired}")
    flat = sorted(f for f in d.glob("*.yml") if f.is_file())
    if flat:
        f = flat[0]
        raise ValueError(f"library/recipes/{f.name} is retired (2026-12-04): a recipe is a directory — move it to "
                         f"library/recipes/{f.stem}/{RECIPE_FILE} (git mv) and give it the standard files "
                         f"(python -m vllm_lb.recipe_dirs render {f.stem}; docs/design/recipes.md)")


def recipe_dirs(directory: str | Path) -> list[Path]:
    """Every recipe directory in a recipes root, sorted: each sub-directory (a dot-directory is not a recipe). A
    sub-directory with no recipe.yml is refused by `load`, never skipped."""
    return sorted(p for p in Path(directory).iterdir() if p.is_dir() and not p.name.startswith("."))


def load(directory: str | Path | None = None) -> Mapping[str, Recipe]:
    """Every recipe in the recipes root `directory` (`root()` when None), by model id, each read (`parse`) — not yet
    checked against the library."""
    from vllm_lb import yamlfile
    d = Path(directory) if directory is not None else root()
    if not d.is_dir():
        raise ValueError(f"{d}: no recipes root (a directory of <model-id>/{RECIPE_FILE})")
    _retired(d)
    out = {}
    for sub in recipe_dirs(d):
        f = sub / RECIPE_FILE
        if not f.is_file():
            raise ValueError(f"{label(d, sub.name)}: missing — a recipe directory holds its {RECIPE_FILE} "
                             f"(docs/design/recipes.md)")
        recipe = parse(sub.name, yamlfile.read_text(f), label(d, sub.name))
        for one in recipe.expanded():
            if one.model in out:
                raise ValueError(f"{recipe.file}: {one.model} is already {out[one.model].file}'s: a model is launched "
                                 f"by one recipe — its own directory, or one recipe's `versions`")
            out[one.model] = one
    return MappingProxyType(out)


# ── the library check ────────────────────────────────────────────────────────────────────────────


def _value(fact: Any) -> Any:
    """A models.json `{value, source}` fact's value (a bare value as it is)."""
    return fact.get("value") if isinstance(fact, dict) and "value" in fact else fact


def weights_file(row: Mapping[str, Any]) -> str | None:
    """THE FILE NAME of a model's weights as its publisher names them — its source's repository name (models.json
    `sources.weights.repo` without the publisher), what tells two versions apart; None where no source is stated."""
    src = (row.get("sources") or {}).get("weights") or {}
    return str(src["repo"]).rsplit("/", 1)[-1] if src.get("repo") else None


def has_ple_table(measured: Mapping[str, Any] | None) -> bool:
    """Does the model have a PLE table to place? Its measured footprint says (measurements.json `memory.ple_gib` > 0);
    a model with no measured footprint states none, so it has nothing to place."""
    ple = ((measured or {}).get("memory") or {}).get("ple_gib")
    return isinstance(ple, (int, float)) and not isinstance(ple, bool) and ple > 0


def covers_of(measured: Mapping[str, Any] | None) -> set[tuple[str, str, int]]:
    """(engine, accelerator, tp) triples a model's measurement covers."""
    return {(c["engine"], c["accelerator"], int(c["tp"])) for c in (measured or {}).get("covers", [])}


def profile_settings(recipe: Recipe, target: Target) -> dict:
    """WHAT A TARGET'S SETTINGS PUT INTO THE CLUSTER LAUNCHPROFILE `catalog.document` assembles: the tuned block (the
    seats, the context and whichever of the budget and depth the engine takes, with their source), the KV dtype where
    the engine reads it (a vLLM profile's own flag, `auto` sending none; another engine's engine_args), the pool pin and
    the PLE placement where stated. The disk tier and the long-prefill cap have no place in a profile: the switch reads
    them off the target (S13). The one translation, so the catalog and the check build the same profile."""
    from vllm_lb.catalog import TUNED_KNOBS, VLLM
    s = target.settings
    if s is None:
        raise ValueError(f"{recipe.file}: targets.{target.key} states no settings")
    out: dict = {"tuned": {**{k: s[k] for k in TUNED_KNOBS if s[k] is not None},
                           "source": target.source_of("max_num_seqs")}}
    engine = recipe.cluster_engine
    if engine == VLLM:
        if s["kv_cache_dtype"] != VLLM_AUTO_KV:
            out["kv_cache_dtype"] = s["kv_cache_dtype"]
    else:
        out["engine_args"] = {**(recipe.cluster or {}).get("engine_args", {}), "kv_cache_dtype": s["kv_cache_dtype"]}
    for k in ("kv_cache_memory", "ple_replicate"):
        if s[k] is not None:
            out[k] = s[k]
    return out


def _types():
    from vllm_lb.hardware import types
    return types()


def target_for(recipe: Recipe, *, accelerator: str, tp: int) -> Target | None:
    """THE ONE RESOLVER: the recipe's target for a deployment whose cluster cards are `accelerator` × TP `tp` — the one
    whose type runs that accelerator over that many cards — or None (no target for that shape: nothing is borrowed
    from another). Two targets of one shape (two types of one accelerator) are refused: which settings would apply?"""
    lib = _types()
    found = [t for t in recipe.targets.values()
             if t.type in lib and lib[t.type].accelerator.key == accelerator and t.tp == tp]
    if len(found) > 1:
        raise ValueError(f"{recipe.file}: targets {', '.join(t.key for t in found)} all run {accelerator} at TP={tp}: "
                         f"one shape, one set of settings")
    return found[0] if found else None


def image_tag(recipe: Recipe, target: Target) -> str:
    """THE IMAGE TAG `target` runs — the image matrix's entry for its engine × build × its hardware type's accelerator
    on the type's platform (a discrete card's: the first its accelerator is built for). ValueError (images.ImageMissing)
    naming a missing combination. The one resolver: placement's image steps and a one-box node's launch read it."""
    from vllm_lb.images import image_for
    hw = _types()[target.type]
    return image_for(recipe.engine_of(target), recipe.build_of(target), hw.accelerator.key, platform_of(target)).image


def platform_of(target: Target) -> str:
    """The CPU platform `target`'s image is built for: its hardware type's host platform (a unified-memory box's), or
    the first its accelerator is built for (a discrete card's) — the one rule `image_tag` and a recipe directory's
    target file (vllm_lb/recipe_dirs.py) read."""
    hw = _types()[target.type]
    return hw.host_platform.value if hw.host_platform.known else list(hw.accelerator.platforms.value)[0]


def no_target_reason(recipe: Recipe, *, accelerator: str, tp: int) -> str:
    """Why a deployment of `accelerator` × TP `tp` has no settings for this recipe — the unlit profile's words."""
    have = ", ".join(recipe.targets) or "none"
    return (f"no recipe target for {accelerator} at TP={tp}: {recipe.file} states settings for {have} — add a "
            f"target for this shape (measured, or estimated: true said out loud)")


def check_library(recipes: Mapping[str, Recipe], *, models: Mapping[str, Any], measured: Mapping[str, Any]) -> None:
    """THE LIBRARY CHECK (module docstring) over every recipe — ValueError naming the file and the first problem.
    `models` / `measured`: models.json and measurements.json rows by model id."""
    for mid, recipe in recipes.items():
        if mid not in models:
            raise ValueError(f"{recipe.file}: model {mid!r} is in no library/models.json row (the models are "
                             f"{', '.join(models)})")
        _check_recipe(recipe, models[mid], measured.get(mid))


def _check_recipe(recipe: Recipe, row: Mapping[str, Any], measured: Mapping[str, Any] | None) -> None:
    from vllm_lb import engine_library
    from vllm_lb.images import ImageMissing, build_of
    if not recipe.targets:
        return
    served: dict[str, Any] = {}
    # 2. THE BUILD SERVES THE MODEL: what it was built for (capabilities.py), against the checkpoint's own facts — the
    # cluster's build and the one-box node's, each where the recipe launches one.
    for mode, engine, build in (("cluster", recipe.cluster_engine, str((recipe.cluster or {}).get("build", ""))),
                                (NODE_LAUNCH, recipe.node_engine, recipe.node_build)):
        if (recipe.cluster is None) if mode == "cluster" else (recipe.node_build is None):
            continue
        try:
            served[mode] = build_of(engine, build)
        except ImageMissing as exc:
            raise ValueError(f"{recipe.file}: launch.{mode}: {exc}") from None
        why = engine_library.model_problem(served[mode], fmt=_value(row.get("format")),
                                           architectures=_value(row.get("architectures")),
                                           quant_format=_value(row.get("quant_format")))
        if why:
            raise ValueError(f"{recipe.file}: {engine} build {build} cannot serve {recipe.model}: {why}")
    for target in recipe.targets.values():
        _check_target(recipe, target, row, measured, served.get(NODE_LAUNCH if target.boxes == 1 else "cluster"))
    # 3. ONE SHAPE, ONE SET OF SETTINGS: two targets a deployment would match alike are refused here, at boot, by the
    # resolver's own rule — not first when a deployment of that shape asks.
    lib = _types()
    for acc, tp in {(lib[t.type].accelerator.key, t.tp) for t in recipe.targets.values()}:
        target_for(recipe, accelerator=acc, tp=tp)


def check_cluster_knobs(where: str, knobs: dict, *, engine: str, no_ple_table: bool, null_hint: str) -> None:
    """THE NULL RULE of a cluster Start, one implementation for a blueprint's knobs and a recipe target's settings
    (below): a value for every knob the engine takes; null — and only null — for one it does not
    (`catalog.ENGINE_REFUSES`: it is not sent), and for a PLE placement where the model has no PLE table. ValueError
    naming `where.<knob>`; `null_hint` says what to write instead of a null."""
    from vllm_lb.catalog import ENGINE_REFUSES
    from vllm_lb.cluster import KV_AUTO
    refuses = ENGINE_REFUSES.get(engine, {})
    for k in CLUSTER_KNOBS:
        v = knobs[k]
        must_null = k in refuses or (k == "ple_replicate" and no_ple_table)
        if must_null and v is not None:
            why = refuses.get(k) or "the model has no PLE table to place"
            raise ValueError(f"{where}.{k} must be null: {why}")
        if not must_null and v is None:
            raise ValueError(f"{where}.{k} is null — {null_hint}")
        if v is None:
            continue
        if k == "ple_replicate" and not isinstance(v, bool):
            raise ValueError(f"{where}.ple_replicate must be true or false, got {v!r}")
        if k == "kv_cache_dtype" and not isinstance(v, str):
            raise ValueError(f"{where}.kv_cache_dtype must be a dtype name, got {v!r}")
        if k == "kv_cache_memory" and v != KV_AUTO and not _whole(v):
            raise ValueError(f"{where}.kv_cache_memory must be bytes or \"{KV_AUTO}\", got {v!r}")
        if k not in ("ple_replicate", "kv_cache_dtype", "kv_cache_memory") and not _whole(v):
            raise ValueError(f"{where}.{k} must be a whole number, got {v!r}")


def _check_target(recipe: Recipe, target: Target, row, measured, served_by) -> None:
    from vllm_lb.catalog import CLUSTER_MODE, _profile
    w = f"{recipe.file}: targets.{target.key}"
    lib = _types()
    hw = lib.get(target.type)
    if hw is None:
        raise ValueError(f"{w}: no hardware type {target.type!r} (vllm_lb/hardware/types: {', '.join(sorted(lib))})")
    # 3. THE SHAPE: two ranks at most, a link exactly when there are two boxes, one both the type and the build ran over.
    if target.boxes > MAX_BOXES:
        raise ValueError(f"{w}: {target.boxes} boxes — tp-rank is two-rank (one rank on each of two boxes, D9): a "
                         f"target has 1 or 2 boxes")
    if (target.boxes == 1) != (target.link is None):
        raise ValueError(f"{w}: link must be null for one box and list the links for two (boxes {target.boxes}, link "
                         f"{list(target.link) if target.link else None})")
    for link in target.link or ():
        for who, fact in ((f"hardware type {target.type}", hw.links), (served_by.capabilities.who, served_by.links)):
            if link not in (fact.value or ()):
                raise ValueError(f"{w}: link {link} — {who} has not run two boxes over it (its links: "
                                 f"{', '.join(fact.value) if fact.value else 'none'}; {fact.source})")
    # 6. THE WEIGHTS FIT the target's memory: EVERY figure the type states for it bounds them — its nameplate GB, read as
    # decimal GB (the smaller reading), and the pool its GPU was measured to see (visible_gib, GiB). A unified type
    # whose memory is the box's states no nameplate (radeon8060s) but its measured pool; a type stating neither is
    # refused. Both are the same memory read two ways, so a weight past either does not fit.
    size = row.get("size_gib")
    per_card = [(hw.memory_gb.value * 1e9 / 2 ** 30, f"memory_gb {hw.memory_gb.value} GB")] if hw.memory_gb.known else []
    if hw.visible_gib.known:
        per_card.append((float(hw.visible_gib.value), f"visible_gib {hw.visible_gib.value:g} GiB"))
    if not per_card:
        raise ValueError(f"{w}: hardware type {target.type} states no memory_gb ({hw.memory_gb.source}) and no "
                         f"visible_gib ({hw.visible_gib.source}), so the weights cannot be held to it")
    each, said = min(per_card)
    capacity = each * target.boxes * target.cards_per_box
    if isinstance(size, (int, float)) and size > capacity:
        raise ValueError(f"{w}: {recipe.model}'s weights are {size} GiB, more than the {capacity:.1f} GiB of "
                         f"{target.boxes} × {target.cards_per_box} {hw.name} ({said} each)")
    if target.boxes > 1 and "ssh" not in hw.controls:
        raise ValueError(f"{w}: two boxes start under control ssh, which hardware type {target.type} has not been "
                         f"proven on (its controls: {', '.join(hw.controls) or 'none'})")
    # 4. THE IMAGE MATRIX has the engine for the type's accelerator: a two-box target's cluster build on the type's
    # platform; a one-box target is a local node (S18), whose image is its fleet launch block's — the matrix needs SOME
    # build of the node engine for the accelerator, as a node blueprint's check reads it.
    if target.boxes == 1 and recipe.node_build is not None:
        _matrix_problem(w, recipe.node_engine, recipe.node_build, hw)
    elif target.boxes == 1:
        _node_matrix_problem(w, recipe, hw)
    else:
        _matrix_problem(w, recipe.cluster_engine, str(recipe.cluster.get("build", "")), hw)
    # 8. THE VARIANT is one the model has a source for.
    variants = (row.get("sources") or {}).get("variants") or {}
    if target.variant is not None and variants.get(target.variant) is None:
        sourced = [v for v, s in variants.items() if s is not None]
        raise ValueError(f"{w}: variant {target.variant!r} is not a sourced variant of {recipe.model} (it has "
                         f"{', '.join(sourced) or 'none'})")
    # 8. MEASURED, OR THE ESTIMATE SAID OUT LOUD — and the estimate only where it is not measured.
    here = (recipe.engine_of(target), hw.accelerator.key, target.tp)
    covers = covers_of(measured)
    if not target.estimated and here not in covers:
        raise ValueError(f"{w}: estimated: false, but no measurement of {recipe.model} covers "
                         f"{' × '.join(map(str, here))} (it covers "
                         f"{', '.join(' × '.join(map(str, c)) for c in sorted(covers)) or 'nothing'}): measure it "
                         f"there, or say estimated: true")
    if target.estimated and here in covers:
        raise ValueError(f"{w}: estimated: true, but {recipe.model} is measured on {' × '.join(map(str, here))}: "
                         f"estimated must be false")
    if target.settings is None:
        return
    if target.boxes == 1:
        _check_node_target(w, recipe, target, row)
        return
    # 8. THE KNOB SET and THE NULL RULE — the blueprints' own check, one implementation.
    check_cluster_knobs(f"{w}: settings", dict(target.settings), engine=recipe.cluster_engine,
                        no_ple_table=not has_ple_table(measured),
                        null_hint=f"{recipe.cluster_engine} takes it: state the value a Start of it runs at, with its source")
    kv = target.settings["kv_cache_dtype"]
    from vllm_lb.catalog import VLLM
    from vllm_lb.kv_dtype import library as kv_dtypes
    if kv == VLLM_AUTO_KV and recipe.cluster_engine != VLLM:
        raise ValueError(f"{w}: settings.kv_cache_dtype `auto` is vLLM's own word; {recipe.cluster_engine} is told "
                         f"a dtype ({', '.join(kv_dtypes().vocabulary)})")
    if kv != VLLM_AUTO_KV and kv not in kv_dtypes().vocabulary:
        raise ValueError(f"{w}: settings.kv_cache_dtype {kv!r} is no KV dtype ({', '.join(kv_dtypes().vocabulary)}, "
                         f"or auto on vLLM)")
    _check_limits(w, recipe, target, row)
    # 7. THE ASSEMBLED LAUNCH meets the engine's own rules — the catalog's reader, on what the catalog will build.
    profile = {**dict(recipe.cluster), **profile_settings(recipe, target),
               "overhead_gib": ((measured or {}).get("launch") or {}).get(CLUSTER_MODE, {}).get(
                   "overhead_gib", {"head": 0, "worker": 0})}     # the overhead is the measurement's; shape only here
    profile.pop("draft_checkpoint", None)
    try:
        _profile(profile, w, cluster=True)
    except ValueError as exc:
        raise ValueError(str(exc)) from None


def _check_node_target(w: str, recipe: Recipe, target: Target, row) -> None:
    """8. A ONE-BOX TARGET'S SETTINGS, by its node engine's own reading (fleet.NodeEngine.reads): a value for every knob
    it requires, null for every knob it does not read, the KV dtype one the library knows, seats and context within the
    model's limits. Whether the launch FITS the card is the fleet loader's (the engine's fit, on the box it lands on)."""
    from vllm_lb.fleet import ENGINES
    from vllm_lb.kv_dtype import library as kv_dtypes
    engine = ENGINES[recipe.node_engine]
    task = _value(row.get("task", "chat"))
    reads, requires = engine.reads(task), engine.requires(task)
    s = target.settings
    for k in NODE_KNOBS:
        v = s[k]
        if k not in reads and v is not None:
            raise ValueError(f"{w}: settings.{k} must be null: {engine.name} reads no {k}")
        if k in requires and v is None:
            raise ValueError(f"{w}: settings.{k} is null — {engine.name} requires it: state the value a Start of it "
                             f"runs at, with its source")
        if v is None:
            continue
        if k == "gpu_memory_utilization":
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not 0 < v <= 1:
                raise ValueError(f"{w}: settings.{k} must be a fraction in (0, 1], got {v!r}")
        elif k in ("kv_cache_dtype", "compute_type", "reasoning_parser", "tool_call_parser"):
            if not isinstance(v, str) or not v:
                raise ValueError(f"{w}: settings.{k} must be a name, got {v!r}")
        elif not _whole(v) or v < 1:
            raise ValueError(f"{w}: settings.{k} must be a whole number from 1, got {v!r}")
    kv = s["kv_cache_dtype"]
    if kv is not None and kv not in kv_dtypes().vocabulary:
        raise ValueError(f"{w}: settings.kv_cache_dtype {kv!r} is no KV dtype ({', '.join(kv_dtypes().vocabulary)})")
    _check_limits(w, recipe, target, row)


def _check_limits(w: str, recipe: Recipe, target: Target, row) -> None:
    """8. SEATS AND CONTEXT within the model's own limits. No defaults: a model row without a limit is refused naming it,
    never checked against a stand-in range."""
    limits = row.get("limits")
    for k in ("max_num_seqs", "max_model_len"):
        if not isinstance(limits, Mapping) or k not in limits:
            raise ValueError(f"{w}: {recipe.model}'s library/models.json row states no limits.{k}, so the target's "
                             f"settings.{k} cannot be held to the model's own — add it")
    lo, hi = limits["max_num_seqs"]
    seats, ctx = target.settings["max_num_seqs"], target.settings["max_model_len"]
    if seats < lo or seats > hi:
        raise ValueError(f"{w}: settings.max_num_seqs {seats} is outside {recipe.model}'s own {lo}..{hi}")
    if ctx > limits["max_model_len"]:
        raise ValueError(f"{w}: settings.max_model_len {ctx} is past {recipe.model}'s own window "
                         f"{limits['max_model_len']}")


def _node_matrix_problem(w: str, recipe: Recipe, hw) -> None:
    """A one-box target runs the recipe's NODE engine: the image matrix must have a build of it for the type's
    accelerator — or ValueError naming what is missing."""
    from vllm_lb.images import images
    if recipe.node_engine is None:
        raise ValueError(f"{w}: a one-box target runs as a local node, and the recipe names no node_engine")
    matrix = images().get(recipe.node_engine)
    if matrix is None or not any(e.accelerator == hw.accelerator.key for e in matrix.entries):
        raise ValueError(f"{w}: the image matrix has no {recipe.node_engine} image for {hw.accelerator.key} "
                         f"(vllm_lb/library/images/{recipe.node_engine}.yml)")


def _matrix_problem(w: str, engine: str, build: str, hw) -> None:
    """The image matrix has `engine` × `build` for the type's accelerator on its platform (a discrete card's host
    platform is the box's: any platform its accelerator is built for) — or ValueError naming what is missing."""
    from vllm_lb.images import ImageMissing, image_for
    platforms = ([hw.host_platform.value] if hw.host_platform.known
                 else list(hw.accelerator.platforms.value) if hw.accelerator.platforms.known else [])
    problems = []
    for p in platforms:
        try:
            image_for(engine, build, hw.accelerator.key, p)
            return
        except ImageMissing as exc:
            problems.append(str(exc))
    raise ValueError(f"{w}: {'; '.join(problems) or f'{hw.accelerator.key} lists no platform'}")


# ── placement (check 5: runtime state, never a refusal) ──────────────────────────────────────────


NOT_YET = "not available to install yet"


@functools.cache
def pin_problem(engine: str, build: str, accelerator: str, pins_dir: str | Path = PINS_DIR) -> str:
    """Why the image pin of `engine` × `build` × `accelerator` is not complete ("" when it is), in the pin standard's
    own words — deploy/images/build.sh `pin`, the ONE place the standard lives (deploy/tests/test_image_pins.py).
    Read once per process: pins are checkout files."""
    d = Path(pins_dir)
    script = d / "build.sh"
    if not script.is_file():
        return Why(f"the image pins are not in this checkout ({d}: deploy/images/build.sh), so no pin of {engine} "
                   f"build {build} for {accelerator} can be read", "image_pin")
    proc = subprocess.run(["bash", str(script), engine, build, accelerator, "pin"], capture_output=True, text=True,
                          timeout=30, stdin=subprocess.DEVNULL)
    said = (proc.stdout.strip().splitlines() or [""])[-1]
    if proc.returncode == 0 and said == "complete":
        return ""
    if proc.returncode == 0 and said.startswith("incomplete:"):
        return Why(f"its image pin is incomplete — {said[len('incomplete:'):].strip()}", "image_pin")
    return Why(f"its image pin cannot be read — {(proc.stderr.strip() or said or f'build.sh exit {proc.returncode}')}",
               "image_pin")


def unlit(recipe: Recipe, target: Target, *, sources, pins_dir: str | Path = PINS_DIR) -> str:
    """WHY THIS TARGET CANNOT BE PLACED NOW ("" when it can): no tested settings, or "not available to install yet"
    with every reason — the image pin incomplete (or unreadable), a checkpoint role it needs with no source to fetch it
    from. `sources`: the model's catalog.ModelSources. A runtime state the board shows on the tile, never a library
    refusal. A causes.Why: the text, and the kind of its first reason."""
    if target.settings is None:
        return Why(f"no tested settings for {target.boxes} box{'es' if target.boxes > 1 else ''}", "untested")
    hw = _types()[target.type]
    why = []
    pin = pin_problem(recipe.engine_of(target), recipe.build_of(target), hw.accelerator.key, str(pins_dir))
    if pin:
        why.append(pin)
    roles = ["weights", *(["draft"] if recipe.needs_draft() else [])]
    for role in roles:
        if getattr(sources, role) is None:
            why.append(Why(f"no source to fetch its {role} from (sources.{role}: {sources.notes.get(role, '')})",
                           "no_source"))
    if target.variant is not None and sources.variants.get(target.variant) is None:
        why.append(Why(f"no source to fetch its {target.variant} variant from", "no_source"))
    # one sentence of every reason, its kind the first's (causes.py: the cause the operator acts on first)
    return joined(why, prefix=f"{NOT_YET}: ")


# ── the shipped library, read and checked ────────────────────────────────────────────────────────


def _stamp(directory: Path) -> tuple:
    files = [f for f in sorted(directory.glob(f"*/{RECIPE_FILE}"))] + sorted(directory.glob("*.yml"))
    return tuple((str(f.relative_to(directory)), f.stat().st_mtime_ns, f.stat().st_size) for f in files)


@functools.lru_cache(maxsize=8)
def _checked(directory: str, stamp: tuple, models_stamp: tuple) -> Mapping[str, Recipe]:
    from vllm_lb.catalog import _by_model, _library
    recipes = load(directory)
    models = {m["id"]: m for m in _library("models.json", "models") if isinstance(m, dict) and "id" in m}
    measured = _by_model(_library("measurements.json", "measurements"), "measurements.json")
    check_library(recipes, models=models, measured=measured)
    return recipes


def library(directory: str | Path | None = None) -> Mapping[str, Recipe]:
    """The recipes root `directory` (`root()`, LB_RECIPES_ROOT, when None), read and checked against the catalog's
    library (models.json, measurements.json) — re-read whenever a recipe file or those two change."""
    from vllm_lb import catalog
    d = Path(directory) if directory is not None else root()
    if not d.is_dir():
        raise ValueError(f"{d}: no recipes root (a directory of <model-id>/{RECIPE_FILE})")
    _retired(d)
    lib = catalog.LIBRARY_DIR
    models_stamp = tuple((f, (lib / f).stat().st_mtime_ns, (lib / f).stat().st_size)
                         for f in ("models.json", "measurements.json") if (lib / f).exists())
    return _checked(str(d), _stamp(d), models_stamp)
