"""A RECIPE DIRECTORY — one model's recipe as a directory ready to be its own repository (docs/design/recipes.md
"A recipe directory"; the operator, 2026-12-04: "ensure recipe is treated as separate dir (one day repo) with docker
setup and all standard meeting files, so we can easily extract, add new etc.").

    <recipes root>/<model-id>/
      recipe.yml          how it launches and its targets — the one file the gateway launches from (vllm_lb/recipes.py)
      CHANGELOG.md        its history, by hand: a `# Changelog` heading and at least one `## ` entry
      README.md           GENERATED: what it serves, its targets and their settings, how to run and build it, sources
      NOTICE              GENERATED: every checkpoint it fetches and the licence each is published under
                          (library/models.json sources.licenses), and the engine build(s) it runs
      LICENSE             GENERATED (the template's): the recipe files' own licence — this repository's, Apache-2.0
                          (the weights' licences are NOTICE's)
      .gitignore          GENERATED (the template's): the box's own .env
      tests/check.sh      GENERATED (the template's): this module's `check`, run from the gateway's image
    when the recipe NAMES AN ENGINE BUILD (launch.cluster / launch.node) — an image per target that runs it:
      Dockerfile          GENERATED (the template's, byte-equal in every recipe): a COPY/LABEL layer FROM the engine
                          build image the target runs — no weights, no engine steps. A recipe naming no build has
                          none, and its README says why (`FLEET_LAUNCHED` for `launch.fleet: true`, else `NO_BUILD`)
    and, ONLY when the recipe has a one-box target with tested settings (a standalone it can run on one box):
      compose/            GENERATED: the node's compose files, copied byte for byte from deploy/standalone (node.yml,
                          node-gpu.<runtime>.yml, node-mfu.<on|off>.yml, node-engine.<engine>.yml; vllm-mfu/ when on):
                          compose merges them, so no second merge of them is written here
      targets/<t>.env     GENERATED, one per such target: COMPOSE_FILE naming those files, the engine image the
                          Dockerfile is built FROM, and the node-env lines of the target's launch — the gateway's own
                          assembly (fleet.recipe_launch + fleet.launch_lines), never a second one
      .env.example        GENERATED: every per-box value the compose files read that no target file sets (the model
                          drive, the card, the port, the limits), each documented
      tests/smoke.sh      GENERATED (the template's): a running standalone answers /v1/models with its served name and its /metrics pass stats_check

WHY GENERATED AND COMMITTED (lead ruling, S6 design, 2026-12-04): an extracted recipe repository must run without this
package, so what a standalone launch needs is written into the directory; and it must never drift from what the
gateway would launch, so `check` renders every generated file again and refuses one that differs, naming the file and
the command that rewrites it. Only recipe.yml and CHANGELOG.md are written by hand.

WHY THE DIRECTORY IMPORTS NOTHING: nothing in it is code the gateway runs. Its one check is this module, run from the
gateway's image (tests/check.sh) — the validator the gateway itself uses on every recipes root (`check`), so a recipes
repository mounted into a gateway (LB_RECIPES_ROOT) is held to the same standard as the shipped library.

    python -m vllm_lb.recipe_dirs render <model-id>   rewrite the generated files of one recipe
    python -m vllm_lb.recipe_dirs render --all        … of every recipe in the root
    python -m vllm_lb.recipe_dirs new <model-id>      scaffold a recipe directory for a library model
    python -m vllm_lb.recipe_dirs check [<root>]      the library check + the standard, every recipe; exit 1 naming each

The root is LB_RECIPES_ROOT (`render`, `new`) or the argument (`check`, which then reads the catalog through it).
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Mapping

from vllm_lb import recipes

#: The template files every recipe directory carries, as rendered: the template's own file → its path in a recipe.
TEMPLATE_DIR = Path(__file__).resolve().parent / "recipe_template"
TEMPLATE = {"LICENSE": "LICENSE", "gitignore": ".gitignore", "check.sh": "tests/check.sh"}
IMAGE_TEMPLATE = {"Dockerfile": "Dockerfile"}
STANDALONE_TEMPLATE = {"smoke.sh": "tests/smoke.sh"}
#: The node's compose files (deploy/standalone): copied, never rewritten. The gateway image has them at /deploy/standalone.
STANDALONE_DIR = Path(__file__).resolve().parents[2] / "deploy" / "standalone"
#: Written by hand — every other file of the standard set is generated (`render`).
HAND_WRITTEN = (recipes.RECIPE_FILE, "CHANGELOG.md")
#: THE STANDARD FILE SET (docs/design/recipes.md "A recipe directory" lists it; deploy/tests/test_recipes_doc.py holds
#: the doc to these tuples). IMAGE_FILES exist exactly when the recipe names an engine build; STANDALONE_FILES exactly
#: when it has a one-box target with tested settings.
STANDARD_FILES = (recipes.RECIPE_FILE, "CHANGELOG.md", "README.md", "NOTICE", "LICENSE", ".gitignore", "tests/check.sh")
IMAGE_FILES = ("Dockerfile",)
STANDALONE_FILES = (".env.example", "tests/smoke.sh", "compose/", "targets/<target>.env",
                    "targets/<target>.<version>.env")
#: What a README says where there is no standalone: two boxes only (the gateway's cluster control), or no build at all.
CLUSTER_ONLY = ("Its targets run on two boxes, and two boxes run through the gateway's cluster control (tp-rank, which "
                "the gateway starts on both boxes) — a recipe server on the fleet board. There is no standalone compose "
                "here on purpose: it would be a second launch path for the same ranks, beside the one the gateway "
                "runs and checks.")
#: THE ONE EXPLANATION of `launch.fleet: true` in a recipe directory (docs/design/recipes.md states it too).
FLEET_LAUNCHED = ("The fleet file's server entry runs it (`launch.fleet: true`): its image and launch block are the "
                  "fleet's, and this recipe states no launch of its own — so no image and no standalone here.")
NO_BUILD = ("It names no engine build (no launch.cluster, no launch.node), so this recipe has no image of its own and "
            "no standalone.")
#: README.md's sections, in order.
README_SECTIONS = ("What it serves", "Targets", "Run it standalone", "Build the image", "Sources", "Checks")
#: The recipe image a target's standalone runs (`EDGE_NODE_IMAGE`): the Dockerfile's layer, tagged by recipe and target.
IMAGE_PREFIX = "recipe-"
RENDER = "python -m vllm_lb.recipe_dirs render"
#: THE PER-BOX VALUES of a standalone — what the compose files read that a target file does not set: the box's own
#: wiring, documented in the recipe's .env.example. A compose variable in neither is refused at render (never left
#: for compose to find unset on a box).
BOX_VARS = {
    "EDGE_NODE_PROJECT": "the node's compose project name (two nodes on one box are two projects)",
    "EDGE_NODE_NAME": "the node's container name",
    "EDGE_NODE_PUBLISH": "where the node's port 8000 is published, <host address>:<port>",
    "EDGE_NODE_NETWORK": "an existing docker network the node joins (docker network create <name>)",
    "EDGE_MODELS_DIR": "THE MODEL DRIVE: the models store on this box (a local disk, or one drive every box mounts), "
                       "holding each checkpoint at its standard layout hub/models--<org>--<name>/snapshots/<revision>"
                       " — README.md \"Run it standalone\" fetches them there",
    "EDGE_NODE_GPU": "the card the node runs on: its index as the card's runtime numbers it (compose/node-gpu.*.yml)",
    "EDGE_NODE_RENDER_GID": "the render group's id on this box (the card's device files, compose/node-gpu.*.yml)",
    "EDGE_NODE_VIDEO_GID": "the video group's id on this box (the card's device files, compose/node-gpu.*.yml)",
    "EDGE_NODE_MEMORY": "the container's memory limit (no swap), e.g. 100g",
    "EDGE_NODE_CPUS": "the container's CPU limit, e.g. 16",
    "EDGE_NODE_PIDS_LIMIT": "the container's process limit, e.g. 4096",
    "EDGE_NODE_NICE": "the engine's niceness, e.g. 10 (below the box's other services when a cold compile takes every core)",
}
USAGE = ("usage: python -m vllm_lb.recipe_dirs render <model-id> | render --all | new <model-id> | check [<root>] "
         "| table <link prefix>")
_VAR = re.compile(r"(?<!\$)\$\{([A-Z][A-Z0-9_]*)")


class Problem(ValueError):
    """A recipe directory that does not meet the standard — the message names the file and what to do."""


def _require_root(root: Path) -> None:
    """The catalog a render reads (the served name, the checkpoint folders) is assembled from LB_RECIPES_ROOT's recipes:
    rendering another root through it would mix two libraries, so the two must be the same directory — said, never
    silently switched."""
    env = os.environ.get(recipes.ROOT_ENV, "")
    if not env or Path(env).resolve() != Path(root).resolve():
        raise Problem(f"{recipes.ROOT_ENV} is {env or 'unset'}, but the root rendered is {root}: the catalog is read "
                      f"through {recipes.ROOT_ENV} — set it to {root}")


def launches(recipe: recipes.Recipe) -> bool:
    """Does recipe.yml state a launch at all — a serving mode's, a node build, or `launch.fleet`? A scaffold's
    `launch: {}` states none: the recipe is not written yet."""
    return bool(recipe.launch) or recipe.node_build is not None or recipe.fleet_launch


EMPTY_LAUNCH = ("launch is empty: fill it — launch.cluster / launch.node (a build), launch.classic, or launch.fleet: "
                "true when the fleet file's server entry runs it")


def names_build(recipe: recipes.Recipe) -> bool:
    """Does the recipe name an engine build — a cluster launch's or a one-box node's?"""
    return recipe.node_build is not None or recipe.cluster is not None


def image_targets(recipe: recipes.Recipe) -> list[recipes.Target]:
    """The targets a recipe image is built for: each one whose launch runs a build the recipe names (its image the
    matrix's for that build on the target's accelerator: `recipes.image_tag`)."""
    return [t for t in recipe.targets.values() if recipe.build_of(t)]


def standalone_targets(recipe: recipes.Recipe) -> list[recipes.Target]:
    """The targets a recipe directory can run on ONE box by itself: one box, tested settings."""
    return [t for t in recipe.targets.values() if t.boxes == 1 and t.settings is not None]


def _row(model_id: str) -> dict:
    from vllm_lb.catalog import _library
    for m in _library("models.json", "models"):
        if isinstance(m, dict) and m.get("id") == model_id:
            return m
    raise Problem(f"{model_id}: no library/models.json row — a recipe launches a library model")


def _value(fact):
    return fact.get("value") if isinstance(fact, dict) and "value" in fact else fact


def _catalog():
    """The catalog for a deployment that has staged nothing: every sourced model is a STORE model, its folders the
    standard layout a model drive holds (`catalog.store_checkpoint`) — what a standalone mounts at /models."""
    from vllm_lb.catalog import Deployment, ModelCatalog
    cat = ModelCatalog.load(deployment=Deployment(targets={}, checkpoints={}, source="a recipe directory"), roots=[])
    if cat.error:
        raise Problem(cat.error)
    return cat


def _compose_files(launch, quant_method: str | None, runtime: str) -> list[str]:
    from vllm_lb.fleet import mfu_patched
    return ["node.yml", f"node-gpu.{runtime}.yml", f"node-mfu.{'on' if mfu_patched(launch, quant_method) else 'off'}.yml",
            f"node-engine.{launch.engine}.yml"]


def _standalone(recipe: recipes.Recipe, target: recipes.Target) -> tuple[list[str], list[str], str]:
    """A one-box target's (target-file lines, compose files, engine image) — the gateway's own launch of it
    (`fleet.recipe_launch`), its image the recipe image, rendered by `fleet.launch_lines` without the box's card and
    limits (those are .env's)."""
    from vllm_lb.fleet import _model, launch_lines, mfu_quant, recipe_launch
    from vllm_lb.hardware import types
    ref = recipe.model + (f"@{target.variant}" if target.variant else "")
    model = _model(f"{recipe.file} targets.{target.key}", ref, _catalog(), store=True)
    launch, _images, _task, _protocols = recipe_launch(f"{recipe.file}", recipe, target.key, model)
    hw = types()[target.type]
    if not hw.gpu_runtime.known:
        raise Problem(f"{recipe.file}: targets.{target.key}: hardware type {target.type} states no gpu_runtime "
                      f"({hw.gpu_runtime.source}): no compose file attaches its card")
    engine_image = recipes.image_tag(recipe, target)
    files = _compose_files(launch, mfu_quant(model.spec), hw.gpu_runtime.value)
    lines = [f"COMPOSE_FILE={':'.join('compose/' + f for f in files)}",
             f"RECIPE_TARGET={target.key}", f"RECIPE_BUILD={recipe.build_of(target)}",
             f"RECIPE_ENGINE_IMAGE={engine_image}",
             *launch_lines(replace(launch, image=f"{IMAGE_PREFIX}{recipe.base}:{target.key}"),
                           quant_method=mfu_quant(model.spec), gpu_runtime=hw.gpu_runtime.value,
                           platform=recipes.platform_of(target))]
    return lines, files, engine_image


def versions_of(root: str | Path, recipe: recipes.Recipe) -> list[recipes.Recipe]:
    """Every version a recipe directory launches, its own model first (recipes.py VERSIONS); one for a recipe of one."""
    lib = recipes.library(root)
    return [recipe, *(lib[mid] for mid in recipe.versions)]


def target_file(recipe: recipes.Recipe, target_key: str) -> str:
    """The stem of a version's target file: `<target>` for the directory's own model, `<target>.<version>` for another."""
    return f"{target_key}.{recipes.version_slug(recipe.version)}" if recipe.version_of else target_key


def directories(root: str | Path) -> list[str]:
    """The model ids with a recipe DIRECTORY in `root` — a version has none of its own."""
    return [mid for mid, r in recipes.library(root).items() if not r.version_of]


def _env_file(recipe: recipes.Recipe, target: recipes.Target, lines: list[str]) -> str:
    return (f"# THE TARGET {target.key} of {recipe.model}: GENERATED by `{RENDER} {recipe.base}` from recipe.yml through "
            f"the gateway's own\n# launch assembly — do not edit; change recipe.yml and render. Read by compose as the "
            f"second --env-file\n# (README.md \"Run it standalone\"); the box's own values are .env's.\n"
            + "".join(f"{ln}\n" for ln in lines))


def _licence_line(role: str, src, note: str | None, lic) -> str:
    """One checkpoint's NOTICE entry. A licence its own card states: the value and where it was read. An INHERITED one
    (catalog.License.inherited_from): the chain, so the NOTICE never claims for the card a licence it does not state —
    the value is the base model's, and the evidence follows on its own line."""
    where = f"{src.repo} @ {src.revision} ({src.hub})" if src is not None else f"no published source — {note}"
    if lic.inherited_from is None:
        return f"- {role}: {where}\n  licence: {lic.value} — {lic.source}\n"
    own = (f"the model card states no licence ({src.repo}@{src.revision})" if src is not None else
           "no published model card holds these weights")
    return (f"- {role}: {where}\n  licence: {own}; its base model {lic.inherited_from} is {lic.value}\n"
            f"  read: {lic.source}\n")


def _notice(recipe: recipes.Recipe, versions: list[recipes.Recipe]) -> str:
    from vllm_lb.catalog import model_sources
    from vllm_lb.images import build_of
    out = [f"{recipe.model} — a catflops_fleet recipe directory. GENERATED by `{RENDER} {recipe.model}` from\n"
           f"library/models.json (sources, sources.licenses) and the image matrix — do not edit.\n\n"
           f"This directory holds no weights and no engine. A launch of it fetches the checkpoints below, each under\n"
           f"the licence it is published under, and runs the engine build(s) below.\n\nCHECKPOINTS\n"]
    for v in versions:
        s = model_sources(_row(v.model))
        if len(versions) > 1:
            out.append(f"\nversion {v.version} ({v.model})\n")
        for role, src in s.roles().items():
            if role in s.licenses:
                out.append(_licence_line(role, src, s.notes.get(role), s.licenses[role]))
    builds = []
    if recipe.node_build is not None:
        builds.append((recipe.node_engine, recipe.node_build))
    if recipe.cluster is not None:
        builds.append((recipe.cluster_engine, str(recipe.cluster.get("build", ""))))
    out.append("\nENGINE BUILDS\n")
    if not builds:
        out.append("- none: no launch of it is a recipe's (a fleet file launches it)\n")
    for engine, build in dict.fromkeys(builds):
        out.append(f"- {engine} build {build}: {build_of(engine, build).source}\n")
    return "".join(out)


def _table(rows: list[list[str]]) -> str:
    head, *body = rows
    return "".join([f"| {' | '.join(head)} |\n", f"|{'|'.join('---' for _ in head)}|\n",
                    *(f"| {' | '.join(r)} |\n" for r in body)])


def _readme(recipe: recipes.Recipe, standalone: Mapping[str, tuple[list[str], list[str], str]],
            versions: list[recipes.Recipe]) -> str:
    from vllm_lb.catalog import model_sources
    row = _row(recipe.model)
    out = [f"# {row.get('label', recipe.model)} — recipe `{recipe.model}`\n\n"
           f"GENERATED by `{RENDER} {recipe.model}` from recipe.yml and the gateway's library — do not edit; change "
           f"recipe.yml (or the library) and render. The standard is catflops_fleet docs/design/recipes.md.\n\n"]
    out.append("## What it serves\n\n")
    out.append(_table([["fact", "value"],
                       ["model id", f"`{recipe.model}`"], ["served name", f"`{row.get('served_name')}`"],
                       ["task", str(_value(row.get("task")))], ["family", str(row.get("family"))],
                       ["format · quant", f"{_value(row.get('format'))} · {_value(row.get('quant_format'))}"],
                       ["size", f"{row.get('size_gib')} GiB"],
                       ["one-box engine", f"{recipe.node_engine or '—'} build {recipe.node_build or '—'}"],
                       ["cluster engine", (f"{recipe.cluster_engine} build {recipe.cluster.get('build')}"
                                           if recipe.cluster is not None else "—")]]))
    if len(versions) > 1:
        # ONE LAUNCH, SEVERAL WEIGHTS (recipes.py VERSIONS): what differs, and nothing else
        rows = [["version", "file", "model id", "served name", "size"]]
        for v in versions:
            own = _row(v.model)
            rows.append([str(v.version), f"`{recipes.weights_file(own)}`", f"`{v.model}`", f"`{own.get('served_name')}`",
                         f"{own.get('size_gib')} GiB"])
        out.append("\nVersions, each launched at the settings below:\n\n" + _table(rows))
    out.append("\n## Targets\n\n")
    rows = [["target", "boxes × cards", "link", "settings", "estimated", "standalone"]]
    for t in recipe.targets.values():
        settings = ("none tested" if t.settings is None else
                    ", ".join(f"{k}={v}" for k, v in t.settings.items() if v is not None))
        envs = [f"`targets/{stem}.env`" for stem in (target_file(v, t.key) for v in versions) if stem in standalone]
        rows.append([f"`{t.key}`", f"{t.boxes} × {t.cards_per_box} {t.type}", ", ".join(t.link or ()) or "—",
                     settings, str(t.estimated).lower(), "<br>".join(envs) or "—"])
    out.append(_table(rows) if recipe.targets else "No targets: no launch of it is placed by the board.\n")
    out.append("\n## Run it standalone\n\n")
    if recipe.fleet_launch:
        out.append(FLEET_LAUNCHED + "\n")
    elif not names_build(recipe):
        out.append(NO_BUILD + "\n")
    elif not standalone:
        out.append(CLUSTER_ONLY + "\n" if all(t.boxes > 1 for t in recipe.targets.values()) else
                   "No one-box target with tested settings, so no standalone: start it through the gateway (a recipe "
                   "server on the fleet board).\n")
    else:
        out.append("1. `docker network create <name>` (or name an existing one) and copy `.env.example` to `.env`; fill "
                   "every value (the box's own wiring).\n"
                   "2. Put the checkpoints on the model drive (`EDGE_MODELS_DIR`) at their standard layout:\n\n")
        for v in versions:
            said = f"{v.version} " if len(versions) > 1 else ""
            for role, src in model_sources(_row(v.model)).roles().items():
                if src is None or not (role == "weights" or (role == "draft" and recipe.needs_draft())):
                    continue
                out.append(f"   - {said}{role}: `HF_HUB_CACHE=$EDGE_MODELS_DIR/hub hf download {src.repo} --revision "
                           f"{src.revision}` → `{src.hub_path}`\n")
        out.append("\n3. Build the image (below), then start it:\n\n")
        for key in standalone:
            out.append(f"   `docker compose --env-file .env --env-file targets/{key}.env up -d node`\n")
        out.append("\n4. `RECIPE_URL=http://<box>:<port> RECIPE_TARGET=<target> FLEET_LB_IMAGE=<gateway image> tests/smoke.sh` — its served name, then the inference stats the panel reads (`python -m vllm_lb.stats_check`)\n")
    out.append("\n## Build the image\n\n")
    if not names_build(recipe):
        out.append("No image (\"Run it standalone\" says why).\n")
    else:
        out.append("A COPY/LABEL layer FROM the engine build image (catflops_fleet `deploy/images/build.sh <engine> "
                   "<build> <accelerator>` builds it); no weights, no engine steps, nothing run — it builds on any CPU. "
                   "Per target:\n\n")
        for t in image_targets(recipe):
            out.append(f"- `{t.key}`: `docker build --build-arg ENGINE_IMAGE={recipes.image_tag(recipe, t)} --build-arg "
                       f"RECIPE_ID={recipe.model} --build-arg RECIPE_TARGET={t.key} --build-arg "
                       f"RECIPE_BUILD={recipe.build_of(t)} --platform {recipes.platform_of(t)} -t "
                       f"{IMAGE_PREFIX}{recipe.model}:{t.key} .`\n")
    out.append("\n## Sources\n\n")
    for t in recipe.targets.values():
        if isinstance(t.source, Mapping):
            for knobs, text in t.source.items():
                out.append(f"- `{t.key}` {knobs}: {text}\n")
        else:
            out.append(f"- `{t.key}`: {t.source}\n")
    out.append("- checkpoints and their licences: NOTICE\n")
    out.append("\n## Checks\n\n`FLEET_LB_IMAGE=<the gateway image> tests/check.sh` — the gateway's own validator: the "
               "library check of recipe.yml, the standard file set, and every generated file equal to its render.\n")
    return "".join(out)


def _env_example(recipe: recipes.Recipe, standalone: Mapping[str, tuple[list[str], list[str], str]]) -> str:
    needed: dict[str, None] = {}
    set_by_target: set[str] = set()
    for lines, files, _ in standalone.values():
        set_by_target |= {ln.split("=", 1)[0] for ln in lines}
        for f in files:
            for v in _VAR.findall((STANDALONE_DIR / f).read_text(encoding="utf-8")):
                needed.setdefault(v)
    box = [v for v in needed if v not in set_by_target]
    unknown = [v for v in box if v not in BOX_VARS]
    if unknown:
        raise Problem(f"{recipe.file}: the compose files read {', '.join(unknown)}, which no target file sets and "
                      f"vllm_lb/recipe_dirs.py BOX_VARS does not document — add it there")
    out = [f"# THE BOX'S OWN VALUES for a standalone of {recipe.model}: GENERATED by `{RENDER} {recipe.model}` — copy "
           f"to .env (gitignored)\n# and fill every line; compose refuses to start with one unset. The target's launch is "
           f"targets/<target>.env's.\n"]
    for v in box:
        out.append(f"\n# {BOX_VARS[v]}\n{v}=\n")
    return "".join(out)


def render(root: str | Path, model_id: str) -> dict[str, str]:
    """EVERY GENERATED FILE of one recipe directory: its path in the directory → its text. Reads the checked library
    of `root` (which must be LB_RECIPES_ROOT: `_require_root`)."""
    root = Path(root)
    _require_root(root)
    recipe = recipes.library(root).get(model_id)
    if recipe is None:
        raise Problem(f"{model_id}: no recipe directory in {root}")
    if recipe.version_of:
        raise Problem(f"{model_id}: a version of {recipe.base}, with no directory of its own — render {recipe.base}")
    versions = versions_of(root, recipe)
    if names_build(recipe) and not image_targets(recipe):
        build = recipe.node_build or str((recipe.cluster or {}).get("build", ""))
        raise Problem(f"{recipe.file}: names the build {build} but no target to build its image for (a target's "
                      f"hardware type picks the engine image) — add the target it runs on")
    started = {target_file(v, t.key): (v, t) for v in versions for t in standalone_targets(v)}
    standalone = {stem: _standalone(v, t) for stem, (v, t) in started.items()}
    out = {"README.md": _readme(recipe, standalone, versions), "NOTICE": _notice(recipe, versions)}
    for src, dest in TEMPLATE.items():
        out[dest] = (TEMPLATE_DIR / src).read_text(encoding="utf-8")
    if names_build(recipe):
        for src, dest in IMAGE_TEMPLATE.items():
            out[dest] = (TEMPLATE_DIR / src).read_text(encoding="utf-8")
    if standalone:
        for src, dest in STANDALONE_TEMPLATE.items():
            out[dest] = (TEMPLATE_DIR / src).read_text(encoding="utf-8")
        out[".env.example"] = _env_example(recipe, standalone)
        for key, (lines, files, _) in standalone.items():
            out[f"targets/{key}.env"] = _env_file(*started[key], lines)
            for f in files:
                out[f"compose/{f}"] = (STANDALONE_DIR / f).read_text(encoding="utf-8")
                if f == "node-mfu.on.yml":
                    for p in sorted((STANDALONE_DIR / "vllm-mfu").rglob("*")):
                        if p.is_file():
                            out[f"compose/vllm-mfu/{p.relative_to(STANDALONE_DIR / 'vllm-mfu')}"] = p.read_text("utf-8")
    return out


_EXECUTABLE = ("tests/check.sh", "tests/smoke.sh")


def symlinks(directory: Path) -> list[str]:
    """Every symlink in a recipe directory (the directory itself as "" when it is one), relative — walked without
    following any: a recipe directory holds files, and a link would carry a write or an unlink outside it."""
    if directory.is_symlink():
        return [""]
    out = []
    for dirpath, dirnames, filenames in os.walk(directory, followlinks=False):
        for name in [*dirnames, *filenames]:
            p = Path(dirpath) / name
            if p.is_symlink():
                out.append(p.relative_to(directory).as_posix())
    return sorted(out)


def _no_links(root: Path, model_id: str) -> None:
    links = symlinks(Path(root) / model_id)
    if links:
        raise Problem(f"{recipes.label(Path(root), model_id, '')}{links[0]}: a symlink — a recipe directory holds "
                      f"files, never links; nothing is written through it")


def files_of(directory: Path) -> set[str]:
    """Every file in a recipe directory, relative, `/`-separated."""
    return {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}


def write(root: str | Path, model_id: str) -> list[str]:
    """Rewrite one recipe directory's generated files (`render`) and remove a generated file no longer rendered (a
    target that lost its settings). Returns the paths written."""
    d = Path(root) / model_id
    _no_links(root, model_id)
    rendered = render(root, model_id)
    for stale in sorted(files_of(d) - set(rendered) - set(HAND_WRITTEN)):
        (d / stale).unlink()
    for rel, text in rendered.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        if rel in _EXECUTABLE:
            p.chmod(0o755)
    for sub in sorted((p for p in d.rglob("*") if p.is_dir()), reverse=True):
        if not any(sub.iterdir()):
            sub.rmdir()
    return sorted(rendered)


_CHANGELOG_HEAD = re.compile(r"\A# Changelog\n")
_CHANGELOG_ENTRY = re.compile(r"^## \S", re.M)


def problems(root: str | Path, model_id: str) -> list[str]:
    """Why one recipe directory does not meet the standard ([] when it does): a missing or unknown file, a generated
    file that differs from its render, an executable that is not, a CHANGELOG without its heading or an entry."""
    d = Path(root) / model_id
    label = recipes.label(Path(root), model_id, "")
    links = symlinks(d)
    if links:
        return [f"{label}{link}: a symlink — a recipe directory holds files, never links" for link in links]
    rendered = render(root, model_id)
    out = [] if launches(recipes.library(root)[model_id]) else [f"{label}{recipes.RECIPE_FILE}: {EMPTY_LAUNCH}"]
    expected = set(rendered) | set(HAND_WRITTEN)
    have = files_of(d)
    out += [f"{label}{f}: missing — a file of the standard set (docs/design/recipes.md; `{RENDER} {model_id}` writes "
           f"the generated ones)" for f in sorted(expected - have)]
    out += [f"{label}{f}: not a file of the standard set — remove it (docs/design/recipes.md \"A recipe directory\")"
            for f in sorted(have - expected)]
    for rel in sorted(set(rendered) & have):
        if (d / rel).read_text(encoding="utf-8") != rendered[rel]:
            out.append(f"{label}{rel}: differs from its render — it is generated: change recipe.yml or the library and "
                       f"run `{RENDER} {model_id}`")
        if rel in _EXECUTABLE and not os.access(d / rel, os.X_OK):
            out.append(f"{label}{rel}: not executable (chmod +x)")
    if "CHANGELOG.md" in have:
        text = (d / "CHANGELOG.md").read_text(encoding="utf-8")
        if not _CHANGELOG_HEAD.match(text) or not _CHANGELOG_ENTRY.search(text):
            out.append(f"{label}CHANGELOG.md: starts with `# Changelog` and holds at least one `## ` entry")
    return out


def check(root: str | Path) -> list[str]:
    """THE STANDARD OVER A RECIPES ROOT: the library check of every recipe (recipes.library: a refusal raises), then
    every directory's `problems`."""
    root = Path(root)
    return [p for mid in directories(root) for p in problems(root, mid)]


def scaffold(root: str | Path, model_id: str, today: str) -> Path:
    """A NEW RECIPE DIRECTORY for a library model: a recipe.yml stating every key (an empty launch, no targets —
    `check` refuses it, naming `launch is empty: fill it`, until its launch is written), a CHANGELOG with its first
    entry, and the generated files. Refused for a model the library does not have or a directory that exists."""
    root = Path(root)
    _require_root(root)
    d = root / model_id
    if d.exists():
        raise Problem(f"{recipes.label(root, model_id, '')}: exists — a new recipe gets a directory of its own")
    row = _row(model_id)
    stem = re.sub(r"[^a-z0-9-]", "-", model_id.lower())[:40].strip("-")
    d.mkdir()
    (d / recipes.RECIPE_FILE).write_text(
        f"# THE RECIPE for {model_id} (vllm_lb/recipes.py; docs/design/recipes.md). Every key is required: state the\n"
        f"# launch (launch.cluster / launch.node, or launch.fleet: true when the fleet file's server entry runs it)\n"
        f"# and a target per hardware shape, each knob with its source. `check` refuses the empty launch below until\n"
        f"# then.\n"
        f"model: {model_id}\nname: {stem}\nversion: null\nversions: {{}}\nnode_engine: null\nnode_draft_checkpoint: false\nlaunch: {{}}\n"
        f"overrides: {{}}\ntargets: {{}}\n", encoding="utf-8")
    (d / "CHANGELOG.md").write_text(f"# Changelog\n\n## {today}\n\n- The recipe directory of {row['id']}, "
                                    f"scaffolded (`python -m vllm_lb.recipe_dirs new`).\n", encoding="utf-8")
    write(root, model_id)
    return d


def _launch_of(recipe: recipes.Recipe) -> str:
    """How a recipe with no target launches: the fleet file's server entry, or a serving mode of its own."""
    if recipe.fleet_launch:
        return "the fleet file's server entry (`launch.fleet`)"
    return ", ".join(f"{mode} launch, `{(p or {}).get('build', '—')}`" for mode, p in recipe.launch.items()) or "—"


def supported(root: str | Path, link: str) -> str:
    """THE SUPPORTED-RECIPES TABLE (markdown): one row per recipe of the library at `root` — its directory (linked as
    `<link><model-id>/README.md`), the model, its task, and per target the engine and build it runs and whether its
    settings are measured or an estimate (a recipe with no target: how it launches). The repository README holds this
    render between its supported-recipes markers (`python -m vllm_lb.recipe_dirs table <link>` prints it)."""
    rows = [["recipe", "model", "task", "targets: shape · engine · build · settings"]]
    for model_id, recipe in sorted(recipes.library(root).items()):
        if recipe.version_of:
            continue
        row = _row(model_id)
        named = [f"{v.version}: `{recipes.weights_file(_row(v.model))}`" for v in versions_of(root, recipe) if v.version]
        shapes = [f"`{t.key}` · not tested" if t.settings is None else
                  f"`{t.key}` · {recipe.engine_of(t) or '—'} `{recipe.build_of(t) or '—'}` · "
                  f"{'estimated' if t.estimated else 'measured'}"
                  for t in recipe.targets.values()]
        rows.append([f"[`{model_id}`]({link}{model_id}/README.md)", "<br>".join([str(row.get("label", model_id)), *named]),
                     str(_value(row.get("task"))), "<br>".join(shapes) or _launch_of(recipe)])
    return _table(rows)


#: The gateway's exit for a configuration it cannot run with (EX_CONFIG; vllm_lb/__main__.py): the CLI refuses a
#: missing LB_RECIPES_ROOT the same way.
EX_CONFIG = 78


def main(argv: list[str]) -> int:
    import datetime
    needs_root = (argv[:1] == ["check"] and len(argv) == 1) or (len(argv) == 2 and argv[0] in ("render", "new", "table"))
    if needs_root:
        try:
            recipes.root()
        except ValueError as exc:
            print(f"recipe_dirs: refused: {exc}", file=sys.stderr)
            return EX_CONFIG
    if len(argv) == 2 and argv[0] == "table":
        print(supported(recipes.root(), argv[1]), end="")
        return 0
    if len(argv) >= 1 and argv[0] == "check":
        root = Path(argv[1]) if len(argv) > 1 else recipes.root()
        os.environ[recipes.ROOT_ENV] = str(root)          # the catalog reads the root it checks (_require_root)
        try:
            found = check(root)
        except ValueError as exc:
            print(f"recipe_dirs: refused: {exc}", file=sys.stderr)
            return 1
        for p in found:
            print(p, file=sys.stderr)
        print(f"recipe_dirs: {root}: {'ok' if not found else f'{len(found)} problem(s)'}")
        return 1 if found else 0
    # A refusal (an unknown model, a recipe the library check refuses, a directory that exists) is one line, as
    # `check`'s is — never a traceback.
    try:
        if len(argv) == 2 and argv[0] == "render":
            root = recipes.root()
            ids = directories(root) if argv[1] == "--all" else [argv[1]]
            for mid in ids:
                print(f"{mid}: {', '.join(write(root, mid))}")
            return 0
        if len(argv) == 2 and argv[0] == "new":
            d = scaffold(recipes.root(), argv[1], datetime.date.today().isoformat())
            print(f"{d}: scaffolded — write its launch and targets in recipe.yml, then `{RENDER} {argv[1]}`")
            return 0
    except ValueError as exc:
        print(f"recipe_dirs: refused: {exc}", file=sys.stderr)
        return 1
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
