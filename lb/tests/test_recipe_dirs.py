"""A RECIPE DIRECTORY (vllm_lb/recipe_dirs.py; docs/design/recipes.md "A recipe directory"): every recipe is a
directory ready to be its own repository — recipe.yml and CHANGELOG.md by hand, the rest of the standard set generated
from them and the library, committed, and held equal to its render.

What this pins:
  * every shipped recipe directory meets the standard (`check`): exactly the standard files, every generated one equal
    to its render, the CHANGELOG with its heading and an entry;
  * the standalone files (Dockerfile, compose/, targets/, .env.example, tests/smoke.sh) exist exactly when a one-box
    target has tested settings;
  * a target file is the gateway's own launch of that target (fleet.recipe_launch + fleet.launch_lines), never a second
    assembly, and its compose files are deploy/standalone's byte for byte;
  * a hand edit, a stray file, a missing file are each refused naming the file;
  * `new` scaffolds a directory that passes once its recipe.yml is written.
"""
from __future__ import annotations

import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from vllm_lb import recipe_dirs, recipes
from vllm_lb.catalog import LIBRARY_DIR

ROOT = LIBRARY_DIR / "recipes"
TF27 = "qwen3.8-27b-tensorfold-nvfp4"
HIBRID = "qwen3.8-flash-next-hibrid48"


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    """A copy of the shipped recipes root, made LB_RECIPES_ROOT."""
    r = tmp_path / "recipes"
    shutil.copytree(ROOT, r)
    monkeypatch.setenv("LB_RECIPES_ROOT", str(r))
    return r


def test_every_shipped_recipe_directory_meets_the_standard():
    assert recipe_dirs.check(ROOT) == []


def test_the_standalone_files_exist_exactly_where_a_one_box_target_has_tested_settings():
    for mid, recipe in recipes.library(ROOT).items():
        if recipe.version_of:
            continue                                    # a version has no directory of its own
        files = recipe_dirs.files_of(ROOT / mid)
        runnable = recipe_dirs.standalone_targets(recipe)
        assert (".env.example" in files) == bool(runnable), mid
        assert {f for f in files if f.startswith("targets/")} == {
            f"targets/{recipe_dirs.target_file(v, t.key)}.env" for v in recipe_dirs.versions_of(ROOT, recipe) for t in runnable}, mid
        assert {"README.md", "NOTICE", "LICENSE", "CHANGELOG.md", ".gitignore", "tests/check.sh"} <= files, mid
    assert [t.key for t in recipe_dirs.standalone_targets(recipes.library(ROOT)[TF27])] == ["1x-gb10"]
    # an untested one-box target (settings: null) is no standalone
    assert recipe_dirs.standalone_targets(recipes.library(ROOT)["qwen3.8-27b-nvidia-nvfp4"]) == []


def test_every_recipe_naming_an_engine_build_has_an_image_and_only_one_naming_none_lacks_it():
    """The operator: "wrap each server to docker images called recipes". A recipe that names a build (launch.cluster
    or launch.node) has the Dockerfile and an image per target that runs that build; one naming no build (a fleet
    file's launch block names its image) has none, and its README says why — that case and no other."""
    with_image = without = 0
    for mid, recipe in recipes.library(ROOT).items():
        if recipe.version_of:
            continue                                    # a version has no directory of its own
        files = recipe_dirs.files_of(ROOT / mid)
        readme = (ROOT / mid / "README.md").read_text()
        names_build = recipe.node_build is not None or recipe.cluster is not None
        assert ("Dockerfile" in files) == names_build, mid
        if names_build:
            with_image += 1
            for t in recipe_dirs.image_targets(recipe):
                assert f"--build-arg ENGINE_IMAGE={recipes.image_tag(recipe, t)} " in readme, (mid, t.key)
        else:
            without += 1
            # the one explanation of `launch.fleet: true` is the README template's (and docs/design/recipes.md)
            assert (recipe_dirs.FLEET_LAUNCHED in readme) == recipe.fleet_launch, mid
            assert (recipe_dirs.NO_BUILD in readme) == (not recipe.fleet_launch), mid
    assert (with_image, without) == (13, 7)


def test_a_two_box_only_recipe_says_why_it_has_no_standalone():
    readme = (ROOT / HIBRID / "README.md").read_text()
    assert recipe_dirs.CLUSTER_ONLY in readme and "Dockerfile" in recipe_dirs.files_of(ROOT / HIBRID)


def test_a_recipe_naming_a_build_with_no_target_to_build_it_for_is_refused(root):
    import yaml
    f = root / HIBRID / "recipe.yml"
    doc = yaml.safe_load(f.read_text())
    doc["targets"] = {}
    f.write_text(yaml.safe_dump(doc, sort_keys=False, width=10 ** 6))
    with pytest.raises(recipe_dirs.Problem, match="names the build fleet but no target"):
        recipe_dirs.render(root, HIBRID)


def test_every_recipe_carries_the_repositorys_licence_as_its_own():
    for mid in recipe_dirs.directories(ROOT):
        assert (ROOT / mid / "LICENSE").read_text() == (recipe_dirs.TEMPLATE_DIR / "LICENSE").read_text(), mid
    assert "Apache License" in (recipe_dirs.TEMPLATE_DIR / "LICENSE").read_text()


def test_a_check_script_that_is_not_executable_is_reported(root):
    (root / TF27 / "tests" / "check.sh").chmod(0o644)
    assert recipe_dirs.check(root) == [f"recipes/{TF27}/tests/check.sh: not executable (chmod +x)"]


def test_a_target_file_is_the_gateways_own_launch_of_that_target():
    from vllm_lb.fleet import _model, launch_lines, recipe_launch
    recipe = recipes.library(ROOT)[TF27]
    target = recipe.targets["1x-gb10"]
    model = _model("t", TF27, recipe_dirs._catalog(), store=True)
    launch = recipe_launch("t", recipe, "1x-gb10", model)[0]
    expected = launch_lines(replace(launch, image=f"recipe-{TF27}:1x-gb10"), quant_method=model.spec.quant_method,
                            gpu_runtime="nvidia", platform="linux/arm64")
    lines = [ln for ln in (ROOT / TF27 / "targets" / "1x-gb10.env").read_text().splitlines()
             if ln and not ln.startswith("#")]
    assert lines[4:] == expected
    env = dict(ln.split("=", 1) for ln in lines)
    assert env["RECIPE_ENGINE_IMAGE"] == recipes.image_tag(recipe, target)
    assert env["EDGE_NODE_MODEL"] == "hub/models--nvidia--Qwen3.8-27B-NVFP4/snapshots/482ca0f3832238542f8f5295dde86b5f22711d80"
    assert env["EDGE_NODE_KV_POOL_GIB"] == "54" and env["EDGE_NODE_ENGINE"] == "tensorfold"
    assert "EDGE_NODE_GPU" not in env and "EDGE_NODE_MEMORY" not in env, "the card and the limits are the box's (.env)"
    assert env["COMPOSE_FILE"] == ("compose/node.yml:compose/node-gpu.nvidia.yml:compose/node-mfu.off.yml:"
                                   "compose/node-engine.tensorfold.yml")


def test_the_compose_files_are_deploy_standalones_byte_for_byte_and_every_value_they_read_is_set_or_documented():
    d = ROOT / TF27
    env = dict(ln.split("=", 1) for ln in (d / "targets" / "1x-gb10.env").read_text().splitlines()
               if ln and not ln.startswith("#"))
    box = {ln.split("=", 1)[0] for ln in (d / ".env.example").read_text().splitlines()
           if ln and not ln.startswith("#")}
    for f in env["COMPOSE_FILE"].split(":"):
        text = (d / f).read_text()
        assert text == (recipe_dirs.STANDALONE_DIR / Path(f).name).read_text(), f
        for var in re.findall(r"(?<!\$)\$\{([A-Z][A-Z0-9_]*)", text):
            assert var in env or var in box, (f, var)
    assert not box & set(env), "one place per value: a target file's value is not asked of the box again"


def test_the_dockerfile_is_the_template_byte_for_byte_and_copies_no_weights():
    text = (ROOT / TF27 / "Dockerfile").read_text()
    assert text == (recipe_dirs.TEMPLATE_DIR / "Dockerfile").read_text()
    instructions = [ln.split()[0] for ln in text.splitlines() if ln and not ln.startswith("#") and not ln.startswith(" ")]
    assert set(instructions) <= {"ARG", "FROM", "LABEL", "COPY"}, "COPY and LABEL only: nothing runs in the engine image"
    assert "FROM ${ENGINE_IMAGE:?}" in text and "/models" not in [ln.split()[-1] for ln in text.splitlines()
                                                                 if ln.startswith("COPY")]


def test_the_notice_names_every_checkpoint_and_its_licence():
    from vllm_lb.catalog import library_sources
    for mid, s in library_sources().items():
        # a version's checkpoints are in the NOTICE of the recipe that launches it
        text = (ROOT / recipes.library(ROOT)[mid].base / "NOTICE").read_text()
        for role, lic in s.licenses.items():
            src = s.roles()[role]
            assert f"- {role}: " in text and lic.value in text, (mid, role)
            if src is not None:
                assert f"{src.repo} @ {src.revision}" in text, (mid, role)


def test_the_readme_has_the_standard_sections_in_order():
    for mid in recipe_dirs.directories(ROOT):
        heads = re.findall(r"^## (.+)$", (ROOT / mid / "README.md").read_text(), re.M)
        assert tuple(heads) == recipe_dirs.README_SECTIONS, mid


def test_a_hand_edit_of_a_generated_file_is_refused_naming_it_and_the_render(root):
    f = root / TF27 / "targets" / "1x-gb10.env"
    f.write_text(f.read_text().replace("EDGE_NODE_MAX_NUM_SEQS=8", "EDGE_NODE_MAX_NUM_SEQS=12"))
    found = recipe_dirs.check(root)
    assert found == [f"recipes/{TF27}/targets/1x-gb10.env: differs from its render — it is generated: change "
                     f"recipe.yml or the library and run `python -m vllm_lb.recipe_dirs render {TF27}`"]
    recipe_dirs.write(root, TF27)
    assert recipe_dirs.check(root) == []


def test_a_stray_file_a_missing_file_and_a_changelog_without_an_entry_are_each_refused(root):
    (root / HIBRID / "notes.txt").write_text("x")
    (root / HIBRID / "NOTICE").unlink()
    (root / TF27 / "CHANGELOG.md").write_text("# Changelog\n\nnothing yet\n")
    found = "\n".join(recipe_dirs.check(root))
    assert f"recipes/{HIBRID}/notes.txt: not a file of the standard set" in found
    assert f"recipes/{HIBRID}/NOTICE: missing" in found
    assert f"recipes/{TF27}/CHANGELOG.md: starts with `# Changelog` and holds at least one `## ` entry" in found


def test_a_recipe_naming_no_build_holding_a_dockerfile_is_refused(root):
    shutil.copy(root / TF27 / "Dockerfile", root / "mai-ui-2b" / "Dockerfile")
    assert recipe_dirs.check(root) == ["recipes/mai-ui-2b/Dockerfile: not a file of the standard set — remove it "
                                       "(docs/design/recipes.md \"A recipe directory\")"]


def test_a_target_losing_its_settings_drops_its_standalone_files_on_render(root):
    f = root / TF27 / "recipe.yml"
    import yaml
    doc = yaml.safe_load(f.read_text())
    doc["targets"]["1x-gb10"].update(settings=None, source="nothing tested on one box yet")
    f.write_text(yaml.safe_dump(doc, sort_keys=False, width=10 ** 6))
    assert any("not a file of the standard set" in p for p in recipe_dirs.check(root))
    recipe_dirs.write(root, TF27)
    assert recipe_dirs.check(root) == []
    assert recipe_dirs.files_of(root / TF27) == {"recipe.yml", "CHANGELOG.md", "README.md", "NOTICE", "LICENSE",
                                                 ".gitignore", "tests/check.sh", "Dockerfile"}


def test_render_refuses_a_root_that_is_not_the_one_the_catalog_reads(root, tmp_path, monkeypatch):
    monkeypatch.setenv("LB_RECIPES_ROOT", str(ROOT))
    with pytest.raises(recipe_dirs.Problem, match="set it to"):
        recipe_dirs.render(root, TF27)


def test_new_scaffolds_a_directory_check_refuses_naming_what_to_fill_and_passes_once_its_recipe_is_written(root):
    """A scaffold's `launch: {}` launches nothing: `check` refuses it naming recipe.yml and what to write, and the same
    directory passes once its launch is written (and re-rendered)."""
    written = (root / TF27 / "recipe.yml").read_text()
    shutil.rmtree(root / TF27)
    d = recipe_dirs.scaffold(root, TF27, "2026-12-04")
    assert recipes.library(root)[TF27].targets == {}, "a scaffold launches nothing until its recipe is written"
    assert recipe_dirs.check(root) == [
        f"recipes/{TF27}/recipe.yml: launch is empty: fill it — launch.cluster / launch.node (a build), launch.classic, "
        f"or launch.fleet: true when the fleet file's server entry runs it"]
    (d / "recipe.yml").write_text(written)
    recipe_dirs.write(root, TF27)
    assert recipe_dirs.check(root) == []
    assert "Dockerfile" in recipe_dirs.files_of(d)


def test_no_shipped_recipe_has_an_empty_launch_and_the_fleet_launched_six_state_fleet_true():
    lib = recipes.library(ROOT)
    assert [m for m, r in lib.items() if not recipe_dirs.launches(r)] == []
    fleet = sorted(m for m, r in lib.items() if r.fleet_launch)
    assert fleet == ["faster-whisper-large-v3", "faster-whisper-large-v3-turbo",
                     "mai-ui-2b", "parakeet-tdt-0.6b-v3", "qwen3.8-27b-tensorfold-mlx", "whisper-large-v3-turbo"]
    assert all(not recipe_dirs.names_build(lib[m]) for m in fleet)


def test_new_refuses_a_model_the_library_does_not_have_and_a_directory_that_exists(root):
    with pytest.raises(recipe_dirs.Problem, match="no library/models.json row"):
        recipe_dirs.scaffold(root, "no-such-model", "2026-12-04")
    with pytest.raises(recipe_dirs.Problem, match="exists"):
        recipe_dirs.scaffold(root, TF27, "2026-12-04")


def test_the_cli_check_reads_a_root_of_one_recipe_as_an_extracted_repository_is_checked(tmp_path, monkeypatch):
    """tests/check.sh mounts the recipe directory as /recipes/<model-id> in the gateway image and runs `check /recipes`:
    a root holding that one recipe."""
    one = tmp_path / "recipes"
    shutil.copytree(ROOT / TF27, one / TF27)
    monkeypatch.delenv("LB_RECIPES_ROOT")
    assert recipe_dirs.main(["check", str(one)]) == 0
    (one / TF27 / "README.md").write_text("mine\n")
    assert recipe_dirs.main(["check", str(one)]) == 1


@pytest.mark.parametrize("field, value", [("served_name", "Qwen/x\nEDGE_NODE_IMAGE=evil:1"), ("image", "a:1\rb"),
                                          ("draft", "hub/d\n"), ("checkpoint", "hub/x\nCOMPOSE_FILE=y")])
def test_no_node_env_line_can_carry_a_line_break(field, value):
    """Defence in depth: whatever path built the launch, the one renderer of node-env lines (fleet.launch_lines, behind
    node_env and every target file) refuses a value holding CR or LF — it would add lines to the env file."""
    from vllm_lb.fleet import _model, launch_lines, recipe_launch
    recipe = recipes.library(ROOT)[TF27]
    launch = recipe_launch("t", recipe, "1x-gb10", _model("t", TF27, recipe_dirs._catalog(), store=True))[0]
    with pytest.raises(ValueError, match="line break"):
        launch_lines(replace(launch, **{field: value}), quant_method=None, gpu_runtime="nvidia", platform="linux/arm64")


def test_a_symlink_inside_a_recipe_directory_is_refused_by_check_and_never_followed_by_a_write(root, tmp_path):
    """A recipe directory is files: a symlink (tests/check.sh pointing elsewhere, compose/ linked to another tree) would
    make a write or an unlink land outside it. `problems` names it; `write` and `scaffold` refuse before touching
    anything."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("not the recipe's")
    check = root / TF27 / "tests" / "check.sh"
    check.unlink()
    check.symlink_to(outside / "keep.txt")
    assert f"recipes/{TF27}/tests/check.sh: a symlink — a recipe directory holds files, never links" in \
        "\n".join(recipe_dirs.check(root))
    shutil.rmtree(root / TF27 / "compose")
    (root / TF27 / "compose").symlink_to(outside, target_is_directory=True)
    with pytest.raises(recipe_dirs.Problem, match="a symlink"):
        recipe_dirs.write(root, TF27)
    assert sorted(p.name for p in outside.iterdir()) == ["keep.txt"] and (outside / "keep.txt").read_text() == \
        "not the recipe's", "nothing written or removed through the link"


def test_a_recipe_directory_that_is_itself_a_symlink_is_refused(root, tmp_path):
    moved = tmp_path / "elsewhere"
    shutil.move(str(root / HIBRID), moved)
    (root / HIBRID).symlink_to(moved, target_is_directory=True)
    assert f"recipes/{HIBRID}/: a symlink — a recipe directory holds files, never links" in "\n".join(recipe_dirs.check(root))
    with pytest.raises(recipe_dirs.Problem, match="a symlink"):
        recipe_dirs.write(root, HIBRID)


@pytest.mark.parametrize("argv", [["new", TF27], ["render", TF27], ["render", "--all"], ["check"]])
def test_the_cli_without_a_recipes_root_is_a_clean_refusal_naming_it_exit_78_like_the_gateway(argv, monkeypatch, capsys):
    """No LB_RECIPES_ROOT: the command that needs it refuses in one line naming the variable, with the gateway's own
    boot exit code (78, EX_CONFIG; __main__) — never a traceback."""
    monkeypatch.delenv("LB_RECIPES_ROOT", raising=False)
    assert recipe_dirs.main(argv) == 78
    err = capsys.readouterr().err
    assert err.startswith("recipe_dirs: refused: LB_RECIPES_ROOT is not set"), err
    assert "Traceback" not in err


#: A stand-in `docker` for running tests/check.sh where the suite has no docker (the lb image): it records its argv,
#: then does what `docker run --rm -v <dir>:/recipes/<id>:ro <image> <cmd...>` does for this script — the recipe
#: directory seen at /recipes/<id> (a copy under a temporary root) and <cmd> run there, /recipes swapped for that root.
_FAKE_DOCKER = r'''#!/usr/bin/env python3
import os, shutil, subprocess, sys, tempfile
args = sys.argv[1:]
open(os.environ["FAKE_DOCKER_LOG"], "w").write("\0".join(args))
assert args[:2] == ["run", "--rm"] and args[2] == "-v", args
src, dst, mode = args[3].split(":")
assert dst.startswith("/recipes/") and mode == "ro", args[3]
root = tempfile.mkdtemp()
shutil.copytree(src, os.path.join(root, "recipes", dst[len("/recipes/"):]))
cmd = [a.replace("/recipes", os.path.join(root, "recipes")) for a in args[5:]]
cmd[0] = sys.executable if cmd[0] == "python" else cmd[0]
sys.exit(subprocess.run(cmd, env={k: v for k, v in os.environ.items() if k != "LB_RECIPES_ROOT"}).returncode)
'''


def test_tests_check_sh_itself_runs_the_gateways_check_on_its_own_directory(tmp_path):
    """tests/check.sh EXECUTED (sh, its sed, its exec line), the docker it calls stubbed (_FAKE_DOCKER — the suite has
    no docker): it mounts its own directory read-only as /recipes/<model-id> in FLEET_LB_IMAGE and runs `recipe_dirs
    check /recipes`; it passes on a clean copy, fails on a hand edit, and refuses without FLEET_LB_IMAGE."""
    import os
    import subprocess
    d = tmp_path / "extracted" / TF27
    shutil.copytree(ROOT / TF27, d)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "docker").write_text(_FAKE_DOCKER)
    (bin_ / "docker").chmod(0o755)
    log = tmp_path / "docker.argv"
    env = {"PATH": f"{bin_}:{os.environ['PATH']}", "FAKE_DOCKER_LOG": str(log),
           "PYTHONPATH": str(Path(recipe_dirs.__file__).resolve().parents[1]), "FLEET_LB_IMAGE": "fleet-lb:test"}

    def run(**over):
        return subprocess.run([str(d / "tests/check.sh")], env={**env, **over}, capture_output=True, text=True)

    ok = run()
    assert ok.returncode == 0, ok.stderr
    assert "recipe_dirs: " in ok.stdout and ": ok" in ok.stdout
    assert log.read_text().split("\0") == ["run", "--rm", "-v", f"{d}:/recipes/{TF27}:ro", "fleet-lb:test",
                                           "python", "-m", "vllm_lb.recipe_dirs", "check", "/recipes"]
    (d / "README.md").write_text("mine\n")
    bad = run()
    assert bad.returncode == 1 and "README.md: differs from its render" in bad.stderr, bad.stderr
    shutil.copy(ROOT / TF27 / "README.md", d / "README.md")
    # the model id goes into its own -v argument: one the library's id pattern (catalog._ID) refuses never reaches docker
    good = (d / "recipe.yml").read_text()
    for bad in ("../../etc", "x:/host", "a b", "A-upper", "-flag", "x" * 65):
        log.unlink(missing_ok=True)
        (d / "recipe.yml").write_text(good.replace(f"model: {TF27}\n", f"model: {bad}\n"))
        refused = run()
        assert refused.returncode != 0 and "is not a model id" in refused.stderr, (bad, refused.stderr)
        assert not log.exists(), f"docker ran for {bad!r}"
    (d / "recipe.yml").write_text(good)
    assert run().returncode == 0
    env.pop("FLEET_LB_IMAGE")
    missing = run()
    assert missing.returncode != 0 and "set FLEET_LB_IMAGE" in missing.stderr



def test_an_inherited_licence_renders_in_notice_as_its_chain_never_as_a_bare_licence():
    """A checkpoint whose card states no licence keeps the inherited value in models.json, but the NOTICE never claims
    it as the card's: "the model card states no licence (<repo>@<rev>); its base model <base> is <licence>" — the
    template's branch for an inherited licence (catalog.License.inherited_from), never hand-written text."""
    from vllm_lb.catalog import model_sources
    seen = 0
    for mid in recipe_dirs.directories(ROOT):
        notice = (ROOT / mid / "NOTICE").read_text()
        s = model_sources(recipe_dirs._row(mid))
        for role, lic in s.licenses.items():
            src = s.roles()[role]
            if lic.inherited_from is None:
                assert f"licence: {lic.value} — {lic.source}" in notice, (mid, role)
                continue
            seen += 1
            assert f"licence: {lic.value} — {lic.source}" not in notice, (mid, role)
            assert not re.search(rf"^  licence: {re.escape(lic.value)}\b.*{re.escape(lic.source[:40])}", notice, re.M)
            own = (f"the model card states no licence ({src.repo}@{src.revision})" if src is not None else
                   "no published model card holds these weights")
            assert f"licence: {own}; its base model {lic.inherited_from} is {lic.value}\n" in notice, (mid, role)
    assert seen >= 4
    assert "licence: the model card states no licence (edp1096/Huihui-RadixArk-Qwen3.8-27B-abliterated-NVFP4@" \
        in (ROOT / "qwen3.8-27b-nvidia-nvfp4" / "NOTICE").read_text()


@pytest.mark.parametrize("argv, says", [(["new", "no-such-model"], "no-such-model: no library/models.json row"),
                                        (["render", "no-such-model"], "no-such-model")])
def test_the_cli_refuses_an_unknown_model_in_one_line_never_a_traceback(root, argv, says, capsys):
    assert recipe_dirs.main(argv) == 1
    err = capsys.readouterr().err
    assert err.startswith("recipe_dirs: refused: ") and says in err and err.count("\n") == 1, err
    assert "Traceback" not in err


# THE SUPPORTED-RECIPES TABLE (`supported`): the README's list of what the library launches, rendered from the
# library — one row per recipe, so a recipe added, retargeted or measured shows up without a hand edit (the deploy
# suite holds README.md's block equal to this render).

def _supported_rows(text: str) -> dict[str, str]:
    return {m.group(1): m.group(0) for m in re.finditer(r"^\| \[`([^`]+)`\]\([^)]*\) \|.*$", text, re.M)}


def test_the_supported_table_has_one_row_per_recipe_linking_its_directory():
    text = recipe_dirs.supported(ROOT, "lb/vllm_lb/library/recipes/")
    rows = _supported_rows(text)
    assert list(rows) == sorted(recipe_dirs.directories(ROOT))
    assert f"[`{TF27}`](lb/vllm_lb/library/recipes/{TF27}/README.md)" in rows[TF27]


def test_a_supported_row_names_each_targets_engine_build_and_whether_it_is_measured(monkeypatch):
    lib = dict(recipes.library(ROOT))
    tf27 = lib[TF27]
    (target,) = tf27.targets.values()
    rows = _supported_rows(recipe_dirs.supported(ROOT, ""))
    assert f"`{target.key}` · {tf27.node_engine} `{tf27.node_build}` · measured" in rows[TF27]
    assert "<br>`1x-rtx5090` · not tested |" in rows["qwen3.8-27b-nvidia-nvfp4"]   # settings: null — no engine, no build
    lib[TF27] = replace(tf27, targets={target.key: replace(target, estimated=True)})
    monkeypatch.setattr(recipes, "library", lambda _root: lib)
    assert "· estimated" in _supported_rows(recipe_dirs.supported(ROOT, ""))[TF27]


def test_a_recipe_with_no_target_says_how_it_launches_instead():
    rows = _supported_rows(recipe_dirs.supported(ROOT, ""))
    assert "the fleet file's server entry" in rows["whisper-large-v3-turbo"]
    assert "| classic launch, `upstream-0.23` |" in rows["qwen3.8-27b-nvfp4"]


def test_the_cli_table_prints_the_render(capsys, monkeypatch):
    monkeypatch.setenv("LB_RECIPES_ROOT", str(ROOT))
    assert recipe_dirs.main(["table", "x/"]) == 0
    assert capsys.readouterr().out == recipe_dirs.supported(ROOT, "x/")


def test_a_version_has_a_target_file_and_no_directory():
    base, other = "qwen4-35b-a3b-tensorfold-mlx", "qwen4-35b-a3b-uncensored-tensorfold-mlx"
    assert base in recipe_dirs.directories(ROOT) and other not in recipe_dirs.directories(ROOT)
    own = (ROOT / base / "targets" / "1x-radeon8060s.env").read_text()
    unc = (ROOT / base / "targets" / "1x-radeon8060s.uncensored.env").read_text()
    assert "EDGE_NODE_SERVED_NAME=Qwen/Qwen4-35B-A3B\n" in own
    assert "EDGE_NODE_SERVED_NAME=OpenUncensored/Qwen4-35B-A3B-Uncensored\n" in unc
    with pytest.raises(recipe_dirs.Problem, match=f"a version of {base}"):
        recipe_dirs.render(ROOT, other)
    readme, notice = (ROOT / base / "README.md").read_text(), (ROOT / base / "NOTICE").read_text()
    for name in ("Qwen4-35B-A3B-4bit", "Qwen4-35B-A3B-Uncensored-MLX-4bit"):
        assert name in readme and name in notice, name
