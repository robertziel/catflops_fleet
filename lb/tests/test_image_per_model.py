"""AN IMAGE PER MODEL, AND A CHOICE REFUSED ALONE.

Found adding Inkling 2 Mini to the TensorFold one-box nodes: the 27B and Inkling both run engine `tensorfold`,
but from DIFFERENT images (Inkling's is the inkling2 build of deploy/images/tensorfold). A launch block's `image` named
one image per ENGINE, so one node could not offer both. And Inkling ships with no measured `engine_memory`: one choice
without a figure made the whole node unlaunchable — a boot node then refused the fleet file — where only THAT choice
cannot be checked.

The fleet now names, under an engine, the image of each model it serves on that engine (keyed by catalog row id);
the code resolves the picked choice's image, and a choice whose image is not named is refused at load by name — never
handed another model's image. A choice whose fit cannot be checked is refused at its Start, naming why; the node's other
choices still launch.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_lb import topology
from vllm_lb.catalog import ModelCatalog, document
from vllm_lb.fleet import engine_block, node_env, parse_fleet, validate_launch

NVFP4 = "qwen3.8-27b-tensorfold-nvfp4"
MLX = "qwen3.8-27b-tensorfold-mlx"
INK = "inkling-2-mini-tensorfold-nvfp4"
NV_IMAGE, INK_IMAGE, MLX_IMAGE = ("sha256:" + c * 64 for c in "abc")
GIB = 2**30


def fleet(image: str, choices=f"[{NVFP4}@uncensored, {INK}]", model=f"{NVFP4}@uncensored"):
    return f"""panel:
  style: vibe
gateway: {{box: box-a}}
memory_free: {{ram_gib: 5, vram_gib: 0.5}}
box_groups:
  box-a: {{boxes: [box-a]}}
boxes:
  box-a:
    hostname: box-a-host
    label: box-a-gpu
    platform: linux/arm64
    node_limits: {{memory_gib: 110, cpus: 16, pids: 4096, nice: 10, crash_restarts: 5}}
    cards:
      - {{index: 0, type: gb10, serves: true}}
servers:
  node-a:
    load_balancer: chat
    control: local
    protocols: [anthropic_messages, openai_chat]
    model: {model}
    url: http://box-a:8000
    launch:
      image: {image}
      max_model_len: 131072
      max_num_seqs: 8
      gpu_memory_utilization: 0.9
      kv_cache_memory: {60 * GIB}
      tool_call_parser: unused
      choices: {choices}
    boxes: [box-a]
load_balancers:
  chat: {{port: none, task: chat, default: true, names: [], loose: [node-a]}}
"""


PER_MODEL = f'{{tensorfold: {{{NVFP4}: "{NV_IMAGE}", {INK}: "{INK_IMAGE}"}}}}'


def catalog(measured=(NVFP4, INK)):
    """The shipped catalog with `measured` rows' engine memory stated; the shipped Inkling row states none."""
    raw = document()
    for row in raw["models"]:
        if row["id"] in measured:
            row["engine_memory"] = {"gib": 28.0, "max_num_seqs": 8, "source": "test: a measured figure"}
        elif row["id"] in (INK, MLX):
            row.pop("engine_memory", None)
    return ModelCatalog.from_dict(raw)


def parsed(image=PER_MODEL, measured=(NVFP4, INK), **kw):
    return parse_fleet(fleet(image, **kw), "fleet.yml", catalog=catalog(measured))


def env(f, overrides=None):
    return dict(line.split("=", 1) for line in node_env(f, "node-a", overrides))


# ── an image per model ──────────────────────────────────────────────────────────────────────────────────

def test_each_choice_runs_the_image_the_fleet_names_for_its_model():
    f = parsed()
    assert env(f)["EDGE_NODE_IMAGE"] == NV_IMAGE, "the boot default runs the 27B's image"
    assert env(f, {"model": INK})["EDGE_NODE_IMAGE"] == INK_IMAGE, "a Start of Inkling runs Inkling's image"
    assert dict(f.servers["node-a"].images) == {NVFP4: NV_IMAGE, INK: INK_IMAGE}


def test_a_boot_default_that_is_not_the_first_model_runs_its_own_image():
    """The boot default is read by ITS row, not by the map's first entry: Inkling booted runs Inkling's
    image although the 27B is named first."""
    f = parsed(model=INK)
    assert env(f)["EDGE_NODE_IMAGE"] == INK_IMAGE
    assert env(f, {"model": f"{NVFP4}@uncensored"})["EDGE_NODE_IMAGE"] == NV_IMAGE


def two_servers():
    """The operator's shape: the 27B on one box each (node-a, node-b) behind one gateway, Inkling a second model of
    both, each model on its own TensorFold image."""
    one = fleet(PER_MODEL)
    box_b = one.split("boxes:\n", 1)[1].split("servers:\n", 1)[0].replace("box-a", "box-b")
    tf_b = one.split("servers:\n", 1)[1].split("load_balancers:", 1)[0].replace("node-a", "node-b").replace("box-a", "box-b")
    one = one.replace("  box-a: {boxes: [box-a]}\n", "  box-a: {boxes: [box-a]}\n  box-b: {boxes: [box-b]}\n", 1)
    return one.replace("servers:\n", box_b + "servers:\n", 1).replace("load_balancers:", tf_b + "load_balancers:", 1)


def test_inkling_runs_its_own_image_on_both_one_box_servers():
    f = parse_fleet(two_servers(), "fleet.yml", catalog=catalog())
    for name in ("node-a", "node-b"):
        got = dict(line.split("=", 1) for line in node_env(f, name, {"model": INK}))
        assert got["EDGE_NODE_IMAGE"] == INK_IMAGE, name
        got = dict(line.split("=", 1) for line in node_env(f, name))
        assert got["EDGE_NODE_IMAGE"] == NV_IMAGE, name
    assert [r.box for r in f.servers["node-b"].ranks] == ["box-b"]


def test_one_image_per_engine_still_serves_every_model_on_it():
    f = parsed(image=f'"{NV_IMAGE}"', choices=f"[{NVFP4}@uncensored, {MLX}]", measured=(NVFP4, MLX))
    assert env(f, {"model": MLX})["EDGE_NODE_IMAGE"] == NV_IMAGE
    f = parsed(image=f'{{tensorfold: "{NV_IMAGE}"}}')
    assert env(f, {"model": INK})["EDGE_NODE_IMAGE"] == NV_IMAGE


def test_a_choice_whose_model_has_no_image_named_is_refused_by_name_never_given_another_models():
    with pytest.raises(ValueError, match=rf"launch\.image\.tensorfold names no image for {INK}"):
        parsed(image=f'{{tensorfold: {{{NVFP4}: "{NV_IMAGE}"}}}}')


def test_an_image_for_a_model_the_node_does_not_offer_is_refused():
    with pytest.raises(ValueError, match=rf"{MLX} is no choice of this launch on tensorfold"):
        parsed(image=f'{{tensorfold: {{{NVFP4}: "{NV_IMAGE}", {INK}: "{INK_IMAGE}", {MLX}: "{MLX_IMAGE}"}}}}')


def test_an_image_per_model_is_keyed_by_the_catalog_row_not_its_variant():
    """Both checkpoints of one row load into the same engine build: the row is the key, once."""
    with pytest.raises(ValueError, match=r"the catalog row id, without @"):
        parsed(image=f'{{tensorfold: {{{NVFP4}@uncensored: "{NV_IMAGE}", {INK}: "{INK_IMAGE}"}}}}')
    f = parsed(choices=f"[{NVFP4}, {NVFP4}@uncensored, {INK}]")
    assert env(f, {"model": NVFP4})["EDGE_NODE_IMAGE"] == NV_IMAGE


@pytest.mark.parametrize("bad", ['"latest"', "{}", "7"])
def test_a_per_model_image_is_pinned_like_any_other(bad):
    with pytest.raises(ValueError, match=r"image"):
        parsed(image=f'{{tensorfold: {{{NVFP4}: "{NV_IMAGE}", {INK}: {bad}}}}}')


def test_the_node_applied_is_recorded_with_its_own_models_image():
    """What the host ran is the intent's model on THAT model's image, never the boot default's."""
    c = parsed().servers["node-a"]
    assert topology.applied_launch(c, {"model": INK}).image == INK_IMAGE
    assert topology.applied_launch(c, {}).image == NV_IMAGE


def test_each_choices_kv_dtypes_are_read_off_its_own_image(monkeypatch):
    from vllm_lb import kv_dtype
    seen, real, c = [], kv_dtype.library(), parsed().servers["node-a"]

    class Spy:
        def choices(self, image, archs):
            seen.append(image)
            return real.choices(image, archs)
    monkeypatch.setattr(kv_dtype, "library", lambda: Spy())
    topology.local_kv_cache_dtypes(c)
    assert sorted(seen) == sorted([NV_IMAGE, INK_IMAGE])


def test_the_engines_a_node_declares_are_still_its_choices_engines():
    assert list(engine_block(parsed().servers["node-a"], None)["engines"]) == ["tensorfold"]


# ── a choice refused alone ──────────────────────────────────────────────────────────────────────────────

def test_a_choice_with_no_measured_memory_is_refused_at_its_start_and_the_node_still_launches():
    f = parsed(measured=(NVFP4,))
    c = f.servers["node-a"]
    assert c.unlaunchable == "", "the boot default fits: the node launches"
    assert "states no engine_memory" in c.refused[INK]
    assert NVFP4 + "@uncensored" not in c.refused
    assert env(f)["EDGE_NODE_IMAGE"] == NV_IMAGE
    with pytest.raises(ValueError, match="states no engine_memory"):
        validate_launch(c, {"model": INK})


def test_the_panel_lists_the_refused_choice_with_its_reason():
    cfg = SimpleNamespace(fleet=parsed(measured=(NVFP4,)), cluster_name="node-a")
    by = {c["ref"]: c for c in topology.local_choices(cfg)}
    assert "states no engine_memory" in by[INK]["refused"]
    assert by[NVFP4 + "@uncensored"]["refused"] == ""


def test_a_boot_default_with_no_measured_memory_makes_the_server_declared_not_run():
    """The node's boot launch is what runs it: with no figure, nothing it starts could be checked — the server is
    declared, not run (`unlaunchable`, cluster_run.py), never the whole file refused (2026-12-03)."""
    assert "states no engine_memory" in parsed(measured=(NVFP4,), model=INK).servers["node-a"].unlaunchable
