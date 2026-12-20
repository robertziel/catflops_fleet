"""THE IMAGE MATRIX AND THE RESOLVER (vllm_lb/images.py, vllm_lb/resolve.py; library/images/<engine>.yml).

The regression the operator asked for (2026-10-30): every catalog row, resolved against the REFERENCE fleet (the
committed lb/fleet.example.yml — a TP=2 pair of GB10s, a classic server on each), must resolve to EXACTLY the image it
pinned before the image left the catalog. The live pair launches byte for byte what it launched before.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from vllm_lb.catalog import CLASSIC, CLUSTER_MODE, ModelCatalog, document
from vllm_lb.fleet import catalog_deployment_of, catalog_targets_of
from vllm_lb.hardware import accelerator
from vllm_lb.engine_library import model_problem
from vllm_lb.images import (ENTRY_KEYS, IMAGES_DIR, ImageMissing, build_of, evicts_by_last_use, image_for, images,
                            load_images)
from vllm_lb.resolve import Target, resolve

LB = Path(__file__).resolve().parent.parent
REFERENCE = LB / "fleet.example.yml"

#: What every row pinned in lb/vllm_lb/catalog.json at a576efce (`launch.<mode>.image`), typed from that file.
PINNED_BEFORE = {
    ("qwen3.8-flash-next-hibrid48", CLUSTER_MODE): "myllmbox/qwen38-flash-next-cluster-vllm:v5",
    ("qwen3.8-flash-next-sglang", CLUSTER_MODE): "myllmbox/sglang-27b-tp2:708f51e-fleet.4",
    ("qwen3.8-flash-next-tensorfold-nvfp4", CLUSTER_MODE): "tensorfold-qwen38fn:zig-db28187-f3e1300f4f62-fleet.2",
    ("qwen3.8-flash-next-tensorfold-mlx-mtp", CLUSTER_MODE): "tensorfold-py066:cb2ebf0",
    ("qwen3.8-27b-nvidia-nvfp4", CLUSTER_MODE): "myllmbox/qwen38-flash-next-cluster-vllm:v5",
    ("qwen3.8-27b-nvfp4", CLASSIC): "vllm/vllm-openai:v0.23.0",
    ("qwen3.8-27b-dflash2", CLUSTER_MODE): "myllmbox/qwen38-flash-next-cluster-vllm:v5",
    ("qwen3.8-27b-sglang-dflash2", CLUSTER_MODE): "myllmbox/sglang-27b-tp2:708f51e-fleet.2",
    ("glm-5.3-flash-nvfp4", CLUSTER_MODE): "myllmbox/glm53-flash-cluster-vllm:v2",
    ("deepseek-v4-flash-nvfp4", CLUSTER_MODE): "myllmbox/deepseek-v4-flash-cluster-vllm:v1",
}


# ── the regression: the live pair does not change ───────────────────────────────────────────────────

def test_the_reference_fleet_is_a_tp2_gb10_pair_and_a_classic_server_a_box():
    t = catalog_targets_of(REFERENCE)
    assert t[CLUSTER_MODE].key == "nvidia-sm121 × linux/arm64 × TP=2"
    assert t[CLASSIC].key == "nvidia-sm121 × linux/arm64 × TP=1"


def test_every_catalog_row_resolves_on_the_reference_fleet_to_exactly_the_image_it_pinned():
    catalog = ModelCatalog.load(deployment=catalog_deployment_of(REFERENCE))
    assert not catalog.error, catalog.error
    got = {(s.id, mode): p.image for s in catalog.specs for mode, p in s.launch.items()}
    assert got == PINNED_BEFORE
    for s in catalog.specs:
        for mode, p in s.launch.items():
            assert p.refused == "", (s.id, mode, p.refused)
            assert p.resolution.target.accelerator.key == "nvidia-sm121", (s.id, mode)


def test_the_default_catalog_resolves_against_the_fleet_lb_fleet_names():
    """conftest points LB_FLEET at the reference fleet, as compose points it at lb/fleet/fleet.yml."""
    catalog = ModelCatalog.load()
    assert catalog.get("glm-5.3-flash-nvfp4").profile(CLUSTER_MODE).image == "myllmbox/glm53-flash-cluster-vllm:v2"


# ── another accelerator: refused, naming the missing combination ────────────────────────────────────

ONE_5090_PAIR = """
gateway: {box: a}
memory_free: {ram_gib: 5, vram_gib: 0.5}
boxes:
  a: {hostname: a-host, label: a-gpu, platform: linux/amd64, ssh: op@192.0.2.10, interconnect: 198.51.100.1,
      api_address: 192.0.2.10, cards: [{index: 0, type: rtx5090, serves: true}]}
  b: {hostname: b-host, label: b-gpu, platform: linux/amd64, ssh: op@192.0.2.11, interconnect: 198.51.100.2,
      cards: [{index: 0, type: rtx5090, serves: true}]}
box_groups:
  pair: {boxes: [a, b], link: ethernet, iface: eth0, ram_usable_fraction: 0.9, api_port: 8100}
servers:
  pair:
    load_balancer: chat
    control: ssh
    max_num_batched_tokens: 8192
    boxes: [a, b]
load_balancers:
  chat: {port: none, task: chat, default: true, names: [], loose: [pair]}
"""


def test_a_pair_of_other_cards_resolves_no_image_and_says_which_combination_is_missing(tmp_path):
    f = tmp_path / "fleet.yml"
    f.write_text(ONE_5090_PAIR)
    catalog = ModelCatalog.from_dict(document(catalog_deployment_of(REFERENCE)), targets=catalog_targets_of(f))
    p = catalog.get("qwen3.8-27b-dflash2").profile(CLUSTER_MODE)
    assert p.image is None
    assert "fleet" in p.refused and "nvidia-sm120" in p.refused and "linux/amd64" in p.refused, p.refused
    with pytest.raises(ValueError) as e:
        catalog.choice(CLUSTER_MODE, "qwen3.8-27b-dflash2")
    assert "nvidia-sm120" in str(e.value)


def test_a_quant_format_the_accelerator_has_no_kernel_for_is_refused_before_any_image(tmp_path):
    f = tmp_path / "fleet.yml"
    f.write_text(ONE_5090_PAIR)
    catalog = ModelCatalog.from_dict(document(catalog_deployment_of(REFERENCE)), targets=catalog_targets_of(f))
    p = catalog.get("glm-5.3-flash-nvfp4").profile(CLUSTER_MODE)
    assert "compressed-tensors" in p.refused and "nvidia-sm120" in p.refused, p.refused


def test_a_fleet_with_no_ssh_cluster_refuses_every_cluster_profile_naming_why(tmp_path):
    f = tmp_path / "fleet.yml"
    f.write_text("gateway: {box: solo}\nmemory_free: {ram_gib: 5, vram_gib: 0.5}\nbox_groups: {solo: {boxes: [solo]}}\nboxes:\n  solo: {hostname: s, platform: linux/amd64, cards: [{index: 0, type: rtx5090, "
                 "serves: true}]}\nservers: {}\nload_balancers: {}\n")
    catalog = ModelCatalog.from_dict(document(catalog_deployment_of(REFERENCE)), targets=catalog_targets_of(f))
    assert not catalog.error
    for s in catalog.for_mode(CLUSTER_MODE):
        assert "fleet.yml names no server" in s.profile(CLUSTER_MODE).refused, s.id


def test_no_fleet_file_refuses_every_profile_naming_lb_fleet():
    from vllm_lb.catalog import deployment_targets
    catalog = ModelCatalog.from_dict(document(catalog_deployment_of(REFERENCE)), targets=deployment_targets(env={}))
    assert not catalog.error, catalog.error
    for s in catalog.specs:
        for p in s.launch.values():
            assert "LB_FLEET" in p.refused


# ── the matrix ──────────────────────────────────────────────────────────────────────────────────────

def test_each_engine_with_a_cluster_profile_has_a_matrix():
    assert {"vllm", "sglang", "tensorfold"} <= set(images())


def test_every_entry_is_one_line_in_the_key_order_the_deploy_scripts_grep():
    """deploy/images/build.sh reads a tag with grep (the host has no YAML parser)."""
    line = re.compile(r'  - \{build: (\S+), accelerator: (\S+), platform: (\S+), image: "([^"]+)", source: "[^"]+"\}')
    for f in IMAGES_DIR.glob("*.yml"):
        entries = [ln for ln in f.read_text().splitlines() if ln.startswith("  - ")]
        assert entries, f.name
        for ln in entries:
            assert line.fullmatch(ln), (f.name, ln)
    assert ENTRY_KEYS == ("build", "accelerator", "platform", "image", "source")


def test_a_missing_combination_names_it_and_what_the_build_has():
    with pytest.raises(ImageMissing) as e:
        image_for("vllm", "glm53", "nvidia-sm120", "linux/amd64")
    said = str(e.value)
    assert "glm53" in said and "nvidia-sm120 × linux/amd64" in said and "nvidia-sm121 × linux/arm64" in said


def test_an_unknown_build_is_refused_naming_the_builds():
    with pytest.raises(ImageMissing) as e:
        image_for("sglang", "latest", "nvidia-sm121", "linux/arm64")
    assert "fleet.2" in str(e.value) and "fleet.4" in str(e.value)


GOOD = (IMAGES_DIR / "sglang.yml").read_text()


@pytest.mark.parametrize("broken, says", [
    (GOOD.replace("accelerator: nvidia-sm121", "accelerator: nvidia-sm999", 1), "nvidia-sm999"),
    (GOOD.replace("platform: linux/arm64", "platform: linux/amd64", 1), "never comes in"),
    (GOOD.replace("build: fleet.2,", "build: fleet.9,", 1), "fleet.9"),
    (GOOD.replace("build: fleet.4,", "build: fleet.2,", 1), "twice"),
    (GOOD + "extra: 1\n", "extra"),
    (GOOD.replace(", kv_evict: false", "", 1), "kv_evict"),
    (GOOD.replace("kv_evict: false", 'kv_evict: "no"', 1), "kv_evict"),
    (re.sub(r", links: \{value: [^}]*\}", "", GOOD, count=1), "links"),
    (re.sub(r", quant_formats: \{value: [^}]*\}", "", GOOD, count=1), "quant_formats"),
    (re.sub(r"links: \{value: \[roce\]", "links: {value: [pcie]", GOOD, count=1), "links"),
    (re.sub(r"(architectures: \{value: \[[^]]*\]), source: ", r"\1, origin: ", GOOD, count=1), "source"),
])
def test_a_broken_matrix_is_refused_naming_file_and_value(tmp_path, broken, says):
    assert broken != GOOD
    (tmp_path / "sglang.yml").write_text(broken)
    with pytest.raises(ValueError) as e:
        load_images(tmp_path)
    assert "sglang.yml" in str(e.value) and says in str(e.value)


# ── the resolver's order ────────────────────────────────────────────────────────────────────────────

GB10_PAIR = Target(accelerator("nvidia-sm121"), "linux/arm64", 2, source="test")


def test_the_engine_check_comes_before_the_image():
    r = resolve(engine="sglang", build="fleet.4", target=GB10_PAIR, fmt="hf",
                architectures=("DeepseekV4ForCausalLM",), quant_format="modelopt_mixed")
    assert r.image is None and "DeepseekV4ForCausalLM" in r.refused


def test_a_kv_dtype_the_image_does_not_run_on_the_arch_is_refused():
    """vLLM's fleet image takes nvfp4 KV only on sm_10x (kv_cache_dtypes.json): not on a GB10's sm_121."""
    r = resolve(engine="vllm", build="fleet", target=GB10_PAIR, fmt="hf",
                architectures=("Qwen3_5ForConditionalGeneration",), quant_format="modelopt_mixed",
                kv_cache_dtype="nvfp4")
    assert r.image is None and "nvfp4" in r.refused and "sm_121" in r.refused, r.refused


def test_a_resolution_names_its_image_and_the_entry_source():
    r = resolve(engine="vllm", build="glm53", target=GB10_PAIR, fmt="hf",
                architectures=("Glm5NextForConditionalGeneration",), quant_format="compressed-tensors")
    assert (r.image, r.refused) == ("myllmbox/glm53-flash-cluster-vllm:v2", "")
    v = r.view()
    assert v["target"]["accelerator"] == "nvidia-sm121" and v["image_source"]


# ── what a build serves: its capabilities and links, each sourced ───────────────────────────────────

def test_every_build_states_its_formats_architectures_quant_formats_and_links_with_sources():
    for m in images().values():
        for b in m.builds.values():
            c = b.capabilities
            for f in (c.formats, c.architectures, c.quant_formats, b.links):
                assert len(f.source) >= 20, (m.engine, b.name, f)


def test_a_qwen3_5_checkpoint_is_refused_on_tensorfold_native_naming_the_architecture():
    why = model_problem(build_of("tensorfold", "native"), fmt="hf", architectures=("Qwen3_5ForConditionalGeneration",),
                        quant_format="modelopt_mixed")
    assert "Qwen3_5ForConditionalGeneration" in why and "native" in why, why


def test_flash_next_nvfp4_is_accepted_on_tensorfold_native():
    assert model_problem(build_of("tensorfold", "native"), fmt="hf",
                         architectures=("Qwen4ExpForConditionalGeneration",), quant_format="modelopt") == ""


def test_flash_next_nvfp4_is_accepted_on_the_single_spark_flashnext1_build_and_resolves_its_image():
    assert model_problem(build_of("tensorfold", "flashnext1"), fmt="hf",
                         architectures=("Qwen4ExpForConditionalGeneration",), quant_format="modelopt") == ""
    assert image_for("tensorfold", "flashnext1", "nvidia-sm121", "linux/arm64").image == \
        "tensorfold-flashnext1:v1.2.7-93a2e93-2d53e041c157-fleet.2"


def test_the_capabilities_are_the_builds_not_the_engines():
    """TensorFold's native build serves the NVFP4 (modelopt) checkpoint, its Python 0.6.6 build the MLX one
    (worklog/tensorfold-spike.md legs a and b): one engine, two builds, two answers."""
    py066 = build_of("tensorfold", "py066")
    assert model_problem(py066, fmt="hf", architectures=("Qwen4ExpForConditionalGeneration",), quant_format="mlx") == ""
    why = model_problem(py066, fmt="hf", architectures=("Qwen4ExpForConditionalGeneration",), quant_format="modelopt")
    assert "modelopt" in why and "py066" in why, why


def test_the_resolver_checks_the_model_against_the_build():
    r = resolve(engine="tensorfold", build="py066", target=GB10_PAIR, fmt="hf",
                architectures=("Qwen4ExpForConditionalGeneration",), quant_format="modelopt")
    assert r.image is None and "py066" in r.refused and "modelopt" in r.refused, r.refused


def test_the_pairs_builds_state_roce_and_a_build_never_run_across_two_boxes_says_so():
    assert build_of("tensorfold", "native").links.value == ("roce",)
    assert build_of("vllm", "fleet").links.value == ("roce",)
    inkling = build_of("tensorfold", "inkling2").links
    assert inkling.value is None and inkling.source
    flash = build_of("tensorfold", "flashnext1").links
    assert flash.value is None and flash.source


# ── what a build can do beyond serving ──────────────────────────────────────────────────────────────

def test_every_build_says_whether_it_drops_cached_kv_by_last_use():
    """kv_engines.py asks the BUILD (its patches), never the engine: fleet.5 carries deploy/images/sglang's
    kv-evict-lru patch (POST /cache/evict), the builds before it do not."""
    assert evicts_by_last_use("sglang", "fleet.5") and not evicts_by_last_use("sglang", "fleet.4")
    assert all(isinstance(b.kv_evict, bool) for m in images().values() for b in m.builds.values())
    with pytest.raises(ImageMissing, match="no build 'latest'"):
        evicts_by_last_use("sglang", "latest")


# ── the vLLM node builds: what a one-box vLLM node served, carried by a build line ─────────────────

ROCM_NODE = Target(accelerator("amd-gfx1151"), "linux/amd64", 1, source="test")


def test_the_rocm_node_build_serves_mai_ui_2b_unquantised_and_resolves_to_its_pinned_image():
    """MAI-UI-2B (Qwen3VLForConditionalGeneration, unquantised) served on rocm/vllm 0.19.1 on a Radeon 8060S,
    2026-10-17: the fact the engine-wide vLLM list carried, now its build's."""
    r = resolve(engine="vllm", build="rocm-0.19.1", target=ROCM_NODE, fmt="hf",
                architectures=("Qwen3VLForConditionalGeneration",), quant_format="none")
    assert r.refused == "" and r.image.startswith("rocm/vllm@sha256:394194d36edc"), r.refused


def test_the_audio_node_build_serves_whisper_unquantised():
    """whisper-large-v3-turbo (WhisperForConditionalGeneration, unquantised) served on the vllm-audio image,
    2026-10-23: its build serves it, and the chat build on the same base does not."""
    assert model_problem(build_of("vllm", "audio"), fmt="hf", architectures=("WhisperForConditionalGeneration",),
                         quant_format="none") == ""
    why = model_problem(build_of("vllm", "rocm-0.19.1"), fmt="hf",
                        architectures=("WhisperForConditionalGeneration",), quant_format="none")
    assert "WhisperForConditionalGeneration" in why and "rocm-0.19.1" in why, why


def test_the_audio_build_has_no_matrix_image_the_deployment_builds_it_and_resolve_says_so():
    """The vllm-audio image is built per deployment on its card's base (deploy/standalone/images/vllm-audio.Dockerfile):
    no published tag, so the matrix names none and resolve refuses at the image check, naming the build."""
    r = resolve(engine="vllm", build="audio", target=ROCM_NODE, fmt="hf",
                architectures=("WhisperForConditionalGeneration",), quant_format="none")
    assert r.image is None and "no image of vllm build audio" in r.refused, r.refused


# ── resolve's refusals are strings, never exceptions ───────────────────────────────────────────────

def test_resolve_refuses_an_unknown_build_naming_the_builds_instead_of_raising():
    """resolve's `except images.ImageMissing` around build_of: an unknown build is a refusal string naming the
    builds the engine has — never an exception out of resolve (ModelCatalog.load would fail for every row)."""
    r = resolve(engine="tensorfold", build="nosuch", target=GB10_PAIR, fmt="hf",
                architectures=("Qwen4ExpForConditionalGeneration",), quant_format="modelopt")
    assert r.image is None
    assert "tensorfold has no build 'nosuch'" in r.refused and "native" in r.refused and "inkling2" in r.refused


def test_a_target_is_its_cards_not_the_server_it_was_read_from():
    """The catalog's deployment is compared to tell a live fleet edit from a restart-bound one (proxy
    `_restart_bound`): the same cards read off another server (the first of two pairs removed) are the same target."""
    from vllm_lb.fleet import catalog_targets
    from tests.fleet_files import PAIR
    import yaml
    raw = yaml.safe_load(PAIR)
    twin = yaml.safe_load(PAIR)
    twin["servers"]["pair-b"] = twin["servers"].pop("pair")
    twin["load_balancers"]["chat"]["loose"] = [["pair-b", "node-1-classic", "node-2-classic"]]
    a, b = catalog_targets(raw, "fleet.yml")["cluster"], catalog_targets(twin, "fleet.yml")["cluster"]
    assert a.source != b.source and a == b
