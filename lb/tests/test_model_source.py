"""WHERE A CHECKPOINT COMES FROM (vllm_lb/catalog.py `ModelSource`, `ModelSources`).

A library row states, per checkpoint ROLE, the published source a box can fetch it from:

  sources: {weights:  {hub, repo, revision, gated} | null,
            draft:    {…} | null,
            variants: {uncensored: {…} | null},          # exactly the variants the row declares
            notes:    {<role>: why it is null}}           # every null role, and only those

The revision is the full 40-hex commit (a branch or a short sha moves or collides: the fetch must land on the exact
bytes the row's facts were read from). A null role carries a note saying what is unknown, so "no source" is stated,
never defaulted. The derived folder `<hf_cache>/hub/models--<org>--<repo>/snapshots/<rev>` is the same form the
fleet file's `checkpoints` already uses (lb/fleet.example.yml), relative to MODELS_SEARCH_DIRS.

A model whose sources are stated is not `absent` from a deployment that has not staged
it — `catalog.document` marks it `fetchable` (source stated, not on any box yet); the board's drop provisions it.
Its folder is the standard layout in a box's store (`ModelSource.hub_path`): the catalog carries it as a STORE model
(`ModelSpec.in_store`) that a recipe server launches once provisioning put it there — never from a guessed folder; a
server written by hand naming it is refused, saying it can be fetched.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest
import yaml

from vllm_lb import catalog as catalog_mod
from vllm_lb.catalog import (CLUSTER_MODE, LIBRARY_DIR, ModelCatalog, ModelSource, document, library_sources,
                              model_sources)
from vllm_lb.fleet import catalog_deployment_of, parse_fleet

LB = Path(__file__).resolve().parents[1]
HEX40 = re.compile(r"[0-9a-f]{40}")


def _models() -> list:
    return json.loads((LIBRARY_DIR / "models.json").read_text())["models"]


def _row(mid: str) -> dict:
    return copy.deepcopy(next(m for m in _models() if m["id"] == mid))


SOURCE = {"hub": "huggingface", "repo": "nvidia/Qwen3.8-Flash-Next-NVFP4",
          "revision": "fc694b54fb0174e0913e6adf86691ef85a4ead47", "gated": False}


# ── the value object ────────────────────────────────────────────────────────────────────────────────

def test_a_short_revision_is_refused_naming_the_row_and_the_role():
    row = _row("qwen3.8-flash-next-tensorfold-nvfp4")
    row["sources"]["weights"]["revision"] = "fc694b54"
    with pytest.raises(ValueError) as e:
        model_sources(row)
    assert "qwen3.8-flash-next-tensorfold-nvfp4" in str(e.value) and "sources.weights" in str(e.value)
    assert "40" in str(e.value)


def test_a_variant_role_is_named_by_its_path():
    row = _row("qwen3.8-27b-nvidia-nvfp4")
    row["sources"]["variants"]["uncensored"]["revision"] = "main"
    with pytest.raises(ValueError, match=r"qwen3\.8-27b-nvidia-nvfp4: sources\.variants\.uncensored"):
        model_sources(row)


def test_a_null_role_without_a_note_is_refused():
    row = _row("qwen3.8-27b-nvidia-nvfp4")
    assert row["sources"]["draft"] is None
    del row["sources"]["notes"]["draft"]
    with pytest.raises(ValueError, match=r"qwen3\.8-27b-nvidia-nvfp4: sources\.draft is null.*note"):
        model_sources(row)


def test_a_note_on_a_sourced_role_is_refused_one_answer_per_role():
    row = _row("qwen3.8-flash-next-tensorfold-nvfp4")
    row["sources"]["notes"]["weights"] = "a second word on a stated source"
    with pytest.raises(ValueError, match=r"notes\.weights.*has a source"):
        model_sources(row)


@pytest.mark.parametrize("field, value, says", [
    ("hub", "modelscope", "hub"),
    ("repo", "Qwen3.8-Flash-Next-NVFP4", "<org>/<name>"),
    ("repo", "nvidia/../etc", "<org>/<name>"),
    ("gated", "auto", "true or false"),
    ("revision", "FC694B54FB0174E0913E6ADF86691EF85A4EAD47", "40"),
])
def test_a_malformed_source_field_is_refused(field, value, says):
    with pytest.raises(ValueError) as e:
        ModelSource.parse({**SOURCE, field: value}, "library/models.json: x: sources.weights")
    assert says in str(e.value) and "sources.weights" in str(e.value)


def test_an_unknown_or_missing_source_key_is_refused():
    with pytest.raises(ValueError, match="unknown"):
        ModelSource.parse({**SOURCE, "branch": "main"}, "w")
    with pytest.raises(ValueError, match="missing"):
        ModelSource.parse({k: v for k, v in SOURCE.items() if k != "gated"}, "w")


def test_the_variants_are_exactly_the_ones_the_row_declares():
    row = _row("qwen3.8-flash-next-tensorfold-nvfp4")            # no uncensored twin in the library
    assert "uncensored" not in row and row["sources"]["variants"] == {}
    row["sources"]["variants"]["uncensored"] = None
    row["sources"]["notes"]["variants.uncensored"] = "x"
    with pytest.raises(ValueError, match="variants.*uncensored.*declares none"):
        model_sources(row)
    twin = _row("qwen3.8-27b-nvidia-nvfp4")
    del twin["sources"]["variants"]["uncensored"]
    with pytest.raises(ValueError, match="variants.*must state uncensored"):
        model_sources(twin)


def test_the_weights_folder_is_the_one_the_reference_fleet_names():
    """The derived relative path IS the form lb/fleet.example.yml already writes for this checkpoint."""
    src = model_sources(_row("qwen3.8-flash-next-tensorfold-nvfp4")).weights
    assert (src.repo, src.revision) == ("nvidia/Qwen3.8-Flash-Next-NVFP4", "fc694b54fb0174e0913e6adf86691ef85a4ead47")
    fleet = yaml.safe_load((LB / "fleet.example.yml").read_text())
    assert src.relative_path("tensorfold-hf") == fleet["checkpoints"]["qwen3.8-flash-next-tensorfold-nvfp4"]["path"]
    mlx = model_sources(_row("qwen3.8-flash-next-tensorfold-mlx-mtp")).weights
    assert mlx.relative_path("tensorfold-hf") == fleet["checkpoints"]["qwen3.8-flash-next-tensorfold-mlx-mtp"]["path"]


@pytest.mark.parametrize("cache", ["", "/abs", "a/../b", "a b"])
def test_the_cache_folder_is_a_relative_path(cache):
    with pytest.raises(ValueError, match="hf_cache"):
        ModelSource.parse(SOURCE, "w").relative_path(cache)


# ── the shipped library ─────────────────────────────────────────────────────────────────────────────

def test_every_row_has_a_family_and_its_sources_load():
    for m in _models():
        assert isinstance(m.get("family"), str) and m["family"].strip(), m["id"]
        model_sources(m)


def test_a_row_without_a_family_is_refused_by_the_document():
    rows = _models()
    rows[0] = {k: v for k, v in rows[0].items() if k != "family"}
    with pytest.raises(ValueError, match=rf"{re.escape(rows[0]['id'])}: missing a `family`"):
        catalog_mod.library_row_checked(rows[0])


def test_a_27b_row_with_draft_null_and_a_note_loads():
    s = model_sources(_row("qwen3.8-27b-nvidia-nvfp4"))
    assert s.draft is None and s.notes["draft"]
    assert s.weights.repo == "nvidia/Qwen3.8-27B-NVFP4"


#: Every source the library STATES, pinned: each verified 2026-12-03 against the Hugging Face API
#: (`/api/models/<repo>/revision/<rev>`) and tied to the row by the repository's own record — a stage script's pin
#: (deploy/stage-*.sh, deploy/sglang-27b-tp2/stage-dflash2-draft.sh), the fleet example's snapshot folder, or the row's
#: own fact sources. A change here is a deliberate edit, never drift.
STATED = {
    ("qwen3.8-flash-next-tensorfold-nvfp4", "weights"): "nvidia/Qwen3.8-Flash-Next-NVFP4@fc694b54fb0174e0913e6adf86691ef85a4ead47",
    ("qwen3.8-flash-next-tensorfold-mlx-mtp", "weights"): "TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP@2b170fa6309d5d1ee380b35636075fac7945f286",
    ("qwen3.8-27b-tensorfold-nvfp4", "weights"): "nvidia/Qwen3.8-27B-NVFP4@482ca0f3832238542f8f5295dde86b5f22711d80",
    ("qwen3.8-27b-tensorfold-nvfp4", "draft"): "z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
    ("qwen3.8-27b-tensorfold-nvfp4", "variants.uncensored"): "edp1096/Huihui-RadixArk-Qwen3.8-27B-abliterated-NVFP4@21565d389fe573a32c1c425e0c7ade204ddb2263",
    ("qwen3.8-27b-tensorfold-mlx", "weights"): "TensorFold/Qwen3.8-27B-MLX-4bit@22d8d538154e0e5b6f8dcb1fcc74a60a0798104c",
    ("qwen3.8-27b-tensorfold-mlx", "draft"): "z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
    ("inkling-2-mini-tensorfold-nvfp4", "weights"): "thinkingmachines/Inkling-2-Mini@7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6",
    ("inkling-2-mini-tensorfold-nvfp4", "draft"): "incoai/Inkling-2-Mini-DFlash2@4f9088ea66c21f2b99ed657d1941c306b03e84d2",
    ("qwen3.8-27b-nvidia-nvfp4", "weights"): "nvidia/Qwen3.8-27B-NVFP4@482ca0f3832238542f8f5295dde86b5f22711d80",
    ("qwen3.8-27b-nvidia-nvfp4", "variants.uncensored"): "edp1096/Huihui-RadixArk-Qwen3.8-27B-abliterated-NVFP4@21565d389fe573a32c1c425e0c7ade204ddb2263",
    ("qwen3.8-27b-dflash2", "draft"): "z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
    ("qwen3.8-27b-sglang-dflash2", "weights"): "nvidia/Qwen3.8-27B-NVFP4@482ca0f3832238542f8f5295dde86b5f22711d80",
    ("qwen3.8-27b-sglang-dflash2", "draft"): "z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
    ("qwen3.8-27b-sglang-dflash2", "variants.uncensored"): "edp1096/Huihui-RadixArk-Qwen3.8-27B-abliterated-NVFP4@21565d389fe573a32c1c425e0c7ade204ddb2263",
    ("glm-5.3-flash-nvfp4", "weights"): "RedHatAI/GLM-5.3-Flash-NVFP4@18d55bfd5a2194887738da73753975c9d3842f46",
    ("deepseek-v4-flash-nvfp4", "weights"): "nvidia/DeepSeek-V4-Flash-0731-NVFP4@f1caa71142bd0be02f728c79f75042ac1e461579",
    ("mai-ui-2b", "weights"): "Tongyi-MAI/MAI-UI-2B@503050934809558c8dfd2ddedaf9621fa74ac2de",
    ("whisper-large-v3-turbo", "weights"): "openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
    ("faster-whisper-large-v3-turbo", "weights"): "dropbox-dash/faster-whisper-large-v3-turbo@0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
    ("faster-whisper-large-v3", "weights"): "Systran/faster-whisper-large-v3@edaa852ec7e145841d8ffdb056a99866b5f0a478",
    ("parakeet-tdt-0.6b-v3", "weights"): "nvidia/parakeet-tdt-0.6b-v3@541d1f99c6b0c3cd0b11a95167540bb8edefd82b",
    ("qwen4-35b-a3b-tensorfold-mlx", "weights"): "mlx-community/Qwen4-35B-A3B-4bit@8f55c0174eea7d6ee46ccaefdc1b59b219800209",
    ("qwen4-35b-a3b-tensorfold-nvfp4", "weights"): "RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103d0413640b83981af5b9cb932fd0e6d53",
    ("qwen4-35b-a3b-tensorfold-nvfp4", "draft"): "RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
    ("nemotron-3.5-decision-8b-nvfp4", "weights"): "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4@c6b695cf42f0130b159163e580d1af765c9fd804",
    ("nemotron-3.5-decision-8b-q8-gguf", "weights"): "dbirks/NVIDIA-Nemotron-3.5-Decision-8B-GGUF@3a8af44e3716e3bf0ee0fc62e019b4cb4a4dab67",
    ("qwen4-35b-a3b-uncensored-tensorfold-mlx", "weights"): "GaryHung/Qwen4-35B-A3B-Uncensored-MLX-4bit@b6d9e0288cd7a434b5a4c716489f3fdf15024c79",
    ("qwen4-35b-a3b-uncensored-tensorfold-nvfp4", "weights"): "stien95/Qwen4-35B-A3B-Uncensored-NVFP4@2ff264aafae68cf976a15b2079c34a0d0908fa47",
    ("qwen4-35b-a3b-uncensored-tensorfold-nvfp4", "draft"): "RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
    ("inkling-2-mini-derisked-tensorfold-nvfp4", "weights"): "Blackfrost-AI/Inkling-2-Mini-Derisked@c352150aacc7d0ca4f6e4f4994cfe39b1077daa8",
    ("inkling-2-mini-derisked-tensorfold-nvfp4", "draft"): "incoai/Inkling-2-Mini-DFlash2@4f9088ea66c21f2b99ed657d1941c306b03e84d2",
    ("qwen3.8-flash-next-fp4-abliterated-tensorfold", "weights"): "lflare/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD-Abliterated@8d96cc1d2641b32a680a51a2a9894b45fb2ba30f",
}


def test_the_stated_sources_are_exactly_the_verified_ones():
    got = {}
    for m in _models():
        for role, src in model_sources(m).roles().items():
            if src is not None:
                got[(m["id"], role)] = src.key
    assert got == STATED
    assert all(HEX40.fullmatch(k.split("@")[1]) for k in got.values())


#: The stated sources whose tie to the staged bytes lives in the row's OWN fact text (the rest are tied by a stage
#: script's pin or the fleet example's snapshot folder): the revision a fetch lands on is the one the row's facts were
#: read from only if the row says what was compared against the staged copy, and when.
ROW_TIED = {
    ("qwen3.8-27b-tensorfold-nvfp4", "variants.uncensored"): "2026-12-03",
    ("qwen3.8-27b-nvidia-nvfp4", "variants.uncensored"): "2026-12-03",
    ("qwen3.8-27b-sglang-dflash2", "variants.uncensored"): "2026-12-03",
    ("qwen3.8-27b-tensorfold-mlx", "weights"): "2026-12-03",
    ("whisper-large-v3-turbo", "weights"): "2026-12-03",
    ("inkling-2-mini-tensorfold-nvfp4", "weights"): "2026-11-30",
    ("inkling-2-mini-tensorfold-nvfp4", "draft"): "2026-12-04",
    ("qwen4-35b-a3b-tensorfold-mlx", "weights"): "2026-12-08",
    ("qwen4-35b-a3b-tensorfold-nvfp4", "weights"): "2026-12-09",
    ("qwen4-35b-a3b-tensorfold-nvfp4", "draft"): "2026-12-09",
}


@pytest.mark.parametrize("key", sorted(ROW_TIED))
def test_a_row_tied_source_names_its_revision_and_the_comparison_date_in_the_rows_own_facts(key):
    mid, role = key
    row = _row(mid)
    rev = STATED[key].split("@")[1]
    text = json.dumps({k: v for k, v in row.items() if k != "sources"})
    tie = [s for s in re.findall(r'"(?:source|calibration)": "((?:[^"\\]|\\.)*)"', text) if rev[:8] in s]
    assert tie, f"{mid} {role}: no fact source names revision {rev[:8]}"
    assert any(ROW_TIED[key] in s for s in tie), f"{mid} {role}: the tie names no comparison date {ROW_TIED[key]}"


# ── a stated source → fetchable, not absent ───────────────────────────────────────────────────────

NO_CHECKPOINTS = ("gateway: {box: solo}\nmemory_free: {ram_gib: 5, vram_gib: 0.5}\nbox_groups: {solo: {boxes: [solo]}}\nboxes:\n  solo: {hostname: s, platform: linux/amd64, cards: [{index: 0, type: rtx5090, "
                  "serves: true}]}\nservers: {}\nload_balancers: {}\ncheckpoints: {}\n")


def _unstaged(tmp_path) -> ModelCatalog:
    f = tmp_path / "fleet.yml"
    f.write_text(NO_CHECKPOINTS)
    return ModelCatalog.load(deployment=catalog_deployment_of(f))


def test_a_sourced_model_the_fleet_has_not_staged_is_fetchable_not_absent(tmp_path):
    f = tmp_path / "fleet.yml"
    f.write_text(NO_CHECKPOINTS)
    doc = document(catalog_deployment_of(f))
    assert "qwen3.8-flash-next-tensorfold-nvfp4" in doc["fetchable"]
    assert "qwen3.8-flash-next-tensorfold-nvfp4" not in doc["absent"]
    assert "nvidia/Qwen3.8-Flash-Next-NVFP4@fc694b54fb01" in doc["fetchable"]["qwen3.8-flash-next-tensorfold-nvfp4"]
    assert set(doc["fetchable"]).isdisjoint(doc["absent"])
    assert set(doc["fetchable"]) | set(doc["absent"]) == {m["id"] for m in _models()}


def test_an_unsourced_model_stays_absent_saying_what_is_unknown(tmp_path):
    f = tmp_path / "fleet.yml"
    f.write_text(NO_CHECKPOINTS)
    doc = document(catalog_deployment_of(f))
    why = doc["absent"]["qwen3.8-27b-dflash2"]
    assert "checkpoints.qwen3.8-27b-dflash2.path" in why and "sources.weights" in why


def test_a_model_whose_recipe_needs_a_drafter_with_no_source_stays_absent_naming_the_role(tmp_path, monkeypatch):
    """Planted: every shipped recipe that drafts has its drafter sourced (Inkling's since 2026-12-04), so the shipped
    Inkling row is given back the null drafter it had — its weights sourced, its recipe drafting."""
    real = catalog_mod._library

    def planted(name, key):
        rows = copy.deepcopy(real(name, key))
        if name == "models.json":
            row = next(r for r in rows if r["id"] == "inkling-2-mini-tensorfold-nvfp4")
            row["sources"]["draft"] = None
            row["sources"]["notes"]["draft"] = "test: no published drafter"
            row["sources"]["licenses"].pop("draft")
        return rows
    monkeypatch.setattr(catalog_mod, "_library", planted)
    f = tmp_path / "fleet.yml"
    f.write_text(NO_CHECKPOINTS)
    doc = document(catalog_deployment_of(f))
    assert "sources.draft" in doc["absent"]["inkling-2-mini-tensorfold-nvfp4"]


def test_the_inkling_drafter_is_sourced_so_the_model_is_fetchable(tmp_path):
    f = tmp_path / "fleet.yml"
    f.write_text(NO_CHECKPOINTS)
    doc = document(catalog_deployment_of(f))
    assert "inkling-2-mini-tensorfold-nvfp4" not in doc["absent"]
    assert model_sources(_row("inkling-2-mini-tensorfold-nvfp4")).draft.repo == "incoai/Inkling-2-Mini-DFlash2"


def test_a_fetchable_model_is_a_store_model_and_still_says_why_it_is_not_staged_by_hand(tmp_path):
    """Since provisioning (vllm_lb/provision.py): a fetchable model's folder is KNOWN — the standard layout in a box's
    store — so the catalog carries it as a store model (a recipe server launches it from there once provisioned); why
    it is not staged by hand stays said, and a server written by hand naming it is refused in those words
    (`test_a_server_naming_a_fetchable_model_is_refused_naming_why`)."""
    catalog = _unstaged(tmp_path)
    assert not catalog.error
    assert "qwen3.8-27b-sglang-dflash2" in catalog.fetchable
    spec = catalog.get("qwen3.8-27b-sglang-dflash2")
    assert spec.in_store and spec.path == library_sources()["qwen3.8-27b-sglang-dflash2"].weights.hub_path
    why = catalog.fetchable["qwen3.8-27b-sglang-dflash2"]
    assert "not on any box yet" in why and "z-lab/Qwen3.8-27B-DFlash2" not in why
    assert "nvidia/Qwen3.8-27B-NVFP4@482ca0f38322" in why
    assert catalog.unstaged("qwen3.8-27b-sglang-dflash2") == catalog.fetchable["qwen3.8-27b-sglang-dflash2"]
    assert catalog.unstaged("qwen3.8-27b-dflash2") == catalog.absent["qwen3.8-27b-dflash2"]
    assert catalog.unstaged("nope") is None


def test_a_server_naming_a_fetchable_model_is_refused_naming_why():
    text = NO_CHECKPOINTS.replace("servers: {}", "servers:\n  node:\n    load_balancer: chat\n    control: none\n"
                                  "    protocols: [anthropic_messages, openai_chat]\n    model: mai-ui-2b\n"
                                  "    url: http://127.0.0.1:8000\n    boxes: [solo]")
    with pytest.raises(ValueError) as e:
        parse_fleet(text, "fleet.yml")
    assert "mai-ui-2b is not staged in this deployment" in str(e.value) and "not on any box yet" in str(e.value)
    assert "checkpoints.mai-ui-2b.path" in str(e.value)


def test_a_staged_model_carries_its_family_and_the_library_its_sources():
    spec = ModelCatalog.load().get("qwen3.8-flash-next-tensorfold-nvfp4")
    assert spec is not None and spec.family == "Qwen3.8 Flash-Next"
    sources = library_sources()
    assert set(sources) == {m["id"] for m in _models()}
    assert sources[spec.id].weights.key == STATED[("qwen3.8-flash-next-tensorfold-nvfp4", "weights")]


def test_a_twin_the_fleet_does_not_stage_still_loads_and_its_source_stays_the_librarys():
    """A fleet staging a model without its twin (tests/demo/fleet.kv.demo.yml): the document drops the twin's block
    from the row it resolves, and the library's sources — which the row no longer carries — are untouched."""
    dep = catalog_deployment_of(LB / "tests" / "demo" / "fleet.kv.demo.yml")
    assert dep.checkpoints["qwen3.8-27b-sglang-dflash2"].uncensored is None
    catalog = ModelCatalog.load(deployment=dep)
    assert not catalog.error and catalog.get("qwen3.8-27b-sglang-dflash2").uncensored is None
    assert library_sources()["qwen3.8-27b-sglang-dflash2"].variants["uncensored"] is not None


# ── the licences: what a published checkpoint may be used and passed on under ─────────────────────────

def test_every_row_states_a_sourced_licence_for_its_weights_and_each_sourced_role():
    """`sources.licenses`: one {value, source} for the weights (ALWAYS — a row with no published weights states its
    derivative's licence and what it is derived from) and for each role that has a source. A recipe's NOTICE is
    written from these (vllm_lb/recipe_dirs.py), so none is guessed or left out."""
    for row in _models():
        s = model_sources(row)
        with_source = {role for role, src in s.roles().items() if src is not None}
        assert set(s.licenses) == {"weights"} | with_source, row["id"]
        for role, lic in s.licenses.items():
            assert lic.value.strip() and lic.value.lower() != "unknown", (row["id"], role)
            assert lic.source.strip(), (row["id"], role)


@pytest.mark.parametrize("edit, says", [
    (lambda s: s.pop("licenses"), "missing"),
    (lambda s: s["licenses"].pop("weights"), "sources.licenses must state weights"),
    (lambda s: s["licenses"].update(draft={"value": "mit", "source": "x"}), "sources.licenses.draft: the role has no source"),
    (lambda s: s["licenses"]["weights"].update(source=""), "sources.licenses.weights"),
    (lambda s: s["licenses"]["weights"].update(value="unknown"), "never `unknown`"),
])
def test_a_missing_stray_or_unsourced_licence_is_refused_naming_the_role(edit, says):
    row = _row("qwen3.8-flash-next-tensorfold-nvfp4")
    edit(row["sources"])
    with pytest.raises(ValueError, match=re.escape(says)):
        model_sources(row)


def test_an_inherited_licence_states_its_chain_to_the_card_that_states_it():
    """A licence the checkpoint's own card does not state (none, only upstream terms, or no published weights) is
    inherited, and its source says so: "not stated …", then the pinned checkpoint whose card states it, and the value."""
    inherited = 0
    for row in _models():
        for role, lic in model_sources(row).licenses.items():
            if not lic.source.startswith("not stated"):
                assert lic.source.startswith("the model card of "), (row["id"], role, lic.source)
                continue
            inherited += 1
            m = re.search(r"([\w.-]+/[\w.-]+@[0-9a-f]{40}), whose card states ", lic.source)
            assert m, (row["id"], role)
            assert lic.value.split("-")[0] in lic.source.split("whose card states ", 1)[1], (row["id"], role)
            # the chain is DATA too: the pinned base whose card states it, the one the NOTICE names
            assert lic.inherited_from == m.group(1), (row["id"], role)
    assert inherited == 9       # the Q8_0 GGUF conversion, whose card was not read (2026-12-17); and 8: the Derisked Inkling once: its own model, a version of the recipe (no variant, 2026-12-16)
    assert all(lic.inherited_from is None for row in _models() for lic in model_sources(row).licenses.values()
               if lic.source.startswith("the model card of "))


@pytest.mark.parametrize("value, says", [
    ("../..@739e3c5b89849f6c238ce1e5b70008612ae42cdd", "inherited_from must be <org>/<name>@<40-hex revision>"),
    ("./x@739e3c5b89849f6c238ce1e5b70008612ae42cdd", "inherited_from must be <org>/<name>@<40-hex revision>"),
    ("huihui-ai/Qwén3.8@739e3c5b89849f6c238ce1e5b70008612ae42cdd", "inherited_from must be <org>/<name>@<40-hex revision>"),
    ("hui/x/y@739e3c5b89849f6c238ce1e5b70008612ae42cdd", "inherited_from must be <org>/<name>@<40-hex revision>"),
    ("huihui-ai/Huihui-Qwen3.8-27B-abliterated", "inherited_from must be <org>/<name>@<40-hex revision>"),
    ("huihui-ai/x@main", "inherited_from must be <org>/<name>@<40-hex revision>"),
    ("", "inherited_from must be <org>/<name>@<40-hex revision>"),
])
def test_an_inherited_licences_base_is_a_pinned_checkpoint(value, says):
    row = copy.deepcopy(next(r for r in _models() if r["id"] == "qwen3.8-27b-nvidia-nvfp4"))
    row["sources"]["licenses"]["weights"]["inherited_from"] = value
    with pytest.raises(ValueError, match=re.escape(says)):
        model_sources(row)



def test_an_inherited_pin_is_held_to_the_same_repo_rule_as_a_source():
    """One definition of `<org>/<name>` (catalog.repo_ok, ModelSource.parse's): an inherited_from that passes is a repo a
    source could name, at a full revision."""
    from vllm_lb.catalog import repo_ok
    good = "huihui-ai/Huihui-Qwen3.8-27B-abliterated@739e3c5b89849f6c238ce1e5b70008612ae42cdd"
    row = copy.deepcopy(next(r for r in _models() if r["id"] == "qwen3.8-27b-nvidia-nvfp4"))
    row["sources"]["licenses"]["variants.uncensored"]["inherited_from"] = good
    assert model_sources(row).licenses["variants.uncensored"].inherited_from == good
    assert repo_ok("huihui-ai/Huihui-Qwen3.8-27B-abliterated")
    assert not any(repo_ok(r) for r in ("../..", "./x", "a/..", "Qwén/x", "a/b/c", "a", "-a/b"))
