"""The machine kind of every reason a recipe cannot be placed or started (vllm_lb/causes.py): a closed set, each kind
stated by the code that writes its sentence and labelled by the board (fleet_board.js FB_KINDS) — never parsed back
out of the words. Pinned three ways: every kind the code states is listed, every listed kind is produced (and asserted
by a test), the page labels exactly the listed kinds."""
from __future__ import annotations

import pathlib
import re
from types import SimpleNamespace

import pytest

from vllm_lb import causes, placement
from vllm_lb.causes import KINDS, Why, joined, kind_of

LB = pathlib.Path(__file__).resolve().parent.parent
SRC = LB / "vllm_lb"
TESTS = LB / "tests"


def test_a_why_is_the_sentence_it_was_and_carries_its_kind():
    w = Why("box b states no store: set boxes.b.storage.images", "no_store")
    assert w == "box b states no store: set boxes.b.storage.images" and isinstance(w, str) and w.kind == "no_store"
    assert kind_of(w) == "no_store" and kind_of("plain words") is None and kind_of("") is None
    with pytest.raises(ValueError, match="no cause kind 'made_up'"):
        Why("x", "made_up")


def test_joined_reasons_take_the_first_reasons_kind():
    j = joined([Why("a", "image_pin"), Why("b", "no_source")], prefix="not yet: ")
    assert j == "not yet: a; b" and j.kind == "image_pin"
    assert joined([]) == "" and kind_of(joined(["", ""])) is None


def test_the_disk_refusals_name_their_kind():
    fleet = SimpleNamespace(health=SimpleNamespace(disk_full_pct=90))
    unmeasured = SimpleNamespace(disk=lambda box, d: None)
    assert placement._disk_refusal(fleet, unmeasured, "b", None, "x").kind == "disk_unmeasured"
    assert placement._disk_refusal(fleet, unmeasured, "b", "/d", "x").kind == "disk_unmeasured"
    assert placement._disk_refusal(SimpleNamespace(health=None), unmeasured, "b", "/d", "x").kind == "no_disk_bound"
    full = SimpleNamespace(disk=lambda box, d: 95)
    assert placement._disk_refusal(fleet, full, "b", "/d", "x").kind == "disk_full"


def test_a_target_the_image_matrix_names_no_image_for_is_refused_as_no_image(monkeypatch):
    def none(*a, **k):
        raise ValueError("the image matrix names no image for it")
    monkeypatch.setattr(placement, "image_of", none)
    (step,) = placement.image_steps(None, None, ("b1",), fleet=None, inventory=None, pins_dir=None)
    assert step["refused_kind"] == "no_image" and step["refused"] == "the image matrix names no image for it"


def _stated() -> set[str]:
    """Every kind the gateway's code states: a `Why(…, "<kind>")`, a `"refused_kind": "<kind>"`, a kind chosen in a
    conditional (`"<a>" if … else "<b>"`) next to a Why, or the unprobed POST refusal."""
    out = set()
    for f in SRC.rglob("*.py"):
        if f.name == "causes.py":
            continue
        text = f.read_text()
        out |= set(re.findall(r'"([a-z_]+)"', text)) & set(KINDS)
    return out


def test_every_listed_kind_is_stated_by_the_code_and_asserted_by_a_test():
    assert _stated() == set(KINDS), f"listed but stated nowhere: {set(KINDS) - _stated()}"
    tested = "".join(f.read_text() for f in TESTS.glob("test_*.py") if f.name != "test_causes.py") + \
        (TESTS / "test_causes.py").read_text().split("def _stated", 1)[0]
    missing = [k for k in KINDS if not re.search(rf'== "{k}"|"{k}"\)', tested)]
    assert not missing, f"kinds no test asserts: {missing}"


def test_the_board_labels_exactly_the_listed_kinds():
    js = (SRC / "static" / "fleet_board.js").read_text()
    block = re.search(r"const FB_KINDS = \{(.*?)\n\};", js, re.S)
    assert block, "fleet_board.js states its labels as `const FB_KINDS = { … };`"
    labelled = set(re.findall(r"^\s+([a-z_]+):", block.group(1), re.M))
    assert labelled == set(KINDS), f"labelled, not listed: {labelled - set(KINDS)}; listed, not labelled: {set(KINDS) - labelled}"
    assert causes.__doc__ and "FB_KINDS" in causes.__doc__
