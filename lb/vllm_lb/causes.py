"""WHY A RECIPE CANNOT BE PLACED OR STARTED, AS A MACHINE KIND (the Fleet board's picker, its grey boxes and a refused
Start; design review of the board, 2026-12-03: "7 of 9 grey rows show the gateway's raw reason cut off at two lines").

The gateway's reasons are sentences written for the operator, and they stay the source of truth: the board shows each
one whole behind a "why". What the board shows FIRST is a short plain label per KIND — and the kind is stated by the
code that wrote the sentence, never parsed back out of it in the browser (a reworded sentence would silently change
the label, or hide it).

`Why` is a `str` that carries its `kind`: every function that already answered a reason as a string ("" when there is
none) answers a Why instead, so every caller, test and log that reads it as text is unchanged, and the few that build
an API answer read `.kind` beside it (`kind_of`). A reason joined from several (`"; ".join`) is a new Why with the kind
of its first cause — the one the operator acts on first.

`KINDS` is the CLOSED SET the code produces, each with where it comes from. A new kind is added here, produced where
its sentence is written, and labelled in fleet_board.js `FB_KINDS` (tests/test_causes.py pins all three ways: every
kind produced is listed, every listed kind is produced by a test, the page labels exactly these). A kind the page does
not know is shown as the whole sentence, so nothing is hidden.
"""
from __future__ import annotations

#: kind → where the code states it (the page's label lives in fleet_board.js FB_KINDS).
KINDS = {
    "no_fit": "placement: the recipe's targets do not fit the box group's shape (needs N linked boxes of a type)",
    "untested": "recipes.unlit: the target has no tested settings",
    "image_pin": "recipes.pin_problem: the image pin is incomplete or cannot be read",
    "no_source": "recipes.unlit: a checkpoint role (weights, draft, a variant) has no source to fetch it from",
    "box_unwired": "placement._head_problem: the fleet file states no api_address, api_port or ssh the start needs",
    "box_busy": "placement: a box is held by another server, or the head is busy and needed to prepare the recipe",
    "box_setup": "cluster_run.unset_on: box setup has not passed on a box",
    "store_foreign": "placement.provision: the head's store holds another checkpoint at the standard path",
    "no_store": "inventory.store_dir: the box states no storage folders in the fleet file",
    "no_disk_bound": "placement._disk_refusal: the fleet file states no health.disk_full_pct",
    "disk_unmeasured": "placement._disk_refusal: the box's probe did not report or measure the disk written to",
    "disk_full": "placement._disk_refusal: the disk written to is past health.disk_full_pct",
    "unreachable": "servers_api.look_at / placement.image_steps: a box did not answer the probe of what it holds (its "
                   "docker, its images store), or was never probed",
    "no_image": "placement.image_steps: the image matrix names no image for the target",
}


class Why(str):
    """A reason sentence that carries its machine `kind` (see the module). Falsy when empty, like the "" it replaces."""

    kind: str
    #: The box the cause is about, when it is one box's (a refusal's `box`: the board links its folders) — else None.
    box: str | None

    def __new__(cls, text: str, kind: str, box: str | None = None) -> "Why":
        if kind not in KINDS:
            raise ValueError(f"no cause kind {kind!r}: the kinds are {', '.join(KINDS)} (vllm_lb/causes.py)")
        out = super().__new__(cls, text)
        out.kind, out.box = kind, box
        return out


def kind_of(reason) -> str | None:
    """The kind `reason` carries — None for a plain string or an empty reason (the page then shows the whole text)."""
    return getattr(reason, "kind", None) if reason else None


def joined(reasons, sep: str = "; ", prefix: str = "") -> str:
    """`prefix + sep.join(reasons)` as a Why of the first reason's kind ("" for none) — see the module."""
    reasons = [r for r in reasons if r]
    if not reasons:
        return ""
    text = prefix + sep.join(reasons)
    kind = kind_of(reasons[0])
    return Why(text, kind, reasons[0].box) if kind else text
