"""HOW A BOX'S GPU MEMORY IS READ — one class per memory model, and the one rule that picks between them.

The boxes that send hardware samples (hw.py) have GPU memory of two different KINDS:

  UnifiedMemory   the GPU's memory IS the box's RAM. A GB10 (DGX Spark) has 128 GB of LPDDR5X that its Arm cores
                  and its GPU share; nvidia-smi has no VRAM of its own to report there (`[N/A]`), and the sender
                  turns that into `vram_used_mb: 0, vram_total_mb: 0`. An APU's iGPU (the Radeon 8060S: "Dynamic +
                  carveout") takes the box's RAM too, beside a small carve-out rocm-smi calls VRAM. Neither is a
                  figure, so the memory read is the box's own `ram_used_mb` / `ram_total_mb`.
  DiscreteMemory  each card has VRAM of its own: an RTX 5090's 32 GB beside the host's RAM. The box's figure is the
                  cards' VRAM SUMMED — the aggregate every reader of /lb/status takes — and each card is its own row.

WHICH ONE a box is, is NAMED — by its cards' hardware types in the deployment's fleet file (vllm_lb/fleet.py) — never
inferred from what its sender reports: a GB10's 0/0, an APU's carve-out and a dead GPU CLI's empty list all look alike
on the wire, and a box that names no card claims no memory model at all.

The model also decides how a box's GPUs are DRAWN (`rows`): a unified box has ONE GPU row — the box's GPU, its memory
the MEM row the card already shows — and a discrete box one row per card, each with its own utilisation and its own
VRAM line (operator, 2026-10-11: two cards' VRAM summed is no card's). The panel draws the rows it is given and never
asks which kind of box it is.

A third kind of memory is a third subclass with its own tests. A caller never asks `if unified:` — it asks the
model (`read`), and the model answers for its kind.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _num(value: Any) -> float | int | None:
    """A number, or None. Booleans are not numbers here (`True` would read as 1 MB)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


@dataclass(frozen=True)
class GpuRow:
    """One GPU row of a box's machine tile: its ring's `label`, the card it reads (`card`: nvidia-smi's index, None =
    the box's one GPU), and whether it has a VRAM line of its own (`vram`)."""

    label: str
    card: int | None
    vram: bool


#: GiB in a GB as a spec sheet prints memory (10^9 bytes).
GIB_PER_GB = 1e9 / 2**30


class MemoryModel:
    """One kind of GPU memory: how a box's memory figure is read off its hardware sample, and how its GPUs are drawn."""

    #: True where the GPU's memory is the box's own RAM — what `/lb/status` reports as `mem_unified`.
    unified = False
    #: The family's name — `/lb/status.hardware[box].memory`, a type file's `memory:` — so no caller has to ask
    #: `unified` to say which one a box is.
    name = ""
    #: What a type's `memory_gb` IS to its GPU in this family — the memory an engine's gpu_memory_utilization is a
    #: fraction of (HardwareProfile.gpu_memory).
    holds = ""
    #: Why a KV TIER IN THE HOST'S RAM (vLLM --kv-offloading-size: the native OffloadingConnector, a pinned region in
    #: the host's /dev/shm) adds nothing in this family — "" where it is a second, larger pool beside the GPU's own
    #: memory. The fleet refuses the tier in these words (fleet.py `_ram_tier`), never by asking which family it is.
    ram_tier_refusal = ""
    #: The type fact a launch's gpu_memory_utilization is a fraction of here (HardwareProfile.gpu_memory), and what it
    #: is, in words.
    fraction_of = ""
    fraction_holds = ""

    def pool_problem(self, box, pool_gib: float) -> str:
        """Why a GPU pool of `pool_gib` cannot be had on `box` beyond what its card's own figures say — "" when it can."""
        raise NotImplementedError

    def shared_pool(self, box) -> tuple[int | None, str]:
        """`(GiB, "")`: the ONE pool engines of several clusters on `box` share, summed against it (fleet.share_problem)
        — or `(None, why)`: the box has none, and one cluster holds it whole."""
        raise NotImplementedError

    def box_ram_refused(self, card_type) -> str:
        """Why a box of this card type may NOT state its own RAM (`boxes.<b>.ram_gib`) — "" where it may."""
        raise NotImplementedError

    def pool_of(self, box_name: str, serving, ram_gib, ram_free: float, vram_free: float,
                whose: str) -> tuple[float | None, str]:
        """THE BOX'S SHARED POOL, GiB, and how it was had — its memory less what is kept free (`ram_free` of RAM,
        `vram_free` of a card's VRAM, both from `whose`) — or (None, why). `serving`: the box's serving cards; `ram_gib`:
        the box's own stated RAM. ValueError where the fleet must state something it does not."""
        raise NotImplementedError

    def read(self, sample: dict, gpus: list) -> tuple[float | int | None, float | int | None]:
        """`(used_mb, total_mb)` of the GPU's memory on the box `sample` came from; None where the wire did
        not send it. `gpus` is the sample's card list, as the receiver already took it out."""
        raise NotImplementedError

    def rows(self, cards: tuple[int, ...]) -> tuple[GpuRow, ...]:
        """The machine tile's GPU rows for a box whose cards are `cards` (nvidia-smi indices, the fleet's)."""
        raise NotImplementedError


class UnifiedMemory(MemoryModel):
    """The GPU's memory IS the box's RAM (a GB10). One pool, so one figure: the RAM the box reports."""

    unified = True
    name = "unified"
    holds = "the box's RAM, which its GPU shares"
    #: What a launch's gpu_memory_utilization is a FRACTION OF on this family: the GPU pool vLLM measures at start
    #: (the type's `visible_gib`) — an APU's spec states no size, and the box's RAM is shared with everything on it.
    fraction_of, fraction_holds = "visible_gib", "the GPU pool vLLM measures, carved from the box's RAM"
    ram_tier_refusal = ("unified memory: the host RAM is the GPU's own pool, so a KV tier in it takes the very memory "
                        "the KV pool lives in instead of adding a second one")

    def read(self, sample: dict, gpus: list) -> tuple[float | int | None, float | int | None]:
        return _num(sample.get("ram_used_mb")), _num(sample.get("ram_total_mb"))

    def rows(self, cards: tuple[int, ...]) -> tuple[GpuRow, ...]:
        """ONE row: the box's GPU. Its memory is the box's RAM — the MEM row — so it has no VRAM line."""
        return (GpuRow("GPU", None, False),)

    def pool_problem(self, box, pool_gib: float) -> str:
        """THE BOX BOUNDS THE POOL: a GPU pool of `pool_gib` (util × the measured pool) is carved from `box`'s own RAM,
        which the LB, the chat, the broker's work share — and vLLM's own start check does not guard it (on an APU it
        reads the pool's free figure, ~29 GiB above the box's free RAM, measured 2026-10-17). So a pool above the box's
        shared pool (`Box.pool_gib`: its RAM less the fleet's `memory_free`) is refused in its numbers."""
        bound = getattr(box, "pool_gib", None)
        if bound is None:
            return (f"box {box.name} has unified memory — a GPU pool is carved from its own RAM — and its pool is not "
                    f"known ({box.pool_said}), so no launch on it can be bounded")
        if pool_gib > bound:
            return (f"a {pool_gib:.2f} GiB GPU pool > box {box.name}'s {bound:g} GiB ({box.pool_said}): the pool is "
                    f"the box's own RAM — lower gpu_memory_utilization")
        return ""

    def box_ram_refused(self, card_type) -> str:
        if card_type.memory_gb.known:
            return (f"its {card_type.key} states the box's memory ({card_type.memory_gb.value} GB: "
                    f"{card_type.memory_gb.source})")
        return ""

    def pool_of(self, box_name, serving, ram_gib, ram_free, vram_free, whose):
        """Its RAM — the card type's stated memory_gb, else the box's own `ram_gib` — less `ram_free`."""
        t = serving[0].type
        if t.memory_gb.known:
            total, said = t.memory_gb.value * GIB_PER_GB, f"{t.memory_gb.value:g} GB of RAM ({t.key})"
        elif ram_gib is not None:
            total, said = ram_gib, f"{ram_gib:g} GiB of RAM (boxes.{box_name}.ram_gib)"
        else:
            # DECLARED, NOT RUN: a box whose RAM nothing states has no pool — its servers' launches are refused naming
            # the key (each blocks only itself), never a guessed size
            return None, (f"its {t.key} shares the box's own RAM and states no memory of its own, and "
                          f"boxes.{box_name}.ram_gib states none")
        return _less(box_name, total, said, ram_free, f"{whose}.ram_gib")

    def shared_pool(self, box) -> tuple[float | None, str]:
        """Every node's pool on the box is carved from its one RAM: its RAM less what the fleet keeps free."""
        bound = getattr(box, "pool_gib", None)
        return (bound, "" if bound is not None else f"box {box.name}'s pool is not known ({box.pool_said})")


class DiscreteMemory(MemoryModel):
    """Each card has VRAM of its own. The box's figure is the VRAM of the cards that report a total, summed."""

    unified = False
    name = "discrete"
    holds = "its own VRAM"
    fraction_of, fraction_holds = "memory_gb", "its own VRAM"

    def read(self, sample: dict, gpus: list) -> tuple[int, int]:
        used = total = 0
        for g in gpus:
            if isinstance(g, dict) and (_num(g.get("vram_total_mb")) or 0) > 0:
                total += int(g["vram_total_mb"])
                used += int(_num(g.get("vram_used_mb")) or 0)
        return used, total

    def rows(self, cards: tuple[int, ...]) -> tuple[GpuRow, ...]:
        """One row per card, in index order, each with a VRAM line of its own."""
        return tuple(GpuRow(f"GPU {i}", i, True) for i in sorted(cards))

    def pool_problem(self, box, pool_gib: float) -> str:
        """A discrete card's pool is its own VRAM: the box's RAM bounds nothing of it."""
        return ""

    def box_ram_refused(self, card_type) -> str:
        return f"its {card_type.key} has VRAM of its own: the box's RAM is no GPU pool"

    def pool_of(self, box_name, serving, ram_gib, ram_free, vram_free, whose):
        """Its ONE serving card's VRAM (memory_gb) less `vram_free`; several serving cards: none shared."""
        t = serving[0].type
        if len(serving) != 1:
            return None, "each serving card has VRAM of its own"
        if not t.memory_gb.known:
            return None, f"its {t.key} states no VRAM ({t.memory_gb.source})"
        return _less(box_name, t.memory_gb.value * GIB_PER_GB, f"{t.memory_gb.value:g} GB of VRAM ({t.key})",
                     vram_free, f"{whose}.vram_gib")

    def shared_pool(self, box) -> tuple[float | None, str]:
        """The box's ONE serving card's VRAM less what the fleet keeps free (`Box.pool_gib`, `memory_free.vram_gib`):
        engines on that card share it. A box of several serving cards has none (each card is its own)."""
        bound = getattr(box, "pool_gib", None)
        return (bound, "" if bound is not None else f"box {box.name} has no one shared pool ({box.pool_said})")


def _less(box_name: str, total: float, said: str, keep: float, key: str) -> tuple[float, str]:
    if total - keep <= 0:
        raise ValueError(f"{key} keeps {keep:g} GiB free of box {box_name}'s {said}: nothing left to share")
    return round(total - keep, 2), f"{said} less {keep:g} GiB kept free ({key})"


UNIFIED = UnifiedMemory()
DISCRETE = DiscreteMemory()

