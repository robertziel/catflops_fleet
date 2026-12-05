"""EVERY FLEET FILE THIS REPOSITORY COMMITS LOADS — the shipped examples (lb/fleet*.example.yml) and the demo harness's
fleets (lb/tests/demo/fleet*.demo.yml), each through the gateway's own loader (`fleet.parse_fleet`).

WHY: a demo fleet is read only when somebody runs the demo, so a key the loader starts to require (a server's
`protocols`, say) leaves it stale without any gate noticing — and the UX audit that runs on it can no longer be
reproduced from the branch. Here a stale file fails the suite, naming the file and the loader's own reason."""
from __future__ import annotations

from pathlib import Path

import pytest

from vllm_lb.fleet import parse_fleet

LB = Path(__file__).resolve().parents[1]
FLEETS = sorted(LB.glob("fleet*.example.yml")) + sorted((LB / "tests" / "demo").glob("fleet*.demo.yml"))


def test_the_committed_fleets_are_found():
    names = {p.name for p in FLEETS}
    assert {"fleet.example.yml", "fleet.demo.yml", "fleet.kv.demo.yml", "fleet.load.demo.yml",
            "fleet.board.demo.yml"} <= names, names


@pytest.mark.parametrize("path", FLEETS, ids=lambda p: p.name)
def test_a_committed_fleet_file_loads(path):
    fleet = parse_fleet(path.read_text(), path.name)
    assert fleet.boxes, f"{path.name} declares no box"
