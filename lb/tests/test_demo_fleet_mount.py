"""THE DEMO HARNESS SAVES ROUTE CHANGES LIKE PRODUCTION (lb/tests/demo/up.sh).

The gateway writes its fleet file (vllm_lb/fleet_store.py) and so needs its DIRECTORY mounted read-write — a file
mounted alone is a mount point an atomic rename cannot replace (EBUSY), and a read-only one refuses every write. A
demo that mounted its fleet file that way could show a drag but never save it. So each instance gets a fleet volume
of its own (demo-env.sh `fvol`), seeded from the demo fleet at each up and mounted at /etc/vllm-lb as production
mounts lb/fleet/ — never the repository's lb/fleet/, never the committed demo file — and down.sh removes it with the
instance's other labelled volumes.
"""
from __future__ import annotations

import re
from pathlib import Path

DEMO = Path(__file__).resolve().parent / "demo"


def _code(name: str) -> str:
    return "\n".join(line for line in (DEMO / name).read_text().splitlines() if not line.lstrip().startswith("#"))


def test_each_instance_has_its_own_fleet_volume():
    env = _code("demo-env.sh")
    assert re.search(r'^fvol="fleet-demo-fleet-\$id"$', env, re.M), "a fleet volume per instance id"


def test_the_gateway_mounts_the_fleet_directory_read_write_and_never_a_file():
    up = _code("up.sh")
    lb_run = up[up.index('run --name "$lbname"'):].split("\n  \"$image\"", 1)[0]
    assert '-v "$fvol":/etc/vllm-lb ' in lb_run and "LB_FLEET=/etc/vllm-lb/fleet.yml" in lb_run
    assert "/etc/vllm-lb/fleet.yml:ro" not in up and ":/etc/vllm-lb:ro" not in up, "read-only: no write could land"
    assert not re.search(r'-v "\$here/\$fleet":', up), "the committed demo file is never mounted, so never written"
    assert "$lb/fleet" not in up and "../fleet" not in up, "never the repository's own fleet directory"


def test_the_fleet_volume_is_labelled_seeded_before_the_gateway_and_so_removed_by_down():
    up = _code("up.sh")
    assert 'docker volume create --label "$label" --label "$ilabel" "$fvol"' in up, "down.sh removes by the label"
    seed = up.index('-v "$fvol":/fleet $code "$image" cp "/demo/$fleet" /fleet/fleet.yml')
    assert seed < up.index('run --name "$lbname"'), "the file is in place before the gateway reads it"
    assert 'docker volume ls -q --filter "label=$ilabel"' in _code("down.sh")


def test_the_demo_gateway_names_the_shipped_recipes_root():
    """LB_RECIPES_ROOT is required (config: no default): the demo names the image's shipped library, or its gateway
    refuses to start (seen 2026-12-04, after recipes became directories)."""
    up = _code("up.sh")
    lb_run = up[up.index('run --name "$lbname"'):].split("\n  \"$image\"", 1)[0]
    assert "-e LB_RECIPES_ROOT=/app/vllm_lb/library/recipes " in lb_run
