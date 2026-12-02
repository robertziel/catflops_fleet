"""A model whose engine sizes its own KV pool is startable from the page:
tests/engine_sized_pool.node.js. This runs it when node is on the path, and says where to run it when not (the LB image
ships no node — `docker run --rm -v "$PWD/lb":/lb:ro -w /lb node:22-slim node tests/engine_sized_pool.node.js`)."""
from __future__ import annotations

import pathlib
import shutil
import subprocess

import pytest

HERE = pathlib.Path(__file__).resolve().parent


@pytest.mark.skipif(shutil.which("node") is None,
                    reason="node is not in the LB image: run tests/engine_sized_pool.node.js under node:22-slim")
def test_an_engine_sized_pool_blocks_no_start():
    r = subprocess.run(["node", str(HERE / "engine_sized_pool.node.js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ok" in r.stdout
