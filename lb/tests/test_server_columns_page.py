"""Every running server has its own column of stats and queue, every declared one its state row:
tests/server_columns.node.js. This runs it when node is on the path, and says where to run it when not (the LB image
ships no node — `docker run --rm -v "$PWD/lb":/lb:ro -w /lb node:22-slim node tests/server_columns.node.js`)."""
from __future__ import annotations

import pathlib
import shutil
import subprocess

import pytest

HERE = pathlib.Path(__file__).resolve().parent


@pytest.mark.skipif(shutil.which("node") is None,
                    reason="node is not in the LB image: run tests/server_columns.node.js under node:22-slim")
def test_every_server_has_its_own_column_and_state_row():
    r = subprocess.run(["node", str(HERE / "server_columns.node.js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ok" in r.stdout
