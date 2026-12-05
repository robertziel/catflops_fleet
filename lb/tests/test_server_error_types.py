"""A refusal a client reads says `server`, in its TYPE as in its words (docs/design/load-balancers.md D6): the error
types that said `cluster_*` are `server_*`, and nothing the panel shows names a setting that can no longer be set.
"""
import json
import pathlib
import re

import pytest

from vllm_lb import config as config_mod

PKG = pathlib.Path(config_mod.__file__).parent
#: The types a client was sent before, by what followed `cluster_`: each is `server_<same>` now.
RENAMED = ("observed_only", "unknown", "inactive", "blocked", "rejected", "active", "unlaunchable", "incomplete",
           "not_off")
#: Refusals of the joined/left run, gone with it (2026-12-03, cluster_run.py): every launchable server is in the run,
#: so none is sent at all — as `cluster_` or as `server_`.
GONE = ("active", "unlaunchable", "incomplete")


@pytest.mark.parametrize("was", RENAMED)
def test_no_shipped_source_sends_the_old_type(was):
    old = "cluster_" + was
    holders = [p.name for p in sorted(PKG.rglob("*")) if p.suffix in (".py", ".js", ".html")
               and re.search(rf"""['"]{old}['"]""", p.read_text())]
    assert holders == [], f"{old} is server_{was} now"


def test_every_error_type_a_route_or_run_refusal_names_says_server():
    src = "".join(p.read_text() for p in sorted(PKG.glob("*.py")))
    sent = set(re.findall(r'"type": "([a-z_]+)"', src)) | set(re.findall(r'RunRefused\(\d+, "([a-z_]+)"', src))
    assert {"server_" + w for w in RENAMED if w not in GONE} <= sent
    assert sorted(t for t in sent if t in {"server_" + w for w in GONE}) == []
    assert sorted(t for t in sent if t.startswith("cluster_")) == []


def test_no_measurement_note_names_a_setting_the_gateway_refuses():
    """A measurement's `source` is drawn in the server tab's tooltip: it may not send the reader to an env name the
    gateway refuses at boot (every `LB_CLUSTER_*` knob is, config.RETIRED_KEYS and the renamed-knob refusal)."""
    doc = (PKG / "library" / "measurements.json").read_text()
    json.loads(doc)
    assert re.findall(r"LB_CLUSTER_\w+", doc) == []
    assert [k for k in config_mod.RETIRED_KEYS if k in doc] == []
