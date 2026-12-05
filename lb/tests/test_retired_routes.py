"""A SERVER'S RETIRED ROUTES answer 410 naming what replaced them (vllm_lb/proxy.py `RETIRED_SERVER_ACTIONS`).

POST /lb/servers/<name>/activate and /deactivate joined and left the run for one run (2026-10-17). The run is every
launchable server since 2026-12-03 (cluster_run.py), so nothing joins or leaves it by hand: each answers 410
`route_retired`, naming only routes that exist — the switch that starts and stops a server, and the fleet reload a
removal goes through — and changes nothing.
"""
from __future__ import annotations

import pytest

from tests.test_cluster_run import _cfg, gateway  # noqa: F401 (fixture)


@pytest.mark.parametrize("action, says", [
    ("activate", ["every launchable server is in the run", "POST /lb/servers/gui", '"enabled": true']),
    ("deactivate", ["leaves the run only by leaving the fleet file", "DELETE /lb/servers/gui",
                    "POST /lb/servers/gui/keep"]),
])
def test_activate_and_deactivate_are_retired_naming_their_replacement(tmp_path, gateway, action, says):
    hub, _, call = gateway(_cfg(tmp_path))
    before = list(hub.cluster_cfgs)
    status, body = call("POST", f"/lb/servers/gui/{action}", {})
    assert status == 410 and body["error"]["type"] == "route_retired", body
    assert f"POST /lb/servers/gui/{action} is retired (2026-12-03)" in body["error"]["message"]
    for part in says:
        assert part in body["error"]["message"], (part, body["error"]["message"])
    assert list(hub.cluster_cfgs) == before, "nothing joined or left"


def test_a_retired_route_of_an_unknown_server_is_still_its_404(tmp_path, gateway):
    _, _, call = gateway(_cfg(tmp_path))
    status, body = call("POST", "/lb/servers/nope/activate", {})
    assert status == 404 and body["error"]["type"] == "server_unknown"


def test_the_server_routes_listed_on_a_404_name_no_retired_route(tmp_path, gateway):
    _, _, call = gateway(_cfg(tmp_path))
    status, body = call("POST", "/lb/servers/gui/nothing", {})
    assert status == 404 and "activate" not in body["error"]["message"], body
