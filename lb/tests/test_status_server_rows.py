"""What /lb/status says of each server for the panel: its task, its model's catalog row as declared, and the row of what
it serves now (`declared[].task` / `.model_row`, `servers.<n>.serves.row`, `backends[].task`) — one source of a model's
name and of the load balancers a server may answer on, read by the page (gateway.js draws the selected server by it)."""
from __future__ import annotations

import http.client
import json

from tests.test_parallel_clusters import api, two_live  # noqa: F401 (fixtures)


def test_the_status_states_each_servers_task(tmp_path, api):
    """The board offers a server only the load balancers of ITS task: /lb/status states the task of every server it
    lists — in the run, declared, and a classic one's row."""
    from tests.test_lb_api import _cfg
    _, call = api(_cfg(tmp_path))
    _, status = call("GET", "/lb/status")
    assert {d["name"]: d["task"] for d in status["declared"]} == {"pair": "chat", "gui": "chat"}
    assert all(v["task"] == "chat" for v in status["servers"].values()), "a server in the run states its own"
    assert {b["server"]: b["task"] for b in status["backends"]} == {
        "pair": "chat", "gui": "chat", "node-1-classic": "chat", "node-2-classic": "chat"}


def test_the_status_states_the_model_row_of_every_declared_server(tmp_path, api):
    """ONE SOURCE OF A MODEL'S NAME for the board: `models` lists only the rows a Start may choose (cluster, classic),
    so a node of another task had only its raw id. Each declared server's row carries its model's catalog row — the
    ref it declares, the label, the served name — and none where it declares no model."""
    from tests.test_lb_api import _cfg
    proxy, call = api(_cfg(tmp_path))
    _, status = call("GET", "/lb/status")
    fleet = proxy.cfg.fleet
    assert status["declared"], "the fixture declares servers"
    for d in status["declared"]:
        model = fleet.servers[d["name"]].model
        if model is None:
            assert d["model"] is None and d["model_row"] is None, d
            continue
        label = f"{model.spec.label} · {model.variant}" if model.variant else model.spec.label
        assert d["model_row"] == {"id": model.ref, "label": label, "served_name": model.spec.served_name}, d
        assert d["model_row"]["label"] and d["model_row"]["label"] != d["model_row"]["id"]
    assert any(d["model_row"] for d in status["declared"]), "at least one declares its model"


def test_the_status_states_the_row_a_running_server_serves_by_its_live_variant(two_live):
    """A server is named by what it SERVES, not by what its fleet entry declares: `servers.<name>.serves.row` is the
    catalog row of the ONE ref its head runs now by the routing rules (router.rows_of) — the base weights or the twin,
    as the launch named — and null where that variant is not known (a guess would name the wrong weights)."""
    from vllm_lb.catalog import CLUSTER_MODE
    from vllm_lb.fleet import variant_refs
    proxy, hub, a, _, _ = two_live
    y = next(s for s in proxy.catalog.for_mode(CLUSTER_MODE) if variant_refs(s))
    hub.update_backend(a.url, live=True, served_models=(y.served_name,), max_model_len=4096, depth_known=True)

    def row(effective):
        hub.set_cluster({**hub.cluster_views["pair"], "loaded_model": {"spec": y.id}, "effective": effective}, "pair")
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
        conn.request("GET", "/lb/status")
        return json.loads(conn.getresponse().read())["servers"]["pair"]["serves"]["row"]
    assert row({"model_choice": y.id, "uncensored": False}) == {
        "id": y.id, "label": y.label, "served_name": y.served_name}
    assert row({"model_choice": y.id, "uncensored": True}) == {
        "id": f"{y.id}@uncensored", "label": f"{y.label} · uncensored", "served_name": y.served_name}
    assert row({"model_choice": y.id}) is None, "the launch names no variant of a row that has two"
