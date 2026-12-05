"""/lb/status names the fleet's unit a SERVER (docs/design/load-balancers.md, slice 7; D6 as built).

The document said `cluster` (the one view), `clusters` (every view by name) and `backends[].cluster` from before load
balancers. They are `server`, `servers` and `backends[].server` — and the keys that went are NAMED in the document
(`retired_keys`), each with what replaced it: one GET cannot refuse a client per key it reads, so an old client is told
where the key went instead of finding nothing. The word `cluster` stays only where it is not the fleet's server: the
`cluster` ServingMode of the catalog (`models.cluster`, a row's `launch.cluster`)."""
from __future__ import annotations

import http.client
import json

from tests.test_parallel_clusters import api, two_live  # noqa: F401 (fixtures)

#: Where `cluster` is the ServingMode (vs `classic`), not a server of the fleet.
SERVING_MODE = ("models.cluster", "launch.cluster")


def status_of(proxy, headers=None) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
    conn.request("GET", "/lb/status", headers=headers or {})
    return json.loads(conn.getresponse().read())


def cluster_keys(doc) -> set[str]:
    """Every key path of `doc` whose key says `cluster`, lists as `[]` and a server's name as `<n>`."""
    found = set()

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                if not path and k == "retired_keys":
                    continue  # the one place the old names are written: to say where each went
                p = f"{path}.{k}" if path else k
                if "cluster" in str(k).lower() and not p.endswith(SERVING_MODE):
                    found.add(p)
                walk(v, p)
        elif isinstance(x, list):
            for v in x:
                walk(v, f"{path}[]")
    walk(doc, "")
    return found


def test_the_status_names_servers_and_no_key_of_it_says_cluster(two_live):
    proxy = two_live[0]
    doc = status_of(proxy)
    assert set(doc["servers"]) == {"pair", "gui"} and all(v["name"] == n for n, v in doc["servers"].items())
    assert doc["server"] == {"configured": False, "servers": ["pair", "gui"]}, "several: none is THE one, and it says who"
    assert {b["server"] for b in doc["backends"]} >= {"pair", "gui"}
    assert cluster_keys(doc) == set(), sorted(cluster_keys(doc))
    assert "cluster" in doc["models"], "the catalog's ServingMode keeps its name"


def test_the_keys_that_went_are_named_with_what_replaced_them(two_live):
    doc = status_of(two_live[0])
    for gone in ("cluster", "clusters"):
        assert gone not in doc
    assert all("cluster" not in b for b in doc["backends"])
    assert doc["retired_keys"] == {
        "cluster": "server", "clusters": "servers", "backends[].cluster": "backends[].server",
        "declared[].blocked_by[].cluster": "declared[].blocked_by[].server",
        "servers.<name>.declared.cluster": "servers.<name>.declared.server",
        "saturation.cluster_gbps": "saturation.server_gbps", "saturation.cluster_tflops": "saturation.server_tflops"}


def test_a_member_reads_the_same_names(two_live):
    from vllm_lb.catalog import CLUSTER_MODE
    from vllm_lb.fleet import variant_refs
    proxy, hub, a = two_live[0], two_live[1], two_live[2]
    x = next(s for s in proxy.catalog.for_mode(CLUSTER_MODE) if not variant_refs(s))
    hub.update_backend(a.url, live=True, served_models=(x.served_name,), max_model_len=4096, depth_known=True)
    hub.set_cluster({**hub.cluster_views["pair"], "loaded_model": {"spec": x.id},
                     "effective": {"model_choice": x.id, "uncensored": False}}, "pair")
    doc = status_of(proxy, {"X-Vllm-Role": "member", "X-Vllm-Models": x.id})
    assert list(doc["servers"]) == ["pair"] and "clusters" not in doc and "cluster" not in doc
    assert [b["server"] for b in doc["backends"]] == ["pair"]
    assert doc["server"] == {"configured": False}
    assert cluster_keys(doc) == set(), sorted(cluster_keys(doc))
    assert doc["retired_keys"]["clusters"] == "servers"


def test_a_fleet_file_gateway_says_no_cluster_key_either(tmp_path, api):
    """The same document off a gateway built from a fleet file (the one-server view itself: test_cluster_api)."""
    from tests.test_lb_api import _cfg
    proxy, call = api(_cfg(tmp_path))
    _, doc = call("GET", "/lb/status")
    assert cluster_keys(doc) == set(), sorted(cluster_keys(doc))
    assert doc["server"] == {"configured": False, "servers": list(doc["servers"])}


def test_the_status_names_every_box_the_fleet_declares(two_live):
    """`boxes`: the fleet file's boxes, in its order — what the panel draws a machine card for, whether or not a box
    broadcasts telemetry (the cards are where the power control lands). A member reads only the boxes of the servers
    they are shown."""
    from vllm_lb.catalog import CLUSTER_MODE
    from vllm_lb.fleet import variant_refs
    proxy, hub, a = two_live[0], two_live[1], two_live[2]
    doc = status_of(proxy)
    assert doc["boxes"] == list(proxy.cfg.fleet.boxes) and len(doc["boxes"]) >= 3
    assert doc["hardware"] == {}, "no telemetry in this run: the boxes are named all the same"
    x = next(s for s in proxy.catalog.for_mode(CLUSTER_MODE) if not variant_refs(s))
    hub.update_backend(a.url, live=True, served_models=(x.served_name,), max_model_len=4096, depth_known=True)
    hub.set_cluster({**hub.cluster_views["pair"], "loaded_model": {"spec": x.id},
                     "effective": {"model_choice": x.id, "uncensored": False}}, "pair")
    member = status_of(proxy, {"X-Vllm-Role": "member", "X-Vllm-Models": x.id})
    theirs = [b for b in doc["boxes"] if b in doc["servers"]["pair"]["topology"]["boxes"]]
    assert member["boxes"] == theirs and 0 < len(theirs) < len(doc["boxes"])
