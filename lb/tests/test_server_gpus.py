"""WHOSE GPU READING A SERVER SHOWS (operator 2026-12-04, "stats seem to be fake", #pair): the stopped pair's panel showed
its two boxes' live GPU readings — the readings of the one-box nodes running there — as its own "idle", while those
running nodes (local control) said "no GPU reading from this box". A server's reading on a box is the box's
only while that server runs there: an ssh server's own rank is present on the box (tp-rank status), a local node's
server is not off. Otherwise the box is a gap naming why — never another server's reading under this server's name."""
from __future__ import annotations

from vllm_lb import saturation as sat
from vllm_lb.proxy import server_gpus

GPU = {"count": 1, "sm_pct": 37.0, "pwr_w": 40.0}


def _box(present, gpu=GPU):
    return {"rank": {"present": present, "running": present}, "gpu": dict(gpu)}


def test_a_stopped_ssh_server_shows_no_reading_of_boxes_its_rank_is_not_on():
    got = server_gpus("ssh", "off", ["box-a", "box-b"], {"box-a": _box(False), "box-b": _box(False)}, observed=None)
    assert [g["box"] for g in got] == ["box-a", "box-b"]
    assert all(g["sm_pct"] is None and g["why"] == sat.NOT_THIS_SERVERS for g in got), got


def test_an_ssh_servers_reading_is_its_rank_boxes():
    got = server_gpus("ssh", "running", ["box-a", "box-b"], {"box-a": _box(True), "box-b": _box(True)}, observed=None)
    assert [(g["box"], g["sm_pct"]) for g in got] == [("box-a", 37.0), ("box-b", 37.0)]


def test_a_running_local_node_reads_the_hardware_broadcast():
    seen = []
    got = server_gpus("local", "running", ["box-a"], {"box-a": {}},
                      observed=lambda: seen.append(1) or [{"box": "box-a", "sm_pct": 12.0}])
    assert got == [{"box": "box-a", "sm_pct": 12.0}] and seen == [1]


def test_a_stopped_local_node_shows_a_gap_not_the_boxes_other_tenant():
    got = server_gpus("local", "off", ["box-a"], {"box-a": {}}, observed=lambda: [{"box": "box-a", "sm_pct": 12.0}])
    assert got == [{"box": "box-a", "sm_pct": None, "why": sat.NOT_THIS_SERVERS}]


def test_an_observed_only_node_reads_the_broadcast_as_before():
    got = server_gpus("none", "running", ["box-a"], {}, observed=lambda: [{"box": "box-a", "sm_pct": 5.0}])
    assert got == [{"box": "box-a", "sm_pct": 5.0}]
