"""A node's applier, as a test stands it in: the heartbeat its host's applier writes into the node's directory
(node_control.write_report), so the gateway sees an applier listening and a node's Start is taken, not refused."""
from __future__ import annotations

import time

from vllm_lb import node_control as nc


def applier_listens(cfg, name: str) -> None:
    """A heartbeat in node `name`'s directory, as its host's applier writes one (node_control.write_report)."""
    directory = nc.node_dir(cfg.for_cluster(name).cluster_state_path)
    nc.write_report(directory, nc.report_doc(heartbeat=time.time(), host="node-host", applied=None, container=None, log=None))
