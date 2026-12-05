"""BOX GROUPS — the boxes connected together (the operator's "cluster"), the gateway box, and a server's `boxes`
(docs/design/box-groups.md).

A fleet states its TOPOLOGY by hand (operator 2026-12-03: "boxes and clusters and fleet still has to be defined on yml
file side … it can't be automated since each cluster is different"): every box in exactly one `box_groups.<g>`, the
group's interconnect (link, iface, roce) in ONE place, each box's own address on it, and the box the load balancers
run on (`gateway`). A server names its `boxes`; its group is derived. Each refusal below names the key it is about.
"""
from __future__ import annotations

import pytest

from tests import fleet_files
from vllm_lb.fleet import Roce, parse_fleet

GROUPED = """
panel: {style: vibe}
gateway: {box: gw}
memory_free: {ram_gib: 5, vram_gib: 0.5}
boxes:
  box-a:
    hostname: box-a-host
    label: box-a-gpu
    platform: linux/arm64
    ssh: operator@192.0.2.10
    interconnect: 198.51.100.1
    api_address: 192.0.2.10
    storage: {models: /srv/models, images: /srv/images}
    cards: [{index: 0, type: gb10, serves: true}]
  box-b:
    hostname: box-b-host
    label: box-b-gpu
    platform: linux/arm64
    ssh: operator@192.0.2.11
    interconnect: 198.51.100.2
    storage: {models: /mnt/box-a/models, images: /mnt/box-a/images}
    cards: [{index: 0, type: gb10, serves: true}]
  gw:
    hostname: gw-host
    platform: linux/amd64
    cards: []
box_groups:
  pair:
    boxes: [box-a, box-b]
    link: roce
    iface: bond0
    roce: {hcas: [mlx_a, mlx_b], gid_index: 3}
    ram_usable_fraction: 0.98
    api_port: 8100
  gw: {boxes: [gw]}
servers:
  pair:
    load_balancer: chat
    control: ssh
    max_num_batched_tokens: 8192
    boxes: [box-a, box-b]
    kv_offload:
      box-b: {dir: /mnt/box-a/kv-tier, mount: /mnt/box-a, disk: box-a, ram_gb: 8}
  box-a-classic: {load_balancer: chat, control: broker, url: http://192.0.2.10:8000, boxes: [box-a]}
load_balancers:
  chat: {port: none, task: chat, default: true, names: [], loose: [[pair, box-a-classic]]}
"""


def parse(text: str):
    return parse_fleet(text, "fleet.yml")


def refused(text: str) -> str:
    with pytest.raises(ValueError) as e:
        parse(text)
    return str(e.value)


def test_a_grouped_fleet_loads_with_the_interconnect_read_from_its_group():
    f = parse(GROUPED)
    pair = f.servers["pair"]
    assert f.gateway == "gw" and f.root_group == "gw"
    assert list(f.box_groups) == ["pair", "gw"]
    g = f.box_groups["pair"]
    assert (g.boxes, g.link, g.iface, g.ram_usable_fraction, g.api_port) == (
        ("box-a", "box-b"), "roce", "bond0", 0.98, 8100)
    assert g.roce == Roce(hcas=("mlx_a", "mlx_b"), gid_index=3)
    assert (pair.group, pair.link, pair.iface, pair.ram_usable_fraction, pair.roce) == (
        "pair", "roce", "bond0", 0.98, g.roce)
    # the head's API: the head box's api_address on its group's api_port — one home for each
    assert pair.url == "http://192.0.2.10:8100"
    assert [(r.box, r.interconnect) for r in pair.ranks] == [("box-a", "198.51.100.1"), ("box-b", "198.51.100.2")]
    assert pair.ranks[0].kv_offload is None and pair.ranks[1].kv_offload.dir == "/mnt/box-a/kv-tier"
    assert f.backends["box-a"].name == "box-a-classic"
    assert f.boxes["gw"].cards == () and f.boxes["box-b"].storage.models == "/mnt/box-a/models"


def test_roce_hcas_reach_tp_rank_as_one_comma_list():
    assert parse(GROUPED).servers["pair"].roce.env() == {"CLUSTER_IB_HCA": "mlx_a,mlx_b", "CLUSTER_IB_GID_INDEX": "3"}


def test_a_fleet_without_box_groups_is_refused_naming_migrate():
    text = GROUPED.replace("box_groups:\n  pair:", "unused_groups:\n  pair:")
    old = text[:text.index("unused_groups:")] + text[text.index("servers:"):]
    msg = refused(old)
    assert "box_groups" in msg and "migrate" in msg


def test_the_old_clusters_key_is_still_refused_naming_migrate():
    msg = refused(GROUPED.replace("servers:", "clusters: {}\nservers:"))
    assert "clusters is retired" in msg and "migrate" in msg


@pytest.mark.parametrize("key,line", [
    ("ranks", "    ranks: [{box: box-a, interconnect: 198.51.100.1}, {box: box-b, interconnect: 198.51.100.2}]\n"),
    ("iface", "    iface: bond0\n"), ("link", "    link: roce\n"), ("ram_usable_fraction", "    ram_usable_fraction: 0.98\n")])
def test_a_server_still_stating_a_moved_key_is_refused_naming_migrate(key, line):
    msg = refused(GROUPED.replace("    control: ssh\n", "    control: ssh\n" + line))
    assert f"servers.pair.{key} is retired" in msg and "migrate" in msg


def test_an_ssh_servers_url_is_refused_naming_its_two_homes():
    msg = refused(GROUPED.replace("    control: ssh\n", "    control: ssh\n    url: http://192.0.2.10:8100\n"))
    assert "servers.pair.url" in msg and "api_port" in msg and "api_address" in msg


def test_a_box_in_two_groups_is_refused():
    msg = refused(GROUPED.replace("  gw: {boxes: [gw]}", "  gw: {boxes: [gw, box-b]}"))
    assert "box-b" in msg and "pair" in msg and "gw" in msg and "two groups" in msg


def test_a_box_in_no_group_is_refused():
    msg = refused(GROUPED.replace("  gw: {boxes: [gw]}\n", ""))
    assert "boxes.gw" in msg and "no group" in msg


def test_a_two_box_group_without_iface_is_refused():
    assert "box_groups.pair" in (m := refused(GROUPED.replace("    iface: bond0\n", ""))) and "iface" in m


def test_a_two_box_group_box_without_interconnect_is_refused():
    msg = refused(GROUPED.replace("    interconnect: 198.51.100.2\n", ""))
    assert "boxes.box-b" in msg and "interconnect" in msg and "pair" in msg


def test_link_roce_without_roce_is_refused():
    msg = refused(GROUPED.replace("    roce: {hcas: [mlx_a, mlx_b], gid_index: 3}\n", ""))
    assert "box_groups.pair" in msg and "roce" in msg


def test_roce_on_an_ethernet_group_is_refused():
    msg = refused(GROUPED.replace("link: roce", "link: ethernet"))
    assert "box_groups.pair" in msg


def test_a_link_the_card_type_has_not_run_over_is_refused_naming_the_types_source():
    msg = refused(GROUPED.replace("link: roce", "link: ethernet").replace(
        "    roce: {hcas: [mlx_a, mlx_b], gid_index: 3}\n", ""))
    assert "box_groups.pair.link" in msg and "gb10" in msg and "roce" in msg


def test_a_one_box_group_with_a_link_is_refused():
    msg = refused(GROUPED.replace("  gw: {boxes: [gw]}", "  gw: {boxes: [gw], link: ethernet}"))
    assert "box_groups.gw" in msg and "link" in msg


def test_an_unknown_gateway_box_is_refused():
    assert "gateway.box" in (m := refused(GROUPED.replace("gateway: {box: gw}", "gateway: {box: nowhere}"))) and "nowhere" in m


def test_a_fleet_naming_no_gateway_is_refused_saying_what_it_is():
    assert "gateway" in refused(GROUPED.replace("gateway: {box: gw}\n", ""))


def test_a_server_across_two_groups_is_refused():
    groups = GROUPED[GROUPED.index("box_groups:"):GROUPED.index("servers:")]
    text = GROUPED.replace(groups, "box_groups:\n  a: {boxes: [box-a]}\n  b: {boxes: [box-b]}\n  gw: {boxes: [gw]}\n")
    text = text.replace("    interconnect: 198.51.100.1\n", "").replace("    interconnect: 198.51.100.2\n", "")
    msg = refused(text)
    assert "servers.pair" in msg and "one group" in msg


def test_an_ssh_group_without_its_api_port_is_refused():
    assert "api_port" in refused(GROUPED.replace("    api_port: 8100\n", ""))


def test_an_ssh_head_box_without_its_api_address_is_refused():
    assert "boxes.box-a" in (m := refused(GROUPED.replace("    api_address: 192.0.2.10\n", ""))) and "api_address" in m


def test_kv_offload_names_only_the_servers_own_boxes():
    msg = refused(GROUPED.replace("      box-b: {dir:", "      gw: {dir:"))
    assert "servers.pair.kv_offload" in msg and "gw" in msg


def test_storage_is_the_boxs_own_absolute_or_home_relative_dirs():
    assert parse(GROUPED.replace("models: /srv/models", "models: ~/models")).boxes["box-a"].storage.models == "~/models"
    assert "storage.models" in refused(GROUPED.replace("models: /srv/models", "models: srv/models"))


def test_the_shipped_test_pair_is_grouped():
    f = parse(fleet_files.PAIR)
    assert f.servers["pair"].group == "pair" and f.servers["pair"].roce is not None
