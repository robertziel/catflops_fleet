"""The cluster's configuration: two hosts, head first, and a URL — or it is not configured at all.

A host is `label=box=user@control-address=interconnect-address`: the broker lane label its park row
is keyed by, the physical box, where the LB reaches it (box-a-fast / box-b-fast, the direct links
from box-c) and the address the ranks talk on (pair-link, the 2×200 Gb bond between the GB10 boxes).
"""
from __future__ import annotations

import pytest

from tests.wiring import WIRING

from vllm_lb.cluster import ClusterHost, parse_hosts
from vllm_lb.config import Config

HOSTS = ("box-a-gpu=box-a=user@192.0.2.2=192.0.2.201,"
         "box-b-gpu=box-b=user@192.0.2.12=192.0.2.202")


def test_hosts_parse_in_rank_order_with_their_interconnect():
    assert parse_hosts(HOSTS) == (
        ClusterHost("box-a-gpu", "box-a", "user@192.0.2.2", "192.0.2.201"),
        ClusterHost("box-b-gpu", "box-b", "user@192.0.2.12", "192.0.2.202"))
    assert parse_hosts("") == ()


@pytest.mark.parametrize("spec", ["box-a-gpu=box-a=user@x", "box-a-gpu==user@x=10.0.0.1",
                                  "=box-a=user@x=10.0.0.1", "box-a-gpu=box-a=user@x="])
def test_a_malformed_host_entry_is_refused(spec):
    with pytest.raises(ValueError):
        parse_hosts(spec)


def test_the_fleet_file_names_it_and_the_environment_tunes_it(tmp_path):
    from tests.fleet_files import PAIR, write
    cfg = Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PAIR),
                           "LB_SERVER_STATE": "/data/c.json",
                           "LB_SERVER_MEM_SAMPLES": "5", "LB_SERVER_FREEING_DEADLINE_S": "300"})
    assert cfg.cluster_configured is True
    assert cfg.cluster_url == "http://192.0.2.10:8100", "the head box's api_address on its group's api_port"
    assert cfg.cluster_state_path == "/data/c.json"
    # L3: how many consecutive observations must clear the need, and how long `freeing` may wait.
    assert (cfg.cluster_mem_samples, cfg.cluster_freeing_deadline_s) == (5, 300.0)
    assert (Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="").cluster_mem_samples, Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="").cluster_freeing_deadline_s) == (3, 600.0)
    assert (cfg.cluster_hosts[0].box, cfg.cluster_hosts[0].interconnect) == ("node-1", "198.51.100.1")


def test_unset_is_not_configured_and_half_a_config_is_not_either():
    assert Config.from_env({"LB_ALLOWED_HOSTS": "loopback", "LB_HW_SECRET": "s" * 40, **WIRING}).cluster_configured is False
    assert Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="", cluster_name="pair", cluster_hosts=parse_hosts(HOSTS)).cluster_configured is False, "no URL"
    assert Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="", cluster_name="pair", cluster_hosts=parse_hosts("box-a-gpu=box-a=user@x=10.0.0.1"),
                  cluster_url="http://x:8100").cluster_configured is False, "one host"


def test_LB_CLUSTER_MIN_MEM_GIB_is_retired_there_is_no_flat_requirement():
    """A selection is gated on what it COSTS (memory_estimate, per rank role); one the LB cannot size is refused
    naming why — never admitted on a guessed 100 GiB (operator rule: no fallbacks, 2026-10-29)."""
    for value in ("100", ""):
        with pytest.raises(ValueError, match="LB_CLUSTER_MIN_MEM_GIB") as e:
            Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_CLUSTER_MIN_MEM_GIB": value})
        assert "retired" in str(e.value) and "refused" in str(e.value), str(e.value)
    assert not hasattr(Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind=""), "cluster_min_mem_gib")


#: THE GATEWAY'S SERVER KNOBS, as they are named since load balancers (docs/design/load-balancers.md, slice 7): a
#: fleet's unit is a SERVER, and every knob of how the gateway runs one says so. Each old name is refused at boot.
SERVER_ENV = {
    "LB_SERVER_STATE": ("cluster_state_path", "/data/x.json", "/data/x.json"),
    "LB_SERVER_SSH_KEY": ("cluster_ssh_key", "/run/k", "/run/k"),
    "LB_SERVER_KNOWN_HOSTS": ("cluster_known_hosts", "/run/kh", "/run/kh"),
    "LB_SERVER_HOLD_S": ("cluster_hold_s", "123", 123.0),
    "LB_SERVER_FLOOR_GIB": ("cluster_floor_gib", "13", 13.0),
    "LB_SERVER_MARGIN_GIB": ("cluster_margin_gib", "9", 9.0),
    "LB_SERVER_START_HEADROOM_GIB": ("cluster_start_headroom_gib", "7", 7.0),
    "LB_SERVER_KV_AUTO_LOAD_GIB": ("cluster_kv_auto_load_gib", "5", 5.0),
    "LB_SERVER_MEM_SAMPLES": ("cluster_mem_samples", "4", 4),
    "LB_SERVER_FREEING_DEADLINE_S": ("cluster_freeing_deadline_s", "601", 601.0),
    "LB_SERVER_FINISHING_S": ("cluster_finishing_limit_s", "901", 901.0),
    "LB_SERVER_START_STALL_S": ("cluster_start_stall_s", "602", 602.0),
    "LB_SERVER_KILL_FLOOR_GIB": ("cluster_kill_floor_gib", "0.7", 0.7),
    "LB_SERVER_START_RETRIES": ("cluster_start_retries", "3", 3),
    "LB_SERVER_OBSERVE_S": ("cluster_observe_s", "6", 6.0),
    "LB_SERVER_IDLE_OBSERVE_S": ("cluster_idle_observe_s", "61", 61.0),
    "LB_SERVER_LOGS_EVERY_S": ("cluster_logs_every_s", "16", 16.0),
    "LB_SERVER_RESERVATION_MAX_HOLD_S": ("cluster_reservation_max_hold_s", "172800", 172800.0),
}


@pytest.mark.parametrize("name", sorted(SERVER_ENV))
def test_a_server_knob_is_read_by_its_server_name(name):
    field, text, value = SERVER_ENV[name]
    assert getattr(Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, name: text}), field) == value


@pytest.mark.parametrize("name", sorted(SERVER_ENV))
def test_a_knobs_old_cluster_name_refuses_the_boot_naming_the_new_one(name):
    """`LB_CLUSTER_<X>` in the environment is never read and never ignored: the boot is refused, naming
    `LB_SERVER_<X>` to rename it to."""
    old = name.replace("LB_SERVER_", "LB_CLUSTER_")
    with pytest.raises(ValueError) as refused:
        Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, old: SERVER_ENV[name][1]})
    assert str(refused.value) == f"{old} is retired: it is named {name} now — rename {old} in the environment (lb/.env)"


def test_no_file_of_the_gateway_still_names_a_renamed_knob():
    """Compose, the env examples, the code and the tests name the knobs by their server names only — except
    `config.RETIRED_KEYS`, where the old names are refused. (The whole repository: deploy/tests/test_deploy.py.)"""
    import re
    from pathlib import Path
    from vllm_lb.config import RENAMED_SERVER_KNOBS, RETIRED_KEYS, Renamed
    old = sorted(k for k, v in RETIRED_KEYS.items() if isinstance(v, Renamed))
    assert old == sorted(n.replace("LB_SERVER_", "LB_CLUSTER_") for n in SERVER_ENV) == sorted(
        f"LB_CLUSTER_{x}" for x in RENAMED_SERVER_KNOBS)
    lb = Path(__file__).resolve().parents[1]
    pattern = re.compile(r"\b(" + "|".join(old) + r")\b")
    found = []
    for path in lb.rglob("*"):
        rel = path.relative_to(lb).as_posix()
        if (not path.is_file() or rel.startswith(("state/", ".")) or "__pycache__" in rel or rel == "vllm_lb/config.py"
                or path.suffix not in (".py", ".yml", ".yaml", ".json", ".js", ".html", ".md", ".sh", ".example", ".in", "")):
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        found += [f"{rel}: {m}" for m in sorted(set(pattern.findall(text)))]
    assert found == [], found
