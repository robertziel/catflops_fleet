"""THE DISK TIER'S FREE-SPACE GATE: `kv_offload_gib` is refused — at the Start (intent) and at tp-rank's `up` (launch) —
when the disk a rank writes to cannot hold it, naming the box, the GiB asked and the GiB free. Never clamped.

Until 2026-11-30 nothing looked: a 512 GiB tier was accepted on a box with 74 GiB free, and each rank wrote to a folder
the script chose. WHERE a rank writes is the fleet's now (`servers.<n>.kv_offload.<box>`: dir, mount, disk). Two ranks on one
disk need both tiers' GiB of it, and a dir whose mount is not mounted is refused: `df` and `mkdir -p` on it would
answer from — and fill — the box's own root.
"""
from __future__ import annotations

import pytest

from tests.fleet_files import PAIR
from tests.test_fleet import _fleet as parse
from tests.test_tp_rank import NAME, _install, box_a, cluster_host, reply, ssh  # noqa: F401  (fixtures)
from vllm_lb.cluster import ClusterHost, Desired, KvOffload
from vllm_lb.cluster_defaults import disk_admission
from vllm_lb.config import ClusterConfig, Config

GIB = 2**30
YAML = "local_cpu: false\n"
SERVER_BOXES = "    max_num_batched_tokens: 8192\n    boxes: [node-1, node-2]\n"


def fleet_with(a: str, b: str) -> str:
    """PAIR with each rank's disk tier named — `kv_offload: {<box>: …}` on the server, one entry per box."""
    return PAIR.replace(SERVER_BOXES, f"{SERVER_BOXES}    kv_offload:\n      node-1: {a}\n      node-2: {b}\n")


LOCAL = "{dir: /home/op/kv, mount: /, disk: node-1}"
SHARED = "{dir: /mnt/node-1/kv, mount: /mnt/node-1, disk: node-1}"


# ── the fleet says where ────────────────────────────────────────────────────────────────────────────────

def test_the_fleet_names_each_ranks_disk_and_two_ranks_may_share_one():
    ranks = parse(fleet_with(LOCAL, SHARED)).servers["pair"].ranks
    assert [r.kv_offload for r in ranks] == [KvOffload("/home/op/kv", "/", "node-1", 2),
                                             KvOffload("/mnt/node-1/kv", "/mnt/node-1", "node-1", 2)]


def test_a_rank_that_names_no_disk_has_none_and_one_alone_on_its_disk_counts_one():
    assert [r.kv_offload for r in parse(PAIR).servers["pair"].ranks] == [None, None]
    own = "{dir: /home/op/kv, mount: /, disk: node-2}"
    assert [r.kv_offload.disk_ranks for r in parse(fleet_with(LOCAL, own)).servers["pair"].ranks] == [1, 1]


@pytest.mark.parametrize("bad, says", [
    ("{dir: /home/op/kv, mount: /}", "disk"),
    ("{dir: '~/kv', mount: /, disk: node-1}", r"kv_offload\.node-1\.dir"),
    ("{dir: '/a:b', mount: /, disk: node-1}", r"kv_offload\.node-1\.dir"),
    ("{dir: /a/../b, mount: /, disk: node-1}", r"kv_offload\.node-1\.dir"),
    ("{dir: /other/kv, mount: /mnt/node-1, disk: node-1}", "under"),
    ("{dir: /mnt/node-10/kv, mount: /mnt/node-1, disk: node-1}", "under"),
    ("{dir: /home/op/kv, mount: /, disk: nowhere}", "no box"),
    ("{dir: /home/op/kv, mount: /, disk: node-1, size: 3}", "size"),
    ("{dir: /home/op/kv, mount: /, disk: node-1, ram_gb: 0}", "ram_gb"),
    ("{dir: /home/op/kv, mount: /, disk: node-1, ram_gb: true}", "ram_gb"),
    ("{dir: /home/op/kv, mount: '/a b', disk: node-1}", r"kv_offload\.node-1\.mount"),
])
def test_a_bad_disk_is_refused_naming_it(bad, says):
    with pytest.raises(ValueError, match=says):
        parse(fleet_with(bad, SHARED))


# ── the Start ───────────────────────────────────────────────────────────────────────────────────────────

FLASH = "qwen3.8-flash-next-hibrid48"


def hosts(a=KvOffload("/home/op/kv", "/", "box-a", 2), b=KvOffload("/mnt/a/kv", "/mnt/a", "box-a", 2)):
    return (ClusterHost("box-a-gpu", "box-a", "op@192.0.2.10", "198.51.100.1", a),
            ClusterHost("box-b-gpu", "box-b", "op@192.0.2.11", "198.51.100.2", b))


def admit(gib, readings, where=None, model=FLASH):
    from vllm_lb.catalog import ModelCatalog
    cfg = Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="", clusters=(ClusterConfig(name="pair", hosts=where or hosts(), url="http://192.0.2.10:8100",
                                         control="ssh", max_num_batched_tokens=8192),))
    view = {"boxes": {box: {"kv_offload": r} for box, r in readings.items()}}
    disk_admission(cfg, ModelCatalog.load(), lambda: view)(Desired(model_choice=model, kv_offload_gib=gib))


def free(gib):
    return {"dir": "/x", "free_bytes": int(gib * GIB), "why": ""}


def test_two_ranks_on_one_disk_need_the_sum_of_both():
    both = {"box-a": free(100), "box-b": free(100)}
    admit(50, both)
    with pytest.raises(ValueError, match=r"box-a's disk: 102 GiB asked \(box-a 51 \+ box-b 51\), 100\.0 GiB free"):
        admit(51, both)


def test_a_rank_on_its_own_disk_is_judged_by_its_own_free_space():
    where = hosts(KvOffload("/k", "/", "box-a", 1), KvOffload("/k", "/", "box-b", 1))
    readings = {"box-a": free(900), "box-b": free(74)}
    admit(64, readings, where)
    with pytest.raises(ValueError, match=r"box-b's disk: 128 GiB asked \(box-b 128\), 74\.0 GiB free") as refused:
        admit(128, readings, where)
    assert "box-a's disk" not in str(refused.value), "the box that fits is not named"


def standing(gib, tier):
    from vllm_lb.catalog import ModelCatalog
    cfg = Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="", clusters=(ClusterConfig(name="pair", hosts=hosts(), url="http://192.0.2.10:8100", control="ssh",
                                         max_num_batched_tokens=8192),))
    view = {"effective": {"kv_offload_gib": tier},
            "boxes": {b: {"kv_offload": free(10), "rank": {"present": True}} for b in ("box-a", "box-b")}}
    disk_admission(cfg, ModelCatalog.load(), lambda: view)(Desired(model_choice=FLASH, kv_offload_gib=gib))


def test_a_restart_is_credited_with_the_tier_its_own_rank_hands_back_and_no_more():
    """The tier is emptied when its rank goes down: what it holds is at most its size, and the launch measures again."""
    standing(64, 64)
    with pytest.raises(ValueError, match=r"138\.0 GiB free"):
        standing(128, 64)
    with pytest.raises(ValueError, match=r"10\.0 GiB free"):
        standing(64, 0)


def test_the_free_space_is_never_rounded_up_into_fitting():
    with pytest.raises(ValueError, match=r"127\.9 GiB free"):
        admit(64, {"box-a": free(127.99), "box-b": free(127.99)})


@pytest.mark.parametrize("off", [None, 0])
def test_off_asks_nothing(off):
    admit(off, {}, hosts(None, None))


def test_a_disk_nobody_named_or_nobody_could_read_is_refused_never_assumed():
    with pytest.raises(ValueError, match=r"box-b.*kv_offload"):
        admit(32, {"box-a": free(900)}, hosts(b=None))
    with pytest.raises(ValueError, match=r"box-b: .*not mounted"):
        admit(32, {"box-a": free(900), "box-b": {"dir": "/x", "free_bytes": None, "why": "/mnt/a is not mounted"}})
    with pytest.raises(ValueError, match=r"box-b: .*not read"):
        admit(32, {"box-a": free(900)})


def test_the_switch_refuses_the_start_and_stores_nothing(tmp_path):
    from vllm_lb.catalog import ModelCatalog
    from vllm_lb.cluster import CLASSIC
    from tests.test_cluster_defaults import desired_store
    cfg = Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="", clusters=(ClusterConfig(name="pair", hosts=hosts(), url="http://192.0.2.10:8100", control="ssh",
                                         max_num_batched_tokens=8192),),
                 cluster_state_path=str(tmp_path / "state" / "cluster.json"))
    from vllm_lb.cluster_defaults import start_admission
    view = {"boxes": {"box-a": {"kv_offload": free(74)}, "box-b": {"kv_offload": free(74)}}}
    store = desired_store(cfg)
    with pytest.raises(ValueError, match="74.0 GiB free"):
        store.set(enabled=True, model_choice=FLASH, kv_offload_gib=512,
                  admit=start_admission(cfg, ModelCatalog.load(), lambda: view))
    assert store.load().mode == CLASSIC


# ── the launch ──────────────────────────────────────────────────────────────────────────────────────────

#: `df` as a box answers it: the filesystem the path is on, or — when nothing is there — exit 1. `hang` never answers.
FAKE_DF = """#!/usr/bin/env bash
path=${!#}
[[ $(cat "@ROOT@/df-hang" 2>/dev/null) ]] && exec sleep 60
[[ -e $path ]] || { echo "df: $path: No such file or directory" >&2; exit 1; }
avail=$(cat @ROOT@/df-avail)
compgen -G "@ROOT@/mnt/kv/rank*/*.bin" > /dev/null && [[ -e @ROOT@/df-full ]] && avail=$(cat @ROOT@/df-full)
printf '   Avail Mounted on\\n%s %s\\n' "$avail" "$(cat @ROOT@/df-target)"
"""


def disk(box, *, avail_gib, target=None, gib="64", ranks="1", **over):
    """A box whose tier dir is on a filesystem with this much free, and the config an `up` of it carries."""
    mount = box.root / "mnt"
    mount.mkdir(exist_ok=True)
    _install(box.root / "bin" / "df", FAKE_DF.replace("@ROOT@", str(box.root)))
    (box.root / "df-avail").write_text(str(int(avail_gib * GIB)))
    (box.root / "df-target").write_text(str(target or mount))
    return {"CLUSTER_HOST_IP": "192.0.2.201", "CLUSTER_KV_OFFLOAD_GIB": gib, "CLUSTER_KV_OFFLOAD_YAML": YAML,
            "CLUSTER_KV_OFFLOAD_DIR": f"{mount}/kv", "CLUSTER_KV_OFFLOAD_MOUNT": str(mount),
            "CLUSTER_KV_OFFLOAD_DISK_RANKS": ranks, **over}


def up(box, config):
    return box.run("up", "0", "7", "8", "65536", config=config)


def refused(box, config, code=2):
    """`up` answered `code`; docker ran nothing but the look at what is there; the reason is returned."""
    before = len(box.calls())
    proc = up(box, config)
    assert proc.returncode == code, (proc.stdout, proc.stderr)
    assert {c[0] for c in box.calls()[before:]} <= {"inspect", "ps"}, "refused before anything was removed or started"
    return reply(proc)["error"]


def test_a_tier_that_fits_is_written_in_the_ranks_own_folder_of_the_named_dir(box_a):
    proc = up(box_a, disk(box_a, avail_gib=64))
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    run = next(c for c in box_a.calls() if c[0] == "run")
    folder = box_a.root / "mnt" / "kv" / "rank0"
    assert f"{folder}:/kvcache" in run
    assert (folder / "lmcache.yaml").read_text() == YAML
    assert not (box_a.home / ".cache" / "vllm-cluster-kv").exists(), "never a folder the script chose"


def test_a_tier_past_the_free_space_is_refused_with_both_figures_and_nothing_is_touched(box_a):
    box_a.seed(gen=6)
    error = refused(box_a, disk(box_a, avail_gib=63.95))
    assert "64 GiB" in error and "63.9 GiB free" in error
    assert box_a.containers()[NAME]["labels"]["lb.cluster.gen"] == "6"
    assert not (box_a.root / "mnt" / "kv").exists()


def test_the_launch_needs_every_ranks_tier_of_a_shared_disk(box_a):
    assert "128 GiB" in refused(box_a, disk(box_a, avail_gib=127, ranks="2"))
    assert up(box_a, disk(box_a, avail_gib=128, ranks="2")).returncode == 0


def test_a_mount_that_is_not_mounted_is_refused_and_the_root_disk_is_not_written(box_a):
    error = refused(box_a, disk(box_a, avail_gib=900, target="/"))
    assert "not mounted" in error
    assert not (box_a.root / "mnt" / "kv").exists()


@pytest.mark.parametrize("missing", ["DIR", "MOUNT", "DISK_RANKS"])
def test_a_tier_with_no_place_named_is_refused_naming_the_fleet_key(box_a, missing):
    error = refused(box_a, disk(box_a, avail_gib=900, **{f"CLUSTER_KV_OFFLOAD_{missing}": ""}))
    assert f"CLUSTER_KV_OFFLOAD_{missing}" in error and "kv_offload" in error


def test_a_disk_that_does_not_answer_is_a_failure_to_retry_never_a_pass(box_a):
    config = disk(box_a, avail_gib=900)
    (box_a.root / "df-hang").write_text("1")
    proc = box_a.run("up", "0", "7", "8", "65536", config=config, extra_env={"TP_RANK_PROBE_TIMEOUT_S": "1"})
    assert proc.returncode == 1, (proc.stdout, proc.stderr)
    assert "did not answer" in reply(proc)["error"]


def test_a_rank_already_running_is_never_refused_for_the_space_its_own_tier_took(box_a):
    box_a.seed(gen=7)
    proc = up(box_a, disk(box_a, avail_gib=1))
    assert proc.returncode == 0 and reply(proc)["action"] == "already-running"


def test_with_the_tier_off_the_disk_is_never_asked(box_a):
    config = disk(box_a, avail_gib=0, gib="0")
    proc = up(box_a, config)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert not any("kvcache" in a for c in box_a.calls() for a in c)


# ── what the box reports ────────────────────────────────────────────────────────────────────────────────

def test_status_reports_the_free_space_where_the_rank_would_write(box_a):
    config = disk(box_a, avail_gib=74)
    assert reply(box_a.run("status", config=config))["kv_offload"] == {
        "dir": config["CLUSTER_KV_OFFLOAD_DIR"], "free_bytes": 74 * GIB, "why": ""}


def test_status_says_why_the_disk_could_not_be_read_and_null_when_none_is_named(box_a):
    config = disk(box_a, avail_gib=74, target="/")
    got = reply(box_a.run("status", config=config))["kv_offload"]
    assert got["free_bytes"] is None and "not mounted" in got["why"]
    assert reply(box_a.run("status"))["kv_offload"] is None


def test_the_executor_sends_each_box_its_own_disk(ssh):
    ex, _ = ssh.executor()
    host = cluster_host(kv_offload=KvOffload("/mnt/a/kv", "/mnt/a", "box-a", 2))
    command = ex._command(host, ["status"])
    assert "CLUSTER_KV_OFFLOAD_DIR=/mnt/a/kv" in command and "CLUSTER_KV_OFFLOAD_MOUNT=/mnt/a" in command
    assert "CLUSTER_KV_OFFLOAD_DISK_RANKS=2" in command
    assert "KV_OFFLOAD" not in ex._command(cluster_host(), ["status"])


def test_the_config_carries_the_fleets_disks_to_the_hosts():
    from vllm_lb.config import topology_of
    (pair,) = topology_of(parse(fleet_with(LOCAL, SHARED)))["clusters"]
    assert [h.kv_offload.dir for h in pair.hosts] == ["/home/op/kv", "/mnt/node-1/kv"]


# ── the script trusts no path it is sent (the fleet loader's rules, held at the last step too) ──────────────

@pytest.mark.parametrize("tail", ["/kv/../../etc", "/..", "//kv", "/kv/"])
def test_a_path_that_is_not_plain_is_refused_by_the_script_itself(box_a, tail):
    config = disk(box_a, avail_gib=900)
    error = refused(box_a, {**config, "CLUSTER_KV_OFFLOAD_DIR": f"{box_a.root}/mnt{tail}"})
    assert "CLUSTER_KV_OFFLOAD_DIR" in error


def test_a_rank_folder_that_is_a_link_elsewhere_is_refused_the_gate_measured_another_disk(box_a):
    config = disk(box_a, avail_gib=900)
    elsewhere = box_a.root / "elsewhere"
    elsewhere.mkdir()
    (box_a.root / "mnt" / "kv").mkdir()
    (box_a.root / "mnt" / "kv" / "rank0").symlink_to(elsewhere)
    assert "link" in refused(box_a, config)
    assert list(elsewhere.iterdir()) == []


# ── SGLang's tier (HiCache, file backend) ───────────────────────────────────────────────────────────────

SGLANG = "qwen3.8-27b-sglang-dflash2"


def sglang_up(box, ssh, *, spec_id=SGLANG, ram_gb=8, gib=64, rank=0, **knobs):
    from tests.test_tp_rank import LIVE_BOX_ENV, last_run
    from vllm_lb.catalog import ModelCatalog, document
    spec = ModelCatalog.from_dict(document()).get(spec_id)
    models = box.place_checkpoint(box.home / "models", name=spec.name)
    if spec.profile("cluster").draft_path:
        box.place_checkpoint(models, name=spec.draft_name)
    disk(box, avail_gib=900)
    ex, _ = ssh.executor(env={**LIVE_BOX_ENV, "CLUSTER_MODELS_DIRS": str(models)})
    mount = str(box.root / "mnt")
    host = cluster_host(kv_offload=KvOffload(f"{mount}/kv", mount, "box-a", 2, ram_gb))
    ok, msg = ex.up(host, rank=rank, gen=9, max_num_seqs=16, max_model_len=131072, spec=spec, kv_offload_gib=gib,
                    **knobs)
    return ok, msg, (last_run(box) if ok else [])


def test_the_tier_is_hicache_with_a_bounded_ram_buffer_and_a_capped_folder(box_a, ssh):
    ok, msg, run = sglang_up(box_a, ssh)
    assert ok, msg
    flags = dict(zip(run, run[1:]))
    assert "--enable-hierarchical-cache" in run
    assert (flags["--hicache-size"], flags["--hicache-storage-backend"]) == ("8", "file"), \
        "unsized, SGLang pins 2x the device pool of the box's RAM"
    assert "--hicache-host-memory-mode" not in run, "buffer_only raises on this engine's FULL + MAMBA tree"
    assert "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/kvcache" in run
    assert f"SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE={64 * GIB}" in run
    assert "SGLANG_HICACHE_FILE_BACKEND_ENABLE_METADATA_CACHE=1" in run
    assert f"{box_a.root}/mnt/kv/rank0/pages:/kvcache" in run, \
        "SGLang's own clear deletes every file of its folder: this box's mark is not in it"
    assert (box_a.root / "mnt" / "kv" / "rank0" / "pages").is_dir()
    assert not list((box_a.root / "mnt" / "kv" / "rank0" / "pages").iterdir())
    assert flags["--page-size"] == "64", "at page 1 the engine writes one file per token"
    assert not any("LMCACHE" in a or "kv-transfer" in a for a in run)


def test_off_is_the_launch_from_before_the_tier(box_a, ssh):
    _, _, run = sglang_up(box_a, ssh, gib=0)
    assert not any("hicache" in a.lower() or "kvcache" in a or a == "--page-size" for a in run)


def test_a_profile_that_names_its_page_keeps_it(box_a, ssh):
    ok, msg, run = sglang_up(box_a, ssh, spec_id="qwen3.8-flash-next-sglang")
    assert ok, msg
    assert dict(zip(run, run[1:]))["--page-size"] == "64"


def test_a_prefill_budget_that_is_no_whole_number_of_pages_is_refused(box_a, ssh):
    ok, msg, _ = sglang_up(box_a, ssh, max_num_batched_tokens=2050)
    assert not ok and "2050" in msg and "64" in msg


def test_sglangs_tier_with_no_ram_buffer_named_is_refused_at_the_start_and_at_the_launch(box_a, ssh):
    from vllm_lb.cluster_exec import LaunchRefused
    with pytest.raises(LaunchRefused, match="box-a.*ram_gb"):
        sglang_up(box_a, ssh, ram_gb=None)
    with pytest.raises(ValueError, match="box-a.*ram_gb"):
        admit(32, {"box-a": free(900), "box-b": free(900)}, model=SGLANG)


def test_the_launch_refusal_names_the_box(box_a, ssh):
    from vllm_lb.cluster_exec import LaunchRefused
    with pytest.raises(LaunchRefused, match=r"box-a.*1024 GiB.*900\.0 GiB free"):
        sglang_up(box_a, ssh, gib=512)


def test_the_start_gate_charges_the_buffer_of_an_sglang_tier_and_of_nothing_else():
    from vllm_lb.catalog import ModelCatalog, document
    from vllm_lb.memory_estimate import estimate_memory
    catalog = ModelCatalog.from_dict(document())

    def total(model, ram):
        return estimate_memory(catalog.get(model), box="box-a", role="head", max_num_seqs=16, max_model_len=131072,
                               tp=2, available_gib=None, floor_gib=2, margin_gib=0, tier_ram_gb=ram).total_gib
    assert total(SGLANG, 8) - total(SGLANG, 0) == pytest.approx(8 * 1.32 * 1e9 / GIB + 10)
    assert total(SGLANG, 2) - total(SGLANG, 0) == pytest.approx(2 * 1.32 * 1e9 / GIB + 10), \
        "the 10 GiB SGLang keeps free beside its host pools is charged whatever the buffer"
    assert total(FLASH, 8) == total(FLASH, 0), "vLLM's tier is disk only"



def test_the_ram_a_start_is_charged_is_the_boxs_own_and_only_with_the_tier_on():
    from vllm_lb.cluster_defaults import tier_ram_gb
    from vllm_lb.catalog import ModelCatalog, document
    catalog = ModelCatalog.from_dict(document())
    sglang, vllm = catalog.get(SGLANG), catalog.get(FLASH)
    host = hosts(a=KvOffload("/k", "/", "box-a", 1, 8))[0]
    assert [tier_ram_gb(host, g, sglang) for g in (64, 0, None)] == [8, 0, 0]
    assert tier_ram_gb(host, 64, vllm) == 0, "vLLM's tier takes no buffer"
    assert tier_ram_gb(hosts(None, None)[0], 0, sglang) == 0, "no tier, nothing to name"


@pytest.mark.parametrize("place", [None, KvOffload("/k", "/", "box-a", 1)])
def test_a_buffer_nobody_named_is_refused_naming_the_box_never_read_as_0(place):
    from vllm_lb.catalog import ModelCatalog, document
    from vllm_lb.cluster_defaults import tier_ram_gb
    with pytest.raises(ValueError, match=r"box-a: .*kv_offload"):
        tier_ram_gb(hosts(a=place)[0], 64, ModelCatalog.from_dict(document()).get(SGLANG))


# ── a tier lives one run ────────────────────────────────────────────────────────────────────────────────
#
# SGLang keys its files by the SERVED NAME: a model and its uncensored twin share one, so files left by the one would
# be read as the other's KV. They go when the rank goes down, and again before a launch.

def tier_files(box):
    folder = box.root / "mnt" / "kv" / "rank0"
    return sorted(p.name for p in folder.iterdir())


def fill(box):
    folder = box.root / "mnt" / "kv" / "rank0"
    for name in ("abc_model_0_2.bin", "abc.mamba_model_0_2.bin", "x.bin.tmp.1.2.f"):
        (folder / name).write_bytes(b"kv")


def test_the_tier_is_emptied_when_its_rank_goes_down(box_a):
    config = disk(box_a, avail_gib=900)
    assert up(box_a, config).returncode == 0
    fill(box_a)
    proc = box_a.run("down", config=config)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert tier_files(box_a) == [".kv-tier"], "the folder stays, empty but for this box's mark"


def test_the_tier_is_emptied_before_a_launch_too_a_box_may_have_lost_power(box_a):
    config = disk(box_a, avail_gib=900)
    assert up(box_a, config).returncode == 0
    fill(box_a)
    assert box_a.run("up", "0", "8", "8", "65536", config=config).returncode == 0
    assert tier_files(box_a) == [".kv-tier", "lmcache.yaml"]


def full(box, avail_gib=0, holds_gib=64):
    """The tier's own files have filled the disk: this much is free while they stand, and they hold this much (`du`)."""
    fill(box)
    (box.root / "df-full").write_text(str(int(avail_gib * GIB)))
    _install(box.root / "bin" / "du", f'#!/usr/bin/env bash\necho "{int(holds_gib * GIB / 1024)} ${{!#}}"\n')


def test_a_stopped_ranks_own_leftovers_do_not_refuse_the_launch_that_empties_them(box_a):
    config = disk(box_a, avail_gib=64)
    assert up(box_a, config).returncode == 0
    full(box_a)
    assert box_a.run("halt", config=config).returncode == 0
    proc = box_a.run("up", "0", "8", "8", "65536", config=config)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert tier_files(box_a) == [".kv-tier", "lmcache.yaml"]


def test_a_launch_too_big_even_for_what_the_leftovers_hold_is_refused_and_they_stay(box_a):
    config = disk(box_a, avail_gib=64)
    assert up(box_a, config).returncode == 0
    full(box_a, avail_gib=10, holds_gib=53.5)
    assert box_a.run("halt", config=config).returncode == 0
    before = tier_files(box_a)
    proc = box_a.run("up", "0", "8", "8", "65536", config=config)
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    assert "64 GiB" in reply(proc)["error"] and "63.5 GiB free" in reply(proc)["error"]
    assert tier_files(box_a) == before, "a launch that cannot happen changes nothing"


def test_leftovers_that_could_not_be_measured_are_a_failure_to_retry_and_stay(box_a):
    config = disk(box_a, avail_gib=64)
    assert up(box_a, config).returncode == 0
    full(box_a)
    _install(box_a.root / "bin" / "du", "#!/usr/bin/env bash\necho 'du: stale file handle' >&2\nexit 1\n")
    assert box_a.run("halt", config=config).returncode == 0
    before = tier_files(box_a)
    proc = box_a.run("up", "0", "8", "8", "65536", config=config)
    assert proc.returncode == 1 and "stale file handle" in reply(proc)["error"], (proc.stdout, proc.stderr)
    assert tier_files(box_a) == before


def test_a_running_ranks_tier_is_never_emptied_to_make_room_for_another_launch(box_a):
    config = disk(box_a, avail_gib=64)
    assert up(box_a, config).returncode == 0
    full(box_a)
    proc = box_a.run("up", "0", "8", "8", "65536", config=config)
    assert proc.returncode == 2 and "0.0 GiB free" in reply(proc)["error"]
    assert "abc_model_0_2.bin" in tier_files(box_a)


def test_another_boxs_folder_is_never_emptied_to_make_room(box_a):
    config = disk(box_a, avail_gib=64)
    assert up(box_a, config).returncode == 0
    full(box_a)
    assert box_a.run("halt", config=config).returncode == 0
    (box_a.root / "mnt" / "kv" / "rank0" / ".kv-tier").write_text("192.0.2.202\n")
    assert box_a.run("up", "0", "8", "8", "65536", config=config).returncode == 2
    assert "abc_model_0_2.bin" in tier_files(box_a)


def test_a_halted_rank_keeps_its_tier_for_the_post_mortem(box_a):
    config = disk(box_a, avail_gib=900)
    assert up(box_a, config).returncode == 0
    fill(box_a)
    assert box_a.run("halt", config=config).returncode == 0
    assert len(tier_files(box_a)) == 5


def test_a_folder_the_script_did_not_make_is_never_emptied_and_the_launch_is_refused(box_a):
    config = disk(box_a, avail_gib=900)
    folder = box_a.root / "mnt" / "kv" / "rank0"
    folder.mkdir(parents=True)
    (folder / "thesis.bin").write_text("mine")
    error = refused(box_a, config)
    assert str(folder) in error
    box_a.seed(gen=6)
    box_a.run("down", config=config)
    assert (folder / "thesis.bin").read_text() == "mine"


def test_another_boxs_folder_on_the_shared_disk_is_left_alone_by_a_down(box_a):
    config = disk(box_a, avail_gib=900)
    assert up(box_a, config).returncode == 0
    other = box_a.root / "mnt" / "kv" / "rank1"
    other.mkdir()
    (other / ".kv-tier").write_text("192.0.2.202\n")
    (other / "peer_1_2.bin").write_text("its rank still runs")
    assert box_a.run("down", config=config).returncode == 0
    assert (other / "peer_1_2.bin").exists()


def test_a_down_on_a_dropped_mount_deletes_nothing_and_still_removes_the_rank(box_a):
    config = disk(box_a, avail_gib=900)
    assert up(box_a, config).returncode == 0
    fill(box_a)
    (box_a.root / "df-target").write_text("/")
    proc = box_a.run("down", config=config)
    assert proc.returncode == 0 and reply(proc)["removed"] is True
    assert "abc_model_0_2.bin" in tier_files(box_a)
