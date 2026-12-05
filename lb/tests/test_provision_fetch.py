"""PROVISIONING A MODEL (vllm_lb/provision.py, vllm_lb/inventory.py, lb/cluster/fetch-checkpoint): a recipe dropped on
a lane whose model is in no box's store is fetched where the deploy scripts download (MODELS_DIR), copied into the
head's store in the standard layout, checked from every other box, and only then switched up.

THE STANDARD LAYOUT (R9a). A model nobody staged by hand whose every needed checkpoint has a source is a STORE MODEL
(catalog.ModelSpec.in_store): its folder is `<store>/hub/models--<org>--<name>/snapshots/<rev>` in each box's own
`boxes.<b>.storage.models`, and tp-rank is pointed at THAT box's `<store>/hub`. A box whose store is the head's drive
sees the head's copy; a box whose store is elsewhere is refused by name — never a second copy made silently.

Everything runs for real against stand-ins: a loopback hub (tests/demo/fake_hub.py) and an ssh that runs the command
in a local bash under the box's own home (`FAKE_SSH`), so the stage step runs the very script a box would.
"""
from __future__ import annotations

import http.client
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from tests.demo.fake_hub import FakeHub
from tests.fleet_files import REFERENCE_CHECKPOINTS, write
from tests.fakes import RoomyHw
from tests.test_placement import HEADS, NATIVE, _native_target, STORE, RecordedProber, native_tag, pins, stock
from vllm_lb import catalog as catalog_mod
from vllm_lb.catalog import CLUSTER_MODE, ModelCatalog, library_sources
from vllm_lb.config import Config
from vllm_lb.fleet import catalog_deployment_of, parse_fleet
from vllm_lb.hub import Hub
from vllm_lb.inventory import Remote
from tests.wiring import WIRING

WEIGHTS = library_sources()[NATIVE].weights
REL = WEIGHTS.hub_path
DFLASH = "qwen3.8-27b-sglang-dflash2"

FAKE_SSH = r'''#!/usr/bin/env python3
"""An ssh that is not a network: what sshd does with a plain key — the command line to the box's shell (a local
`bash -c` under the box's own home, homes/<target>), stdin passed through. Every call is logged. The box has NO ROUTE
TO THE HUB: every http(s) request made on it goes to a proxy on a port nothing listens on (a box may sit behind no
internet; only the gateway asks the hub)."""
import json, os, subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parent
args = sys.argv[1:]
with (root / "ssh-calls.jsonl").open("a") as f:
    f.write(json.dumps(args) + "\n")
if (root / "ssh-refuse").exists():
    sys.stderr.write(args[-2] + ": Connection refused\n")
    sys.exit(255)
home = root / "homes" / args[-2].replace("@", "_")
home.mkdir(parents=True, exist_ok=True)
offline = {k: "http://127.0.0.1:9" for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")}
env = {k: v for k, v in os.environ.items() if k.lower() != "no_proxy"}
sys.exit(subprocess.run(["bash", "-c", args[-1]], stdin=sys.stdin, env={**env, **offline, "HOME": str(home)}).returncode)
'''


def fleet_text(tmp_path: Path, *, node2_store: str | None = None, staged_without=(NATIVE,), extra_servers="") -> str:
    """HEADS with a store on both pair boxes — node-1's `<tmp>/drive`, node-2's the same drive unless told — and the
    reference checkpoints minus the models to be provisioned."""
    drive = tmp_path / "drive"
    line = f"    storage: {{models: /srv/models, images: {STORE}}}\n"
    text = HEADS.replace(line, f"    storage: {{models: {drive}, images: {drive}-img}}\n", 1)
    text = text.replace(line, f"    storage: {{models: {node2_store or drive}, images: {drive}-img}}\n", 1)
    assert line not in text
    if extra_servers:
        text = text.replace("  node-1-classic:", extra_servers + "  node-1-classic:")
    staged = "\n".join(line for line in REFERENCE_CHECKPOINTS.splitlines()
                       if not any(f"  {m}:" in line for m in staged_without))
    return text + staged + "\n"


class Gateway:
    def __init__(self, tmp_path, proxy, hub, run, hubsrv):
        self.tmp_path, self.proxy, self.hub, self.run, self.hubsrv = tmp_path, proxy, hub, run, hubsrv
        self.api = proxy.servers_api
        self.said: list[str] = []

    def call(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.proxy.port, timeout=30)
        conn.request(method, path, body=None if body is None else json.dumps(body),
                     headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"{}")

    def fleet(self) -> dict:
        return yaml.safe_load((self.tmp_path / "fleet.yml").read_text())

    def job(self, name="flash-next") -> dict:
        return self.api.provisioner.read(name) or {}

    def wait(self, name="flash-next", until=("done", "failed"), timeout=30.0) -> dict:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            j = self.job(name)
            if j.get("state") in until:
                t = self.api.provisioner.jobs.get(name)
                if t is None or t.thread is None or not t.thread.is_alive() or j.get("state") == "failed":
                    return j
            time.sleep(0.05)
        raise AssertionError(f"{name}'s job did not reach {until}: {self.job(name)}")

    def ssh_calls(self) -> list:
        p = self.tmp_path / "ssh" / "ssh-calls.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    """boot(text=None, env=…) → a listening Gateway over a fleet with stores, a fake hub serving NATIVE's weights, a
    fake ssh; the declared pair off and both boxes holding the native image."""
    from vllm_lb.cluster_run import ClusterRun
    from vllm_lb.proxy import Proxy
    started, hubs = [], []
    (tmp_path / "ssh").mkdir()
    (tmp_path / "ssh" / "ssh").write_text(FAKE_SSH)
    (tmp_path / "ssh" / "ssh").chmod(0o755)

    def boot(text=None, *, env=None, hubsrv=None, fresh=True, images=(native_tag(),), said=None):
        if fresh:
            write(tmp_path, text if text is not None else fleet_text(tmp_path))
        (tmp_path / "download").mkdir(exist_ok=True)
        if hubsrv is None:
            hubsrv = FakeHub(WEIGHTS.repo, WEIGHTS.revision)
            hubs.append(hubsrv)
        for b in ("node-1", "node-2"):
            stock(tmp_path, b, {t: {"id": "sha256:" + "a" * 64, "bytes": 21_000_000_000} for t in images},
                  store=f"{tmp_path / 'drive'}-img")
        e = {"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": str(tmp_path / "fleet.yml"),
             "LB_SERVER_STATE": str(tmp_path / "cluster.json"), "MODELS_DIR": str(tmp_path / "download"),
             "HF_ENDPOINT": hubsrv.url, **(env or {})}
        cfg = replace(Config.from_env(e), listen_host="127.0.0.1", listen_port=0)
        cat = ModelCatalog.load(deployment=catalog_deployment_of(tmp_path / "fleet.yml"))
        hub = Hub(cfg)
        run = ClusterRun(cfg, hub, cat)
        run.start(None)
        proxy = Proxy(cfg, hub, cluster_switch=None, run=run, catalog=cat, hw=RoomyHw())   # the start gate's box has room: these tests are the fetch's, test_start_gate the gate's
        proxy.servers_api.pins_dir = pins(tmp_path)
        proxy.servers_api.prober = RecordedProber(tmp_path)        # the image is the image tests' (test_provision_image)
        proxy.servers_api.provisioner._remote = Remote(key_path="k", known_hosts="kh",
                                                       ssh_bin=str(tmp_path / "ssh" / "ssh"),
                                                       control_dir=str(tmp_path))
        proxy.start()
        started.append(proxy)
        g = Gateway(tmp_path, proxy, hub, run, hubsrv)
        hub.set_cluster({**hub.cluster_views["pair"], "state": "off", "held": False,
                         "desired": {"mode": "classic"}}, "pair")
        from vllm_lb import provision
        real = provision.Job.say

        def say(job, name, text, *a, **kw):
            g.said.append(text)
            return real(job, name, text, *a, **kw)
        monkeypatch.setattr(provision.Job, "say", say)
        return g
    yield boot
    for p in started:
        p.stop()
    for h in hubs:
        h.close()


def drop(g, recipe=NATIVE):
    return g.call("POST", "/lb/servers", {"recipe": recipe, "group": "pair"})


# ── the catalog: a sourced model nobody staged is a STORE model ─────────────────────────────────────────────────────

def _store_catalog(tmp_path, without=(NATIVE,)) -> ModelCatalog:
    return ModelCatalog.load(deployment=catalog_deployment_of(write(tmp_path, fleet_text(tmp_path,
                                                                                         staged_without=without))))


def test_a_fetchable_model_is_a_store_model_at_the_standard_layout(tmp_path):
    cat = _store_catalog(tmp_path)
    spec = cat.get(NATIVE)
    assert spec is not None and spec.in_store and NATIVE in cat.fetchable
    assert spec.path == f"hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/{WEIGHTS.revision}"
    assert spec.parent == "hub" and spec.name == spec.path[len("hub/"):]
    assert spec.cluster_dirs == (), "never looked for under MODELS_SEARCH_DIRS"
    assert spec.dirs_on("~/models", "node-1") == ("~/models/hub",)
    with pytest.raises(ValueError) as e:
        spec.dirs_on(None, "node-2")
    assert "boxes.node-2.storage.models" in str(e.value)
    assert not spec.profile(CLUSTER_MODE).default, "a model nobody staged is never preselected"


def test_a_store_models_drafter_sits_under_the_same_hub(tmp_path):
    spec = _store_catalog(tmp_path, without=(DFLASH,)).get(DFLASH)
    draft = library_sources()[DFLASH].draft
    assert spec.in_store and spec.draft_name == draft.hub_path[len("hub/"):]


def test_a_hand_staged_model_is_unchanged(tmp_path):
    spec = _store_catalog(tmp_path).get("glm-5.3-flash-nvfp4")
    assert not spec.in_store and spec.name == "GLM-5.3-Flash-NVFP4" and spec.parent == "glm53-flash-cluster"


def test_a_server_written_by_hand_cannot_name_a_store_model(tmp_path):
    text = fleet_text(tmp_path).replace("    max_num_batched_tokens: 8192\n",
                                        f"    max_num_batched_tokens: 8192\n    choices: [{NATIVE}]\n", 1)
    with pytest.raises(ValueError) as e:
        parse_fleet(text, "fleet.yml")
    assert f"checkpoints.{NATIVE}.path" in str(e.value) and "not on any box yet" in str(e.value)


def test_a_recipe_server_of_a_store_model_needs_a_store_on_every_box(tmp_path):
    entry = (f"  flash-next:\n    load_balancer: none\n    control: ssh\n    boxes: [node-1, node-2]\n"
             f"    recipe: {NATIVE}\n    target: 2x-gb10\n")
    text = fleet_text(tmp_path, extra_servers=entry)
    parse_fleet(text, "fleet.yml")
    bare = text.replace(f"    storage: {{models: {tmp_path / 'drive'}, images: {tmp_path / 'drive'}-img}}\n", "", 2)
    with pytest.raises(ValueError) as e:
        parse_fleet(bare, "fleet.yml")
    assert "boxes.node-1.storage" in str(e.value)


def test_the_executor_points_tp_rank_at_each_boxs_own_store(tmp_path):
    from vllm_lb.cluster import ClusterHost
    from vllm_lb.cluster_exec import SshExecutor
    ssh = tmp_path / "ssh"
    ssh.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" >> \"$(dirname \"$0\")/calls\"\n"
                   "echo '{\"ok\": true, \"done\": \"started\"}'\n")
    ssh.chmod(0o755)
    ex = SshExecutor(key_path="k", known_hosts="kh", script_path=str(ssh), ssh_bin=str(ssh), control_dir=str(tmp_path))
    spec = _store_catalog(tmp_path).get(NATIVE)
    host = ClusterHost("node-2-gpu", "node-2", "operator@192.0.2.11", "198.51.100.2", models_store="/mnt/shared/m")
    ok, why = ex.up(host, rank=1, gen=1, max_num_seqs=6, max_model_len=262144, spec=spec)
    calls = (tmp_path / "calls").read_text()
    assert "CLUSTER_MODELS_DIRS=/mnt/shared/m/hub" in calls, calls
    assert f"CLUSTER_MODEL_NAME=models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/{WEIGHTS.revision}" in calls
    bare = replace(host, models_store=None)
    ok, why = ex.up(bare, rank=1, gen=2, max_num_seqs=6, max_model_len=262144, spec=spec)
    assert not ok and "boxes.node-2.storage.models" in why


# ── the drop: download, copy, check, start ──────────────────────────────────────────────────────────────────────────

def test_a_model_on_no_box_is_downloaded_copied_to_the_head_and_then_started(gateway, tmp_path):
    g = gateway()
    status, body = drop(g)
    assert status == 201, body
    assert [s["phase"] for s in body["provisioning"]] == ["download"] and body["desired"] is None
    assert g.fleet()["servers"]["flash-next"]["recipe"] == NATIVE, "written at once"
    job = g.wait()
    assert job["state"] == "done", job
    assert any(s.startswith("downloading weights nvidia/Qwen3.8-Flash-Next-NVFP4@") and s.endswith("%")
               for s in g.said), g.said
    assert any(s.startswith("copying weights") and "to node-1" in s for s in g.said), g.said
    assert (tmp_path / "download" / REL / ".verified").is_file(), "downloaded where the deploy scripts download"
    assert (tmp_path / "drive" / REL / ".verified").is_file(), "copied into the head's store, standard layout"
    for path, data in g.hubsrv.files.items():
        assert (tmp_path / "drive" / REL / path).read_bytes() == data
    d = g.run.switches["flash-next"].load()
    assert d.mode == "cluster" and d.model_choice == NATIVE, "then switched up: it loads"
    assert "flash-next" not in g.run.preparing


def test_the_copy_streams_the_bytes_over_ssh_and_never_points_the_box_at_the_download(gateway, tmp_path, monkeypatch):
    """No disk is shared (2026-12-05: a box without the download disk mounted at MODELS_DIR's path failed the copy):
    the gateway streams the download's bytes over its own ssh to fetch-checkpoint `receive` on the head, so the box's
    command line names no gateway path; the board's copy phase carries done/total bytes up to the whole checkpoint."""
    from vllm_lb import provision
    phases = []
    g = gateway()
    real = provision.Job.say

    def say(job, name, text, done=None, total=None, unit=None, **kw):
        phases.append((name, text, done, total, unit))
        return real(job, name, text, done, total, unit, **kw)
    monkeypatch.setattr(provision.Job, "say", say)
    assert drop(g)[0] == 201
    assert g.wait()["state"] == "done"
    copies = [c for c in g.ssh_calls() if " receive --dest " in c[-1]]
    assert len(copies) == 1, g.ssh_calls()
    assert len([c for c in g.ssh_calls() if " held --dest " in c[-1]]) == 1, "asked first what the head holds"
    head_ssh = g.api.provisioner.fleet().boxes["node-1"].ssh
    assert copies[0][:-1] == provision.box_argv(g.api.provisioner.remote, head_ssh, "")[1:-1], \
        "the gateway's own ssh words, on a connection of their own (a cancel must end the box's receive)"
    for c in g.ssh_calls():
        if " receive --dest " in c[-1] or " held --dest " in c[-1]:
            assert c[:4] == ["-o", "ControlMaster=no", "-o", "ControlPath=none"], c
            assert c[-1].startswith("exec 3<&0; ") and c[-1].endswith(provision.BOX_WATCH), c[-1]
    for c in g.ssh_calls():
        assert str(tmp_path / "download") not in c[-1], f"the box is never pointed at the gateway's download: {c}"
        assert " stage " not in c[-1], c
    copying = [p for p in phases if p[0] == "copying"]
    assert copying[0][1].startswith("copying weights") and copying[0][1].endswith("to node-1 0%"), copying
    total = sum(len(d) for d in g.hubsrv.files.values())
    sized = [p for p in copying if p[3] is not None]
    assert sized and all(p[4] == "bytes" for p in sized), copying
    assert sized[-1][2] == sized[-1][3] == total, sized[-1]
    assert sized[-1][1].endswith("to node-1 100%"), sized[-1]


def test_a_second_drop_of_a_model_provisioning_already_fetched_plans_no_download(gateway, tmp_path):
    """The job records what it saw whole in the head's store (Provisioner.record); the next drop of the same model
    (servers_api `_plan` → placement.provision `seen=`) plans no `download` step for it."""
    g = gateway()
    status, body = drop(g)
    assert status == 201 and [s["phase"] for s in body["provisioning"]] == ["download"], body
    assert g.wait()["state"] == "done"
    assert g.api.provisioner.seen("node-1", REL), "the job recorded the head's copy"
    assert g.call("DELETE", "/lb/servers/flash-next")[0] == 202
    g.hub.set_cluster({**g.hub.cluster_views["flash-next"], "state": "off"}, "flash-next")
    g.api.clock = lambda: time.time() + 3600
    g.api.tick()
    assert "flash-next" not in g.fleet()["servers"], "removed"
    status, body = drop(g)
    assert status == 201, body
    assert "download" not in [s["phase"] for s in body.get("provisioning") or []], body


def test_a_server_being_provisioned_holds_its_boxes_and_the_board_says_its_phase(gateway, monkeypatch):
    from vllm_lb import provision
    gate = __import__("threading").Event()
    real = provision.ModelStep._download

    def slow(self, job, item, rel):
        gate.wait(20)
        return real(self, job, item, rel)
    monkeypatch.setattr(provision.ModelStep, "_download", slow)
    g = gateway()
    assert drop(g)[0] == 201
    assert g.run.holding("flash-next"), "provisioning holds the boxes"
    assert "flash-next" in g.run.holders("node-1")
    status, board = g.call("GET", "/lb/board")
    phase = next(s for s in board["servers"] if s["name"] == "flash-next")["phase"]
    assert phase["name"] in ("preparing", "downloading"), phase
    gate.set()
    assert g.wait()["state"] == "done"


def test_the_head_already_holding_it_downloads_nothing(gateway, tmp_path):
    g = gateway()
    hubsrv = g.hubsrv
    stamp(tmp_path / "drive" / REL)
    status, body = drop(g)
    assert status == 201, body
    assert not body.get("provisioning"), "the head was asked before the drop: present, so no job (Phase A F2)"
    assert g.job() == {}
    assert hubsrv.gets == [] and not (tmp_path / "download" / REL).exists()
    assert g.run.switches["flash-next"].load().mode == "cluster"


def stamp(snap: Path, repo: str = WEIGHTS.repo, revision: str = WEIGHTS.revision) -> None:
    """A copy at `snap` stamped verified (fetch-checkpoint's `.verified`: one JSON line naming what it holds)."""
    snap.mkdir(parents=True)
    (snap / ".verified").write_text(json.dumps({"repo": repo, "revision": revision, "files": 1, "bytes": 1}))


@pytest.mark.parametrize("said,bad", [("repo", {"repo": "other/Model"}), ("revision", {"revision": "f" * 40}),
                                       ("unreadable", None)])
def test_a_head_copy_stamped_for_another_checkpoint_is_not_present_and_is_named(gateway, tmp_path, said, bad):
    """PRESENT = the standard path exists AND its `.verified` names the wanted repo and revision (R9a). A stamp that
    names something else (or cannot be read) is refused with the path and the difference named — never read as
    present, never fetched over."""
    g = gateway()
    snap = tmp_path / "drive" / REL
    if bad is None:
        snap.mkdir(parents=True)
        (snap / ".verified").write_text("not json")
    else:
        stamp(snap, **bad)
    # the head is asked before the drop (Phase A F2): refused there, naming the folder — nothing written, no job
    status, body = drop(g)
    assert status == 409, body
    err = body["error"]
    assert err["kind"] == "store_foreign" and err["box"] == "node-1", err
    assert str(snap) in err["message"] and said in err["message"], err["message"]
    assert "flash-next" not in g.fleet()["servers"] and "flash-next" not in g.api.provisioner.jobs
    assert g.hubsrv.gets == [], "nothing fetched over it"
    assert "flash-next" not in g.run.switches


def test_a_member_box_holding_another_revision_at_its_path_fails_naming_the_box(gateway, tmp_path):
    g = gateway(fleet_text(tmp_path, node2_store=str(tmp_path / "elsewhere")))
    stamp(tmp_path / "elsewhere" / REL, revision="e" * 40)
    assert drop(g)[0] == 201
    job = g.wait()
    assert job["state"] == "failed"
    assert "node-2" in job["error"] and "revision" in job["error"] and "e" * 12 in job["error"], job["error"]


def test_a_box_that_does_not_see_the_heads_store_fails_naming_the_box_and_the_path(gateway, tmp_path):
    g = gateway(fleet_text(tmp_path, node2_store=str(tmp_path / "elsewhere")))
    assert drop(g)[0] == 201
    job = g.wait()
    assert job["state"] == "failed"
    assert "node-2" in job["error"] and f"{tmp_path / 'elsewhere'}/{REL}" in job["error"], job["error"]
    assert not (tmp_path / "elsewhere" / REL).exists(), "never a silent second copy"
    assert g.run.switches["flash-next"].load().mode != "cluster"
    status, board = g.call("GET", "/lb/board")
    phase = next(s for s in board["servers"] if s["name"] == "flash-next")["phase"]
    assert phase["name"] == "failed" and "node-2" in phase["reason"]


def test_a_member_box_is_asked_once_never_waited_on(gateway, tmp_path, monkeypatch):
    """The member's probe does not depend on a shared mount's cache (inventory `_fresh`), so there is nothing to wait
    out: an absent member fails at the first ask — no window, no mount option restated in code."""
    from vllm_lb import provision
    asked = []
    real = provision.ModelStep._present

    def count(self, job, box, path, item):
        if box == "node-2":
            asked.append(path)
            return False
        return real(self, job, box, path, item)
    g = gateway()
    status, body = drop(g)
    assert status == 201
    g.wait()
    monkeypatch.setattr(provision.ModelStep, "_present", count)
    asked.clear()
    job = provision.Job(g.api.provisioner, "flash-next", {**g.job(), "state": "running"})
    with pytest.raises(provision.StepFailed, match="node-2 cannot read"):
        provision.ModelStep().run(job)
    assert len(asked) == 1, asked


def test_an_unreachable_box_fails_naming_it_never_absent(gateway, tmp_path):
    g = gateway()
    (tmp_path / "ssh" / "ssh-refuse").write_text("")
    # the head's store is asked before the drop (Phase A F2): unanswered, the drop is refused naming it — never absent
    status, body = drop(g)
    assert status == 503, body
    err = body["error"]
    assert err["kind"] == "unreachable" and err["box"] == "node-1" and "refused" in err["message"], err
    assert "flash-next" not in g.fleet()["servers"] and "flash-next" not in g.api.provisioner.jobs
    assert g.hubsrv.gets == [], "an unanswered probe never starts a download"


def test_a_gated_source_without_its_token_file_fails_naming_it_and_retry_after_writing_it_goes_on(
        gateway, tmp_path, monkeypatch):
    gated = replace(WEIGHTS, gated=True)
    sources = library_sources()
    monkeypatch.setattr(catalog_mod, "library_sources",
                        lambda: {**sources, NATIVE: replace(sources[NATIVE], weights=gated)})
    # A token goes only to an https hub (fetch-checkpoint): the fake hub serves TLS, its certificate trusted the way
    # an operator's private CA is — SSL_CERT_FILE in the gateway's environment, which the fetch is given.
    hubsrv = FakeHub(WEIGHTS.repo, WEIGHTS.revision, gated=True, token="hf_test_never_printed", tls=True)
    monkeypatch.setenv("SSL_CERT_FILE", hubsrv.cafile)
    token = tmp_path / "secrets" / "hf_token"
    g = gateway(env={"HF_TOKEN_FILE": str(token)}, hubsrv=hubsrv)
    try:
        assert drop(g)[0] == 201
        job = g.wait()
        assert job["state"] == "failed" and "HF_TOKEN_FILE" in job["error"] and "model is gated" in job["error"], job
        assert hubsrv.gets == []
        token.parent.mkdir()
        token.write_text("hf_test_never_printed\n")
        status, body = g.call("POST", "/lb/servers/flash-next/retry")
        assert status == 202 and body["provisioning"] is True, body
        assert g.wait()["state"] == "done", g.job()
        assert g.run.switches["flash-next"].load().mode == "cluster", "no restart: the file was read on Retry"
        assert "hf_test_never_printed" not in json.dumps(g.job())
    finally:
        hubsrv.close()


def test_a_restart_mid_fetch_resumes_where_it_stopped(gateway, tmp_path):
    entry = (f"  flash-next:\n    load_balancer: none\n    control: ssh\n    boxes: [node-1, node-2]\n"
             f"    recipe: {NATIVE}\n    target: 2x-gb10\n")
    write(tmp_path, fleet_text(tmp_path, extra_servers=entry))
    hubsrv = FakeHub(WEIGHTS.repo, WEIGHTS.revision)
    part = tmp_path / "download" / f"{REL}.partial"
    (part / "sub").mkdir(parents=True)
    big = "model-00001.safetensors"
    (part / big).write_bytes(hubsrv.files[big][:100_000])
    for path, data in hubsrv.files.items():
        if path != big:
            (part / path).write_bytes(data)
    state = tmp_path / "servers" / "flash-next"
    state.mkdir(parents=True)
    (state / "provision.json").write_text(json.dumps({
        "server": "flash-next", "recipe": NATIVE, "target": "2x-gb10", "boxes": ["node-1", "node-2"],
        "settings": None, "state": "running", "step": "model", "phase": {"name": "downloading"}, "error": ""}))
    try:
        g = gateway(fresh=False, hubsrv=hubsrv)
        g.api.tick()
        assert g.wait()["state"] == "done", g.job()
        assert hubsrv.gets == [(big, 100_000)], "only the rest of the cut file"
        assert g.run.switches["flash-next"].load().mode == "cluster"
    finally:
        hubsrv.close()


def test_the_drafter_is_fetched_when_the_target_needs_it(gateway, tmp_path):
    from vllm_lb.hardware import types
    from vllm_lb.images import image_for
    from vllm_lb import recipes
    src = library_sources()[DFLASH]
    hubsrv = FakeHub(src.weights.repo, src.weights.revision)
    hubsrv.add(src.draft.repo, src.draft.revision, {"config.json": b'{"model_type": "draft"}',
                                                    "model.safetensors": b"d" * 70_000})
    hw = types()["gb10"]
    tag = image_for("sglang", recipes.library()[DFLASH].cluster["build"], hw.accelerator.key,
                    hw.host_platform.value).image
    try:
        g = gateway(fleet_text(tmp_path, staged_without=(DFLASH,)), hubsrv=hubsrv, images=(native_tag(), tag))
        status, body = drop(g, DFLASH)
        assert status == 201, body
        assert [s["what"] for s in body["provisioning"]] == ["weights", "draft"]
        name = body["server"]
        assert g.wait(name)["state"] == "done", g.job(name)
        assert (tmp_path / "drive" / src.draft.hub_path / ".verified").is_file()
        assert src.draft.repo in hubsrv.repos_fetched and src.weights.repo in hubsrv.repos_fetched
    finally:
        hubsrv.close()


def test_the_head_held_by_a_broker_engine_refuses_the_fetch_in_plain_words(gateway):
    from vllm_lb.state import VLLM
    g = gateway()
    b = next(b for b in g.hub.backends() if b.kind == VLLM and b.box == "node-1")
    b.live = True
    status, body = drop(g)
    assert status == 409 and body["error"]["message"].startswith(
        "node-1 is busy with node-1-classic and is needed to prepare this recipe: "), body
    assert "flash-next" not in g.fleet()["servers"]


def test_binning_a_server_being_provisioned_cancels_its_job(gateway, monkeypatch):
    from vllm_lb import provision
    gate = __import__("threading").Event()

    def stuck(self, job, item, rel):
        gate.wait(20)
        raise provision.StepFailed("cancelled")
    monkeypatch.setattr(provision.ModelStep, "_download", stuck)
    g = gateway()
    assert drop(g)[0] == 201
    assert g.call("DELETE", "/lb/servers/flash-next")[0] == 202
    g.api.clock = lambda: time.time() + 3600
    g.api.tick()
    gate.set()
    job = g.api.provisioner.jobs["flash-next"]
    job.thread.join(5)
    assert job.cancelled.is_set() and "flash-next" not in g.run.preparing


def test_no_download_disk_fails_naming_it(gateway, tmp_path):
    g = gateway(env={"MODELS_DIR": ""})
    assert drop(g)[0] == 201
    job = g.wait()
    assert job["state"] == "failed" and "MODELS_DIR is not set" in job["error"], job


def test_a_download_disk_not_mounted_in_the_gateway_fails_naming_the_override(gateway, tmp_path):
    g = gateway(env={"MODELS_DIR": str(tmp_path / "not-mounted")})
    assert drop(g)[0] == 201
    job = g.wait()
    assert job["state"] == "failed" and "docker-compose.fetch.yml" in job["error"], job
    assert not (tmp_path / "not-mounted").exists(), "never written into the container's own layer"


def test_a_gateway_with_no_path_fails_the_download_naming_it_never_a_default(tmp_path, monkeypatch):
    """The fetch runs under the gateway's own PATH: unset, the step fails naming it — no built-in search path."""
    from types import SimpleNamespace
    from vllm_lb import provision
    (tmp_path / "download").mkdir()
    ran = []
    cfg = SimpleNamespace(models_dir=str(tmp_path / "download"), hf_endpoint="http://hub.invalid", hf_token_file="")
    job = SimpleNamespace(p=SimpleNamespace(cfg=lambda: cfg, script=Path("fetch-checkpoint")),
                          say=lambda *a, **kw: None, stream=lambda argv, **kw: ran.append(kw["env"]))
    item = provision.items(*_native_target(), library_sources()[NATIVE])[0]
    provision.ModelStep()._download(job, item, REL)
    assert ran and ran[0]["PATH"] == os.environ["PATH"], "the gateway's own PATH, passed through"
    monkeypatch.delenv("PATH")
    with pytest.raises(provision.StepFailed) as e:
        provision.ModelStep()._download(job, item, REL)
    assert "PATH is not set" in str(e.value) and len(ran) == 1, "refused before anything runs"


def test_the_fetch_override_mounts_the_download_disk_at_its_own_path_and_the_secrets_read_only():
    lb = Path(__file__).resolve().parents[1]
    doc = yaml.safe_load((lb / "docker-compose.fetch.yml").read_text())
    models, secrets = doc["services"]["vllm-lb"]["volumes"]
    assert models["source"] == models["target"] and models["source"].startswith("${MODELS_DIR:?")
    assert models["bind"]["create_host_path"] is False
    assert (secrets["source"], secrets["target"], secrets["read_only"]) == ("./secrets", "/run/secrets", True)
    env = (lb / ".env.example").read_text()
    assert "# HF_TOKEN_FILE=/run/secrets/hf_token" in env and "docker-compose.fetch.yml" in env


def test_a_boxs_stamps_are_read_in_one_call_whatever_they_hold(tmp_path):
    """inventory.Remote.markers: each folder's `.verified` text (None where there is none) from ONE ssh call, sent
    base64 so a stamp with newlines or quotes cannot break the one-line-per-folder answer; marker_problem judges it."""
    from vllm_lb.inventory import marker_problem
    (tmp_path / "ssh").mkdir()
    ssh = tmp_path / "ssh" / "ssh"
    ssh.write_text(FAKE_SSH)
    ssh.chmod(0o755)
    remote = Remote(key_path="k", known_hosts="kh", ssh_bin=str(ssh), control_dir=str(tmp_path))
    good, odd, empty, none = (tmp_path / n for n in ("good", "odd", "empty", "none"))
    stamp(good)
    odd.mkdir()
    (odd / ".verified").write_text('{"repo": "a\\nb", "x": "\'"}\n')
    empty.mkdir()
    (empty / ".verified").write_text("")
    said = remote.markers("node-1", "u@node-1", [str(good), str(odd), str(empty), str(none)])
    from tests.fakes import dialled
    calls = [json.loads(line) for line in (tmp_path / "ssh" / "ssh-calls.jsonl").read_text().splitlines()]
    assert len(dialled(calls)) == 1
    want = {"repo": WEIGHTS.repo, "revision": WEIGHTS.revision}
    assert marker_problem(said[str(good)], want) == ""
    assert "repo" in marker_problem(said[str(odd)], want)
    assert "unreadable" in marker_problem(said[str(empty)], want)
    assert said[str(none)] is None and marker_problem(None, want) == "no .verified"


def test_a_stop_while_provisioning_cancels_the_job_and_a_start_plans_it_again(gateway, tmp_path, monkeypatch):
    """A PLAIN STOP of a server being provisioned (POST /lb/servers/<n> {enabled: false}) cancels its job for good: the
    job never switches it up after the Stop, and no tick — nor a restart — resumes it. A Start afterwards plans it
    again: the job runs from the top, asks the head first, fetches only what is missing, then switches it up."""
    from vllm_lb import provision
    gate = __import__("threading").Event()
    real = provision.ModelStep._download

    def held(self, job, item, rel):
        gate.wait(20)
        return real(self, job, item, rel)
    monkeypatch.setattr(provision.ModelStep, "_download", held)
    g = gateway()
    assert drop(g)[0] == 201
    assert g.call("POST", "/lb/servers/flash-next", {"enabled": False})[0] == 202
    gate.set()
    job = g.api.provisioner.jobs["flash-next"]
    job.thread.join(10)
    assert job.cancelled.is_set() and "flash-next" not in g.run.preparing
    assert not g.run.wants_up("flash-next"), "never switched up after the Stop"
    assert g.job()["state"] == "stopped", g.job()
    g.api.tick()
    assert g.job()["state"] == "stopped", "no tick resumes a stopped job"
    assert not g.run.holding("flash-next")
    status, board = g.call("GET", "/lb/board")
    phase = next(s for s in board["servers"] if s["name"] == "flash-next")["phase"]
    assert phase["name"] != "downloading", phase
    # A START PLANS IT AGAIN: the job, from the top — then up.
    status, body = g.call("POST", "/lb/servers/flash-next", {"enabled": True})
    assert status == 202 and body.get("provisioning") is True, body
    assert g.wait()["state"] == "done", g.job()
    assert (tmp_path / "drive" / REL / ".verified").is_file()
    assert g.run.switches["flash-next"].load().mode == "cluster"


def test_a_stop_landing_while_the_job_writes_its_phase_is_never_undone(gateway, monkeypatch):
    """REVIEW r25: a phase write the job's thread checked `cancelled` for, held inside its write while the Stop runs,
    must land BEFORE the Stop's `stopped` — never after it, or provision.json says `running` again and the next tick
    resumes the job the operator stopped. Job.save and Provisioner.stop share the job's lock."""
    import threading
    from vllm_lb import provision
    gate, armed, entered, release = (threading.Event() for _ in range(4))
    real_write = provision.write_json

    def held_write(path, state):
        if armed.is_set() and threading.current_thread().name == "provision-flash-next":
            armed.clear()
            entered.set()
            release.wait(20)
        return real_write(path, state)
    monkeypatch.setattr(provision, "write_json", held_write)

    def phase_then_stopped(self, job, item, rel):
        gate.wait(20)
        armed.set()
        job.say("downloading", "downloading 1%", force=True)       # its write is held past the Stop
        raise provision.StepFailed("cancelled")
    monkeypatch.setattr(provision.ModelStep, "_download", phase_then_stopped)
    g = gateway()
    assert drop(g)[0] == 201
    job = g.api.provisioner.jobs["flash-next"]
    gate.set()
    assert entered.wait(10), "the job's phase write began"
    answers = []
    stopper = threading.Thread(target=lambda: answers.append(
        g.call("POST", "/lb/servers/flash-next", {"enabled": False})[0]))
    stopper.start()
    time.sleep(0.5)                                                 # the Stop has run (or waits on the job's lock)
    release.set()
    stopper.join(20)
    job.thread.join(10)
    assert answers == [202]
    assert g.job()["state"] == "stopped", f"after the Stop, provision.json says {g.job()['state']}"
    g.api.tick()
    assert g.api.provisioner.jobs["flash-next"] is job, "no tick starts a new job for a stopped server"
    assert g.job()["state"] == "stopped"


# ── the job's guards, each pinned (review r25: mutants no test killed) ──────────────────────────────────────────────

class _FakeApi:
    """What a Provisioner reads of its gateway, nothing more: a state dir, the run's lock and `preparing`, the switch's
    path (`switch_up`, recorded; its answer set by the test) and the board's change bell."""

    def __init__(self, tmp_path):
        import threading
        from types import SimpleNamespace
        self.tmp_path, self.ups, self.answer = tmp_path, [], (202, {})
        self.run = SimpleNamespace(lock=threading.Lock(), preparing=set(), cfg=SimpleNamespace(clusters=[]),
                                   holders=lambda box: [])
        self.proxy = SimpleNamespace(hub=SimpleNamespace(notify_change=lambda: None))

    def _state_dir(self, name):
        d = self.tmp_path / name
        d.mkdir(exist_ok=True)
        return str(d)

    def switch_up(self, name, state):
        self.ups.append(name)
        return self.answer


def _job(tmp_path, state="running"):
    from vllm_lb import provision
    p = provision.Provisioner(_FakeApi(tmp_path), steps=())
    st = {"server": "s", "recipe": NATIVE, "target": "t", "boxes": ["node-1"], "settings": None, "state": state,
          "step": None, "phase": {"name": "preparing", "said": "preparing"}, "error": ""}
    provision.write_json(p.path("s"), st)
    job = p.jobs["s"] = provision.Job(p, "s", st)
    return p, job


def test_a_cancelled_job_says_nothing_more_not_even_in_memory(tmp_path):
    p, job = _job(tmp_path)
    job.cancel()
    job.say("downloading", "downloading 5%", force=True)
    assert job.state["phase"]["name"] == "preparing", "a cancelled job's phase stays what it was stopped at"
    assert p.read("s")["phase"]["name"] == "preparing"


def test_a_cancel_landing_between_the_phase_check_and_its_write_writes_nothing(tmp_path, monkeypatch):
    """Job.save checks `cancelled` under the job's lock: a cancel that lands after `say`'s own check (here: while it
    reads the clock) still keeps its write off the file."""
    from types import SimpleNamespace
    from vllm_lb import provision
    p, job = _job(tmp_path)

    def cancelling_clock():
        job.cancel()
        return 1e9
    monkeypatch.setattr(provision, "time", SimpleNamespace(monotonic=cancelling_clock))
    job.say("downloading", "downloading 5%", force=True)
    assert p.read("s")["phase"]["name"] == "preparing", p.read("s")


def test_a_cancelled_job_never_switches_its_server_up(tmp_path):
    p, job = _job(tmp_path)
    job.cancel()
    p.done(job)
    assert p.api.ups == [] and p.read("s")["state"] == "running"


def test_a_refused_first_switch_fails_the_job_and_keeps_it_for_retry(tmp_path):
    """BY DESIGN: every checkpoint in place but the switch refused the start → the job is FAILED with the switch's
    words (its entry kept: Retry runs it again, or the operator bins it) — never marked done."""
    from vllm_lb import provision
    p, job = _job(tmp_path)
    p.api.answer = (409, {"error": {"message": "server 's' cannot start: box node-1 is held"}})
    job.run()
    said = p.read("s")
    assert said["state"] == "failed", said
    assert said["error"] == ("its checkpoints are in place, but its start was refused: server 's' cannot start: box "
                             "node-1 is held"), said
    p.api.answer = (202, {})
    assert p.retry("s") is True
    p.jobs["s"].thread.join(10)
    assert p.read("s")["state"] == "done" and p.api.ups == ["s", "s"]


def test_a_start_while_the_stopped_jobs_thread_winds_down_is_409_and_starts_nothing(tmp_path):
    import threading
    p, job = _job(tmp_path, state="stopped")
    hold = threading.Event()
    job.thread = threading.Thread(target=hold.wait, args=(20,), daemon=True)
    job.thread.start()
    try:
        status, body = p.restart("s")
        assert status == 409 and body["error"]["type"] == "provisioning_stopping", body
        assert p.jobs["s"] is job and p.read("s")["state"] == "stopped"
    finally:
        hold.set()


def test_a_cancel_landing_between_the_check_and_the_start_ends_what_was_started(tmp_path, monkeypatch):
    """`stream`: a cancel that lands after its `cancelled` check but before its process exists (so `cancel` had
    nothing to terminate) — the process is terminated as soon as it is started, and the step ends `cancelled`."""
    import subprocess
    import sys
    import threading
    from vllm_lb import provision
    p, job = _job(tmp_path)
    real, started = subprocess.Popen, []

    def cancel_then_start(*a, **kw):
        job.cancel()                                    # proc is still None: nothing for cancel to end
        started.append(real(*a, **kw))
        return started[-1]
    monkeypatch.setattr(provision.subprocess, "Popen", cancel_then_start)
    said = []

    def go():
        try:
            job.stream([sys.executable, "-c", "import time; time.sleep(30)"], stdin=None, env=None,
                       phase=lambda d, t: None)
        except provision.StepFailed as exc:
            said.append(str(exc))
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(10)
    try:
        assert not t.is_alive(), "the started process was left running past the cancel"
        assert said == ["cancelled"]
    finally:
        for proc in started:
            proc.kill()


def test_the_board_reads_a_cancelled_jobs_file_not_its_memory(tmp_path):
    """After a Stop the job's memory still says `downloading` (it says nothing more once cancelled); the board reads the
    file, which says `stopped` — no phase."""
    from vllm_lb import provision
    p, job = _job(tmp_path)
    job.state["phase"] = {"name": "downloading", "said": "downloading 40%"}
    p.stop("s")
    assert job.cancelled.is_set() and p.read("s")["state"] == provision.STOPPED
    assert p.phase("s") is None


def test_a_box_answering_a_flag_other_than_1_is_not_read_as_a_stamp(tmp_path):
    """inventory.Remote.markers: each line is `0` or `1 <base64>`; any other flag is a malformed answer — the box
    could not be asked — never a stamp."""
    import base64
    from vllm_lb.inventory import StoreUnreachable
    ssh = tmp_path / "ssh"
    stamp_b64 = base64.b64encode(json.dumps({"repo": WEIGHTS.repo, "revision": WEIGHTS.revision}).encode()).decode()
    ssh.write_text(f"#!/bin/sh\necho '2 {stamp_b64}'\n")
    ssh.chmod(0o755)
    remote = Remote(key_path="k", known_hosts="kh", ssh_bin=str(ssh), control_dir=str(tmp_path))
    with pytest.raises(StoreUnreachable) as exc:
        remote.markers("node-1", "u@node-1", [str(tmp_path / "x")])
    assert "node-1 could not be asked about its store" in str(exc.value)


def test_a_store_path_with_a_space_and_a_quote_is_read_as_one_path_on_the_box(tmp_path):
    (tmp_path / "ssh").mkdir()
    ssh = tmp_path / "ssh" / "ssh"
    ssh.write_text(FAKE_SSH)
    ssh.chmod(0o755)
    remote = Remote(key_path="k", known_hosts="kh", ssh_bin=str(ssh), control_dir=str(tmp_path))
    odd = tmp_path / "a store" / "it's here"
    stamp(odd)
    said = remote.markers("node-1", "u@node-1", [str(odd)])
    assert said[str(odd)] is not None and json.loads(said[str(odd)])["repo"] == WEIGHTS.repo


def test_a_head_taken_by_another_engine_after_the_drop_refuses_the_fetch(gateway, monkeypatch):
    """R7 for the fetch and the copy: the head asked again when the job reaches the model step — another holder there
    (it took the box after the drop was placed) fails the job in plain words, nothing downloaded or copied."""
    from vllm_lb import provision
    monkeypatch.setattr(provision.Provisioner, "prepare_problem", lambda self, box, name: (
        f"{box} is busy with node-1-classic and is needed to prepare this recipe: its memory is not stated"))
    g = gateway()
    assert drop(g)[0] == 201
    job = g.wait()
    assert job["state"] == "failed", job
    assert job["error"].startswith("node-1 is busy with node-1-classic and is needed to prepare this recipe: "), job
    assert g.hubsrv.gets == [] and not (g.tmp_path / "drive" / REL).exists()


def test_a_server_taken_back_by_an_all_or_nothing_post_has_its_job_cancelled(gateway, monkeypatch):
    """servers_api `_take_back`: a server this POST started is taken back — its provisioning job cancelled by the
    take-back itself, so it never switches up when its fetch would have finished: even when the switch refuses the
    stop (the Stop's own cancel never ran)."""
    from vllm_lb import provision
    gate = __import__("threading").Event()
    real = provision.ModelStep._download

    def held(self, job, item, rel):
        gate.wait(20)
        return real(self, job, item, rel)
    monkeypatch.setattr(provision.ModelStep, "_download", held)
    g = gateway()
    assert drop(g)[0] == 201
    job = g.api.provisioner.jobs["flash-next"]

    def refused(name):
        raise OSError("its stop was refused: the switch is busy")
    monkeypatch.setattr(g.api, "_stop", refused)
    with g.run.lock:
        g.api._take_back("flash-next")
    gate.set()
    job.thread.join(10)
    assert job.cancelled.is_set()
    assert not g.run.wants_up("flash-next"), "never switched up after it was taken back"


def test_a_new_job_under_the_name_of_a_cancelled_one_writes_its_state_at_once(tmp_path, monkeypatch):
    """The cancelled-job guard is the JOB's (Job.save): a start or a retry writes the state of the NEW job it is about
    to run, so a name reused after a bin (its old job cancelled, still in memory) reads `running` at once — never
    nothing until the new job's first phase."""
    p, old = _job(tmp_path)
    old.cancel()
    import os
    os.unlink(p.path("s"))
    monkeypatch.setattr(p, "_run", lambda name, state: None)
    p.start("s", recipe=NATIVE, target="t", boxes=["node-1"], settings=None)
    assert (p.read("s") or {}).get("state") == "running", p.read("s")
    provision_failed = {**p.read("s"), "state": "failed", "error": "x"}
    from vllm_lb import provision
    provision.write_json(p.path("s"), provision_failed)
    assert p.retry("s") is True and p.read("s")["state"] == "running"


# ── a copy already at the standard path, never stamped (Phase A F2, 2026-12-04) ─────────────────────────────────────

def unstamped(g, snap: Path, *, corrupt: str | None = None) -> None:
    """The hub's files at `snap` as a hand download (`hf download --cache-dir`) leaves them: whole, no `.verified`.
    `corrupt`: one file whose bytes differ."""
    for path, data in g.hubsrv.files.items():
        (snap / path).parent.mkdir(parents=True, exist_ok=True)
        (snap / path).write_bytes(b"x" * len(data) if path == corrupt else data)


def test_an_unstamped_copy_at_the_standard_path_is_verified_in_place_and_nothing_is_downloaded(gateway, tmp_path):
    g = gateway()
    snap = tmp_path / "drive" / REL
    unstamped(g, snap)
    status, body = drop(g)
    assert status == 201, body
    assert [s["phase"] for s in body["provisioning"]] == ["verify"], body["provisioning"]
    assert body["provisioning"][0]["bytes"] is None, "nothing to download"
    job = g.wait()
    assert job["state"] == "done", job
    assert any(s.startswith("verifying weights") and "on node-1" in s for s in g.said), g.said
    assert (snap / ".verified").is_file(), "stamped in place"
    assert g.hubsrv.gets == [] and not (tmp_path / "download" / REL).exists(), "no byte downloaded"
    assert g.run.switches["flash-next"].load().mode == "cluster"
    (call,) = [c for c in g.ssh_calls() if "--verify-only" in c[-1]]
    verify = call[-1]
    assert "--manifest -" in verify and "--endpoint" not in verify and g.hubsrv.url not in verify, verify
    # A cancel ends the box's hashing too (review 2026-12-05): watched on a connection of its own, as builds run.
    from vllm_lb import provision
    assert call[:4] == ["-o", "ControlMaster=no", "-o", "ControlPath=none"], call
    assert verify.startswith("exec 3<&0; ") and verify.endswith(provision.BOX_WATCH), verify


def test_a_copy_brought_with_its_own_manifest_is_judged_against_the_pinned_one_and_refused(gateway, tmp_path):
    """REVIEW r4794806609: another revision copied in WITH its own self-consistent `.hf-manifest.json` was stamped as
    the pinned one. The gateway fetches the pinned repo@revision's manifest itself and the box judges against that."""
    import hashlib
    g = gateway()
    snap = tmp_path / "drive" / REL
    unstamped(g, snap, corrupt="config.json")
    own = g.hubsrv.manifest({**g.hubsrv.files, "config.json": (snap / "config.json").read_bytes()})
    assert hashlib.sha1(b"blob %d\0" % len((snap / "config.json").read_bytes())
                        + (snap / "config.json").read_bytes()).hexdigest() in json.dumps(own)
    (snap / ".hf-manifest.json").write_text(json.dumps(own))
    assert drop(g)[0] == 201
    job = g.wait()
    assert job["state"] == "failed" and str(snap) in job["error"] and "config.json" in job["error"], job
    assert not (snap / ".verified").exists()


def test_a_gated_copy_verifies_with_the_token_only_the_gateway_holds(gateway, tmp_path, monkeypatch):
    """A gated repo's manifest needs the token: the GATEWAY asks the hub with it (HF_TOKEN_FILE in the gateway's
    config, never on the box) and hands the manifest to the box, which has no route to the hub."""
    gated = replace(WEIGHTS, gated=True)
    sources = library_sources()
    monkeypatch.setattr(catalog_mod, "library_sources",
                        lambda: {**sources, NATIVE: replace(sources[NATIVE], weights=gated)})
    hubsrv = FakeHub(WEIGHTS.repo, WEIGHTS.revision, gated=True, token="hf_test_never_printed", tls=True)
    monkeypatch.setenv("SSL_CERT_FILE", hubsrv.cafile)
    token = tmp_path / "secrets" / "hf_token"
    token.parent.mkdir()
    token.write_text("hf_test_never_printed\n")
    g = gateway(env={"HF_TOKEN_FILE": str(token)}, hubsrv=hubsrv)
    try:
        snap = tmp_path / "drive" / REL
        unstamped(g, snap)
        assert drop(g)[0] == 201
        job = g.wait()
        assert job["state"] == "done", job
        assert (snap / ".verified").is_file()
        assert hubsrv.gets == [] and hubsrv.auth == ["Bearer hf_test_never_printed"], hubsrv.auth
        calls = json.dumps(g.ssh_calls())
        assert "hf_test_never_printed" not in calls and str(token) not in calls and hubsrv.url not in calls
        assert "hf_test_never_printed" not in json.dumps(g.job())
    finally:
        hubsrv.close()


def test_an_unstamped_copy_that_does_not_verify_fails_naming_the_folder_and_downloads_nothing(gateway, tmp_path):
    g = gateway()
    snap = tmp_path / "drive" / REL
    unstamped(g, snap, corrupt="config.json")
    assert drop(g)[0] == 201
    job = g.wait()
    assert job["state"] == "failed", job
    assert str(snap) in job["error"] and "config.json" in job["error"], job["error"]
    assert not (snap / ".verified").exists() and g.hubsrv.gets == []
    assert not (tmp_path / "download" / REL).exists()
    assert g.run.switches["flash-next"].load().mode != "cluster"


def test_the_board_plans_a_verify_for_an_unstamped_copy_once_the_head_was_asked(gateway, tmp_path):
    g = gateway()
    unstamped(g, tmp_path / "drive" / REL)
    assert g.api.look(NATIVE, "pair", None) == ""
    _, board = g.call("GET", "/lb/board")
    native = next(r for r in board["recipes"] if r["id"] == NATIVE)
    (place,) = native["placements"]
    steps = [(s["phase"], s["box"], s["bytes"]) for s in place["provision"]]
    assert steps == [("verify", "node-1", None)], place["provision"]
    assert str(tmp_path / "drive" / REL) in place["provision"][0]["why"]


def test_the_survey_records_each_sourced_checkpoint_of_a_boxs_store_and_the_board_plans_verify(gateway, tmp_path):
    from vllm_lb import inventory as inv
    g = gateway()
    unstamped(g, tmp_path / "drive" / REL)
    inv.survey_models(g.api.provisioner.remote, inv.inventory_of(g.run.cfg), g.run.cfg.fleet, "node-1")
    held = inv.inventory_of(g.run.cfg).presence("node-1", inv.model_item(WEIGHTS))
    assert held.state == inv.UNSTAMPED and held.path == str(tmp_path / "drive" / REL), held
    others = [s for m, s in library_sources().items() if m != NATIVE and s.weights is not None]
    assert inv.inventory_of(g.run.cfg).presence("node-1", inv.model_item(others[0].weights)).state == inv.ABSENT
    _, board = g.call("GET", "/lb/board")
    native = next(r for r in board["recipes"] if r["id"] == NATIVE)
    (place,) = native["placements"]
    assert [s["phase"] for s in place["provision"]] == ["verify"], place["provision"]


def test_a_verify_on_a_head_held_by_an_engine_is_refused_in_the_build_and_fetch_words(gateway, tmp_path):
    """A verify reads the whole checkpoint through the page cache on the head — on a unified-memory box running an
    engine that is the memory pressure that crashed it during builds — so it follows the holders rule (R7): refused
    before the drop, box_busy, in the build/fetch words."""
    from vllm_lb.state import VLLM
    g = gateway()
    unstamped(g, tmp_path / "drive" / REL)
    b = next(b for b in g.hub.backends() if b.kind == VLLM and b.box == "node-1")
    b.live = True
    status, body = drop(g)
    assert status == 409, body
    assert body["error"]["kind"] == "box_busy" and body["error"]["message"].startswith(
        "node-1 is busy with node-1-classic and is needed to prepare this recipe: "), body
    assert "flash-next" not in g.fleet()["servers"] and not (tmp_path / "drive" / REL / ".verified").exists()


def test_a_head_taken_by_another_engine_after_the_drop_refuses_the_verify(gateway, monkeypatch, tmp_path):
    from vllm_lb import provision
    g = gateway()
    unstamped(g, tmp_path / "drive" / REL)
    monkeypatch.setattr(provision.Provisioner, "prepare_problem", lambda self, box, name: (
        f"{box} is busy with node-1-classic and is needed to prepare this recipe: its memory is not stated"))
    assert drop(g)[0] == 201
    job = g.wait()
    assert job["state"] == "failed", job
    assert job["error"].startswith("node-1 is busy with node-1-classic and is needed to prepare this recipe: "), job
    assert not (tmp_path / "drive" / REL / ".verified").exists(), "nothing read, nothing stamped"


def test_the_demo_ssh_runs_the_verify_command_as_a_store_question():
    """The demo's ssh (tests/demo/ssh-stand-in) runs store questions in its own container: the verify's command form
    (provision.BOX_WITH_INPUT) is one of them, so a demo verify in place runs instead of reaching for a host."""
    import ast
    from vllm_lb.provision import FETCH_SCRIPT, box_with_input
    BOX_WITH_INPUT = box_with_input(FETCH_SCRIPT)
    text = (Path(__file__).parent / "demo" / "ssh-stand-in").read_text()
    node = next(n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == "STORE_COMMANDS")
    assert BOX_WITH_INPUT.startswith(tuple(ast.literal_eval(node.value))), BOX_WITH_INPUT
    from vllm_lb.provision import watched
    assert watched(BOX_WITH_INPUT).startswith(tuple(ast.literal_eval(node.value))), \
        "the verify runs watched (box_argv): the demo takes that form as a store question too"
    from vllm_lb.inventory import _fresh
    assert _fresh("/x/y").startswith(tuple(ast.literal_eval(node.value))), "the presence probes and stamps too"


# ── a ONE-BOX node of a HAND-STAGED model: the folder it mounts is fetched INTO when it is missing (live run,
#    2026-12-04: the board said nothing was needed, and the node found no weights) ────────────────────────────────

def test_a_staged_one_box_models_missing_weights_are_fetched_into_the_folder_it_mounts_then_started(gateway, tmp_path):
    from tests.test_local_recipe import LIMITS, TF27, mia27b_tag
    w = library_sources()[TF27].weights
    text = fleet_text(tmp_path, staged_without=()).replace("    api_address: 192.0.2.10\n",
                                                          "    api_address: 192.0.2.10\n" + LIMITS, 1)
    (tmp_path / "drive" / "Qwen3.8-27B-DFlash2").mkdir(parents=True)        # the drafter is staged; the weights not
    hubsrv = FakeHub(w.repo, w.revision)
    g = gateway(text, hubsrv=hubsrv, images=(mia27b_tag(),))

    class BoxSetupPassed:                    # box setup has passed on node-1 (the start's own gate)
        def problem(self, box, ssh):
            return ""

        def view(self):
            return {"boxes": {}}
    g.proxy.box_setup = BoxSetupPassed()
    status, body = g.call("POST", "/lb/servers", {"recipe": TF27, "load_balancer": "chat", "placements": [
        {"group": "pair", "box": "node-1", "target": "1x-gb10", "share": True}]})
    assert status == 201, json.dumps(body)
    (made,) = body["servers"]
    job = g.wait(made["server"])
    assert job["state"] == "done", job.get("error")
    staged = tmp_path / "drive" / "Qwen3.8-27B-NVFP4"
    assert (staged / ".verified").is_file(), "fetched into the folder the fleet names, and stamped"
    for path, data in hubsrv.files.items():
        assert (staged / path).read_bytes() == data
    assert not (tmp_path / "drive" / "Qwen3.8-27B-DFlash2" / ".verified").exists(), "a staged folder there is left as is"
    assert not (tmp_path / "drive" / w.hub_path).exists(), "never the store's standard layout for a staged model"


def test_dial_is_the_one_ssh_command_line_without_its_command():
    """fetch-checkpoint `push` is handed `Remote.dial` and adds the box's command itself: the very words `argv` uses."""
    r = Remote(key_path="/k", known_hosts="/kh", ssh_bin="ssh", control_dir="/c")
    assert r.dial("user@box") + ["true"] == r.argv("user@box", "true")
    assert r.dial("user@box")[-2:] == ["--", "user@box"]


#: A stand-in for an NFS client's LOOKUP CACHE, in the box's shell: every path under one of $STALE_NEG (a name the
#: client looked up before it existed — a cached negative dentry) reads as absent to `test` and `ls`, UNTIL that name's
#: parent directory has been OPENED in this shell (`ls` of it). That is the kernel's rule being modelled: an open(2) of
#: a directory is close-to-open revalidated (a GETATTR, fs/nfs/dir.c nfs_lookup_verify_inode: S_IFDIR + LOOKUP_OPEN →
#: out_force), its fresh change attribute no longer matches the negative child's verifier, and the next lookup of the
#: child goes to the server.
NFS_PRELUDE = r'''
FRESH=" "
stale() { local s; for s in $STALE_NEG; do case "$1/" in "$s"/*) case "$FRESH" in *" $(dirname "$s") "*) ;; *) return 0;; esac;; esac; done; return 1; }
ls() { local d="${@: -1}"; stale "$d" && return 2; FRESH="$FRESH$d "; command ls "$@"; }
test() { case "$1" in -e|-f|-d) stale "$2" && return 1;; esac; builtin test "$@"; }
'''


def _nfs_remote(tmp_path, stale: Path) -> Remote:
    d = tmp_path / "nfs-ssh"
    d.mkdir()
    (d / "ssh").write_text("#!/usr/bin/env python3\nimport os, subprocess, sys\n"
                           f"prelude = {NFS_PRELUDE!r}\n"
                           "sys.exit(subprocess.run(['bash', '-c', prelude + sys.argv[-1]],"
                           f" env={{**os.environ, 'STALE_NEG': {str(stale)!r}}}).returncode)\n")
    (d / "ssh").chmod(0o755)
    return Remote(key_path="k", known_hosts="kh", ssh_bin=str(d / "ssh"), control_dir=str(tmp_path))


def test_a_stamp_behind_a_cached_negative_lookup_is_still_seen(tmp_path):
    """2026-12-05: a member box looked for a `.verified` the head wrote seconds before, through an NFS view of the
    head's drive, and read it as absent (a Retry minutes later passed). The store questions open every ancestor
    directory of what they ask about, top down, before the lookup — each open forces its revalidation — so a name the
    client cached as absent is looked up again. The fake models that cache; the plain `test -f` is shown to miss."""
    snap = tmp_path / "drive" / REL
    stamp(snap)
    stale = tmp_path / "drive" / REL.split("/")[0] / REL.split("/")[1]      # hub/models--org--name: looked up when absent
    remote = _nfs_remote(tmp_path, stale)
    plain = subprocess_out(remote, f"if test -f {snap}/.verified; then echo 1; else echo 0; fi")
    assert plain == "0", "the model bites: a plain lookup misses the fresh stamp"
    said = remote.markers("node-2", "u@node-2", [str(snap)])
    assert said[str(snap)] is not None, "markers sees it"
    assert remote.probe("node-2", "u@node-2", [str(snap)]) == {str(snap): True}, "probe sees it"


def test_a_home_relative_stamp_is_freshened_under_the_boxs_home(tmp_path):
    """`~/…` is the box's home: the ancestors opened are "$HOME"/…, quoted for the box's shell like the path itself."""
    from vllm_lb.inventory import _fresh
    words = _fresh("~/models/hub/x")
    assert words == ('ls -a -- "$HOME" >/dev/null 2>&1; ls -a -- "$HOME"/models >/dev/null 2>&1; '
                     'ls -a -- "$HOME"/models/hub >/dev/null 2>&1; ls -a -- "$HOME"/models/hub/x >/dev/null 2>&1; ')
    assert _fresh("/a b/c").startswith("ls -a -- / >/dev/null 2>&1; ls -a -- '/a b' >/dev/null 2>&1; ")


def subprocess_out(remote: Remote, command: str) -> str:
    import subprocess
    return subprocess.run(remote.argv("u@node-2", command), capture_output=True, text=True).stdout.strip()


def test_the_bootstrap_is_read_from_the_script_without_running_it_and_a_broken_one_fails_the_job(tmp_path):
    """provision reads fetch-checkpoint's BOX_WITH_INPUT from its SOURCE (an ast literal), when a job needs it: the
    script is never run inside the gateway, and a broken one fails the job that needs it naming why — never the
    gateway's import."""
    from vllm_lb import provision
    ran = tmp_path / "ran"
    ok = tmp_path / "ok-script"
    ok.write_text(f"open({str(ran)!r}, 'w').write('x')\nBOX_WITH_INPUT = 'python3 -I -c pass'\n")
    assert provision.box_with_input(ok) == "python3 -I -c pass"
    assert not ran.exists(), "nothing of the script ran"
    for text, said in (("def broken(:\n", "SyntaxError"), ("X = 1\n", "no BOX_WITH_INPUT"),
                       ("BOX_WITH_INPUT = 'a' + B\n", "not a literal")):
        bad = tmp_path / "bad-script"
        bad.write_text(text)
        with pytest.raises(provision.StepFailed, match=said):
            provision.box_with_input(bad)
    with pytest.raises(provision.StepFailed, match="cannot be read"):
        provision.box_with_input(tmp_path / "missing")


def test_a_stream_whose_command_floods_stderr_still_ends(tmp_path):
    """`stream` reads stderr beside stdout: a command writing more than a pipe holds to stderr before it closes stdout
    must not wedge the job (review 2026-12-05)."""
    import sys
    import threading
    _p, job = _job(tmp_path)
    code = "import sys; sys.stderr.write('e' * 400000); sys.stderr.flush(); print('{\"ok\": true}')"
    out = []
    t = threading.Thread(target=lambda: out.append(job.stream([sys.executable, "-c", code], stdin=None, env=None,
                                                              phase=lambda d, t: None)), daemon=True)
    t.start()
    t.join(20)
    assert not t.is_alive(), "stream wedged on a full stderr pipe"
    assert out == [{"ok": True}]
