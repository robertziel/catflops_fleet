"""fleet_telemetry as the sender runs it (`python -m fleet_telemetry`): its configuration, its preflight, the loop.

  * the configuration is the environment the compose files set (HW_SENDER_GPU from a gpu-*.yml, HW_SENDER_NETWORK,
    HW_SENDER_PORT from the server's .env) — an unset or unknown value refuses to start, naming it (sysexits 78);
  * the preflight: the GPU kind the server NAMED answers with at least one card, or nothing is sent (69) — an empty
    GPU row would look exactly like a box without a GPU;
  * the loop broadcasts one envelope per interval to the port it was given, and the gateway's intake takes it.
"""
from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import fleet_telemetry.__main__ as main_mod
from fleet_telemetry.readers.base import GrantRevoked
from fleet_telemetry.__main__ import EX_CONFIG, EX_UNAVAILABLE, Refused, Settings, preflight, run
from fleet_telemetry.broadcast import LanBroadcaster, discover_targets
from tests.test_telemetry_sample import SECRET, Fixed, apu_sampler, collector

LB = Path(__file__).resolve().parents[1]
LIVE_PORT = 48291


# ── settings ──────────────────────────────────────────────────────────────────

GOOD = {"HW_SENDER_GPU": "amd", "HW_SENDER_NETWORK": "host", "HW_SENDER_PORT": "47999",
        "HW_SENDER_DISKS": "/:/mnt/models", "HW_SENDER_MODELS_DIRS": "/mnt/models", "HW_SENDER_SECRET": "s" * 40}


def test_settings_from_the_environment():
    s = Settings.from_env(GOOD)
    assert (s.gpu_kind, s.network, s.port) == ("amd", "host", 47999)
    assert (s.disks, s.models_dirs) == (("/", "/mnt/models"), ("/mnt/models",))


def test_models_dirs_none_is_a_box_with_no_models_root():
    assert Settings.from_env({**GOOD, "HW_SENDER_MODELS_DIRS": "none"}).models_dirs is None


@pytest.mark.parametrize("over,named", [
    ({"HW_SENDER_GPU": None}, "gpu-nvidia.yml"), ({"HW_SENDER_GPU": "intel"}, "intel"),
    ({"HW_SENDER_NETWORK": None}, "HW_SENDER_NETWORK"), ({"HW_SENDER_NETWORK": "macvlan"}, "macvlan"),
    ({"HW_SENDER_PORT": None}, "HW_SENDER_PORT"), ({"HW_SENDER_PORT": "0"}, "HW_SENDER_PORT"),
    ({"HW_SENDER_PORT": "udp"}, "HW_SENDER_PORT"),
    ({"HW_SENDER_DISKS": None}, "HW_SENDER_DISKS"), ({"HW_SENDER_DISKS": "models"}, "HW_SENDER_DISKS"),
    ({"HW_SENDER_DISKS": "/::/x"}, "HW_SENDER_DISKS"),
    ({"HW_SENDER_MODELS_DIRS": None}, "HW_SENDER_MODELS_DIRS"), ({"HW_SENDER_MODELS_DIRS": "~/m"}, "MODELS_DIRS"),
])
def test_a_setting_unset_or_unknown_is_refused_by_name(over, named):
    env = {k: v for k, v in {**GOOD, **over}.items() if v is not None}
    with pytest.raises(Refused) as exc:
        Settings.from_env(env)
    assert exc.value.code == EX_CONFIG and named in str(exc.value)


def test_a_retired_engine_name_is_refused_naming_its_replacement():
    with pytest.raises(Refused, match="HW_SENDER_PORT"):
        Settings.from_env({**GOOD, "QUEUE_WORKFLOWS_HW_BROADCAST_PORT": "48291"})


# ── preflight ─────────────────────────────────────────────────────────────────

def test_preflight_passes_a_gpu_that_answers(tmp_path):
    assert "1 GPU" in preflight(apu_sampler(tmp_path), "amd")


@pytest.mark.parametrize("answer,said", [([], "no GPU"), (RuntimeError("couldn't communicate with the driver"),
                                                           "couldn't communicate")])
def test_preflight_refuses_a_named_gpu_that_does_not_answer(tmp_path, answer, said):
    with pytest.raises(Refused) as exc:
        preflight(apu_sampler(tmp_path, gpu=Fixed("nvidia-smi", answer)), "nvidia")
    assert exc.value.code == EX_UNAVAILABLE and said in str(exc.value) and "gpu-nvidia.yml" in str(exc.value)


def test_the_module_refuses_to_start_without_its_mounts():
    """Run as the image runs it, in this container: no cgroup tree at the image's mount point → 78, named."""
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONPATH": str(LB), "PYTHONDONTWRITEBYTECODE": "1",
           **GOOD, "HW_SENDER_GPU": "nvidia"}
    run_ = subprocess.run([sys.executable, "-m", "fleet_telemetry", "--once"], env=env, capture_output=True,
                          text=True, timeout=60)
    assert run_.returncode == EX_CONFIG, run_.stderr
    assert "REFUSED" in run_.stderr and "cgroup" in run_.stderr


# ── the loop over UDP ─────────────────────────────────────────────────────────

def test_the_loop_broadcasts_samples_the_gateway_takes(tmp_path):
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("", 0))
    port = rx.getsockname()[1]
    assert port != LIVE_PORT
    rx.settimeout(10)
    caster = LanBroadcaster(port=port, targets=("127.0.0.1",))
    t = threading.Thread(target=run, args=(apu_sampler(tmp_path), caster), kwargs=dict(interval_s=0.01, samples=2,
                                                                                         host="box-c-host",
                                                                                         secret=SECRET))
    t.start()
    try:
        payloads = [rx.recvfrom(65535)[0], rx.recvfrom(65535)[0]]
    finally:
        t.join(10)
        rx.close()
    c = collector("box-c-host", ("radeon8060s",), "linux/amd64")
    for p in payloads:
        assert c.receive(p) == "box", "signed with the shared secret: received over the authenticated intake"
    assert c.received == 2 and c.dropped == c.ignored == c.rejected == 0
    assert json.loads(payloads[0])["deep"]["gpu"][0]["temp_c"] == 48.0


def test_targets_are_the_default_routes_broadcast_and_the_limited_one():
    targets = discover_targets()
    assert targets[-1] == "255.255.255.255" and len(set(targets)) == len(targets)


# ── a revoked GPU grant ends the sender; any other GPU failure does not ───────

def test_a_revoked_grant_ends_the_loop(tmp_path):
    caster = LanBroadcaster(port=48292, targets=("127.0.0.1",))
    with pytest.raises(GrantRevoked):
        run(apu_sampler(tmp_path, gpu=Fixed("nvidia-smi", GrantRevoked("EPERM"))), caster, interval_s=0.01,
            samples=3, host="h", secret=SECRET)


def test_a_gpu_broken_for_another_reason_keeps_the_box_broadcasting(tmp_path):
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("", 0))
    rx.settimeout(10)
    caster = LanBroadcaster(port=rx.getsockname()[1], targets=("127.0.0.1",))
    try:
        run(apu_sampler(tmp_path, gpu=Fixed("nvidia-smi", RuntimeError("NVML: Unknown Error"))), caster,
            interval_s=0.01, samples=4, host="h", secret=SECRET)
        wires = [json.loads(rx.recvfrom(65535)[0]) for _ in range(4)]
    finally:
        rx.close()
    for w in wires:
        assert w["ram_percent"] is not None and w["gpus"] == [] and "NVML: Unknown Error" in w["deep"]["why"]["gpu_temp_c"]


def test_main_returns_unavailable_naming_the_revoked_grant(tmp_path, monkeypatch, caplog):
    sampler = apu_sampler(tmp_path)
    flaky = iter([[object()]])                     # the preflight read passes; the loop's first sample is revoked

    class Gpu:
        source = "nvidia-smi"

        def read(self):
            try:
                return next(flaky)
            except StopIteration:
                raise GrantRevoked("open(/dev/nvidiactl) is EPERM") from None
    sampler.gpu = Gpu()
    monkeypatch.setattr(main_mod, "sampler_for", lambda settings: sampler)
    monkeypatch.setattr(main_mod, "LanBroadcaster", lambda port: LanBroadcaster(port=port, targets=("127.0.0.1",)))
    naps = []

    def nap(s):                                    # bounded: a swallowed GrantRevoked fails here, never loops forever
        naps.append(s)
        assert len(naps) < 20, "the loop went on after the grant was revoked"
    monkeypatch.setattr(main_mod.time, "sleep", nap)
    monkeypatch.setattr(os, "environ", {**GOOD, "HW_SENDER_GPU": "nvidia"})
    with caplog.at_level(logging.ERROR, logger="fleet_telemetry"):
        assert main_mod.main([]) == EX_UNAVAILABLE
    assert "grant revoked" in caplog.text and "/dev/nvidiactl" in caplog.text
