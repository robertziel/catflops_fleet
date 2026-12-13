"""The Sampler: the box's readers composed into one Sample, and the envelope that goes on the wire.

POLICY LIVES HERE, not in the readers: a reader that raises costs only ITS figures, each absent with the reason
(`Sample.why`, keyed by figures.KEYS — what the gateway shows in place of its generic n/a); a figure a source does not
state is absent with why that source is silent. The sender never dies for a sensor.
The one exception is a REVOKED GRANT (readers/base.py GrantRevoked): it propagates, the sender exits, Docker restarts it.

A reader's FIRST failure is one WARNING (its source and reason), its recovery one INFO; nothing per sample — a reader
failing a hundred samples in a row is one line. The state is the Sampler's (`_failing`), over every reader `_read` runs.

`net=None` is the BRIDGED sender (lb/hw_sender/bridged.yml): its /proc/net/dev is a container's veth, not the box —
so there are no counters, with that reason, never the container's figures under the box's name.

BOX HEALTH: the RDMA ports, the kernel's counts, the disks and the models roots are read the same way — a
reader that raises costs only its block, absent with the reason (`rdma.why`, `kernel.why`, `disks_why`,
`models_why`). `models=None` is a box whose sender names no models root (HW_SENDER_MODELS_DIRS=none).
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from fleet_telemetry.signing import sign
from fleet_telemetry import figures as F
from fleet_telemetry.model import Sample
from fleet_telemetry.readers.base import GrantRevoked, Reader

log = logging.getLogger("fleet_telemetry")

GPU_KEYS = ("gpu_temp_c", "gpu_power_w", F.GPU_POWER_INST_W, "gpu_mhz", "throttle")
MODELS_NONE = "HW_SENDER_MODELS_DIRS=none: this box's sender names no models root"
BRIDGED = "the sender runs bridged (bridged.yml): its network namespace is a container's, not the box's"


class Sampler:
    def __init__(self, *, gpu: Reader, cpu: Reader, memory: Reader, sensors: Reader, zones: Reader, fans: Reader,
                 net: Reader | None, containers: Reader, rdma: Reader, kernel: Reader, disks: Reader,
                 models: Reader | None) -> None:
        self.gpu, self.cpu, self.memory, self.sensors = gpu, cpu, memory, sensors
        self.zones, self.fans, self.net, self.containers = zones, fans, net, containers
        self.rdma, self.kernel, self.disks, self.models = rdma, kernel, disks, models
        #: source → the reason it is failing now, so a failure and its recovery are each logged once.
        self._failing: dict[str, str] = {}

    def _read(self, reader: Reader, why: dict[str, str], keys: tuple[str, ...]):
        """(value, None) or (None, reason) — the reason also lands in `why` under every key the reader feeds."""
        try:
            value = reader.read()
        except GrantRevoked:
            raise
        except Exception as exc:  # noqa: BLE001 — any failure is this sample's reason, not the sender's death
            reason = f"{reader.source} failed: {exc}"
            if reader.source not in self._failing:
                log.warning("%s", reason)
            self._failing[reader.source] = reason
            for k in keys:
                why[k] = reason
            return None, reason
        if self._failing.pop(reader.source, None) is not None:
            log.info("%s recovered", reader.source)
        return value, None

    def sample(self) -> Sample:
        why: dict[str, str] = {}
        s = Sample(why=why)
        cpu, _ = self._read(self.cpu, why, ("cpu_pct",))
        if cpu is not None:
            s.cpu_percent, s.cpu_per_core = cpu
        s.memory, _ = self._read(self.memory, why, ())
        gpus, err = self._read(self.gpu, why, GPU_KEYS)
        s.gpus = gpus or []
        if err is None:
            self._gpu_why(s, why)
        zones, _ = self._read(self.zones, why, ("board_temp_c",))
        s.zones = zones or []
        if zones == []:
            why["board_temp_c"] = "the box exposes no /sys/class/thermal zone"
        sensors, err = self._read(self.sensors, why, ("cpu_temp_c", "cpu_mhz"))
        if sensors is not None:
            s.cpu_temp_c, s.cpu_mhz = sensors
            if s.cpu_temp_c is None:
                why["cpu_temp_c"] = ("no CPU sensor: no coretemp/k10temp/zenpower/x86_pkg_temp/cpu_thermal hwmon and "
                                     "no cpu thermal zone (a board zone is BOARD MAX, not the CPU's)")
            if s.cpu_mhz is None:
                why["cpu_mhz"] = "no cpufreq scaling_cur_freq on this box"
        s.fan_rpm_max, err = self._read(self.fans, why, ("fan_rpm",))
        if err is None and s.fan_rpm_max is None:
            why["fan_rpm"] = "no fan tachometer (hwmon fan*_input) on this box"
        if self.net is None:
            why["net_in_mbps"] = why["net_out_mbps"] = BRIDGED
        else:
            s.net, _ = self._read(self.net, why, ("net_in_mbps", "net_out_mbps"))
        s.containers, s.containers_why = self._read(self.containers, {}, ())
        if s.containers_why:
            s.containers_why = f"the containers could not be read: {s.containers_why}"
        self._health(s)
        return s

    def _health(self, s: Sample) -> None:
        s.rdma, s.rdma_why = self._read(self.rdma, {}, ())
        if s.rdma == []:
            s.rdma_why = "/sys/class/infiniband lists no port"
        s.kernel, s.kernel_why = self._read(self.kernel, {}, ())
        s.disks, s.disks_why = self._read(self.disks, {}, ())
        if s.disks is not None and all(d.why for d in s.disks):
            s.disks_why = "no configured path could be read: " + "; ".join(d.why for d in s.disks)
        if self.models is None:
            s.models_why = MODELS_NONE
        else:
            s.models, s.models_why = self._read(self.models, {}, ())

    @staticmethod
    def _gpu_why(s: Sample, why: dict[str, str]) -> None:
        if not s.gpus:
            for k in GPU_KEYS:
                why[k] = "the GPU reader lists no card"
            return
        for attr, key, what in (("temp_c", "gpu_temp_c", "temperature"), ("power_w", "gpu_power_w", "averaged draw"),
                                ("power_inst_w", F.GPU_POWER_INST_W, "instantaneous draw"),
                                ("sm_mhz", "gpu_mhz", "clock")):
            missing = [str(g.id) for g in s.gpus if getattr(g, attr) is None]
            if missing:
                why[key] = f"card {', '.join(missing)} reports no {what}"
        if all(g.throttle_hex is None for g in s.gpus):
            why["throttle"] = ("no card reports a throttle-reason mask (an NVIDIA/NVML reading; amdgpu exposes none)")


def envelope(sample: Sample, *, host: str, now: float, secret: str) -> str:
    """The datagram: when, from where, and the sample — SIGNED with the senders' shared secret (`secret`,
    HW_SENDER_SECRET; signing.py: the gateway drops a datagram whose HMAC does not verify). `host` is the name the
    gateway maps to a box."""
    return json.dumps(sign({F.SAMPLED_AT: datetime.fromtimestamp(now, timezone.utc).isoformat(), F.HOST: host,
                            **sample.wire()}, secret), separators=(",", ":"))
