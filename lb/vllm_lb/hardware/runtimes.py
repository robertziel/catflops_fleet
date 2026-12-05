"""HOW BOX SETUP TELLS A GPU RUNTIME IS THERE — one class per way a container reaches a card (facts.GPU_RUNTIMES), so
code outside hardware/ never names a runtime (vllm_lb/box_setup.py asks `runtime_problem`).

box-setup (lb/cluster/box-setup `probe`) reports what docker and the box have: docker's runtimes (`docker info`
.Runtimes) and whether the device nodes a ROCm container is given exist. Each runtime judges that report:

  DockerRuntime   the card is reached through a docker runtime of that name (`--gpus`, the NVIDIA Container Toolkit
                  registers `nvidia`): present when docker lists it
  DeviceNodes     the card is reached by passing its device nodes (`--device /dev/kfd --device /dev/dri`, ROCm's
                  documented way, accelerators/amd-*.yml): present when both exist on the box

Box setup installs nothing; a missing runtime is refused with the words of its fix (`fix`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from vllm_lb.hardware.facts import GPU_RUNTIMES


@dataclass(frozen=True)
class DockerRuntime:
    name: str
    fix: str

    def problem(self, runtimes: Sequence[str], devices: Mapping[str, bool]) -> str:
        if self.name in runtimes:
            return ""
        return f"docker has no {self.name} runtime (it has {', '.join(runtimes) or 'none'}): {self.fix}"


@dataclass(frozen=True)
class DeviceNodes:
    name: str
    nodes: tuple[str, ...]
    fix: str

    def problem(self, runtimes: Sequence[str], devices: Mapping[str, bool]) -> str:
        missing = [n for n in self.nodes if not devices.get(n)]
        if not missing:
            return ""
        return f"/dev/{' and /dev/'.join(missing)} missing on the box: {self.fix}"


RUNTIMES = {
    "nvidia": DockerRuntime("nvidia", "install the NVIDIA Container Toolkit and run `nvidia-ctk runtime configure "
                                      "--runtime=docker` on the box"),
    "rocm": DeviceNodes("rocm", ("kfd", "dri"), "install the ROCm kernel driver (amdgpu) on the box"),
}
assert set(RUNTIMES) == set(GPU_RUNTIMES), "every GPU runtime the hardware library names has its check here"


def runtime_problem(name: str, runtimes: Sequence[str], devices: Mapping[str, bool]) -> str:
    """Why runtime `name` is not there by box-setup's report ("" when it is)."""
    return RUNTIMES[name].problem(runtimes, devices)
