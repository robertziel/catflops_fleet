"""HOW EACH ENGINE'S CACHED KV IS DROPPED — one class per engine, data only: the calls its server takes and in which
order, or why it takes none. kv_retention.py runs them; fleet.py asks whether an engine can be cleared at all. What each
engine's calls do, and where that was read, is kv_retention.py's docstring.

TWO KINDS OF CLEAR (kv_scope.py): ALL, the engine's flush (`steps`), and a PARTIAL scope — a share or minutes unused —
which is the engine dropping by LAST USE (`evict`). Whether a server can do the second is its BUILD's (the image
matrix's `kv_evict`: a patch serves the route), so `scope_refused` takes the build; an engine that cannot drop at all
refuses every scope in the one sentence it refuses all with."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from vllm_lb.images import ImageMissing, build_of, images
from vllm_lb.kv_scope import KvScope

#: The flush answers at once; a tier's files are deleted one by one, over NFS for a rank that writes to its peer's disk.
FLUSH_TIMEOUT_S = 30.0
DISK_TIMEOUT_S = 300.0
#: A last-use evict walks the tree once and unlinks the tier's old files: the tier's bound.
EVICT_TIMEOUT_S = DISK_TIMEOUT_S


@dataclass(frozen=True)
class Step:
    """One call a clear makes, what it drops, and how its refusal reads."""

    drops: str
    path: str
    timeout_s: float
    refused: tuple[int, str, str]
    #: The engine runs it whatever it is serving and it must not be: the gateway looks first, just before it. False
    #: where the engine refuses itself (the flush) or where serving is no obstacle (a last-use evict).
    gateway_looks: bool = False
    #: Its JSON body (a last-use evict's scope); None = an empty POST.
    body: Mapping | None = None


class KvCache:
    """How ONE engine's cached KV is dropped. `refused`: why it cannot be ("" = it can)."""

    refused: str = "this server keeps no KV cache the gateway can drop"

    def steps(self, disk: bool) -> tuple[Step, ...]:
        raise NotImplementedError

    def scope_refused(self, scope: KvScope, build: str | None) -> str:
        """Why `scope` cannot be dropped on a server of build `build` ("" = it can). An engine with no clear refuses
        every scope as it refuses all; one with a flush and no last-use route refuses only the partial ones."""
        if self.refused or scope.whole:
            return self.refused
        return self.partial_refused(build)

    def partial_refused(self, build: str | None) -> str:
        return "this engine drops its cache only whole, never by last use"

    def evict(self, scope: KvScope) -> Step:
        """The one call that drops `scope` by last use (asked only where `scope_refused` is "")."""
        raise NotImplementedError


class SglangKv(KvCache):
    refused = ""
    memory = Step("memory", "/flush_cache", FLUSH_TIMEOUT_S,
                  (409, "kv_busy", "SGLang drops its cache only while it is idle: requests run or wait on it"))
    tier = Step("disk", "/hicache/storage-backend/clear", DISK_TIMEOUT_S,
                (502, "kv_disk_kept", "the cache in memory is dropped, the disk tier is not"), gateway_looks=True)

    def steps(self, disk):
        return (self.memory, self.tier) if disk else (self.memory,)

    def partial_refused(self, build):
        """Only a build carrying deploy/images/sglang's kv-evict-lru patch serves POST /cache/evict."""
        having = ", ".join(b.name for b in images()["sglang"].builds.values() if b.kv_evict)
        if build is None:
            return (f"this server's image names no build of SGLang's image matrix, so whether it drops by last use is "
                    f"not known: builds {having} do (kv-evict-lru)")
        try:
            if build_of("sglang", build).kv_evict:
                return ""
        except ImageMissing as exc:
            return str(exc)
        return f"SGLang build {build} drops its cache only whole, never by last use: builds {having} do (kv-evict-lru)"

    def evict(self, scope):
        # Serving is no obstacle: the walk never takes a node a request holds (SGLang's own LRU; the patch's test).
        return Step(scope.label, "/cache/evict", EVICT_TIMEOUT_S,
                    (502, "kv_evict_failed", f"SGLang did not drop {scope.label}"), body=scope.engine_body())


class VllmKv(KvCache):
    refused = "vLLM drops its cache only through a development route, which its launches do not serve"


class TensorfoldKv(KvCache):
    refused = "TensorFold drops its cache only for a loopback caller or an admin key, and this gateway is neither"


class SpeechKv(KvCache):
    """A transcription server: it keeps no prefix cache to drop."""
    refused = "a transcription server keeps no KV cache to drop"


class DecisionKv(KvCache):
    """A decision server (llama.cpp's `/v1/systemone`): a non-causal model reads each prompt whole and keeps no prefix
    cache between requests, so there is none to drop."""
    refused = "a decision server keeps no KV cache to drop"


class UnknownEngine(KvCache):
    def __init__(self, refused: str = "no engine is known for this server") -> None:
        self.refused = refused


#: engine word (every engine the library names) -> how its KV is dropped. An engine not here is refused, never assumed.
ENGINES: Mapping[str, KvCache] = MappingProxyType({"sglang": SglangKv(), "vllm": VllmKv(), "tensorfold": TensorfoldKv(),
                                                   "faster-whisper": SpeechKv(), "nemo": SpeechKv(),
                                                   "llamacpp": DecisionKv()})
UNKNOWN = UnknownEngine()


def kv_cache(engine: str | None) -> KvCache:
    """How `engine`'s cached KV is dropped; no engine is an unknown one, an engine not listed is a ValueError."""
    if engine is None:
        return UNKNOWN
    found = ENGINES.get(engine)
    if found is None:
        raise ValueError(f"no KV clear is known for engine {engine!r}: {', '.join(sorted(ENGINES))}")
    return found
