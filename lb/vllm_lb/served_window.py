"""THE CONTEXT WINDOW A SERVER SERVES — read where its ENGINE states it, never guessed (`served_window`).

`/v1/models`' `max_model_len` is the figure every client sizes itself by: fullclaudevllm REFUSES to start Claude Code
unless `data[0].max_model_len` is a number, and the chat budgets an unnamed turn to it (models_view.py). The probe
reads it off the server's own `/v1/models` (probe.py) — which is where vLLM and SGLang state it. TensorFold does not:
its native server lists ids only, so while the pair ran `qwen3.8-flash-next-tensorfold-nvfp4` (2026-11) the gateway
published `"max_model_len": null` and every client session was blocked.

WHERE A SERVER STATES ITS WINDOW is a capability, so it is DATA: `window_in_models`, stated per BUILD
(library/images/<engine>.yml `builds.<build>`, capabilities.py, since 2026-12-03) — or on the engine for a node engine
with no build (library/engines/<engine>.yml) — true for a server whose listing carries it, false for one whose listing
does not, null where it is not established. The build is the one the running launch named (`cluster.launch_build`, the
launch profile's build); with none recorded, every build of the engine must state the same, else it cannot be told. For an engine that does NOT list it, the window it serves is the
one it was LAUNCHED with — a configured fact, not an estimate: the pair's launch record (`cluster.launch_window`,
the `<max_model_len>` this LB passed to `tp-rank up`, which `tensorfold_cmd` hands TensorFold as `--context`), or a
one-box node's: the launch its host's applier APPLIED (topology.observed_view, the intent's `max_model_len` that node_env
renders as EDGE_NODE_MAX_MODEL_LEN, the engine's `--context`), its build the one that serves its model
(topology.node_build). Live 2026-12-04: two one-box TensorFold 27B nodes started from the board listed null.

Which engine answered is the server's OWN word — the vocabulary of its /metrics exposition (engine_metrics.engine_of)
— never the profile the LB meant to launch.

NO FALLBACK (CLAUDE.md): an engine that states its window and this time stated none, an engine whose habit is not
established, an unknown engine, or no recorded launch all give `None` — with `why` saying which, published beside the
null in /v1/models (`max_model_len_why`) and logged by the hub. Never 131072, never 262144, never the catalog's limit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from vllm_lb import images as images_mod
from vllm_lb.engine_library import Engine, engines
from vllm_lb.hardware import Fact

#: Where a known window came from: the server's own /v1/models, or the launch it was started with.
ENGINE, LAUNCH = "engine", "launch"


@dataclass(frozen=True)
class Window:
    """A served window: `value` (None = not determinable), `source` (ENGINE | LAUNCH | None) and, when `value` is
    None, `why` — never empty then."""

    value: int | None
    source: str | None
    why: str = ""


def _count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _window_fact(e: Engine, build: str | None, matrices) -> tuple[Fact | None, str, str]:
    """(the `window_in_models` fact, who states it, why not) for engine `e` launched as `build` (None: not recorded)."""
    if e.capabilities is not None:
        return e.capabilities.window_in_models, e.name, ""
    m = matrices.get(e.key)
    if m is None:
        return None, e.name, f"{e.name} states what it serves per build, and it has no image matrix"
    if build is not None:
        b = m.builds.get(build)
        if b is None:
            return None, e.name, (f"its launch names build {build!r}, which {e.name} does not have "
                                  f"(library/images/{e.key}.yml builds: {', '.join(m.builds)})")
        return b.capabilities.window_in_models, f"{e.name} build {build}", ""
    said = {n: b.capabilities.window_in_models for n, b in m.builds.items()}
    if len({f.value for f in said.values()}) == 1:
        return next(iter(said.values())), f"{e.name} (every build)", ""
    return None, e.name, (f"{e.name}'s builds state it differently ("
                          + ", ".join(f"{n}: {f.value}" for n, f in said.items())
                          + ") and no launch names the build it runs (cluster.launch_build is null)")


def served_window(*, stated, engine_key: str | None, launch_window, build: str | None = None,
                  library: Mapping[str, Engine] | None = None, matrices=None) -> Window:
    """The window a live server serves: `stated` (its /v1/models' max_model_len) when it states one; else, for a
    server whose listing never states it (`window_in_models: false` on the launched `build`, or on every build of its
    engine when no build is recorded), `launch_window` (the window its running launch was started with); else None
    and why."""
    if _count(stated):
        return Window(int(stated), ENGINE)
    none = "its /v1/models states no max_model_len"
    if engine_key is None:
        return Window(None, None, f"{none}, and its /metrics names no engine — so whether the window it was launched "
                                  f"with is the one it serves cannot be told")
    lib = engines() if library is None else library
    e = lib.get(engine_key)
    if e is None:
        return Window(None, None, f"{none}, and its /metrics speaks {engine_key!r}, which the engine library "
                                  f"(library/engines/<engine>.yml) does not know")
    fact, who, why = _window_fact(e, build, images_mod.images() if matrices is None else matrices)
    if fact is None and launch_window is None:
        return Window(None, None, f"{none}, and no launch of it is recorded (cluster.launch_window and launch_build "
                                  f"are null: this LB did not start it, its host applied no launch of it, or no pair "
                                  f"of one generation runs) — {why}")
    if fact is None:
        return Window(None, None, f"{none}, and whether its listing states a window cannot be told: {why}")
    if fact.value is None:
        return Window(None, None, f"{none}, and whether {who}'s listing states a window is not established "
                                  f"({fact.source})")
    if fact.value is True:
        return Window(None, None, f"{none}, though {who}'s listing states one ({fact.source}) — nothing is put "
                                  f"in its place")
    if launch_window is None:
        return Window(None, None, f"{none} — {who}'s listing never does ({fact.source}) — and no launch of it is "
                                  f"recorded (cluster.launch_window is null: this LB did not start it, its host applied "
                                  f"no launch of it, or no pair of one generation runs)")
    if not _count(launch_window):
        return Window(None, None, f"{none}, and its recorded launch window {launch_window!r} is not a token count")
    return Window(int(launch_window), LAUNCH)
