"""WHAT KV A SERVER KEEPS, AND DROPPING IT — the one owner of KV retention (every other module asks this one).

What stays, until something drops it: an engine's prefix cache holds the KV no request holds any more, dropped least
recently used first and only when the pool needs the room — the ENGINE's own eviction, which is never rewritten here (a
second evictor would delete what the engine's index still names). Its size bounds are the launch's: the KV pool, and
`kv_offload_gib` for a disk tier. What this module adds is dropping some of it on purpose, in a SCOPE (kv_scope.py):

  all             the engine's flush (and its disk tier's clear) — POST /lb/clusters/<name>/kv/clear {"scope": "all"}
  {"share": f}    the least recently used share of the cached tokens        } by LAST USE, never by age of creation:
  {"idle_min": m} everything no request used for m minutes                  } the engine's own LRU walk, told where
                                                                              to stop (SGLang's /cache/evict)

and the fleet's `kv_idle_clear_hours`: garbage collection of what was not USED for that many hours, so a context used
every few minutes survives however long ago it was first cached (operator, 2026-12-02). Where the server's build drops
by last use, the clock asks it to every SWEEP_PERIOD_S, serving or not. Where it can drop only all, "unused for N
hours" holds of everything exactly when the whole server was unused that long — so then, and only then, the flush (the
same rule, the only exact way that engine has). The pool stays allocated: a clear frees cached prefixes and the tier's
files, not the box's RAM.

ONE CLASS PER ENGINE (kv_engines.py): the calls its server takes, or why it takes none. An engine that cannot is
refused in those words and the panel draws no button; it is never restarted in a clear's place.

  SGLang 708f51e   POST /cache/evict {"share"|"older_than_s"} (build fleet.5 on: deploy/images/sglang kv-evict-lru) —
                   the radix tree's own device and host LRU walks stopped at a last-use cutoff, and the file tier's LRU
                   index by its per-file last use; it runs while requests do (a node a request holds is never taken).
                   POST /flush_cache drops the radix tree (and the drafter's pool) on every rank, and does nothing
                   unless the engine is fully idle: 400 (entrypoints/http_server.py:983, managers/scheduler.py:4935).
                   POST /hicache/storage-backend/clear deletes the tier's files on every rank (scheduler.py:4664) —
                   and does NOT ask whether requests run, so it goes second, only after the flush was taken. Its 200
                   says the clear was run, not that every file went: the scheduler drops the backend's own answer.
                   It deletes EVERY file of its folder, so tp-rank gives it a folder without this project's mark in it.
  vLLM             its reset route is a development one, not served by these launches (VLLM_SERVER_DEV_MODE).
  TensorFold       POST /v1/prompt_cache/flush answers a loopback caller or an admin key only (server/cache_flush.zig);
                   this gateway is neither.
"""
from __future__ import annotations

import http.client
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping

from vllm_lb import events
from vllm_lb.catalog import CLUSTER_MODE
from vllm_lb.fleet import engine_block
from vllm_lb.kv_engines import KvCache, Step, UnknownEngine, kv_cache
from vllm_lb.kv_scope import ALL, MENU, KvScope
from vllm_lb.state import CLUSTER

log = logging.getLogger(__name__)

#: How often the idle clock is looked at.
IDLE_PERIOD_S = 60.0
#: How often the clock asks a build that drops by last use to sweep what went unused: each sweep walks the engine's
#: whole tree on its scheduler thread, so not every tick — an hours-long rule loses nothing to ten minutes.
SWEEP_PERIOD_S = 600.0
#: The most of an engine's refusal a message carries.
WORDS = 200


class KvRefused(Exception):
    """A clear that did not happen, or not all of it: the HTTP status, a type and the reason, in the caller's words."""

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(message)
        self.status, self.kind = status, kind


def post(url: str, timeout_s: float, body: Mapping | None = None) -> tuple[int, str]:
    """POST `body` as JSON, or nothing: (status, text) — an HTTP error is an answer; no answer raises OSError."""
    data = b"" if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={} if body is None else {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:      # noqa: S310 — a backend URL of the fleet's
            return r.status, r.read(4096).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(4096).decode("utf-8", "replace")
    except http.client.HTTPException as exc:
        raise OSError(f"its answer was not HTTP: {exc}") from exc


class KvRetention:
    """The cached KV of a fleet's servers: what may be dropped (`view`), and dropping it (`clear`, `idle_tick`)."""

    def __init__(self, cfg, hub, catalog, *, call: Callable[[str, float], tuple[int, str]] = post,
                 clock: Callable[[], float] = time.time) -> None:
        self.cfg, self.hub, self.catalog, self._call, self._clock = cfg, hub, catalog, call, clock
        self._started = clock()
        self._lock = threading.Lock()
        self._running: set[str] = set()
        #: cluster -> what its last clear was: {at, by, dropped, cached_tokens}.
        self._last: dict[str, dict] = {}
        #: cluster -> the use its idle clock already cleared after (None = none yet this run).
        self._cleared_for: dict[str, float] = {}
        #: cluster -> when its idle clock last swept by last use.
        self._swept_at: dict[str, float] = {}

    # ── what is there ──────────────────────────────────────────────────────

    def _declared(self, name: str):
        return self.cfg.fleet.clusters.get(name) if self.cfg.fleet is not None else None

    def _profile(self, view: Mapping[str, Any]):
        spec = self.catalog.get((view.get("effective") or {}).get("model_choice"))
        return spec.profile(CLUSTER_MODE) if spec is not None else None

    def engine(self, name: str, view: Mapping[str, Any]) -> str | None:
        """The engine word of the model cluster `name` serves: its pair's launched choice, else its node's."""
        profile = self._profile(view)
        if profile is not None:
            return profile.engine
        cluster = self._declared(name)
        if cluster is None:
            return None
        block = engine_block(cluster, (view.get("desired") or {}).get("model"))["engine"]
        return block["name"] if block else None

    def build(self, name: str, view: Mapping[str, Any]) -> str | None:
        """Which build of its engine cluster `name`'s server runs (the image matrix's): its pair's launched choice's.
        None for a node: its fleet file names an image, not a build of the matrix."""
        profile = self._profile(view)
        return profile.build if profile is not None else None

    def _cache(self, name: str, view: Mapping[str, Any]) -> KvCache:
        try:
            return kv_cache(self.engine(name, view))
        except ValueError as exc:            # an engine the library does not know: that server's refusal, not the page's
            return UnknownEngine(str(exc))

    def view(self, name: str, view: Mapping[str, Any]) -> dict:
        """/lb/status `clusters.<name>.kv_retention`: why it cannot be cleared ("" = it can), each scope of the panel's
        menu with why it cannot be dropped ("" = it can), its idle rule and its last clear."""
        cluster = self._declared(name)
        cache, build = self._cache(name, view), self.build(name, view)
        return {"refused": cache.refused, "last": self._last.get(name), "clearing": name in self._running,
                "idle_clear_hours": cluster.kv_idle_clear_hours if cluster is not None else None,
                "scopes": [{"key": s.key, "scope": s.view(), "label": s.label,
                            "refused": cache.scope_refused(s, build)} for s in MENU]}

    # ── dropping it ────────────────────────────────────────────────────────

    def clear(self, name: str, by: str, scope: KvScope = ALL) -> dict:
        """Drop what cluster `name`'s server caches in `scope` and no request holds. ALL: the engine is the judge of
        idle — it refuses the first step otherwise, and nothing was dropped. A partial scope: one last-use evict, which
        runs while the server serves. KvRefused says what did not happen."""
        snap = self.hub.snapshot()
        view = snap.cluster_views().get(name) or {}
        cache = self._cache(name, view)
        if cache.refused:
            raise KvRefused(409, "kv_not_clearable", f"cluster {name}: {cache.refused}")
        refused = cache.scope_refused(scope, self.build(name, view))
        if refused:
            raise KvRefused(409, "kv_scope_refused", f"cluster {name}: {scope.label}: {refused}")
        head = next((b for b in snap.backends if b.kind == CLUSTER and b.cluster == name and b.live), None)
        if head is None:
            raise KvRefused(409, "kv_not_serving", f"cluster {name} is not serving: there is no cache to drop")
        with self._lock:
            if name in self._running:
                raise KvRefused(409, "kv_clearing", f"cluster {name} is being cleared already")
            self._running.add(name)
        try:
            if not scope.whole:
                return self._evict(name, head, cache.evict(scope), scope, by)
            return self._run(name, head, cache, bool((view.get("effective") or {}).get("kv_offload_gib")), by)
        finally:
            with self._lock:
                self._running.discard(name)

    def _run(self, name: str, head, cache: KvCache, disk: bool, by: str) -> dict:
        cached = (self.hub.throughput(head, self._clock()).get("kv_cache") or {}).get("cached")
        dropped: list[str] = []
        for step in cache.steps(disk):
            status, kind, words = step.refused
            # Read just before the call. THE WINDOW LEFT IS ACCEPTED: a request that arrives during the call itself. The
            # engine reads a file deleted under it as a miss (SGLang 708f51e mem_cache/hicache_storage.py:492-496) and
            # its clear empties the metadata cache with the files (:723-731): it costs a prefill, never an answer.
            if step.gateway_looks and self._busy(head):
                self._note(name, by, dropped, cached)
                raise KvRefused(409, kind, f"cluster {name}: {words}: requests arrived meanwhile")
            try:
                code, text = self._call(head.url + step.path, step.timeout_s)
            except OSError as exc:
                code, text, status, kind = 0, str(exc), 502, "kv_no_answer"
                words = f"{'; '.join([*(f'{d} dropped' for d in dropped), step.drops])}: no answer from the server"
            if code != 200:
                if dropped:
                    self._note(name, by, dropped, cached)
                said = " ".join(text.split())[:WORDS]
                raise KvRefused(status, kind, f"cluster {name}: {words}" + (f" ({said})" if said else ""))
            dropped.append(step.drops)
        return self._note(name, by, dropped, cached)

    def _evict(self, name: str, head, step: Step, scope: KvScope, by: str) -> dict:
        """One last-use evict: the engine answers {"evicted": {device_tokens, host_tokens, disk_files, disk_bytes}},
        or a 400 {"error"} where it refuses the scope (its eviction order is not last use, its tier keeps none)."""
        status, kind, words = step.refused
        try:
            code, text = self._call(head.url + step.path, step.timeout_s, step.body)
        except OSError as exc:
            raise KvRefused(502, "kv_no_answer", f"cluster {name}: {scope.label}: no answer from the server ({exc})")
        said = " ".join(text.split())[:WORDS]
        try:
            answer = json.loads(text)
        except ValueError:
            answer = None
        if code == 400 and isinstance(answer, dict) and isinstance(answer.get("error"), str):
            raise KvRefused(409, "kv_scope_refused", f"cluster {name}: {scope.label}: {answer['error'][:WORDS]}")
        evicted = answer.get("evicted") if code == 200 and isinstance(answer, dict) else None
        if not isinstance(evicted, dict) or not all(isinstance(v, int) for v in evicted.values()):
            raise KvRefused(status, kind, f"cluster {name}: {words}: HTTP {code}" + (f" ({said})" if said else ""))
        done = {"at": self._clock(), "by": by, "scope": scope.label, "evicted": dict(evicted)}
        self._last[name] = done
        what = ", ".join(f"{k} {v:,}" for k, v in evicted.items())
        log.warning("[kv] cluster %s: %s dropped by %s: %s", name, scope.label, by, what)
        events.record("kv.cleared", name, f"cached KV dropped, {scope.label}: {what}", by=by)
        return done

    def _busy(self, head) -> bool:
        """Does the server have work — sent by this gateway, or read off its own metrics?"""
        b = next((b for b in self.hub.snapshot().backends if b.url == head.url), None)
        return b is None or bool(b.inflight or b.running or b.waiting)

    def _note(self, name: str, by: str, dropped: list[str], cached) -> dict:
        done = {"at": self._clock(), "by": by, "dropped": list(dropped), "cached_tokens": cached}
        self._last[name] = done
        what = " and ".join(dropped) + (f", {cached:,} cached tokens" if isinstance(cached, int) else "")
        log.warning("[kv] cluster %s cleared by %s: %s", name, by, what)
        events.record("kv.cleared", name, f"cached KV dropped: {what}", by=by)
        return done

    # ── the idle clock ─────────────────────────────────────────────────────

    def idle_tick(self) -> None:
        """Drop what every server's cache held unused for its `kv_idle_clear_hours`. A build that drops by last use is
        asked to every SWEEP_PERIOD_S, serving or not. One that drops only all is cleared ONCE per idle stretch of the
        whole server: idle counts from its last request through this gateway — from this gateway's start where it saw
        none; what reached the engine another way is the engine's to refuse. A refusal is logged, and asked again."""
        now = self._clock()
        snap = self.hub.snapshot()
        views = snap.cluster_views()
        for b in snap.backends:
            cluster = self._declared(b.cluster) if b.kind == CLUSTER and b.cluster else None
            hours = cluster.kv_idle_clear_hours if cluster is not None else None
            if hours is None or not b.live:
                continue
            view = views.get(b.cluster) or {}
            sweep = KvScope(idle_min=round(hours * 60))
            if not self._cache(b.cluster, view).scope_refused(sweep, self.build(b.cluster, view)):
                if now - self._swept_at.get(b.cluster, float("-inf")) >= SWEEP_PERIOD_S:
                    self._swept_at[b.cluster] = now
                    try:
                        self.clear(b.cluster, f"unused for {hours:g} h", sweep)
                    except KvRefused as exc:
                        log.warning("[kv] idle sweep of %s: %s", b.cluster, exc)
                    except Exception:
                        log.exception("[kv] idle sweep of %s failed", b.cluster)
                continue
            if self._busy(b):
                continue
            used = b.last_used_at or self._started
            if now - used < hours * 3600 or self._cleared_for.get(b.cluster) == used:
                continue
            try:
                self.clear(b.cluster, f"idle for {hours:g} h")
            except KvRefused as exc:
                log.warning("[kv] idle clear of %s: %s", b.cluster, exc)
                if exc.kind != "kv_not_clearable":
                    continue
            except Exception:
                log.exception("[kv] idle clear of %s failed", b.cluster)
                continue
            self._cleared_for[b.cluster] = used

    def watch(self, stop: threading.Event) -> threading.Thread | None:
        """The idle clock's thread; none where no cluster of the fleet states `kv_idle_clear_hours`."""
        if self.cfg.fleet is None or all(c.kv_idle_clear_hours is None for c in self.cfg.fleet.clusters.values()):
            return None

        def run() -> None:
            while not stop.wait(IDLE_PERIOD_S):
                try:
                    self.idle_tick()
                except Exception:
                    log.exception("[kv] the idle clock's tick failed")
        t = threading.Thread(target=run, name="kv-idle", daemon=True)
        t.start()
        return t
