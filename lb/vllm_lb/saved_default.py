"""THE DEPLOYMENT'S SAVED DEFAULT for a cluster — the operator's own setup, kept on THIS gateway's machine.

The operator's words: "add one that allows setup on local machine new default option and that setup is default after
each system boot". Until this module the only "default" the cluster card knew was the catalog's (each model's measured
best, `catalog.TunedSetup`) — the same on every deployment. A household that runs its pair at its own concurrency,
context and pool had to pick those again after every change, and a gateway restart left the form on whatever was last
stored. A saved default is that setup, chosen once:

  * WHERE   one JSON file beside the cluster's switch (`path_for`: `<switch>.default.json`, in the LB's state
            directory) — the gateway's machine, never the browser (another tab, another device sees the same), never
            the fleet file or the code (a deployment is configuration, and this is the operator's runtime choice).
  * WHAT    a whole selection — the model, its checkpoint and every knob the form holds (`SAVED_KEYS`) — parsed by the
            switch's own parser (`cluster.parse_settings`) and validated by the Start's own validator
            (`DesiredStore.check`), so a default can only hold what a Start of it would take.
  * BOOT    `apply_at_boot` stores it as the next start's selection at every gateway start while the pair is OFF —
            written to the switch with `enabled: false`, so nothing is started by it. A pair that is meant to run (its
            switch says `cluster`) is never touched: a gateway restart must not stop or reconfigure what serves.
  * PANEL   the view (`/lb/status` `clusters.<name>.saved_default`) is what the card's field notes call "default",
            what its reset returns to, and what it names as saved, with who saved it and when.

NO FALLBACKS. A file naming a model the catalog no longer launches, a knob this LB no longer takes, a value out of
range or a document that is not one is REFUSED AT LOAD: the view carries the reason (`error`, named in the panel) and
the setup as it was found, and the boot applies nothing — the switch keeps what it stored. It is never trimmed to the
parts that still load, and never replaced by the catalog's default in silence: the operator clears it or saves a new
one. The file is written whole or not at all (`atomic.write_json`)."""
from __future__ import annotations

import json
import logging
import os
import threading

from vllm_lb.atomic import write_json
from vllm_lb.cluster import CLUSTER_MODE, parse_settings

log = logging.getLogger("vllm_lb.saved_default")

#: Every setting a saved default holds — the switch's selection a Start carries. Each one is REQUIRED: a default is a
#: whole setup, so what the form preselects never mixes the operator's figures with whatever another source says.
#: `estimated` is not among them: starting a model sized by the estimate is ONE Start's explicit choice
#: (docs/design/engines.md), never a standing default.
SAVED_KEYS = ("model_choice", "uncensored", "max_num_seqs", "max_model_len", "max_num_batched_tokens",
              "num_speculative_tokens", "ple_replicate", "kv_cache_memory", "kv_offload_gib",
              "long_prefill_token_threshold", "kv_cache_dtype")


def path_for(switch_path: str) -> str:
    """The saved default of the cluster whose switch is `switch_path`: beside it, one per cluster (the switch's own
    path is per cluster already: `node_control.state_path_for`)."""
    return os.path.splitext(switch_path)[0] + ".default.json"


class SavedDefault:
    """One cluster's saved default, on disk beside `switch` (a `cluster.DesiredStore`), checked against that switch's
    catalog, offers and cards. Reads are cached by the file's mtime: the view rides every /lb/status poll."""

    def __init__(self, switch) -> None:
        self.switch = switch
        self.path = path_for(switch.path)
        self._lock = threading.Lock()
        self._cached: tuple[float | None, dict | None] | None = None

    # ── validation: the switch's own ─────────────────────────────────────

    def check(self, settings) -> dict:
        """`settings` as a saved default holds them — or ValueError naming what no Start would take: a key that is no
        setting, one left out, a value of the wrong type or out of range (`parse_settings`), a model or a value the
        Start itself would refuse (`DesiredStore.check`)."""
        if not isinstance(settings, dict):
            raise ValueError("a saved default is an object of settings")
        unknown = sorted(k for k in settings if k not in SAVED_KEYS)
        if "estimated" in unknown:
            raise ValueError("`estimated` is one Start's explicit choice, never a saved default")
        if unknown:
            raise ValueError(f"unknown setting{'s' if len(unknown) > 1 else ''} {', '.join(unknown)}: a saved default "
                             f"holds {', '.join(SAVED_KEYS)}")
        missing = [k for k in SAVED_KEYS if k not in settings]
        if missing:
            raise ValueError(f"a saved default names every setting; missing {', '.join(missing)}")
        if not isinstance(settings["model_choice"], str) or not settings["model_choice"].strip():
            raise ValueError("`model_choice` must be a model id")
        # NO NULL WHERE THE SWITCH HOLDS A NUMBER: concurrency and context are always a number in the switch, and the
        # parser leaves a null one out ("the switch keeps what it stores") — a saved null would read as the default and
        # be lost at the boot, the switch keeping whatever it held before.
        for key in ("max_num_seqs", "max_model_len"):
            if settings[key] is None:
                raise ValueError(f"`{key}` must be a number in a saved default: the switch always holds one")
        parsed, problem = parse_settings(settings)
        if problem:
            raise ValueError(problem)
        self.switch.check(**parsed)
        return dict(settings)

    # ── the file ─────────────────────────────────────────────────────────

    def view(self) -> dict | None:
        """`{settings, saved_at, by, error}` — `error` "" for a setup that loads, else why it is refused (its settings
        as found beside it, so the panel can name them) — or None when nothing is saved."""
        try:
            mtime = os.stat(self.path).st_mtime
        except FileNotFoundError:
            return None
        except OSError as exc:
            return {"settings": None, "saved_at": None, "by": "", "error": f"{self.path}: {exc}"}
        with self._lock:
            if self._cached is not None and self._cached[0] == mtime:
                return self._cached[1]
        view = self._read()
        with self._lock:
            self._cached = (mtime, view)
        return view

    def _read(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, ValueError) as exc:
            return {"settings": None, "saved_at": None, "by": "", "error": f"{self.path} is unreadable: {exc}"}
        if not isinstance(doc, dict) or not isinstance(doc.get("settings"), dict):
            return {"settings": None, "saved_at": None, "by": "",
                    "error": f"{self.path} is not a saved default (an object with `settings`)"}
        settings = doc["settings"]
        try:
            self.check(settings)
            error = ""
        except ValueError as exc:
            error = f"the saved default no longer loads: {exc}"
        saved_at = doc.get("saved_at")
        return {"settings": settings, "saved_at": saved_at if isinstance(saved_at, (int, float)) else None,
                "by": str(doc.get("by") or ""), "error": error}

    def save(self, settings, *, by: str, now: float) -> dict:
        """Validate `settings` (`check`) and keep them as this cluster's default — whole, or not at all. The view."""
        checked = self.check(settings)
        write_json(self.path, {"settings": checked, "saved_at": now, "by": by})
        log.info("[saved_default] %s: saved by %s — %s", self.path, by,
                 ", ".join(f"{k}={checked[k]}" for k in SAVED_KEYS))
        return self.view()

    def clear(self) -> bool:
        """Forget it: the catalog's default is the default again. False when nothing was saved."""
        try:
            os.remove(self.path)
        except FileNotFoundError:
            return False
        with self._lock:
            self._cached = None
        log.info("[saved_default] %s: cleared — the catalog's default is the default again", self.path)
        return True

    # ── the boot ─────────────────────────────────────────────────────────

    def apply_at_boot(self) -> str:
        """At a gateway start: store the saved setup as the next start's selection — while the pair is OFF only, and
        with `enabled: false`, so nothing starts. What it did, in words: "none saved", "applied", "kept: <why>" (the
        pair is meant to run) or "refused: <why>" (the file does not load; the switch keeps what it stored)."""
        view = self.view()
        if view is None:
            return "none saved"
        if view["error"]:
            log.error("[saved_default] %s: NOT applied at boot — %s", self.path, view["error"])
            return f"refused: {view['error']}"
        current = self.switch.load()
        if current.mode == CLUSTER_MODE:
            why = "the pair is switched on: a gateway start never reconfigures what serves"
            log.info("[saved_default] %s: kept the running selection — %s", self.path, why)
            return f"kept: {why}"
        parsed, _ = parse_settings(view["settings"])
        try:
            self.switch.set(enabled=False, **parsed)
        except ValueError as exc:
            log.error("[saved_default] %s: NOT applied at boot — the switch refused it: %s", self.path, exc)
            return f"refused: {exc}"
        log.info("[saved_default] %s: applied at boot — the next start is the saved default", self.path)
        return "applied"


def apply_at_boot(switches: dict) -> dict:
    """The gateway's boot (`__main__`): each cluster's own saved default applied to its own switch
    (`SavedDefault.apply_at_boot`), by name — what each did, in its words."""
    return {name: SavedDefault(switch).apply_at_boot() for name, switch in switches.items()}
