"""A BOX SWITCHED OFF, AND ITS RETURN — what the gateway knows of a box's power (operator 2026-12-05: "why we don't
handle switching off correctly?").

WHY. The power panel (power/, its own service) powers boxes off and on; the gateway only saw ssh go dead. A node killed
by the shutdown read `failed` (exit 137), a server still wished up stayed down after the box booted, and chat answered
503 until someone clicked Start. Two facts fix that, kept here:

  OFF   the panel's EXECUTED poweroff or reboot (not a dry run, not a failure) reaches the gateway as a `power.action`
        event (power/fleet_power/lb_events.py → POST /lb/events → `hear`): the box is marked off, by whom and when. The
        board then says the box is off — never that its servers failed.
  BOOT  every box-setup contact reports the box's kernel boot id (lb/cluster/box-setup `probe`). A boot id that differs
        from the last one recorded — or ANY contact while the box is marked off — is a boot (`contact` → True): the
        mark is cleared and the caller starts every server still wished up on that box again (servers_api
        `box_booted`). A reboot nobody announced (a pulled plug, a crash) is caught by the boot id alone.

The record is one JSON file, lb/state/boxes/power.json ({box: {"off": {...} | null, "boot_id": str}}), so a gateway
restart in between neither forgets a box it was told is off nor reads its first sight of a boot id as a reboot.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Callable

#: The panel's actions that take a box down (power/fleet_power/app.py ACTION_SPECS).
DOWN_ACTIONS = ("poweroff", "reboot")
#: The panel's word for an action that ran (app.py `_execute`: "sent").
EXECUTED = "sent"


class BoxPower:
    def __init__(self, path: str, clock: Callable[[], float] = time.time) -> None:
        self.path, self.clock = path, clock
        self._lock = threading.Lock()

    def _read(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as fh:
                doc = json.load(fh)
        except FileNotFoundError:
            return {}
        if not isinstance(doc, dict):
            raise ValueError(f"{self.path} is not a JSON object")
        return doc

    def _write(self, doc: dict) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1, sort_keys=True)
        os.replace(tmp, self.path)

    def hear(self, event: dict) -> None:
        """An activity-feed event (events.subscribe): an executed poweroff or reboot from the panel marks its box off."""
        if (event.get("kind") != "power.action" or event.get("action") not in DOWN_ACTIONS
                or event.get("result") != EXECUTED or event.get("dry_run") is not False):
            return
        box = event.get("subject")
        if not isinstance(box, str) or not box:
            return
        with self._lock:
            doc = self._read()
            doc[box] = {**doc.get(box, {}), "off": {"at": self.clock(), "by": event.get("user"),
                                                    "action": event["action"]}}
            self._write(doc)

    def off(self, box: str) -> dict | None:
        """{at, by, action} while `box` is marked off, else None."""
        with self._lock:
            return (self._read().get(box) or {}).get("off")

    def contact(self, box: str, boot_id: str) -> bool:
        """A box-setup contact reached `box`, which reported `boot_id` ("" when it could not read one). True when it
        is a BOOT (see the module) — the mark is cleared and the new boot id recorded."""
        with self._lock:
            doc = self._read()
            entry = doc.get(box) or {}
            seen = entry.get("boot_id") or ""
            booted = entry.get("off") is not None or bool(seen and boot_id and boot_id != seen)
            new = {"off": None, "boot_id": boot_id or seen}
            if new != {"off": entry.get("off"), "boot_id": seen}:
                doc[box] = new
                self._write(doc)
            return booted
