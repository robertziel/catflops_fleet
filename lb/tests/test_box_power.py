"""A box switched off from the power panel, and its return (vllm_lb/box_power.py) — operator 2026-12-05: "why we don't
handle switching off correctly?". The panel's executed poweroff reaches the gateway as a `power.action` event; the box
then reads `off` (not its servers `failed`), and the box's next contact after a boot — a new boot id, or any contact
while it is marked off — starts every server still wished up on it again."""
from __future__ import annotations

import json

from vllm_lb.box_power import BoxPower


def power(tmp_path, now=1000.0):
    return BoxPower(str(tmp_path / "boxes" / "power.json"), clock=lambda: now)


def ev(action="poweroff", result="sent", box="node-2", dry=False, user="op@example.org"):
    return {"kind": "power.action", "subject": box, "summary": "", "action": action, "result": result, "user": user,
            "dry_run": dry, "rc": 0}


def test_an_executed_poweroff_marks_its_box_off_who_and_when(tmp_path):
    p = power(tmp_path)
    p.hear(ev())
    off = p.off("node-2")
    assert off == {"at": 1000.0, "by": "op@example.org", "action": "poweroff"}, off
    assert p.off("node-1") is None
    assert json.loads((tmp_path / "boxes" / "power.json").read_text())["node-2"]["off"] == off   # kept over a restart
    assert power(tmp_path).off("node-2") == off


def test_a_dry_run_a_failed_action_a_power_on_or_another_kind_marks_nothing(tmp_path):
    p = power(tmp_path)
    for e in (ev(dry=True), ev(result="failed"), ev(action="poweron"), {**ev(), "kind": "cluster.state"}):
        p.hear(e)
    assert p.off("node-2") is None


def test_a_reboot_from_the_panel_marks_the_box_off_until_it_is_back(tmp_path):
    p = power(tmp_path)
    p.hear(ev(action="reboot"))
    assert p.off("node-2")["action"] == "reboot"


def test_a_new_boot_id_is_a_boot_and_clears_off(tmp_path):
    p = power(tmp_path)
    assert p.contact("node-2", "boot-a") is False          # first sight: recorded, nothing to bring back
    assert p.contact("node-2", "boot-a") is False          # the same boot
    p.hear(ev())
    assert p.contact("node-2", "boot-b") is True and p.off("node-2") is None
    assert p.contact("node-2", "boot-c") is True            # a reboot nobody announced (a pulled plug) is one too


def test_a_contact_while_marked_off_is_a_boot_even_with_no_boot_id_known(tmp_path):
    p = power(tmp_path)
    p.hear(ev())
    assert p.contact("node-2", "") is True and p.off("node-2") is None


def test_a_box_answering_with_no_boot_id_and_not_off_is_no_boot(tmp_path):
    p = power(tmp_path)
    assert p.contact("node-2", "") is False and p.contact("node-2", "") is False


# ── the board and the restart ───────────────────────────────────────────────────────────────────────────────────

from types import SimpleNamespace

from vllm_lb import board


class _Run:
    def __init__(self, up):
        self.up = set(up)

    def wants_up(self, name):
        return name in self.up


def _server(name, box):
    return SimpleNamespace(name=name, boxes=[SimpleNamespace(name=box)])


def test_the_board_says_box_off_for_a_server_on_a_box_the_panel_switched_off(tmp_path):
    p = power(tmp_path)
    p.hear(ev())
    proxy = SimpleNamespace(box_power=p, run=_Run({"tf"}))
    phase = board._box_off(proxy, _server("tf", "node-2"), {"state": "failed"}, wish=object())
    assert phase["name"] == "box off" and "node-2 poweroff from the power panel" in phase["reason"], phase
    assert "by op@example.org" in phase["reason"] and phase["reason"].endswith("starts again when it boots")
    assert board._box_off(proxy, _server("tf", "node-1"), {"state": "failed"}, wish=object()) is None
    assert board._box_off(proxy, _server("tf", "node-2"), {"state": "running"}, wish=object()) is None


def test_a_server_not_wished_up_on_an_off_box_stays_off(tmp_path):
    p = power(tmp_path)
    p.hear(ev())
    proxy = SimpleNamespace(box_power=p, run=_Run(set()))
    assert board._box_off(proxy, _server("tf", "node-2"), {"state": "off"}, wish=None)["reason"].endswith("stays off")


def test_a_boot_starts_again_every_server_on_the_box_still_wished_up_and_no_other(tmp_path):
    """servers_api.box_booted: the switch's own restart (as a retry) for each server on the booted box whose wish is
    still up — not one wished off, not one on another box, not one whose provisioning job holds it."""
    from vllm_lb.servers_api import ServersApi
    asked = []

    def switch(kept, body, name):
        asked.append((name, body))
        kept.status, kept.body = 200, {}
    servers = {"tf": ("node-2", True), "idle": ("node-2", False), "other": ("node-1", True), "new": ("node-2", True)}
    api = ServersApi.__new__(ServersApi)
    run = SimpleNamespace(
        cfg=SimpleNamespace(clusters=[SimpleNamespace(name=n) for n in servers],
                            fleet=SimpleNamespace(servers={n: SimpleNamespace(hosts=[SimpleNamespace(box=b)])
                                                           for n, (b, _) in servers.items()})),
        wants_up=lambda n: servers[n][1])
    api.provisioner = SimpleNamespace(phase=lambda n: {"name": "downloading"} if n == "new" else None)
    api.proxy = SimpleNamespace(_switch_body=switch, run=run)
    assert api.box_booted("node-2") == ["tf"]
    assert asked == [("tf", {"enabled": True, "restart": True})]
