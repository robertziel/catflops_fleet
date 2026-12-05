"""THE HARDWARE REPORT IS AUTHENTICATED (the security review of 2026-12-04): the start gate reads a box's MemAvailable
off its sender's UDP datagram, and anyone on the LAN can send one naming any host. So every datagram carries an
HMAC-SHA256 (`sig`) over its canonical JSON with a secret both sides hold (LB_HW_SECRET on the gateway,
HW_SENDER_SECRET on each sender — required, never defaulted): `HwCollector.receive` — the network's ONLY way in — drops
and counts one whose HMAC does not verify, so a forged "empty box" or "full box" never reaches the gate.

And a RAM figure the gate reads must be a real one: a NaN, an infinity, a negative or used > total is no figure."""
from __future__ import annotations

import json
import math

import pytest

from fleet_telemetry.signing import SIG, canonical, sign, verified
from tests.test_hw import BOX_A, FLEET, NOW
from vllm_lb.config import Config
from vllm_lb.hw import HwCollector

SECRET = "s" * 40


def _c(secret=SECRET):
    return HwCollector(Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="", hw_hosts=dict(FLEET.hw_hosts), fleet=FLEET, hw_secret=secret))


def signed(raw: str, secret: str = SECRET) -> bytes:
    return json.dumps(sign(json.loads(raw), secret)).encode()


def test_a_signed_report_is_received():
    c = _c()
    assert c.receive(signed(BOX_A), now=NOW) == "box-a"
    assert c.snapshot(now=NOW)["box-a"]["ram_total_mb"] == 124610 and c.rejected == 0


@pytest.mark.parametrize("payload", [
    BOX_A.encode(),                                                    # unsigned
    signed(BOX_A, "x" * 40),                                           # another secret
    signed(BOX_A).replace(b'"ram_used_mb": 92921', b'"ram_used_mb": 1'),  # tampered after signing
])
def test_an_unsigned_wrong_key_or_tampered_report_is_dropped_and_counted(payload):
    c = _c()
    assert c.receive(payload, now=NOW) is None
    assert c.rejected == 1 and "box-a" not in c.snapshot(now=NOW)


def test_with_no_secret_nothing_is_received():
    c = _c(secret="")
    assert c.receive(signed(BOX_A), now=NOW) is None and c.rejected == 1


def test_the_listener_feeds_receive_never_the_unauthenticated_intake():
    import inspect
    from vllm_lb import hw
    loop = inspect.getsource(hw.HwCollector._loop)
    assert "self.receive(payload)" in loop and "self.ingest(payload)" not in loop


def test_the_canonical_form_ignores_key_order_and_the_signature_itself():
    a = {"host": "h", "ram_used_mb": 1, "ram_total_mb": 2}
    b = {"ram_total_mb": 2, "host": "h", "ram_used_mb": 1, SIG: "whatever"}
    assert canonical(a) == canonical(b)
    assert verified(sign(a, SECRET), SECRET) and not verified(a, SECRET)


def test_the_gateway_requires_its_secret_while_the_listener_is_on(tmp_path):
    from tests.test_servers_api import _env
    (tmp_path / "fleet.yml").write_text("panel: {style: vibe}\n")
    env = {k: v for k, v in _env(tmp_path).items() if k not in ("LB_FLEET", "LB_HW_SECRET")}
    with pytest.raises(ValueError, match="LB_HW_SECRET"):
        Config.from_env({**env, "LB_HW_PORT": "48291"})
    with pytest.raises(ValueError, match="LB_HW_SECRET"):
        Config.from_env({**env, "LB_HW_PORT": "48291", "LB_HW_SECRET": "short"})
    assert Config.from_env({**env, "LB_HW_PORT": "48291", "LB_HW_SECRET": SECRET}).hw_secret == SECRET
    assert Config.from_env({**env, "LB_HW_PORT": "0"}).hw_secret == ""


def test_the_sender_requires_its_secret():
    from fleet_telemetry.__main__ import Refused, Settings
    base = {"HW_SENDER_GPU": "nvidia", "HW_SENDER_NETWORK": "host", "HW_SENDER_PORT": "48291",
            "HW_SENDER_DISKS": "/", "HW_SENDER_MODELS_DIRS": "none"}
    with pytest.raises(Refused, match="HW_SENDER_SECRET"):
        Settings.from_env(base)
    assert Settings.from_env({**base, "HW_SENDER_SECRET": SECRET}).secret == SECRET


# ── MAJOR 2: a RAM figure is a real one ───────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("used, total", [
    (float("nan"), 124610), (1000, float("inf")), (-5, 124610), (130000, 124610), (1000, -1)])
def test_a_ram_figure_that_is_no_real_number_is_withheld(used, total):
    c = _c()
    raw = json.loads(BOX_A)
    raw.update(ram_used_mb=used, ram_total_mb=total)
    c.receive(json.dumps(sign(raw, SECRET)).encode(), now=NOW)
    box = c.snapshot(now=NOW)["box-a"]
    assert box["ram_used_mb"] is None and box["ram_total_mb"] is None, box


@pytest.mark.parametrize("sample", [
    {"ram_total_mb": float("nan"), "ram_used_mb": 1000, "age_s": 1.0},
    {"ram_total_mb": 124610, "ram_used_mb": float("-inf"), "age_s": 1.0},
    {"ram_total_mb": 124610, "ram_used_mb": -1, "age_s": 1.0},
    {"ram_total_mb": 124610, "ram_used_mb": 200000, "age_s": 1.0},
    {"ram_total_mb": True, "ram_used_mb": 0, "age_s": 1.0},
])
def test_the_gate_refuses_a_report_with_no_valid_ram_figures(sample):
    from tests.test_start_gate import node
    from vllm_lb.fleet import start_memory_problem
    assert "no valid RAM figures" in start_memory_problem(node(), {}, sample)


def test_a_replayed_older_report_is_dropped():
    c = _c()
    old = json.loads(BOX_A)
    new = {**old, "sampled_at": "2026-09-12T23:00:20.000000+00:00", "ram_used_mb": 120000}
    assert c.receive(json.dumps(sign(new, SECRET)).encode(), now=NOW) == "box-a"
    assert c.receive(json.dumps(sign(old, SECRET)).encode(), now=NOW + 1) is None, "older than the last: a replay"
    assert c.snapshot(now=NOW + 1)["box-a"]["ram_used_mb"] == 120000 and c.replayed == 1


# ── the re-check of 2026-12-04: a replay with no sample held, a datagram with no time, the secret in a repr ───────────

from datetime import datetime  # noqa: E402

AT = datetime.fromisoformat("2026-09-12T23:00:14.136027+00:00").timestamp()      # BOX_A's own sampled_at


def test_an_old_signed_report_is_dropped_even_with_no_sample_held():
    """After a gateway restart (or with the box's sender down) nothing is held to compare with: a recorded datagram
    older than the gateway's freshness limit (hw_max_age_s, on the gateway's clock) is still a replay."""
    c = _c()
    assert c.receive(signed(BOX_A), now=AT + 31) is None and c.replayed == 1
    assert "box-a" not in c.snapshot(now=AT + 31)
    assert c.receive(signed(BOX_A), now=AT + 29) == "box-a", "within the limit: kept"


@pytest.mark.parametrize("stamp", [None, "", "yesterday"])
def test_a_report_with_no_readable_signed_time_is_dropped(stamp):
    c = _c()
    raw = json.loads(BOX_A)
    if stamp is None:
        raw.pop("sampled_at")
    else:
        raw["sampled_at"] = stamp
    assert c.receive(json.dumps(sign(raw, SECRET)).encode(), now=AT) is None and c.replayed == 1


def test_the_secret_never_lands_in_a_configs_repr():
    secret = "repr-probe-" + "7f3a" * 8                     # its own value: no other field of a Config can hold it
    cfg = Config(listen_host="0.0.0.0", listen_port=8010, endpoint_bind="", hw_secret=secret)
    assert cfg.hw_secret == secret and secret not in repr(cfg) and secret not in str(cfg)


def test_the_gate_itself_refuses_an_infinite_total_whatever_filtered_it_before():
    """Defence in depth, its own test: start_memory_problem's check, not hw._ram's, refuses an infinite total."""
    from tests.test_start_gate import node
    from vllm_lb.fleet import start_memory_problem
    why = start_memory_problem(node(), {}, {"ram_total_mb": float("inf"), "ram_used_mb": 1000, "age_s": 1.0})
    assert "no valid RAM figures" in why


# ── a box whose clock is off: said as that, never as "not reporting" ─────────────────────────────

def test_a_box_whose_clock_is_off_is_said_as_that_in_the_status_and_cleared_by_a_fresh_report():
    c = _c()
    assert c.receive(signed(BOX_A), now=AT + 95) is None
    why = c.dropped_why("box-a")
    assert why == ("box box-a's reports are dropped: its clock is 95 s off the gateway's (limit LB_HW_MAX_AGE_S 30 s)")
    assert c.status()["dropped_boxes"]["box-a"]["skew_s"] == 95
    assert c.receive(signed(BOX_A), now=AT + 1) == "box-a"
    assert c.dropped_why("box-a") == "" and "box-a" not in c.status()["dropped_boxes"]


def test_a_box_whose_reports_carry_no_time_is_said_as_that():
    c = _c()
    raw = json.loads(BOX_A)
    raw.pop("sampled_at")
    c.receive(json.dumps(sign(raw, SECRET)).encode(), now=AT)
    assert c.dropped_why("box-a") == "box box-a's reports are dropped: they carry no readable signed sampled_at"


def test_the_gate_names_the_clock_not_a_silent_sender():
    from tests.test_start_gate import node
    from vllm_lb.fleet import start_memory_problem
    said = "box box-a's reports are dropped: its clock is 95 s off the gateway's (limit LB_HW_MAX_AGE_S 30 s)"
    why = start_memory_problem(node(), {}, None, no_report_why=said)
    assert said in why and "not reporting" not in why
    stale = start_memory_problem(node(), {}, {"ram_total_mb": None, "ram_used_mb": None, "age_s": 95.0, "stale": True},
                                 no_report_why=said)
    assert said in stale
