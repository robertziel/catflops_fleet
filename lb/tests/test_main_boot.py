"""Boot ORDER: the listener is up even when the engine cannot be imported.

`restart: unless-stopped` + an import above `proxy.start()` = a crash loop with :8010 dead
while the rest of the fleet is perfectly healthy. This runs the real entrypoint as a subprocess WITHOUT the
engine on PYTHONPATH (what a missing /opt/broker_parrot mount looks like) and expects
/healthz to answer and /lb/status to say why the broker side is down.
"""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import time

from tests.fakes import HUNG_S as BOOT_HUNG_S, held_port
from tests.wiring import ENDPOINT_WIRING, WIRING

# A boot is waited on through the process's own word — its "[proxy] listening on" line — and fails at once when the
# process exits; BOOT_HUNG_S (tests/fakes.py HUNG_S) is a hang's bound, not a boot's figure.


class _Booted:
    """The real entrypoint, started with `env`; its output read as it comes (`lines`), so the wait is on what it says
    — never on a clock guessing how long a boot takes."""

    def __init__(self, env: dict) -> None:
        self.proc = subprocess.Popen([sys.executable, "-m", "vllm_lb"], env=env, cwd="/app",
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.lines: list[str] = []
        self._said = threading.Condition()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        for raw in self.proc.stdout:
            with self._said:
                self.lines.append(raw.decode(errors="replace"))
                self._said.notify_all()
        with self._said:
            self._said.notify_all()

    @property
    def out(self) -> str:
        with self._said:
            return "".join(self.lines)

    def wait_listening(self) -> None:
        """Until the process says it listens; AssertionError with everything it printed when it exits first or says
        nothing of the kind within BOOT_HUNG_S."""
        deadline = time.monotonic() + BOOT_HUNG_S
        with self._said:
            while not any("[proxy] listening on" in line for line in self.lines):
                if self.proc.poll() is not None and not self._reader.is_alive():
                    raise AssertionError(f"the gateway exited ({self.proc.returncode}) before it listened:\n"
                                         + "".join(self.lines))
                left = deadline - time.monotonic()
                if left <= 0:
                    raise AssertionError(f"the gateway said nothing of listening in {BOOT_HUNG_S} s (hung):\n"
                                         + "".join(self.lines))
                self._said.wait(min(left, 0.5))

    def stop(self) -> str:
        self.proc.terminate()
        self.proc.wait(timeout=BOOT_HUNG_S)
        self._reader.join(BOOT_HUNG_S)
        return self.out


def _get(port, path, timeout=30):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("GET", path)
    r = conn.getresponse()
    return r.status, json.loads(r.read())


def test_listener_is_up_and_status_explains_when_the_engine_is_missing(tmp_path):
    from tests.fleet_files import write
    port = held_port()
    fleet = write(tmp_path, """
panel:
  style: vibe
gateway: {box: box-a}
memory_free: {ram_gib: 5, vram_gib: 0.5}
box_groups:
  box-a: {boxes: [box-a]}
boxes:
  box-a: {hostname: box-a-host, label: box-a-gpu, platform: linux/arm64, cards: [{index: 0, type: gb10, serves: true}]}
servers:
  box-a-classic: {load_balancer: chat, control: broker, url: "http://127.0.0.1:9", boxes: [box-a]}
load_balancers:
  chat: {port: none, task: chat, default: true, names: [], loose: [box-a-classic]}
""")
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": "/app",                       # NO /opt/broker_parrot
        "LB_LISTEN": f"127.0.0.1:{port}",
        "LB_ALLOWED_HOSTS": "loopback", "LB_HW_SECRET": "s" * 40, **ENDPOINT_WIRING,
        "LB_BROKER_ENABLED": "1",                   # the broker is ON — and its engine is missing
        "LB_RECIPES_ROOT": os.environ["LB_RECIPES_ROOT"],
        "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": fleet,                          # one classic box, nothing listening on it
        "LB_PROBE_TIMEOUT_S": "0.5",
        "LB_TICK_S": "0.2",
        "LB_DB_BACKEND": "sqlite",
        "LB_DB_URL_ENV": "LB_SQLITE",
        "LB_SQLITE": "/tmp/boot-test.db",
    }
    booted = _Booted(env)
    proc = booted.proc
    try:
        booted.wait_listening()
        status, body = _get(port, "/healthz")
        assert status == 200 and body == {"ok": True}, "it said it listens: /healthz answers"
        # Until a tick has run (its `last_tick_at`): what the status says of the engine is a tick's word. Waited on,
        # not slept for — a loaded host ticks late, never wrongly.
        deadline = time.monotonic() + BOOT_HUNG_S
        while True:
            st_status, st = _get(port, "/lb/status", timeout=10)
            assert st_status == 200
            if st.get("last_tick_at") is not None or time.monotonic() > deadline:
                break
            assert proc.poll() is None, booted.out
            time.sleep(0.2)
        assert st.get("last_tick_at") is not None, f"no tick in {BOOT_HUNG_S} s (hung)"
        assert st["db_ok"] is False and "queue_workflows" in st["db_error"]
        assert st["last_tick_error"] == "", "a missing engine is reported, not a crash"
        assert proc.poll() is None, "the process must still be running"
    finally:
        out = booted.stop()
    assert "listening on" in out
    assert "Traceback" not in out, out


# ── the fleet file (vllm_lb/fleet.py): the boot a redeploy with lb/fleet/fleet.yml in place goes through ──────────────

def test_an_lb_with_a_fleet_file_of_the_box_c_shape_comes_up_and_serves_its_topology(tmp_path):
    """The operator's condition for the migration: box-c's LB comes up cleanly at its next redeploy with its fleet
    file in place and the retired lines gone. Same shape (tests/fleet_files.py PAIR), the LB's own entrypoint."""
    from tests.fleet_files import PAIR, write
    port = held_port()
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": "/app",
        "LB_LISTEN": f"127.0.0.1:{port}",
        "LB_ALLOWED_HOSTS": "loopback", "LB_HW_SECRET": "s" * 40, **ENDPOINT_WIRING,
        "LB_RECIPES_ROOT": os.environ["LB_RECIPES_ROOT"],
        "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PAIR),
        "LB_HW_PORT": "0",                          # no UDP bind in the suite
        "LB_PROBE_TIMEOUT_S": "0.5",
        "LB_TICK_S": "0.2",
        "LB_SERVER_STATE": str(tmp_path / "cluster.json"),
        "LB_PERF": "0",
        "LB_SWARM_STATE": "",
    }
    booted = _Booted(env)
    proc = booted.proc
    try:
        booted.wait_listening()
        status, body = _get(port, "/healthz")
        assert status == 200 and body == {"ok": True}, "it said it listens: /healthz answers"
        st_status, st = _get(port, "/lb/status", timeout=5)
        assert st_status == 200
        assert st["server"]["configured"] is True and st["server"]["url"] == "http://192.0.2.10:8100"
        assert sorted((b["host_label"], b["box"]) for b in st["backends"] if b["kind"] == "vllm") == \
            [("node-1-gpu", "node-1"), ("node-2-gpu", "node-2")]
        assert st["hardware_state"]["hosts"] == {"node-1-host": "node-1", "node-2-host": "node-2",
                                                 "gateway-host": "gateway"}
        assert proc.poll() is None, "the process must still be running"
    finally:
        out = booted.stop()
    assert "Traceback" not in out, out


def test_a_retired_setting_refuses_the_boot_naming_where_its_value_went(tmp_path):
    from tests.fleet_files import ENV_OF_PAIR, PAIR, write
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": "/app", "LB_LISTEN": f"127.0.0.1:{held_port()}",
           "LB_RECIPES_ROOT": os.environ["LB_RECIPES_ROOT"],
        "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PAIR), "LB_VLLM_BOXES": ENV_OF_PAIR["LB_VLLM_BOXES"]}
    proc = subprocess.run([sys.executable, "-m", "vllm_lb"], env=env, cwd="/app", capture_output=True,
                          timeout=30)
    out = (proc.stdout + proc.stderr).decode(errors="replace")
    assert proc.returncode == 78, out                 # EX_CONFIG: docker ps shows "Restarting (78)"
    assert "LB_VLLM_BOXES" in out and "fleet" in out
    assert "Traceback" not in out, "a refusal is one line naming the setting, not a crash"


def _refused(env: dict) -> tuple[int, str]:
    """The real entrypoint under `env`: (its exit code, everything it printed)."""
    proc = subprocess.run([sys.executable, "-m", "vllm_lb"], cwd="/app", capture_output=True, timeout=30,
                          env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": "/app",
                               "LB_LISTEN": f"127.0.0.1:{held_port()}", "LB_ALLOWED_HOSTS": "loopback", "LB_HW_SECRET": "s" * 40, **ENDPOINT_WIRING,
                               "LB_HW_PORT": "0", "LB_PERF": "0", "LB_SWARM_STATE": "",
                               "LB_RECIPES_ROOT": os.environ["LB_RECIPES_ROOT"], **env})
    return proc.returncode, (proc.stdout + proc.stderr).decode(errors="replace")


def test_a_server_knob_under_its_old_name_refuses_the_boot_naming_the_new_one(tmp_path):
    from tests.fleet_files import PAIR, write
    new = "LB_SERVER_STATE"
    old = new.replace("_SERVER_", "_CLUSTER_")         # built, not written: no file names a renamed knob (test_cluster_config)
    code, out = _refused({"LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PAIR), old: str(tmp_path / "cluster.json")})
    assert code == 78, out
    assert f"{old} is retired: it is named {new} now" in out and "lb/.env" in out
    assert "Traceback" not in out, "a refusal is one line naming the setting, not a crash"


def test_per_server_state_left_under_its_old_directory_refuses_the_boot_naming_the_mv(tmp_path):
    """A fleet of several servers kept each one's state under `<state dir>/clusters/<name>/`; it is `servers/` now.
    The old directory still there: the gateway does not start on a fresh default beside it — it exits naming the
    one `mv`, through the entrypoint (what `docker compose up` runs)."""
    from tests.test_parallel_clusters import PARALLEL, write
    state = tmp_path / "state"
    (state / "clusters" / "pair").mkdir(parents=True)
    code, out = _refused({"LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PARALLEL), "LB_SERVER_STATE": str(state / "cluster.json"),
                          "MODELS_SEARCH_DIRS": os.environ["MODELS_SEARCH_DIRS"]})
    assert code == 78, out
    assert f"mv {state / 'clusters'} {state / 'servers'}" in out, out
    assert "Traceback" not in out, "a refusal is one line naming the move, not a crash"
    assert not (state / "servers").exists(), "nothing was started on a fresh default"


def test_one_servers_switch_file_beside_a_fleet_of_several_refuses_the_boot_naming_the_mv(tmp_path):
    """The other refusal of where a server's state sits (`Config.for_cluster`), through the entrypoint as well."""
    from tests.test_parallel_clusters import PARALLEL, write
    state = tmp_path / "state"
    state.mkdir()
    (state / "cluster.json").write_text("{}")
    code, out = _refused({"LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PARALLEL), "LB_SERVER_STATE": str(state / "cluster.json"),
                          "MODELS_SEARCH_DIRS": os.environ["MODELS_SEARCH_DIRS"]})
    assert code == 78, out
    assert "is the one-server layout, retired" in out and f"mv {state / 'cluster.json'} {state / 'servers'}" in out, out
    assert "Traceback" not in out


def test_a_gateway_naming_no_recipes_root_refuses_the_boot_naming_the_variable(tmp_path):
    """LB_RECIPES_ROOT is required (vllm_lb/recipes.py `root`): unset, the boot is refused in one line naming it —
    never a default root, never a crash."""
    from tests.fleet_files import PAIR, write
    code, out = _refused({"LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, PAIR), "LB_RECIPES_ROOT": "",
                          "MODELS_SEARCH_DIRS": os.environ["MODELS_SEARCH_DIRS"]})
    assert code == 78, out
    assert "LB_RECIPES_ROOT is not set" in out and "Traceback" not in out, out
