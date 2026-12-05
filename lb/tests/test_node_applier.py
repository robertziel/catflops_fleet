"""THE HOST'S APPLIER for a node the LB requests (fleet control `local`; vllm_lb/node_applier.py), run for real against
a copy of a server's layout: a real fleet file and the shipped catalog, a fake `up.sh` that records what it was asked
and the node.env it was handed, and a fake `docker` that says what the node container is doing.

  * a new intent is rendered by the FLEET's validator and renderer (fleet.node_env — the same code the LB ran) into
    node.env, then `up.sh … node` (or node-stop) runs once; the report carries the exit code and stderr tail;
  * an intent the fleet refuses — a key it may not move, a figure out of the catalog's bounds, a malformed file — runs
    NOTHING and is reported in the validator's own words;
  * a RELAUNCH while the node serves requests is refused unless the intent says force; a node that does not answer
    serves nothing;
  * node.env can carry nothing compose would interpolate or split, whatever the renderer produced;
  * every pass is a heartbeat, with the node container's state and log tail.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

import pytest

from tests.fleet_files import host_fleet_file
from tests.test_fleet_local import LOCAL
from vllm_lb import node_applier, node_control as nc
from vllm_lb.fleet import node_env, parse_fleet

UP_SH = """#!/usr/bin/env bash
here="$(cd "$(dirname "$0")" && pwd)"
cp "$(dirname "$4")/report.json" "$here/report.during" 2>/dev/null
{ printf 'ARGS %s\\n' "$*"; cat "$4"; } >> "$here/up.calls"
[ -n "${FAKE_UP_STDERR:-}" ] && echo "$FAKE_UP_STDERR" >&2
exit "${FAKE_UP_EXIT:-0}"
"""
DOCKER = """#!/usr/bin/env python3
import os, sys
if sys.argv[1] == "inspect":
    state = os.environ.get("FAKE_DOCKER_STATE", "")
    if not state:
        sys.exit(1)
    print(state)
elif sys.argv[1] == "logs":
    if os.environ.get("FAKE_DOCKER_LOGS_HANG"):
        import time
        time.sleep(float(os.environ["FAKE_DOCKER_LOGS_HANG"]))
    # A line may carry the time docker logged it as "@<epoch> <line>": `--since <epoch | RFC 3339>` keeps the lines
    # logged at or after it, as docker's own --since does; an unstamped line is always kept; --tail keeps them all.
    from datetime import datetime
    since = None
    if "--since" in sys.argv:
        raw = sys.argv[sys.argv.index("--since") + 1]
        try:
            since = float(raw)
        except ValueError:
            since = datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    out = []
    for ln in os.environ.get("FAKE_DOCKER_LOG", "").split("\\n"):
        at = None
        if ln.startswith("@") and " " in ln:
            at, ln = float(ln[1:].split(" ", 1)[0]), ln.split(" ", 1)[1]
        if since is None or at is None or at >= since:
            out.append(ln)
    print("\\n".join(out))
elif sys.argv[1] == "stop":
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "docker.stops"), "a") as fh:
        fh.write(sys.argv[-1] + "\\n")
"""


def node_dir(repo: Path) -> Path:
    """The LOCAL fleet's one server (`node`)'s node dir: lb/state/servers/node/node — the per-server layout every
    fleet uses, one server or several (node_control.state_path_for)."""
    return repo / "lb" / "state" / nc.SERVERS_DIR / "node" / nc.NODE_DIR


@pytest.fixture
def server(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    node_dir(repo).mkdir(parents=True)
    host_fleet_file(repo).write_text(LOCAL)
    standalone = repo / "deploy" / "standalone"
    standalone.mkdir(parents=True)
    (standalone / "up.sh").write_text(UP_SH)
    (standalone / "up.sh").chmod(0o755)
    env = standalone / ".env"
    env.write_text("EDGE_MODELS_DIR=/srv/models\nEDGE_NODE_NAME=node-test\nEDGE_NODE_PUBLISH=127.0.0.1:8020\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(DOCKER)
    (bin_dir / "docker").chmod(0o755 | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    for k in ("FAKE_UP_EXIT", "FAKE_UP_STDERR", "FAKE_DOCKER_STATE", "FAKE_DOCKER_LOG", "FAKE_DOCKER_LOGS_HANG"):
        monkeypatch.delenv(k, raising=False)
    return repo


def write_intent(repo: Path, **over) -> dict:
    doc = {"id": 1, "at": 1_791_742_000.0, "state": "up", "force": False, "launch": {"max_num_seqs": 2}, **over}
    (node_dir(repo) / nc.INTENT).write_text(json.dumps(doc))
    return doc


def calls(repo: Path) -> list[str]:
    path = repo / "deploy" / "standalone" / "up.calls"
    return path.read_text().splitlines() if path.exists() else []


def run(repo: Path, **kw) -> dict:
    return node_applier.run_pass(repo, repo / "deploy" / "standalone" / ".env", **kw)


def metrics(running: int, waiting: int):
    return lambda url: f"vllm:num_requests_running{{engine=\"0\"}} {running}\nvllm:num_requests_waiting{{engine=\"0\"}} {waiting}\n"


def test_a_new_intent_is_rendered_by_the_fleet_and_brought_up_once(server):
    write_intent(server)
    report = run(server)
    applied = report["applied"]
    assert (applied["id"], applied["state"], applied["exit"], applied["refused"]) == (1, "up", 0, "")
    assert applied["launch"] == {"max_num_seqs": 2}, "what was applied, for the LB to check the node against"
    assert applied["restarts_at_apply"] is None, "no container after the command: nothing counted"
    env = server / "deploy" / "standalone" / ".env"
    want = node_env(parse_fleet(LOCAL, "fleet.yml"), "node", {"max_num_seqs": 2})
    fragment = node_dir(server) / nc.FRAGMENT
    # up.sh is TOLD which node.env it applies (`--node-env`): with several clusters each has its own node dir.
    assert calls(server) == [f"ARGS --env {env} --node-env {fragment} node", *want], \
        "node.env is the fleet's own rendering of the intent"
    assert "EDGE_NODE_MAX_NUM_SEQS=2" in want
    assert (node_dir(server) / nc.FRAGMENT).read_text().splitlines() == want
    during = json.loads((server / "deploy" / "standalone" / "report.during").read_text())
    assert during["applying"] == {"id": 1, "at": 1_791_742_000.0, "state": "up", "force": False,
                                  "since": during["heartbeat"]}, "said BEFORE up.sh runs, which may pull for minutes"
    assert report["applying"] is None
    run(server)
    assert len([c for c in calls(server) if c.startswith("ARGS")]) == 1, "an intent is applied once"
    assert nc.read_report(str(node_dir(server)), now=report["heartbeat"])["listening"]


def test_the_containers_restart_count_is_taken_when_the_intent_is_applied(server, monkeypatch):
    """A node that crash-loops after its intent shows `running` between attempts: only its RestartCount, against the
    count right after the command, says so (cluster.plan_local)."""
    monkeypatch.setenv("FAKE_DOCKER_STATE", "running|0|3|2026-10-11T20:51:42Z")
    write_intent(server, state="down", launch={})
    assert run(server, fetch=metrics(0, 0))["applied"]["restarts_at_apply"] == 3


@pytest.mark.parametrize("launch, says", [
    ({"image": "evil/image@sha256:" + "0" * 64}, "the fleet file's alone"),
    ({"tool_call_parser": "hermes"}, "the fleet file's alone"),
    ({"max_num_seqs": 999}, "max_num_seqs must be a whole number in"),
    ({"gpu_memory_utilization": 1.5}, "gpu_memory_utilization must be a fraction"),
    ({"max_model_len": 10_000_000}, "max_model_len must be a whole number of tokens up to"),
    ({"seats": 4}, "is no launch key"),
])
def test_an_intent_the_fleet_refuses_runs_nothing_and_says_why_in_its_words(server, launch, says):
    write_intent(server, launch=launch)
    applied = run(server)["applied"]
    assert says in applied["refused"] and applied["exit"] is None
    assert calls(server) == [] and not (node_dir(server) / nc.FRAGMENT).exists()


def test_a_malformed_intent_file_runs_nothing_and_is_said(server):
    (node_dir(server) / nc.INTENT).write_text('{"id": 1, "state": "up", "rm": "-rf"}')
    applied = run(server)["applied"]
    assert "intent.json" in applied["refused"] and calls(server) == []


def test_a_relaunch_while_the_node_serves_is_refused_unless_forced(server, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_STATE", "running|0|0|2026-10-11T20:00:00Z")
    write_intent(server)
    applied = run(server, fetch=metrics(2, 1))["applied"]
    assert applied["refused"] == ("3 request(s) in flight on the node (running 2, waiting 1): not relaunched — "
                                  "send it again with force to cut them")
    assert calls(server) == []
    write_intent(server, id=2, force=True)
    applied = run(server, fetch=metrics(2, 1))["applied"]
    assert (applied["id"], applied["exit"], applied["refused"]) == (2, 0, "")


def test_an_idle_node_or_one_that_does_not_answer_is_relaunched(server, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_STATE", "running|0|0|2026-10-11T20:00:00Z")
    write_intent(server)
    assert run(server, fetch=metrics(0, 0))["applied"]["exit"] == 0

    def refused(url):
        raise ConnectionRefusedError(111, "Connection refused")
    write_intent(server, id=2)
    assert run(server, fetch=refused)["applied"]["exit"] == 0


def test_down_stops_the_node(server):
    write_intent(server, state="down", launch={})
    assert run(server)["applied"]["exit"] == 0
    assert calls(server)[0].endswith(" node-stop")


def test_a_failed_bring_up_reports_its_exit_code_and_stderr(server, monkeypatch):
    monkeypatch.setenv("FAKE_UP_EXIT", "1")
    monkeypatch.setenv("FAKE_UP_STDERR", "Error response from daemon: could not select device driver")
    write_intent(server)
    applied = run(server)["applied"]
    assert applied["exit"] == 1 and "could not select device driver" in applied["stderr"]


def test_node_env_can_carry_nothing_compose_would_interpolate_or_split(server, monkeypatch):
    from vllm_lb import fleet
    monkeypatch.setattr(fleet, "node_env", lambda *a, **k: ["EDGE_NODE_SERVED_NAME=x${HOME}", "EDGE_NODE_GPU=1"])
    write_intent(server)
    applied = run(server)["applied"]
    assert "cannot carry safely" in applied["refused"] and calls(server) == []
    for bad in ("EDGE_NODE_X=a b", "EDGE_NODE_X=a\nEDGE_NODE_GPU=0", "EDGE_NODE_X=$(id)", "EDGE_NODE_X='q'",
                "OTHER=1", "EDGE_NODE_X="):
        assert not node_applier.SAFE_LINE.fullmatch(bad), bad
        assert not node_applier.safe_line(bad), bad


def test_an_optional_launch_key_left_to_vllm_is_carried_empty_and_nothing_else_is(server):
    """The prefill chunk left to vLLM's own default is rendered EMPTY (fleet.OPTIONAL_NODE_ENV): node.env is read after
    the server file, so an empty line is what keeps a server file's own value from standing in for vLLM's default. A
    required key may never be empty — compose's `:?` would refuse it — so only the optional ones may."""
    write_intent(server, launch={"max_num_seqs": 2, "max_num_batched_tokens": None})
    applied = run(server)["applied"]
    assert (applied["exit"], applied["refused"]) == (0, "")
    lines = (node_dir(server) / nc.FRAGMENT).read_text().splitlines()
    assert "EDGE_NODE_MAX_NUM_BATCHED_TOKENS=" in lines
    write_intent(server, id=2, launch={"max_num_batched_tokens": 1024})
    run(server)
    lines = (node_dir(server) / nc.FRAGMENT).read_text().splitlines()
    assert "EDGE_NODE_MAX_NUM_BATCHED_TOKENS=1024" in lines
    assert node_applier.safe_line("EDGE_NODE_MAX_NUM_BATCHED_TOKENS=")
    assert not node_applier.safe_line("EDGE_NODE_MAX_MODEL_LEN=") and not node_applier.safe_line("EDGE_NODE_GPU=")



def test_the_pinned_pool_and_the_ram_tier_reach_node_env_and_their_absence_is_empty(server):
    """kv_cache_memory and kv_offload_ram_gib are OPTIONAL node lines too (fleet.OPTIONAL_NODE_ENV): empty when left to
    vLLM, the number when set — the relaunch the coordinator posts, on a box whose fleet bounds the tier."""
    from tests.test_fleet_local import RAMMED, RELAUNCH
    host_fleet_file(server).write_text(RAMMED)
    write_intent(server, launch={"max_num_seqs": 2})
    run(server)
    lines = (node_dir(server) / nc.FRAGMENT).read_text().splitlines()
    assert "EDGE_NODE_KV_CACHE_MEMORY=" in lines and "EDGE_NODE_KV_OFFLOAD_RAM_GIB=" in lines
    write_intent(server, id=2, launch=RELAUNCH)
    applied = run(server)["applied"]
    assert (applied["exit"], applied["refused"]) == (0, ""), applied
    lines = (node_dir(server) / nc.FRAGMENT).read_text().splitlines()
    assert "EDGE_NODE_KV_CACHE_MEMORY=8501810176" in lines and "EDGE_NODE_KV_OFFLOAD_RAM_GIB=32" in lines
    assert all(node_applier.safe_line(f"{k}=") for k in ("EDGE_NODE_KV_CACHE_MEMORY", "EDGE_NODE_KV_OFFLOAD_RAM_GIB"))
    write_intent(server, id=3, launch={"kv_offload_ram_gib": 33})
    assert "kv_offload_ram_max_gib 32" in run(server)["applied"]["refused"], "the host refuses past the bound too"

def test_the_kv_cache_dtype_an_intent_asks_is_checked_against_the_nodes_image_then_rendered(server):
    """kv_cache_dtype (vLLM --kv-cache-dtype) is read where max_num_seqs is — the intent's launch — and judged by the
    fleet against what the node's IMAGE accepts (vllm_lb/kv_cache_dtypes.json): nvfp4 on the CUDA build is
    rendered; on the ROCm build, whose CacheDType has no fp4, it is refused in the fleet's words and nothing runs."""
    from tests.test_fleet_local import DIGEST
    from tests.test_node_kv_dtype import CUDA, ROCM
    fragment = node_dir(server) / nc.FRAGMENT
    host_fleet_file(server).write_text(LOCAL.replace(DIGEST, CUDA))
    write_intent(server, launch={"max_num_seqs": 2})
    run(server)
    assert "EDGE_NODE_KV_CACHE_DTYPE=" in fragment.read_text().splitlines(), "absent: vLLM's own, carried empty"
    write_intent(server, id=2, launch={"kv_cache_dtype": "nvfp4"})
    applied = run(server)["applied"]
    assert (applied["exit"], applied["refused"]) == (0, ""), applied
    assert "EDGE_NODE_KV_CACHE_DTYPE=nvfp4" in fragment.read_text().splitlines()
    host_fleet_file(server).write_text(LOCAL.replace(DIGEST, ROCM))
    before = calls(server)
    write_intent(server, id=3, launch={"kv_cache_dtype": "nvfp4"})
    refused = run(server)["applied"]["refused"]
    assert "kv_cache_dtype" in refused and "no FP4 KV cache" in refused and calls(server) == before


def test_every_pass_is_a_heartbeat_with_the_containers_state_and_log(server, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_STATE", "restarting|1|7|2026-10-11T20:00:00Z")
    monkeypatch.setenv("FAKE_DOCKER_LOG", "ERROR torch.OutOfMemoryError: CUDA out of memory")
    report = run(server)
    assert report["applied"] is None, "no intent: nothing applied"
    assert report["container"] == {"status": "restarting", "exit_code": 1, "restarts": 7,
                                   "started_at": "2026-10-11T20:00:00Z"}
    assert "CUDA out of memory" in report["log"]
    monkeypatch.setenv("FAKE_DOCKER_STATE", "")
    assert run(server)["container"] is None and run(server)["log"] is None, "no container: nothing to read"


def test_a_log_tail_that_times_out_is_said_unavailable_and_the_pass_carries_on(server, monkeypatch):
    """`docker logs` past its timeout (a busy box, 2026-12-04: a node's install verify) is NOT the pass's failure: the
    report is written with the container's state, no log, and why there is none — never a TimeoutExpired that loses
    the whole pass and its heartbeat."""
    monkeypatch.setattr(node_applier, "DOCKER_TIMEOUT_S", 0.5)
    monkeypatch.setenv("FAKE_DOCKER_STATE", "running|0|0|2026-10-11T20:00:00Z")
    monkeypatch.setenv("FAKE_DOCKER_LOGS_HANG", "5")
    report = run(server)
    assert report["container"]["status"] == "running"
    assert report["log"] is None
    assert report["log_why"] == "docker logs did not answer within 0.5 s: no log tail this pass", report
    assert json.loads((node_dir(server) / nc.REPORT).read_text())["log_why"] == report["log_why"], "written as said"
    monkeypatch.delenv("FAKE_DOCKER_LOGS_HANG")
    assert run(server)["log_why"] == "", "read: no reason"


def test_the_pass_fails_loudly_only_when_it_cannot_read_its_own_inputs(server, capsys):
    assert node_applier.main(["--repo", str(server), "--env", str(server / "missing.env")]) == 1
    assert "missing.env" in capsys.readouterr().err
    assert node_applier.main(["--repo", str(server)]) == 0


# ── several clusters: the applier is run PER CLUSTER (`--cluster`), in that cluster's node dir ─────────────────────

GUI_UP_SH = """#!/usr/bin/env bash
here="$(cd "$(dirname "$0")" && pwd)"
printf 'ARGS %s\\n' "$*" >> "$here/up.calls"
"""


def test_a_named_cluster_is_applied_from_its_own_node_dir_and_up_is_handed_its_node_env(server):
    """A fleet of several: the gui node's intent is lb/state/servers/gui/node/intent.json (node_control.state_path_for,
    the LB's own rule); the pass renders into THAT dir's node.env, hands it to up.sh by name, and reports there — the
    one-cluster dir is never read or written."""
    from tests.fleet_files import PARALLEL
    host_fleet_file(server).write_text(PARALLEL)
    (server / "deploy" / "standalone" / "up.sh").write_text(GUI_UP_SH)
    mine = server / "lb" / "state" / "servers" / "gui" / nc.NODE_DIR
    mine.mkdir(parents=True)
    doc = {"id": 7, "at": 1_791_742_000.0, "state": "up", "force": False, "launch": {}}
    (mine / nc.INTENT).write_text(json.dumps(doc))
    report = run(server, cluster="gui")
    assert report["applied"]["id"] == 7 and report["applied"]["exit"] == 0, report["applied"]
    assert calls(server) == [f"ARGS --env {server / 'deploy/standalone/.env'} --node-env {mine / nc.FRAGMENT} node"]
    assert (mine / nc.FRAGMENT).read_text().startswith("EDGE_NODE_IMAGE=")
    assert json.loads((mine / nc.REPORT).read_text())["applied"]["id"] == 7
    assert not (server / "lb" / "state" / nc.NODE_DIR).exists(), "no root node dir: every server's is its own"
    assert run(server)["applied"]["id"] == 7 and len(calls(server)) == 1, "the fleet's one local node: the same dir"


def test_node_dir_prints_the_clusters_node_dir_for_the_installer(server, capsys):
    """The installer asks the applier where a cluster's intent lives (`--node-dir`) — the LB's rule, never re-derived
    in shell — to render the .path unit's watch and check the dir is writable."""
    from tests.fleet_files import PARALLEL
    host_fleet_file(server).write_text(PARALLEL)
    assert node_applier.main(["--repo", str(server), "--cluster", "gui", "--node-dir"]) == 0
    assert capsys.readouterr().out.strip() == str(server / "lb" / "state" / "servers" / "gui" / nc.NODE_DIR)
    assert not (server / "deploy" / "standalone" / "up.calls").exists(), "--node-dir runs no pass"
    assert node_applier.main(["--repo", str(server), "--cluster", "pair", "--node-dir"]) == 1
    assert "pair" in capsys.readouterr().err


def test_the_applier_refuses_a_state_dir_still_under_its_old_name(server, capsys):
    """`lb/state/clusters/` left from before: the applier neither reads it nor starts on an empty `servers/` — it
    exits 1 naming the move, the gateway's own words (node_control.state_path_for)."""
    from tests.fleet_files import PARALLEL
    host_fleet_file(server).write_text(PARALLEL)
    old = server / "lb" / "state" / "clusters"
    shutil.rmtree(server / "lb" / "state" / "servers")   # the fixture's own server dir: only clusters/ is there
    (old / "gui" / nc.NODE_DIR).mkdir(parents=True)
    assert node_applier.main(["--repo", str(server), "--cluster", "gui", "--node-dir"]) == 1
    said = capsys.readouterr().err
    assert f"mv {old} {server / 'lb' / 'state' / 'servers'}" in said, said
    assert node_applier.main(["--repo", str(server), "--cluster", "gui"]) == 1
    assert not (server / "deploy" / "standalone" / "up.calls").exists(), "nothing was applied"
    # BOTH DIRECTORIES THERE: no `mv` (it would nest the old one inside the new) — what is there and what to do
    (server / "lb" / "state" / "servers").mkdir()
    capsys.readouterr()                                # what the passes above said
    assert node_applier.main(["--repo", str(server), "--cluster", "gui"]) == 1
    said = capsys.readouterr().err
    assert (f"{server / 'lb' / 'state'} holds both clusters/ and servers/: move each server's directory from "
            "clusters/<n>/ into servers/<n>/ (or remove clusters/ if servers/ is current) — this gateway reads only "
            "servers/") in said, said
    assert "mv " not in said
    assert not (server / "deploy" / "standalone" / "up.calls").exists(), "nothing was applied"


def test_a_node_on_another_box_is_driven_through_that_boxs_docker(server, tmp_path):
    """EDGE_NODE_DOCKER_HOST in the server file (a node whose box is not the applier's, e.g. ssh://user@host): every
    docker call of the pass — up.sh's and the applier's own inspect and logs — goes to that daemon."""
    seen = tmp_path / "docker.hosts"
    (tmp_path / "bin" / "docker").write_text(DOCKER.replace("import os, sys\n", "import os, sys\nopen(%r, 'a').write("
                                                            "os.environ.get('DOCKER_HOST', '-') + '\\n')\n" % str(seen)))
    (server / "deploy" / "standalone" / "up.sh").write_text(UP_SH.replace(
        'exit "${FAKE_UP_EXIT:-0}"', 'echo "UPSH_DOCKER_HOST=${DOCKER_HOST:--}" >> "$here/up.calls"\nexit "${FAKE_UP_EXIT:-0}"'))
    env = server / "deploy" / "standalone" / ".env"
    env.write_text(env.read_text() + "EDGE_NODE_DOCKER_HOST=ssh://operator@node-2\n")
    write_intent(server)
    run(server)
    assert "UPSH_DOCKER_HOST=ssh://operator@node-2" in calls(server)
    hosts = seen.read_text().split()
    assert hosts and set(hosts) == {"ssh://operator@node-2"}
    assert "DOCKER_HOST" not in os.environ, "the pass names the daemon per call, never for the process"


def test_a_one_server_fleets_node_dir_is_under_servers_its_name(server, capsys):
    """One server or several, the applier's node dir is the LB's: lb/state/servers/<name>/node."""
    assert node_applier.main(["--repo", str(server), "--node-dir"]) == 0
    assert capsys.readouterr().out.strip() == str(server / "lb" / "state" / "servers" / "node" / nc.NODE_DIR)


def test_the_applier_refuses_a_legacy_root_node_dir_naming_the_move(server, capsys):
    """lb/state/node is the one-server layout before 2026-12-03: the applier neither reads it nor starts fresh beside
    it — it exits 1 naming the mkdir + mv, the gateway's own words (node_control.state_path_for)."""
    write_intent(server)
    legacy = server / "lb" / "state" / nc.NODE_DIR
    node_dir(server).rename(legacy)                      # the fixture's node dir, where the old layout kept it
    assert node_applier.main(["--repo", str(server), "--node-dir"]) == 1
    said = capsys.readouterr().err
    new = server / "lb" / "state" / "servers" / "node"
    assert f"mkdir -p {new} && mv {legacy} {new / nc.NODE_DIR}" in said, said
    assert node_applier.main(["--repo", str(server)]) == 1
    assert calls(server) == [], "nothing was applied"


def test_a_fleet_file_still_at_its_old_place_is_refused_naming_the_move(tmp_path):
    """Since 2026-12-03 the gateway WRITES the fleet file and needs its directory mounted, so it lives at
    lb/fleet/fleet.yml. A checkout that still has lb/fleet.yml is refused with the command that moves it — never read
    from there (a second, stale copy), and never both."""
    from vllm_lb.node_applier import fleet_file
    (tmp_path / "lb").mkdir()
    (tmp_path / "lb" / "fleet.yml").write_text(LOCAL)
    with pytest.raises(ValueError, match="mkdir -p lb/fleet && mv lb/fleet.yml lb/fleet/fleet.yml"):
        fleet_file(tmp_path)
    host_fleet_file(tmp_path).write_text(LOCAL)
    with pytest.raises(ValueError, match="both exist"):
        fleet_file(tmp_path)
    (tmp_path / "lb" / "fleet.yml").unlink()
    assert fleet_file(tmp_path) == tmp_path / "lb" / "fleet" / "fleet.yml"


# ── the crash guard (2026-12-04: two TensorFold nodes refused their start 56 and 53 times under docker's restart) ─────
#
# The security review of 2026-12-04: it must never stop a HEALTHY node — only a container docker is restarting (or one
# that exited non-zero), only on restarts and log lines since its intent was applied, and only on a line of the
# engine's own refusal class (TensorFold's `tensorfold: …` fatal line, an exception line) — a repeated request echo
# never counts.

REFUSAL = ("tensorfold: CUDA startup memory budget cannot fit requested context 131072; estimated largest fitting "
           "prompt-plus-reply window: 0 tokens across the ranks.")
ECHO = 'INFO:     127.0.0.1:51234 - "POST /v1/chat/completions HTTP/1.1" 200 OK'


def tf_intent(repo):
    """The LOCAL fleet's node runs vLLM; the guard reads the engine off node.env, so the test names TensorFold there."""
    write_intent(repo)


def crash_loop(monkeypatch, restarts: int, lines: int, line: str = REFUSAL, status: str = "restarting|1"):
    monkeypatch.setenv("FAKE_DOCKER_STATE", f"{status}|{restarts}|2026-12-04T14:46:47Z")
    monkeypatch.setenv("FAKE_DOCKER_LOG", "\n".join(["[tensorfold] loading Qwen/Qwen3.8-27B", line] * lines))


def stops(repo: Path) -> list[str]:
    path = repo.parent / "bin" / "docker.stops"
    return path.read_text().splitlines() if path.exists() else []


def applied_tf(server, monkeypatch):
    """An intent applied at 0 restarts, its node.env naming TensorFold (the engine whose refusal class is read)."""
    monkeypatch.setenv("FAKE_DOCKER_STATE", "running|0|0|2026-12-04T14:46:42Z")
    write_intent(server)
    run(server, fetch=metrics(0, 0))
    env = node_dir(server) / nc.FRAGMENT
    env.write_text(env.read_text().replace("EDGE_NODE_ENGINE=vllm", "EDGE_NODE_ENGINE=tensorfold"))


def test_the_crash_restarts_bound_reaches_node_env(server):
    write_intent(server)
    run(server, fetch=metrics(0, 0))
    assert "EDGE_NODE_CRASH_RESTARTS=5" in (node_dir(server) / nc.FRAGMENT).read_text()


def test_a_node_refusing_its_start_the_same_way_n_times_is_stopped_and_reported_failed_with_the_line(server, monkeypatch):
    applied_tf(server, monkeypatch)
    crash_loop(monkeypatch, restarts=5, lines=6)
    report = run(server, fetch=metrics(0, 0))
    assert stops(server) == ["node-test"], "the applier stopped the container: docker restarts it no more"
    assert report["applied"]["gave_up"] == {"restarts": 5, "line": REFUSAL}
    again = run(server, fetch=metrics(0, 0))
    assert again["applied"]["gave_up"] == {"restarts": 5, "line": REFUSAL}, "kept until a new intent"
    assert stops(server) == ["node-test"], "stopped once"


def test_fewer_restarts_than_the_bound_are_left_to_docker(server, monkeypatch):
    applied_tf(server, monkeypatch)
    crash_loop(monkeypatch, restarts=4, lines=6)
    assert "gave_up" not in run(server, fetch=metrics(0, 0))["applied"] and stops(server) == []


def test_restarts_that_end_differently_are_not_one_refusal(server, monkeypatch):
    applied_tf(server, monkeypatch)
    monkeypatch.setenv("FAKE_DOCKER_STATE", "restarting|1|5|2026-12-04T14:46:47Z")
    monkeypatch.setenv("FAKE_DOCKER_LOG", "\n".join(f"tensorfold: error number {i}" for i in range(6)))
    assert "gave_up" not in run(server, fetch=metrics(0, 0))["applied"] and stops(server) == []


def test_a_running_node_is_never_stopped_whatever_its_log_repeats(server, monkeypatch):
    """A HEALTHY node: running, its RestartCount grown by an earlier blip, its log a request echo repeated — and even
    a refusal-class line repeated: a container that is up is never the guard's."""
    applied_tf(server, monkeypatch)
    crash_loop(monkeypatch, restarts=9, lines=50, line=ECHO, status="running|0")
    assert "gave_up" not in run(server, fetch=metrics(0, 0))["applied"]
    crash_loop(monkeypatch, restarts=9, lines=50, status="running|0")
    assert "gave_up" not in run(server, fetch=metrics(0, 0))["applied"] and stops(server) == []


def test_a_repeated_line_that_is_no_refusal_never_stops_a_restarting_node(server, monkeypatch):
    applied_tf(server, monkeypatch)
    crash_loop(monkeypatch, restarts=9, lines=20, line=ECHO)
    assert "gave_up" not in run(server, fetch=metrics(0, 0))["applied"] and stops(server) == []


def test_an_exited_zero_container_is_not_a_crash(server, monkeypatch):
    applied_tf(server, monkeypatch)
    crash_loop(monkeypatch, restarts=9, lines=20, status="exited|0")
    assert "gave_up" not in run(server, fetch=metrics(0, 0))["applied"] and stops(server) == []


def test_an_exited_nonzero_container_that_refused_is_one(server, monkeypatch):
    applied_tf(server, monkeypatch)
    crash_loop(monkeypatch, restarts=5, lines=6, status="exited|1")
    assert run(server, fetch=metrics(0, 0))["applied"]["gave_up"]["line"] == REFUSAL


def test_only_lines_since_the_intent_was_applied_count(server, monkeypatch):
    """The tail holds 6 refusals, but 4 were logged BEFORE this intent was applied (an earlier attempt's): docker logs
    --since <done_at> keeps 2, under the bound — no give-up. The fake docker filters by each line's logged time."""
    applied_tf(server, monkeypatch)
    monkeypatch.setenv("FAKE_DOCKER_STATE", "restarting|1|5|2026-12-04T14:46:47Z")
    old, new = ["@1000 " + REFUSAL] * 4, ["@9999999999 " + REFUSAL] * 2
    monkeypatch.setenv("FAKE_DOCKER_LOG", "\n".join(old + new))
    assert "gave_up" not in run(server, fetch=metrics(0, 0))["applied"] and stops(server) == []


@pytest.mark.parametrize("current", [[], [ECHO]])
def test_the_current_start_is_the_lines_since_its_started_at(server, monkeypatch, current):
    """5 refusals were logged since the intent, all by EARLIER attempts; the CURRENT start (since its StartedAt) has
    printed nothing yet, or only a request echo: no give-up — the attempt docker is on has not refused."""
    applied_tf(server, monkeypatch)
    started = 9_000_000_000
    monkeypatch.setenv("FAKE_DOCKER_STATE", f"restarting|1|5|{started}")
    lines = [f"@{started - 10} " + REFUSAL] * 5 + [f"@{started + 1} " + ln for ln in current]
    monkeypatch.setenv("FAKE_DOCKER_LOG", "\n".join(lines))
    assert "gave_up" not in run(server, fetch=metrics(0, 0))["applied"] and stops(server) == []


def test_an_exception_line_is_a_refusal_for_any_engine(server, monkeypatch):
    applied_tf(server, monkeypatch)
    oom = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"
    crash_loop(monkeypatch, restarts=5, lines=6, line=oom)
    assert run(server, fetch=metrics(0, 0))["applied"]["gave_up"]["line"] == oom


@pytest.mark.parametrize("value", ["5", "05"])
def test_the_bound_is_read_as_digits_only(server, value):
    from vllm_lb.node_applier import _crash_restarts
    d = node_dir(server)
    (d / nc.FRAGMENT).write_text(f"EDGE_NODE_CRASH_RESTARTS={value}\n")
    assert _crash_restarts(d) == 5


@pytest.mark.parametrize("value", ["٥", "5 ", "+5", "0", ""])
def test_a_bound_that_is_no_plain_positive_number_is_none(server, value):
    from vllm_lb.node_applier import _crash_restarts
    d = node_dir(server)
    (d / nc.FRAGMENT).write_text(f"EDGE_NODE_CRASH_RESTARTS={value}\n")
    assert _crash_restarts(d) is None


def test_a_new_intent_clears_the_guard(server, monkeypatch):
    applied_tf(server, monkeypatch)
    crash_loop(monkeypatch, restarts=5, lines=6)
    run(server, fetch=metrics(0, 0))
    monkeypatch.setenv("FAKE_DOCKER_STATE", "exited|1|5|2026-12-04T14:46:47Z")
    write_intent(server, id=2, at=1_791_742_100.0)
    assert "gave_up" not in run(server, fetch=metrics(0, 0))["applied"]


def test_the_review_probe_a_running_container_answering_health_is_never_stopped(server, monkeypatch):
    """The probe of 2026-12-04's review: running, 5 restarts since the intent, a later StartedAt, 50 x a health-check line."""
    applied_tf(server, monkeypatch)
    monkeypatch.setenv("FAKE_DOCKER_STATE", "running|0|5|2026-12-04T15:10:00Z")
    monkeypatch.setenv("FAKE_DOCKER_LOG", "\n".join(['INFO:     127.0.0.1:40000 - "GET /health HTTP/1.1" 200 OK'] * 50))
    assert "gave_up" not in run(server, fetch=metrics(0, 0))["applied"] and stops(server) == []


def test_a_dead_container_that_refused_is_one(server, monkeypatch):
    applied_tf(server, monkeypatch)
    crash_loop(monkeypatch, restarts=5, lines=6, status="dead|1")
    assert run(server, fetch=metrics(0, 0))["applied"]["gave_up"]["line"] == REFUSAL


def test_a_node_env_without_the_bound_is_said_in_the_report_naming_the_key(server, monkeypatch):
    """Never a guard silently off: a node.env rendered without EDGE_NODE_CRASH_RESTARTS (before the guard, or by
    hand) is said on the applied intent, naming the key and where it comes from."""
    applied_tf(server, monkeypatch)
    env = node_dir(server) / nc.FRAGMENT
    env.write_text("\n".join(ln for ln in env.read_text().splitlines() if not ln.startswith("EDGE_NODE_CRASH_RESTARTS")))
    crash_loop(monkeypatch, restarts=9, lines=20)
    applied = run(server, fetch=metrics(0, 0))["applied"]
    assert "gave_up" not in applied and stops(server) == []
    assert "EDGE_NODE_CRASH_RESTARTS" in applied["crash_guard"] and "node_limits.crash_restarts" in applied["crash_guard"]


@pytest.mark.parametrize("status, code", [("running", 0), ("exited", 0), ("created", 0), ("paused", 0)])
def test_crash_guard_itself_never_judges_a_container_that_is_not_crashing(status, code):
    """The guard's own rule, not only its caller's filter: a refusal repeated 9 times in a container that is up (or
    exited 0) is no crash."""
    import re
    from vllm_lb.node_applier import crash_guard
    tail = "\n".join([REFUSAL] * 9)
    container = {"status": status, "exit_code": code, "restarts": 9, "started_at": "2026-12-04T15:10:00Z"}
    assert crash_guard({"restarts_at_apply": 0}, container, tail, REFUSAL, 5, re.compile(r"^tensorfold: ")) is None


def test_log_since_past_dockers_timeout_is_no_log_not_a_crashed_pass():
    """The crash guard's `docker logs --since` on a busy box times out as log_tail's does: None (judge nothing this
    pass), never a TimeoutExpired out of the pass — the merge of the log timeout (local) and the guard (#755)."""
    import subprocess as sp

    class Busy:
        def docker(self, *a, **k):
            raise sp.TimeoutExpired(a, 1)

    assert node_applier.log_since("node", Busy(), "1796400000.000") is None
