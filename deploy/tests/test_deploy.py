"""The deploy scripts and the cross-service config name no deployment (DEP-15, 17, 18, 21, 22, 27).

Stdlib only, so the harness runs in a bare python image with the whole checkout mounted:

    docker run --rm -v <checkout>:/repo -w /repo python:3.12-slim \
        python -m unittest discover -s deploy/tests -v

Shell scripts are run for real, with `env -i` and a fake `ssh` on PATH that records its argv and
changes nothing, so a test can prove which host a script would have dialled.
"""
from __future__ import annotations

import json
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEPLOY = REPO / "deploy"
#: THE SIGNED-IN EDGE: gate/ (built against a private sign-in client) and the files that exist only to wire it —
#: the pair fleet's edge vhost, the standalone doors (compose + nginx template) and their route tests. The public
#: release ships none of them (PUBLISHING.md drops EDGE_FILES, deploy/standalone/.env.edge.example — the door lines of
#: a server file — among them; deploy/standalone/.env.example ships whole), so each check of them here is conditional on gate/ being present, and a tree must carry
#: all of them or none.
EDGE_FILES = ("gate", "deploy/nginx-edge-vllm.example.conf", "deploy/standalone/docker-compose.yml",
              "deploy/standalone/nginx.conf.template", "deploy/standalone/.env.edge.example",
              "deploy/tests/test_api_key_route.py",
              "deploy/tests/test_kill_route.py", "deploy/tests/test_no_inference_online.py",
              "deploy/tests/test_role_route.py")
GATE = (REPO / "gate").is_dir()
needs_gate = unittest.skipUnless(GATE, "gate/ is not in this tree (PUBLISHING.md drops the signed-in edge from the release)")
#: THE CHAT FRONT-END: chat/ is its own project (catflops_chat; operator decision, 2026-10-29) and the release ships
#: none of it — nor the files that exist only to deploy, vendor into or front it. PUBLISHING.md drops CHAT_FILES, so
#: each check of them here is conditional on chat/ being present, and a tree must carry all of them or none. Any
#: OpenAI- or Anthropic-compatible client works against the LB; the shipped docs name no chat service. An entry may be
#: a glob (`*`): the chat's vendoring script is named by its shape, so this shipped file spells no sibling project.
CHAT_FILES = ("chat", "deploy/chat-redeploy.sh", "deploy/vendor-*.sh", "deploy/code-sessions",
              "deploy/standalone/chat.override.yml", "deploy/frpc.chat.toml", "deploy/nginx-edge-chat.example.conf",
              "deploy/nginx-edge-chat-vhost.example.conf", "deploy/nginx-edge-chat-retire.example.conf",
              "deploy/tests/test_share_route.py")
CHAT = (REPO / "chat").is_dir()
needs_chat = unittest.skipUnless(CHAT, "chat/ is not in this tree (PUBLISHING.md drops the chat front-end from the "
                                       "release: it is its own project, catflops_chat)")
#: What a shipped doc may not say about a chat service: its directory and package, its container, its port, its
#: sign-in settings and what it vendors. `/v1/chat/completions` (the API) and the dashboard's own CHAT_MODEL are not it.
#: (What it vendors is a sibling project's name: the shared word list's, hunted by the tree guard below.)
CHAT_WORDS = re.compile(r"(?<![\w/])chat/|vllm_chat|vllm-chat|:8011\b|CHAT_AUTH|CHAT_PUBLIC_URL|code_collector")


def _text(rel: str) -> str:
    return (REPO / rel).read_text()


def _code_lines(rel: str) -> list[str]:
    """A file's lines minus comments: shell `#...` and TOML/YAML `#...` lines."""
    return [ln for ln in _text(rel).splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def scratch(case: unittest.TestCase) -> Path:
    """A temp directory that lives until the test ENDS, so assertions may read what it recorded."""
    return Path(case.enterContext(tempfile.TemporaryDirectory()))


class FakeSsh:
    """A stand-in `ssh` on PATH: logs its argv one line per call and exits with `rc`."""

    def __init__(self, tmp: Path, rc: int = 0):
        self.bin = tmp / "bin"
        self.bin.mkdir()
        self.log = tmp / "ssh.log"
        script = self.bin / "ssh"
        script.write_text(
            "#!/bin/sh\n"
            f"printf '%s\\n' \"$*\" >> '{self.log}'\n"
            f"exit {rc}\n")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []


def run_script(rel: str, args=(), env=None, *, ssh: FakeSsh | None = None):
    """Run a repo script under `env -i`, with only what the test names in its environment."""
    clean = {"PATH": (f"{ssh.bin}:" if ssh else "") + "/usr/local/bin:/usr/bin:/bin", "HOME": "/home/tester"}
    clean.update(env or {})
    return subprocess.run(["bash", str(REPO / rel), *args], env=clean, capture_output=True,
                          text=True, timeout=60)


class BenchQueueUnit(unittest.TestCase):
    """DEP-15: the systemd user unit is rendered from a template with the checkout and $HOME."""

    def test_the_unit_renders_with_this_checkout_and_this_home(self):
        r = run_script("deploy/install-bench-queue-runner.sh", ["--render"],
                       {"LB_CLUSTER_URL": "http://head.test:8100"})
        self.assertEqual(r.returncode, 0, r.stderr)
        unit = r.stdout
        self.assertIn(f"ExecStart=/usr/bin/python3 {REPO}/lb/bench_queue_runner.py", unit)
        self.assertIn("Environment=PATH=/home/tester/.local/bin:", unit)
        self.assertIn("Environment=LB_CLUSTER_URL=http://head.test:8100", unit)
        self.assertIn(f"Documentation=file://{REPO}/lb/bench_queue_runner.py", unit)
        self.assertNotIn("@", unit, "every placeholder must be substituted")

    def test_the_rendered_unit_names_no_operator_path(self):
        r = run_script("deploy/install-bench-queue-runner.sh", ["--render"],
                       {"LB_CLUSTER_URL": "http://head.test:8100"})
        self.assertNotIn("/home/user", r.stdout)

    def test_the_unit_is_not_rendered_without_the_head_engine(self):
        r = run_script("deploy/install-bench-queue-runner.sh", ["--render"])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("LB_CLUSTER_URL", r.stderr)
        self.assertEqual(r.stdout, "")

    def test_the_template_is_the_only_unit_source(self):
        self.assertFalse((DEPLOY / "vllm-bench-queue-runner.service").exists(),
                         "the operator-path unit must not be committed next to its template")
        self.assertTrue((DEPLOY / "vllm-bench-queue-runner.service.in").is_file())


class NfsHealerInstaller(unittest.TestCase):
    """DEP-17: the HARDEN script is a required variable, and boxes come from arguments only."""

    def test_it_refuses_to_run_without_HARDEN_naming_the_variable(self):
        ssh = FakeSsh(scratch(self))
        r = run_script("deploy/install-nfs-healer.sh", ["--check", "box-a"], ssh=ssh)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("HARDEN", r.stderr)
        self.assertEqual(ssh.calls(), [], "nothing may be dialled before the guard passes")

    def test_it_takes_no_default_box_list(self):
        tmp = scratch(self)
        harden = tmp / "harden.sh"
        harden.write_text("#!/bin/sh\n")
        ssh = FakeSsh(tmp)
        r = run_script("deploy/install-nfs-healer.sh", ["--check"], {"HARDEN": str(harden)}, ssh=ssh)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("box", r.stderr.lower())
        self.assertEqual(ssh.calls(), [], "no box named means no box dialled, never box-a box-b")


class SeedSidecar(unittest.TestCase):
    """DEP-18: the model directory is required and the box is the argument — never an operator default or alias."""

    def _run(self, args, env, rc=0):
        ssh = FakeSsh(scratch(self), rc=rc)
        r = run_script("seed-broker-sidecar.sh", args, env, ssh=ssh)
        return r, ssh.calls()

    def test_the_model_dir_is_required(self):
        r, calls = self._run(["gpu-box"], {})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("MODEL_DIR", r.stderr)
        self.assertEqual(calls, [])

    def test_the_box_is_required_and_never_defaulted(self):
        r, calls = self._run([], {"MODEL_DIR": "/models-here"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("ssh-host", r.stderr)
        self.assertEqual(calls, [])

    def test_the_named_box_is_the_host_dialled(self):
        r, calls = self._run(["my-second-box"], {"MODEL_DIR": "/models-here"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(calls, "the seed must dial the named host")
        self.assertTrue(all(c.split()[1] == "my-second-box" for c in calls), calls)
        self.assertTrue(any("/models-here:/models:ro" in c for c in calls), calls)

    def test_no_operator_alias_or_mount_is_left_in_the_script(self):
        code = "\n".join(_code_lines("seed-broker-sidecar.sh"))
        self.assertNotIn("_SSH_HOST", code, "a per-box alias variable is a hardcoded fleet")
        self.assertNotIn("/srv/models", code)
        self.assertEqual(_deployment_words(code), set())


class FrpcServerAddress(unittest.TestCase):
    """DEP-22: the frps host is an environment variable in every frpc config and every frpc service."""

    CONFIGS = ("frpc/frpc.toml", "power/frpc.toml", "deploy/frpc.vllm.toml") + (
        ("deploy/frpc.chat.toml",) if CHAT else ()) + (("gate/frpc.toml",) if GATE else ())
    #: compose file -> the frpc service's container_name, so the test finds its block
    SERVICES = {"dashboard/docker-compose.yml": "vllm-frpc",
                "power/docker-compose.yml": "vllm-power-frpc",
                **({"chat/docker-compose.yml": "vllm-chat-frpc"} if CHAT else {}),
                **({"gate/docker-compose.yml": "vllm-gate-frpc"} if GATE else {})}

    def test_no_frpc_config_names_the_frps_host(self):
        for rel in self.CONFIGS:
            with self.subTest(config=rel):
                lines = _code_lines(rel)
                self.assertFalse(any("frps.example.com" in ln for ln in lines), rel)
                self.assertTrue(any('serverAddr = "{{ .Envs.FRP_SERVER }}"' in ln for ln in lines), rel)

    def test_every_frpc_service_gets_FRP_SERVER_from_the_root_env_without_failing_its_project(self):
        """chat/ and dashboard/ interpolate it (`:-`, so a stranger without frp still brings the app up);
        gate/ and power/ hand the root .env to their frpc whole, as an OPTIONAL env_file."""
        for rel, name in self.SERVICES.items():
            with self.subTest(compose=rel):
                # the service's own block runs from its container_name to the next service key
                block = _text(rel).split(f"container_name: {name}", 1)[1]
                block = re.split(r"\n  [A-Za-z0-9_-]+:\n", block, maxsplit=1)[0]
                if rel.startswith(("chat/", "dashboard/")):
                    self.assertIn("FRP_SERVER=${FRP_SERVER:-}", block, rel)
                else:
                    self.assertRegex(block, r"env_file:[^\n]*\n\s*- path: \.\./\.env[^\n]*\n\s*required: false", rel)
                self.assertNotIn("${FRP_SERVER:?", block, rel)


class ServiceComposeOrigins(unittest.TestCase):
    """DEP-21 and DEP-29: a public origin comes from the environment, never a literal, and an unset one
    REFUSES (the gate and vllm-power at boot, the chat's sign-in); the time zone is neutral."""

    @needs_gate
    def test_the_gate_origins_come_from_gate_env(self):
        text = _text("gate/docker-compose.yml")
        self.assertIn('VLLM_GATE_AUTH_ISSUER: "${VLLM_GATE_AUTH_ISSUER:-}"', text)
        self.assertIn('VLLM_GATE_ORIGIN: "${VLLM_GATE_ORIGIN:-}"', text)
        self.assertNotIn("https://auth.example.com", text)
        self.assertNotIn("https://vllm.example.com", text)

    def test_the_power_origin_and_inventory_come_from_power_env(self):
        text = _text("power/docker-compose.yml")
        self.assertIn('POWER_ORIGINS: "${POWER_ORIGINS:-}"', text)
        self.assertIn('POWER_BOXES: "${POWER_BOXES:-}"', text)
        self.assertNotIn("vllm.example.com", text)

    @needs_chat
    def test_the_chat_origin_comes_from_the_root_env_and_the_zone_is_neutral(self):
        text = _text("chat/docker-compose.yml")
        self.assertIn('CHAT_PUBLIC_URL: "${CHAT_PUBLIC_URL:-}"', text)
        self.assertIn('TZ: "${CHAT_TZ:-UTC}"', text)
        # comments may name the operator's setup; the executable lines may not
        code = "\n".join(_code_lines("chat/docker-compose.yml"))
        self.assertNotIn("chat.example.com", code)
        self.assertNotIn("Europe/Warsaw", code)

    @needs_chat
    def test_the_chats_gateway_panel_comes_from_the_root_env(self):
        """The load meter's link (CHAT_GATEWAY_URL) is each deployment's own gateway; empty = no link."""
        self.assertIn('CHAT_GATEWAY_URL: "${CHAT_GATEWAY_URL:-}"', _text("chat/docker-compose.yml"))
        code = "\n".join(_code_lines("chat/docker-compose.yml"))
        self.assertNotIn("vllm.example.com", code)
        self.assertEqual(_deployment_words(code), set())


class StageModelSearch(unittest.TestCase):
    """DEP-27: where checkpoints live comes from MODELS_DIR / MODELS_SEARCH_DIRS — deploy/models-env.sh reads the
    environment, else lb/.env — never a literal list and never a guessed folder (operator, 2026-10-09: "models dir
    also should be in .env defined, we use HDD for that"). The LB reads the same MODELS_SEARCH_DIRS."""

    #: Every script that names a model folder, the box-side launchers included since the operator decided
    #: nothing is hardcoded: launch-pair.sh sends them the list, and they refuse without one.
    SCRIPTS = ("deploy/models-env.sh", "deploy/stage-checkpoint.sh",
               "deploy/sglang-27b-tp2/stage-dflash2-draft.sh", "deploy/dflash2-27b-tp2/stage-hf-model.sh",
               "deploy/dflash2-27b-tp2/rank.sh", "deploy/sglang-27b-tp2/sglang-rank")
    #: The checkout's own lb/.env must not answer for a test.
    NO_FILE = {"MODELS_ENV_FILE": "/nonexistent/lb.env"}
    STAGE = "deploy/stage-checkpoint.sh"
    MODEL = ("glm-5.3-flash-nvfp4", "weights")

    def test_no_script_carries_a_literal_model_folder(self):
        for rel in self.SCRIPTS:
            with self.subTest(script=rel):
                code = "\n".join(_code_lines(rel))
                self.assertNotIn("/mnt/box-a-models", code)
                self.assertNotIn("/srv/models", code)

    def test_staging_refuses_without_either_setting_and_dials_nothing(self):
        for missing in ("MODELS_DIR", "MODELS_SEARCH_DIRS"):
            with self.subTest(missing=missing):
                tmp = scratch(self)
                ssh = FakeSsh(tmp)
                env = {**self.NO_FILE, "MODELS_DIR": str(tmp), "MODELS_SEARCH_DIRS": "/y"}
                del env[missing]
                r = run_script(self.STAGE, ["stage", *self.MODEL, "head-box", "/store"], env, ssh=ssh)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(missing, r.stderr)
                self.assertEqual(ssh.calls(), [])

    def test_the_settings_come_from_lb_env_when_not_exported(self):
        tmp = scratch(self)
        ssh = FakeSsh(tmp)
        env_file = tmp / "lb.env"
        env_file.write_text('OTHER=1\nMODELS_DIR="/from-the-file/models"\nMODELS_SEARCH_DIRS=/y\n')
        r = run_script(self.STAGE, ["stage", *self.MODEL, "head-box", "/store"], {"MODELS_ENV_FILE": str(env_file)},
                       ssh=ssh)
        # the download is read from where the file says (nothing is there, so push refuses it before dialling)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("/from-the-file/models/hub/models--RedHatAI--GLM-5.3-Flash-NVFP4/snapshots/", r.stdout)
        self.assertIn("has no .verified: fetch it first", r.stdout)
        self.assertEqual(ssh.calls(), [])


class StageCheckpoint(unittest.TestCase):
    """ONE staging script for every checkpoint (operator 2026-10-20, GLM-5.3-Flash: "keep code DRY"), and it is the
    gateway's own fetcher run by hand (lb/cluster/fetch-checkpoint): WHICH checkpoint is a library model's `sources`
    entry in lb/vllm_lb/library/models.json, never a pin restated in a per-model wrapper; WHERE it lands is the
    standard layout `hub/models--<org>--<name>/snapshots/<rev>` under MODELS_DIR, then under the box's store."""

    SCRIPT = "deploy/stage-checkpoint.sh"
    ENV = {"MODELS_ENV_FILE": "/nonexistent/lb.env", "MODELS_SEARCH_DIRS": "/y"}
    REL = "hub/models--RedHatAI--GLM-5.3-Flash-NVFP4/snapshots/"

    @staticmethod
    def source(model: str, role: str) -> dict:
        rows = {m["id"]: m for m in json.loads((REPO / "lb/vllm_lb/library/models.json").read_text())["models"]}
        return rows[model]["sources"][role]

    def test_fetch_downloads_the_library_source_into_the_standard_layout(self):
        sys.path.insert(0, str(REPO / "lb" / "tests" / "demo"))
        from fake_hub import FakeHub
        src = self.source("glm-5.3-flash-nvfp4", "weights")
        hub = FakeHub(src["repo"], src["revision"])
        self.addCleanup(hub.close)
        tmp = scratch(self)
        r = run_script(self.SCRIPT, ["fetch", "glm-5.3-flash-nvfp4", "weights"],
                       {**self.ENV, "MODELS_DIR": str(tmp), "HF_ENDPOINT": hub.url})
        self.assertEqual(r.returncode, 0, r.stderr)
        dest = tmp / f"{self.REL}{src['revision']}"
        self.assertTrue((dest / ".verified").is_file(), r.stdout)
        self.assertEqual(json.loads(r.stdout.splitlines()[-1])["state"], "fetched")
        self.assertEqual(set(hub.repos_fetched), {src["repo"]})

    def test_stage_streams_the_download_into_the_boxs_store_at_the_same_layout(self):
        """`stage` is fetch-checkpoint `push` over this host's ssh: the box is sent the bytes (its command names only
        `receive --dest <its store>`, never the download's path) and its copy lands whole at the standard layout."""
        sys.path.insert(0, str(REPO / "lb" / "tests" / "demo"))
        from fake_hub import FakeHub
        src = self.source("glm-5.3-flash-nvfp4", "weights")
        hub = FakeHub(src["repo"], src["revision"])
        self.addCleanup(hub.close)
        tmp = scratch(self)
        dl, store = tmp / "dl", tmp / "store"
        r = run_script(self.SCRIPT, ["fetch", "glm-5.3-flash-nvfp4", "weights"],
                       {**self.ENV, "MODELS_DIR": str(dl), "HF_ENDPOINT": hub.url})
        self.assertEqual(r.returncode, 0, r.stderr)
        ssh = FakeSsh(tmp)
        (ssh.bin / "ssh").write_text(               # an ssh that runs the box's command here: what sshd would do
            "#!/bin/bash\n"
            f"printf '%s\\n' \"${{@: -1}}\" >> '{ssh.log}'\n"
            "exec bash -c \"${@: -1}\"\n")
        r = run_script(self.SCRIPT, ["stage", "glm-5.3-flash-nvfp4", "weights", "head-box", str(store)],
                       {**self.ENV, "MODELS_DIR": str(dl)}, ssh=ssh)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rel = f"{self.REL}{src['revision']}"
        self.assertEqual(json.loads(r.stdout.splitlines()[-1])["state"], "received")
        held, call = ssh.calls()
        self.assertIn(f"held --dest {store}/{rel}", held)
        self.assertIn(f"receive --dest {store}/{rel}", call)
        for c in (held, call):
            self.assertNotIn(str(dl), c, "the box is never pointed at the download")
        for path, data in hub.files.items():
            self.assertEqual((store / rel / path).read_bytes(), data)

    def test_a_home_relative_store_is_left_for_the_box_to_expand(self):
        tmp = scratch(self)
        ssh = FakeSsh(tmp)
        r = run_script(self.SCRIPT, ["check", "glm-5.3-flash-nvfp4", "weights", "head-box", "~/fast"], self.ENV,
                       ssh=ssh)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f'"$HOME"/fast/{self.REL}', " ".join(ssh.calls()))

    def test_a_model_or_role_with_no_source_is_refused_naming_it_and_dials_nothing(self):
        for model, role, said in (("no-such-model", "weights", "no-such-model"),
                                  ("glm-5.3-flash-nvfp4", "draft", "sources.draft names no source"),
                                  ("qwen3.8-27b-nvfp4", "weights", "records no published repository")):
            with self.subTest(model=model, role=role):
                tmp = scratch(self)
                ssh = FakeSsh(tmp)
                r = run_script(self.SCRIPT, ["check", model, role, "head-box", "/store"], self.ENV, ssh=ssh)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(said, r.stderr)
                self.assertEqual(ssh.calls(), [])

    def test_the_script_restates_no_pin_and_no_per_model_wrapper_remains(self):
        code = "\n".join(_code_lines(self.SCRIPT))
        self.assertIsNone(re.search(r"[0-9a-f]{40}", code), "a pin lives in library/models.json, not the script")
        self.assertEqual(sorted(p.name for p in (REPO / "deploy").glob("stage-*.sh")), ["stage-checkpoint.sh"])


#: SHA-256 of the identifiers that once sat in these files: the operator's mailbox, another person's
#: basic-auth login and two other people's mailboxes. Digests, so this test does not publish them itself.
REMOVED_IDENTIFIERS = {
    "3051c655be16ca4bd566d98be0d0928a791256c5acbc094f0294ace3516fb3e3",
    "f68e023c3668bae4e8bbefeef49f4f98193aebf664d4385bd446161edbac37ff",
    "417f4a1660d13c57ef0285cab6d925b8b25d6a908b81703f55d0f2b80011cc70",
    "e3f9339805a6bae924da0c4204b54deaaf89eb17ad69b3e9881df922af26f77c",
}


def matrix_tag(engine: str, build: str, accelerator: str, platform: str) -> str:
    """The image the LB's image matrix (lb/vllm_lb/library/images/<engine>.yml) names for one cell — read with the
    one-entry-a-line shape lb/tests/test_images.py holds the file to (this suite has no YAML parser)."""
    line = re.compile(rf'  - \{{build: {re.escape(build)}, accelerator: {re.escape(accelerator)}, '
                      rf'platform: {re.escape(platform)}, image: "([^"]+)", source: ')
    found = [m.group(1) for ln in (REPO / f"lb/vllm_lb/library/images/{engine}.yml").read_text().splitlines()
             if (m := line.match(ln))]
    assert len(found) == 1, (engine, build, accelerator, platform, found)
    return found[0]


def _stage(rel: str, name: str) -> str:
    """The text of one `FROM … AS <name>` stage of a Dockerfile, comments dropped, up to the next FROM."""
    lines, inside = [], False
    for ln in _code_lines(rel):
        if ln.startswith("FROM "):
            inside = ln.endswith(f" AS {name}")
        if inside:
            lines.append(ln)
    return "\n".join(lines)


class Glm53Image(unittest.TestCase):
    """The pair's GLM-5.3-Flash image (deploy/images/vllm, stage glm53; built by deploy/glm53-flash-cluster-vllm/image/
    build.sh): its base pinned by DIGEST — the one the published 2x DGX Spark runs measured on — and its tag the
    catalog's, read from the row, never a second copy."""

    DIR = "deploy/glm53-flash-cluster-vllm/image"
    PIN = "deploy/images/vllm/glm53.nvidia-sm121.env"

    def test_the_base_is_pinned_by_digest(self):
        bases = [ln for ln in _code_lines(self.PIN) if ln.startswith("BASE=")]
        self.assertEqual(len(bases), 1, bases)
        self.assertRegex(bases[0], r"^BASE=[a-z0-9./-]+@sha256:[0-9a-f]{64}$")

    def test_the_image_sets_the_gb10_environment_the_multimodal_recipe_runs_with(self):
        # MiaAI-Lab/GLM-5.3-Flash-NVFP4-Dual-DGX-Spark @aed98a1 files/Dockerfile.mm-ray: JIT for sm_121a only, the
        # nightly FlashInfer's version check off, expandable segments on the unified pool, an hour to become ready.
        env = _stage("deploy/images/vllm/Dockerfile", "glm53")
        for setting in ("TORCH_CUDA_ARCH_LIST=12.1a", "FLASHINFER_CUDA_ARCH_LIST=12.1a",
                        "FLASHINFER_DISABLE_VERSION_CHECK=1", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
                        "VLLM_ENGINE_READY_TIMEOUT_S=3600"):
            self.assertIn(setting, env)

    def test_the_tag_is_the_image_matrixs(self):
        r = subprocess.run(["bash", f"{self.DIR}/build.sh", "tag"], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), matrix_tag("vllm", "glm53", "nvidia-sm121", "linux/arm64"))
        self.assertEqual(r.stdout.strip(), "myllmbox/glm53-flash-cluster-vllm:v2", "the tag the pair ran before 2026-10-30")


class DeepseekV4Image(unittest.TestCase):
    """The pair's DeepSeek-V4-Flash image (deploy/images/vllm, stage deepseek-v4-b12x, operator 2026-10-23): the B12X
    base pinned by DIGEST, entered as `vllm serve` (the base enters through nvidia_entrypoint.sh, and tp-rank passes
    vLLM's arguments as the command), its tag the catalog's — built by the ONE shared deploy/images/build.sh."""

    DIR = "deploy/deepseek-v4-flash-cluster-vllm/image"
    PIN = "deploy/images/vllm/deepseek-v4-b12x.nvidia-sm121.env"

    def test_the_base_is_pinned_by_digest_and_entered_as_vllm_serve(self):
        self.assertIn("BASE=eugr/spark-vllm-b12x@sha256:"
                      "03a956544e9f9b4b7ba91690469fbe7848bdbef29a7d2e0f5788368467bb3595", _code_lines(self.PIN))
        lines = _stage("deploy/images/vllm/Dockerfile", "deepseek-v4-b12x").splitlines()
        self.assertIn('ENTRYPOINT ["vllm", "serve"]', lines)
        self.assertFalse([ln for ln in lines if ln.startswith("RUN ")], "no RUN: an amd64 host builds the arm64 image")

    def test_both_image_dirs_build_through_the_one_shared_script(self):
        for d, build in ((self.DIR, "deepseek-v4-b12x"), (Glm53Image.DIR, "glm53")):
            with self.subTest(dir=d):
                self.assertIn("images/build.sh", _text(f"{d}/build.sh"))
                r = subprocess.run(["bash", f"{d}/build.sh", "tag"], cwd=REPO, capture_output=True, text=True)
                want = matrix_tag("vllm", build, "nvidia-sm121", "linux/arm64")
                self.assertEqual((r.returncode, r.stdout.strip()), (0, want), r.stderr)

    def test_a_cell_the_matrix_lacks_is_refused_naming_it(self):
        r = subprocess.run(["bash", "deploy/images/image-tag.sh", "vllm", "glm53", "nvidia-sm120", "linux/amd64"],
                           cwd=REPO, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("nvidia-sm120", r.stderr)


class PersonalIdentifiers(unittest.TestCase):
    """DEP-34 and DEP-35: no operator mailbox, another person's login, or absolute operator path."""

    def test_the_committed_text_names_no_operator_mailbox_or_other_login(self):
        import hashlib
        files = ("chat/vllm_chat/mint_session.py", "deploy/nginx-edge-chat-vhost.example.conf",
                 "deploy/nginx-edge-chat.example.conf", "chat/tests/test_auth.py") if CHAT else ()
        self.assertEqual(bool(files), CHAT, "the files this guard reads are the chat front-end's: none without it")
        for rel in files:
            with self.subTest(file=rel):
                tokens = set(re.findall(r"[\w.+-]+@[\w.-]+|\w+", _text(rel).lower()))
                hits = {t for t in tokens if hashlib.sha256(t.encode()).hexdigest() in REMOVED_IDENTIFIERS}
                self.assertFalse(hits, f"{rel} names a removed personal identifier")

    def test_the_usage_mcp_examples_mount_from_the_checkout_not_an_absolute_path(self):
        self.assertNotIn("/home/user", _text("usage-mcp/README.md"))


if __name__ == "__main__":
    unittest.main()


@needs_chat
class ChatRedeployAuthCheck(unittest.TestCase):
    """The sanctioned chat deploy judges the auth file with the REVISION'S OWN load_config — which
    now takes the issuer (CHAT_AUTH_ISSUER) too — and checks the JWKS of the issuer that revision
    will trust, never a literal host. A 2-argument call would refuse every deploy of a revision
    whose load_config wants the issuer; a literal JWKS host would vouch for the wrong gate."""

    def test_the_issuer_comes_from_the_revisions_compose_and_reaches_load_config(self):
        text = _text("deploy/chat-redeploy.sh")
        self.assertIn("CHAT_AUTH_ISSUER", text)
        self.assertIn("inspect.signature(auth.load_config)", text)

    def test_the_jwks_checked_is_the_revisions_own_not_a_literal(self):
        code = "\n".join(_code_lines("deploy/chat-redeploy.sh"))
        self.assertNotIn("auth.example.com", code)
        self.assertIn("jwks_uri", code)


#: SHA-256 of the lowercase words that named ONE deployment in this tree before it was published: its boxes, their
#: hostnames, its edge, its sibling projects and their sessions, its disks and mount roots, a private NIC. Digests,
#: so this file does not republish them. A word is caught whole (\w+ over the lowercased text), never inside another.
#: ONE list for every guard: lb/tests/publishable_words.json (the lb tree guard and the *.node.js guards read it too),
#: so a word added for one part of the tree is hunted in all of it.
_WORD_LIST = json.loads((REPO / "lb/tests/publishable_words.json").read_text(encoding="utf-8"))
DEPLOYMENT_WORDS = frozenset(_WORD_LIST["digests"])
#: The marks of the work flow — a board card's number, a pull request's, a review label — from the
#: same file (`flow_marks`, with why): a comment says what the code does, never which ticket or round of review asked.
FLOW_MARKS = re.compile("|".join(f"(?:{p})" for p in _WORD_LIST["flow_marks"]), re.I)
#: Upstream names that carry one of those words as a product (NVIDIA's DGX Spark and the recipes built on it): cut
#: out before the text is tokenized, so a vendor's repo name is not read as the operator's box.
_PRODUCT = "sp" + "ark"      # spelled in two halves so this guard's own source does not carry the word
VENDOR_PHRASES = re.compile(rf"dgx[ _-]{_PRODUCT}s?|eugr/{_PRODUCT}-[\w.-]+|{_PRODUCT}-vllm-[\w.-]+|{_PRODUCT}line[\w-]*",
                            re.IGNORECASE)
#: A personal sign-in site's app launcher, which the deployment's own proxy may inject but no shipped file may.
_L = "launch" + "er"          # in halves too: the guard must not carry the one word it hunts
LAUNCHER = re.compile(rf"{_L}\.js|/plugin/{_L}|data-[\w-]*{_L}|(?<![\w-]){_L}-(?:mount|div)")
#: The operator's private /30 links (RFC 1918 10.10.x.y); a shipped file names RFC 5737 TEST-NET addresses only.
PRIVATE_LINK = re.compile(r"(?<![\d.])10\.10\.\d{1,3}\.\d{1,3}(?![\d.])")
#: What the tree guard walks: every service dir this test file answers for, and the root scripts.
PUBLISHED_DIRS = ("deploy", "frpc", "power", "usage-mcp", "dashboard", "crawl")
#: The root docs ship too (README, the agent guides, NOTICE, CHANGELOG, SECURITY, the root .env template, docs/).
PUBLISHED_ROOT_FILES = ("seed-broker-sidecar.sh", "README.md", "CLAUDE.md", "AGENTS.md", "NOTICE", "CHANGELOG.md",
                        "SECURITY.md", "SETUP.md", ".env.example", ".gitignore", ".gitleaks.toml")
PUBLISHED_ROOT_DIRS = ("docs",)
#: AGENTS.md on the private branch carries a development section under this marker; the release recipe
#: (PUBLISHING.md) cuts the marker and everything after it, and so does this guard — the text ABOVE it is what ships.
PRIVATE_MARKER = "<!-- PRIVATE-BELOW"
SKIP_PARTS = {"node_modules", "__pycache__", ".pytest_cache", ".git", "state"}


#: What the release recipe drops (PUBLISHING.md): the edge and the chat front-end ship nowhere, so the tree guard
#: reads them as the release does — absent. Their own checks are the needs_gate / needs_chat tests.
RELEASE_DROPS = EDGE_FILES + CHAT_FILES


def _glob_re(rel: str) -> str:
    """A CHAT_FILES / EDGE_FILES entry as a regex: literal, but `*` is any run of path-name characters."""
    return re.escape(rel).replace(r"\*", r"[\w.-]*")


def _present(rel: str) -> bool:
    return any(REPO.glob(rel))


def _dropped(rel: Path) -> bool:
    return any(re.fullmatch(_glob_re(d), str(q)) for d in RELEASE_DROPS for q in (rel, *rel.parents))


def _git_ignores(rel: str) -> bool:
    """Does git IGNORE the path `rel` (repository-relative), by the `.gitignore` files from the root down to its
    directory — read as git reads them: the last matching line wins, `!` un-ignores, a line with no `/` (a trailing
    one aside) matches a name at any depth, one with a `/` is anchored to its `.gitignore`'s directory, a trailing `/`
    matches a directory only, and what a directory ignores, everything under it is. No git needed (the CI gate runs
    from a tar); where there is one, the test holds this to `git check-ignore`."""
    parts = rel.split("/")

    def pattern(p: str) -> str:
        out, i = "", 0
        while i < len(p):
            if p.startswith("**/", i):
                out, i = out + "(?:.*/)?", i + 3
            elif p[i] == "*":
                out, i = out + "[^/]*", i + 1
            elif p[i] == "?":
                out, i = out + "[^/]", i + 1
            else:
                out, i = out + re.escape(p[i]), i + 1
        return out

    def ignored(path: list, is_dir: bool) -> bool:
        verdict = False
        for depth in range(len(path)):
            ignore = REPO.joinpath(*path[:depth], ".gitignore")
            if not ignore.is_file():
                continue
            under = "/".join(path[depth:])
            for line in ignore.read_text(encoding="utf-8").splitlines():
                line = line.rstrip()
                if not line or line.startswith("#"):
                    continue
                negated, line = line.startswith("!"), line.lstrip("!")
                dir_only, line = line.endswith("/"), line.rstrip("/")
                if dir_only and not is_dir:
                    continue
                anchored = "/" in line
                if re.fullmatch(pattern(line.lstrip("/")), under if anchored else path[-1]):
                    verdict = not negated
        return verdict
    return any(ignored(parts[:n], n < len(parts)) for n in range(1, len(parts) + 1))


def _published_files():
    for d in PUBLISHED_DIRS:
        for p in sorted((REPO / d).rglob("*")):
            rel = p.relative_to(REPO)
            if p.is_file() and not (SKIP_PARTS & set(rel.parts)) and not _dropped(rel):
                yield p
    for f in PUBLISHED_ROOT_FILES:
        yield REPO / f
    for d in PUBLISHED_ROOT_DIRS:
        for p in sorted((REPO / d).rglob("*")):
            if p.is_file():
                yield p


def _path_hits(files, root: Path) -> dict[str, list[str]]:
    """The deployment words in each file's PATH (every directory and the file name), by repository-relative path."""
    out = {}
    for p in files:
        rel = str(p.relative_to(root))
        words = _deployment_words(rel.replace("/", " "))
        if words:
            out[rel] = sorted(words)
    return out


def _read(p: Path) -> str | None:
    """The file's text as it SHIPS: a private section under PRIVATE_MARKER is cut, as the release recipe cuts it."""
    try:
        text = p.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None      # a binary (an image, a font) names nothing
    return text.split(PRIVATE_MARKER, 1)[0]


#: Package metadata is the one place the author's own mailbox is allowed (the authors field); its address is
#: cut out before that file is tokenized, nothing else.
METADATA_FILES = ("dashboard/package.json",)
MAILBOX = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _deployment_words(text: str, *, metadata: bool = False) -> set[str]:
    import hashlib
    if metadata:
        text = MAILBOX.sub(" ", text)
    cleaned = VENDOR_PHRASES.sub(" ", text.lower())
    return {t for t in set(re.findall(r"\w+", cleaned)) if hashlib.sha256(t.encode()).hexdigest() in DEPLOYMENT_WORDS}


class ReadmeRoleSnippetFailsClosed(unittest.TestCase):
    """The README's nginx pattern for roles is what a deployment copies. A sign-in check that answers 2xx without
    X-Vllm-Role makes `auth_request_set` set $vllm_role to "", nginx drops a header set to "", and the gateway reads no
    header as unrestricted -- so the snippet sends the role through a map that turns "" into `unset` (refused, 403)."""

    def snippet(self) -> str:
        text = _text("README.md")
        blocks = [b for b in re.findall(r"```nginx\n(.*?)```", text, re.S) if "X-Vllm-Role" in b]
        self.assertEqual(len(blocks), 1, "one nginx roles snippet in README.md")
        return re.sub(r"#[^\n]*", "", blocks[0])   # its comments, not its directives

    def test_an_empty_role_is_sent_as_unset(self):
        self.assertRegex(self.snippet(), r'map \$vllm_role \$vllm_role_sent \{\s*""\s+"unset";\s*default\s+\$vllm_role;\s*\}')

    def test_the_role_goes_out_through_the_map_only(self):
        code = self.snippet()
        self.assertIn("proxy_set_header X-Vllm-Role   $vllm_role_sent;", code)
        self.assertNotRegex(code, r"proxy_set_header X-Vllm-Role\s+\$vllm_role;")


class PublishedTreeNamesNoDeployment(unittest.TestCase):
    """DEP-40: the published tree (deploy/, frpc/, power/, usage-mcp/, dashboard/, crawl/, the root scripts) names no
    box, host, edge, disk, sibling project or private link of one deployment, and no personal sign-in site's app
    launcher. A deployment's own values are its gitignored files — each committed `<name>.example.<ext>` has its real
    name in that directory's .gitignore, and the real file is never tracked."""

    def test_no_file_names_a_box_host_edge_or_sibling_of_one_deployment(self):
        hits = {}
        for p in _published_files():
            text = _read(p)
            if text is None:
                continue
            words = _deployment_words(text, metadata=str(p.relative_to(REPO)) in METADATA_FILES)
            if words:
                hits[str(p.relative_to(REPO))] = sorted(words)
        self.assertFalse(hits, f"a deployment's own words are committed in: {hits}")

    def test_no_path_names_a_box_host_edge_or_sibling_of_one_deployment(self):
        """A FOLDER OR FILE NAME ships too: a benchmark's set-aside folder was named for the host it ran on, and the
        content scan above never reads a path. Every directory and file name of the published tree (docs/ included)
        is read as the content is, against the same list."""
        hits = _path_hits(_published_files(), REPO)
        self.assertFalse(hits, f"a deployment's own words are in a path: {hits}")

    def test_the_path_guard_bites_a_planted_name_and_the_content_guard_a_planted_line(self):
        word = _WORD_LIST["canary"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "docs" / "benchmarks" / "decision-8b" / "raw" / "set-aside" / f"{word}-overlap-ci"
            folder.mkdir(parents=True)
            named = folder / "run.jsonl"
            named.write_text('{"ok": 1}\n', encoding="utf-8")
            plain = root / "docs" / "benchmarks" / "decision-8b" / "README.md"
            plain.write_text(f"measured on {word} twice\n", encoding="utf-8")
            clean = root / "docs" / "benchmarks" / "decision-8b" / "overlapped-a-test-run.md"
            clean.write_text("nothing\n", encoding="utf-8")
            self.assertEqual(_path_hits([named, plain, clean], root),
                             {"docs/benchmarks/decision-8b/raw/set-aside/" + f"{word}-overlap-ci/run.jsonl": [word]})
            self.assertEqual(_deployment_words(plain.read_text(encoding="utf-8")), {word}, "the content scan bites too")

    def test_no_file_names_a_board_card_a_private_pr_or_a_review_label(self):
        hits = {str(p.relative_to(REPO)): sorted({m.group(0) for m in FLOW_MARKS.finditer(t)})
                for p in _published_files() if (t := _read(p)) and FLOW_MARKS.search(t)}
        self.assertFalse(hits, f"marks of the work flow are committed in: {hits}")

    def test_the_flow_guard_bites_a_planted_card_and_spares_a_colour(self):
        card = "card"                               # spelled apart: this file is scanned too
        for planted in (f"({card} #123)", f"{card.title()} 123: one engine", "cri" + "tic, " + "PR #38", "#456 " + "QA"):
            self.assertRegex(planted, FLOW_MARKS)
        for public in (f"on {card} #ffffff / band #f6f6f8", f"The one-{card} 5090 node", "TensorFold's " + "PR #4441"):
            self.assertNotRegex(public, FLOW_MARKS)

    def test_no_file_names_a_private_link_address(self):
        hits = {str(p.relative_to(REPO)): sorted(set(PRIVATE_LINK.findall(t)))
                for p in _published_files() if (t := _read(p)) and PRIVATE_LINK.search(t)}
        self.assertFalse(hits, f"a private link address is committed in: {hits}")

    def test_no_file_mounts_a_personal_app_launcher(self):
        hits = [str(p.relative_to(REPO)) for p in _published_files() if (t := _read(p)) and LAUNCHER.search(t)]
        self.assertFalse(hits, f"an app launcher is injected by: {hits}")

    def test_the_signed_in_edge_ships_whole_or_not_at_all_and_the_recipe_drops_it(self):
        """The edge is gate/ plus the files that only wire it (EDGE_FILES): a tree with some of them would carry a
        door nothing can build. PUBLISHING.md's recipe names every one of them, and rewrites no env example: the
        server file's public example ships as the ordinary file it is."""
        present = {rel for rel in EDGE_FILES if _present(rel)}
        self.assertIn(present, (set(), set(EDGE_FILES)), f"a partial edge: {sorted(present)}")
        recipe = (REPO / "PUBLISHING.md").read_text(encoding="utf-8") if (REPO / "PUBLISHING.md").exists() else ""
        if recipe:
            for rel in EDGE_FILES:
                self.assertRegex(recipe, _glob_re(rel), f"the release recipe must drop {rel}")
            self.assertNotRegex(recipe, r"\.env\.example \| sed|cacheinfo [^\n]*\.env\.example",
                                "the release recipe must ship deploy/standalone/.env.example as it is, never a cut of it")

    def test_the_chat_front_end_ships_whole_or_not_at_all_and_the_recipe_drops_it(self):
        """The chat is chat/ plus the files that exist only for it (CHAT_FILES): a tree with some of them would carry
        a deploy script, a tunnel or a door for a service that is not there. PUBLISHING.md's recipe names every one."""
        present = {rel for rel in CHAT_FILES if _present(rel)}
        self.assertIn(present, (set(), set(CHAT_FILES)), f"a partial chat front-end: {sorted(present)}")
        recipe = (REPO / "PUBLISHING.md").read_text(encoding="utf-8") if (REPO / "PUBLISHING.md").exists() else ""
        if recipe:
            for rel in CHAT_FILES:
                self.assertRegex(recipe, _glob_re(rel), f"the release recipe must drop {rel}")
            self.assertIn("catflops_chat", recipe, "the recipe says where the chat went")

    def test_the_shipped_docs_name_no_chat_front_end(self):
        """What ships (README, CHANGELOG, the agent guides above their marker, the root .env template, SECURITY,
        NOTICE) describes no chat service: it is a separate project, and any OpenAI- or Anthropic-compatible
        client works against the LB. The API path /v1/chat/completions and the dashboard's CHAT_MODEL are not it."""
        hits = {}
        for rel in ("README.md", "CHANGELOG.md", "AGENTS.md", "CLAUDE.md", ".env.example", "SECURITY.md", "SETUP.md",
                    "NOTICE"):
            found = sorted(set(CHAT_WORDS.findall(_read(REPO / rel) or "")))
            if found:
                hits[rel] = found
        self.assertFalse(hits, f"a shipped doc names the chat front-end: {hits}")
        self.assertTrue(CHAT_WORDS.search("cd chat/ && docker compose up"))
        self.assertFalse(CHAT_WORDS.search("the OpenAI /v1/chat/completions API; the dashboard's CHAT_MODEL"))

    def test_the_shipped_docs_cite_no_path_the_release_drops_and_name_packages_that_exist(self):
        """A reader of the release has no worklog/, gate/ or PUBLISHING.md to follow, nor any file the recipe drops
        with the edge or the chat (EDGE_FILES, CHAT_FILES): the shipped docs (the root docs, docs/, every service
        README) cite none of them, and the agent guides name a package directory that exists for every
        `<service>/<package>` they list (power's is fleet_power)."""
        files = "|".join(_glob_re(rel) for rel in EDGE_FILES + CHAT_FILES if "/" in rel)
        dropped = re.compile(rf"(?<![\w/-])(worklog/|gate/|PUBLISHING\.md|{files})")
        docs = ["README.md", "CHANGELOG.md", "AGENTS.md", "CLAUDE.md", "SECURITY.md", "SETUP.md", "NOTICE"]
        docs += [str(p.relative_to(REPO)) for p in sorted(REPO.glob("docs/*.md"))]
        docs += [str(p.relative_to(REPO)) for p in sorted(REPO.glob("*/README.md"))
                 if p.parts[-2] not in ("chat", "gate", "worklog")]
        hits = {rel: sorted(set(dropped.findall(_read(REPO / rel) or ""))) for rel in docs}
        hits = {rel: found for rel, found in hits.items() if found}
        self.assertFalse(hits, f"a shipped doc cites a path the release drops: {hits}")
        self.assertTrue(dropped.search("see worklog/foo.md") and dropped.search("gate/vllm_gate/app.py"))
        self.assertTrue(dropped.search("(deploy/nginx-edge-vllm.example.conf)"))
        self.assertFalse(dropped.search("the gateway/panel; /v1/gate/x; a toll-gate/"))
        for rel in ("AGENTS.md", "CLAUDE.md"):
            for service, package in re.findall(r"`([\w-]+)/([a-z_]+)`", _read(REPO / rel) or ""):
                if (REPO / service).is_dir() and service in ("lb", "power", "usage-mcp"):
                    self.assertTrue((REPO / service / package).is_dir(), f"{rel} names {service}/{package}, which does not exist")

    def test_the_private_section_of_the_agent_guides_is_what_the_release_recipe_cuts(self):
        """AGENTS.md and CLAUDE.md may carry the private branch's notes only UNDER the marker, once each; PUBLISHING.md's
        recipe cuts each from that marker to the end (`sed '/<!-- PRIVATE-BELOW/,$d'`), and the guard reads the same
        cut."""
        recipe = (REPO / "PUBLISHING.md").read_text(encoding="utf-8") if (REPO / "PUBLISHING.md").exists() else ""
        for guide in ("AGENTS.md", "CLAUDE.md"):
            with self.subTest(guide=guide):
                raw = (REPO / guide).read_text(encoding="utf-8")
                self.assertLessEqual(raw.count(PRIVATE_MARKER), 1)
                shipped = _read(REPO / guide)
                self.assertNotIn(PRIVATE_MARKER, shipped)
                self.assertEqual(shipped, raw.split(PRIVATE_MARKER, 1)[0])
                if recipe:
                    self.assertIn(f"git show oss-prep:{guide} | sed '/<!-- PRIVATE-BELOW/,$d'", recipe,
                                  f"the release recipe must cut {guide} at the marker")

    def test_the_guard_reads_digests_and_its_patterns_match_what_they_should(self):
        self.assertEqual(_deployment_words(f"the edge, box-a and box-b over 192.0.2.2; eugr/{_PRODUCT}-vllm-docker on DGX {_PRODUCT}"), set())
        self.assertTrue(LAUNCHER.search(f'<script src="https://auth.example.com/plugin/{_L}.js" defer></script>'))
        self.assertTrue(LAUNCHER.search(f'<div data-auth-{_L}></div>'))
        self.assertFalse(LAUNCHER.search(f"the {_L} still declared failure 600 s later"))
        self.assertTrue(PRIVATE_LINK.search("ssh user@10.10." + "10.2"))
        self.assertFalse(PRIVATE_LINK.search("ssh user@192.0.2.2 or 10.0.0.1 or 110.10." + "10.2"))
        self.assertTrue(all(len(d) == 64 for d in DEPLOYMENT_WORDS))

    def _tracked(self) -> set:
        """WHAT GIT TRACKS, asked of git — or, where the suite runs from a tar with no git and no .git (the CI gate),
        read from the list the gate made with `git ls-files` and names in CI_TRACKED_FILES. The gate always hands it
        in, so there these tests RUN, and a list that is named and missing is an error, never a skip."""
        import os
        import shutil
        listed = os.environ.get("CI_TRACKED_FILES")
        if listed:
            tracked = set(Path(listed).read_text().split("\n"))
            self.assertIn("deploy/ci/gates.sh", tracked, f"{listed} is not this checkout's `git ls-files`")
            return tracked
        if shutil.which("git") is not None and (REPO / ".git").exists():
            return set(subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True,
                                      check=True).stdout.split("\n"))
        self.skipTest("no git here and no CI_TRACKED_FILES: run `deploy/ci/gates.sh deploy`, which hands the "
                      "list in (CI does), or this suite on a host with git")

    def _real_names(self, tracked) -> list:
        """The file each tracked example is the example OF, in every directory (lb/, the edge and the chat
        included) and both name shapes: `x.example.yml` → `x.yml`, `.env.example` → `.env`."""
        examples = [Path(p) for p in tracked if ".example" in Path(p).name]
        self.assertTrue(any(p.name == ".env.example" for p in examples) and any(
            p.name == "fleet.example.yml" for p in examples), "both name shapes are among the tracked examples")
        return sorted(str(p.with_name(p.name.replace(".example", "", 1))) for p in examples)

    def test_every_example_file_has_its_real_name_gitignored(self):
        """Every real deployment file is IGNORED, as git decides it — by any `.gitignore` from the root down to its
        directory (lb/fleet/fleet.yml by the root's `lb/fleet/fleet.yml` line counts), never only one beside it."""
        import shutil
        reals = self._real_names(self._tracked())
        loose = [rel for rel in reals if not _git_ignores(rel)]
        self.assertFalse(loose, f"a real deployment file is not gitignored (no .gitignore from the root to its "
                                f"directory names it): {loose}")
        self.assertTrue(_git_ignores("lb/fleet.yml") and _git_ignores("power/.env") and _git_ignores("x/y/key.pem"))
        # The fleet file's own directory (since 2026-12-03: mounted into the gateway, which writes the file and keeps its
        # dated backups beside it) — the file and every backup.
        self.assertTrue(_git_ignores("lb/fleet/fleet.yml") and _git_ignores("lb/fleet/backups/fleet.20261203T120000.000000Z.yml"))
        self.assertFalse(_git_ignores("lb/fleet.example.yml") or _git_ignores("deploy/ci/gates.sh"))
        if shutil.which("git") is not None and (REPO / ".git").exists():
            # THE SAME ANSWER AS GIT'S, where there is a git to ask: this reader is no second definition of ignored
            probes = reals + ["lb/fleet.example.yml", "deploy/ci/gates.sh", "hosts/a.yml", "lb/hosts/a.yml"]
            said = subprocess.run(["git", "check-ignore", "--no-index", "--stdin"], cwd=REPO, input="\n".join(probes),
                                  capture_output=True, text=True).stdout.split("\n")
            self.assertEqual([p for p in probes if _git_ignores(p)], [p for p in probes if p in said])

    def test_no_real_deployment_file_is_tracked(self):
        """No real deployment file — the file a tracked `*.example*` stands for, in ANY directory — and nothing of
        the gateway's runtime state is tracked."""
        tracked = self._tracked()
        tracked_real = [real for real in self._real_names(tracked) if real in tracked]
        self.assertFalse(tracked_real, f"a real deployment file is tracked: {tracked_real}")
        # THE GATEWAY'S RUNTIME STATE (lb/state/: cluster intent, snapshots) is a deployment's, never the repository's.
        state = sorted(p for p in tracked if p.startswith("lb/state/"))
        self.assertFalse(state, f"the gateway's runtime state is tracked: {state}")


class RenamedServerKnobs(unittest.TestCase):
    """THE GATEWAY'S `LB_CLUSTER_<X>` KNOBS ARE `LB_SERVER_<X>` (docs/design/load-balancers.md, slice 7): the old names
    are refused at boot (lb/vllm_lb/config.py `RETIRED_KEYS`) and written nowhere else in the repository — no
    compose file, env example, setup question, script, doc or test still offers one."""

    def test_no_tracked_file_names_a_renamed_knob(self):
        import ast
        import re
        config = REPO / "lb" / "vllm_lb" / "config.py"
        knobs = next(ast.literal_eval(node.value) for node in ast.parse(config.read_text()).body
                     if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "RENAMED_SERVER_KNOBS")
        self.assertGreaterEqual(len(knobs), 18)
        old = re.compile(r"\bLB_CLUSTER_(" + "|".join(sorted(knobs, key=len, reverse=True)) + r")\b")
        found = []
        for rel in sorted(PublishedTreeNamesNoDeployment._tracked(self)):
            path = REPO / rel
            # Not offered to anyone: where the old names are refused, and worklog/ — the dated record of past runs
            # (bench corpora quote the environment as it was), which is history, not configuration.
            if not rel or rel == "lb/vllm_lb/config.py" or rel.startswith("worklog/") or not path.is_file():
                continue
            try:
                text = path.read_text()
            except UnicodeDecodeError:
                continue
            found += [f"{rel}: LB_CLUSTER_{m}" for m in sorted(set(old.findall(text)))]
        self.assertEqual(found, [])


class CiPipeline(unittest.TestCase):
    """The Jenkinsfile runs every gate deploy/ci/gates.sh knows, one commit status each, on a node a deployment labels
    `catflops-ci` (an amd64 host with the Docker socket) — never `agent any`, which a controller whose nodes take only
    their own labels would never schedule, and which would put the gates on whatever node is free."""

    def test_the_pipeline_asks_for_the_projects_label(self):
        code = _text("Jenkinsfile")
        self.assertRegex(code, r"agent \{ label 'catflops-ci' \}")
        self.assertNotRegex(code, r"(?m)^\s*agent any\b")

    def test_the_pipeline_runs_every_gate_the_script_knows(self):
        script = _text("deploy/ci/gates.sh")
        known = re.search(r"for g in ([a-z -]+); do", script).group(1).split()
        listed = re.search(r"def GATES = \[([^\]]*)\]", _text("Jenkinsfile")).group(1)
        self.assertEqual(re.findall(r"'([a-z-]+)'", listed), known)

    def test_the_deploy_gate_hands_in_what_git_tracks_in_both_images(self):
        """`test_no_real_deployment_file_is_tracked` needs git's word, and neither image of the deploy gate has git:
        the gate lists the tracked files itself and names the list to the suite — in BOTH of its runs — so that
        check is never skipped in CI."""
        script = _text("deploy/ci/gates.sh")
        gate = script[script.index("deploy_gate() {"):script.index("\ngate() {")]
        self.assertEqual(gate.count('deploy_run '), 2, "both images run the suite through the one runner")
        runner = script[script.index("deploy_run() {"):script.index("deploy_gate() {")]
        self.assertIn("ls-files", runner)
        self.assertIn("-e CI_TRACKED_FILES=", runner)

    def test_the_broker_tests_have_their_own_gate_and_status(self):
        """The lb suite's LB_BROKER_ENABLED=1 tests skip without broker_parrot mounted, and the plain lb gate never
        mounts it — so a gate of their own runs them, posting `ci/lb-broker`, or a broken broker test stays green."""
        script = _text("deploy/ci/gates.sh")
        self.assertRegex(script, r"(?m)^\s+lb-broker\) broker_gate ;;$")
        listed = re.search(r"def GATES = \[([^\]]*)\]", _text("Jenkinsfile")).group(1)
        self.assertIn("'lb-broker'", listed)

    def test_the_broker_gate_runs_the_checked_in_engine_copy_read_only(self):
        """The engine is a checked-in copy at one pinned commit, never fetched (operator 2026-12-05): no remote is named,
        the pin lives in VENDOR.md alone, and the copy is mounted where conftest imports it from, read-only."""
        script = _text("deploy/ci/gates.sh")
        self.assertEqual(re.findall(r'(?m)^BROKER_ENGINE="([^"]+)"$', script), ["lb/tests/vendor/broker_parrot"])
        self.assertNotRegex(script, r"https?://|git -C .* fetch", "the gate fetches nothing")
        self.assertEqual(re.findall(r"[0-9a-f]{40}", script), [], "the pin lives in VENDOR.md alone")
        pins = re.findall(r"(?m)^\| `queue_workflows` \|.*\| `([0-9a-f]{40})` \|$", _text("lb/tests/vendor/VENDOR.md"))
        self.assertEqual(len(pins), 1, pins)
        self.assertTrue((REPO / "lb/tests/vendor/broker_parrot/queue_workflows/__init__.py").is_file())
        gate = script[script.index("broker_run() {"):script.index("\n# <image> <command>")]
        self.assertIn(':/opt/broker_parrot:ro"', gate)
        self.assertIn("import queue_workflows", gate, "the engine must import before the suite runs")

    def test_the_broker_gate_refuses_conftests_no_engine_skip(self):
        """The gate greps the run for conftest's NO_ENGINE skip reason and fails on it. Pinned to conftest's own text,
        so rewording NO_ENGINE cannot quietly turn the guard off."""
        script = _text("deploy/ci/gates.sh")
        probe = re.search(r'grep -q "([^"]+)" "\$\{out\}"', script).group(1)
        conftest = _text("lb/tests/conftest.py")
        no_engine = re.search(r"NO_ENGINE = \((.*?)\)\n", conftest, re.S).group(1)
        self.assertIn(probe, "".join(re.findall(r'"([^"]*)"', no_engine)))

    def test_the_gate_script_is_executable(self):
        self.assertTrue((REPO / "deploy/ci/gates.sh").stat().st_mode & stat.S_IXUSR)
