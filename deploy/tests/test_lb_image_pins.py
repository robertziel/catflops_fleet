"""THE GATEWAY IMAGE IS BUILT WITH THE IMAGE PINS, EVERYWHERE IT IS BUILT. lb/Dockerfile copies the named build context
`pins` (deploy/images) to /deploy/images, where vllm_lb/recipes.py reads them (`recipes.unlit`: whether a recipe target
can be placed). A build without the context fails, so a build site that forgets it is found the first time it runs —
this finds it before: compose (additional_contexts), CI (deploy/ci/gates.sh: every lb build through `lb_build`), the
demo, and every documented `docker build` of lb. One source, the checkout's deploy/images; nothing copied into lb/.

THE NODE'S FILES RIDE IN THE SAME WAY. The gateway applies a one-box recipe server on its box by sending deploy/standalone
(up.sh, node*.yml, vllm-mfu/) over ssh (vllm_lb/node_remote.py `STANDALONE_DIR`, lb/../deploy/standalone →
/deploy/standalone in the image). They are the named build context `standalone`, copied there — not a runtime mount: a
mount exists only where compose runs, so the image CI tests (lb packed alone, nothing mounted) had no node files and the
gateway's apply failed there. One home: the image; the compose file mounts no deploy/standalone."""
from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


class LbImageCarriesThePins(unittest.TestCase):

    def test_the_dockerfile_copies_the_pins_context_where_recipes_reads_it(self):
        text = (REPO / "lb/Dockerfile").read_text(encoding="utf-8")
        self.assertIn("COPY --from=pins . /deploy/images", text)
        self.assertIn("FROM scratch AS pins", text, "the placeholder stage: never `--from=pins` pulled off Docker Hub")
        self.assertIn("test -f /deploy/images/build.sh", text, "a build without the context fails")
        recipes = (REPO / "lb/vllm_lb/recipes.py").read_text(encoding="utf-8")
        self.assertIn('PINS_DIR = Path(__file__).resolve().parents[2] / "deploy" / "images"', recipes,
                      "/app/vllm_lb/recipes.py → parents[2] is /, so PINS_DIR is /deploy/images in the image")

    def test_the_dockerfile_copies_the_standalone_context_where_node_remote_reads_it(self):
        text = (REPO / "lb/Dockerfile").read_text(encoding="utf-8")
        self.assertIn("COPY --from=standalone . /deploy/standalone", text)
        self.assertIn("FROM scratch AS standalone", text, "the placeholder stage: never pulled off Docker Hub")
        self.assertIn("test -f /deploy/standalone/up.sh", text, "a build without the context fails")
        self.assertIn("--build-context standalone=", text, "the failure names the flag")
        node_remote = (REPO / "lb/vllm_lb/node_remote.py").read_text(encoding="utf-8")
        self.assertIn('STANDALONE_DIR = Path(__file__).resolve().parents[2] / "deploy" / "standalone"', node_remote)

    def test_compose_names_both_contexts(self):
        text = (REPO / "lb/docker-compose.yml").read_text(encoding="utf-8")
        self.assertRegex(text, r"additional_contexts:\s*\n\s*pins: \.\./deploy/images\n\s*standalone: \.\./deploy/standalone\n")

    def test_compose_mounts_no_standalone_files(self):
        """One home: the image. A runtime mount beside the build context is a second source that CI never has."""
        text = (REPO / "lb/docker-compose.yml").read_text(encoding="utf-8")
        self.assertNotIn("deploy/standalone:", text)

    def test_the_standalone_context_lets_in_exactly_what_a_node_is_sent(self):
        """deploy/standalone is also where a deployment keeps its own files (server env files, an ssh key `id_*`, a
        `secrets/` dir, a database) — never a layer of the gateway's image. Its .dockerignore is an ALLOWLIST: `*`, then
        one `!` line per node_remote.BUNDLE pattern and nothing else — so a new bundled file cannot be forgotten there,
        and no other file can enter (deploy/ci/gates.sh `standalone_probe` proves it with planted secrets)."""
        lines = [ln.strip() for ln in (REPO / "deploy/standalone/.dockerignore").read_text(encoding="utf-8")
                 .splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        tree = ast.parse((REPO / "lb/vllm_lb/node_remote.py").read_text(encoding="utf-8"))
        [bundle] = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and [t.id for t in n.targets if isinstance(t, ast.Name)] == ["BUNDLE"]]
        self.assertEqual(lines, ["*", *(f"!{pattern}" for pattern in bundle)])
        # FILES, never a directory's whole contents: a `!dir/*` admits every subdirectory under it (a planted
        # vllm-mfu/sub/id_x reached the image), so each pattern's last part names a file — `*` only beside a suffix
        whole_dirs = [p for p in bundle if "**" in p or p.rsplit("/", 1)[-1] in ("*", "")]
        self.assertFalse(whole_dirs, f"a BUNDLE pattern that admits a whole directory: {whole_dirs}")

    def test_ci_builds_the_image_with_planted_secrets_and_requires_each_absent(self):
        """The allowlist proven on a real build, every deploy gate: a copy of deploy/standalone with a file of every
        credential pattern the root .gitignore keeps out, built as the `standalone` context; each must be missing from
        /deploy/standalone in the image and up.sh present."""
        text = (REPO / "deploy/ci/gates.sh").read_text(encoding="utf-8")
        body = text[text.index("standalone_probe() {"):]
        body = body[:body.index("\n}\n")]
        planted = re.search(r"PLANTED=\(([^)]*)\)", body).group(1).split()
        for pattern, example in (("id_*", "id_probe"), ("secrets/", "secrets/probe_token"), ("*.db", "probe.db"),
                                 ("a nested dir of a bundled one", "vllm-mfu/sub/id_deep"),
                                 ("*.env", "probe.env"), (".env", ".env"), (".env.edge", ".env.edge"),
                                 ("*.key", "probe.key"), ("*.pem", "probe.pem")):
            self.assertIn(example, planted, f"the probe plants no {pattern}")
        self.assertIn('--build-context standalone="${ctx}"', body)
        deploy_gate = text[text.index("deploy_gate() {"):]
        self.assertIn("standalone_probe", deploy_gate[:deploy_gate.index("\n}\n")], "the deploy gate runs the probe")

    def test_ci_builds_every_lb_image_with_the_pins(self):
        text = (REPO / "deploy/ci/gates.sh").read_text(encoding="utf-8")
        self.assertIn('--build-context pins="${ROOT}/deploy/images" '
                      '--build-context standalone="${ROOT}/deploy/standalone" "${ROOT}/lb"', text)
        bare = [line.strip() for line in text.splitlines() if re.search(r'docker build.*"\$\{ROOT\}/lb"', line)
                and ("--build-context pins=" not in line or "--build-context standalone=" not in line)]
        self.assertFalse(bare, f"an lb build in gates.sh without the pins context: {bare}")

    def test_every_documented_or_scripted_lb_build_passes_the_pins(self):
        sites = [REPO / "lb/tests/demo/up.sh", REPO / "CLAUDE.md", REPO / "AGENTS.md", REPO / "README.md", REPO / "SETUP.md",
                 *sorted((REPO / "docs").rglob("*.md"))]
        lb_build = re.compile(r"docker build\b[^\n`]*?(?:\s|/)(?:lb|\.|\"\$lb\")(?:\s|`|$|\\)")
        bad = []
        for f in sites:
            for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                m = lb_build.search(line)
                if m and ("lb" in line) and ("pins=" not in line or "standalone=" not in line):
                    bad.append(f"{f.relative_to(REPO)}:{n}: {line.strip()}")
        self.assertFalse(bad, "an lb image build without both --build-context pins=…/deploy/images and standalone=…/deploy/standalone:\n" + "\n".join(bad))


if __name__ == "__main__":
    unittest.main()
