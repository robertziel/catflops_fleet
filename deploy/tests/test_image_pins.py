"""deploy/images pin standard — what makes a pin file a pin, held over EVERY committed pin.

A pin (`deploy/images/<engine>/<build>.<accelerator>.env`) says which bits an image is built from. Two things make it
reproducible, and the standard is exactly those two:

  1. every source tree it names is fixed to a commit: each `<X>_REPO` has an `<X>_REF` of 40 lowercase hex — a
     branch, a tag or a short sha can move or collide, a full commit id cannot (a `_TAG` beside it is a label only);
  2. its BASE is pinned BY REGISTRY DIGEST: `<name>@sha256:<64 hex>` (a name without a registry host is Docker Hub's,
     as docker itself reads it). A `name:tag` can be re-pushed under the same name.

ONE BASE IS NOT ON A REGISTRY YET (the TensorFold native build's, a recipe's published image loaded under a local name
on each box: its full registry digest is an operator value nobody has supplied). That is not exempted from the
standard: the standard has ONE way to say it — `BASE_DIGEST=unknown`, with BASE_ID holding the local copy to its exact
config digest. A pin saying so is INCOMPLETE: `build.sh … pin` prints `incomplete: …`, and the recipe check reads that
as "not available to install yet". A local-name BASE without the statement, or the statement beside a digest BASE, is
refused. The day the digest is known it replaces BASE and the statement goes.

The rule lives in ONE place, deploy/images/build.sh (it refuses a pin that breaks it before any action, and its `pin`
action prints complete/incomplete); these tests drive it on every committed pin and on planted bad ones.

    docker run --rm -v "$PWD":/repo:ro -w /repo python:3.12-slim python -m unittest discover -s deploy/tests
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "deploy" / "images"
DIGEST = "sha256:" + "a" * 64
REF = "0123456789abcdef0123456789abcdef01234567"
LOCAL_ID = "sha256:" + "b" * 64


def committed_pins() -> list[Path]:
    """Every pin file in the tree — the test runs on the checkout's files (git is not in the test image), so an
    uncommitted pin is held to the standard too."""
    return sorted(IMAGES.glob("*/*.env"))


def pin_action(images: Path, engine: str, build: str, accelerator: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(images / "build.sh"), engine, build, accelerator, "pin"],
                          env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/home/tester"},
                          capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)


def cell(path: Path) -> tuple[str, str, str]:
    build, _, accelerator = path.name[:-len(".env")].rpartition(".")
    return path.parent.name, build, accelerator


class EveryCommittedPin(unittest.TestCase):
    def test_every_committed_pin_meets_the_standard(self):
        pins = committed_pins()
        self.assertGreaterEqual(len(pins), 1)
        for p in pins:
            with self.subTest(pin=str(p.relative_to(REPO))):
                r = pin_action(IMAGES, *cell(p))
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertRegex(r.stdout.strip(), r"^(complete|incomplete: .+)$")

    def test_the_only_incomplete_pin_is_the_native_base_awaiting_its_registry_digest(self):
        incomplete = {}
        for p in committed_pins():
            r = pin_action(IMAGES, *cell(p))
            if r.stdout.startswith("incomplete"):
                incomplete[str(p.relative_to(REPO))] = r.stdout.strip()
        self.assertEqual(list(incomplete), ["deploy/images/tensorfold/native.nvidia-sm121.env"])
        self.assertIn("BASE registry digest unknown", next(iter(incomplete.values())))


class Planted(unittest.TestCase):
    """Planted pins in a copy of deploy/images."""

    def _tree(self) -> Path:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        shutil.copytree(IMAGES, root / "deploy/images")
        return root / "deploy/images"

    def _run(self, body: str) -> subprocess.CompletedProcess:
        images = self._tree()
        (images / "sglang/fleet.4.nvidia-sm121.env").write_text(body)
        return pin_action(images, "sglang", "fleet.4", "nvidia-sm121")

    def _refused(self, body: str, line: int, said: str):
        r = self._run(body)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn(f"deploy/images/sglang/fleet.4.nvidia-sm121.env line {line}", r.stderr)
        self.assertIn(said, r.stderr)


class TheStandardRefuses(Planted):
    """Each bad pin refused naming the file and the line."""

    def test_a_short_ref_is_refused(self):
        self._refused(f"PLATFORM=linux/arm64\nBASE=x/y@{DIGEST}\nTF_REPO=https://example.invalid/t.git\n"
                      "TF_REF=db28187\n", 4, "TF_REF")

    def test_a_branch_or_tag_ref_is_refused(self):
        self._refused(f"PLATFORM=linux/arm64\nBASE=x/y@{DIGEST}\nTF_REPO=https://example.invalid/t.git\n"
                      "TF_REF=main\n", 4, "40")

    def test_an_uppercase_ref_is_refused(self):
        self._refused(f"PLATFORM=linux/arm64\nBASE=x/y@{DIGEST}\nTF_REPO=https://example.invalid/t.git\n"
                      f"TF_REF={REF.upper()}\n", 4, "TF_REF")

    def test_a_repo_without_a_ref_is_refused(self):
        self._refused(f"PLATFORM=linux/arm64\nBASE=x/y@{DIGEST}\n# the tree\nXG_REPO=https://example.invalid/x\n"
                      "XG_TAG=v1\n", 4, "XG_REF")

    def test_a_name_tag_base_is_refused(self):
        self._refused("PLATFORM=linux/arm64\nBASE=lmsysorg/sglang:latest\n", 2, "sha256")

    def test_a_base_with_a_tag_and_a_digest_is_refused(self):
        self._refused(f"PLATFORM=linux/arm64\nBASE=x/y:v1@{DIGEST}\n", 2, "sha256")

    def test_a_short_digest_is_refused(self):
        self._refused("PLATFORM=linux/arm64\nBASE=x/y@sha256:e188128d\n", 2, "sha256")

    def test_a_local_base_without_the_unknown_statement_is_refused_even_with_its_id(self):
        self._refused(f"PLATFORM=linux/arm64\nBASE=local-name:tag\nBASE_ID={LOCAL_ID}\n", 2, "BASE_DIGEST=unknown")

    def test_the_unknown_statement_needs_the_local_id(self):
        self._refused("PLATFORM=linux/arm64\nBASE=local-name:tag\nBASE_DIGEST=unknown\n", 3, "BASE_ID")

    def test_the_unknown_statement_beside_a_digest_base_is_refused(self):
        # A valid BASE_ID beside it, so only the "beside a digest BASE" rule can refuse it.
        self._refused(f"PLATFORM=linux/arm64\nBASE=x/y@{DIGEST}\nBASE_ID={LOCAL_ID}\nBASE_DIGEST=unknown\n", 4,
                      "BASE_DIGEST=unknown beside a digest BASE: drop the statement")

    def test_base_digest_says_only_unknown(self):
        self._refused(f"PLATFORM=linux/arm64\nBASE=local-name:tag\nBASE_ID={LOCAL_ID}\nBASE_DIGEST={DIGEST}\n", 4,
                      "unknown")

    def test_a_malformed_base_id_is_refused(self):
        self._refused("PLATFORM=linux/arm64\nBASE=local-name:tag\nBASE_ID=sha256:5eb5\nBASE_DIGEST=unknown\n", 3,
                      "BASE_ID")


class TheStandardAccepts(Planted):
    def test_a_digest_base_and_full_refs_is_complete(self):
        r = self._run(f"PLATFORM=linux/arm64\nBASE=ghcr.io/o/n@{DIGEST}\nA_REPO=https://example.invalid/a.git\n"
                      f"A_REF={REF}\nB_REPO=https://example.invalid/b\nB_TAG=v0.2.8\nB_REF={REF}\n")
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "complete"), r.stderr)

    def test_a_docker_hub_name_counts_as_its_registry(self):
        r = self._run(f"PLATFORM=linux/arm64\nBASE=lmsysorg/sglang@{DIGEST}\n")
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "complete"), r.stderr)

    def test_a_stated_unknown_digest_is_incomplete_not_refused(self):
        r = self._run(f"PLATFORM=linux/arm64\nBASE=local-name:tag\nBASE_ID={LOCAL_ID}\nBASE_DIGEST=unknown\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "incomplete: BASE registry digest unknown (BASE_DIGEST=unknown): "
                                           "local-name:tag is held to BASE_ID only")

    def test_pin_dials_nothing_and_needs_no_matrix(self):
        """`pin` reads the file and stops: no image-tag lookup, no docker, no ssh."""
        images = self._tree()
        (images / "image-tag.sh").write_text("echo called >&2; exit 9\n")
        (images / "sglang/fleet.4.nvidia-sm121.env").write_text(f"PLATFORM=linux/arm64\nBASE=x/y@{DIGEST}\n")
        r = pin_action(images, "sglang", "fleet.4", "nvidia-sm121")
        self.assertEqual((r.returncode, r.stdout.strip(), r.stderr), (0, "complete", ""))
