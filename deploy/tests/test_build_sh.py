"""deploy/images/build.sh as the GATEWAY drives it — an image built once on a free head and saved into its images store.

An image's archive lives in a STORE (a box's `boxes.<b>.storage.images`, as that box sees it; two boxes naming one shared drive see one store), at its
ONE standard path:

    <images>/<engine>/<build>/<ref>/        ref = the git blob id (40 hex) of the pin file the image is built from
        image.tar                           `docker save` of the tag
        .verified                           ONE JSON line written last: {"kind", "tag", "ref", "id", "bytes"}

so the same pin always lands in the same dir and a changed pin in a new one. The gateway (vllm_lb/provision.py) runs,
from its own image (/deploy/images):

    build.sh <engine> <build> <accelerator> ref                    the pin's blob id, nothing dialled
    build.sh <engine> <build> <accelerator> remote <head>          ONE build on the head, copied nowhere
    build.sh <engine> <build> <accelerator> store <box> <images>   the head's build saved into its store, once

(each other box then gets the stored archive into its own docker from the gateway, vllm_lb/provision.py `ImageStep`)

with its own ssh (`BOX_SSH`: the pinned key and known_hosts — cluster_exec.ssh_argv). Run for real with a fake `docker`
and `ssh` that record their argv: nothing is built or dialled.

    docker run --rm -v "$PWD":/repo:ro -w /repo python:3.12-slim python -m unittest discover -s deploy/tests
"""
from __future__ import annotations

import hashlib
import json
import stat
import unittest
from pathlib import Path

from test_engine_images import BUILD, PINS, REPO, Fakes, matrix_tag, remote, run, scratch

PIN = REPO / "deploy/images/tensorfold/native.nvidia-sm121.env"
CELL = ["tensorfold", "native", "nvidia-sm121"]


def blob_id(path: Path) -> str:
    """`git hash-object <file>`: sha1 over "blob <size>\\0" + the bytes."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class TheRef(unittest.TestCase):

    def test_ref_is_the_pin_files_git_blob_id_and_dials_nothing(self):
        fakes = Fakes(scratch(self))
        r = run(BUILD, [*CELL, "ref"], fakes)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, blob_id(PIN)), r.stderr)
        self.assertEqual(fakes.calls(), [], "ref reads the pin file only")


class TheGatewaysSsh(unittest.TestCase):

    def test_box_ssh_replaces_the_ssh_command_word_for_word(self):
        fakes = Fakes(scratch(self), image_id=PINS[tuple(CELL)]["BASE_ID"])
        ssh = f"{fakes.bin}/ssh -i /run/k -o UserKnownHostsFile=/run/kh -o BatchMode=yes"
        r = run(BUILD, [*CELL, "remote", "box-a"], fakes, env={"BOX_SSH": ssh})
        self.assertEqual(r.returncode, 0, r.stderr)
        calls = [c for c in fakes.calls() if c[0] == "ssh"]
        self.assertTrue(calls)
        for c in calls:
            self.assertEqual(c[1:7], ["-i", "/run/k", "-o", "UserKnownHostsFile=/run/kh", "-o", "BatchMode=yes"], c)
            self.assertEqual(c[7:9], ["--", "box-a"], "the box follows `--`: never read as an ssh option")


    def test_an_unset_box_ssh_is_refused_naming_it_before_anything_is_dialled(self):
        for action in (["remote", "box-a"], ["store", "box-a", "/srv/images"], ["ship"], ["check"]):
            with self.subTest(action=action[0]):
                fakes = Fakes(scratch(self), image_id=PINS[tuple(CELL)]["BASE_ID"])
                r = run(BUILD, [*CELL, *action], fakes, env={"BOX_SSH": None, "BOXES": "box-a box-b"})
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("BOX_SSH is not set", r.stderr)
                self.assertEqual([c for c in fakes.calls() if c[0] == "ssh"], [], "nothing dialled")

    def test_actions_that_dial_nothing_need_no_box_ssh(self):
        for action in ("tag", "ref", "pin"):
            with self.subTest(action=action):
                r = run(BUILD, [*CELL, action], Fakes(scratch(self)), env={"BOX_SSH": None})
                self.assertEqual(r.returncode, 0, r.stderr)


class OneBuildCopiedNowhere(unittest.TestCase):

    def test_remote_on_the_head_alone_builds_once_and_loads_nothing_anywhere(self):
        fakes = Fakes(scratch(self), image_id=PINS[tuple(CELL)]["BASE_ID"])
        r = run(BUILD, [*CELL, "remote", "box-a"], fakes)
        self.assertEqual(r.returncode, 0, r.stderr)
        calls = remote(fakes)
        self.assertEqual([b for b, cmd in calls if "docker build" in cmd], ["box-a"])
        self.assertFalse([c for b, c in calls if "docker load" in c or "docker save" in c], calls)


def words_of(cmd: str) -> list[str]:
    """The words a box's login shell makes of `cmd` — parsed by bash itself (`printf %q` writes $'…' for a newline)."""
    import subprocess
    r = subprocess.run(["bash", "-c", 'eval "set -- $1"; printf "%s\\0" "$@"', "_", cmd], capture_output=True,
                       text=True, check=True)
    return r.stdout.split("\0")[:-1]


def remote_script(fakes: Fakes, verb: str) -> list[tuple[str, list[str]]]:
    """Each ssh call whose box command is `bash -c <script> <verb> …`, as (box, the words after the script)."""
    out = []
    for box, cmd in remote(fakes):
        words = words_of(cmd)
        if words[:2] == ["bash", "-c"] and words[3:4] == [verb]:
            out.append((box, words))
    return out


class TheStore(unittest.TestCase):
    """`store <box> <images>`: the box saves its build into its store at the standard path — atomically (a `.partial`
    dir renamed into place once `.verified` is written), once (a dir whose `.verified` is there already is left as it
    is), and never into a store root that is not there (box setup creates no directory; neither does this)."""

    def _store(self, images: str, box: str = "box-a"):
        fakes = Fakes(scratch(self))
        r = run(BUILD, [*CELL, "store", box, images], fakes)
        return fakes, r

    def test_store_runs_one_script_on_the_box_naming_the_standard_dir_and_the_tag(self):
        fakes, r = self._store("/srv/images")
        self.assertEqual(r.returncode, 0, r.stderr)
        [(box, words)] = remote_script(fakes, "store")
        self.assertEqual(box, "box-a")
        tag = matrix_tag(*CELL, "linux/arm64")
        self.assertEqual(words[3:], ["store", "/srv/images", f"tensorfold/native/{blob_id(PIN)}", tag, blob_id(PIN)])
        self.assertFalse([c for c in fakes.calls() if c[0] == "docker"], "nothing runs on the gateway's host")

    def test_the_store_script_saves_renames_and_writes_verified_last(self):
        fakes, _ = self._store("/srv/images")
        [(_, words)] = remote_script(fakes, "store")
        script = words[2]
        for needle in ('.partial', 'docker save -o', '.verified', 'mv '):
            self.assertIn(needle, script)
        written = script.index('>"$d.partial/.verified"')
        self.assertLess(script.index("docker save -o"), written, "verified only once the save is whole")
        self.assertLess(written, script.index('mv "$d.partial" "$d"'), "renamed into place only once verified")

    def test_store_needs_a_box_and_a_dir_as_the_box_sees_it(self):
        for verb in ("store",):
            for args in ([], ["box-a"], ["box-a", "relative/dir"], ["box-a", "/srv/images", "extra"]):
                fakes = Fakes(scratch(self))
                r = run(BUILD, [*CELL, verb, *args], fakes)
                self.assertEqual(r.returncode, 2, (verb, args, r.stderr))
                self.assertEqual(fakes.calls(), [], args)

    def test_a_home_relative_store_is_expanded_on_the_box_not_here(self):
        fakes, r = self._store("~/images")
        self.assertEqual(r.returncode, 0, r.stderr)
        [(_, words)] = remote_script(fakes, "store")
        self.assertEqual(words[4], "~/images")
        self.assertIn('$HOME', words[2])


class TheStoreScriptRunsAsSaid(unittest.TestCase):
    """The store script runs for real in a local bash, `docker` a fake: what lands on disk is the standard
    layout, and a second store of the same pin changes nothing."""

    def _script(self, verb: str) -> list[str]:
        fakes = Fakes(scratch(self))
        r = run(BUILD, [*CELL, verb, "box-a", "/x"], fakes)
        self.assertEqual(r.returncode, 0, r.stderr)
        [(_, words)] = remote_script(fakes, verb)
        return words

    def _docker(self, root: Path, image_id: str) -> Path:
        bin_dir = root / "bin"
        bin_dir.mkdir()
        d = bin_dir / "docker"
        d.write_text("#!/bin/sh\n"
                     f"echo \"$*\" >> '{root}/docker.log'\n"
                     "case \"$1 $2\" in\n"
                     f"  'image inspect') echo '{image_id}' ;;\n"
                     "  'save -o') printf 'TARBYTES' > \"$3\" ;;\n"
                     "esac\n")
        d.chmod(d.stat().st_mode | stat.S_IEXEC)
        return bin_dir

    def test_store_leaves_the_standard_dir_with_its_verified_line(self):
        import subprocess
        root = scratch(self)
        images = root / "images"
        images.mkdir()
        words = self._script("store")
        bin_dir = self._docker(root, "sha256:" + "b" * 64)
        args = [images.as_posix() if w == "/x" else w for w in words]
        r = subprocess.run(args, env={"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(root)}, capture_output=True,
                           text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        d = images / "tensorfold" / "native" / blob_id(PIN)
        self.assertEqual(sorted(p.name for p in d.iterdir()), [".verified", "image.tar"])
        said = json.loads((d / ".verified").read_text())
        self.assertEqual(said, {"kind": "image", "tag": matrix_tag(*CELL, "linux/arm64"), "ref": blob_id(PIN),
                                "id": "sha256:" + "b" * 64, "bytes": len("TARBYTES")})
        self.assertEqual(json.loads(r.stdout.strip().splitlines()[-1]), said)
        self.assertFalse(list(images.rglob("*.partial")))
        # once: a second store finds it there and saves nothing
        (root / "docker.log").unlink()
        r = subprocess.run(args, env={"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(root)}, capture_output=True,
                           text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("save", (root / "docker.log").read_text() if (root / "docker.log").exists() else "")

    def test_two_stores_into_one_shared_store_at_once_save_once_and_both_succeed(self):
        """REVIEW r25: two jobs storing one image into a shared store — the second waits on `<ref>.lock`, then finds
        `.verified` and saves nothing; it never `rm -rf`s the first one's `.partial` mid-save. 12 rounds."""
        import concurrent.futures
        import subprocess
        words = self._script("store")
        for i in range(12):
            with self.subTest(round=i):
                root = scratch(self)
                images = root / "images"
                images.mkdir()
                bin_dir = root / "bin"
                bin_dir.mkdir()
                d = bin_dir / "docker"
                d.write_text("#!/bin/sh\n"
                             f"echo \"$*\" >> '{root}/docker.log'\n"
                             "case \"$1 $2\" in\n"
                             f"  'image inspect') echo 'sha256:{'b' * 64}' ;;\n"
                             "  'save -o') sleep 0.3; printf 'TARBYTES' > \"$3\" ;;\n"
                             "esac\n")
                d.chmod(d.stat().st_mode | stat.S_IEXEC)
                args = [images.as_posix() if w == "/x" else w for w in words]
                env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(root)}
                with concurrent.futures.ThreadPoolExecutor(2) as pool:
                    rs = list(pool.map(lambda _: subprocess.run(args, env=env, capture_output=True, text=True),
                                       range(2)))
                self.assertEqual([r.returncode for r in rs], [0, 0], [r.stderr for r in rs])
                ref = images / "tensorfold" / "native" / blob_id(PIN)
                self.assertEqual(sorted(p.name for p in ref.iterdir()), [".verified", "image.tar"])
                self.assertEqual((ref / "image.tar").read_text(), "TARBYTES")
                self.assertEqual(rs[0].stdout.strip().splitlines()[-1], rs[1].stdout.strip().splitlines()[-1])
                saves = [ln for ln in (root / "docker.log").read_text().splitlines() if ln.startswith("save")]
                self.assertEqual(len(saves), 1, "saved once")
                self.assertFalse(list(images.rglob("*.partial")))

    def test_store_into_a_root_that_is_not_there_is_refused_and_makes_nothing(self):
        import subprocess
        root = scratch(self)
        words = self._script("store")
        bin_dir = self._docker(root, "sha256:" + "b" * 64)
        missing = root / "not-mounted"
        args = [missing.as_posix() if w == "/x" else w for w in words]
        r = subprocess.run(args, env={"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(root)}, capture_output=True,
                           text=True)
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn(missing.as_posix(), r.stderr)
        self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
