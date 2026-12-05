"""lb/cluster/fetch-checkpoint — a pinned Hugging Face checkpoint fetched, verified file by file and renamed into place.

The script is the ONE fetcher of the fleet: the gateway runs it when a dropped recipe's model is on no box
(vllm_lb/provision.py), deploy/stage-checkpoint.sh runs it by hand. These tests run it for real against a tiny fake
hub on loopback (lb/tests/demo/fake_hub.py: the two routes the script uses — the tree API and `resolve` — with Range, a
gated mode and a corrupted-file mode), so no test touches the network. Stdlib only, like the rest of this suite.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "lb" / "tests" / "demo"))
from fake_hub import FakeHub as _FakeHub  # noqa: E402  (the one fake hub, shared with the lb suite and the demo)
SCRIPT = REPO / "lb" / "cluster" / "fetch-checkpoint"
REV = "0123456789abcdef0123456789abcdef01234567"
TOKEN = "hf_test_token_never_printed"


class FakeHub(_FakeHub):
    """The shared loopback hub (lb/tests/demo/fake_hub.py) serving `org/Model` at REV, gated with TOKEN when asked."""

    def __init__(self, gated: bool = False, tls: bool = False):
        super().__init__("org/Model", REV, gated=gated, token=TOKEN, tls=tls)


def run(args, env=None, timeout=60, stdin: str | None = None):
    """The script, as the gateway runs it: python3 -I, a clean environment plus `env`; `stdin` fed to it."""
    base = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    return subprocess.run([sys.executable, "-I", str(SCRIPT), *args], capture_output=True, text=True,
                          env={**base, **(env or {})}, timeout=timeout, input=stdin)


def last_json(proc) -> dict:
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    return json.loads(lines[-1]) if lines else {}


def held_by_another(test, dest: Path, args: list, finish) -> subprocess.CompletedProcess:
    """`args` run while this test holds `<dest>.lock` (as another job would): after 1 s it has written no `.partial`;
    then `finish()` puts a whole copy at `dest` and the lock is let go. The finished run."""
    import fcntl
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(f"{dest}.lock", os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        base = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        p = subprocess.Popen([sys.executable, "-I", str(SCRIPT), *args], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=base)
        time.sleep(1.0)
        test.assertIsNone(p.poll(), "it waits while another job holds the folder")
        test.assertFalse(Path(f"{dest}.partial").exists(), "and writes nothing meanwhile")
        finish()
    finally:
        os.close(fd)
    out, err = p.communicate(timeout=60)
    return subprocess.CompletedProcess(p.args, p.returncode, out, err)


class FetchCheckpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.hub = FakeHub()
        self.addCleanup(self.hub.close)
        self.dest = self.tmp / "hub" / "models--org--Model" / "snapshots" / REV

    def fetch(self, *extra, env=None, hub=None):
        """The fetch against `hub`; a TLS hub's certificate is trusted the way an operator's private CA would be
        (SSL_CERT_FILE, read by OpenSSL itself — `python -I` leaves it alone)."""
        hub = hub or self.hub
        trust = {"SSL_CERT_FILE": hub.cafile} if hub.cafile else {}
        return run(["fetch", "--repo", "org/Model", "--revision", REV, "--dest", str(self.dest),
                    "--endpoint", hub.url, *extra], env={**trust, **(env or {})})

    def test_a_fetch_lands_whole_verified_and_renamed_with_progress(self):
        proc = self.fetch()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(last_json(proc)["state"], "fetched")
        for path, data in self.hub.files.items():
            self.assertEqual((self.dest / path).read_bytes(), data, path)
        verified = json.loads((self.dest / ".verified").read_text())
        self.assertEqual((verified["repo"], verified["revision"]), ("org/Model", REV))
        self.assertTrue((self.dest / ".hf-manifest.json").is_file())
        self.assertFalse(Path(f"{self.dest}.partial").exists())
        progress = [ln.split() for ln in proc.stdout.splitlines() if ln.startswith("progress ")]
        self.assertTrue(progress, "a fetch reports progress lines")
        total = sum(len(d) for d in self.hub.files.values())
        self.assertEqual(progress[-1][1:], [str(total), str(total)])

    def test_one_corrupted_file_fails_keeps_the_partial_and_a_rerun_refetches_only_it(self):
        self.hub.corrupt = {"model-00001.safetensors"}
        proc = self.fetch()
        self.assertNotEqual(proc.returncode, 0)
        answer = last_json(proc)
        self.assertFalse(answer["ok"])
        self.assertIn("model-00001.safetensors", answer["error"])
        part = Path(f"{self.dest}.partial")
        self.assertTrue(part.is_dir(), "the .partial is kept")
        self.assertFalse(self.dest.exists())
        self.assertFalse((part / ".verified").exists())
        self.hub.corrupt, self.hub.gets = set(), []
        proc = self.fetch()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual([g[0] for g in self.hub.gets], ["model-00001.safetensors"])
        self.assertTrue((self.dest / ".verified").is_file())

    def test_a_cut_fetch_resumes_each_file_where_it_stopped(self):
        """A restart mid-fetch: the .partial holds half a file; the rerun asks for the rest only (Range)."""
        part = Path(f"{self.dest}.partial")
        (part / "sub").mkdir(parents=True)
        half = self.hub.files["model-00001.safetensors"][:100_000]
        (part / "model-00001.safetensors").write_bytes(half)
        for path in ("config.json", ".gitattributes", "sub/model-00002.safetensors"):
            (part / path).write_bytes(self.hub.files[path])
        proc = self.fetch()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(self.hub.gets, [("model-00001.safetensors", 100_000)])
        self.assertEqual((self.dest / "model-00001.safetensors").read_bytes(),
                         self.hub.files["model-00001.safetensors"])

    def verify_only(self, manifest: list | None, *extra):
        """`fetch --verify-only` as the gateway runs it on a box: the pinned manifest on stdin (`--manifest -`), no
        endpoint, no token — the box never asks the hub."""
        args = ["fetch", "--verify-only", "--repo", "org/Model", "--revision", REV, "--dest", str(self.dest), *extra]
        if manifest is None:
            return run(args)
        return run([*args, "--manifest", "-"], stdin=json.dumps(manifest))

    def test_verify_only_on_a_good_folder_downloads_nothing(self):
        self.assertEqual(self.fetch().returncode, 0)
        (self.dest / ".verified").unlink()
        (self.dest / ".hf-manifest.json").unlink()
        self.hub.auth = []
        proc = self.verify_only(self.hub.manifest())
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(last_json(proc)["state"], "verified")
        self.assertEqual(self.hub.auth, [], "the hub is never asked")
        self.assertTrue((self.dest / ".verified").is_file())
        self.assertEqual(json.loads((self.dest / ".hf-manifest.json").read_text()), self.hub.manifest(),
                         "the manifest it was given is kept beside the stamp")

    def test_verify_only_on_a_bad_folder_fails_and_writes_no_stamp(self):
        self.assertEqual(self.fetch().returncode, 0)
        (self.dest / ".verified").unlink()
        (self.dest / "config.json").write_bytes(b'{"model_type": "tampered"}')
        self.hub.auth = []
        proc = self.verify_only(self.hub.manifest())
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("config.json", last_json(proc)["error"])
        self.assertFalse((self.dest / ".verified").exists())
        self.assertEqual(self.hub.auth, [])

    def test_verify_only_never_trusts_a_manifest_found_in_the_folder_it_judges(self):
        """REVIEW r4794806609: another revision copied in WITH its own self-consistent `.hf-manifest.json` was stamped
        as the pinned one. The folder is judged against the manifest it is GIVEN (the pinned repo@revision's, fetched
        by the gateway) and the mismatch is named; nothing is stamped."""
        other = {**self.hub.files, "model-00001.safetensors": b"another revision's weights"}
        self.dest.mkdir(parents=True)
        for path, data in other.items():
            (self.dest / path).parent.mkdir(parents=True, exist_ok=True)
            (self.dest / path).write_bytes(data)
        (self.dest / ".hf-manifest.json").write_text(json.dumps(self.hub.manifest(other)))
        proc = self.verify_only(self.hub.manifest())
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        error = last_json(proc)["error"]
        self.assertIn("model-00001.safetensors", error)
        self.assertIn(f"org/Model@{REV[:12]}", error)
        self.assertFalse((self.dest / ".verified").exists())

    def test_verify_only_without_a_manifest_is_refused_whatever_the_folder_holds(self):
        """With no `--manifest` there is nothing to judge against: refused naming the flag — never the folder's own
        `.hf-manifest.json`, never the hub (a box holds no token and may reach no hub)."""
        self.assertEqual(self.fetch().returncode, 0)
        (self.dest / ".verified").unlink()
        self.hub.auth = []
        for extra in ((), ("--endpoint", self.hub.url)):
            with self.subTest(extra=extra):
                proc = self.verify_only(None, *extra)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("--manifest", last_json(proc)["error"])
                self.assertFalse((self.dest / ".verified").exists())
        self.assertEqual(self.hub.auth, [])

    def test_verify_only_with_a_manifest_and_an_endpoint_is_refused_and_asks_no_hub(self):
        """`--verify-only` asks no hub: given a manifest AND an endpoint it is refused naming why, before the folder is
        judged or the hub asked — the box's half never reaches the hub, even when told where one is."""
        self.assertEqual(self.fetch().returncode, 0)
        (self.dest / ".verified").unlink()
        self.hub.auth = []
        proc = self.verify_only(self.hub.manifest(), "--endpoint", self.hub.url)
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("--verify-only asks no hub", last_json(proc)["error"])
        self.assertFalse((self.dest / ".verified").exists())
        self.assertEqual(self.hub.auth, [])

    def test_the_manifest_verb_prints_the_pinned_revisions_manifest_with_the_token_it_holds(self):
        """The gateway's half of a verify in place: `manifest` asks the hub for repo@revision with the gateway's
        token over its network, and prints it — what `fetch --verify-only --manifest -` is then given on a box."""
        hub = FakeHub(gated=True, tls=True)
        self.addCleanup(hub.close)
        token = self.tmp / "hf_token"
        args = ["manifest", "--repo", "org/Model", "--revision", REV, "--endpoint", hub.url, "--gated"]
        trust = {"SSL_CERT_FILE": hub.cafile}
        proc = run(args, env={**trust, "HF_TOKEN_FILE": str(token)})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("HF_TOKEN_FILE", last_json(proc)["error"])
        token.write_text(TOKEN)
        proc = run(args, env={**trust, "HF_TOKEN_FILE": str(token)})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(last_json(proc), {"ok": True, "manifest": hub.manifest()})
        self.assertNotIn(TOKEN, proc.stdout + proc.stderr)
        self.assertEqual(hub.gets, [], "no file is downloaded")

    def test_a_present_folder_is_said_present_and_nothing_is_fetched(self):
        self.assertEqual(self.fetch().returncode, 0)
        self.hub.gets = []
        proc = self.fetch()
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(last_json(proc)["state"], "present")
        self.assertEqual(self.hub.gets, [])

    def test_a_folder_stamped_for_another_checkpoint_is_refused_naming_both(self):
        """Present means its `.verified` names THIS repo and revision: a stamp naming another is refused — never said
        present, never fetched over."""
        self.dest.mkdir(parents=True)
        (self.dest / ".verified").write_text(json.dumps({"repo": "org/Model", "revision": "f" * 40}))
        proc = self.fetch()
        self.assertNotEqual(proc.returncode, 0)
        error = last_json(proc)["error"]
        self.assertIn("revision", error)
        self.assertIn("f" * 12, error)
        self.assertEqual(self.hub.gets, [])

    def test_gated_with_no_token_file_fails_naming_hf_token_file_then_the_file_lets_it_through(self):
        hub = FakeHub(gated=True, tls=True)
        self.addCleanup(hub.close)
        token = self.tmp / "secrets" / "hf_token"
        env = {"HF_TOKEN_FILE": str(token)}
        proc = self.fetch("--gated", env=env, hub=hub)
        self.assertNotEqual(proc.returncode, 0)
        error = last_json(proc)["error"]
        self.assertIn("model is gated", error)
        self.assertIn("HF_TOKEN_FILE", error)
        self.assertEqual(hub.gets, [], "no download is tried without the token")
        token.parent.mkdir()
        token.write_text(TOKEN + "\n")
        proc = self.fetch("--gated", env=env, hub=hub)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn(TOKEN, proc.stdout + proc.stderr, "the token is never printed")
        self.assertTrue((self.dest / ".verified").is_file())

    def test_gated_with_hf_token_file_unset_names_the_variable(self):
        proc = self.fetch("--gated", env={})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("HF_TOKEN_FILE", last_json(proc)["error"])

    def test_a_hub_refusal_names_the_token_file(self):
        """Not marked gated, but the hub answers 401: the error says a token is needed, naming the variable."""
        hub = FakeHub(gated=True)
        self.addCleanup(hub.close)
        proc = self.fetch(env={}, hub=hub)
        self.assertNotEqual(proc.returncode, 0)
        error = last_json(proc)["error"]
        self.assertIn("401", error)
        self.assertIn("HF_TOKEN_FILE", error)

    def test_the_token_goes_only_to_the_hub(self):
        hub = FakeHub(gated=True, tls=True)
        self.addCleanup(hub.close)
        token = self.tmp / "hf_token"
        token.write_text(TOKEN)
        self.assertEqual(self.fetch("--gated", env={"HF_TOKEN_FILE": str(token)}, hub=hub).returncode, 0)
        self.assertTrue(all(a == f"Bearer {TOKEN}" for a in hub.auth))

    def test_a_token_is_never_sent_to_a_plain_http_endpoint(self):
        """Security review (2026-12-03): an http `--endpoint` (HF_ENDPOINT, a mirror) would carry the bearer token in
        cleartext. With a token in hand — gated, or a token file present for an ungated repo, which is sent too — a
        non-https endpoint is refused naming it, before the hub is asked anything. Without a token, http is a choice
        that leaks nothing (the loopback mirror the demo runs)."""
        token = self.tmp / "hf_token"
        token.write_text(TOKEN)
        for hub, extra in ((FakeHub(gated=True), ("--gated",)), (FakeHub(), ())):
            self.addCleanup(hub.close)
            with self.subTest(gated=bool(extra)):
                proc = self.fetch(*extra, env={"HF_TOKEN_FILE": str(token)}, hub=hub)
                self.assertNotEqual(proc.returncode, 0)
                error = last_json(proc)["error"]
                self.assertIn(hub.url, error)
                self.assertIn("https", error)
                self.assertEqual(hub.auth, [], "the hub is never asked: no token crossed in the clear")
                self.assertNotIn(TOKEN, proc.stdout + proc.stderr)
        tls = FakeHub(tls=True)
        self.addCleanup(tls.close)
        self.assertEqual(self.fetch(env={"HF_TOKEN_FILE": str(token)}, hub=tls).returncode, 0, "https carries it")

    def test_a_revision_is_a_full_commit_and_a_repo_is_org_slash_name(self):
        for args, word in ((["--revision", "main"], "revision must be the full 40-hex commit"),
                           (["--repo", "../x"], "repo must be <org>/<name>"),
                           (["--repo", "org/.."], "repo must be <org>/<name>"),
                           (["--repo", "org/Model/x"], "repo must be <org>/<name>")):
            with self.subTest(word=word):
                base = {"--repo": "org/Model", "--revision": REV, "--dest": str(self.dest),
                        "--endpoint": self.hub.url}
                base[args[0]] = args[1]
                proc = run(["fetch", *[x for kv in base.items() for x in kv]])
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(word, last_json(proc)["error"])
                self.assertEqual(self.hub.auth, [], "refused before the hub is asked anything")

    def test_a_manifest_path_that_climbs_out_is_refused(self):
        self.hub.files["../escape"] = b"x"
        proc = self.fetch()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("../escape", last_json(proc)["error"])
        self.assertFalse((self.tmp / "hub" / "models--org--Model" / "escape").exists())

    def test_a_next_page_on_another_host_is_refused_and_never_sent_the_token(self):
        """REVIEW r25: the tree's `Link: rel="next"` is followed only on the endpoint's own scheme and host — a next
        page elsewhere is refused in words, and that host never sees the hub's token."""
        other = FakeHub()
        self.addCleanup(other.close)
        hub = FakeHub(gated=True, tls=True)
        self.addCleanup(hub.close)
        hub.next_page = f"{other.url}/api/models/org/Model/tree/{REV}?cursor=2"
        token = self.tmp / "hf_token"
        token.write_text(TOKEN)
        proc = self.fetch("--gated", env={"HF_TOKEN_FILE": str(token)}, hub=hub)
        self.assertNotEqual(proc.returncode, 0)
        error = last_json(proc)["error"]
        self.assertIn("next page on another host", error)
        self.assertIn(other.url, error)
        self.assertEqual(other.auth, [], "the other host is never asked")
        self.assertFalse(self.dest.exists())

    def test_a_redirect_to_another_host_carries_no_token(self):
        """The hub's file redirects to a CDN host (another port is another host): the CDN gets no Authorization, the
        hub gets the token."""
        hub = FakeHub(gated=True, tls=True)
        self.addCleanup(hub.close)
        cdn = _FakeHub("org/Model", REV, hub.files)
        self.addCleanup(cdn.close)
        hub.redirect = cdn.url
        token = self.tmp / "hf_token"
        token.write_text(TOKEN)
        proc = self.fetch("--gated", env={"HF_TOKEN_FILE": str(token)}, hub=hub)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue(cdn.gets, "the files came off the CDN")
        self.assertEqual(set(cdn.auth), {None}, "the CDN never sees the token")
        self.assertTrue(hub.auth and all(x == f"Bearer {TOKEN}" for x in hub.auth))

    def test_a_shrunk_file_in_a_verified_copy_is_caught_not_said_present(self):
        self.assertEqual(self.fetch().returncode, 0)
        shard = self.dest / "model-00001.safetensors"
        shard.write_bytes(shard.read_bytes()[:1000])
        proc = self.fetch()
        self.assertNotEqual(proc.returncode, 0)
        error = last_json(proc)["error"]
        self.assertIn("stamped verified but SIZE model-00001.safetensors", error)

    def test_a_fetch_waits_on_the_folders_lock_and_then_finds_it_present(self):
        whole = self.tmp / "whole"
        self.assertEqual(run(["fetch", "--repo", "org/Model", "--revision", REV, "--dest", str(whole),
                              "--endpoint", self.hub.url]).returncode, 0)
        self.hub.gets = []
        proc = held_by_another(self, self.dest, ["fetch", "--repo", "org/Model", "--revision", REV, "--dest",
                                                    str(self.dest), "--endpoint", self.hub.url],
                                  lambda: shutil.copytree(whole, self.dest))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(last_json(proc)["state"], "present")
        self.assertEqual(self.hub.gets, [], "nothing downloaded")

    def test_two_fetches_of_one_checkpoint_at_once_both_succeed_one_writing_it(self):
        """REVIEW r25: two jobs fetching one item into one store (two heads sharing it) — one writes the `.partial`
        under `<dest>.lock`, the other waits and answers `present`. 12 rounds, as the review's repro."""
        import concurrent.futures
        for i in range(12):
            with self.subTest(round=i):
                self.dest = self.tmp / f"r{i}" / "snapshots" / REV
                with concurrent.futures.ThreadPoolExecutor(2) as pool:
                    procs = list(pool.map(lambda _: self.fetch(), range(2)))
                answers = [last_json(p) for p in procs]
                self.assertEqual([p.returncode for p in procs], [0, 0], answers)
                self.assertEqual(sorted(a["state"] for a in answers), ["fetched", "present"], answers)
                self.assertFalse(Path(f"{self.dest}.partial").exists(), "no stray .partial")
                for path, data in self.hub.files.items():
                    self.assertEqual((self.dest / path).read_bytes(), data, path)


class StageCheckpoint(unittest.TestCase):
    """`stage`: the verified download copied onto a box's store (the script runs ON that box), verified again there."""

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        hub = FakeHub()
        self.addCleanup(hub.close)
        self.files = hub.files
        self.src = self.tmp / "download" / "hub" / "models--org--Model" / "snapshots" / REV
        proc = run(["fetch", "--repo", "org/Model", "--revision", REV, "--dest", str(self.src),
                    "--endpoint", hub.url])
        assert proc.returncode == 0, proc.stdout + proc.stderr
        self.dest = self.tmp / "store" / "hub" / "models--org--Model" / "snapshots" / REV

    def test_stage_copies_verifies_and_renames(self):
        proc = run(["stage", "--src", str(self.src), "--dest", str(self.dest)])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(last_json(proc)["state"], "staged")
        for path, data in self.files.items():
            self.assertEqual((self.dest / path).read_bytes(), data)
        self.assertTrue((self.dest / ".verified").is_file())
        self.assertFalse(Path(f"{self.dest}.partial").exists())
        self.assertTrue(any(ln.startswith("progress ") for ln in proc.stdout.splitlines()))

    def test_stage_onto_the_download_itself_copies_nothing(self):
        proc = run(["stage", "--src", str(self.src), "--dest", str(self.src)])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(last_json(proc)["state"], "present")

    def test_stage_onto_a_copy_stamped_for_another_checkpoint_is_refused(self):
        self.dest.mkdir(parents=True)
        (self.dest / ".verified").write_text(json.dumps({"repo": "other/Model", "revision": REV}))
        proc = run(["stage", "--src", str(self.src), "--dest", str(self.dest)])
        self.assertNotEqual(proc.returncode, 0)
        error = last_json(proc)["error"]
        self.assertIn("other/Model", error)
        self.assertIn(str(self.dest), error)

    def test_stage_from_an_unverified_source_is_refused(self):
        (self.src / ".verified").unlink()
        proc = run(["stage", "--src", str(self.src), "--dest", str(self.dest)])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(f"{self.src} on ", last_json(proc)["error"])
        self.assertIn("has no .verified: fetch it first", last_json(proc)["error"])
        self.assertFalse(self.dest.exists())
        self.assertFalse(Path(f"{self.dest}.partial").exists(), "nothing copied")

    def test_a_copy_whose_bytes_differ_from_the_manifest_fails_verification_on_the_box(self):
        """The source rotted after it was verified (same size, other bytes): the copy on the box is hashed against
        the manifest and fails — never renamed into place, the bad file deleted so a Retry copies only it."""
        shard = self.src / "model-00001.safetensors"
        data = bytearray(shard.read_bytes())
        data[0] ^= 0xFF
        shard.write_bytes(bytes(data))
        proc = run(["stage", "--src", str(self.src), "--dest", str(self.dest)])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("failed verification: HASH model-00001.safetensors", last_json(proc)["error"])
        self.assertFalse(self.dest.exists())
        self.assertFalse(Path(f"{self.dest}.partial/model-00001.safetensors").exists())

    def test_a_stage_waits_on_the_folders_lock_and_then_finds_it_present(self):
        """ONE WRITER PER FOLDER: while another job holds `<dest>.lock` a stage writes nothing; once that job has
        renamed its copy into place and let go, the stage reads `.verified` again and answers present."""
        proc = held_by_another(self, self.dest, ["stage", "--src", str(self.src), "--dest", str(self.dest)],
                                     lambda: shutil.copytree(self.src, self.dest))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(last_json(proc)["state"], "present")

    def test_a_home_relative_destination_is_the_boxs_home(self):
        home = self.tmp / "home"
        home.mkdir()
        proc = run(["stage", "--src", str(self.src), "--dest", "~/models/x"], env={"HOME": str(home)})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue((home / "models" / "x" / ".verified").is_file())


if __name__ == "__main__":
    unittest.main()
