"""lb/cluster/fetch-checkpoint — a pinned Hugging Face checkpoint fetched, verified file by file and renamed into place.

The script is the ONE fetcher of the fleet: the gateway runs it when a dropped recipe's model is on no box
(vllm_lb/provision.py), deploy/stage-checkpoint.sh runs it by hand; `push` / `receive` carry a verified download onto a
box over ssh, no disk shared. These tests run it for real against a tiny fake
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


#: An ssh that is not a network (what sshd does with a plain key): the LAST word is handed to a local `bash -c` under
#: the box's own home, stdin passed through; every command line is logged. The box's filesystem is this machine's, so
#: a test that must prove the box never reads the gateway's download moves that download out of reach first.
FAKE_SSH = r'''#!/usr/bin/env python3
import json, os, subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parent
with (root / "ssh-calls.jsonl").open("a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
home = root / "box-home"
home.mkdir(exist_ok=True)
sys.exit(subprocess.run(["bash", "-c", sys.argv[-1]], env={"PATH": os.environ["PATH"], "HOME": str(home)}).returncode)
'''


#: FAKE_SSH, but it records its pid and passes on only the first `hold` bytes (a file beside it) of a longer stream, then
#: keeps the box's stdin open: such a push is mid-stream until it is cancelled, however slow the machine is. A shorter
#: stream (the `held` question) goes whole. The 60 s end a hold nobody cancelled, so a failed test leaves no process.
HOLDING_SSH = r'''#!/usr/bin/env python3
import os, subprocess, sys, time
from pathlib import Path
root = Path(__file__).resolve().parent
with (root / "pids").open("a") as f:
    f.write(f"{os.getpid()}\n")
left = int((root / "hold").read_text())
home = root / "box-home"
home.mkdir(exist_ok=True)
p = subprocess.Popen(["bash", "-c", sys.argv[-1]], stdin=subprocess.PIPE,
                     env={"PATH": os.environ["PATH"], "HOME": str(home)})
try:
    while left:
        b = sys.stdin.buffer.read1(min(left, 16384))
        if not b:
            break
        p.stdin.write(b)
        p.stdin.flush()
        left -= len(b)
    if not left:
        time.sleep(60)
    p.stdin.close()
except BrokenPipeError:
    pass
sys.exit(p.wait())
'''


def script_module():
    """lb/cluster/fetch-checkpoint loaded in-process, for what a subprocess cannot reach (a full disk, an fsync)."""
    import importlib.util
    from importlib.machinery import SourceFileLoader
    loader = SourceFileLoader("fetch_checkpoint_under_test", str(SCRIPT))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(mod)
    return mod


def run_in_process(mod, args: list, stdin: bytes) -> tuple[int, dict]:
    import contextlib
    import io

    class In:
        buffer = io.BytesIO(stdin)
    out = io.StringIO()
    real = mod.sys.stdin
    mod.sys.stdin = In
    try:
        with contextlib.redirect_stdout(out):
            rc = mod.main(args)
    finally:
        mod.sys.stdin = real
    lines = [ln for ln in out.getvalue().splitlines() if ln.startswith("{")]
    return rc, json.loads(lines[-1]) if lines else {}


def tar_of(entries: list[tuple]) -> bytes:
    """A tar stream as `push` writes one: `entries` are (name, bytes) for a regular file, or a ready TarInfo."""
    import io
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w|", format=tarfile.PAX_FORMAT) as tar:
        for e in entries:
            if isinstance(e, tarfile.TarInfo):
                tar.addfile(e)
                continue
            name, data = e
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def receive(dest, stream: bytes, *, env=None, repo="org/Model"):
    """`receive` on the box, the tar stream on its stdin (what the bootstrap leaves there after the script's bytes)."""
    base = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **(env or {})}
    proc = subprocess.run([sys.executable, "-I", str(SCRIPT), "receive", "--dest", str(dest), "--repo", repo,
                           "--revision", REV], input=stream, capture_output=True, env=base, timeout=60)
    return subprocess.CompletedProcess(proc.args, proc.returncode, proc.stdout.decode(), proc.stderr.decode())


def running(pid: int) -> bool:
    """Whether `pid` still runs: not gone, not a zombie. ONE read decides it: a process that ends between an `exists` and
    a read of its stat (FileNotFoundError), or during the read (ProcessLookupError), is a process that ended."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


class SendCheckpoint(unittest.TestCase):
    """`push` (the gateway's side: the verified download streamed over the ssh it is handed) and `receive` (the box's
    side: the stream unpacked into `<dest>.partial`, every file checked against the manifest, renamed into place). No
    disk is shared: the box is sent the bytes, never a path to read."""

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
        self.ssh = self.tmp / "ssh"
        self.ssh.mkdir()
        (self.ssh / "ssh").write_text(FAKE_SSH)

    def push(self, dest=None, *, src=None, repo="org/Model"):
        return run(["push", "--src", str(src or self.src), "--dest", str(dest or self.dest), "--repo", repo,
                    "--revision", REV, "--", sys.executable, str(self.ssh / "ssh"), "-o", "BatchMode=yes", "--",
                    "box-1"])

    def calls(self) -> list:
        log = self.ssh / "ssh-calls.jsonl"
        return [json.loads(ln) for ln in log.read_text().splitlines()] if log.exists() else []

    def stream(self, **change) -> bytes:
        """The download as `push` streams it: the manifest first, then every file; `change` replaces a file's bytes."""
        manifest = (self.src / ".hf-manifest.json").read_bytes()
        return tar_of([(".hf-manifest.json", manifest)]
                      + [(p, change.get(p, d)) for p, d in sorted(self.files.items())])

    def test_push_streams_the_bytes_over_ssh_and_the_box_never_reads_the_download(self):
        """The box's command line names no path of the download (it is sent the bytes, never told where they lie), and
        its copy is whole, stamped and renamed into place, with the box's own progress relayed."""
        proc = self.push()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(last_json(proc)["state"], "received")
        for path, data in self.files.items():
            self.assertEqual((self.dest / path).read_bytes(), data)
        self.assertEqual(json.loads((self.dest / ".verified").read_text())["revision"], REV)
        self.assertFalse(Path(f"{self.dest}.partial").exists())
        progress = [ln.split() for ln in proc.stdout.splitlines() if ln.startswith("progress ")]
        self.assertTrue(progress, "the box's progress is relayed")
        total = sum(len(d) for d in self.files.values())
        self.assertEqual(progress[-1][1:], [str(total), str(total)])
        held, call = self.calls()
        self.assertIn(" held --dest ", held[-1], "the box is asked first what it already holds")
        self.assertIn(" receive --dest ", call[-1])
        for c in (held, call):
            self.assertEqual(c[:4], ["-o", "BatchMode=yes", "--", "box-1"], "the ssh words as given, then the command")
            self.assertNotIn(str(self.src), c[-1], "the box is never pointed at the gateway's download")
            self.assertNotIn(str(self.tmp / "download"), c[-1])

    def test_push_to_a_home_relative_store_lands_in_the_boxs_home(self):
        proc = self.push("~/models/x")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue((self.ssh / "box-home" / "models" / "x" / ".verified").is_file())

    def test_push_from_an_unverified_download_is_refused_before_dialling(self):
        (self.src / ".verified").unlink()
        proc = self.push()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(f"{self.src} has no .verified: fetch it first", last_json(proc)["error"])
        self.assertEqual(self.calls(), [], "no box is dialled")

    def test_push_of_a_download_stamped_for_another_checkpoint_is_refused_before_dialling(self):
        proc = self.push(repo="org/Other")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("org/Other", last_json(proc)["error"])
        self.assertEqual(self.calls(), [])

    def test_push_onto_a_copy_already_there_answers_present(self):
        shutil.copytree(self.src, self.dest)
        proc = self.push()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(last_json(proc)["state"], "present")

    def test_push_onto_a_copy_stamped_for_another_checkpoint_is_refused_in_the_boxs_words(self):
        self.dest.mkdir(parents=True)
        (self.dest / ".verified").write_text(json.dumps({"repo": "other/Model", "revision": REV}))
        proc = self.push()
        self.assertNotEqual(proc.returncode, 0)
        error = last_json(proc)["error"]
        self.assertIn("other/Model", error)
        self.assertIn(str(self.dest), error)
        self.assertEqual(json.loads((self.dest / ".verified").read_text())["repo"], "other/Model", "left as it was")

    def test_a_rotted_download_fails_verification_on_the_box_and_a_retry_sends_only_what_is_missing(self):
        """The download rotted after it was verified (same size, other bytes): the box hashes each member AS IT
        WRITES it and refuses that one at once — never renamed into place, the bad file deleted, the members verified
        before it KEPT (old `stage`: "Retry copies only those"). Once the download is whole again a second push is told
        what the box holds and sends only the rest."""
        shard = self.src / "model-00001.safetensors"
        good = shard.read_bytes()
        data = bytearray(good)
        data[0] ^= 0xFF
        shard.write_bytes(bytes(data))
        proc = self.push()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("failed verification: HASH model-00001.safetensors", last_json(proc)["error"])
        self.assertIn("box-1", last_json(proc)["error"], "the error names the box")
        self.assertFalse(self.dest.exists())
        part = Path(f"{self.dest}.partial")
        self.assertFalse((part / "model-00001.safetensors").exists(), "the bad member is deleted")
        kept = [p for p in sorted(self.files, key=lambda p: len(self.files[p])) if p != "model-00001.safetensors"
                and len(self.files[p]) < len(good)]
        self.assertTrue(kept and all((part / p).read_bytes() == self.files[p] for p in kept), "the smaller ones kept")
        shard.write_bytes(good)
        proc = self.push()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        first = next(ln.split() for ln in proc.stdout.splitlines() if ln.startswith("progress "))
        self.assertEqual(int(first[1]), sum(len(self.files[p]) for p in kept), "it starts at what the box held")
        for path, data in self.files.items():
            self.assertEqual((self.dest / path).read_bytes(), data)
        self.assertFalse(part.exists())

    def test_an_unreachable_box_fails_naming_ssh_the_box_and_its_words(self):
        (self.ssh / "ssh").write_text("#!/usr/bin/env python3\nimport sys\nsys.stdin.close()\n"
                                      "sys.stderr.write('box-1: Connection refused\\n')\nsys.exit(255)\n")
        proc = self.push()
        self.assertNotEqual(proc.returncode, 0)
        error = last_json(proc)["error"]
        self.assertIn("255", error)
        self.assertIn("Connection refused", error)
        self.assertIn("the ssh to box-1", error, "push names the box itself, not only ssh's own words")

    def test_receive_of_a_whole_stream_lands_verified(self):
        proc = receive(self.dest, self.stream())
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(last_json(proc)["state"], "received")
        self.assertEqual(sorted(str(p.relative_to(self.dest)) for p in self.dest.rglob("*") if p.is_file()),
                         sorted([".hf-manifest.json", ".verified", *self.files]))

    def test_receive_of_a_corrupt_byte_is_refused_and_keeps_no_bad_byte(self):
        data = bytearray(self.files["model-00001.safetensors"])
        data[-1] ^= 0x01
        proc = receive(self.dest, self.stream(**{"model-00001.safetensors": bytes(data)}))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("HASH model-00001.safetensors", last_json(proc)["error"])
        self.assertFalse(self.dest.exists())
        self.assertFalse(Path(f"{self.dest}.partial/model-00001.safetensors").exists())

    def test_receive_refuses_a_member_that_climbs_out_or_is_not_in_the_manifest(self):
        manifest = (self.src / ".hf-manifest.json").read_bytes()
        for name in ("../escape", "/abs/escape", "sub/../../escape", "not-in-manifest.bin"):
            with self.subTest(name=name):
                proc = receive(self.dest, tar_of([(".hf-manifest.json", manifest), (name, b"x")]))
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("not a file of the manifest", last_json(proc)["error"])
                self.assertFalse((self.dest.parent / "escape").exists())
                self.assertFalse(Path("/abs/escape").exists())
                self.assertFalse(self.dest.exists())

    def test_receive_refuses_a_link_or_a_device_even_under_a_manifest_name(self):
        import tarfile
        manifest = (self.src / ".hf-manifest.json").read_bytes()
        name = sorted(self.files)[0]
        for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.CHRTYPE):
            with self.subTest(kind=kind):
                info = tarfile.TarInfo(name)
                info.type, info.linkname = kind, "/etc/passwd"
                proc = receive(self.dest, tar_of([(".hf-manifest.json", manifest), info]))
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("not a regular file", last_json(proc)["error"])
                self.assertFalse(self.dest.exists())

    def test_receive_refuses_a_stream_not_led_by_its_manifest(self):
        proc = receive(self.dest, tar_of(sorted(self.files.items())))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(".hf-manifest.json first", last_json(proc)["error"])
        self.assertFalse(self.dest.exists())

    def test_receive_of_a_stream_missing_a_file_is_refused(self):
        manifest = (self.src / ".hf-manifest.json").read_bytes()
        proc = receive(self.dest, tar_of([(".hf-manifest.json", manifest)]))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("MISSING", last_json(proc)["error"])
        self.assertFalse(self.dest.exists())

    def test_a_broken_stream_leaves_no_dest_keeps_whole_members_and_drops_the_cut_one(self):
        whole = self.stream()
        big = "model-00001.safetensors"
        cut = whole.index(self.files[big]) + 1000          # inside the biggest member
        proc = receive(self.dest, whole[:cut])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("the stream", last_json(proc)["error"])
        self.assertFalse(self.dest.exists())
        part = Path(f"{self.dest}.partial")
        self.assertFalse((part / big).exists(), "the member cut mid-way is not kept")
        self.assertEqual((part / "config.json").read_bytes(), self.files["config.json"], "a whole one before it is")

    def test_receive_onto_a_copy_stamped_for_another_checkpoint_is_refused(self):
        self.dest.mkdir(parents=True)
        (self.dest / ".verified").write_text(json.dumps({"repo": "other/Model", "revision": REV}))
        proc = receive(self.dest, self.stream())
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("other/Model", last_json(proc)["error"])

    def test_receive_onto_a_folder_there_without_a_stamp_is_refused(self):
        self.dest.mkdir(parents=True)
        proc = receive(self.dest, self.stream())
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("is there without .verified", last_json(proc)["error"])

    def test_a_receive_waits_on_the_folders_lock_and_then_finds_it_present(self):
        """ONE WRITER PER FOLDER: while another job holds `<dest>.lock` a receive writes nothing; once that job has
        renamed its copy into place and let go, the receive reads `.verified` again and answers present."""
        import fcntl
        self.dest.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(f"{self.dest}.lock", os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            p = subprocess.Popen([sys.executable, "-I", str(SCRIPT), "receive", "--dest", str(self.dest), "--repo",
                                  "org/Model", "--revision", REV], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")})
            time.sleep(1.0)
            self.assertIsNone(p.poll(), "it waits while another job holds the folder")
            self.assertFalse(Path(f"{self.dest}.partial").exists(), "and writes nothing meanwhile")
            shutil.copytree(self.src, self.dest)
        finally:
            os.close(fd)
        try:
            out, _ = p.communicate(self.stream(), timeout=60)
        except BrokenPipeError:
            out, _ = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 0)
        self.assertEqual(json.loads(out.decode().splitlines()[-1])["state"], "present")

    def test_a_manifest_that_is_not_a_list_or_names_no_file_is_refused_never_an_empty_copy(self):
        """A manifest of no files would verify an EMPTY folder (nothing to check fails) and stamp it — a silent
        substitute for the checkpoint. Refused on the box and before a push dials."""
        for manifest in (b"[]", b'{"a": 1}', b'[{"type": "directory", "path": "sub"}]'):
            with self.subTest(manifest=manifest):
                proc = receive(self.dest, tar_of([(".hf-manifest.json", manifest)]))
                self.assertNotEqual(proc.returncode, 0)
                self.assertRegex(last_json(proc)["error"], "not a list|names no file")
                self.assertFalse(self.dest.exists())
        (self.src / ".hf-manifest.json").write_text("[]")
        proc = self.push()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("names no file", last_json(proc)["error"])
        self.assertEqual(self.calls(), [], "no box is dialled")

    def test_a_manifest_naming_a_reserved_file_is_refused(self):
        for name in (".verified", ".hf-manifest.json", ".received.json"):
            with self.subTest(name=name):
                manifest = json.dumps([{"type": "file", "path": name, "size": 1, "oid": "0" * 40}]).encode()
                proc = receive(self.dest, tar_of([(".hf-manifest.json", manifest), (name, b"x")]))
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("reserved", last_json(proc)["error"])
                self.assertFalse(self.dest.exists())

    def test_a_member_sent_twice_is_refused(self):
        manifest = (self.src / ".hf-manifest.json").read_bytes()
        name = "config.json"
        proc = receive(self.dest, tar_of([(".hf-manifest.json", manifest), (name, self.files[name]),
                                          (name, self.files[name])]))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("twice", last_json(proc)["error"])
        self.assertFalse(self.dest.exists())

    def test_a_member_of_another_size_than_the_manifest_is_refused_before_a_byte_is_written(self):
        manifest = (self.src / ".hf-manifest.json").read_bytes()
        name = "config.json"
        proc = receive(self.dest, tar_of([(".hf-manifest.json", manifest), (name, self.files[name] + b"!")]))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("the manifest says", last_json(proc)["error"])
        self.assertFalse(Path(f"{self.dest}.partial/{name}").exists())

    def test_the_box_answering_early_while_push_has_more_than_a_pipe_buffer_to_send_is_its_answer(self):
        """Another job finishes the copy between push's `held` question and its `receive`: the box answers present
        before it reads the stream, push still has more than a pipe buffer (64 KiB) to write, gets EPIPE, and says the
        box's answer — never a broken-pipe error of its own."""
        self.assertGreater(len(self.files["model-00001.safetensors"]), 1 << 16)
        (self.ssh / "ssh").write_text(FAKE_SSH.replace(
            "sys.exit(subprocess.run(",
            f"rc = subprocess.run(").replace(
            ".returncode)\n", ".returncode\n"
            f"if ' held ' in sys.argv[-1]:\n"
            f"    import shutil; shutil.copytree({str(self.src)!r}, {str(self.dest)!r})\n"
            "sys.exit(rc)\n"))
        proc = self.push()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(last_json(proc)["state"], "present")
        self.assertEqual(len(self.calls()), 2, "held, then receive")
        self.assertNotIn("Broken pipe", proc.stdout + proc.stderr)

    def test_a_sigterm_ends_push_its_ssh_and_the_boxs_cut_member(self):
        """The gateway's cancel is a SIGTERM to push: the ssh it started ends with it (no ssh left), and the box,
        seeing its stream end, drops the member it was writing (whole ones are kept for the Retry)."""
        import fcntl
        import signal
        # A download whose biggest member is longer than one of the receive's 16 MiB reads (a shorter one is on the disk
        # empty or whole, never in part). It goes last; the ssh holds the stream 18 MiB into it: one read is written
        # (the tar reader takes whole 1 MiB blocks), the rest never comes.
        big = "model-00001.safetensors"
        hub = FakeHub()
        self.addCleanup(hub.close)
        hub.files[big] = bytes(range(256)) * (20 << 12)
        self.files, self.src = hub.files, self.tmp / "big" / "snapshots" / REV
        got = run(["fetch", "--repo", "org/Model", "--revision", REV, "--dest", str(self.src), "--endpoint", hub.url])
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        smaller = {n: d for n, d in self.files.items() if n != big}
        before = sum(map(len, smaller.values()))
        script = SCRIPT.read_bytes()
        (self.ssh / "ssh").write_text(HOLDING_SSH)
        (self.ssh / "hold").write_text(str(len(b"%d\n" % len(script) + script) + before + (18 << 20)))
        p = subprocess.Popen([sys.executable, "-I", str(SCRIPT), "push", "--src", str(self.src), "--dest",
                              str(self.dest), "--repo", "org/Model", "--revision", REV, "--", sys.executable,
                              str(self.ssh / "ssh"), "box-1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")})
        for raw in p.stdout:
            if raw.startswith(b"progress ") and int(raw.split()[1]) >= before:
                break
        else:
            self.fail(f"the box never had the smaller members: {p.stderr.read()!r}")
        # `progress` does not say when the last member has begun: the cut member is on the box once its file holds bytes.
        cut = Path(f"{self.dest}.partial") / big
        end = time.monotonic() + 30
        while not (cut.exists() and cut.stat().st_size):
            self.assertLess(time.monotonic(), end, "the box never began the member to cut")
            time.sleep(0.02)
        self.assertLess(cut.stat().st_size, len(self.files[big]), "the member was not cut: it is whole")
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=10)
        self.assertNotEqual(p.returncode, 0)
        pids = [int(x) for x in (self.ssh / "pids").read_text().split()]
        end = time.monotonic() + 10
        while time.monotonic() < end and any(running(pid) for pid in pids):
            time.sleep(0.1)
        for pid in pids:
            self.assertFalse(running(pid), f"ssh {pid} left running")
        fd = os.open(f"{self.dest}.lock", os.O_RDWR)
        end = time.monotonic() + 10
        while True:                                         # the box's receive has let go: it is done
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                self.assertLess(time.monotonic(), end, "the box's receive never ended")
                time.sleep(0.1)
        os.close(fd)
        self.assertFalse(self.dest.exists())
        part = Path(f"{self.dest}.partial")
        record = json.loads((part / ".received.json").read_text())["files"]
        kept = {str(f.relative_to(part)): f.read_bytes() for f in part.rglob("*")
                if f.is_file() and f.name not in (".received.json", ".hf-manifest.json")}
        self.assertEqual(kept, smaller, "every whole member is kept, the cut one is dropped")
        self.assertEqual(set(record), set(smaller), "the record vouches for exactly what is kept")

    def test_stage_is_gone_no_second_path_for_one_job(self):
        proc = run(["stage", "--src", str(self.src), "--dest", str(self.dest)])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("invalid choice", proc.stderr)


class SendCheckpointInProcess(unittest.TestCase):
    """What the box's `receive` does where a subprocess cannot be made to fail: a full disk, the fsyncs, a member past
    8 GiB; and the gateway reading the bootstrap without running the script."""

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.mod = script_module()
        self.data = {"config.json": b"{}", "model.safetensors": os.urandom(200_000)}
        import hashlib
        self.manifest = [{"type": "file", "path": "config.json", "size": 2,
                          "oid": hashlib.sha1(b"blob 2\0{}").hexdigest()},
                         {"type": "file", "path": "model.safetensors", "size": 200_000,
                          "lfs": {"size": 200_000, "oid": hashlib.sha256(self.data["model.safetensors"]).hexdigest()}}]
        self.stream = tar_of([(".hf-manifest.json", json.dumps(self.manifest).encode())]
                             + sorted(self.data.items(), key=lambda kv: len(kv[1])))
        self.dest = self.tmp / "store" / "snap"
        self.args = ["receive", "--dest", str(self.dest), "--repo", "org/Model", "--revision", REV]

    def test_a_full_disk_on_the_box_says_so_naming_the_box_and_the_path_and_keeps_whole_members(self):
        import errno
        from unittest import mock
        real = os.write

        def write(fd, b):
            if os.readlink(f"/proc/self/fd/{fd}").endswith("model.safetensors"):
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(fd, b)
        with mock.patch.object(self.mod.os, "write", write):
            rc, said = run_in_process(self.mod, self.args, self.stream)
        self.assertEqual(rc, 1)
        self.assertIn(f"disk full on {os.uname().nodename} at {self.dest}.partial", said["error"])
        self.assertFalse(self.dest.exists())
        part = Path(f"{self.dest}.partial")
        self.assertFalse((part / "model.safetensors").exists(), "the member being written is dropped")
        self.assertEqual((part / "config.json").read_bytes(), b"{}", "a whole one is kept")

    # A SIGTERM ON THE BOX (the watch's `kill -TERM`, its ssh gone: a cancelled push) lands wherever the receive is.
    # Python's default ends the process on the spot, so a member written but not yet recorded, or the record's
    # `.received.json.tmp`, stayed behind (CI 2026-12-09: both, under load). The receive turns the signal into an
    # exception (`Ended`) and leaves only what the record vouches for, wherever it lands.
    def _left(self) -> tuple[dict, list]:
        part = Path(f"{self.dest}.partial")
        record = json.loads((part / ".received.json").read_text())["files"] if (part / ".received.json").exists() else {}
        return record, sorted(str(f.relative_to(part)) for f in part.rglob("*") if f.is_file()
                              and f.name not in (".received.json", ".hf-manifest.json"))

    def test_a_sigterm_after_a_member_is_written_but_before_it_is_recorded_drops_it(self):
        import signal
        from unittest import mock
        real = self.mod._write_member

        def write(src, part, e, prog):
            real(src, part, e, prog)
            if e["path"] == "model.safetensors":
                os.kill(os.getpid(), signal.SIGTERM)       # the real signal, through the receive's own handler
        before = signal.getsignal(signal.SIGTERM)
        with mock.patch.object(self.mod, "_write_member", write):
            rc, said = run_in_process(self.mod, self.args, self.stream)
        self.assertEqual(rc, 143, said)
        self.assertIn("stopped", said["error"])
        record, files = self._left()
        self.assertEqual(files, ["config.json"], "the unrecorded member is dropped")
        self.assertEqual(record, {"config.json": 2})
        self.assertIs(signal.getsignal(signal.SIGTERM), before, "the handler is put back once the receive ends")

    def test_a_sigterm_while_the_record_is_saved_leaves_no_tmp_and_nothing_unvouched(self):
        from unittest import mock
        real = os.replace

        def replace(a, b):
            # the save that would record model.safetensors: told to stop before its rename lands
            if str(a).endswith(".received.json.tmp") and "model.safetensors" in json.loads(Path(a).read_text())["files"]:
                raise self.mod.Ended()
            return real(a, b)
        with mock.patch.object(self.mod.os, "replace", replace):
            rc, said = run_in_process(self.mod, self.args, self.stream)
        self.assertEqual(rc, 143, said)
        part = Path(f"{self.dest}.partial")
        self.assertFalse((part / ".received.json.tmp").exists(), "no half-written record left behind")
        record, files = self._left()
        self.assertEqual(files, ["config.json"])
        self.assertEqual(record, {"config.json": 2})

    def test_a_sigterm_mid_member_drops_that_member_and_says_stopped(self):
        from unittest import mock
        real = os.write

        def write(fd, b):
            if os.readlink(f"/proc/self/fd/{fd}").endswith("model.safetensors"):
                raise self.mod.Ended()
            return real(fd, b)
        with mock.patch.object(self.mod.os, "write", write):
            rc, said = run_in_process(self.mod, self.args, self.stream)
        self.assertEqual(rc, 143, said)
        record, files = self._left()
        self.assertEqual((files, record), (["config.json"], {"config.json": 2}))

    def test_the_stamp_and_the_rename_are_flushed_to_disk(self):
        """A power cut after the rename must not leave an empty `.verified` (read later as "holds something else"):
        the stamp is fsynced before the rename and the parent dir after it."""
        from unittest import mock
        synced = []
        real = os.fsync

        def fsync(fd):
            synced.append(os.readlink(f"/proc/self/fd/{fd}"))
            return real(fd)
        with mock.patch.object(self.mod.os, "fsync", fsync):
            rc, said = run_in_process(self.mod, self.args, self.stream)
        self.assertEqual((rc, said.get("state")), (0, "received"), said)
        self.assertIn(f"{self.dest}.partial/.verified", synced)
        self.assertIn(str(self.dest.parent), synced)
        self.assertLess(synced.index(f"{self.dest}.partial/.verified"), synced.index(str(self.dest.parent)))

    def test_a_member_past_8_gib_is_sent_with_a_pax_size_and_read_back_whole_by_receive(self):
        """A shard past ustar's 8 GiB size field: push writes PAX (its size in an extended header) and receive reads
        that size — checked on a sparse file, its header only (the bytes are never moved)."""
        import tarfile
        import threading
        big = (8 << 30) + 1
        src = self.tmp / "src"
        src.mkdir()
        with open(src / "huge.safetensors", "wb") as f:
            f.truncate(big)
        manifest = [{"type": "file", "path": "huge.safetensors", "size": big, "lfs": {"size": big, "oid": "0" * 64}}]
        (src / ".hf-manifest.json").write_text(json.dumps(manifest))
        r, w = os.pipe()
        writer = threading.Thread(target=lambda: self._send(src, manifest, w), daemon=True)
        writer.start()
        with os.fdopen(r, "rb") as rf:
            tar = tarfile.open(fileobj=rf, mode="r|")
            self.assertEqual(tar.next().name, ".hf-manifest.json")
            m = tar.next()
            self.assertEqual((m.name, m.size), ("huge.safetensors", big))
            self.assertEqual(m.pax_headers.get("size"), str(big))
        writer.join(10)
        # receive reads that header: the size matches the manifest, so it fails only where the stream ends
        info = tarfile.TarInfo("huge.safetensors")
        info.size = big
        raw = json.dumps(manifest).encode()
        first = tarfile.TarInfo(".hf-manifest.json")
        first.size = len(raw)
        stream = (first.tobuf(tarfile.PAX_FORMAT) + raw + b"\0" * (-len(raw) % 512)
                  + info.tobuf(tarfile.PAX_FORMAT) + b"\1" * 4096)      # its header, then a few bytes, then the end
        rc, said = run_in_process(self.mod, self.args, stream)
        self.assertEqual(rc, 1)
        self.assertRegex(said["error"], "the stream( to .*)? broke")

    def _send(self, src, manifest, w):
        try:
            with os.fdopen(w, "wb") as out:
                self.mod._send_tar(str(src), self.mod.files_of(manifest), [], out)
        except (BrokenPipeError, ValueError, OSError):
            pass

    def test_the_bootstrap_is_a_literal_the_gateway_reads_without_running_the_script(self):
        import ast
        import shlex
        tree = ast.parse(SCRIPT.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") ==
                    "BOX_WITH_INPUT")
        value = ast.literal_eval(node.value)
        words = shlex.split(value)
        self.assertEqual(words[:3], ["python3", "-I", "-c"])
        compile(words[3], "bootstrap", "exec")
        self.assertEqual(value, self.mod.BOX_WITH_INPUT)


class SomeFilesOfARepository(unittest.TestCase):
    """`--file <path>` (repeatable): a repository that publishes several checkpoints side by side (one GGUF per quant) is
    fetched, verified, pushed and stamped one file at a time. The manifest is cut to the named files, the stamp says
    `only`, and a folder holding the same revision with OTHER files is refused naming both — never said present, never
    written over. Without `--file` the script is what it was (every other test of this module)."""

    A, B = "model-00001.safetensors", "sub/model-00002.safetensors"

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.hub = FakeHub()
        self.addCleanup(self.hub.close)
        self.dest = self.tmp / "hub" / "models--org--Model" / "snapshots" / REV

    def fetch(self, *files, dest=None):
        args = ["fetch", "--repo", "org/Model", "--revision", REV, "--dest", str(dest or self.dest),
                "--endpoint", self.hub.url]
        for f in files:
            args += ["--file", f]
        return run(args)

    def stamp(self, dest=None) -> dict:
        return json.loads(((dest or self.dest) / ".verified").read_text())

    def test_only_the_named_files_are_fetched_verified_and_kept_in_the_manifest(self):
        proc = self.fetch(self.A)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(last_json(proc), {"ok": True, "state": "fetched", "dest": str(self.dest),
                                           "bytes": len(self.hub.files[self.A])})
        self.assertEqual({p for p, _ in self.hub.gets}, {self.A}, "no other file is asked of the hub")
        self.assertEqual(sorted(p.name for p in self.dest.rglob("*") if p.is_file()),
                         [".hf-manifest.json", ".verified", "model-00001.safetensors"])
        self.assertEqual([e["path"] for e in json.loads((self.dest / ".hf-manifest.json").read_text())], [self.A],
                         "the manifest the folder keeps holds the subset")
        self.assertEqual(self.stamp()["only"], [self.A])
        self.assertEqual(self.stamp()["files"], 1)

    def test_a_file_the_revision_does_not_hold_is_refused_naming_it_and_nothing_is_written(self):
        proc = self.fetch(self.A, "nope.gguf")
        self.assertNotEqual(proc.returncode, 0)
        error = last_json(proc)["error"]
        self.assertIn("'nope.gguf'", error)
        self.assertIn("config.json", error, "and what the revision does hold")
        self.assertEqual(self.hub.gets, [])
        self.assertFalse(self.dest.exists())

    def test_a_file_name_that_climbs_out_or_twice_is_refused_before_the_hub_is_asked(self):
        for names in (["../x"], ["/etc/passwd"], [self.A, self.A], [".verified"]):
            with self.subTest(names=names):
                proc = self.fetch(*names)
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(self.hub.gets, [])
                self.assertFalse(self.dest.exists())

    def test_the_same_files_again_are_present_and_nothing_is_fetched(self):
        self.assertEqual(self.fetch(self.A, self.B).returncode, 0)
        self.hub.gets = []
        proc = self.fetch(self.B, self.A)           # in another order
        self.assertEqual(last_json(proc)["state"], "present")
        self.assertEqual(self.hub.gets, [])

    def test_a_folder_holding_other_files_of_the_revision_is_refused_naming_both_and_left_as_it_was(self):
        self.assertEqual(self.fetch(self.A).returncode, 0)
        self.hub.gets = []
        proc = self.fetch(self.B)
        self.assertNotEqual(proc.returncode, 0)
        error = last_json(proc)["error"]
        self.assertIn(f"only {self.A}", error)
        self.assertIn(f"only {self.B}", error)
        self.assertEqual(self.hub.gets, [])
        self.assertEqual(self.stamp()["only"], [self.A], "left as it was")

    def test_a_subset_is_never_taken_for_the_whole_repository_nor_the_whole_for_a_subset(self):
        self.assertEqual(self.fetch(self.A).returncode, 0)
        whole = self.fetch()
        self.assertNotEqual(whole.returncode, 0)
        self.assertIn("only " + self.A, last_json(whole)["error"])
        self.assertIn("the whole repository", last_json(whole)["error"])
        other = self.tmp / "whole"
        self.assertEqual(self.fetch(dest=other).returncode, 0)
        proc = self.fetch(self.A, dest=other)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("holds the whole repository", last_json(proc)["error"])

    def test_the_manifest_verb_prints_only_the_named_files(self):
        args = ["manifest", "--repo", "org/Model", "--revision", REV, "--endpoint", self.hub.url]
        got = last_json(run([*args, "--file", self.B]))
        self.assertEqual([e["path"] for e in got["manifest"]], [self.B])
        self.assertEqual(last_json(run(args))["manifest"], self.hub.manifest(), "without --file: the whole tree")
        self.assertNotEqual(run([*args, "--file", "nope"]).returncode, 0)

    def test_verify_in_place_judges_and_stamps_the_subset_only(self):
        self.assertEqual(self.fetch(self.A, self.B).returncode, 0)
        (self.dest / ".verified").unlink()
        (self.dest / ".hf-manifest.json").unlink()
        (self.dest / self.A).unlink()                   # a file outside the subset being verified need not be there
        args = ["fetch", "--verify-only", "--repo", "org/Model", "--revision", REV, "--dest", str(self.dest),
                "--manifest", "-", "--file", self.B]
        proc = run(args, stdin=json.dumps(self.hub.manifest()))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(self.stamp()["only"], [self.B])
        self.assertEqual([e["path"] for e in json.loads((self.dest / ".hf-manifest.json").read_text())], [self.B])


class SendSomeFiles(unittest.TestCase):
    """`push` of a subset: the box is sent the subset's manifest and files, stamps `only`, and refuses a folder holding
    the revision with other files in its own words."""

    A, B = SomeFilesOfARepository.A, SomeFilesOfARepository.B

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.hub = FakeHub()
        self.addCleanup(self.hub.close)
        self.src = self.tmp / "download" / "snap"
        proc = run(["fetch", "--repo", "org/Model", "--revision", REV, "--dest", str(self.src), "--endpoint",
                    self.hub.url, "--file", self.A])
        assert proc.returncode == 0, proc.stdout + proc.stderr
        self.dest = self.tmp / "store" / "snap"
        self.ssh = self.tmp / "ssh"
        self.ssh.mkdir()
        (self.ssh / "ssh").write_text(FAKE_SSH)

    def push(self, src=None):
        return run(["push", "--src", str(src or self.src), "--dest", str(self.dest), "--repo", "org/Model",
                    "--revision", REV, "--", sys.executable, str(self.ssh / "ssh"), "-o", "BatchMode=yes", "--", "box-1"])

    def test_the_box_receives_the_subset_and_is_stamped_only(self):
        proc = self.push()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(last_json(proc)["state"], "received")
        self.assertEqual(sorted(p.name for p in self.dest.rglob("*") if p.is_file()),
                         [".hf-manifest.json", ".verified", "model-00001.safetensors"])
        self.assertEqual(json.loads((self.dest / ".verified").read_text())["only"], [self.A])
        calls = [json.loads(ln) for ln in (self.ssh / "ssh-calls.jsonl").read_text().splitlines()]
        for c in calls:
            self.assertIn(f"--file {self.A}", c[-1], "the box is told which files, in `held` and in `receive`")

    def test_a_box_holding_the_same_files_answers_present(self):
        self.assertEqual(self.push().returncode, 0)
        self.assertEqual(last_json(self.push())["state"], "present")

    def test_a_box_holding_other_files_of_the_revision_is_refused_in_the_boxs_words(self):
        self.dest.mkdir(parents=True)
        (self.dest / ".verified").write_text(json.dumps({"repo": "org/Model", "revision": REV, "only": [self.B]}))
        proc = self.push()
        self.assertNotEqual(proc.returncode, 0)
        error = last_json(proc)["error"]
        self.assertIn(str(self.dest), error)
        self.assertIn(f"only {self.B}", error)
        self.assertIn(f"only {self.A}", error)

    def test_a_box_holding_the_whole_repository_is_refused_for_a_subset(self):
        self.dest.mkdir(parents=True)
        (self.dest / ".verified").write_text(json.dumps({"repo": "org/Model", "revision": REV}))
        proc = self.push()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("the whole repository", last_json(proc)["error"])

    def test_receive_refuses_a_manifest_that_is_not_the_files_asked_for(self):
        manifest = self.hub.manifest()
        stream = tar_of([(".hf-manifest.json", json.dumps(manifest).encode())])
        proc = subprocess.run([sys.executable, "-I", str(SCRIPT), "receive", "--dest", str(self.dest), "--repo",
                               "org/Model", "--revision", REV, "--file", self.A], input=stream, capture_output=True,
                              timeout=60)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("not the files asked for", proc.stdout.decode())


if __name__ == "__main__":
    unittest.main()
