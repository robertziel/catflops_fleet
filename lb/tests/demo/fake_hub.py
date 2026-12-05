"""A TINY STAND-IN FOR THE HUGGING FACE HUB, on loopback — the two routes lb/cluster/fetch-checkpoint uses:

  GET /api/models/<org>/<name>/tree/<rev>?recursive=true   the revision's manifest (sha256 for an LFS file, the git
                                                           blob sha1 for a plain one)
  GET /<org>/<name>/resolve/<rev>/<path>                   a file, with HTTP Range (a resumed download)

so the fetch, the gateway's provisioning (lb/tests/test_provision_fetch.py), the deploy suite
(deploy/tests/test_fetch_checkpoint.py) and the demo (up.sh, DEMO_HUB=1) run a real download with no network.
`gated` answers 401 without `Authorization: Bearer <token>`; `corrupt` serves wrong bytes for the paths named;
`next_page` adds a `Link: rel="next"` to the tree; `redirect` sends every file GET to another host (a CDN); `tls` serves
https with a throwaway self-signed certificate (`cafile`) — the only kind of hub a token is sent to;
every file GET is recorded in `gets` as (path, range start). Stdlib only (the deploy suite runs it in a bare python).

As a script (the demo): `python -I fake_hub.py <port> <org/name> <rev>` serves a few small generated files.
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading


def blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class FakeHub:
    def __init__(self, repo: str = "org/Model", revision: str = "0123456789abcdef0123456789abcdef01234567",
                 files: dict | None = None, *, gated: bool = False, token: str = "", host: str = "127.0.0.1",
                 port: int = 0, lfs: set | None = None, tls: bool = False):
        self.repo, self.revision = repo, revision
        self.files = dict(files) if files is not None else {
            "config.json": b'{"model_type": "fake"}',
            ".gitattributes": b"*.safetensors filter=lfs\n",
            "model-00001.safetensors": os.urandom(300_000),
            "sub/model-00002.safetensors": os.urandom(200_000)}
        self.lfs = set(lfs) if lfs is not None else {p for p in self.files if p.endswith(".safetensors")}
        #: Further repos served beside the first (`add`): (repo, revision) → files.
        self.more: dict = {}
        self.gated, self.token = gated, token
        self.corrupt: set = set()
        self.gets: list = []
        self.repos_fetched: list = []
        self.auth: list = []
        #: A `Link: rel="next"` URL the tree answers with (a hub that pages); None: one page.
        self.next_page: str | None = None
        #: A host every file GET is redirected to (302), as the hub sends files off a CDN; None: served here.
        self.redirect: str | None = None
        hub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status: int, body: bytes = b"", headers: dict | None = None) -> None:
                self.send_response(status)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                hub.auth.append(self.headers.get("Authorization"))
                if hub.gated and self.headers.get("Authorization") != f"Bearer {hub.token}":
                    return self._send(401)
                for (repo, rev), files in hub.all().items():
                    if self.path.split("?")[0] == f"/api/models/{repo}/tree/{rev}":
                        return self._send(200, json.dumps(hub.manifest(files)).encode(),
                                          {"Link": f'<{hub.next_page}>; rel="next"'} if hub.next_page else None)
                    prefix = f"/{repo}/resolve/{rev}/"
                    if not self.path.startswith(prefix):
                        continue
                    if hub.redirect:
                        return self._send(302, headers={"Location": hub.redirect + self.path})
                    path = self.path[len(prefix):]
                    if path not in files:
                        return self._send(404)
                    data = files[path]
                    if path in hub.corrupt:
                        data = bytes([data[0] ^ 0xFF]) + data[1:]
                    rng = self.headers.get("Range")
                    start = int(rng.split("=")[1].split("-")[0]) if rng else 0
                    hub.gets.append((path, start))
                    hub.repos_fetched.append(repo)
                    self.send_response(206 if rng else 200)
                    self.send_header("Content-Length", str(len(data) - start))
                    self.end_headers()
                    self.wfile.write(data[start:])
                    return
                return self._send(404)

        self.server = http.server.ThreadingHTTPServer((host, port), Handler)
        #: TLS (`tls=True`): a hub a token may be sent to (fetch-checkpoint refuses a token over plain http). A
        #: self-signed certificate for `host`, made now by the openssl CLI (the python and lb images both carry it);
        #: a client trusts it through `cafile` (SSL_CERT_FILE). None: plain http.
        self.cafile: str | None = None
        self._tls_dir: str | None = None
        if tls:
            self._tls_dir = tempfile.mkdtemp(prefix="fake-hub-tls-")
            cert, key = os.path.join(self._tls_dir, "cert.pem"), os.path.join(self._tls_dir, "key.pem")
            subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                            "-nodes", "-days", "1", "-subj", f"/CN={host}", "-addext", f"subjectAltName=IP:{host}",
                            "-keyout", key, "-out", cert], check=True, capture_output=True)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(cert, key)
            self.server.socket = ctx.wrap_socket(self.server.socket, server_side=True)
            self.cafile = cert
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"{'https' if tls else 'http'}://{host}:{self.server.server_address[1]}"

    def add(self, repo: str, revision: str, files: dict) -> None:
        """Serve one more repo at `revision`."""
        self.more[(repo, revision)] = dict(files)

    def all(self) -> dict:
        return {(self.repo, self.revision): self.files, **self.more}

    def manifest(self, files: dict | None = None) -> list[dict]:
        files = self.files if files is None else files
        out = [{"type": "directory", "path": d, "oid": "0" * 40, "size": 0}
               for d in sorted({p.rsplit("/", 1)[0] for p in files if "/" in p})]
        for path, data in files.items():
            entry = {"type": "file", "path": path, "size": len(data), "oid": blob_sha1(data)}
            if path in self.lfs or path.endswith(".safetensors"):
                entry["lfs"] = {"oid": hashlib.sha256(data).hexdigest(), "size": len(data)}
            out.append(entry)
        return out

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        if self._tls_dir:
            shutil.rmtree(self._tls_dir, ignore_errors=True)


if __name__ == "__main__":
    port, repo, rev = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    hub = FakeHub(repo, rev, {"config.json": b'{"model_type": "demo"}',
                              "model-00001.safetensors": os.urandom(4 << 20)}, port=port)
    print(f"fake hub serving {repo}@{rev[:12]} at {hub.url}", flush=True)
    hub.thread.join()
