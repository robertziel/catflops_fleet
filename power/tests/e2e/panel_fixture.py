"""The gateway panel, UNCHANGED, for the browser test: the gateway's own static files (mounted
read-only from lb/vllm_lb/static, its subdirectories too) and a /lb/status captured from a gateway at test start —
answered on the poll, and pushed once as the status stream's first event (`/lb/stream`: the page follows the gateway
there, and draws nothing until it has spoken). `/auth/session` answers as the gateway's own door does. Nothing here
talks to a gateway; the page's control calls (POST) are answered 403 and counted."""
import json
import pathlib
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATIC = pathlib.Path(sys.argv[1])
STATUS = pathlib.Path(sys.argv[2]).read_bytes()
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".js": "application/javascript; charset=utf-8", ".json": "application/json"}


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?", 1)[0]
        if p == "/lb/status":
            return self._send(200, STATUS, "application/json")
        if p == "/lb/stream":
            return self._stream()
        if p == "/auth/session":       # the gateway's own door (lb connect.LB_SESSION): no sign-in gate in front
            return self._send(200, json.dumps({"door": "lb", "auth": "none"}).encode(), "application/json")
        if p.startswith("/lb/"):
            return self._send(200, b"{}", "application/json")
        name = {"/": "index.html"}.get(p, p.lstrip("/"))
        f = (STATIC / name).resolve()
        if STATIC.resolve() not in f.parents or not f.is_file():        # the static tree only, never above it
            return self._send(404, b"not found", "text/plain")
        return self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"))

    def _stream(self):
        """The status stream as the gateway opens it: the whole status once (`event: status`), then a comment every
        few seconds so the page keeps reading it as alive — nothing changes in a captured status."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(b"event: status\ndata: " + json.dumps(json.loads(STATUS), separators=(",", ":")).encode()
                             + b"\n\n")
            self.wfile.flush()
            while True:
                time.sleep(2)
                self.wfile.write(b": still here\n\n")
                self.wfile.flush()
        except OSError:
            pass                                       # the page went away

    def do_POST(self):
        print("PANEL-CONTROL-POST", self.path, flush=True)
        self._send(403, b'{"error":"fixture"}', "application/json")

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("0.0.0.0", 8000), H).serve_forever()
