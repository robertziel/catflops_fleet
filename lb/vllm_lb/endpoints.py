"""EACH LOAD BALANCER'S OWN ENDPOINT — the wiring (env) and the one check of every port against it.

WHY (operator, 2026-12-04: "why can't connect anyway, no load balancer, no details about load balancer ports etc?" —
then: "how to setup custom port on each new load balancer loaded? It should be doable"): a load balancer was only a
route inside the gateway's one port, so a client had no address that meant "this load balancer", and the panel had
nothing to show it. Now each load balancer may state its own `port` (fleet `load_balancers.<name>.port`, chosen on the
board when it is created and editable later) and the gateway listens there for it alone (proxy.py `_lb_listeners`).

ONE PLACE PER VALUE. What a deployment IS lives in the fleet file: which load balancer answers on which port. How it
is WIRED is env, read here and nowhere else, each REQUIRED (no default; `from_env` refuses the boot naming it):

  LB_LISTEN           `host:port` of the gateway's MAIN listener (inside the container) — its UI, its API, /v1 for
                      every load balancer by the model a request names. Until 2026-12-04 the code defaulted it to
                      0.0.0.0:8010; a deployment value never has a default.
  LB_ENDPOINT_PORTS   `first-last`, the TCP range compose PUBLISHES for load balancer endpoints, in one line — so a new
                      load balancer's port needs no compose change and no restart. Every load balancer's port lies
                      inside it; it never holds LB_LISTEN's port.
  LB_ENDPOINT_BIND    the host address compose publishes that range on (an IP literal) — WHO can reach an endpoint is
                      this one value: 127.0.0.1 is the host and its containers only. The gateway has no sign-in of its
                      own, so anything off loopback is the operator's explicit choice (lb/.env.example says what each
                      exposes).
  LB_ENDPOINT_URLS    `network=scheme://host,…` — the base a client on each named network dials (the panel appends
                      the port), and so the names each load balancer's port answers to at that port (`allowed_at`).
                      The gateway never detects an address; a network not listed is said to be "not configured".

THE CHECK (`refusal`), at boot and on every fleet the live swap would take (config.Config.with_fleet, so a board write
or a hand edit with a bad port is refused with nothing written): each port inside LB_ENDPOINT_PORTS, not LB_HW_PORT.
Two load balancers on one port is the table's own invariant (load_balancers.check)."""
from __future__ import annotations

import ipaddress
import re
import urllib.parse
from typing import Iterable, Mapping

from vllm_lb import protocols as protocol_words

#: THE LOWEST PORT a load balancer endpoint range may hold (security review 2026-12-04): below it are the system ports
#: (ssh 22, dns 53, http 80 …) — a range published there would shadow, or be taken for, a host service.
PORTS_FLOOR = 1024
# ── WHAT A LAN CLIENT CAN ASK OF A LOAD BALANCER'S PORT (security review 2026-12-04) ──────────────────────────────
# The endpoints may be published on the LAN with no sign-in (the operator's choice, 2026-12-04: "why not exposing it to
# our local network to allow harness to connect?!"). What keeps that acceptable is how little a port answers and how
# much one client can hold. Each bound is a stated constant here — the main port (the operator's, behind its sign-in)
# keeps none of them.

#: The largest request body a load balancer's port reads: 32 MiB — the Anthropic API's own request limit, and above
#: the OpenAI audio limit (25 MB). Past it: 413 `body_too_large` before the rest is read (a stated Content-Length) or as
#: soon as the cap is crossed (chunked), and the connection is closed.
LB_PORT_BODY_MAX_BYTES = 32 * 1024 * 1024
#: How long a load balancer's port waits on ONE read or write of its client socket: 60 s. A client that stops sending
#: mid-request, or holds a kept-alive connection idle, is cut off; a streamed answer writes far more often than this,
#: and the wait for a backend's first byte is on the backend's socket, not this one.
LB_PORT_TIMEOUT_S = 60
#: How many connections ONE load balancer's port serves at once: 64 (with the body cap, at most 2 GiB of bodies held).
#: Past it a new connection is answered 503 `too_many_connections` at once and closed — never queued on a thread.
LB_PORT_CONNECTIONS_MAX = 64
#: How long a load balancer's port gives a client to send ONE WHOLE REQUEST — its request line, its headers and its
#: body — counted from when the gateway starts waiting for it (the connection's accept, or the end of the previous
#: request on a kept-alive one): 120 s (32 MiB at under 3 Mbit/s still fits). The per-read timeout above is reset by
#: every byte, so a steady trickle of header lines or body bytes never trips it; this bounds the whole request
#: (security re-checks 2026-12-04). Past it: 408 — `request_too_slow` in the headers, `body_too_slow` in the body —
#: and the connection closed. A streamed answer after it is not bounded by this.
LB_PORT_REQUEST_DEADLINE_S = 120
#: CHUNKED FRAMING, bounded on every port (a valid client never comes near): a chunk-size line is hex digits and at
#: most a short extension — 128 bytes; a trailer line 1024 bytes, and at most 16 of them. An unbounded readline() read a
#: 200 MiB "size line" with no newline whole into memory (security re-check 2026-12-04). Past any: 400 `bad_chunked_body`.
CHUNK_LINE_MAX_BYTES = 128
CHUNK_TRAILER_LINE_MAX_BYTES = 1024
CHUNK_TRAILERS_MAX = 16
#: A chunk size is 1-16 hex DIGITS and nothing else (an optional `;extension` after it): int(x, 16) alone takes "-1",
#: "0x1", "+1", "1_0" — and "-1" repeated was an endless run of empty chunks that never met the body cap, 3M loop turns
#: in 8 s on the gateway's one GIL (security re-check 2 2026-12-04). Anything else: 400 `bad_chunked_body`.
CHUNK_SIZE_RE = re.compile(rb"[0-9a-fA-F]{1,16}")
#: The most chunks one body may arrive in: 4096. One-byte chunks are the same loop as empty ones — the bytes stay under
#: the cap while the gateway spends a loop turn per byte. Real clients send a handful of large chunks. Past it: 400.
CHUNKS_MAX = 4096
#: The POST paths a load balancer's port relays as a MULTIPART upload (the audio routes); every other relayed path
#: takes JSON, and must say so (415 `json_required`): the priority refusal reads the parsed JSON body, so a body sent
#: as text/plain or untyped would otherwise reach the engine unread.
LB_PORT_MULTIPART_POSTS = frozenset(p for p in protocol_words.PATHS[protocol_words.OPENAI_TRANSCRIPTIONS])
#: The ONLY POST paths a load balancer's port relays: every protocol's stated paths (protocols.PATHS), matched EXACTLY
#: on the raw path (the query after `?` is the engine's). Anything else — /v1/completions, an engine's LoRA or admin
#: route — is 404 there. The exact match is also what refuses `..`, `%`-encodings, `//` and `;`: no stated path holds
#: one, so a path that does is never a member (a separate character list would be a second, dead rule).
LB_PORT_POSTS = frozenset(p for paths in protocol_words.PATHS.values() for p in paths)

#: A network's label in LB_ENDPOINT_URLS: what the panel names it (loopback, docker, lan, tailnet, …).
_NETWORK = re.compile(r"[a-z][a-z0-9_-]*")


def _required(name: str, raw: str | None, what: str) -> str:
    if raw is None:
        raise ValueError(f"{name} is required: {what} (lb/.env.example)")
    if not raw.strip():
        raise ValueError(f"{name} is empty: {what} (lb/.env.example)")
    return raw.strip()


def _port(name: str, raw: str) -> int:
    if not raw.isdigit() or not 0 < int(raw) < 65536:
        raise ValueError(f"{name}: {raw!r} is no TCP port (1-65535)")
    return int(raw)


def parse_listen(raw: str | None) -> tuple[str, int]:
    """LB_LISTEN → (host, port): the main listener inside the container."""
    said = _required("LB_LISTEN", raw, "the gateway's main listener inside its container, host:port (e.g. "
                                       "0.0.0.0:8010; compose publishes that port)")
    host, sep, port = said.rpartition(":")
    if not sep or not host:
        raise ValueError(f"LB_LISTEN={said!r} must be host:port (e.g. 0.0.0.0:8010)")
    # Port 0 is a STATED value, not an absent one: the kernel binds a free port and the gateway reads it back (a test
    # or a probe that cannot know a free port in advance) — never a stand-in for a port nobody chose.
    return host, 0 if port == "0" else _port("LB_LISTEN", port)


def parse_range(raw: str | None) -> tuple[int, int]:
    """LB_ENDPOINT_PORTS → (first, last), inclusive."""
    said = _required("LB_ENDPOINT_PORTS", raw, "the TCP range compose publishes for load balancer endpoints, "
                                               "first-last (e.g. 8020-8029)")
    first, sep, last = said.partition("-")
    if not sep:
        raise ValueError(f"LB_ENDPOINT_PORTS={said!r} must be first-last (e.g. 8020-8029)")
    lo, hi = _port("LB_ENDPOINT_PORTS", first.strip()), _port("LB_ENDPOINT_PORTS", last.strip())
    if lo > hi:
        raise ValueError(f"LB_ENDPOINT_PORTS={said!r}: its first port is above its last")
    if lo < PORTS_FLOOR:
        raise ValueError(f"LB_ENDPOINT_PORTS={said!r} reaches below {PORTS_FLOOR}: the ports under it are the host's "
                         f"system services' (ssh, dns, http …) — choose a range from {PORTS_FLOOR} up")
    return lo, hi


def parse_bind(raw: str | None) -> str:
    """LB_ENDPOINT_BIND → the IP literal compose publishes the range on."""
    said = _required("LB_ENDPOINT_BIND", raw, "the host address compose publishes load balancer endpoints on — "
                                              "127.0.0.1 keeps them on this host and its containers")
    try:
        ipaddress.ip_address(said)
    except ValueError:
        raise ValueError(f"LB_ENDPOINT_BIND={said!r} must be an IP address (e.g. 127.0.0.1), with no port: the "
                         f"ports are LB_ENDPOINT_PORTS") from None
    return said


def parse_urls(raw: str | None) -> tuple[tuple[str, str], ...]:
    """LB_ENDPOINT_URLS → ((network, base), …) in the order written; a base is scheme://host with no port and no path."""
    said = _required("LB_ENDPOINT_URLS", raw, "the base a client on each network dials, network=scheme://host,… "
                                              "(e.g. loopback=http://127.0.0.1,docker=http://vllm-lb) — shown on the panel, and "
                                              "each load balancer's port answers to these hosts at its port")
    out: dict[str, str] = {}
    for item in (p.strip() for p in said.split(",")):
        network, sep, base = item.partition("=")
        network, base = network.strip(), base.strip()
        parts = urllib.parse.urlsplit(base)
        if not sep or not _NETWORK.fullmatch(network):
            raise ValueError(f"LB_ENDPOINT_URLS: {item!r} must be network=scheme://host (a lowercase network name)")
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.port is not None \
                or parts.path not in ("", "/") or parts.query or parts.fragment or parts.username:
            raise ValueError(f"LB_ENDPOINT_URLS: {network}={base!r} must be http(s)://host — no port (each load "
                             f"balancer's is its own) and no path")
        if network in out:
            raise ValueError(f"LB_ENDPOINT_URLS names {network} twice")
        out[network] = f"{parts.scheme}://{parts.netloc}"
    return tuple(out.items())


def allowed_at(allowed: tuple, urls: Iterable[tuple[str, str]], port: int) -> tuple:
    """THE NAMES A LOAD BALANCER'S PORT ANSWERS TO (host_guard.py), beyond its loopback names: LB_ALLOWED_HOSTS, and
    every host LB_ENDPOINT_URLS names AT THIS PORT — the deployment already stated those are the addresses a client on
    each network dials, so a port set on the board answers its LAN and docker clients at once, with no second list to
    edit and no restart. A host at another port is still refused (421): the DNS-rebinding guard keeps its rule."""
    from vllm_lb.host_guard import parse_authority
    return (*allowed, *(parse_authority(f"{urllib.parse.urlsplit(base).netloc}:{port}") for _, base in urls))


def path_refusal(method: str, raw_path: str) -> bool:
    """Is this request NOT one a load balancer's port answers? GET/HEAD /v1/models (and /v1/models/<id>), GET /healthz, POST one of
    LB_PORT_POSTS — each matched exactly on the RAW path, before any decoding (the query after `?` is the engine's)."""
    path = raw_path.split("?", 1)[0]
    if method in ("GET", "HEAD"):
        # GET /v1/models/<id> too (both APIs' Retrieve): answered from this port's own listing
        return path not in ("/v1/models", "/healthz") and not path.startswith("/v1/models/")
    return method != "POST" or path not in LB_PORT_POSTS


def range_refusal(ports: tuple[int, int], listen_port: int) -> str | None:
    """Why the published range cannot be — it holds the main listener's port — or None."""
    if ports[0] <= listen_port <= ports[1]:
        return (f"LB_ENDPOINT_PORTS {ports[0]}-{ports[1]} holds LB_LISTEN's port {listen_port}: the main listener and "
                f"the load balancer endpoints are published apart")
    return None


def refusal(load_balancers: Iterable, ports: tuple[int, int] | None, hw_port: int) -> str | None:
    """The first load balancer port the wiring refuses, in words naming the key and the value — or None.
    `ports`: LB_ENDPOINT_PORTS (None: a Config built by hand with no range — then no port is allowed)."""
    for lb in load_balancers:
        if lb.port is None:
            continue
        where = f"load_balancers.{lb.name}.port {lb.port}"
        if hw_port and lb.port == hw_port:
            return f"{where} is LB_HW_PORT's (the hardware listener's): choose another"
        if ports is None or not ports[0] <= lb.port <= ports[1]:
            span = "none is set" if ports is None else f"{ports[0]}-{ports[1]}"
            return (f"{where} is outside LB_ENDPOINT_PORTS ({span}), the range compose publishes: choose a port "
                    f"inside it, or widen it in lb/.env")
    return None


def view(lb, urls: Iterable[tuple[str, str]], bind: str) -> dict:
    """WHAT THE PANEL SHOWS of one load balancer's endpoint: its port, and per configured network the base URL a
    client dials (`<base>:<port>`), the OpenAI base URL (`…/v1`) and Claude Code's ANTHROPIC_BASE_URL (no /v1) — or,
    with no port, `None` URLs and why. `bind`: where the range is published (said beside, so "who can reach it" is on
    the page, not guessed)."""
    if lb.port is None:
        return {"port": None, "bind": bind, "networks": [],
                "missing": f"no endpoint: set a port for {lb.name} (it is reached only through the main port, by the "
                           f"model a request names)"}
    return {"port": lb.port, "bind": bind, "missing": None, "networks": [
        {"network": net, "url": f"{base}:{lb.port}", "openai_base_url": f"{base}:{lb.port}/v1",
         "anthropic_base_url": f"{base}:{lb.port}"} for net, base in urls]}


def free_port(load_balancers: Mapping, ports: tuple[int, int] | None, hw_port: int) -> int | None:
    """The lowest port of the range no load balancer holds (and not LB_HW_PORT) — what "+ New" offers — or None."""
    if ports is None:
        return None
    held = {lb.port for lb in load_balancers.values()} | {hw_port}
    return next((p for p in range(ports[0], ports[1] + 1) if p not in held), None)
