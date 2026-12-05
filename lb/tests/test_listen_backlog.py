"""A BURST OF CONNECTIONS IS QUEUED, NEVER DROPPED (vllm_lb/proxy.py `_Server.request_queue_size`).

The gateway's listener took the stdlib's backlog of 5: a burst of simultaneous connects beyond the accept queue had
its SYNs dropped by the kernel, and the clients waited on retransmits or gave up (seen 2026-12-03: 3 of 50 concurrent
board writes failed client-side). Here the accept loop is held still while the burst arrives — the moment every
connect lands in the kernel's queue — and every connect must complete, the kernel must hold all of them in the
listener's accept queue, then every request be answered.

The queue is READ FROM THE KERNEL (TCP_INFO on the listening socket: `tcpi_unacked` is its accept-queue length,
`tcpi_sacked` its backlog), not inferred from how fast the answers come: on a loaded host (the whole suite on every core)
200 handler threads can take longer than any per-answer deadline to serve, and a slow answer is not a dropped connect.
The answers' deadline only bounds a hang.
"""
from __future__ import annotations

import http.client
import socket
import struct
import threading

from vllm_lb.proxy import _Server

#: The kernel truncates a listen backlog to net.core.somaxconn (4096 since Linux 5.4; older kernels and tuned hosts
#: hold less): the queue this host gives the gateway is the smaller of what it asks and that cap, and the burst stays
#: under it — so the test proves the gateway asks for the most, on any host, never the host's sysctl.
with open("/proc/sys/net/core/somaxconn") as _f:
    HOST_CAP = int(_f.read())
BURST = min(200, min(4096, HOST_CAP) - 1)
#: How long the answers may take in all: a bound on a hang, never the drop test (the kernel's queue is that).
HANG_S = 60.0


def accept_queue(server) -> tuple[int, int]:
    """(connections waiting in the listener's accept queue, its backlog), as the kernel holds them (linux tcp_info:
    u8 × 8, then u32 rto, ato, snd_mss, rcv_mss, unacked, sacked — on a LISTEN socket unacked/sacked are the queue's
    length and its limit, what `ss -lt` shows as Recv-Q/Send-Q)."""
    info = server.socket.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 104)
    return struct.unpack_from("II", info, 24)


class _Ok:
    """A handler that answers 200 to anything: the listener is under test, not the gateway."""

    def __init__(self, request, client_address, server) -> None:
        request.recv(65536)
        request.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")


def test_a_burst_of_simultaneous_connects_is_queued_while_the_accept_loop_is_busy_and_all_are_answered():
    server = _Server(("127.0.0.1", 0), _Ok)
    port = server.server_address[1]
    socks, failed = [], []
    try:
        for i in range(BURST):          # nothing accepts yet: each connect must be taken by the kernel's queue alone
            try:
                s = socket.create_connection(("127.0.0.1", port), timeout=0.5)
                s.sendall(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
                socks.append(s)
            except OSError as exc:
                failed.append((i, "connect", repr(exc)))
        queued = accept_queue(server)                   # read before anything accepts, asserted once it serves:
        threading.Thread(target=server.serve_forever, daemon=True).start()   # `shutdown` below waits on serve_forever
        assert failed == [], f"{len(failed)} of {BURST} connects refused or timed out: {failed[:5]}"
        assert queued == (BURST, min(4096, HOST_CAP)), \
            f"the kernel held {queued[0]} of {BURST} connects in an accept queue of {queued[1]}"

        def answered(i, s):
            try:
                s.settimeout(HANG_S)
                r = http.client.HTTPResponse(s)
                r.begin()
                if (r.status, r.read()) != (200, b"ok"):
                    failed.append((i, "answer", r.status))
            except OSError as exc:
                failed.append((i, "answer", repr(exc)))
        readers = [threading.Thread(target=answered, args=(i, s)) for i, s in enumerate(socks)]
        for t in readers:
            t.start()
        for t in readers:
            t.join(HANG_S)
        assert failed == [], f"{len(failed)} of {BURST} connects dropped or unanswered: {failed[:5]}"
    finally:
        for s in socks:
            s.close()
        server.shutdown()
        server.server_close()


def test_the_backlog_asked_for_is_the_kernels_cap():
    assert _Server.request_queue_size == 4096
