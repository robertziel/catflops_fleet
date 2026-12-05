"""The test fakes' own contract: an address a test hands out stays THAT test's.

Every xdist worker shares one network namespace, and a server started on port 0 is given any port nobody holds. So a
port a test merely remembers — to point a backend at "nothing", or to start a server on a moment later — can be handed
to another worker's server in between, and the test then talks to that server (seen as hangs and timeouts under
`-n auto` only). `fakes.held_port()` keeps the port BOUND, never listening, until the test ends."""
from __future__ import annotations

import errno
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tests import fakes


def test_a_held_port_is_nobody_elses_refuses_and_can_still_be_served_on():
    port = fakes.held_port()
    with socket.socket() as other:                     # no SO_REUSEADDR: as an automatic (port 0) bind is judged
        with pytest.raises(OSError) as taken:
            other.bind(("127.0.0.1", port))
        assert taken.value.errno == errno.EADDRINUSE
    with socket.socket() as client, pytest.raises(ConnectionRefusedError):
        client.settimeout(5)
        client.connect(("127.0.0.1", port))
    # the server the test meant it for binds it explicitly, as every server here does (SO_REUSEADDR)
    server = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            pass
    finally:
        server.server_close()
    holder = fakes._HELD[-1]
    assert holder.getsockname()[1] == port
    fakes.release_held_ports()
    # given back: its holder is closed and forgotten. Never a bind to the number afterwards — every worker shares the
    # namespace, and a port given back is any other test's to be handed the same instant.
    assert holder.fileno() == -1 and fakes._HELD == []


@pytest.fixture(scope="module")
def after_the_test():
    """Sockets a test held, checked AFTER that test's own teardown: a module-scoped fixture is torn down later than
    every function-scoped one — conftest's autouse `held_ports` among them."""
    held: list[socket.socket] = []
    yield held
    assert held and all(s.fileno() == -1 for s in held), "a test ended and a port it held was not given back"


def test_every_test_gives_its_held_ports_back(after_the_test):
    """The test never releases: conftest's autouse `held_ports` does, at its teardown (`after_the_test` then looks).
    Red with that release removed — as an error of this test."""
    fakes.held_port()
    after_the_test.extend(fakes._HELD)
    assert len(after_the_test) == 1 and after_the_test[0].fileno() != -1


def test_no_test_asks_for_a_port_it_does_not_hold():
    from pathlib import Path
    users = [p.name for p in Path(__file__).parent.glob("*.py") if "free_port" in p.read_text() and p.name != Path(__file__).name]
    assert users == [], f"free_port() hands out a port nobody holds; use fakes.held_port(): {users}"
