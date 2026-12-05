The gateway statuses the end-to-end test serves to the panel and to the power service (run_e2e.sh): the test owns
them, so which boxes must be held is known from the file and never from whatever a live gateway says that day.

Each is one GET /lb/status of this repository's gateway on a shipped example fleet with no box reachable (so every
server it could not observe reads `unknown`, which power counts as running):

  one-server.json       the test suite's pair fleet (lb/tests/fleet_files.py PAIR): `pair` on box-a + box-b, unknown,
                        with the gateway's own words on it (`detail`); two classic servers not answering
                        (unknown, so they hold their boxes too).
                        Held: box-a, box-b. Not held: box-c.
  several-servers.json  lb/fleet.parallel.example.yml with `node` activated: `pair` on box-a + box-b and `node` on
                        box-c. EDITED after the capture: `servers.pair.state` is "off" (its `detail` empty) and
                        `declared[pair].holding` is false, so one server is off and one is not. Held: box-c. Not held: box-a, box-b.

browser.py derives the held boxes from the file it is served (power's rule, README B9) and asserts both sides.
