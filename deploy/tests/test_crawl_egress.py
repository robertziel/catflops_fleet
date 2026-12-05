"""The Crawl4AI service keeps its own SSRF egress control on (crawl/docker-compose.yml).

WHY: callers hand the crawler URLs they did not write (a chat model's read_page, a research
agent's links). A caller can check the address it was given, but not what the browser does next:
Chromium resolves the host again at connect time (DNS rebinding), follows redirects and loads
subresources. Crawl4AI 0.9.4's server holds that line itself — its Chromium dials only through a
localhost pinning proxy (egress_proxy.py: resolve once, refuse any non-global address, dial the
pinned IP), every hop included. Live 2026-11-18: a LAN IP, a nip.io name for it, loopback and
169.254.169.254 came back "URL blocked (SSRF protection)".

Two things turn it off or lose it: CRAWL4AI_ALLOW_INTERNAL_URLS=true, or an image older than the
control. Both are pinned here; the live behaviour is crawl/tests/test_smoke.py's.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

COMPOSE = Path(__file__).resolve().parents[2] / "crawl" / "docker-compose.yml"
#: the first release whose server runs the pinning egress proxy for its browser
MIN_VERSION = (0, 9, 4)


class CrawlEgressTest(unittest.TestCase):
    def setUp(self):
        self.text = COMPOSE.read_text(encoding="utf-8")
        self.code = "\n".join(ln.split("#", 1)[0] for ln in self.text.splitlines())

    def test_the_internal_urls_switch_is_never_set(self):
        self.assertNotIn("CRAWL4AI_ALLOW_INTERNAL_URLS", self.code)

    def test_no_proxy_bypass_or_host_network_reaches_around_it(self):
        for word in ("NO_PROXY", "no_proxy", "network_mode: host", "CRAWL4AI_UPSTREAM_PROXY"):
            self.assertNotIn(word, self.code, word)

    def test_the_image_carries_the_egress_control(self):
        m = re.search(r"^\s*image:\s*unclecode/crawl4ai:(\d+)\.(\d+)\.(\d+)\s*$", self.code, re.M)
        self.assertIsNotNone(m, "the crawl image is pinned to an exact unclecode/crawl4ai version")
        self.assertGreaterEqual(tuple(int(g) for g in m.groups()), MIN_VERSION)


if __name__ == "__main__":
    unittest.main()
