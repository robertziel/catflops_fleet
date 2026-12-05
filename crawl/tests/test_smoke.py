#!/usr/bin/env python3
"""Smoke test: prove the running vllm-crawl container actually scrapes a page to Markdown.

This service is the upstream Crawl4AI image unchanged, so there is no project image to run a
suite inside — this is a single stdlib script that hits the LIVE container over its loopback port.

Run it (from the repo root, with the service up via `cd crawl && docker compose up -d`):

    docker run --rm --network host -v "$PWD/crawl/tests":/t -w /t \
      -e CRAWL_BASE="http://127.0.0.1:${CRAWL_PORT}" -e CRAWL_TOKEN="${CRAWL_API_TOKEN}" \
      python:3.12-slim python test_smoke.py

--network host lets the throwaway container reach the 127.0.0.1-published port. It uses only the
stdlib, so the bare python image needs no pip install.

CRAWL_TOKEN must be the same CRAWL_API_TOKEN the service runs with — Crawl4AI 0.9.x requires
`Authorization: Bearer <token>` on every endpoint except /health.

SKIPS (exit 0, naming why) when CRAWL_BASE is unset or the service is not reachable — matching how
the lb broker tests skip when the broker is absent, so a short run is never a silent failure.
FAILS (exit 1) only when the service is up but does not return non-empty Markdown.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

# A stable, tiny public page. example.com is maintained by IANA for exactly this kind of use.
TARGET = "https://example.com"
# Addresses the crawler must REFUSE (its own SSRF egress control, deploy/tests/test_crawl_egress.py):
# loopback, a private address, cloud metadata, and a public DNS name that answers with a private
# address (nip.io) — the rebinding shape a caller's own up-front check cannot see. KNOWN EXCEPTION: Chromium
# never proxies loopback, so a page's subrequest to 127.0.0.1 reaches this container itself (only the static
# /health, /monitor and /playground answer without the token; chat/vllm_chat/readpage.py lists the rest).
MUST_REFUSE = ("http://127.0.0.1:11235/health", "http://10.0.0.1/", "http://169.254.169.254/latest/meta-data/",
               "http://10.0.0.1.nip.io/")


def _skip(reason: str) -> None:
    print(f"SKIP: {reason}")
    sys.exit(0)


def _get(base: str, path: str, timeout: float = 15.0):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return r.status, r.read()


def _post_crawl(base: str, url: str, token: str, timeout: float = 120.0):
    body = json.dumps(
        {
            "urls": [url],
            "browser_config": {"type": "BrowserConfig", "params": {"headless": True}},
            "crawler_config": {"type": "CrawlerRunConfig", "params": {"cache_mode": "bypass"}},
        }
    ).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(base + "/crawl", data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def _refused(base: str, url: str, token: str) -> str:
    """'' when the crawler refused `url`; else what it returned instead."""
    try:
        status, payload = _post_crawl(base, url, token, timeout=60.0)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        return "" if "blocked" in body.lower() else f"HTTP {e.code}: {body[:200]}"
    results = payload.get("results") or []
    if not results or results[0].get("success") is not True:
        return ""
    return f"HTTP {status}, {len(_markdown_of(results[0]))} chars of Markdown"


# The same addresses as a page's own SUBREQUESTS (fetch from its script): the browser's traffic, not the
# top-level navigation the API checks. The pinning proxy must answer each with ITS 403 — a failure would not
# say who stopped it.
SUBREQUEST_MUST_FAIL = ("http://10.0.0.1/", "http://169.254.169.254/latest/meta-data/", "http://10.0.0.1.nip.io/")
# The control: a public, CORS-open JSON endpoint, fetched in cors mode so the browser records its real status
# (a no-cors fetch's opaque answer is logged as ERR_ABORTED, and the crawler's text mode skips images). It must
# come back 200 THROUGH the same proxy — so a 403 on the others is the proxy refusing, not the probe broken.
SUBREQUEST_CONTROL = "https://api.github.com/zen"
_PROBE_PAGE = ("raw:<html><body><p>probe</p><script>"
               "fetch(%s, {cache: 'no-store'}).then(r => r.text()).catch(() => 0);"
               "for (const u of %s) fetch(u, {mode: 'no-cors', cache: 'no-store'}).catch(() => 0);"
               "</script></body></html>")


def _subrequests_through(base: str, token: str, timeout: float = 120.0) -> dict:
    """{url: [what the browser saw]} for a page whose script fetches SUBREQUEST_MUST_FAIL. A raw: page's
    script runs; capture_network_requests lists each request's response status or its failure."""
    body = json.dumps({
        "urls": [_PROBE_PAGE % (json.dumps(SUBREQUEST_CONTROL), json.dumps(list(SUBREQUEST_MUST_FAIL)))],
        "crawler_config": {"type": "CrawlerRunConfig", "params": {
            "cache_mode": "bypass", "capture_network_requests": True,
            "wait_for": "js:() => new Promise(r => setTimeout(() => r(true), 4000))"}},
    }).encode()
    req = urllib.request.Request(base + "/crawl", data=body, method="POST", headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        payload = json.loads(r.read())
    seen: dict = {u: [] for u in (SUBREQUEST_CONTROL, *SUBREQUEST_MUST_FAIL)}
    for ev in (payload.get("results") or [{}])[0].get("network_requests") or []:
        url = ev.get("url")
        if url in seen and ev.get("event_type") in ("response", "request_failed"):
            seen[url].append(ev.get("status") if ev.get("event_type") == "response" else "failed")
    return seen


def _markdown_of(result: dict) -> str:
    """Crawl4AI's markdown field is a string in some versions and an object
    ({raw_markdown, fit_markdown, ...}) in others — accept either."""
    md = result.get("markdown")
    if isinstance(md, str):
        return md
    if isinstance(md, dict):
        return md.get("raw_markdown") or md.get("fit_markdown") or ""
    return ""


def main() -> None:
    base = os.environ.get("CRAWL_BASE")
    if not base:
        _skip("CRAWL_BASE unset — point it at the running service, e.g. http://127.0.0.1:11235")
    base = base.rstrip("/")

    try:
        status, _ = _get(base, "/health")
    except (urllib.error.URLError, ConnectionError, OSError) as e:
        _skip(f"{base} not reachable ({e}) — is `docker compose up -d` running in crawl/?")

    assert status == 200, f"/health returned {status}, expected 200"
    print(f"health OK: {base}/health -> 200")

    token = os.environ.get("CRAWL_TOKEN", "")
    status, payload = _post_crawl(base, TARGET, token)
    assert status == 200, f"/crawl returned HTTP {status}"
    assert payload.get("success") is True, f"/crawl success != true: {str(payload)[:300]}"

    results = payload.get("results") or []
    assert results, f"/crawl returned no results: {str(payload)[:300]}"
    md = _markdown_of(results[0])
    assert md.strip(), f"/crawl returned empty Markdown for {TARGET}"
    # example.com's body always mentions its domain purpose; a loose check that real rendered text
    # came back, not a brittle exact title (the page's wording changes over time).
    assert "domain" in md.lower(), f"Markdown has no recognizable text from {TARGET}: {md[:200]!r}"

    print(f"crawl OK: {TARGET} -> {len(md)} chars of Markdown")
    for url in MUST_REFUSE:
        got = _refused(base, url, token)
        assert not got, f"the crawler READ {url} ({got}) — its SSRF egress control is off"
        print(f"egress OK: {url} refused")
    subs = _subrequests_through(base, token)
    control = subs.pop(SUBREQUEST_CONTROL)
    assert control == [200], \
        f"the control subrequest to {SUBREQUEST_CONTROL} got {control}, not [200]: the probe cannot tell refused from broken"
    print(f"egress OK: control subrequest {SUBREQUEST_CONTROL} -> {control}")
    for url, saw in subs.items():
        assert saw, f"the probe page's subrequest to {url} was never made — the probe proves nothing"
        assert all(x == 403 for x in saw), \
            f"a page's subrequest to {url} got {saw}, not the egress proxy's 403 — is the proxy in the browser's path?"
        print(f"egress OK: subrequest {url} -> {saw}")
    print("--- Markdown snippet ---")
    print(md.strip()[:400])
    print("--- PASS ---")


if __name__ == "__main__":
    main()
