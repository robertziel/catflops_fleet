#!/usr/bin/env python3
"""The power buttons as a real Chromium sees them on the UNCHANGED gateway panel, behind an nginx
front that mirrors the edge vhost (sub_filter + /power/), with the REAL vllm-power in DRY-RUN mode
and a fake Ubuntu box built by the REAL install/host-setup.sh. Prints PASS/FAIL per check,
writes PNGs to --out, exits 1 on any failure.

  docker run --rm --network fp-e2e -v "$PWD":/src:ro -v <out>:/out chat-audit:1.55.0 \
      python3 /src/tests/e2e/browser.py --base http://front:8080 --out /out
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request

from playwright.sync_api import sync_playwright

results: list[tuple[bool, str]] = []


def check(ok: bool, what: str, detail: str = ""):
    results.append((bool(ok), what))
    print(("PASS " if ok else "FAIL ") + what + (f"  [{detail}]" if detail and not ok else ""), flush=True)


def http(base, path, *, method="GET", body=None, headers=None, auth=True):
    h = dict(headers or {})
    if auth:
        h["Authorization"] = "Basic " + base64.b64encode(b"operator:e2e-pass").decode()
    req = urllib.request.Request(base + path, data=body, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


#: A server's states in which nothing runs on its boxes (fleet_power.app.SERVER_OFF, restated: this script runs in an
#: image without the service's package, and a rule checked against itself proves nothing).
OFF = ("off", "failed", "stopped")


def held_boxes(status: dict, inventory: dict) -> dict:
    """box -> must a power-off of it ask for the tick, by power's rule (README B9) on the status this test serves:
    a server that is not off holds the boxes it names — a server of the run, a declared one outside it that holds
    its boxes, a classic one the gateway does not state off; one that cannot be placed (no box named, or one this
    inventory does not know) holds every `in_cluster` box."""
    views = status["servers"]
    up = [list((v.get("boxes") or {}).keys() or (v.get("topology") or {}).get("boxes") or [])
          for v in views.values() if v.get("state") not in OFF]
    up += [list(d.get("boxes") or []) for d in status["declared"] if d["name"] not in views and d.get("holding") is not False]
    up += [[b["box"]] if b.get("box") else [] for b in status.get("backends") or []
           if b.get("kind") != "cluster" and b.get("server") not in views
           and not (b.get("parked") is True and b.get("live") is not True)]
    unplaced = any(not boxes or any(b not in inventory for b in boxes) for boxes in up)
    return {name: any(name in boxes for boxes in up) or (bool(box["in_cluster"]) and unplaced)
            for name, box in inventory.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://front:8080")
    ap.add_argument("--out", default="/out")
    a = ap.parse_args()
    base, out = a.base, a.out

    # ── the door, over HTTP through the nginx front ─────────────────────────────────────────
    check(http(base, "/", auth=False)[0] == 401, "panel without credentials -> 401")
    check(http(base, "/power/api/state", auth=False)[0] == 401, "/power/ without credentials -> 401")
    st, body = http(base, "/")
    check(st == 200 and body.count(b'<script src="/power/button.js" defer></script></body>') == 1,
          "panel HTML carries exactly one injected button.js before </body>")
    st, body = http(base, "/gateway.js")
    # WITHOUT INJECTION: the tag nginx adds to the panel's HTML is in no other asset (the script may well NAME
    # /power/button.js in a comment of its own: that is its text, not an injection).
    check(st == 200 and b'<script src="/power/button.js" defer></script>' not in body,
          "other assets pass through without injection")
    st, body = http(base, "/lb/status")
    check(st == 200 and b"button.js" not in body, "/lb/status (JSON) untouched")
    st, _ = http(base, "/power/api/confirm", method="POST", body=b'{"box":"box-b","action":"poweroff"}',
                 headers={"Content-Type": "text/plain", "Origin": base})
    check(st == 415, "confirm with text/plain through nginx -> 415", str(st))
    st, _ = http(base, "/power/api/confirm", method="POST", body=b'{"box":"box-b","action":"poweroff"}',
                 headers={"Content-Type": "application/json", "Origin": "https://evil.example"})
    check(st == 403, "confirm from another Origin through nginx -> 403", str(st))
    st, _ = http(base, "/power/api/confirm", method="POST", body=b'{"box":"edge","action":"poweroff"}',
                 headers={"Content-Type": "application/json", "Origin": base})
    check(st == 404, "confirm for an unknown box -> 404", str(st))
    st, _ = http(base, "/power/api/confirm", method="POST", body=b'{"box":"box-b","action":"poweroff"}',
                 headers={"Content-Type": "application/json", "Origin": base,
                          "X-Power-User": "mallory", "X-Power-Gate": "forged"})
    check(st == 200, "client-sent X-Power-User/X-Power-Gate are replaced by nginx's (audit must say operator)", str(st))
    # THE SERVICE REACHED DIRECTLY, past nginx. Two doors, in the service's own order: the Host it is asked for must
    # be one it serves (POWER_ALLOWED_HOSTS — a DNS-rebinding page asks for another), else 421 before anything is
    # read; then the gate secret only nginx holds, else 403. Each is asked for on its own.
    st, _ = http("http://power:8016", "/power/api/state", auth=False)
    check(st == 421, "the service reached directly by a Host it does not serve -> 421", str(st))
    st, _ = http("http://power:8016", "/power/api/state", auth=False, headers={"Host": "front"})
    check(st == 403, "the service reached directly as its served Host, no nginx gate secret -> 403", str(st))

    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": 1440, "height": 1000},
                            http_credentials={"username": "operator", "password": "e2e-pass"})
        page = ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        console: list[str] = []
        refused: list[str] = []
        page.on("console", lambda m: console.append(m.text[:300]) if m.type == "error" else None)
        page.on("response", lambda r: refused.append(f"{r.status} {r.url}") if r.status >= 400 else None)
        page.goto(base + "/")
        try:
            page.wait_for_selector("#lb-backends article.card .pw-ctl", timeout=15000)
        except Exception:
            # WHY the panel drew no machine card with a control, in its own words, before the failure
            print("NO MACHINE CARD WITH A CONTROL. page errors:", errors, "console:", console[:8],
                  "refused:", sorted(set(refused))[:12], flush=True)
            raise
        page.wait_for_timeout(1500)

        def ctl_boxes():
            return page.eval_on_selector_all("#lb-backends .pw-ctl", "els => els.map(e => e.dataset.box)")

        # Which machine cards the panel actually draws is the LB's business, not this service's:
        # it draws one per backend, and box-c stopped being a backend when its ollama model was
        # removed (2026-09-25). So expect a control on every machine card that IS there, and say
        # out loud when box-c is not among them — its ⏻ is then unreachable from the panel.
        names = page.eval_on_selector_all(
            "#lb-backends article.card .box-name",
            "els => els.map(e => ((e.firstChild && e.firstChild.nodeValue) || e.textContent).trim())")
        machines = [n for n in names if n in ("box-a", "box-b", "box-c")]
        boxes = ctl_boxes()
        check("box-a" in machines and "box-b" in machines,      # else the check below is vacuous
              "the panel draws both GB10 box machine cards", str(machines))
        check(sorted(boxes) == sorted(machines), "a ⏻ control on every machine card the panel draws",
              f"controls={boxes} cards={machines}")
        if "box-c" not in machines:
            print("NOTE box-c has no machine card in #lb-backends (the LB lists box-a, box-b and "
                  "the cluster as backends): its ⏻ cannot be reached or exercised from the panel.",
                  flush=True)
        st, body = http(base, "/power/api/state")
        check(st == 200 and b'"box-c"' in body, "the service still offers box-c in /api/state", str(st))
        # WHICH BOXES ARE HELD is read off the status this test serves — never assumed: held and not-held both.
        status = json.loads(http(base, "/lb/status")[1])
        held = held_boxes(status, json.loads(body)["boxes"])
        print(f"NOTE servers {({n: v.get('state') for n, v in status['servers'].items()})}: held {held}", flush=True)
        check(any(held.values()) and not all(held.values()), "this status holds some boxes and not others", str(held))
        for name, want in sorted(held.items()):
            st, got = http(base, "/power/api/confirm", method="POST", headers={"Content-Type": "application/json", "Origin": base},
                           body=json.dumps({"box": name, "action": "poweroff"}).encode())
            got = json.loads(got)
            check(st == 200 and got.get("needs_cluster_ack") is want,
                  f"{name}: a power-off {'asks for' if want else 'asks for no'} tick", f"{st} {got.get('needs_cluster_ack')}")
        # A CONTROL IS A BOX'S, never a server's: the panel also draws a card per server (its engine card, named by
        # the server and its topology) — none of those carries a ⏻, and no control sits outside the machine cards.
        elsewhere = page.evaluate("""() => ({
            named: [...document.querySelectorAll('.box-name')].filter(e => !e.closest('#lb-backends')).length,
            controls: [...document.querySelectorAll('.pw-ctl')].filter(e => !e.closest('#lb-backends')).length})""")
        check(elsewhere["named"] >= 1, "the panel draws a server's card beside the machine cards", str(elsewhere))
        check(elsewhere["controls"] == 0, "no control on a server's card", str(elsewhere))
        phases = page.evaluate("""() => Object.fromEntries([...document.querySelectorAll('#lb-backends .pw-ctl')]
            .map(e => [e.dataset.box, e.querySelector('.pw-phase').textContent]))""")
        expect = {"box-a": "off", "box-b": "on", "box-c": "on"}
        check(phases == {m: expect[m] for m in machines}, "live phases shown", str(phases))
        page.wait_for_timeout(7000)                       # two of the panel's 3 s rebuilds
        check(sorted(ctl_boxes()) == sorted(machines), "controls survive the panel's card rebuilds")
        page.screenshot(path=f"{out}/panel-desktop.png", full_page=True)
        page.locator('.pw-ctl[data-box="box-b"]').screenshot(path=f"{out}/control-box-b.png")

        # ── the press-and-hold: a mouse held down on the button for `ms`, then released ─────────
        def fill():
            return page.evaluate("""() => { const f = document.querySelector('dialog.pw-dialog .pw-fill');
                return f ? new DOMMatrix(getComputedStyle(f).transform).a : null; }""")

        def hold_for(loc, ms, mid=None):
            bb = loc.bounding_box()
            page.mouse.move(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
            page.mouse.down()
            if mid:
                page.wait_for_timeout(ms // 3)
                mid()
                page.wait_for_timeout(ms - ms // 3)
            else:
                page.wait_for_timeout(ms)
            page.mouse.up()

        # ── box-b: power off, dry run, under a running cluster ───────────────────────────────
        page.click('.pw-ctl[data-box="box-b"] .pw-btn')
        dlg = page.locator("dialog.pw-dialog")
        dlg.locator("button.pw-hold").wait_for(timeout=10000)
        text = dlg.inner_text()
        check("Power off box-b?" in text, "dialog names the box and action")
        check("DRY RUN" in text, "dialog says DRY RUN")
        check("The server goes down" in text and "needs Start" in text,
              "dialog states the box's consequence, the inventory's own words")
        # Whatever the gateway says right now — the live cluster is "running" between benchmark
        # configurations and "starting"/"off" while one is being brought up. The dialog must show
        # the state the gateway reports, not a state this test wishes for.
        views = status["servers"]
        for name, view in views.items():
            said = f"{name} {view.get('state') or 'unknown'}"
            check(said in text and ("Server: " in text or "Servers:" in text) and "Model server" not in text, f"dialog shows server {name} in the state the gateway reports",
                  f"expected '{said}' in: " + text.replace("\n", " | "))
            # the gateway's own words on a server (an ssh client's stderr, once) stay behind the disclosure
            detail = " ".join(str(view.get("detail") or "").split())
            if detail:
                check(detail[:60] not in text, f"server {name}: the gateway's detail is not dumped into the line")
                why = dlg.locator("details.pw-why").first
                why.locator("summary").click()
                check(detail[:60] in why.inner_text(), f"server {name}: …and is behind the disclosure")
                why.locator("summary").click()
        check("null" not in text and "undefined" not in text, "no stray null/undefined in the dialog", text)
        check(dlg.locator("input[type=text]").count() == 0, "no box name to type any more")
        check("Press and hold the button for 1 s" in text, "the dialog says how to confirm: a 1 s hold")
        hold = dlg.locator("button.pw-hold")
        page.screenshot(path=f"{out}/dialog-box-b-poweroff.png")
        if held["box-b"]:
            check("Stop in" in text and "⋮ menu" in text and '"Stop server" above' not in text,
                  "box-b is held: the dialog says where the Stop is (the ⋮ menu on the panel)", text)
            check(hold.is_disabled(), "box-b is held: the hold button is disabled until the server-drop box is ticked")
            dlg.locator("input[type=checkbox]").check()
            check(hold.is_enabled(), "enabled once ticked")
        else:
            check(dlg.locator("input[type=checkbox]").count() == 0 and hold.is_enabled(),
                  "box-b is not held: no tick asked, the hold button is ready")
        hold.click()
        page.wait_for_timeout(800)
        check(dlg.locator(".pw-out").is_hidden() and fill() == 0, "a plain click runs nothing")
        hold_for(hold, 400)
        page.wait_for_timeout(300)
        check(dlg.locator(".pw-out").is_hidden(), "letting go after 0.4 s runs nothing")
        check(fill() == 0 and "too early" in hold.inner_text(), "... and empties the bar and says so",
              f"fill={fill()} label={hold.inner_text()}")
        # A script that skips the hold and just CLAIMS it held for 1 s: the service itself refuses
        # a confirmation younger than the hold (same page, same origin, same login as the button).
        r = page.evaluate("""async () => {
            const post = (p, b) => fetch('/power/api/' + p, { method: 'POST', credentials: 'same-origin',
                headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) })
              .then(async (r) => [r.status, await r.json()]);
            const [edge, c] = await post('confirm', { box: 'box-b', action: 'poweroff' });
            const [s2, e] = await post('execute', { token: c.token, held_ms: 1000, ack_cluster: true });
            return [edge, s2, e.error ? e.error.type : null];
        }""")
        check(r == [200, 400, "too_soon"], "a script claiming held_ms=1000 at once is refused: too_soon", str(r))
        mid: dict = {}

        def at_half():
            mid["fill"] = fill()
            mid["label"] = hold.inner_text()
            page.screenshot(path=f"{out}/dialog-box-b-holding.png")
        hold_for(hold, 1500, mid=at_half)
        check(0.3 < (mid.get("fill") or 0) < 0.75 and "Keep holding" in mid.get("label", ""),
              "halfway through the hold the bar is about half full and counts down", str(mid))
        dlg.locator(".pw-out").wait_for(state="visible", timeout=30000)
        res = dlg.locator(".pw-out").inner_text()
        check(res.startswith("DRY RUN — sent") and "/usr/bin/systemctl poweroff" in res,
              "dry-run poweroff went hold → service → ssh → forced command", res)
        page.screenshot(path=f"{out}/dialog-box-b-dryrun-result.png")
        dlg.locator("button", has_text="Close").click()

        # ── box-c: its own consequences, no power-on ────────────────────────────────────────
        if "box-c" in machines:
            page.click('.pw-ctl[data-box="box-c"] .pw-btn')
            dlg.locator("button.pw-hold").wait_for(timeout=10000)
            text = dlg.inner_text()
            check("smart plug" in text and "every service on the host go down" in text,
                  "box-c dialog: services go down, power-on is its smart plug — the inventory's own words")
            page.screenshot(path=f"{out}/dialog-box-c-poweroff.png")
            if held["box-c"]:
                check(dlg.locator("button.pw-hold").is_disabled(), "box-c is held: the tick is asked first")
                dlg.locator("input[type=checkbox]").check()
            else:
                check(dlg.locator("input[type=checkbox]").count() == 0, "box-c is not held: no tick asked")
            hold_for(dlg.locator("button.pw-hold"), 1500)
            dlg.locator(".pw-out").wait_for(state="visible", timeout=30000)
            res = dlg.locator(".pw-out").inner_text()
            check(res.startswith("DRY RUN — sent"), "box-c dry run sent", res)
            dlg.locator("button", has_text="Close").click()
        else:
            print("SKIP the box-c dialog: no box-c card on the page to open it from.", flush=True)

        # ── box-a (off): power on via Wake-on-LAN; in the test net the cable route is absent ─────
        # (held with the KEYBOARD this time: Space down for 1.5 s on the focused hold button)
        page.click('.pw-ctl[data-box="box-a"] .pw-btn')
        dlg.locator("button.pw-hold").wait_for(timeout=10000)
        text = dlg.inner_text()
        check("Power on box-a?" in text and "Wake-on-LAN" in text, "an off GB10 box offers power-on (WoL)")
        dlg.locator("button.pw-hold").focus()
        page.keyboard.down(" ")
        page.wait_for_timeout(1500)
        page.keyboard.up(" ")
        dlg.locator(".pw-out").wait_for(state="visible", timeout=30000)
        res = dlg.locator(".pw-out").inner_text()
        check(res.startswith("failed") and "eth-box-a" in res,
              "no cable route here -> honest failure, nothing sent", res)
        page.screenshot(path=f"{out}/dialog-box-a-poweron-no-route.png")
        dlg.locator("button", has_text="Close").click()

        # ── the GPU clock pill: on the GB10 boxes only, and a DRY-RUN round trip on box-b ────────
        clks = page.eval_on_selector_all("#lb-backends .pw-ctl",
                                         "els => els.map(e => [e.dataset.box, !!e.querySelector('.pw-clk')])")
        check(sorted(clks) == sorted([[m, m != "box-c"] for m in machines]),
              "a clock pill on each GB10 box card the panel draws, none on box-c", str(clks))
        disabled = page.eval_on_selector_all("#lb-backends .pw-clk",
                                             "els => els.map(e => [e.closest('.pw-ctl').dataset.box, e.disabled])")
        check(sorted(disabled) == [["box-a", True], ["box-b", False]],
              "the pill is disabled on a box that is off", str(disabled))
        label = page.inner_text('.pw-ctl[data-box="box-b"] .pw-clk')
        check(label == "GPU clk", "with nothing applied the pill does not claim a state", label)

        page.click('.pw-ctl[data-box="box-b"] .pw-clk')
        dlg.locator(".pw-opt button").first.wait_for(timeout=10000)
        text = dlg.inner_text()
        check("GPU clock — box-b" in text, "the clock dialog names the box", text[:120])
        check("DRY RUN" in text, "the clock dialog says DRY RUN")
        check("has set no clock on box-b" in text, "it states that nothing was applied yet", text[:400])
        check("no lock state" in text, "it does not pretend to read the cap back from the driver")
        check("2200 MHz" in text and "2300 MHz" in text and "3003" in text,
              "it names every cap and the GPU's own maximum", text[:600])
        check("the server keeps serving" in text, "it says the server keeps serving")
        check(dlg.locator("input[type=text]").count() == 0, "no box name to type for a clock change")
        titles = dlg.locator(".pw-opt button").all_inner_texts()
        check(titles == ["Limit the GPU to 2200 MHz", "Limit the GPU to 2300 MHz",
                         "Release the clock limit"],
              "every action offered, named by the service", str(titles))
        check("null" not in text and "undefined" not in text, "no stray null/undefined", text)
        page.screenshot(path=f"{out}/dialog-box-b-clock.png")
        dlg.locator(".pw-opt button").first.click()
        dlg.locator(".pw-out").wait_for(state="visible", timeout=30000)
        res = dlg.locator(".pw-out").inner_text()
        check(res.startswith("DRY RUN — sent") and "/usr/bin/nvidia-smi -lgc 300,2200" in res,
              "dry-run cap went button → service → ssh → the key's own forced command", res)
        page.screenshot(path=f"{out}/dialog-box-b-clock-dryrun-result.png")
        dlg.locator("button", has_text="Close").click()
        page.wait_for_timeout(6000)
        check(page.inner_text('.pw-ctl[data-box="box-b"] .pw-clk') == "GPU clk",
              "a DRY RUN leaves the pill claiming nothing was applied")
        page.screenshot(path=f"{out}/panel-desktop-clock.png", full_page=True)

        # ── a phone ───────────────────────────────────────────────────────────────────────────
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(3500)
        page.locator("#lb-backends").screenshot(path=f"{out}/panel-phone-cards.png")
        sizes = page.eval_on_selector_all("#lb-backends .pw-btn", "els => els.map(e => { const r = e.getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height)]; })")
        check(sizes and all(w >= 44 and h >= 44 for w, h in sizes), "on a phone every ⏻ is a 44 px touch target", str(sizes))
        overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
        check(overflow <= 0, "no horizontal scroll at 390 px", str(overflow))
        page.click('.pw-ctl[data-box="box-b"] .pw-btn')
        dlg.locator("button.pw-hold").wait_for(timeout=10000)
        page.screenshot(path=f"{out}/dialog-phone.png")
        overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
        check(overflow <= 0, "the power dialog with its hold button does not overflow 390 px", str(overflow))
        dlg.locator("button", has_text="Cancel").click()
        page.click('.pw-ctl[data-box="box-b"] .pw-clk')
        dlg.locator(".pw-opt button").first.wait_for(timeout=10000)
        page.screenshot(path=f"{out}/dialog-phone-clock.png")
        dh = page.evaluate("() => document.querySelector('dialog.pw-dialog').getBoundingClientRect().height")
        check(dh <= 844, "the clock dialog fits a phone screen (nothing clipped off the bottom)", str(dh))
        overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
        check(overflow <= 0, "the clock dialog does not overflow 390 px", str(overflow))
        dlg.locator("button", has_text="Close").click()
        check(not errors, "no page errors", "; ".join(errors))
        b.close()

    failed = [w for ok, w in results if not ok]
    json.dump({"passed": len(results) - len(failed), "failed": failed}, open(f"{out}/report.json", "w"), indent=1)
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
