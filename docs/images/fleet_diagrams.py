"""THE FLEET DIAGRAMS — the SVGs of the README's "Servers, load balancers and networks" and "Recipes" sections, drawn by code.

WHY CODE AND NOT HAND-EDITED SVG: the diagrams share one style (architecture.svg's: the gateway's palette from
lb/vllm_lb/static/gateway.css, mono/sans classes, inference / control / telemetry edges, a legend) and are redrawn when
routing, controls or the network change. Hand-edited files drift from each other and from architecture.svg; one
generator places every box once, takes the <defs>/<style> block from architecture.svg itself at render time (one
source for the style), and deploy/tests/test_fleet_diagrams.py fails when a committed SVG is not byte for byte what
this file renders. So a diagram is changed HERE, then rendered:

    python3 docs/images/fleet_diagrams.py            write docs/images/fleet-*.svg
    python3 docs/images/fleet_diagrams.py --check    exit 1 naming each SVG that differs from its render

Layout is by hand, in pixels: each function is one diagram, top to bottom as it reads. Text is never measured, so a
changed label is checked by eye at 100% (headless chromium) for overlaps. Every address is a documentation range (RFC
5737) and every name a placeholder. What a diagram says of the gateway is lb/vllm_lb's (load_balancers.resolve,
router.choose, fleet.CONTROLS, provision.py) and is re-checked there when either changes. Standard library only.
"""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
#: The style every diagram shares: architecture.svg's own palette comment and <defs> block.
STYLE_SOURCE = HERE / "architecture.svg"
#: A refusal's title colour: the mark's silver (gateway.css), apart from the cyan of what answers.
SILVER = "#B1B8C0"


def defs() -> str:
    """architecture.svg's palette comment and <defs> block, verbatim — or ValueError naming what is missing."""
    text = STYLE_SOURCE.read_text()
    start, end = text.find("  <!-- The gateway"), text.find("  </defs>")
    if start < 0 or end < 0:
        raise ValueError(f"{STYLE_SOURCE.name} has no palette comment or </defs>: the diagrams take their style from it")
    return text[start:end + len("  </defs>\n")]


#: The marker each edge class ends in (architecture.svg's: grey, cyan, green).
MARK = {"edge": "a", "dash": "a", "hot": "ah", "ctl": "ag"}


class Svg:
    """One diagram: its size, its aria-label (the README's alt text says the same) and its elements, in order."""

    def __init__(self, w, h, label):
        self.w, self.h, self.aria, self.out = w, h, label, []

    def add(self, s):
        self.out.append("  " + s)

    def comment(self, c):
        self.out.append("")
        self.add(f"<!-- {c} -->")

    def text(self, x, y, t, cls, anchor=None, fill=None):
        a = f' text-anchor="{anchor}"' if anchor else ""
        f = f' fill="{fill}"' if fill else ""
        self.add(f'<text x="{x}" y="{y}" class="{cls}"{a}{f}>{t if t.startswith("<tspan") else escape(t)}</text>')

    def cap(self, x, y, t, anchor=None):
        self.text(x, y, t, "cap", anchor)

    def card(self, x, y, w, h, title=None, port=None, sub=None, notes=(), cls="card", tcls="title", stroke=None):
        st = f' stroke="{stroke}"' if stroke else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" class="{cls}"{st}/>')
        ty = y + 30
        if title:
            self.text(x + 18, ty, title, tcls)
        if port:
            self.text(x + w - 18, ty, port, "port", "end")
        ny = ty + 26
        if sub:
            self.text(x + 18, ny, sub, "sub")
            ny += 22
        for n in notes:
            self.text(x + 18, ny, n, "note")
            ny += 19

    def row(self, x, y, w, verb, rest):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="34" rx="3" class="route"/>')
        v = f'<tspan class="verb">{escape(verb)}</tspan> ' if verb else ""
        self.add(f'<text x="{x + 12}" y="{y + 22}" class="rtext">{v}{escape(rest)}</text>')

    def item(self, x, y, w, name, desc, split=250):
        """A file or key row: its name in the route style, what it is in the note style beside it."""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="34" rx="3" class="route"/>')
        self.add(f'<text x="{x + 12}" y="{y + 22}" class="rtext">{escape(name)}</text>')
        self.add(f'<text x="{x + split}" y="{y + 22}" class="note">{escape(desc)}</text>')

    def path(self, d, cls, arrow=True, start=False):
        m = MARK[cls]
        e = f' marker-end="url(#{m})"' if arrow else ""
        s = f' marker-start="url(#{m})"' if start else ""
        self.add(f'<path d="{d}" class="{cls}"{e}{s}/>')

    def label(self, x, y, t, fill=None, anchor=None):
        self.text(x, y, t, "elabel", anchor, fill)

    def frame(self, x, y, w, h):
        """The gateway host's frame: architecture.svg's fill and green corner brackets."""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#10161e"/>')
        r, b = x + w, y + h
        self.add(f'<path d="M{x} {y+26}V{y}H{x+26}M{r-26} {y}H{r}V{y+26}M{r} {b-26}V{b}H{r-26}M{x+26} {b}H{x}V{b-26}" '
                 f'fill="none" stroke="#7BEE98" stroke-width="2.5"/>')

    def group(self, x, y, w, h):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" class="group"/>')

    def legend(self, x, y, items):
        self.add(f'<g transform="translate({x} {y})">')
        for i, (cls, t) in enumerate(items):
            yy = 8 + 30 * i
            self.add(f'  <path d="M0 {yy}H40" class="{cls}"/><text x="52" y="{yy + 5}" class="note">{escape(t)}</text>')
        self.add("</g>")

    def render(self) -> str:
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{escape(self.aria)}">\n')
        body = "\n".join(self.out)
        bg = f'\n  <rect width="{self.w}" height="{self.h}" rx="16" fill="#0d1117"/>\n'
        return head + defs() + bg + body + "\n</svg>\n"


# ---------------------------------------------------------------- 1 request path
def request_path():
    s = Svg(1500, 560, "catflops_fleet request path: a client reaches the gateway on one port, directly or through your "
                       "optional edge; the request's path picks the task, the task's load balancers pick a server, the "
                       "server is a URL on a box")
    s.comment("CLIENTS")
    s.cap(40, 110, "CLIENTS")
    s.card(40, 135, 240, 80, "API client", sub=None, notes=("SDKs · Claude Code · curl",), tcls="ctitle")
    s.card(40, 330, 240, 80, "your browser", notes=("the panel",), tcls="ctitle")

    s.comment("EDGE (optional)")
    s.card(330, 290, 240, 170, "your edge", cls="opt",
           sub="TLS + sign-in", notes=("nginx · auth gate :8017", "optional", "example edge: the panel,", "not /v1/"))

    s.comment("THE GATEWAY HOST")
    s.cap(820, 70, "GATEWAY HOST · 127.0.0.1", "middle")
    s.frame(630, 90, 380, 430)
    s.card(655, 115, 330, 330, "gateway", ":8010", sub="one port · path → task")
    s.row(670, 190, 300, "POST", "/v1/messages")
    s.row(670, 230, 300, "POST", "/v1/chat/completions")
    s.row(670, 270, 300, "POST", "/v1/audio/transcriptions")
    s.row(670, 340, 300, "GET ", "/  the panel")
    s.text(670, 410, "model rewritten to what", "note")
    s.text(670, 429, "the chosen backend serves", "note")

    s.comment("LOAD BALANCERS AND SERVERS")
    s.cap(1050, 110, "LOAD BALANCERS")
    s.card(1050, 135, 190, 130, "chat", notes=("task: chat", "names · default", "loose list"), tcls="ctitle")
    s.card(1050, 290, 190, 110, "transcription", notes=("task: transcription",), tcls="ctitle")
    s.cap(1280, 110, "SERVERS")
    s.card(1280, 135, 180, 130, "server", notes=("a URL on a box:", "api_address:port"), tcls="ctitle")
    s.card(1280, 290, 180, 110, "server", notes=("a URL on a box",), tcls="ctitle")

    s.comment("edges")
    s.path("M280 175H655", "hot")
    s.label(300, 165, "loopback / docker network, or your edge")
    s.path("M280 370H330", "edge")
    s.path("M570 357H670", "edge")
    s.label(580, 347, "panel")
    s.path("M970 207H1050", "hot")
    s.path("M970 247H1010V230H1050", "hot")
    s.path("M970 287H1010V330H1050", "hot")
    s.path("M1240 200H1280", "hot")
    s.path("M1240 345H1280", "hot")

    s.legend(1050, 450, [("hot", "inference traffic"), ("edge", "browser, panel")])
    return "fleet-request-path.svg", s.render()


# ---------------------------------------------------------------- 2 who answers
def who_answers():
    s = Svg(1600, 1040, "Who answers a request, in the order the gateway checks: 1 a model served now by a live attached "
                       "server of the task goes to every server serving it on any load balancer (translated for a server "
                       "with translate: [anthropic_messages], 400 protocol_not_served when none answers the path); 2 a "
                       "live server running an unknown variant of it, or 3 an exact turn, is 400 model_not_served; 4 a "
                       "name a load balancer claims walks that load balancer's loose list; 5 a model the fleet knows but "
                       "nobody serves is 400 model_not_served naming what would make it answer, never sent loose; 6 an "
                       "unknown name or no model walks the task's default load balancer's loose list, or is 400 "
                       "model_required without one. The loose walk takes the first entry with a ready server; the "
                       "choice prefers the shallowest queue, and a connect failure before delivery penalises the "
                       "backend and tries the next")
    X1, W1, X2, W2, X3, W3 = 40, 520, 640, 460, 1180, 380
    MID = X1 + 250

    def step(y, n, title, note, h=64):
        s.card(X1, y, W1, h, f"{n} · {title}", notes=(note,), tcls="ctitle")
        return y + h / 2

    def refusal(y, h, title, notes):
        s.card(X2, y, W2, h, None, notes=(), stroke="#4d5866")
        s.text(X2 + 18, y + 30, title, "title", fill=SILVER)
        for i, n in enumerate(notes):
            s.text(X2 + 18, y + 54 + 19 * i, n, "note")

    s.comment("THE REQUEST")
    s.cap(X1, 40, "IN ORDER")
    s.card(X1, 55, W1, 64, "request", notes=("task from the path · model from the body",), tcls="ctitle")
    s.path(f"M{MID} 119V150", "edge")

    s.comment("1 served now")
    c = step(150, 1, "served now?", "by a live server of the task, attached to an LB")
    s.card(X2, 150, W2, 170, "NAMED", notes=(
        "every server serving it, on any load balancer",
        "answers the path's protocol → may take it",
        "translate: [anthropic_messages] → /v1/messages",
        "sent as /v1/chat/completions, and back",
        "none answers → 400 protocol_not_served",
        "only one still launching it → wait for it"))
    s.path(f"M{X1 + W1} {c}H{X2}", "hot")
    s.label(X1 + W1 + 12, c - 10, "yes")

    s.comment("2 unknown variant")
    s.path(f"M{MID} 214V350", "edge")
    s.label(MID + 10, 280, "no")
    c = step(350, 2, "unknown variant?", "a live server runs one of the named model")
    refusal(350, 64, "400 model_not_served", ("name its served name, or start it here",))
    s.path(f"M{X1 + W1} {c}H{X2}", "dash")
    s.label(X1 + W1 + 12, c - 10, "yes")

    s.comment("3 exact")
    s.path(f"M{MID} 414V450", "edge")
    s.label(MID + 10, 438, "no")
    c = step(450, 3, "exact turn?", "served as named or not at all")
    refusal(450, 64, "400 model_not_served", ("live: the models served now",))
    s.path(f"M{X1 + W1} {c}H{X2}", "dash")
    s.label(X1 + W1 + 12, c - 10, "yes")

    s.comment("4 claimed")
    s.path(f"M{MID} 514V550", "edge")
    s.label(MID + 10, 538, "no")
    c = step(550, 4, "claimed?", "by a load balancer's names: exact, or prefix*")
    s.path(f"M{X1 + W1} {c}H{X3}", "hot")
    s.label(X1 + W1 + 12, c - 10, "yes · LOOSE on the claiming LB")

    s.comment("5 known, unserved")
    s.path(f"M{MID} 614V650", "edge")
    s.label(MID + 10, 638, "no")
    c = step(650, 5, "known, served by nobody?", "a catalog model, a variant, a name a server runs", h=64)
    refusal(650, 130, "400 model_not_served", (
        "can run it → start it",
        "serves it, no load balancer → attach it",
        "no server can run it · no such variant",
        "never sent loose: a substitution"))
    s.path(f"M{X1 + W1} {c}H{X2}", "dash")
    s.label(X1 + W1 + 12, c - 10, "yes")

    s.comment("6 anything else")
    s.path(f"M{MID} 714V820", "edge")
    s.label(MID + 10, 770, "no")
    c = step(820, 6, "anything else", "an unknown name, or no model")
    s.card(X2, 820, W2, 64, "task's default LB?", tcls="ctitle")
    s.path(f"M{X1 + W1} {c}H{X2}", "edge")
    refusal(910, 64, "400 model_required", ("no default LB: name a live model",))
    s.path(f"M{X2 + 230} 884V910", "dash")
    s.label(X2 + 240, 902, "no")
    s.path(f"M{X2 + W2} {c}H{X3}", "hot")
    s.label(X2 + W2 + 12, c - 10, "yes")

    s.comment("LOOSE and CHOOSE")
    s.card(X3, 520, W3, 400, "LOOSE on an LB", notes=(
        "walk its loose list, in order",
        "a server is skipped, and said, unless",
        "it answers the protocol: natively or",
        "by its translate opt-in",
        "the first entry with a READY server",
        "takes it, with every server of the",
        "LB declaring the same model",
        "",
        "loose: refuse → 400 model_required",
        "none ready → wait for the listed",
        "servers, then 503 with the reason",
        "",
        "a server outside the list is",
        "never used"))
    s.card(X3, 150, W3, 260, "choose", notes=(
        "shallowest queue first",
        "penalised servers only when",
        "nothing else is left",
        "",
        "connect fails before delivery →",
        "penalise (LB_PENALTY_S), next",
        "3 × 5xx in a row → penalise",
        "after the headers: streamed;",
        "a failure ends the stream"))
    s.path(f"M{X2 + W2} 200H{X3}", "hot")
    s.path(f"M{X3 + 190} 520V410", "hot")
    s.legend(X3, 975, [("hot", "may answer"), ("dash", "refused")])
    s.legend(X1, 990, [("edge", "no: the next check")])
    return "fleet-who-answers.svg", s.render()


# ---------------------------------------------------------------- 3 controls
def controls():
    s = Svg(1500, 700, "What starts each server: on the gateway host the gateway writes a node's intent into lb/state and "
                       "the host's node applier runs a declared local node; control ssh starts a two-box tensor-parallel "
                       "pair with lb/cluster/tp-rank over ssh, the head answering on the group's api_port; a one-box "
                       "recipe server is control local, applied by the gateway with the same applier pass over the box's "
                       "ssh, on its port in node_ports; control broker is a classic server broker_parrot starts on "
                       "demand, which the gateway only routes while it holds a lease")
    s.comment("THE GATEWAY HOST")
    s.cap(40, 70, "GATEWAY HOST")
    s.frame(40, 90, 560, 560)
    s.card(330, 120, 240, 90, "gateway", ":8010", sub="drives ssh, local")
    s.card(330, 270, 240, 90, "lb/state/", sub="switches · intents")
    s.card(70, 270, 200, 90, "node applier", sub="systemd --user")
    s.card(70, 430, 200, 110, "declared local", sub="up.sh node", notes=("model + launch:", "the fleet's"))
    s.path("M450 210V270", "ctl")
    s.label(460, 245, "intent.json", "#7BEE98")
    s.path("M270 315H330", "dash")
    s.label(180, 400, "applies", "#7BEE98")
    s.label(277, 305, "report")
    s.path("M170 360V430", "ctl")

    s.comment("THE PAIR")
    s.cap(700, 70, "CONTROL: SSH · lb/cluster/tp-rank ON EACH BOX, OVER SSH")
    s.group(700, 90, 760, 170)
    s.card(720, 130, 330, 100, "box-a", ":api_port", sub="rank 0 · head · the API")
    s.card(1110, 130, 330, 100, "box-b", sub="rank 1")
    s.path("M1050 180H1110", "hot", start=True)
    s.label(1080, 168, "NCCL", anchor="middle")

    s.comment("ONE BOX RECIPE")
    s.cap(700, 320, "CONTROL: LOCAL · ONE-BOX RECIPE · THE APPLIER'S PASS OVER SSH")
    s.group(700, 340, 760, 130)
    s.card(720, 365, 720, 80, "recipe node", ":port", sub="inside the box's node_ports · recipe + target")

    s.comment("BROKER")
    s.cap(700, 530, "CONTROL: BROKER · ONE PER BOX · ROUTED ONLY WHILE LEASED")
    s.group(700, 550, 760, 120)
    s.card(720, 572, 330, 80, "classic server", sub="the broker's model")
    s.card(1110, 572, 330, 80, "broker_parrot", cls="opt", sub="LB_BROKER_ENABLED=1")
    s.path("M1110 612H1050", "ctl")
    s.label(1080, 600, "starts", "#7BEE98", "middle")

    s.comment("edges from the gateway")
    s.path("M570 150H720", "ctl")
    s.path("M570 175H640V405H720", "ctl")
    s.path("M570 195H620V612H720", "dash")
    s.legend(330, 580, [("ctl", "control: ssh, intent"), ("hot", "rank to rank"), ("dash", "report, lease")])
    return "fleet-controls.svg", s.render()


# ---------------------------------------------------------------- 5 networks
def networks():
    s = Svg(1500, 800, "Networks and ports, example addresses: the gateway host runs the gateway on 127.0.0.1:8010 with "
                       "SearXNG on :8811, the auth gate on :8017, power on :8016 and the download dir; it dials each box's "
                       "api_address over the LAN for inference (the head rank on the group's api_port 8100, recipe nodes "
                       "on node_ports 8200-8209, classic lanes on 8000) and reaches each box over ssh for tp-rank, the "
                       "applier pass, staging and image sends; power wakes and shuts each box; each box's telemetry "
                       "sender broadcasts UDP to LB_HW_PORT; the two boxes are joined by a RoCE link on the group's "
                       "iface between their interconnect addresses, and box-b mounts box-a's models and images store")
    s.comment("EDGE")
    s.card(40, 120, 200, 110, "your edge", cls="opt", sub="nginx · optional")
    s.comment("THE GATEWAY HOST")
    s.cap(320, 70, "GATEWAY-HOST · 192.0.2.1")
    s.frame(320, 90, 500, 690)
    s.card(340, 120, 200, 110, "auth gate", ":8017", sub="127.0.0.1", notes=("sign-in",))
    s.card(340, 290, 200, 100, "download", sub="MODELS_DIR")
    s.card(340, 650, 200, 90, "power", ":8016", sub="127.0.0.1")
    s.card(560, 110, 240, 630, "gateway", ":8010", sub="127.0.0.1", notes=(
        "SearXNG :8811", "", "http → api_address", "ssh → each box", "UDP ← LB_HW_PORT"))
    s.path("M240 150H340", "dash")
    s.label(246, 140, "auth_request")
    s.path("M150 230V260H560", "edge")
    s.label(160, 252, "panel")
    s.legend(340, 450, [("hot", "inference, RoCE"), ("ctl", "ssh, power"), ("dash", "telemetry, mount")])

    s.comment("BOX-A")
    s.cap(900, 70, "BOX-A · 192.0.2.10")
    s.group(900, 90, 560, 280)
    s.card(920, 110, 320, 150, "ports", tcls="ctitle", notes=(":8100 head rank · api_port", ":8200-8209 node_ports", ":8000 classic lane"))
    s.card(920, 280, 320, 70, "telemetry sender", tcls="ctitle")
    s.card(1260, 110, 180, 240, "storage", tcls="ctitle", notes=("models", "images"))

    s.comment("BOX-B")
    s.cap(900, 450, "BOX-B · 192.0.2.11")
    s.group(900, 470, 560, 280)
    s.card(920, 490, 320, 150, "ports", tcls="ctitle", notes=("rank 1: no API", ":8000 classic lane"))
    s.card(920, 660, 320, 70, "telemetry sender", tcls="ctitle")
    s.card(1260, 490, 180, 240, "storage", tcls="ctitle", notes=("box-a's store,", "mounted:", "one copy"))

    s.comment("links")
    for y in (0, 380):
        s.path(f"M800 {150 + y}H920", "hot")
        s.label(812, 140 + y, "http")
        s.path(f"M800 {200 + y}H920", "ctl")
        s.label(812, 190 + y, "ssh", "#7BEE98")
        s.path(f"M920 {315 + y}H800", "dash")
        s.label(812, 305 + y, "UDP")
    s.path("M440 740V762H860V620H920", "ctl")
    s.path("M860 620V240H920", "ctl")
    s.label(868, 610, "WoL", "#7BEE98")
    s.label(868, 230, "WoL", "#7BEE98")
    s.path("M1080 370V470", "hot", start=True)
    s.label(1090, 405, "RoCE · group iface")
    s.label(1090, 423, "198.51.100.1 ↔ .2")
    s.path("M1400 490V350", "dash")
    s.label(1392, 425, "mount", anchor="end")
    return "fleet-networks.svg", s.render()


# ---------------------------------------------------------------- 6 recipe anatomy
def recipe_anatomy():
    s = Svg(1600, 900, "Anatomy of a recipe directory, lb/vllm_lb/library/recipes/<model-id>/: written by hand, "
                       "recipe.yml (the one file the gateway launches from) and CHANGELOG.md; always generated, never "
                       "edited, README.md, NOTICE (every checkpoint it fetches and its licence), LICENSE, .gitignore and "
                       "tests/check.sh; generated when the recipe names an engine build, a Dockerfile layered on that "
                       "build's image; generated when a one-box target has tested settings, compose/, targets/<t>.env, "
                       ".env.example and tests/smoke.sh for a standalone run. python -m vllm_lb.recipe_dirs new scaffolds "
                       "one, render rewrites the generated files from recipe.yml and the library, and check runs the "
                       "library check and refuses a missing, extra, stale or non-executable file, a symlink or a "
                       "CHANGELOG without an entry")
    X, W = 40, 820
    s.cap(X, 50, "LB/VLLM_LB/LIBRARY/RECIPES/<MODEL-ID>/")
    s.card(X, 65, W, 805)

    def section(y, title, rows, hot=False):
        s.text(X + 20, y, title, "cap", fill="#7BEE98" if hot else None)
        for i, (name, desc) in enumerate(rows):
            s.item(X + 20, y + 14 + 40 * i, W - 40, name, desc)
        return y + 14 + 40 * len(rows) + 34

    y = section(105, "WRITTEN BY HAND", [
        ("recipe.yml", "the launch and its targets: the one file the gateway reads"),
        ("CHANGELOG.md", "# Changelog and at least one ## entry")], hot=True)
    y = section(y, "GENERATED · NEVER EDITED", [
        ("README.md", "what it serves, targets, run, build, sources, checks"),
        ("NOTICE", "every checkpoint it fetches and its licence (models.json)"),
        ("LICENSE", "the recipe files' own licence (the template's)"),
        (".gitignore", "the box's own .env"),
        ("tests/check.sh", "recipe_dirs check, run from the gateway's image")])
    y = section(y, "+ WHEN IT NAMES AN ENGINE BUILD", [
        ("Dockerfile", "a COPY/LABEL layer FROM the build's image: no weights")])
    section(y, "+ WHEN A ONE-BOX TARGET HAS TESTED SETTINGS", [
        ("compose/", "the node's compose files, copied from deploy/standalone"),
        ("targets/<t>.env", "COMPOSE_FILE, the image, the target's node lines"),
        (".env.example", "every per-box value: model drive, card, port, limits"),
        ("tests/smoke.sh", "a running standalone answers /v1/models")])

    C = 960
    s.cap(C, 50, "python -m vllm_lb.recipe_dirs")
    s.card(C, 65, 600, 150, "new <model-id>", notes=(
        "a library model only; refused if the dir exists",
        "recipe.yml with every key, launch: {} (check refuses",
        "it until written), CHANGELOG's first entry, render"))
    s.card(C, 255, 600, 130, "render <model-id> | --all", notes=(
        "rewrites every generated file from recipe.yml",
        "and the library; removes a stale one"))
    s.card(C, 425, 600, 225, "check [<root>]", notes=(
        "1 the library check of every recipe (below)",
        "2 each directory against the standard:",
        "  missing file → missing, render writes it",
        "  extra file → not a file of the standard set",
        "  generated file edited → differs from its render",
        "  script → not executable · a symlink → refused",
        "  CHANGELOG → # Changelog + one ## entry"))
    s.card(C, 690, 600, 180, "the library it renders from", notes=(
        "library/models.json · measurements.json",
        "library/images/<engine>.yml · hardware/types",
        "deploy/standalone (compose) · recipe_template",
        "",
        "LB_RECIPES_ROOT: the shipped root, or a recipes",
        "repository mounted in, held to the same check"))
    s.path(f"M{C} 95H{X + W}", "ctl")
    s.label(872, 87, "scaffolds", "#7BEE98")
    s.path(f"M{X + W} 136H900V300H{C}", "edge")
    s.label(908, 290, "reads")
    s.path(f"M{C} 350H920V420H{X + W}", "ctl")
    s.label(872, 440, "writes", "#7BEE98")
    s.path(f"M{C} 540H{X + W}", "dash")
    s.label(872, 530, "compares")
    s.path(f"M{C + 300} 690V650", "edge")
    s.legend(X + 20, 785, [("ctl", "writes files"), ("edge", "reads"), ("dash", "compares with the render")])
    return "fleet-recipe-anatomy.svg", s.render()


# ---------------------------------------------------------------- 7 recipe blocks
def recipe_blocks():
    s = Svg(1600, 800, "The blocks of recipe.yml and the libraries each is checked against: model is a library/models.json "
                       "row (its sources pinned to repo and revision, licences, size, quant, format, architectures, "
                       "limits) and names the directory; node_engine and launch.cluster / launch.node name an engine "
                       "build of the image matrix (library/images/<engine>.yml: protocols, formats, architectures, quant "
                       "formats, links; an image per build, accelerator and platform) and meet the engine's own rules "
                       "(library/engines); launch.fleet: true says the fleet file runs it; overrides are keyed by "
                       "accelerator (hardware/accelerators); each targets.<n>x-<type> names a card type "
                       "(hardware/types: memory for the fit, links, accelerator, platform), boxes and cards per box for "
                       "the topology (one card, TP within a host, TP across hosts), the links, the variant (a sourced "
                       "variant of the model), settings for every knob of a Start each with its source, and estimated, "
                       "which is false only when library/measurements.json covers the shape")
    RX, RW = 560, 480
    s.cap(RX, 70, "RECIPE.YML · EVERY KEY STATED, NULL WHERE NONE")
    s.card(RX, 90, RW, 680)
    rows = [("model", "= its directory's name"), ("name", "server-name stem"), ("node_engine", "a one-box engine, or null"),
            ("node_draft_checkpoint", "true / false"), ("launch", "cluster | node | fleet"),
            ("overrides", "per accelerator"), None,
            ("type", "a hardware type"), ("boxes · cards_per_box", "1 or 2 boxes"), ("link", "null for one box"),
            ("variant", "null = base weights"), ("settings", "every knob of a Start"),
            ("source", "per knob: where from"), ("estimated", "false = measured")]
    for i, r in enumerate(rows):
        y = 110 + 46 * i
        if r is None:
            s.text(RX + 20, y + 24, "TARGETS.<N>X-<TYPE>", "cap", fill="#7BEE98")
            continue
        s.item(RX + 20, y, RW - 40, r[0], r[1], split=230)
    mid = [127 + 46 * i for i in range(len(rows))]

    s.comment("left: the model axis")
    s.card(40, 90, 440, 210, "models.json", sub="the model axis", notes=(
        "sources: hub · repo · revision",
        "  weights · draft · variants",
        "licenses per role → NOTICE",
        "size_gib · quant · format",
        "architectures · limits (seats, window)"))
    s.card(40, 560, 440, 170, "measurements.json", sub="engine × accelerator × TP", notes=(
        "covers · footprints · overheads",
        "estimated: false needs a cover",
        "estimated: true refused if covered"))
    s.path(f"M{RX} {mid[0]}H480", "edge")
    s.path(f"M{RX} {mid[10]}H520V260H480", "edge")
    s.path(f"M{RX} {mid[13]}H520V650H480", "edge")
    s.path(f"M{RX} {mid[11]}H500V280H480", "edge")

    s.comment("right: engine, image matrix, hardware, topology")
    R = 1120
    s.card(R, 90, 440, 170, "image matrix", sub="library/images/<engine>.yml", notes=(
        "builds: protocols · formats · archs ·",
        "quant_formats · links",
        "images: build × accelerator × platform"))
    s.card(R, 280, 440, 110, "engines", sub="library/engines + its code", notes=("required args · refused knobs",))
    s.card(R, 410, 440, 110, "accelerator", sub="hardware/accelerators", notes=("keys overrides · picks the image",))
    s.card(R, 540, 440, 110, "card type", sub="hardware/types/<type>.yml", notes=("memory_gb → fit · links · platform",))
    s.card(R, 670, 440, 100, "topology", sub="executors.py", notes=("one card · TP in a host · TP across",))
    s.path(f"M{RX + RW} {mid[2]}H1080V170H{R}", "edge")
    s.path(f"M{RX + RW} {mid[4]}H1080V190H{R}", "edge")
    s.path(f"M1080 {mid[4]}H1100V335H{R}", "edge")
    s.path(f"M{RX + RW} {mid[5]}H1060V465H{R}", "edge")
    s.path(f"M{RX + RW} {mid[7]}H1080V595H{R}", "edge")
    s.path(f"M{RX + RW} {mid[8]}H1100V720H{R}", "edge")
    s.path(f"M{RX + RW} {mid[9]}H1100", "edge", arrow=False)
    s.legend(40, 760 - 20, [("edge", "named here, checked there (recipes.check_library)")])
    return "fleet-recipe-blocks.svg", s.render()


# ---------------------------------------------------------------- 8 recipe life
def recipe_life():
    s = Svg(1600, 640, "Life of a recipe run: in the Recipe runner a load balancer's tab offers the recipes of its task, "
                       "an unlit one greyed with why; placement takes the largest target that fits each box group (boxes, "
                       "cards, link), names the blockers, the memory it would hold and what must reach the boxes, looks "
                       "for a hand-staged checkpoint in the box's store, and refuses a box a broker lane holds with 409 "
                       "box_busy unless the place says share: true, written reserve: false; one POST /lb/servers writes "
                       "the servers to the fleet file; provisioning asks each box what it holds, downloads on the gateway "
                       "and stages onto the head, builds or loads the image on the head, stores it and sends it to the "
                       "other boxes; then the node launches, one box as control local over ssh on a port in node_ports, "
                       "two boxes as control ssh with tp-rank; it serves on its load balancer, its model named on any "
                       "load balancer and walked in the loose order")
    s.cap(40, 50, "1 · PICK")
    s.card(40, 70, 330, 220, "Recipe runner", sub="a tab per load balancer", notes=(
        "recipes of that LB's task",
        "unlit → grey, with why:",
        "no tested settings · pin",
        "incomplete · no source",
        "tick boxes: placements"))
    s.cap(430, 50, "2 · PLACE · PER BOX GROUP")
    s.card(430, 70, 520, 220, "placement", sub="nothing written yet", notes=(
        "target: the largest that fits boxes × cards × link",
        "memory_gib per box (estimate) · blockers",
        "staged checkpoint: looked for in the box's store",
        "  never asked → inventory · pinned → download",
        "broker lane on the box → 409 box_busy,",
        "  unless share: true → reserve: false"))
    s.cap(1010, 50, "3 · WRITE")
    s.card(1010, 70, 550, 220, "POST /lb/servers", tcls="ctitle", notes=(
        "{recipe, placements, load_balancer}",
        "one write for every place, or none:",
        "a refused place names its reason",
        "",
        "servers.<name>: recipe · target · boxes",
        "  control · port · load_balancer"))
    s.path("M370 180H430", "edge")
    s.path("M950 180H1010", "edge")

    s.cap(40, 360, "4 · PROVISION · RESUMABLE · RETRY")
    s.card(40, 380, 250, 200, "inventory", sub="ask each box", notes=("store markers", "docker image ids"))
    s.card(320, 380, 270, 200, "download", sub="when missing", notes=("fetched on the gateway", "MODELS_DIR", "staged onto the head", "head held: refused"))
    s.card(620, 380, 290, 200, "image", sub="per box, one id", notes=("build on the head, or", "load from its store", "store the archive", "send to other boxes"))
    s.cap(960, 360, "5 · LAUNCH")
    s.card(960, 380, 290, 200, "node", sub="when every step passed", notes=("1 box: control local,", "applier pass over ssh,", "port in node_ports", "2 boxes: control ssh,", "tp-rank on each"))
    s.cap(1300, 360, "6 · SERVE")
    s.card(1300, 380, 260, 200, "on its LB", sub="named: any LB", notes=("loose: the LB's order", "replicas: one model"))
    s.path("M1285 290V335H165V380", "edge")
    s.path("M290 480H320", "edge")
    s.path("M590 480H620", "edge")
    s.path("M910 480H960", "ctl")
    s.path("M1250 480H1300", "hot")
    return "fleet-recipe-life.svg", s.render()


DIAGRAMS = (request_path, who_answers, controls, networks, recipe_anatomy, recipe_blocks, recipe_life)


def render() -> dict[str, str]:
    """{file name: SVG text} of every diagram."""
    return dict(f() for f in DIAGRAMS)


def main(argv: list[str]) -> int:
    rendered = render()
    if argv == ["--check"]:
        stale = [n for n, t in rendered.items() if not (HERE / n).is_file() or (HERE / n).read_text() != t]
        for n in stale:
            print(f"docs/images/{n} differs from its render: python3 docs/images/fleet_diagrams.py", file=sys.stderr)
        return 1 if stale else 0
    if argv:
        print("usage: fleet_diagrams.py [--check]", file=sys.stderr)
        return 2
    for n, t in rendered.items():
        (HERE / n).write_text(t)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
