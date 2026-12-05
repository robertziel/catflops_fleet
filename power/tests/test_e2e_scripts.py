"""The end-to-end scripts (tests/e2e/*.sh) run on whatever host a contributor has: which private ranges are free
there is that host's to say, so each script takes its isolated networks' /24s from a REQUIRED setting and holds no
address of its own. A range written into a script once collided with a network the host already ran.
"""
import pathlib
import re

import pytest

E2E = pathlib.Path(__file__).parent / "e2e"
SCRIPTS = {"run_e2e.sh": ("FP_E2E_NET_PREFIX",), "fakebox_proof.sh": ("FP_E2E_NET_PREFIX", "FP_E2E_OTHER_NET_PREFIX")}


def _code(name: str) -> str:
    """The script without its comment lines (a comment may give an example range)."""
    return "\n".join(line for line in (E2E / name).read_text().splitlines() if not line.lstrip().startswith("#"))


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_script_holds_no_address_of_its_own(name):
    code = re.sub(r'\$\{\w+:\?[^}]*\}', "", _code(name))        # a refusal's words may give an example too
    assert re.findall(r"\b(?:10|172|192)\.\d{1,3}\.\d{1,3}\b", code) == []      # a private range, whole or as a prefix


@pytest.mark.parametrize("name,setting", sorted((n, s) for n, ss in SCRIPTS.items() for s in ss))
def test_script_requires_its_network_setting(name, setting):
    assert "${" + setting + ":?" in _code(name)


def test_browser_check_tells_the_host_door_from_the_gate_door():
    """power answers a Host it does not serve 421 before it reads anything (POWER_ALLOWED_HOSTS), and a served Host
    without the gate secret 403: the end-to-end check asks for each, not for one status under the other's name."""
    text = (E2E / "browser.py").read_text()
    assert "st == 421" in text and 'headers={"Host": "front"}' in text
    assert 'b"/power/button.js" not in body' not in text      # a script may NAME the path: that is not an injection


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_script_removes_its_networks_and_containers_on_every_exit(name):
    """Every network the script makes (or finds on its own range) is listed in `NETS` by `test_net` and removed by
    the EXIT trap with the containers — pass, fail or interrupt. A network on another range is refused and left."""
    code = _code(name)
    trap = re.search(r"^trap (\w+) EXIT$", code, re.M)
    assert trap, "no EXIT trap: a failed run leaves its network holding a /24 on the host"
    body = re.search(rf"^{trap.group(1)}\(\) \{{(.*?)\}}$", code, re.M | re.S).group(1)
    assert "docker network rm $NETS" in body and ("docker rm -f" in body or "containers" in body)
    assert code.count("docker network create") == 1 and 'NETS="$NETS $1"' in code, "networks are made by test_net only"
    assert code.index(f"trap {trap.group(1)} EXIT") < code.index('test_net "'), "the trap is set before a network is made"
    made = code.index("docker network create")
    assert code.index("exit 2", made) < code.index('NETS="$NETS $1"'), "a refused network is never listed for removal"


def test_the_browser_run_owns_its_gateway_status():
    """The end-to-end run serves its OWN statuses (tests/e2e/status/): against a live gateway its assertions were
    true one day and false the next. It names no gateway to read, and it reads every server (`servers`), never the
    one-server view."""
    script, browser = _code("run_e2e.sh"), (E2E / "browser.py").read_text()
    assert "FP_E2E_LB_STATUS" not in script and "curl" not in script
    assert '["server"]["state"]' not in browser and "held_boxes(" in browser
    cases = sorted(p.stem for p in (E2E / "status").glob("*.json"))
    assert cases == ["one-server", "several-servers"]
    for case in cases:
        assert case in script


def test_the_dialog_says_server_and_names_where_the_stop_is():
    """The button's words (static/button.js): the unit is a "server" — never a "model server", which the panel says
    nowhere — and the advice names the control that exists: Stop in that server's ⋮ menu on the panel ("Stop server
    above" named a button the page no longer has)."""
    js = (E2E.parent.parent / "fleet_power" / "static" / "button.js").read_text()
    assert not re.search(r"[Mm]odel servers?\b", js)
    assert "'Server: '" in js or "`Server: ${" in js
    assert "'Servers:'" in js
    assert "Stop in the panel's ⋮ menu for" in js and '"Stop server" above' not in js
    assert "I know the server on this box will drop" in js


def test_the_power_controls_are_touch_targets_at_phone_width():
    """⏻ is 1.9rem (about 30 px) on a desktop card; on a phone it — and the clock pill beside it — is 44 px (WCAG
    2.5.5), in the button's own sheet, and the control may wrap onto the line under the box's name."""
    js = (E2E.parent.parent / "fleet_power" / "static" / "button.js").read_text()
    phone = re.search(r"@media \(max-width: 640px\) \{(.*?)\n\}", js, re.S)
    assert phone, "button.js states its phone rules"
    body = phone.group(1)
    assert re.search(r"\.pw-btn \{[^}]*width: 44px;[^}]*height: 44px;", body)
    assert re.search(r"\.pw-clk \{[^}]*min-height: 44px;", body)
    assert re.search(r"\.pw-ctl \{[^}]*flex-wrap: wrap;", body)


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_script_builds_its_own_images_and_removes_them(name):
    """A shared tag (`…:test`) is another session's to rebuild or prune in the middle of a run — a run once lost its
    image between two cases. Each run builds its images under ITS OWN tag (`fleet-power:e2e-<run id>`,
    `fleet-power-fakebox:e2e-<run id>`) and the EXIT trap removes them; the scripts hold no shared tag."""
    code = _code(name)
    assert re.findall(r"[\w./-]+:(?:test|latest|dev)\b", code) == [], "a shared image tag"
    assert "vllm-power" not in code
    assert re.search(r'^RUN="?\$\{FP_E2E_RUN_ID:-[^}]*\$\$[^}]*\}"?$', code, re.M), "the run id is this process's, or the caller's"
    assert 'IMG="fleet-power:e2e-$RUN"' in code and 'BOX_IMG="fleet-power-fakebox:e2e-$RUN"' in code
    built = re.findall(r"docker build -q -t (\S+)", code)
    assert built and set(built) <= {'"$IMG"', '"$BOX_IMG"'}, built
    trap = re.search(r"^trap (\w+) EXIT$", code, re.M).group(1)
    body = re.search(rf"^{trap}\(\) \{{(.*?)\}}$", code, re.M | re.S).group(1)
    assert 'docker rmi -f "$IMG" "$BOX_IMG"' in body
    assert code.index(f"trap {trap} EXIT") < code.index("docker build"), "the trap is set before an image is built"
