"""PLACEMENT (vllm_lb/placement.py): where a recipe dropped on a box group would run, and why not.

A drop names a recipe and a group (a lane), optionally the box it landed on. Placement picks the recipe target that
fits the group's boxes (their card type, how many, the link joining them), orders the boxes head first (the box it
landed on leads), builds the candidate server and prices it with the run's ONE definition of a taken box
(`ClusterRun.blockers_for`). A measured-beside node is an alert, never a block. What must reach the boxes first —
the checkpoint, the image — is listed with its bytes (`provision`). The image is judged PER BOX (inventory.py: each
box's docker id of the tag, and the head's archive at its one standard path in its images store): one build on the
head, its archive stored once, each other box sent it into its own docker. A step that needs a box another engine
holds (a build or a fetch on a held head, broker engines included) is refused in plain words, as is one that would
write past the fleet's health.disk_full_pct.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.fleet_files import LOCAL_ON_PAIR_BOX, PAIR, write
from vllm_lb import inventory, placement
from vllm_lb.catalog import ModelCatalog
from vllm_lb.config import Config
from vllm_lb.hub import Hub
from vllm_lb.state import VLLM
from tests.wiring import WIRING

NATIVE = "qwen3.8-flash-next-tensorfold-nvfp4"
#: The images store each pair box names (the same dir name on each; whether it is one drive is not asked).
STORE = "/srv/images"
#: The fleet's one definition of a full disk (health.py), which a build, a store or a load may not write past.
HEALTH = """health:
  hold_s: 90
  temp_margin_c: 5
  low_ram_fraction: 0.05
  busy_gpu_pct: 90
  low_power_margin_w: 2
  counter_window_s: 3600
  backend_down_s: 120
  disk_full_pct: 90
"""
#: PAIR with node-2 able to head a server too (its own api_address), both pair boxes naming one images store, and the
#: health policy.
HEADS = HEALTH + PAIR.replace(
    "    interconnect: 198.51.100.2\n",
    f"    interconnect: 198.51.100.2\n    api_address: 192.0.2.11\n"
    f"    storage: {{models: /srv/models, images: {STORE}}}\n").replace(
    "    interconnect: 198.51.100.1\n",
    f"    interconnect: 198.51.100.1\n    storage: {{models: /srv/models, images: {STORE}}}\n")


def pins(tmp_path: Path, said: str = "complete") -> Path:
    """The shipped pin files (an image's store ref is its pin's blob id) under a pin judge that says `said` for every
    build (deploy/images/build.sh `pin`)."""
    import shutil
    from vllm_lb.recipes import PINS_DIR
    d = tmp_path / "pins"
    if not d.exists():
        shutil.copytree(PINS_DIR, d, ignore=shutil.ignore_patterns("*.sh", "*.patch", "*.py"))
    (d / "build.sh").write_text(f"#!/bin/bash\necho '{said}'\n")
    return d


def native_tag() -> str:
    from vllm_lb.images import image_for
    from vllm_lb.hardware import types
    hw = types()["gb10"]
    return image_for("tensorfold", "native", hw.accelerator.key, hw.host_platform.value).image


def native_item():
    """The native image as a store holds it (inventory.image_item: <engine>/<build>/<pin ref>/)."""
    from vllm_lb.hardware import types
    from vllm_lb.recipes import PINS_DIR
    return inventory.image_item("tensorfold", "native", types()["gb10"].accelerator.key, tag=native_tag(),
                                pins_dir=PINS_DIR)


def stock(tmp_path: Path, box: str, tags: dict, *, stored: bool | None = None, disk: int = 50,
          store: str = STORE, docker_id: str | None = None, image=None) -> None:
    """Box `box`'s inventory (lb/state/inventory/<box>.json) as a probe records it: its docker holding `tags`
    (tag → {id, bytes}; {} = holds none), the native image `stored` in its images store at the standard path or not
    (default: whether its docker holds it), the store's and docker's disks `disk` % full. `docker_id`: the id the
    store's `.verified` says (default: the docker copy's, else a fixed one). `image`: (tag, item) of another image than
    the native one."""
    tag, item = image or (native_tag(), native_item())
    held = tags.get(tag)
    stored = bool(tags) if stored is None else stored
    vid = docker_id or (held or {}).get("id") or "sha256:" + "a" * 64
    items = {}
    if item is not None:                    # a build with no pin has no archive to look for
        path = f"{store}/{item.rel}"
        items[item.key] = (
            inventory.Presence(box, item.key, inventory.PRESENT, path,
                               {**item.expect, "id": vid, "bytes": (held or {}).get("bytes", 21_000_000_000)})
            if stored else inventory.Presence(box, item.key, inventory.ABSENT, path, why=f"{box} has none at {path}"))
    inventory.Inventory(str(tmp_path / "inventory")).record(inventory.BoxReport(
        box, 1.0, "", items, {**tags, tag: held}, "/var/lib/docker", {store: disk, "/var/lib/docker": disk}))


class RecordedProber:
    """THE PROBE'S STAND-IN (inventory.Prober): what a test recorded (`stock`) is what the boxes hold; a box never
    recorded did not answer, as an unreachable box does not (`inventory.Prober.probe` says that the same way)."""

    def __init__(self, tmp_path: Path, down=()):
        self.record = inventory.Inventory(str(tmp_path / "inventory"))
        self.down = set(down)
        self.calls: list[str] = []
        self.before = None              # called with the box before each probe: a test changes the world there

    def probe(self, fleet, box, items, docker_tags=()):
        self.calls.append(box)
        if self.before is not None:
            self.before(box)
        report, why = self.record.report(box)
        if box in self.down:
            why, report = f"box {box} did not answer over {fleet.boxes[box].ssh}: ssh: No route to host", None
        if report is None:
            return inventory.BoxReport(box, 2.0, why, {i.key: inventory.Presence(box, i.key, inventory.UNKNOWN, None,
                                                                                 why=why) for i in items})
        return report


def _run(tmp_path, text=HEADS):
    from vllm_lb.cluster_run import ClusterRun
    cfg = Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, text),
                           "LB_SERVER_STATE": str(tmp_path / "cluster.json")})
    hub = Hub(cfg)
    run = ClusterRun(cfg, hub, None)
    run.start(None)
    return cfg, hub, run


def _off(hub, name):
    hub.set_cluster({**hub.cluster_views[name], "state": "off", "held": False, "desired": {"mode": "classic"}}, name)


@pytest.fixture
def placed(tmp_path):
    """place(recipe, group, box=None, text=HEADS, images=both boxes stocked) → (Placement, hub, run). `stocked`:
    box → stock() keywords."""
    def go(recipe=NATIVE, group="pair", box=None, text=HEADS, images=("node-1", "node-2"), empty=(), off=("pair",),
           prep=None, catalog=None, stocked=None):
        cfg, hub, run = _run(tmp_path, text)
        for n in off:
            _off(hub, n)
        for b in images:
            stock(tmp_path, b, {native_tag(): {"id": "sha256:" + "a" * 64, "bytes": 21_000_000_000}})
        for b in empty:
            stock(tmp_path, b, {})
        for b, kw in (stocked or {}).items():
            stock(tmp_path, b, **kw)
        if prep is not None:
            prep(hub, run)
        p = placement.place(run, recipe, group, box, catalog=catalog or ModelCatalog.load(),
                            inventory=inventory.Inventory(str(tmp_path / "inventory")), pins_dir=pins(tmp_path))
        return p, hub, run
    return go


def test_native_on_the_pair_takes_the_two_box_target_head_first_on_the_groups_port(placed):
    p, _, _ = placed()
    assert p.reason == "" and p.target == "2x-gb10"
    assert p.boxes == ("node-1", "node-2") and p.port == 8100
    assert p.blockers == () and p.alerts == () and p.provision == ()


def test_a_drop_on_the_second_box_makes_it_the_head(placed):
    p, _, _ = placed(box="node-2")
    assert p.reason == "" and p.boxes == ("node-2", "node-1")


def test_a_box_that_cannot_head_is_said(placed):
    p, _, _ = placed(box="node-2", text=PAIR)
    assert p.boxes == ("node-2", "node-1")
    assert "node-2" in p.reason and "api_address" in p.reason, p.reason
    assert p.kind == "box_unwired" and p.view()["kind"] == "box_unwired", "the cause's machine kind (causes.py)"


def test_a_lane_of_other_hardware_says_what_the_recipe_needs(placed):
    from vllm_lb.hardware import types
    p, _, _ = placed(group="gateway")
    assert p.target is None
    assert p.reason.startswith("needs 2 linked ") and types()["gb10"].name in p.reason, p.reason
    assert p.kind == "no_fit"


def test_an_unknown_recipe_or_group_is_refused(placed):
    with pytest.raises(placement.PlacementRefused) as exc:
        placed(recipe="no-such-recipe")
    assert exc.value.status == 404 and "no-such-recipe" in str(exc.value)
    with pytest.raises(placement.PlacementRefused) as exc:
        placed(group="nowhere")
    assert exc.value.status == 404 and "nowhere" in str(exc.value)


def test_an_unlit_target_carries_its_reason(placed, tmp_path):
    cfg, hub, run = _run(tmp_path)
    _off(hub, "pair")
    p = placement.place(run, NATIVE, "pair", catalog=ModelCatalog.load(),
                        inventory=inventory.Inventory(str(tmp_path / "inventory")),
                        pins_dir=pins(tmp_path, "incomplete: BASE registry digest unknown"))
    assert p.target == "2x-gb10" and p.reason.startswith("not available to install yet"), p.reason
    assert p.kind == "image_pin", "joined reasons: the kind of the first"


def _pair_running(hub, run):                         # seen running: it holds both boxes
    hub.set_cluster({**hub.cluster_views["pair"], "state": "running"}, "pair")


def _pair_started_unseen(hub, run):                  # not observed yet, but a Start recorded its boxes: it holds them
    with run._lock:
        run.record_boxes("pair")


@pytest.mark.parametrize("prep", [_pair_running, _pair_started_unseen])
def test_a_held_box_names_its_holder(placed, prep):
    p, _, _ = placed(off=(), prep=prep)
    assert {(b["box"], b["server"]) for b in p.blockers} == {("node-1", "pair"), ("node-2", "pair")}
    # Phase A F4: a box a server holds says WHO runs there and that it must stop or move — never the build/fetch words
    assert p.reason.startswith("node-1 and node-2 run pair — stop it or move it to start here (flash-next's memory "
                               "need is unknown ("), p.reason
    assert p.reason.endswith("box node-1 is shared only by servers whose needs are known)"), p.reason
    assert "needed to prepare" not in p.reason
    assert p.kind == "box_busy"
    assert all("held by server pair" in b["reason"] for b in p.blockers), "the full sentence stays in the blockers"


def test_an_unseen_pair_never_started_here_holds_nothing(placed):
    p, _, _ = placed(off=())
    assert p.blockers == () and p.reason == "", "never observed, no boxes recorded, no wish: its boxes are free"
    assert p.kind is None and p.view()["kind"] is None


def test_a_node_measured_beside_the_server_is_an_alert_never_a_block(placed):
    text = LOCAL_ON_PAIR_BOX.replace("    interconnect: 198.51.100.2\n",
                                     "    interconnect: 198.51.100.2\n    api_address: 192.0.2.11\n")

    def speech_up(hub, run):
        hub.set_cluster({**hub.cluster_views["speech"], "state": "running"}, "speech")
    p, _, _ = placed(text=text, prep=speech_up)
    assert p.reason == "" and p.blockers == ()
    (alert,) = p.alerts
    assert "speech" in alert and "node-2" in alert, alert


GB21 = {native_tag(): {"id": "sha256:" + "a" * 64, "bytes": 21_000_000_000}}
PATH = f"{STORE}/{native_item().rel}"


def test_the_image_in_every_boxs_docker_under_one_id_needs_nothing(placed):
    p, _, _ = placed()
    assert p.provision == () and p.reason == ""


def test_a_box_whose_docker_lacks_it_is_sent_the_heads_stored_archive_with_its_bytes(placed):
    p, _, _ = placed(images=("node-1",), empty=("node-2",))
    (send,) = p.provision
    assert send == {"what": "image", "phase": "send", "box": "node-2", "image": native_tag(),
                    "item": native_item().key, "path": PATH, "bytes": 21_000_000_000,
                    "why": "node-2's docker lacks it"}, "a normal step: no OK asked, nothing refused"
    assert p.reason == ""


def test_no_image_anywhere_is_one_build_on_the_head_then_a_send_to_each_other_box(placed):
    p, _, _ = placed(images=(), empty=("node-1", "node-2"))
    build, send = p.provision
    assert (build["phase"], build["box"], build["image"], build["path"]) == ("build", "node-1", native_tag(), PATH)
    assert build["bytes"] is None, "an image not built yet has no size to say"
    assert (send["phase"], send["box"], send["bytes"]) == ("send", "node-2", None)
    assert "refused" not in build and "refused" not in send and p.reason == ""


def test_the_heads_docker_holding_it_with_no_archive_is_a_store_then_the_sends(placed):
    p, _, _ = placed(images=(), stocked={"node-1": {"tags": GB21, "stored": False}, "node-2": {"tags": {}}})
    store, send = p.provision
    assert (store["phase"], store["box"], store["bytes"]) == ("store", "node-1", 21_000_000_000)
    assert (send["phase"], send["box"]) == ("send", "node-2")


def test_every_docker_holding_it_needs_no_archive(placed):
    p, _, _ = placed(images=(), stocked={"node-1": {"tags": GB21, "stored": False}, "node-2": {"tags": GB21}})
    assert p.provision == ()


def test_the_heads_docker_lacking_it_with_its_archive_stored_is_a_load_then_the_sends(placed):
    p, _, _ = placed(images=(), stocked={"node-1": {"tags": {}, "stored": True}, "node-2": {"tags": {}}})
    load, send = p.provision
    assert (load["phase"], load["box"], load["path"], load["bytes"]) == ("load", "node-1", PATH, 21_000_000_000)
    assert (send["phase"], send["box"], send["bytes"]) == ("send", "node-2", 21_000_000_000)


def test_another_id_under_the_tag_on_a_box_is_a_send(placed):
    other = {native_tag(): {"id": "sha256:" + "b" * 64, "bytes": 21_000_000_000}}
    p, _, _ = placed(images=("node-1",), stocked={"node-2": {"tags": other}})
    (send,) = p.provision
    assert (send["phase"], send["box"]) == ("send", "node-2") and "another id" in send["why"], send


def test_a_send_that_replaces_another_build_names_both_ids_before_the_drop(placed):
    """Phase A F5: the same tag built twice (once per box) is not one image — the send REPLACES the box's build with
    the head's, and the plan says so, naming both ids, before anything is written."""
    other = {native_tag(): {"id": "sha256:" + "b" * 64, "bytes": 21_000_000_000}}
    p, _, _ = placed(images=("node-1",), stocked={"node-2": {"tags": other}})
    (send,) = p.provision
    assert send["replaces"] == "sha256:" + "b" * 64, send
    assert send["replaces_said"] == (f"node-2 holds another build of {native_tag()} (sha256:bbbbbbbbbbbb) — replaced "
                                     f"by node-1's (sha256:aaaaaaaaaaaa)"), send
    lacking = placed(images=("node-1",), empty=("node-2",))[0].provision
    assert all("replaces" not in s for s in lacking), "a box that lacks the tag replaces nothing"


def test_a_box_with_no_inventory_is_said_never_assumed(placed):
    p, _, _ = placed(images=("node-1",))
    (check,) = p.provision
    assert check["phase"] == "inventory" and check["box"] == "node-2" and check["bytes"] is None
    assert "node-2" in check["why"] and "inventory" in check["why"], check
    assert "refused_kind" not in check, "not a refusal: a POST names it unreachable (servers_api)"


def test_a_send_past_the_disk_threshold_is_refused_naming_the_box_the_dir_and_the_percent(placed):
    p, _, _ = placed(images=("node-1",), stocked={"node-2": {"tags": {}, "disk": 93}})
    (send,) = p.provision
    assert send["phase"] == "send" and send["refused"].startswith("node-2's disk under /var/lib/docker is 93% full")
    assert "disk_full_pct 90" in send["refused"], send
    assert send["refused_kind"] == "disk_full"


def test_a_build_past_the_disk_threshold_is_refused_naming_the_box_the_dir_and_the_percent(placed):
    p, _, _ = placed(images=(), stocked={"node-1": {"tags": {}, "disk": 94}, "node-2": {"tags": {}}})
    build = p.provision[0]
    assert build["phase"] == "build" and "node-1" in build["refused"] and "94%" in build["refused"], build
    assert "disk_full_pct 90" in build["refused"]
    assert build["refused_kind"] == "disk_full"


def test_a_fleet_stating_no_disk_threshold_refuses_a_write_naming_the_key(placed):
    p, _, _ = placed(text=HEADS.replace(HEALTH, ""), images=("node-1",), empty=("node-2",))
    (send,) = p.provision
    assert "health.disk_full_pct" in send["refused"], send
    assert send["refused_kind"] == "no_disk_bound"


def test_a_head_naming_no_images_store_cannot_build_and_says_its_storage_key(placed):
    text = HEADS.replace(f"    storage: {{models: /srv/models, images: {STORE}}}\n", "", 1)
    p, _, _ = placed(text=text, images=(), empty=("node-1", "node-2"))
    build = p.provision[0]
    assert build["phase"] == "build" and "boxes.node-1.storage.images" in build["refused"], build
    assert build["refused_kind"] == "no_store"


def test_a_build_with_no_pin_is_refused_naming_the_pin(placed, tmp_path):
    p, _, _ = placed(images=(), empty=("node-1", "node-2"))
    for f in (tmp_path / "pins" / "tensorfold").glob("native.*.env"):
        f.unlink()
    cfg, hub, run = _run(tmp_path)
    _off(hub, "pair")
    steps = placement.image_steps(*_native_target(), ("node-1", "node-2"), fleet=cfg.fleet,
                                  inventory=inventory.Inventory(str(tmp_path / "inventory")),
                                  pins_dir=tmp_path / "pins")
    build, send = steps
    assert build["phase"] == "build" and "no image pin deploy/images/tensorfold/native." in build["refused"], build
    assert send["phase"] == "send" and send["refused"] == build["refused"]
    assert build["refused_kind"] == send["refused_kind"] == "image_pin"


def test_a_build_with_no_pin_held_by_every_docker_needs_nothing(placed, tmp_path):
    placed()
    for f in (tmp_path / "pins" / "tensorfold").glob("native.*.env"):
        f.unlink()
    cfg, hub, run = _run(tmp_path)
    assert placement.image_steps(*_native_target(), ("node-1", "node-2"), fleet=cfg.fleet,
                                 inventory=inventory.Inventory(str(tmp_path / "inventory")),
                                 pins_dir=tmp_path / "pins") == []


def _native_target():
    from vllm_lb import recipes
    r = recipes.library()[NATIVE]
    return r, r.targets["2x-gb10"]


def test_the_head_held_by_a_broker_engine_refuses_a_build_in_plain_words(placed):
    def classic_live(hub, run):
        b = next(b for b in hub.backends() if b.kind == VLLM and b.box == "node-1")
        b.live = True
    p, _, _ = placed(images=(), empty=("node-1", "node-2"), prep=classic_live)
    assert p.reason == ("node-1 has no image for this recipe: it is built there, which needs the box whole — it is busy "
                        "with node-1-classic"), p.reason
    assert p.kind == "box_busy"


def test_a_checkpoint_not_on_any_box_is_a_download_with_its_bytes(placed, tmp_path):
    from tests.fleet_files import REFERENCE_CHECKPOINTS
    from vllm_lb.fleet import catalog_deployment_of
    staged = "\n".join(line for line in REFERENCE_CHECKPOINTS.splitlines() if NATIVE + ":" not in line)
    text = HEADS + staged + "\n"
    (tmp_path / "x").mkdir()
    path = Path(write(tmp_path / "x", text))
    cat = ModelCatalog.load(deployment=catalog_deployment_of(path))
    assert cat.get(NATIVE).in_store and cat.unstaged(NATIVE), "a store model: provisioned into the head's store"
    p, _, _ = placed(text=text, catalog=cat)
    (fetch,) = p.provision
    assert fetch["phase"] == "download" and fetch["box"] == "node-1" and fetch["what"] == "weights"
    assert fetch["bytes"] == int(123.6 * 2 ** 30)


def test_a_checkpoint_provisioning_saw_in_the_heads_store_needs_no_download(placed, tmp_path):
    """`seen(box, hub_path)` (Provisioner.seen) answered yes for the head: no `download` step — and no for the same
    path: the step, so the skip is the `seen` answer's doing, not the plan's."""
    from tests.fleet_files import REFERENCE_CHECKPOINTS
    from vllm_lb import recipes
    from vllm_lb.catalog import library_sources
    from vllm_lb.fleet import catalog_deployment_of
    staged = "\n".join(line for line in REFERENCE_CHECKPOINTS.splitlines() if NATIVE + ":" not in line)
    text = HEADS + staged + "\n"
    (tmp_path / "x").mkdir()
    path = Path(write(tmp_path / "x", text))
    cat = ModelCatalog.load(deployment=catalog_deployment_of(path))
    placed(text=text, catalog=cat)
    cfg, _, _ = _run(tmp_path, text)
    r = recipes.library()[NATIVE]
    rel = library_sources()[NATIVE].weights.hub_path
    asked = []

    def steps(answer):
        def seen(box, hub_path):
            asked.append((box, hub_path))
            return answer
        return [s["phase"] for s in placement.provision(
            r, r.targets["2x-gb10"], ("node-1", "node-2"), fleet=cfg.fleet, catalog=cat,
            inventory=inventory.Inventory(str(tmp_path / "inventory")), pins_dir=pins(tmp_path), seen=seen)]
    assert "download" in steps(False)
    assert "download" not in steps(True)
    assert ("node-1", rel) in asked and all(b == "node-1" for b, _ in asked), "asked about the head's store only"


class _Unset:
    """A box setup whose `problem` refuses the boxes named (box_setup.BoxSetup.problem's shape)."""

    def __init__(self, *boxes):
        self.boxes = boxes

    def problem(self, box, ssh):
        return f"box {box} has not been set up yet (its first contact is pending)" if box in self.boxes else ""


def test_a_box_box_setup_has_not_passed_blocks_the_placement_naming_it(placed):
    def unset(hub, run):
        run.box_setup = _Unset("node-2")
    p, _, _ = placed(prep=unset)
    (b,) = p.blockers
    assert b["box"] == "node-2" and b["server"] is None and "has not been set up yet" in b["reason"], b
    assert "node-2" in p.reason
    assert p.kind == "box_setup"


def test_a_placement_states_what_each_box_must_hold_in_gib(placed):
    p, _, _ = placed()
    assert set(p.memory_gib) == {"node-1", "node-2"} and p.memory_reason == ""
    assert all(isinstance(v, float) and v > 10 for v in p.memory_gib.values()), p.memory_gib
    assert p.view()["memory_gib"] == p.memory_gib


def test_a_named_target_is_placed_as_asked_or_said_why_not(placed, tmp_path):
    p, _, _ = placed(group="gateway")
    assert p.target is None
    cfg, hub, run = _run(tmp_path)
    q = placement.place(run, NATIVE, "gateway", target="2x-gb10", catalog=ModelCatalog.load(),
                        inventory=inventory.Inventory(str(tmp_path / "inventory")), pins_dir=pins(tmp_path))
    assert q.target == "2x-gb10" and q.fits is False and q.lit is False
    assert q.reason.startswith("needs 2 linked "), q.reason
    assert q.kind == "no_fit"
    with pytest.raises(placement.PlacementRefused) as exc:
        placement.place(run, NATIVE, "pair", target="9x-nothing", catalog=ModelCatalog.load(),
                        inventory=inventory.Inventory(str(tmp_path / "inventory")), pins_dir=pins(tmp_path))
    assert exc.value.status == 404 and "9x-nothing" in str(exc.value) and "2x-gb10" in str(exc.value)


def test_an_orphan_on_a_box_holds_it_for_a_build_or_a_fetch(tmp_path):
    from vllm_lb.cluster_run import ClusterRun, Orphan
    cfg = Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": write(tmp_path, HEADS),
                           "LB_SERVER_STATE": str(tmp_path / "cluster.json")})
    hub = Hub(cfg)
    run = ClusterRun(cfg, hub, None, orphans=[Orphan("gone", str(tmp_path / "servers" / "gone"), ("node-1",),
                                                     "its wish is up")])
    _off(hub, "pair")
    assert run.holders("node-1") == ["gone"] and run.holders("node-2") == []


def test_a_two_box_target_on_a_group_joined_over_another_link_does_not_fit():
    from dataclasses import replace
    from vllm_lb import recipes
    from vllm_lb.fleet import parse_fleet, target_fits
    fleet = parse_fleet(HEADS, "fleet.yml")
    # A group joined over ethernet (the loader refuses that link for these cards before placement is asked; the
    # shape rule says it on its own too, for a card type that has run over ethernet).
    g = replace(fleet.box_groups["pair"], link="ethernet")
    t = recipes.library()[NATIVE].targets["2x-gb10"]
    why = target_fits(t, [fleet.boxes["node-1"], fleet.boxes["node-2"]], g)
    assert "joined over ethernet" in why, why


def test_a_named_target_that_fits_is_the_one_placed_even_beside_a_larger_one(tmp_path, monkeypatch):
    """Review r4789937326: on the pair, where the two-box target fits too, a named one-box target is placed as named —
    never swapped for the largest that fits."""
    from dataclasses import replace
    from vllm_lb import recipes
    lib = dict(recipes.library())
    native = lib[NATIVE]
    two = native.targets["2x-gb10"]
    lib[NATIVE] = replace(native, node_engine="tensorfold", node_build="native",     # a one-box target runs a node build
                          targets={**native.targets, "1x-gb10": replace(
                              two, key="1x-gb10", boxes=1, link=None,
                              settings={**{k: None for k in recipes.NODE_KNOBS}, "max_num_seqs": 4,
                                        "max_model_len": 131072, "kv_cache_memory": 40 * 2 ** 30})})
    monkeypatch.setattr(recipes, "library", lambda directory=None: lib)
    cfg, hub, run = _run(tmp_path)
    _off(hub, "pair")
    kw = dict(catalog=ModelCatalog.load(), inventory=inventory.Inventory(str(tmp_path / "inventory")),
              pins_dir=pins(tmp_path))
    assert placement.place(run, NATIVE, "pair", **kw).target == "2x-gb10", "unnamed: the largest that fits"
    p = placement.place(run, NATIVE, "pair", box="node-2", target="1x-gb10", **kw)
    assert p.target == "1x-gb10" and p.boxes == ("node-2",) and p.fits is True, p


# ── THE IMAGE COMES FROM THE FLEET (operator 2026-12-05: "it shouldn't have been blocked in the first place") ──────────
# A box that lacks the image is sent it from ANY box of the same card type that holds it — its images store's archive,
# else its docker's copy stored first — never built while another box has those bits. A build is for an image no box has.

def _one_box_on_node_2(tmp_path):
    cfg, hub, run = _run(tmp_path)
    return placement.image_steps(*_native_target(), ("node-2",), fleet=cfg.fleet,
                                 inventory=inventory.Inventory(str(tmp_path / "inventory")), pins_dir=pins(tmp_path))


def test_a_box_lacking_the_image_is_sent_another_boxs_stored_archive_never_a_build(tmp_path):
    stock(tmp_path, "node-1", {native_tag(): {"id": "sha256:" + "a" * 64, "bytes": 21_000_000_000}}, stored=True)
    stock(tmp_path, "node-2", {}, stored=False)
    steps = _one_box_on_node_2(tmp_path)
    assert [(s["phase"], s["box"], s.get("from")) for s in steps] == [("send", "node-2", "node-1")], steps
    assert "node-1" in steps[0]["why"] and not any(s.get("refused") for s in steps), steps


def test_a_box_lacking_the_image_gets_another_boxs_docker_copy_stored_there_then_sent(tmp_path):
    stock(tmp_path, "node-1", {native_tag(): {"id": "sha256:" + "a" * 64, "bytes": 21_000_000_000}}, stored=False)
    stock(tmp_path, "node-2", {}, stored=False)
    steps = _one_box_on_node_2(tmp_path)
    assert [(s["phase"], s["box"], s.get("from")) for s in steps] == [("store", "node-1", None),
                                                                      ("send", "node-2", "node-1")], steps


def test_an_image_no_box_holds_is_built_on_the_head(tmp_path):
    stock(tmp_path, "node-1", {}, stored=False)
    stock(tmp_path, "node-2", {}, stored=False)
    assert [(s["phase"], s["box"]) for s in _one_box_on_node_2(tmp_path)] == [("build", "node-2")]


def test_a_held_box_receiving_a_sent_image_is_never_refused_as_needed_whole(placed):
    """The +-on-a-running-recipe case: node-2 held by a server, node-1 holding the image — the place warns of nothing
    about a build, because nothing is built (a send writes beside the holder)."""
    def held(hub, run):
        hub.set_cluster({**hub.cluster_views["pair"], "state": "running"}, "pair")
    p, _, _ = placed(images=("node-1",), empty=("node-2",), off=(), prep=held)
    assert "built there" not in (p.reason or ""), p.reason
