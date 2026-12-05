"""WHAT A BOX HOLDS OF AN IMAGE (vllm_lb/inventory.py, box-setup's `stock` verb): the docker id and size of the image's
tag in that box's docker, and the image's archive at its ONE standard path in the box's images store — present when that
path exists and its `.verified` line says it is that image (two boxes naming one drive both see one archive; a folder
off the standard path is never taken). A box that does not answer is UNKNOWN, never absent.

Each fake box is a directory with a home, its store dirs and a fake `docker`; the fake `ssh` (tests/test_box_setup.py)
runs the command line in that box's shell with the script on stdin. Two boxes may point at ONE store dir (one drive
both see) or at two.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from tests.test_box_setup import FAKE_SSH, _install
from vllm_lb import inventory as inv
from vllm_lb.fleet import parse_fleet

LB = Path(__file__).resolve().parents[1]
TAG = "engine-x:build-1"

FAKE_DOCKER = r'''#!PYTHON
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
st = json.loads((ROOT / "docker.json").read_text())
args = sys.argv[1:]
with (ROOT / "docker-calls.jsonl").open("a") as f:
    f.write(json.dumps(args) + "\n")
if st.get("down"):
    sys.stderr.write("Cannot connect to the Docker daemon at unix:///var/run/docker.sock.\n"); sys.exit(1)
if args[:2] == ["info", "--format"]:
    print(st.get("root", "/var/lib/docker"))
elif args[:3] == ["image", "inspect", "-f"]:
    img = st.get("images", {}).get(args[4])
    if img is None:
        sys.stderr.write(f"Error response from daemon: No such image: {args[4]}\n"); sys.exit(1)
    print(f"{img['id']} {img['bytes']}")
else:
    sys.stderr.write(f"fake docker: unexpected {args}\n"); sys.exit(97)
'''


def fleet_text(a_images: str, b_images: str, a_models: str = "/srv/models", b_models: str = "/srv/models") -> str:
    return f"""
panel: {{style: vibe}}
gateway: {{box: gateway}}
memory_free: {{ram_gib: 5, vram_gib: 0.5}}
boxes:
  box-a:
    hostname: box-a-host
    platform: linux/arm64
    ssh: operator@192.0.2.10
    storage: {{models: {a_models}, images: {a_images}}}
    cards: [{{index: 0, type: gb10, serves: false}}]
  box-b:
    hostname: box-b-host
    platform: linux/arm64
    ssh: operator@192.0.2.11
    storage: {{models: {b_models}, images: {b_images}}}
    cards: [{{index: 0, type: gb10, serves: false}}]
  gateway: {{hostname: gateway-host, platform: linux/amd64, cards: []}}
box_groups:
  box-a: {{boxes: [box-a]}}
  box-b: {{boxes: [box-b]}}
  gateway: {{boxes: [gateway]}}
servers: {{}}
load_balancers: {{}}
"""


class Boxes:
    """Fake boxes behind a fake ssh. `dirs` maps a store dir AS THE BOXES NAME IT to a real directory here, per box, so
    two boxes may see one drive under different names, or two drives under one name."""

    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.cfg = {"targets": {}, "down": []}
        _install(tmp / "ssh" / "ssh", FAKE_SSH)
        self.save()

    def save(self) -> None:
        (self.tmp / "ssh" / "ssh.json").write_text(json.dumps(self.cfg))

    def box(self, name: str, target: str, images: dict | None = None, docker_down: bool = False) -> Path:
        root = self.tmp / name
        (root / "home").mkdir(parents=True)
        _install(root / "bin" / "docker", FAKE_DOCKER)
        (root / "docker.json").write_text(json.dumps({"images": images or {}, "down": docker_down}))
        self.cfg["targets"][target] = str(root)
        self.save()
        return root

    def down(self, *targets: str) -> None:
        self.cfg["down"] = list(targets)
        self.save()

    def prober(self) -> inv.Prober:
        return inv.Prober(inv.Remote(ssh_bin=str(self.tmp / "ssh" / "ssh"), key_path="/k", known_hosts="/kh",
                                     control_dir=str(self.tmp)), clock=lambda: 1000.0)


def put(store: Path, item: inv.Item, said: dict | None = None, verified: bool = True) -> Path:
    """`item` placed in `store` at its standard path, its `.verified` line saying `said` (the item's own by default)."""
    d = store / item.rel
    d.mkdir(parents=True)
    if verified:
        (d / inv.VERIFIED).write_text(json.dumps({**item.expect, "bytes": 7, **(said or {})}) + "\n")
    return d


@pytest.fixture
def boxes(tmp_path):
    return Boxes(tmp_path)


def pins(tmp_path: Path) -> Path:
    d = tmp_path / "pins" / "engine-x"
    d.mkdir(parents=True, exist_ok=True)
    for build in ("build-1", "build-3"):
        (d / f"{build}.acc.env").write_text(f"PLATFORM=linux/arm64\nBASE=x/{build}@sha256:" + "0" * 64 + "\n")
    return tmp_path / "pins"


def image(tmp_path: Path, build: str = "build-1") -> inv.Item:
    return inv.image_item("engine-x", build, "acc", tag=TAG, pins_dir=pins(tmp_path))


# ── the standard paths ────────────────────────────────────────────────────────────────────────────────────────────────

def test_an_images_standard_path_is_engine_build_and_the_pin_files_git_blob_id(tmp_path):
    p = pins(tmp_path)
    item = inv.image_item("engine-x", "build-1", "acc", tag=TAG, pins_dir=p)
    data = (p / "engine-x" / "build-1.acc.env").read_bytes()
    ref = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    assert item.rel == f"engine-x/build-1/{ref}"
    assert dict(item.expect) == {"kind": "image", "tag": TAG, "ref": ref}
    with pytest.raises(ValueError, match="deploy/images/engine-x/build-2.acc.env"):
        inv.image_item("engine-x", "build-2", "acc", tag=TAG, pins_dir=p)


def test_the_ref_is_what_build_sh_ref_prints_for_the_shipped_pins():
    """/deploy/images is in the gateway image (lb/Dockerfile): the gateway and build.sh name one dir for one pin."""
    from vllm_lb.recipes import PINS_DIR
    r = subprocess.run(["bash", str(PINS_DIR / "build.sh"), "tensorfold", "native", "nvidia-sm121", "ref"],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == inv.pin_ref(PINS_DIR, "tensorfold", "native", "nvidia-sm121")


def test_an_image_path_is_under_the_boxs_own_images_store_and_a_box_with_none_is_refused_naming_it(tmp_path):
    fleet = parse_fleet(fleet_text("/srv/images", "~/images"), "fleet.yml")
    item = image(tmp_path)
    assert inv.image_path(fleet, "box-a", item) == f"/srv/images/{item.rel}"
    assert inv.image_path(fleet, "box-b", item) == f"~/images/{item.rel}"
    with pytest.raises(ValueError, match=r"boxes\.gateway\.storage"):
        inv.image_path(fleet, "gateway", item)


# ── presence: judged on the .verified line ────────────────────────────────────────────────────────────────────────────

def test_presence_is_the_standard_dir_whose_stamp_names_this_image_by_the_one_stamp_rule(tmp_path):
    """judge reads the stamp by inventory.marker_problem — the rule a model's stamp is read by, never a second one."""
    item = image(tmp_path)
    line = json.dumps({**item.expect, "id": "sha256:" + "c" * 64, "bytes": 7})
    present = inv.judge("box-a", item, "/p", line)
    assert present.state == inv.PRESENT and present.held["id"] == "sha256:" + "c" * 64
    absent = inv.judge("box-a", item, "/p", None)
    assert absent.state == inv.ABSENT and "box-a" in absent.why and "/p" in absent.why and inv.VERIFIED in absent.why
    other = inv.judge("box-a", item, "/p", json.dumps({**item.expect, "ref": "b" * 40}))
    assert other.state == inv.ABSENT and other.why.endswith(inv.marker_problem(json.dumps({**item.expect,
                                                                                            "ref": "b" * 40}),
                                                                                dict(item.expect)))
    assert "b" * 40 in other.why
    assert inv.judge("box-a", item, "/p", "{not json").state == inv.ABSENT

# ── the probe over ssh ────────────────────────────────────────────────────────────────────────────────────────────────

def test_one_shared_drive_is_seen_by_both_boxes_and_two_drives_are_not(boxes, tmp_path):
    """box-a and box-b name the same images dir: an item stored once is present for both. Then box-b on its own drive:
    the same item is absent there — detected from the standard path alone, no marker, no declaration."""
    p = pins(tmp_path)
    shared = tmp_path / "drive-a"
    shared.mkdir()
    item = inv.image_item("engine-x", "build-1", "acc", tag=TAG, pins_dir=p)
    put(shared, item)
    boxes.box("box-a", "operator@192.0.2.10")
    boxes.box("box-b", "operator@192.0.2.11")
    fleet = parse_fleet(fleet_text(str(shared), str(shared)), "fleet.yml")
    prober = boxes.prober()
    for b in ("box-a", "box-b"):
        r = prober.probe(fleet, b, [item])
        assert r.why == "" and r.items[item.key].state == inv.PRESENT, r
        assert r.items[item.key].held["ref"] == item.expect["ref"]
    own = tmp_path / "drive-b"
    own.mkdir()
    fleet = parse_fleet(fleet_text(str(shared), str(own)), "fleet.yml")
    r = prober.probe(fleet, "box-b", [item])
    assert r.items[item.key].state == inv.ABSENT and str(own) in r.items[item.key].why


def test_a_folder_off_the_standard_path_is_never_taken(boxes, tmp_path):
    store = tmp_path / "drive"
    store.mkdir()
    item = image(tmp_path)
    (store / "name").mkdir()                                   # the image, somewhere a human put it
    (store / "name" / "config.json").write_text("{}")
    put(store, item, verified=False)                           # the standard dir, never finished
    boxes.box("box-a", "operator@192.0.2.10")
    fleet = parse_fleet(fleet_text(str(store), str(store), str(store), str(store)), "fleet.yml")
    p = boxes.prober().probe(fleet, "box-a", [item]).items[item.key]
    assert p.state == inv.ABSENT and inv.VERIFIED in p.why


def test_a_home_relative_store_is_read_under_the_boxs_own_home(boxes, tmp_path):
    root = boxes.box("box-a", "operator@192.0.2.10")
    item = image(tmp_path)
    put(root / "home" / "images", item)
    fleet = parse_fleet(fleet_text("~/images", "~/images"), "fleet.yml")
    r = boxes.prober().probe(fleet, "box-a", [item])
    assert r.items[item.key].state == inv.PRESENT, r
    assert "~/images" in r.disk, r.disk


def test_docker_images_are_reported_by_tag_with_id_and_bytes_and_a_missing_tag_as_none(boxes, tmp_path):
    boxes.box("box-a", "operator@192.0.2.10", images={TAG: {"id": "sha256:" + "c" * 64, "bytes": 123}})
    (tmp_path / "s").mkdir()
    fleet = parse_fleet(fleet_text(str(tmp_path / "s"), str(tmp_path / "s")), "fleet.yml")
    r = boxes.prober().probe(fleet, "box-a", [], docker_tags=[TAG, "other:tag"])
    assert r.why == "" and r.docker == {TAG: {"id": "sha256:" + "c" * 64, "bytes": 123}, "other:tag": None}
    assert r.docker_root == "/var/lib/docker"


def test_an_unreachable_box_is_unknown_naming_the_box_never_absent(boxes, tmp_path):
    boxes.box("box-a", "operator@192.0.2.10")
    boxes.down("operator@192.0.2.10")
    item = image(tmp_path)
    fleet = parse_fleet(fleet_text("/srv/images", "/srv/images"), "fleet.yml")
    r = boxes.prober().probe(fleet, "box-a", [item])
    assert r.why and "box-a" in r.why and "No route to host" in r.why
    assert r.items[item.key].state == inv.UNKNOWN and "box-a" in r.items[item.key].why


def test_a_box_whose_docker_is_down_says_so_and_its_items_still_judge(boxes, tmp_path):
    store = tmp_path / "s"
    item = image(tmp_path)
    put(store, item)
    boxes.box("box-a", "operator@192.0.2.10", docker_down=True)
    fleet = parse_fleet(fleet_text(str(store), str(store), str(store), str(store)), "fleet.yml")
    r = boxes.prober().probe(fleet, "box-a", [item], docker_tags=[TAG])
    assert "docker" in r.why and r.docker == {}
    assert r.items[item.key].state == inv.PRESENT


def test_the_probe_is_read_only(boxes, tmp_path):
    store = tmp_path / "s"
    store.mkdir()
    root = boxes.box("box-a", "operator@192.0.2.10", images={TAG: {"id": "sha256:" + "c" * 64, "bytes": 1}})
    fleet = parse_fleet(fleet_text(str(store), str(store), str(store), str(store)), "fleet.yml")
    boxes.prober().probe(fleet, "box-a", [image(tmp_path)], docker_tags=[TAG])
    calls = [json.loads(x) for x in (root / "docker-calls.jsonl").read_text().splitlines()]
    assert {c[0] for c in calls} <= {"info", "image"} and all(c[:2] != ["image", "rm"] for c in calls), calls
    assert list(store.iterdir()) == [], "nothing made in the store"


# ── the record ────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_record_keeps_each_boxs_last_probe_merged_and_says_what_it_never_saw(tmp_path):
    record = inv.Inventory(str(tmp_path / "inventory"))
    item, other = image(tmp_path), image(tmp_path, "build-3")
    p = record.presence("box-a", item)
    assert p.state == inv.UNKNOWN and "not inventoried yet" in p.why
    record.record(inv.BoxReport("box-a", 1.0, "", {item.key: inv.Presence("box-a", item.key, inv.PRESENT, "/p")},
                                {TAG: {"id": "sha256:x", "bytes": 1}}, "/var/lib/docker", {"/srv": 50}))
    record.record(inv.BoxReport("box-a", 2.0, "", {other.key: inv.Presence("box-a", other.key, inv.ABSENT, "/q")},
                                {"t:2": None}, None, {"/srv": 51}))
    assert record.presence("box-a", item).state == inv.PRESENT, "a later probe of another item keeps this one"
    assert record.presence("box-a", other).state == inv.ABSENT
    assert record.docker("box-a", TAG) == ({"id": "sha256:x", "bytes": 1}, "")
    assert record.docker("box-a", "t:2") == (None, "")
    assert record.docker("box-a", "never:asked")[1]
    assert record.disk("box-a", "/srv") == 51
    (tmp_path / "inventory" / "box-b.json").write_text("{not json")
    p = record.presence("box-b", item)
    assert p.state == inv.UNKNOWN and "cannot be read" in p.why
