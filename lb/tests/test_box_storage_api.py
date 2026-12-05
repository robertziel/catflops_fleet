"""POST /lb/boxes/<box>/storage (vllm_lb/box_storage.py): the Fleet board's box drawer writes a box's two folders — where
recipe models and images are kept on that box (fleet.py `storage: {models, images}`) — to the fleet file through the
one writer every board change uses (proxy `save_fleet`: the loader's word, a dated backup, an atomic write, taken live).
A refused write changes nothing and says why. Everything else about a box stays the fleet file's alone."""
from __future__ import annotations

from tests.test_servers_api import gateway  # noqa: F401 — the fixture


def _backups(g) -> list:
    d = g.proxy.fleet_store.backups
    return sorted(d.iterdir()) if d.exists() else []


def test_both_folders_are_written_backed_up_and_on_the_board(gateway):  # noqa: F811
    g = gateway()
    before = _backups(g)
    status, body = g.call("POST", "/lb/boxes/node-1/storage", {"models": "/data/models", "images": "~/images"})
    assert status == 200, body
    assert body == {"box": "node-1", "storage": {"models": "/data/models", "images": "~/images"}}
    assert g.fleet()["boxes"]["node-1"]["storage"] == {"models": "/data/models", "images": "~/images"}
    assert len(_backups(g)) == len(before) + 1, "a dated backup of the old file, as every board change"
    _, board = g.call("GET", "/lb/board")
    n1 = next(b for gr in board["groups"] for b in gr["boxes"] if b["name"] == "node-1")
    assert n1["storage"] == {"models": "/data/models", "images": "~/images"}, "taken live: the board reads it at once"


def test_one_folder_changes_the_other_stays(gateway):  # noqa: F811
    g = gateway()
    assert g.call("POST", "/lb/boxes/node-1/storage", {"models": "/data/models", "images": "/data/images"})[0] == 200
    status, body = g.call("POST", "/lb/boxes/node-1/storage", {"images": "/srv/images"})
    assert status == 200, body
    assert g.fleet()["boxes"]["node-1"]["storage"] == {"models": "/data/models", "images": "/srv/images"}


def test_a_refused_folder_changes_nothing_and_says_why(gateway):  # noqa: F811
    g = gateway()
    text = (g.tmp_path / "fleet.yml").read_text()
    before = _backups(g)
    status, body = g.call("POST", "/lb/boxes/node-1/storage", {"models": "relative/dir", "images": "/data/images"})
    assert status == 409, body
    assert "node-1.storage.models" in body["error"]["message"] and "unchanged" in body["error"]["message"]
    assert "storage" not in g.fleet()["boxes"]["gateway"], "the fixture's gateway box has no folders"
    status, body = g.call("POST", "/lb/boxes/gateway/storage", {"models": "/data/models"})
    assert status == 409 and "images" in body["error"]["message"], "a box with no folders yet needs both"
    assert (g.tmp_path / "fleet.yml").read_text() == text and _backups(g) == before, "nothing written"


def test_the_route_refuses_what_is_not_a_folder_write(gateway):  # noqa: F811
    g = gateway()
    assert g.call("POST", "/lb/boxes/nope/storage", {"models": "/m", "images": "/i"})[0] == 404
    status, body = g.call("POST", "/lb/boxes/node-1/storage", {"models": "/m", "label": "x"})
    assert status == 400 and "label" in body["error"]["message"]
    assert g.call("POST", "/lb/boxes/node-1/storage", {})[0] == 400, "name a folder to change"
    assert g.call("POST", "/lb/boxes/node-1/storage", {"models": 7})[0] == 400
    assert g.call("POST", "/lb/boxes/node-1/storage", {"models": "/m"}, ctype="text/plain")[0] == 415
    assert g.call("GET", "/lb/boxes/node-1/storage")[0] == 405
    status, body = g.call("POST", "/lb/boxes/node-1/label", {"label": "x"})
    assert status == 405 and body["error"]["type"] == "method_not_allowed", \
        "only the folders are written here: any other path under a box keeps the LB's answer to an unknown write"


def test_a_hand_edit_of_the_other_folder_survives_a_one_folder_write(gateway):  # noqa: F811
    """The folder a write does not name is taken from the fleet file AS ADOPTED under the writer's lock, never from the
    gateway's in-memory fleet: a hand edit on disk not yet reloaded (or a concurrent write) is kept, not reverted."""
    g = gateway()
    assert g.call("POST", "/lb/boxes/node-1/storage", {"models": "/data/models", "images": "/data/images"})[0] == 200
    p = g.tmp_path / "fleet.yml"
    text = p.read_text().replace("images: /data/images", "images: /hand/images")
    assert text != p.read_text()
    p.write_text(text)                                   # the operator's hand edit, adopted by the next write
    status, body = g.call("POST", "/lb/boxes/node-1/storage", {"models": "/srv/models"})
    assert status == 200, body
    assert g.fleet()["boxes"]["node-1"]["storage"] == {"models": "/srv/models", "images": "/hand/images"}
    assert body["storage"] == {"models": "/srv/models", "images": "/hand/images"}
