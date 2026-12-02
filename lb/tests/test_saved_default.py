"""THE DEPLOYMENT'S SAVED DEFAULT (saved_default.py): the operator's own setup for a cluster, kept on the
gateway's machine beside its switch, applied to the next start at every gateway boot while the pair is off, and what
the panel's "default" means from then on.

Pinned here: it holds only what a Start could be sent (the switch's own parser and `DesiredStore.check`); it is
written whole or not at all; a file naming a model or a knob this catalog no longer has is REFUSED at load, named in
the view and never applied — no substitute; a boot never touches a pair that is meant to run; clearing it returns the
catalog's default."""
from __future__ import annotations

import json
import os

import pytest

from vllm_lb.cluster import CLASSIC, CLUSTER_MODE, KV_AUTO, DesiredStore
from vllm_lb.saved_default import SAVED_KEYS, SavedDefault, path_for

DENSE, DFLASH = "qwen3.8-27b-nvidia-nvfp4", "qwen3.8-27b-dflash2"


def switch(tmp_path) -> DesiredStore:
    return DesiredStore(str(tmp_path / "state" / "cluster.json"))


def a_setup(**over) -> dict:
    """A whole saved setup, as the panel posts it: the model and every knob the form holds."""
    setup = {"model_choice": DENSE, "uncensored": False, "max_num_seqs": 4, "max_model_len": 131072,
             "max_num_batched_tokens": 16384, "num_speculative_tokens": 3, "ple_replicate": None,
             "kv_cache_memory": 40_000_000_000, "kv_offload_gib": 0, "long_prefill_token_threshold": 0,
             "kv_cache_dtype": None}
    setup.update(over)
    return setup


def test_it_lives_beside_the_switch_one_file_per_cluster(tmp_path):
    assert path_for(str(tmp_path / "cluster.json")) == str(tmp_path / "cluster.default.json")
    assert path_for(str(tmp_path / "clusters" / "node" / "cluster.json")) == str(
        tmp_path / "clusters" / "node" / "cluster.default.json")


def test_nothing_saved_is_no_view_and_nothing_applied(tmp_path):
    saved = SavedDefault(switch(tmp_path))
    assert saved.view() is None
    assert saved.apply_at_boot() == "none saved"


def test_a_save_keeps_every_setting_and_who_and_when(tmp_path):
    saved = SavedDefault(switch(tmp_path))
    view = saved.save(a_setup(), by="admin", now=1000.0)
    assert view == {"settings": a_setup(), "saved_at": 1000.0, "by": "admin", "error": ""}
    assert saved.view() == view
    assert json.load(open(saved.path)) == {"settings": a_setup(), "saved_at": 1000.0, "by": "admin"}


def test_a_save_must_name_the_model_and_every_knob(tmp_path):
    saved = SavedDefault(switch(tmp_path))
    partial = a_setup()
    del partial["max_num_seqs"]
    with pytest.raises(ValueError, match="max_num_seqs"):
        saved.save(partial, by="admin", now=1.0)
    with pytest.raises(ValueError, match="model_choice"):
        saved.save({k: v for k, v in a_setup().items() if k != "model_choice"}, by="admin", now=1.0)
    assert not os.path.exists(saved.path)


def test_a_save_refuses_what_a_start_would_refuse_and_writes_nothing(tmp_path):
    saved = SavedDefault(switch(tmp_path))
    with pytest.raises(ValueError, match="unknown model_choice 'gone-model'"):
        saved.save(a_setup(model_choice="gone-model"), by="admin", now=1.0)
    with pytest.raises(ValueError, match="max_num_seqs"):
        saved.save(a_setup(max_num_seqs=999), by="admin", now=1.0)          # past the model's own limit
    with pytest.raises(ValueError, match="`max_num_batched_tokens` must be an integer"):
        saved.save(a_setup(max_num_batched_tokens="lots"), by="admin", now=1.0)
    assert not os.path.exists(saved.path)


@pytest.mark.parametrize("key", ["max_num_seqs", "max_model_len"])
def test_a_save_refuses_null_for_a_setting_the_switch_always_holds_a_number_for(tmp_path, key):
    """The switch keeps a NUMBER for concurrency and context — the parser leaves a null one out, so a saved null would
    be shown as the default and then lost at the boot, the switch keeping whatever it held.  Refused at
    the save, naming it; nothing is written."""
    saved = SavedDefault(switch(tmp_path))
    with pytest.raises(ValueError, match=f"`{key}`.*number"):
        saved.save(a_setup(**{key: None}), by="admin", now=1.0)
    assert not os.path.exists(saved.path)


def test_a_save_refuses_a_key_no_start_takes(tmp_path):
    saved = SavedDefault(switch(tmp_path))
    with pytest.raises(ValueError, match="unknown setting.*gpu_fan"):
        saved.save(a_setup(gpu_fan=3), by="admin", now=1.0)
    # The estimate is ONE Start's explicit choice (docs/design/engines.md), never a standing default.
    with pytest.raises(ValueError, match="estimated"):
        saved.save(a_setup(estimated=True), by="admin", now=1.0)


def test_the_keys_are_the_switch_settings_a_start_carries():
    assert set(SAVED_KEYS) == set(a_setup())


def write_raw(saved: SavedDefault, doc) -> None:
    os.makedirs(os.path.dirname(saved.path), exist_ok=True)
    with open(saved.path, "w", encoding="utf-8") as fh:
        fh.write(doc if isinstance(doc, str) else json.dumps(doc))


def test_a_file_naming_a_model_the_catalog_no_longer_has_is_refused_at_load_and_named(tmp_path):
    sw = switch(tmp_path)
    saved = SavedDefault(sw)
    write_raw(saved, {"settings": a_setup(model_choice="retired-model"), "saved_at": 5.0, "by": "admin"})
    view = saved.view()
    assert "retired-model" in view["error"] and view["settings"]["model_choice"] == "retired-model"
    before = sw.load()
    assert saved.apply_at_boot().startswith("refused: ")
    assert sw.load() == before                      # never applied, never replaced by a stand-in


def test_a_file_naming_a_knob_this_lb_does_not_take_is_refused_at_load(tmp_path):
    saved = SavedDefault(switch(tmp_path))
    write_raw(saved, {"settings": a_setup(old_knob=1), "saved_at": 5.0, "by": "admin"})
    assert "old_knob" in saved.view()["error"]


@pytest.mark.parametrize("doc", ["{not json", json.dumps([1, 2]), json.dumps({"settings": "x"})])
def test_an_unreadable_file_is_said_never_read_past(tmp_path, doc):
    saved = SavedDefault(switch(tmp_path))
    write_raw(saved, doc)
    view = saved.view()
    assert view["error"] and saved.path in view["error"]


def test_a_boot_with_the_pair_off_stores_the_saved_setup_for_the_next_start(tmp_path):
    sw = switch(tmp_path)
    sw.set(enabled=False, model_choice=DFLASH, max_num_seqs=2)           # the last pick, before the boot
    saved = SavedDefault(sw)
    saved.save(a_setup(kv_cache_memory=KV_AUTO), by="admin", now=1.0)
    assert saved.apply_at_boot() == "applied"
    d = sw.load()
    assert d.mode == CLASSIC                                            # stored, NOT started
    assert (d.model_choice, d.max_num_seqs, d.max_model_len, d.max_num_batched_tokens, d.num_speculative_tokens,
            d.kv_cache_auto, d.uncensored) == (DENSE, 4, 131072, 16384, 3, True, False)


def test_a_boot_never_touches_a_pair_that_is_meant_to_run(tmp_path):
    sw = switch(tmp_path)
    sw.set(enabled=True, model_choice=DFLASH)
    saved = SavedDefault(sw)
    saved.save(a_setup(), by="admin", now=1.0)
    running = sw.load()
    assert running.mode == CLUSTER_MODE
    assert saved.apply_at_boot().startswith("kept: ")
    assert sw.load() == running


def test_clearing_removes_the_file_and_the_view(tmp_path):
    saved = SavedDefault(switch(tmp_path))
    saved.save(a_setup(), by="admin", now=1.0)
    assert saved.clear() is True
    assert saved.view() is None and not os.path.exists(saved.path)
    assert saved.clear() is False                                       # nothing left to clear


# ── the route and the status (proxy) ───────────────────────────────────────────────────────────────────

from tests.test_cluster_api import call, served                     # noqa: E402,F401  (fixture)


def test_the_route_saves_names_who_and_the_status_carries_it(served):           # noqa: F811
    import http.client
    _, proxy = served()
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
    conn.request("POST", "/lb/clusters/pair/default", body=json.dumps({"settings": a_setup()}),
                 headers={"Content-Type": "application/json", "X-Vllm-User": "admin"})
    resp = conn.getresponse()
    body = json.loads(resp.read())
    assert resp.status == 200 and body["saved_default"]["settings"] == a_setup()
    assert body["saved_default"]["by"] == "admin" and body["saved_default"]["error"] == ""
    view = call(proxy, "GET", "/lb/status")[1]["clusters"]["pair"]["saved_default"]
    assert view["settings"] == a_setup()
    # The switch is not touched by a save: it is a default, not a Start and not "save for next start".
    assert not os.path.exists(proxy.cluster_switch.path) or proxy.cluster_switch.load().max_num_seqs != 4


def test_the_route_refuses_what_a_start_would_and_saves_nothing(served):         # noqa: F811
    _, proxy = served()
    status, body = call(proxy, "POST", "/lb/clusters/pair/default", {"settings": a_setup(model_choice="nope")})
    assert status == 400 and body["error"]["type"] == "unknown_model_choice"
    status, body = call(proxy, "POST", "/lb/clusters/pair/default", {"settings": a_setup(max_num_seqs=999)})
    assert status == 409 and body["error"]["type"] == "default_refused" and "max_num_seqs" in body["error"]["message"]
    status, body = call(proxy, "POST", "/lb/clusters/pair/default", {"nothing": 1})
    assert status == 400
    assert call(proxy, "GET", "/lb/status")[1]["clusters"]["pair"]["saved_default"] is None


def test_the_route_clears(served):                                              # noqa: F811
    _, proxy = served()
    assert call(proxy, "POST", "/lb/clusters/pair/default", {"settings": a_setup()})[0] == 200
    status, body = call(proxy, "POST", "/lb/clusters/pair/default/clear", {})
    assert status == 200 and body == {"cleared": True}
    assert call(proxy, "GET", "/lb/status")[1]["clusters"]["pair"]["saved_default"] is None
    assert call(proxy, "POST", "/lb/clusters/pair/default/clear", {}) == (200, {"cleared": False})


def test_the_route_takes_json_only_no_get_and_no_member(served):                 # noqa: F811
    import http.client
    _, proxy = served()
    for headers in ({"Content-Type": "text/plain"},
                    {"Content-Type": "application/json", "X-Vllm-Role": "member", "X-Vllm-Models": "m"}):
        conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
        conn.request("POST", "/lb/clusters/pair/default", body=json.dumps({"settings": a_setup()}), headers=headers)
        assert conn.getresponse().status in (403, 415)
    assert call(proxy, "GET", "/lb/clusters/pair/default")[0] != 200
    assert call(proxy, "POST", "/lb/clusters/nowhere/default", {"settings": a_setup()})[0] == 404
    assert call(proxy, "GET", "/lb/status")[1]["clusters"]["pair"]["saved_default"] is None


def test_a_member_never_reads_the_saved_default():
    from vllm_lb.roles import MEMBER_SERVER_KEYS
    assert "saved_default" not in MEMBER_SERVER_KEYS


def test_the_gateways_boot_applies_each_clusters_own(tmp_path):
    from vllm_lb.saved_default import apply_at_boot
    a = DesiredStore(str(tmp_path / "clusters" / "a" / "cluster.json"))
    b = DesiredStore(str(tmp_path / "clusters" / "b" / "cluster.json"))
    SavedDefault(a).save(a_setup(max_num_seqs=2), by="admin", now=1.0)
    assert apply_at_boot({"a": a, "b": b}) == {"a": "applied", "b": "none saved"}
    assert a.load().max_num_seqs == 2


def test_main_applies_the_saved_defaults_once_the_switches_exist():
    import inspect
    from vllm_lb import __main__ as main
    src = inspect.getsource(main)
    assert "saved_default.apply_at_boot(switches)" in src
    assert src.index("switches = run.boot_switches()") < src.index("saved_default.apply_at_boot(switches)")
