"""`files` IN A MODEL SOURCE: a repository that publishes several checkpoints side by side (one GGUF per quant) names the
one a model is. The library row's `sources.weights.files` lists the paths; the fetch (lb/cluster/fetch-checkpoint
`--file`) downloads, hashes, pushes and stamps only those, the stamp says `only`, and a store folder holding the same
revision with other files is FOREIGN to the gateway — never present, never fetched over. A source with no `files` is
the whole repository, exactly as before."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from vllm_lb import inventory, provision
from vllm_lb.catalog import ModelSource

REV = "0123456789abcdef0123456789abcdef01234567"
RAW = {"hub": "huggingface", "repo": "org/Many-GGUF", "revision": REV, "gated": False}


def parse(**extra) -> ModelSource:
    return ModelSource.parse({**RAW, **extra}, "row.sources.weights")


def test_a_source_with_no_files_is_the_whole_repository():
    s = parse()
    assert s.files is None and s.key == f"org/Many-GGUF@{REV}"


def test_files_are_the_paths_the_source_names_sorted():
    assert parse(files=["b/y.gguf", "a.gguf"]).files == ("a.gguf", "b/y.gguf")


@pytest.mark.parametrize("bad, why", [
    ([], "at least one"), ("a.gguf", "a list"), (["a.gguf", "a.gguf"], "twice"), (["../a.gguf"], "plain segments"),
    (["/etc/passwd"], "plain segments"), ([3], "plain segments"), (["a b.gguf"], "plain segments"),
    ([".verified"], "reserved"), ([".hf-manifest.json"], "reserved")])
def test_a_files_list_that_is_not_plain_paths_is_refused(bad, why):
    with pytest.raises(ValueError, match=why):
        parse(files=bad)


def test_a_unknown_key_is_still_refused():
    with pytest.raises(ValueError, match="unknown"):
        parse(file=["a.gguf"])


def test_the_store_item_expects_its_files_in_the_stamp_and_a_whole_source_expects_none():
    whole, some = inventory.model_item(parse()), inventory.model_item(parse(files=["b.gguf", "a.gguf"]))
    assert dict(whole.expect) == {"repo": "org/Many-GGUF", "revision": REV, "only": None}
    assert dict(some.expect) == {"repo": "org/Many-GGUF", "revision": REV, "only": ["a.gguf", "b.gguf"]}
    assert whole.rel == some.rel, "one folder: the same revision's standard path"


def test_a_stamp_holding_other_files_is_not_the_one_wanted_and_names_both():
    some = inventory.model_item(parse(files=["a.gguf"]))
    held = lambda **s: json.dumps({"repo": "org/Many-GGUF", "revision": REV, **s})   # noqa: E731
    assert inventory.marker_problem(held(only=["a.gguf"]), dict(some.expect)) == ""
    assert "only" in inventory.marker_problem(held(only=["b.gguf"]), dict(some.expect))
    assert "only" in inventory.marker_problem(held(), dict(some.expect)), "a whole folder is not a subset"
    whole = inventory.model_item(parse())
    assert inventory.marker_problem(held(), dict(whole.expect)) == ""
    assert "only" in inventory.marker_problem(held(only=["a.gguf"]), dict(whole.expect)), "a subset is not the whole"


class Recorded:
    """A Job that records the argv each fetch-checkpoint run is given."""

    def __init__(self):
        self.argv: list[list[str]] = []
        self.stdin: list = []
        self.p = SimpleNamespace(
            script=provision.FETCH_SCRIPT, cfg=lambda: SimpleNamespace(
                models_dir="/tmp", hf_endpoint="http://hub.invalid", hf_token_file=""),
            remote=None, fleet=lambda: SimpleNamespace(boxes={"b": SimpleNamespace(ssh="ssh-words")}))

    def say(self, *a, **k):
        pass

    def stream(self, argv, stdin, env, phase):
        self.argv.append(list(argv))
        self.stdin.append(stdin)
        return {"manifest": []}


def _files_words(argv: list[str]) -> list[str]:
    return [argv[i + 1] for i, w in enumerate(argv) if w == "--file"]


def test_the_download_and_the_manifest_ask_for_the_files_and_a_whole_source_asks_for_none(monkeypatch, tmp_path):
    monkeypatch.setattr(provision.os.path, "isdir", lambda p: True)
    step = provision.ModelStep.__new__(provision.ModelStep)
    job = Recorded()
    step._download(job, provision.Item("weights", parse(files=["b.gguf", "a.gguf"])), "rel")
    assert _files_words(job.argv[-1]) == ["a.gguf", "b.gguf"]
    step._download(job, provision.Item("weights", parse()), "rel")
    assert "--file" not in job.argv[-1]


def test_the_verify_in_place_asks_for_the_manifest_of_the_files_and_tells_the_box_which(monkeypatch):
    step = provision.ModelStep.__new__(provision.ModelStep)
    job = Recorded()
    monkeypatch.setattr(provision, "box_argv", lambda remote, ssh, command: ["ssh", command])
    step._verify(job, "b", "/store/x", provision.Item("weights", parse(files=["a.gguf"])))
    manifest_run, box_run = job.argv
    assert manifest_run[manifest_run.index("manifest")] == "manifest" and _files_words(manifest_run) == ["a.gguf"]
    assert " --file a.gguf" in box_run[1] and "--verify-only" in box_run[1]
