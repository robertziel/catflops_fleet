"""A PREFILL BUDGET THE ENGINE REFUSES IS NOT SENT.

TensorFold chooses its own prompt chunk (`catalog.ENGINE_REFUSES[tensorfold]['max_num_batched_tokens']`): no CLI of it
takes a budget. Until 2026-12-03 a server whose every row runs TensorFold still had to state `max_num_batched_tokens` in the
fleet file — a number nothing reads, which the operator had to invent — and `cluster_run.tp_rank_env` refused to build
its executor without one. A null knob is one the engine refuses: it is not sent, rather than missing
(the recipe design: "Settings: one source per target").

Pinned here, on the LB side:
  * a declared ssh server whose offered rows (`choices`) ALL run an engine that refuses the budget states none — its
    fleet key is REFUSED with the engine's own reason (one place: the engine), and tp_rank_env sends no
    CLUSTER_MAX_NUM_BATCHED_TOKENS and raises nothing;
  * a server that may run vLLM or SGLang (any row of those, or no `choices` at all = every row) keeps the key REQUIRED,
    and tp_rank_env with none still raises naming it — exactly as before.
tp-rank's own side (check_launch_settings skips the budget for such an engine) is pinned in tests/test_tp_rank.py.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from tests.fleet_files import PAIR, write
from vllm_lb.catalog import ENGINE_REFUSES
from vllm_lb.config import Config
from tests.wiring import WIRING

#: Two cluster rows of the shipped catalog that run TensorFold, and one that runs vLLM (lb/fleet.example.yml's library).
TENSORFOLD_ROWS = ("qwen3.8-flash-next-tensorfold-nvfp4", "qwen3.8-flash-next-tensorfold-mlx-mtp")
VLLM_ROW = "qwen3.8-flash-next-hibrid48"
BUDGET_LINE = "    max_num_batched_tokens: 8192\n"


def _fleet(tmp_path, *, choices: tuple[str, ...] | None, budget: bool) -> str:
    text = PAIR if budget else PAIR.replace(BUDGET_LINE, "")
    assert budget or BUDGET_LINE not in text
    if choices is not None:
        text = text.replace("    control: ssh\n", f"    control: ssh\n    choices: [{', '.join(choices)}]\n", 1)
    return write(tmp_path, text)


def _cfg(tmp_path, **kw) -> Config:
    return Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5", "LB_FLEET": _fleet(tmp_path, **kw)})


def test_the_engine_tensorfold_refuses_the_budget_in_the_catalog():
    """The one place the rule lives: the catalog's refusal, read by both the fleet loader and tp_rank_env."""
    assert "max_num_batched_tokens" in ENGINE_REFUSES["tensorfold"]
    assert "max_num_batched_tokens" not in ENGINE_REFUSES["vllm"]
    assert "max_num_batched_tokens" not in ENGINE_REFUSES["sglang"]


def test_a_tensorfold_server_states_no_budget_and_its_env_carries_none(tmp_path):
    from vllm_lb.cluster_run import tp_rank_env
    cfg = _cfg(tmp_path, choices=TENSORFOLD_ROWS, budget=False)
    assert cfg.fleet.servers["pair"].max_num_batched_tokens is None
    assert cfg.clusters[0].max_num_batched_tokens is None
    env = tp_rank_env(cfg)                                          # no raise
    assert "CLUSTER_MAX_NUM_BATCHED_TOKENS" not in env
    assert env["CLUSTER_IFACE"] == "bond0", "the rest of the env is unchanged"


def test_a_tensorfold_servers_budget_key_is_refused_with_the_engines_reason(tmp_path):
    """One place: the engine chooses its chunk, so a fleet number for it would be a second definition nobody reads."""
    with pytest.raises(ValueError) as e:
        _cfg(tmp_path, choices=TENSORFOLD_ROWS, budget=True)
    msg = str(e.value)
    assert "servers.pair.max_num_batched_tokens" in msg, msg
    assert ENGINE_REFUSES["tensorfold"]["max_num_batched_tokens"] in msg, msg


def test_a_server_that_may_run_vllm_still_requires_the_budget(tmp_path):
    """A row of vLLM among its choices — or no choices at all (every row) — needs the fleet's budget, as before."""
    for choices in ((VLLM_ROW,), (VLLM_ROW, TENSORFOLD_ROWS[0]), None):
        with pytest.raises(ValueError, match=r"max_num_batched_tokens"):
            _cfg(tmp_path, choices=choices, budget=False)
        cfg = _cfg(tmp_path, choices=choices, budget=True)
        assert cfg.fleet.servers["pair"].max_num_batched_tokens == 8192, choices


def test_tp_rank_env_for_a_vllm_server_with_no_budget_raises_naming_the_key(tmp_path):
    from vllm_lb.cluster_run import tp_rank_env
    cfg = _cfg(tmp_path, choices=(VLLM_ROW,), budget=True)
    assert tp_rank_env(cfg)["CLUSTER_MAX_NUM_BATCHED_TOKENS"] == "8192"
    broken = replace(cfg, clusters=(replace(cfg.clusters[0], max_num_batched_tokens=None),),
                     cluster_max_num_batched_tokens=None)
    with pytest.raises(ValueError, match=r"servers\.pair\.max_num_batched_tokens"):
        tp_rank_env(broken)


def test_a_mixed_server_still_sends_its_budget_to_every_launch(tmp_path):
    """A server offering vLLM AND TensorFold rows sends the budget on every call; a TensorFold launch ignores it
    (tp-rank's tensorfold_cmd takes no budget) and records none (`cluster_exec.resolved_launch`)."""
    from vllm_lb.cluster_run import tp_rank_env
    cfg = _cfg(tmp_path, choices=(VLLM_ROW, TENSORFOLD_ROWS[0]), budget=True)
    assert tp_rank_env(cfg)["CLUSTER_MAX_NUM_BATCHED_TOKENS"] == "8192"
