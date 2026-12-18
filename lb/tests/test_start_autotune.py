"""A DECISION MODEL'S START IS ONE LONG FLASHINFER AUTOTUNE, AND THE LOG READER MUST SEE IT MOVE.

tests/fixtures/vllm-decision-nvfp4-start-2026-12-17-rank0.log is the head's log of the first start of Nemotron 3.5
Decision 8B (NVFP4) on one GB10, vLLM 0.35.0rc1.dev724 (the pinned image), 2026-12-17: "Initial profiling/warmup run took
359.22 s" — six minutes in which the only output is tqdm's `[AutoTuner]: Tuning fp8_gemm: n/23` bars, one sweep after
another. The reader named the step (AUTOTUNING, from "Autotuning process starts") and then saw NOTHING move for 359 s,
so the gateway's stall clock (cluster_loop._track, which restarts on any change in the `loading` view) ran the whole
time: a start 41 s under the 400 s floor of that step's limit, and a slower box would have been torn down as hung and
relaunched while it was working.

The bars arrive as `docker logs --tail N` hands them over: no docker stamp, a `\\r` between frames, which is not a line end
(a line holds many frames, the last one wins). Each frame is progress, so the view carries it.
"""
from __future__ import annotations

from vllm_lb.cluster_startup import StartupPhase, read_startup

from tests.start_logs import body_lines, grown_to

FIXTURE = "vllm-decision-nvfp4-start-2026-12-17-rank0.log"
LINES = body_lines(FIXTURE)
TUNING = [i for i, line in enumerate(LINES) if "[AutoTuner]: Tuning" in line]


def view(last: int) -> dict:
    got = read_startup(grown_to(LINES, last), now=1.9e9)
    assert got is not None
    return got.view()


def test_the_autotune_step_is_named_before_its_first_bar():
    start = next(i for i, line in enumerate(LINES) if "Autotuning process starts" in line)
    assert view(start)["phase"] == StartupPhase.AUTOTUNING
    assert "tuning" not in view(start)


def test_a_bar_frame_is_the_autotunes_progress_and_names_its_operation():
    got = view(TUNING[1])
    assert got["phase"] == StartupPhase.AUTOTUNING
    assert got["tuning"] == {"op": "fp8_gemm", "completed": 1, "total": 23}


def test_every_new_frame_changes_what_the_reader_says_so_the_stall_clock_moves():
    """Between two reads of a growing log, a new bar frame is a different view; the same frame is the same view."""
    reads = [view(i) for i in TUNING]
    moved = sum(1 for a, b in zip(reads, reads[1:]) if a != b)
    same = sum(1 for a, b in zip(reads, reads[1:]) if a == b)
    assert moved >= len(TUNING) // 2, "the sweeps' frames are read as progress"
    assert same + moved == len(reads) - 1
    for a, b in zip(reads, reads[1:]):
        if a["tuning"] != b["tuning"]:
            assert a != b


def test_carriage_return_frames_in_one_line_the_last_wins():
    text = ("(EngineCore pid=104) INFO 12-17 20:28:23 [kernel_warmup.py:558] Running FlashInfer autotune\n"
            "2026-12-17 20:28:23,013 - INFO - autotuner.py:1260 - flashinfer.jit: [Autotuner]: Autotuning process starts ...\n"
            "[AutoTuner]: Tuning fp8_gemm:   0%|          | 0/23 [00:00<?, ?profile/s]\r"
            "[AutoTuner]: Tuning fp8_gemm:  13%|█▎        | 3/23 [00:00<00:05,  3.51profile/s]\r"
            "[AutoTuner]: Tuning fp8_gemm:  17%|█▋        | 4/23 [00:01<00:05,  3.65profile/s]\n")
    got = read_startup(text, now=1.9e9)
    assert got.view()["tuning"] == {"op": "fp8_gemm", "completed": 4, "total": 23}


def test_the_figure_ends_with_the_step():
    done = next(i for i, line in enumerate(LINES) if "Autotuning process ends" in line)
    got = view(done)
    assert got["phase"] == StartupPhase.AUTOTUNE_DONE and "tuning" not in got
    assert "tuning" not in view(len(LINES) - 1)


def test_a_log_with_no_bar_reads_exactly_as_before():
    text = "".join(f"{line}\n" for line in LINES if "[AutoTuner]: Tuning" not in line)
    assert "tuning" not in read_startup(text, now=1.9e9).view()
