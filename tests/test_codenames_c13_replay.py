"""Reproduce the archived scores before removing guesses the models never made."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from codenames import c4
from codenames import c13_replay as replay
from codenames.game import Board
from codenames.luce import ASSASSIN, NEUTRAL, TEAM


def test_short_reply_stops_before_appended_assassin():
    board = Board(("ant", "bat", "cat", "dog"), (TEAM, ASSASSIN, TEAM, NEUTRAL))
    record = {"usage": {}, "reply": "ant", "finish": "stop"}
    ranked = c4.read_ranking("ant", board.unrevealed())
    found, value = c4.play_turn(board, ranked["ranking"], 2)
    historical = f"{found}/{value:g}"
    assert replay.replay_cell(board, 2, record, historical) == ("1/1", True)
    record["reply"] = "ant, bat"
    assert replay.replay_cell(board, 2, record, historical) == (historical, False)
    with pytest.raises(ValueError, match="padded score"):
        replay.replay_cell(board, 2, record, "2/2")
    record["finish"] = "length"
    assert replay.replay_cell(board, 2, record, historical + "c") == (historical + "c", False)
    with pytest.raises(ValueError, match="padded score"):
        replay.replay_cell(board, 2, record, historical)


def test_unanswered_cells_remain_missing():
    board = Board(("ant", "bat"), (TEAM, ASSASSIN))
    record = {"usage": {}, "reply": "", "finish": "stop"}
    assert replay.replay_cell(board, 1, record, "-empty") == ("-empty", False)
    assert replay.replay_cell(board, 1, None, "-stopped") == ("-stopped", False)
    with pytest.raises(ValueError, match="failure"):
        replay.replay_cell(board, 1, record, "0/0")


def test_shared_boards_and_seeds_cancel_a_paired_nuisance():
    values = {}
    for arm in replay.arms():
        _, kind, *seed = arm.split("|")
        for model in replay.MODELS:
            # Every seed/board moves both trained policies by the same amount.
            nuisance = 100 * np.arange(6) + (int(seed[0]) if seed else 0)
            values[arm, model] = nuisance + (2 if kind == "population" else 0)
    keep = np.array([True, True, False, True, True, True])
    result = replay.primary(values, keep, resamples=100)
    assert result["h_self"]["mean"] == 2
    assert result["h_self"]["ci"] == [2, 2]
    assert result["h_self"]["sd"] == 0
    assert result["h_self"]["n"] == 5
    assert result["h_rule"]["mean"] == 5
    assert result["h_rule"]["ci"][0] < 5 < result["h_rule"]["ci"][1]


def test_record_keeps_cohort_and_identifies_the_changed_contrasts():
    result = json.loads(replay.OUT.read_text())
    assert result["boards_kept"] + result["boards_dropped"] == replay.N
    for model in replay.MODELS:
        assert result["inputs"][model]["calls_sha256"] == replay.CALL_SHA256[model]
        count = result["counts"][model]
        assert count["calls"] == count["distinct_prompts"] + count["retried_prompts"]
        assert count["arm_cells"] == replay.N * len(replay.arms())
        assert 0 < count["changed_arm_cells"] < count["arm_cells"]
    for label in ("historical_primary", "corrected_primary"):
        primary = result[label]
        assert primary["h_self"]["ci"][1] < 0
        assert primary["h_rule"]["ci"][0] > 0
        assert not primary["h_rule"]["inside_margin"]
        assert all(v["n"] == result["boards_kept"] and v["holm_rejects"] for v in primary.values())
    matched = result["exploratory_matched"]
    for h in ("h_self", "h_rule"):
        held = matched["held_out"][h]
        interaction = matched["lm_minus_held_out"][h]
        # Each underlying mean is rounded independently to four decimal places.
        assert interaction["mean"] == pytest.approx(
            result["corrected_primary"][h]["mean"] - held["mean"], abs=0.00015
        )
        for estimate in (held, interaction):
            assert set(estimate) == {"mean", "ci", "n"}
            assert estimate["n"] == result["boards_kept"]
    strict = result["strict_legal_secondary"]
    assert 2 <= strict["boards_kept"] < result["boards_kept"]
    assert all(v["n"] == strict["boards_kept"] for v in strict["corrected"].values())


@pytest.mark.skipif(
    "C13_ARCHIVE_REPO" not in os.environ or "C13_LOGS" not in os.environ,
    reason="needs the archived Git objects and the original model call logs",
)
def test_original_replay_and_corrupted_log(tmp_path):
    repo, logs = Path(os.environ["C13_ARCHIVE_REPO"]), Path(os.environ["C13_LOGS"])
    assert replay.replay(repo, logs) == json.loads(replay.OUT.read_text())
    model = replay.MODELS[0]
    destination = tmp_path / f"test-{model}"
    destination.mkdir()
    (destination / "guesses.txt").write_bytes((logs / f"test-{model}" / "guesses.txt").read_bytes())
    (destination / f"calls-{model}.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="Call log digest"):
        replay.replay(repo, tmp_path)
