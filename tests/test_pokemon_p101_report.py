"""Recount the published P101 comparisons from individual battles and round scores."""

import json
from statistics import mean

import pytest

from pokemon.p101 import ARMS, PLAYERS, RUNS
from pokemon.p101_report import RESULTS, article, diagnostics, summarize


def test_equal_weight_for_each_group_and_no_partial_or_duplicate_runs():
    rows: list[dict] = [
        dict(
            run=run,
            arm=arm,
            test=dict(search=[0, 70] if arm == "refined" else [0, 0], p70=[0, 0]),
            selection=dict(chosen=0, wins=[1, 1]),
        )
        for run in range(1, RUNS + 1)
        for arm in ARMS
    ]
    result = summarize(rows)
    assert result["gap"]["interval"] == [35, 35]
    assert result["gap"]["advance"]
    assert result["player"]["mean"] == pytest.approx(35 / 3)
    rows[2]["test"]["search"] = [0, 0]
    assert summarize(rows)["gap"]["by_run"] == [0] + [35] * 7
    for bad in (rows[:-1], [*rows[:-1], rows[0]]):
        with pytest.raises(ValueError, match="Incomplete"):
            summarize(bad)
    rows[0]["test"]["p70"] = [12]
    with pytest.raises(ValueError, match="streak"):
        summarize(rows)


def test_finalists_scores_retests_and_genomes_agree_with_published_report():
    data = json.loads((RESULTS / "p101.json").read_bytes())
    rows = data["rows"]
    assert data["summary"] == summarize(rows)
    assert data["diagnostics"] == diagnostics(rows)
    for arm, stats in data["diagnostics"].items():
        scores = [
            mean(pair[:2]) for r in rows if r["arm"] == arm for pair in r["rounds"][-1]["attempts"]
        ]
        assert len(scores) == sum(stats["practice_bins"]) == 128
        for i in range(7):
            assert stats["practice_bins"][i] == sum(min(score // 5, 6) == i for score in scores)
    assert article(data) == (RESULTS / "p101.md").read_text()
    assert data["counts"]["requested"] == 4608
    for row in rows:
        entries = row["entries"]
        assert len(entries) == 61
        selection = row["selection"]
        assert selection["wins"] == [sum(v) for v in selection["outcomes"]]
        assert selection["chosen"] == int(selection["wins"][1] > selection["wins"][0])
        assert row["team"] == selection["teams"][selection["chosen"]]
        assert sum(selection["rank_scores"][0]) >= sum(selection["rank_scores"][1])
        for player in PLAYERS:
            for attempt, streak in zip(row["final"][player], row["test"][player], strict=True):
                assert streak == sum(b["winner"] == "p1" and not b["capped"] for b in attempt)
                assert len(attempt) == min(streak + 1, 70)
        prior = None
        for stage in row["rounds"]:
            ids = stage["ranked"]
            assert len(set(ids)) == 16 and (prior is None or prior in ids)
            attempts = stage["attempts"]
            first = [sum(x[:2]) for x in attempts]
            assert first == sorted(first, reverse=True)
            assert sum(map(len, attempts)) == 40
            assert all(len(a) == 2 for a in attempts[4:])
            if row["arm"] == "refined":
                assert stage["largest"] <= 3
                assert sorted(map(len, attempts[:4])) == [3, 3, 5, 5]
                assert min(sum(a[:3]) for a in attempts if len(a) == 5) >= max(
                    sum(a) for a in attempts if len(a) == 3
                )
            else:
                assert all(len(a) == 4 for a in attempts[:4])
            place = stage["winner_rank"] - 1
            assert len(attempts[place]) == max(map(len, attempts))
            assert mean(attempts[place]) == max(
                mean(a) for a in attempts if len(a) == len(attempts[place])
            )
            prior = ids[place]
            assert stage["winner"] == [m["species"] for m in entries[prior]["team"]]
    for i in range(0, len(rows), 3):
        group = rows[i : i + 3]
        assert all(r["entries"][:16] == group[0]["entries"][:16] for r in group)

        # Initial rankings may break ties differently. The shared scores must agree.
        def first_scores(r):
            stage = r["rounds"][0]
            return {i: a[:2] for i, a in zip(stage["ranked"], stage["attempts"], strict=True)}

        assert all(first_scores(r) == first_scores(group[0]) for r in group)
