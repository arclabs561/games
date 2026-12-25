"""Check P98 mathematical counts and the public archive without a private run folder."""

import json
from collections import Counter
from copy import deepcopy
from statistics import mean

import pytest

from pokemon.ev_neighbors import next_stats
from pokemon.p69_analysis import verify_team
from pokemon.p98 import ARMS, ATTEMPTS, BUDGET, RUNS, WIDTH
from pokemon.p98_report import RESULTS, SIZE, article, contrast, coverage, spaces, stats


def test_combinatorial_counts_by_independent_integer_convolution():
    # Each entry counts assignments with that exact total after adding one stat.
    for cap, total, key in ((255, 510, "ev_vectors"), (63, 127, "effective_ev_vectors")):
        ways = [1] + [0] * total
        for _ in range(6):
            ways = [sum(ways[max(0, n - cap) : n + 1]) for n in range(total + 1)]
        assert sum(ways) == spaces(209)[key]
    assert spaces(209)["ordered_lineups"] == 8_998_704
    assert spaces(209)["iv_vectors"] == 1_073_741_824


def test_counts_separate_repeated_teams_from_stat_changes():
    finalist = json.loads((RESULTS / "p76.json").read_bytes())["finalists"][0]
    details = json.loads((RESULTS / "width.json").read_bytes())["details"]
    a, b, c = [deepcopy(finalist) for _ in range(3)]
    a.update(op="draw")
    for x in (b, c):
        x.update(op="ev_local", parents=[0, 0], inherited=[[0] * 4] * 3, slot=0)
    # Change an EV within one quotient band, then across a stat threshold.
    for x, delta in [(b, 1), (c, 16)]:
        m = x["team"][0]
        m["evs"] = {k: 0 for k in m["evs"]}
        m["evs"]["atk"] = delta
        x["stats"][0] = stats(m, details, m["evs"])
    a["team"][0]["evs"] = dict.fromkeys(a["team"][0]["evs"], 0)
    a["stats"][0] = stats(a["team"][0], details, a["team"][0]["evs"])
    data = coverage([[a, b, c], [a]], details)
    assert (data["entries"], data["distinct"], data["ordered"]) == (4, 3, 1)
    assert data["local_stat_changes"] == 1 and data["local_edits"] == 2
    assert data["per_species"][a["team"][0]["species"]]["evs"] == 3


def test_paired_interval_keeps_constant_difference():
    d = contrast([[2] * ATTEMPTS for _ in range(RUNS)])
    assert d["advance"] and d["interval"] == [2, 2] and d["sd"] == 0
    with pytest.raises(ValueError, match="Unpaired"):
        contrast([[1, 2, 3]])


def test_exact_thresholds_preserve_other_stats_and_respect_total():
    details = json.loads((RESULTS / "width.json").read_bytes())["details"]
    for name in ("Rhydon", "Metagross", "Shedinja"):
        for nature in ("Adamant", "Timid", "Hardy"):
            m = dict(
                species=name,
                nature=nature,
                level=50,
                ivs=dict.fromkeys(("hp", "atk", "def", "spa", "spd", "spe"), 17),
                evs=dict(hp=255, atk=53, **{"def": 99}, spa=11, spd=0, spe=92),
            )
            original = stats(m, details, m["evs"])
            plan = next_stats(m, details[name]["base"])
            assert plan["unused"] == 0
            assert plan["recoverable"] == 510 - sum(plan["minimum"].values())
            assert stats(m, details, plan["minimum"]) == original
            assert plan["choices"]
            for stat, option in plan["choices"].items():
                assert sum(option["evs"].values()) <= 510
                assert stats(m, details, option["evs"]) == {**original, stat: option["value"]}
                assert option["value"] > original[stat]
                cheaper = {**option["evs"], stat: option["cost"] - 1}
                assert stats(m, details, cheaper)[stat] == original[stat]
            if name == "Shedinja":
                assert "hp" not in plan["choices"] and plan["minimum"]["hp"] == 0


def test_published_trial_covers_starts_and_held_out_scores():
    data = json.loads((RESULTS / "p98.json").read_bytes())
    assert article(data) == (RESULTS / "p98.md").read_text()
    assert data["totals"]["requested"] == BUDGET
    assert data["totals"]["starts"] <= BUDGET
    assert len(data["schedules"]) == RUNS * 5 + 1
    assert data["panel"] == data["schedules"]["P98-test"]
    details = json.loads((RESULTS / "width.json").read_bytes())["details"]
    assert data["spaces"] == spaces(len(details))
    ds = []
    for i in range(1, RUNS + 1):
        rows = [r for r in data["rows"] if r["run"] == i]
        assert [r["arm"] for r in rows] == ["start"] * WIDTH + list(ARMS)
        assert [r["id"] for r in rows[:WIDTH]] == list(range(1, WIDTH + 1))
        for r in rows:
            verify_team(r["team"], r["stats"])
            assert r["training"] == [
                next_stats(m, details[m["species"]]["base"]) for m in r["team"]
            ]
            assert all(
                s == stats(m, details, m["evs"]) for s, m in zip(r["stats"], r["team"], strict=True)
            )
            assert len(r["test"]) == ATTEMPTS and r["mean"] == mean(r["test"])
        ds.append([x - y for x, y in zip(rows[-1]["test"], rows[-2]["test"], strict=True)])
    assert data["summary"]["gap"] == contrast(ds)
    for arm in ("start", *ARMS):
        rows = [r for r in data["rows"] if r["arm"] == arm]
        assert mean(r["mean"] for r in rows) == pytest.approx(data["summary"][arm]["mean"])
        assert Counter(r["origin"] for r in rows) == data["summary"][arm]["origins"]
    for a in data["coverage"].values():
        assert sum(a["operations"].values()) == a["entries"] == RUNS * SIZE
        assert sum(a["appearances"].values()) == 3 * a["entries"]
        assert a["ordered"] <= a["distinct"] <= a["entries"]
        for key, count in a["species_trait"].items():
            assert count == sum(x[key] for x in a["per_species"].values())
