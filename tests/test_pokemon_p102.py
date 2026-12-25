"""Check probe isolation, paired inference, and the public P102 scores."""

import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from pokemon import p102, p102_report
from pokemon.p101_play import Judge
from pokemon.p104_family import paired_runs
from pokemon.stat_goals import STATS
from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT


def context():
    team = p102.field()[0]["team"]
    return dict(
        team=team,
        slot=1,
        i=0,
        random=dict.fromkeys(STATS, 12),
        game=dict(seed="original", aiSeed=13),
    )


def test_only_the_designated_genes_change_and_followups_share_luck():
    row = context()
    original = deepcopy(row)
    games, grid, donors = p102.jobs(row)
    m = row["team"][1]
    for mode, levels in p102.LEVELS.items():
        for k in STATS:
            indices = grid[mode][k]
            if not indices:
                assert mode == "transfer" and donors[k] is None
                assert m["evs"][k] > 191 or all(x == k or v < 64 for x, v in m["evs"].items())
                continue
            assert len(indices) == (len(levels) or 2)
            for j, i in enumerate(indices):
                team = games[i]["team"]
                assert team[0] == row["team"][0] and team[2] == row["team"][2]
                actual = team[1]
                assert dict(actual, ivs=m["ivs"], evs=m["evs"]) == m
                ivs, evs = actual["ivs"], actual["evs"]
                assert (
                    max(evs.values()) <= 255 and min(evs.values()) >= 0 and sum(evs.values()) <= 510
                )
                if mode in p102.IVS:
                    assert ivs[k] == j and evs == m["evs"]
                    expected = {"zero": 0, "middle": 15, "max": 31, "random": 12}
                    for other in STATS:
                        if other != k:
                            assert ivs[other] == expected.get(mode, m["ivs"][other])
                else:
                    assert ivs == m["ivs"]
                    if mode == "training":
                        assert evs[k] == sum(evs.values()) == levels[j]
                    elif mode == "room":
                        assert evs[k] == (
                            min(255, 510 - sum(v for s, v in m["evs"].items() if s != k))
                            if j
                            else 0
                        )
                    else:
                        assert sum(evs.values()) == sum(m["evs"].values())
                        assert evs[k] == m["evs"][k] + j * 64
                        assert evs[donors[k]] == m["evs"][donors[k]] - j * 64
    assert original == row
    idx = grid["original"]["spe"][0]
    results = "0" * idx + "1" + "0" * (len(games) - idx - 1)
    further, pairs = p102.probe(row, grid, results)
    assert ("original", "spe") in pairs and len(further) == 64 * len(pairs)
    for a, b in zip(further[::2], further[1::2], strict=True):
        assert a["seed"] == b["seed"] and a["aiSeed"] == b["aiSeed"]
    assert len({g["seed"] for g in further}) == len(further) // 2


def test_transfer_tie_and_no_room_are_distinct():
    row = context()
    m = row["team"][1]
    m["evs"] = dict(zip(STATS, [255, 255, 0, 0, 0, 0], strict=True))
    donor, pairs = p102.variants(row, "transfer", "spe")
    assert donor == "hp" and pairs[-1][1]["hp"] == 191
    assert p102.variants(row, "transfer", "atk") == (None, [])
    assert p102.variants(row, "room", "def")[1][0] == p102.variants(row, "room", "def")[1][-1]
    assert p102_report.estimate([1] * 5)["interval"] == [100, 100]
    assert p102_report.estimate([0, 1, -1, 0])["net"] == 0


def test_published_curves_counts_and_genome_layout():
    data = json.loads((p102_report.RESULTS / "p102.json").read_bytes())
    assert len(data["rows"]) == data["n"] == 256
    rebuilt = p102_report.summarize(data["rows"])
    assert all(data[k] == v for k, v in rebuilt.items())
    assert p102_report.article(data) == (p102_report.RESULTS / "p102.md").read_text()
    for mode, panel in data["panels"].items():
        for k, p in panel.items():
            bits = [row["results"][mode][k] for row in data["rows"] if row["results"][mode][k]]
            assert len(bits) == p["n"]
            assert p["wins"] == [col.count("1") for col in zip(*bits, strict=True)]
            assert p["gain"] - p["loss"] == p["high"] - p["low"]
            if mode == "training":
                assert all(sample[-1] == sample[-2] for sample in bits)
                assert p["neutral_flips"] == 0
    for r in data["rows"]:
        for mode, checks in r["checks"].items():
            for k, c in checks.items():
                s = r["results"][mode][k]
                assert s[0] + s[-1] == "10"
                assert len(c["paired"]) == 64
                assert c["low"] == c["paired"][::2].count("1")
                assert c["high"] == c["paired"][1::2].count("1")


def test_inheritance_intervals_keep_complete_pairs_and_match_archive():
    def read(name):
        return json.loads((p102_report.RESULTS / name).read_bytes())

    fam = read("p104-family.json")
    labels = read("p104.json")
    for number in (103, 104):
        assert fam["intervals"][str(number)] == paired_runs(read(f"p{number}.json"), number)
    for r, trial in zip(fam["rows"], labels["rows"], strict=True):
        assert (r["run"], r["arm"]) == (trial["run"], trial["arm"])
        for e in trial["choices"]:
            if e["accepted"]:
                assert r["entries"][e["child"]]["parents"] == [e["chooser"], e["selected"]]


@pytest.mark.skipif(not os.getenv("P102_ARCHIVE"), reason="Local P102 dataset")
def test_raw_checkpoints_and_independent_showdown_path():
    archive = Path(os.environ["P102_ARCHIVE"])
    data = p102_report.report(archive, EMERALD_ROOT.parent)
    assert data == json.loads((p102_report.RESULTS / "p102.json").read_bytes())
    slots = p102.field()
    tower = p102.Streak(EMERALD_ROOT)
    worker = Judge(SHOWDOWN_ROOT.parents[2], slots[0]["team"])
    try:
        for i in range(0, p102.N, 16):
            r = p102.case(i, slots, tower)
            k = STATS[(i // 16) % 6]
            _, pairs = p102.variants(r, "original", k)
            for j in (0, 31):
                team = p102.game_for(r, pairs[j])["team"]
                actual = worker.battle(team, r["game"], "local:p70")
                assert int(actual["winner"] == "p1" and not actual["capped"]) == int(
                    data["rows"][i]["results"]["original"][k][j]
                )
    finally:
        worker.close()


def test_caps_are_not_counted_as_wins_or_treated_as_known_losses():
    row = context()
    row["game"].update(rival=[dict(species="Pikachu")], trainer=1)
    games, grid, _ = p102.jobs(row)
    flat = "C" * len(games)
    decoded = p102_report.decode(row, {"result": flat, "follow": ""})
    assert decoded["caps"] == len(games)
    assert decoded["endpoints"]["original"]["hp"] == "CC"
    details = json.loads((p102_report.RESULTS / "width.json").read_bytes())["details"]
    p = p102_report.analyze([decoded, decoded], "original", "hp", details)
    assert p["bounds"] == [-100, 100] and p["net"] == 0
    with pytest.raises(ValueError, match="Invalid battle"):
        p102_report.decode(row, {"result": flat[:-1], "follow": ""})


def test_matchup_reports_keep_both_forms_of_uncertainty():
    for n in [103, 104]:
        payload = json.loads((p102_report.RESULTS / f"p{n}.json").read_bytes())
        interval = paired_runs(payload, n)
        assert interval[0] <= payload["primary"]["mean"] <= interval[1]
        payload["rows"][0]["streaks"].pop()
        with pytest.raises(ValueError, match="Attempt count"):
            paired_runs(payload, n)
