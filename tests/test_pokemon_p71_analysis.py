import copy

import pytest

from pokemon.p71_analysis import contrast, validate_row

STATS = ("hp", "atk", "def", "spa", "spd", "spe")


def fixture():
    team = [
        dict(
            species=n,
            level=50,
            gender="M",
            ability="Pressure",
            nature="Hardy",
            item="",
            happiness=255,
            moves=["Tackle"],
            ivs=dict.fromkeys(STATS, 15),
            evs=dict.fromkeys(STATS, 0),
        )
        for n in ("A", "B", "C")
    ]
    stats = [dict.fromkeys(STATS, 50) for _ in team]
    builds: list[dict] = [
        dict(
            team=team, stats=stats, op="preset", parents=[], inherited=None, slot=None, rank=[0, 0]
        )
    ]

    def add(parents, mask):
        i = len(builds)
        t = copy.deepcopy(builds[parents[0]]["team"])
        t[2]["evs"]["hp"] = i
        builds.append(
            dict(
                team=t,
                stats=copy.deepcopy(stats),
                op="training",
                parents=parents,
                inherited=mask,
                slot=2,
                rank=[i, i],
            )
        )
        return i

    for _ in range(3):
        add([0], None)
    pops = {a: [list(range(4))] for a in ("evolved", "random")}
    for _ in range(3):
        for a in pops:
            parents = sorted(pops[a][-1], reverse=True)[:2]
            kids = [
                add(parents, [[0] * 4, [1] * 4, [0] * 4]) if a == "evolved" else add([0], None)
                for _ in range(3)
            ]
            pops[a].append([parents[0], *kids])
    candidates = {a: [0, *sorted(set(sum(pops[a], [])) - {0}, reverse=True)[:2]] for a in pops}
    select = {str(i): [0] * 3 for ids in candidates.values() for i in ids}
    row: dict = dict(
        i=0,
        builds=builds,
        populations=pops,
        select=select,
        winners=dict(evolved=0, random=0),
        test={"0": [10] * 12},
    )

    panels: dict[str, list[list[int]]] = {"round-0": [b["rank"] for b in builds[:4]]}
    for g in range(1, 4):
        panels[f"round-{g}"] = [builds[i]["rank"] for a in pops for i in pops[a][g][1:]]
    panels.update(select=list(select.values()), test=list(row["test"].values()))
    row["counts"] = {
        k: dict(starts=sum(map(len, v)), games=sum(min(70, x + 1) for a in v for x in a), caps=0)
        for k, v in panels.items()
    }
    return row


def test_ancestry_and_preset_tie():
    row = fixture()
    assert validate_row(row) == ("A", "B", "C")
    row["winners"]["evolved"] = 18
    with pytest.raises(ValueError, match="winner"):
        validate_row(row)


def test_unrecorded_edit_rejected():
    row = fixture()
    row["builds"][4]["team"][0]["ivs"]["atk"] = 16
    with pytest.raises(ValueError, match="mutation"):
        validate_row(row)


def test_extra_test_score_rejected():
    row = fixture()
    row["test"]["1"] = [5] * 12
    with pytest.raises(ValueError, match="Confirmation"):
        validate_row(row)


def test_advance_is_strict_and_null_interval():
    assert not contrast([0.5] * 12)["advance"]
    assert contrast([1] * 12)["advance"]
    assert contrast([0] * 12)["p"] == 1
    assert contrast([0] * 12)["interval"] == [0, 0]


def test_archive_matches_ancestry_and_all_paired_streaks():
    from pokemon.overnight import HERE
    from pokemon.p53_report import read
    from pokemon.p71_analysis import summarize
    from pokemon.p71_builds import friendship, winners

    result = read(HERE / "results/p71.json")
    assert result["summary"] == summarize(result["rows"])
    assert result["summary"]["counts"]["actual_starts"] == result["starts"]
    assert all(winners(r) == r["winners"] for r in result["rows"])
    assert friendship(["Frustration"]) == 0
    assert friendship(["Return"]) == friendship(["Return", "Frustration"]) == 255
