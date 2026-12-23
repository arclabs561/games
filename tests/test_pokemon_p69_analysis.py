import copy

import pytest

from pokemon.p69_analysis import STATS, contrast, identity, summarize, validate_row


def fixture(i=0):
    team: list[dict] = [
        dict(
            species=f"{s}{i}",
            gender="M",
            ability="Ability",
            nature="Hardy",
            item="",
            level=50,
            happiness=255,
            moves=["Tackle", "Rest"],
            ivs=dict.fromkeys(STATS, 15),
            evs=dict.fromkeys(STATS, 0),
        )
        for s in ("A", "B", "C")
    ]
    row: dict = dict(
        i=i,
        builds=[],
        populations={a: [[0, 1, 2, 3]] for a in ("evolved", "random")},
        winners=dict(evolved=0, random=0),
        test=dict(
            founders=[[1] * 8 for _ in range(4)], evolved=[1] * 8, random=[1] * 8, reference=[2] * 8
        ),
    )
    for j in range(22):
        t = copy.deepcopy(team)
        t[0]["evs"]["hp"] = j * 4
        row["builds"].append(
            dict(
                team=t,
                stats=[dict.fromkeys(STATS, 100) for _ in range(3)],
                rank=[1] * 3,
                op="founder" if j < 4 else "random",
                parents=[],
            )
        )
    for g in range(3):
        start = 4 + g * 6
        for arm, offset in [("evolved", 0), ("random", 3)]:
            old = row["populations"][arm][-1]
            parents = sorted(old)[:2]
            ids = list(range(start + offset, start + offset + 3))
            row["populations"][arm].append([0, *ids])
            if arm == "evolved":
                for idx in ids:
                    row["builds"][idx].update(
                        op="training",
                        parents=parents,
                        inherited=[[0] * 4, [1] * 4, [0] * 4],
                        slot=0,
                    )
    return row


def test_identity_ignores_move_order_and_capture_metadata():
    a = fixture()["builds"][0]["team"]
    b = copy.deepcopy(a)
    b[0]["moves"].reverse()
    b[0]["state"] = 123
    assert identity(a) == identity(b)
    b[0]["ivs"]["spe"] += 1
    assert identity(a) != identity(b)


def test_ancestry_and_resource_bounds():
    row = fixture()
    validate_row(row)
    row["builds"][4]["parents"].reverse()
    with pytest.raises(ValueError, match="ancestry"):
        validate_row(row)
    row = fixture()
    row["builds"][4]["team"][1]["nature"] = "Timid"
    with pytest.raises(ValueError, match="Unrecorded"):
        validate_row(row)
    row = fixture()
    row["builds"][0]["team"][0]["evs"] = dict.fromkeys(STATS, 100)
    with pytest.raises(ValueError, match="EV total"):
        validate_row(row)


def test_shared_schedule_contrast_and_full_inventory():
    rows = [fixture(i) for i in range(210)]
    result = summarize(rows)
    assert result["primary"]["mean"] == 0 and result["primary"]["p"] == 1
    assert result["coverage"]["full_builds"] == 4620
    assert result["coverage"]["specimens"] == 13860
    assert result["means"] == dict(evolved=1, random=1, reference=2, founders=1)
    assert contrast([1] * 8)["p"] == 2 / 256
    rows[0]["winners"]["random"] = 7
    with pytest.raises(ValueError, match="winner"):
        summarize(rows)


def test_saved_streaks_reproduce_coverage_and_all_frozen_winners():
    from pokemon.overnight import HERE
    from pokemon.p53_report import read

    data = read(HERE / "results/p69.json")
    assert summarize(data["rows"]) == data["summary"]
    assert data["games"] == sum(
        sum(min(70, w + 1) for b in row["builds"] for w in b["rank"])
        + sum(
            min(70, w + 1)
            for trial in [
                *row["test"]["founders"],
                *(row["test"][k] for k in ("evolved", "random", "reference")),
            ]
            for w in trial
        )
        for row in data["rows"]
    )
    for arm in ["evolved", "random"]:
        c = data["summary"]["coverage"]
        assert [g["cumulative"] for g in c["generations"] if g["arm"] == arm] == [
            840,
            1470,
            2100,
            2730,
        ]
    assert c["full_builds"] == 4620
    assert c["ordered_movesets"] <= c["full_builds"]
