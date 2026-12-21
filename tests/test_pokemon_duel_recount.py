"""Independent outcome accounting includes alternate-side and corruption checks."""

from copy import deepcopy

import pytest

from pokemon.duel_recount import recount


def fixture():
    games = [
        dict(
            pairs=[["Abra"], ["Zubat"]],
            actions=[["move 1", "move 1"]],
            winner=w,
            win=1,
            capped=False,
        )
        for w in ("p1", "p2")
    ]
    row = dict(
        team=["Abra"], player="power", wins=2, test=dict(wins=2, blocks=[2], clears=0, longest=2)
    )
    result = dict(
        panels={s: [["Zubat", "Golbat", "Crobat"]] * 2 for s in ("selection", "test")},
        battles=4,
        capped=0,
        blind=row,
        trials=[],
    )
    return result, [[s, ["Abra", "power"], deepcopy(games)] for s in ("selection", "test")]


def test_alternating_sides_and_usage():
    result, rows = fixture()
    checked = recount(result, rows)
    assert checked["finalists"][0]["picks"] == {"Abra": 2}
    assert checked["battles"] == 4


@pytest.mark.parametrize("fault", ["winner", "duplicate", "score", "participant", "switch"])
def test_corrupted_records_rejected(fault):
    result, rows = fixture()
    if fault == "winner":
        rows[0][2][1]["winner"] = "p1"
    elif fault == "duplicate":
        rows.insert(0, deepcopy(rows[0]))
    elif fault == "score":
        result["blind"]["wins"] = 1
    elif fault == "participant":
        rows[0][2][0]["pairs"][0] = ["Mew"]
    else:
        rows[0][2][0]["actions"] = [["switch 2", "move 1"]]
    with pytest.raises(ValueError):
        recount(result, rows)
