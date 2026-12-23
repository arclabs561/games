from pokemon.p24 import starting_teams
from pokemon.p29 import variants


def test_two_edit_ring():
    ref, others = starting_teams()
    rows = variants([ref, *others])
    assert len(rows) == 150
    assert rows == variants([ref, *others])
    for r in rows[6:]:
        original = rows[r["base"]]["team"]
        assert sum(a != b for a, b in zip(original, r["team"], strict=True)) == 2
        for before, after in zip(original, r["team"], strict=True):
            assert {k: v for k, v in before.items() if k != "nature"} == {
                k: v for k, v in after.items() if k != "nature"
            }


def test_interaction_uses_schedule_pairs():
    from pokemon.p29 import interactions

    originals = [dict(base=i, team=[i], lengths=[10, 20]) for i in range(6)]
    single = dict(
        rows=originals
        + [
            dict(base=0, slot=0, nature="Bold", lengths=[11, 22]),
            dict(base=0, slot=1, nature="Timid", lengths=[12, 24]),
        ]
    )
    row = dict(base=0, team=[7], edits=[[0, "Bold"], [1, "Timid"]], lengths=[14, 25])
    result = interactions(originals + [row], single)[0]
    assert result["interactionPaths"] == [1, -1]
    assert result["interaction"] == 0
    assert result["difference"] == 4.5
