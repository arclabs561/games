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
