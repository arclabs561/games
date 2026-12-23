import copy

from pokemon.p27 import variants


def test_each_variant_changes_exactly_one_move():
    team = [dict(species="X", moves=["A", "B", "C", "D"]) for _ in range(3)]
    original = copy.deepcopy(team)

    class Box:
        templates = {"X": [dict(moves=["A", "B", "C", "D", "E"])]}

        def valid(self, teams):
            return [all(len(set(m["moves"])) == 4 for m in t) for t in teams]

    rows = variants([team], Box())
    assert len(rows) == 13 and team == original
    for row in rows[1:]:
        changes = [
            (i, j)
            for i in range(3)
            for j in range(4)
            if row["team"][i]["moves"][j] != team[i]["moves"][j]
        ]
        assert changes == [(row["slot"], row["moveSlot"])]
    assert rows == variants([team], Box())
