from pokemon.p24 import starting_teams
from pokemon.p25 import analyze, variants


def test_one_nature_change_and_replacement_rank():
    ref, donors = starting_teams()
    rows = variants([ref, *donors])
    assert len(rows) == 438
    for r in rows[6:]:
        original = [ref, *donors][r["base"]]
        changes = [
            (i, key)
            for i in range(3)
            for key in original[i]
            if original[i][key] != r["team"][i][key]
        ]
        assert changes == [(r["slot"], "nature")]
    small = [dict(base=i, lengths=[i] * 8) for i in range(6)]
    small.append(dict(base=0, lengths=[5] * 8))
    out = analyze(small)[-1]
    assert out["rankBefore"] == 6 and out["rankAfter"] == 1
    assert out["interval"] == [5, 5]
