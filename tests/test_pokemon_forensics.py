"""The five archived outliers are physical burn rolls after a switch."""

from pokemon import teams_showdown as sd


def test_archived_outlier_damage_matches_burn_rolls():
    sets = {s.name: s for s in sd.pool_sets(40)}
    for attacker, defender, move, damages in [
        ("garchomp", "hatterene", "earthquake", (79, 80, 81, 71)),
        ("kingambit", "slowking-galar", "kowtow-cleave", (156,)),
    ]:
        a, d = sets[attacker], sets[defender]
        fa, fd = sd.pair(a, d)
        m = next(m for m in a.moves if m.name == move)
        rolls = sd.tm.damage_rolls(m, fa, fd, {}, {}, False)
        assert all(damage not in rolls for damage in damages)
        assert all(damage in {roll // 2 for roll in rolls} for damage in damages)


def test_switch_back_with_burn_is_not_a_clean_damage_check():
    battle = sd.Battle("burn", ([0], [1]), 40)
    battle.line("|switch|p1a: P0|Garchomp|200/300 brn")
    assert battle.dirty["p1"]
    battle.line("|switch|p1a: P0|Garchomp|200/300")
    assert not battle.dirty["p1"]
