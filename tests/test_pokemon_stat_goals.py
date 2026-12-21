"""Stat targets use the sheet example and exhaustive EV comparisons."""

from pokemon.stat_goals import STATS, cheapest_survival, compile_goals, stat_value


def test_sheet_metagross_example():
    base = dict(zip(STATS, (80, 135, 130, 95, 90, 70), strict=True))
    evs, stats, missed = compile_goals(
        base, dict.fromkeys(STATS, 31), 100, "Adamant", [("atk", None), ("spe", 207), ("hp", None)]
    )
    assert (evs["atk"], evs["spe"], evs["hp"]) == (252, 124, 132)
    assert (stats["atk"], stats["spe"], stats["hp"]) == (405, 207, 334)
    assert not missed


def test_level50_no_wasted_evs_and_imperfect_ivs():
    base = dict.fromkeys(STATS, 80)
    for iv in range(32):
        evs, stats, missed = compile_goals(
            base,
            dict.fromkeys(STATS, iv),
            50,
            "Hardy",
            [("spe", None), ("atk", None), ("hp", None)],
        )
        assert sum(evs.values()) <= 508
        assert not missed
        for s, e in evs.items():
            if e:
                assert stat_value(s, 80, iv, e - 4, 50, "Hardy") < stats[s]


def test_infeasible_goal_preserves_budget():
    evs, stats, missed = compile_goals(
        dict.fromkeys(STATS, 80),
        dict.fromkeys(STATS, 0),
        50,
        "Hardy",
        [("spe", 999), ("atk", None)],
    )
    assert missed == [("spe", 999)]
    assert evs["spe"] == 0 and stats["atk"] == 116


def test_survival_minimal_cost():
    base, ivs = dict.fromkeys(STATS, 80), dict.fromkeys(STATS, 16)

    def damage(stats):
        return 20000 // stats["def"]

    found = cheapest_survival(base, ivs, 50, "Bold", "def", damage)
    assert found is not None
    evs, stats = found
    assert stats["hp"] > damage(stats)
    for h in range(0, 253, 4):
        for d in range(0, 253, 4):
            if h + d < sum(evs.values()):
                hp = stat_value("hp", 80, 16, h, 50, "Bold")
                defense = stat_value("def", 80, 16, d, 50, "Bold")
                assert hp <= 20000 // defense
