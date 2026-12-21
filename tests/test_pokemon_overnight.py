import json

from pokemon.overnight import CAP, GOALS, HERE, ROUNDS, Box, repair
from pokemon.stat_goals import stat_value


def test_budget_and_item_repair():
    assert sum((64 >> i) * n for i, n in enumerate(ROUNDS)) == 3944
    assert 3944 * 2 * 100 * 10 + 10 * 4900 * 2 * 3 == CAP
    members = [(n, 0, "Lum Berry", "") for n in ("Metagross", "Latios", "Swampert")]
    assert [m[2] for m in repair(members, "tactical")[:3]] == ["Lum Berry", "", ""]


def test_all_p6_stats_and_no_free_iv_rerolls():
    d = json.loads((HERE / "results/width.json").read_text())
    b = Box.__new__(Box)
    b.stock = d["sets"]
    b.info = d["details"]
    for n, m in b.stock.items():
        for k, v in b.info[n]["stats"].items():
            assert (
                stat_value(k, b.info[n]["base"][k], m["ivs"][k], m["evs"][k], 50, m["nature"]) == v
            )
    for goal in range(len(GOALS)):
        ivs, evs, _ = b.train("Latios", goal, -1)
        assert ivs == b.stock["Latios"]["ivs"] and sum(evs.values()) <= 508
    assert b.train("Latios", 0, 0)[0] == b.train("Latios", 1, 0)[0] != b.train("Latios", 1, 1)[0]
