import json
from itertools import permutations, product

import numpy as np
import pytest

from pokemon import p87


def test_move_only_the_preferred_member_and_keep_a_uniform_bench():
    for lead in range(3):
        for before, after in zip(p87.ORDERS, p87.TARGET[lead], strict=True):
            order = p87.ORDERS[after]
            assert order[0] == lead
            assert order[before.index(lead)] == before[0]
            assert sum(i != j for i, j in zip(order, before, strict=True)) in (0, 2)
        assert sorted(p87.TARGET[lead]) == [2 * lead] * 3 + [2 * lead + 1] * 3


def test_ties_and_signed_scores_against_direct_swaps():
    orders = list(permutations(range(3)))
    scores = [0, 70, 7, 6, 7, 9]
    for grades in product(range(3), repeat=3):
        best = [k for k, v in enumerate(grades) if v == max(grades)]
        histogram = [0] * 141
        crossings = [0, 0]
        for start, roster in enumerate(orders):
            for lead in best:
                original = roster[0]
                updated = tuple(
                    original if x == lead else lead if x == original else x for x in roster
                )
                a, b = scores[start], scores[orders.index(updated)]
                histogram[70 + b - a] += 6 // len(best)
                if (a >= 7) != (b >= 7):
                    crossings[int(a >= 7)] += 6 // len(best)
        row = p87.contributions(np.array([scores], dtype=np.uint8), np.array([grades]))
        assert row["hist"].tolist() == histogram
        assert [row["clear"], row["miss"]] == crossings
        assert row["tie"] == (len(best) > 1)
        if len(best) == 3:
            assert row["gain"] == 0
            assert histogram == histogram[::-1]


def test_archive_reproduces_advice():
    saved = json.loads((p87.RESULTS / "p87.json").read_bytes())
    assert len(saved.pop("revision")) == 40
    assert saved == p87.analyze()
    for name in ("learned", "fastest"):
        a = saved[name]
        assert a["gain"] == pytest.approx(a["comparison"]["mean"])
        assert a["longer"] + a["equal"] + a["shorter"] == a["units"]
        assert a["no_swap"] <= a["equal"]
        for key, sign in (("shorter", -1), ("longer", 1), ("equal", 0)):
            ex = a["examples"][key]
            assert np.sign(ex["scores"][ex["end"]] - ex["scores"][ex["start"]]) == sign
    assert saved["primary"]["mean"] == pytest.approx(
        saved["learned"]["gain"] - saved["fastest"]["gain"]
    )
