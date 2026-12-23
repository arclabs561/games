import pytest

from pokemon.p67 import analyze


def test_tiers_are_frozen_by_ranking_with_id_ties():
    rows = [
        dict(
            rank_mean=i // 2, rank_lengths=[i // 2] * 16, test_lengths=[6 - i] * 16, test_mean=6 - i
        )
        for i in range(6)
    ]
    r = analyze(rows)
    assert [x["tier"] for x in rows] == ["low", "low", "middle", "middle", "high", "high"]
    assert r["difference"] == -4
    assert r["interval"] == pytest.approx([-4, -4])
    assert r["tiers"]["low"]["rank_mean"] == 0
    assert r["tiers"]["high"]["test_mean"] == 1.5
    assert r["spearman"] < 0
