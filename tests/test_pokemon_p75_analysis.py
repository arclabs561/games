"""Selection and uncertainty checks using exact deterministic examples."""

import pytest

from pokemon.p75_analysis import shortlist, summarize


def test_shortlist_ties_favor_earlier_draw_within_each_group():
    screen: list[dict] = [dict(names=[f"a{i}", "B", "C"], score=7) for i in range(20000)]
    for start in range(0, 20000, 4000):
        for j in range(start, start + 120):
            screen[j]["retest"] = [10] * 5
    assert shortlist(screen) == list(range(24))
    screen[120]["retest"] = [70] * 5
    with pytest.raises(ValueError, match="Promoted entrants"):
        shortlist(screen)


def test_identical_lists_give_exact_effect_and_ranks():
    rows = [
        dict(winner=1, builds=[dict(test=[i] * 24), dict(test=[i + 1] * 24)]) for i in range(27)
    ]
    result = summarize(rows)
    assert result["primary"] == dict(mean=1.0, interval=[1.0, 1.0])
    assert result["rows"][0]["rank"] == 27
    assert result["rows"][-1]["rank_interval"] == [1.0, 1.0]
    assert all(r["delta"] == 1 for r in result["rows"])


def test_bootstrap_preserves_shared_opponent_order():
    rows = [
        dict(winner=1, builds=[dict(test=list(range(24))), dict(test=list(range(24)))])
        for _ in range(27)
    ]
    result = summarize(rows)
    assert result["primary"] == dict(mean=0.0, interval=[0.0, 0.0])
    assert [r["rank_interval"] for r in result["rows"]] == [
        [float(i), float(i)] for i in range(1, 28)
    ]
