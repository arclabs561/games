"""The same legal Chance turn rewards different keeps as the field grows."""

import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import fsum

import pytest

from yahtzee import field
from yahtzee.rules import CATEGORIES, OFFICIAL, UPPER, bonus, score
from yahtzee.target import optimal_distribution


def test_the_banked_score_is_reachable_without_an_extra_yahtzee():
    upper = {c: score((i,) * 3 + ((i % 6) + 1,) * 2, c) for i, c in enumerate(UPPER, 1)}
    lower = {
        "three_kind": (3, 6, 6, 6, 6),
        "four_kind": (1, 2, 3, 4, 5),
        "full_house": (1, 1, 2, 2, 2),
        "small_straight": (1, 2, 3, 4, 6),
        "large_straight": (1, 1, 2, 2, 3),
        "yahtzee": (1, 1, 1, 1, 1),
    }
    assert set(upper) | set(lower) == set(CATEGORIES) - {"chance"}
    assert sum(upper.values()) == OFFICIAL.threshold
    assert (
        sum(upper.values()) + OFFICIAL.upper_bonus + sum(score(r, c) for c, r in lower.items())
        == field.TOTAL
    )
    # The other player could have had this same card and finished Chance first.
    for first, target in [(2, 252), (3, 253)]:
        assert field.TOTAL + score((first, 4, 5, 5, 6), "chance") == target


def test_printed_field_comparison_matches_each_keep_and_opponent_count():
    result = json.loads(field.OUT.read_text())
    readme = (field.OUT.parents[1] / "README.md").read_text()
    section = readme.split("## Does a larger field change the move?", 1)[1].split("\n## ", 1)[0]
    assert f"{result['total_before_chance']} points" in section
    assert " ".join(map(str, result["roll"])) in section
    for label, keep in (("The six", [6]), ("The four ones", [1] * 4)):
        row = next(r for r in result["keeps"] if r["keep"] == keep)
        odds = " | ".join(f"{row['strict_win'][m]:.2%}" for m in ("1", "3", "9"))
        assert f"| {label} | {odds} |" in section
        assert f"{row['mean_final_score']:.2f}" in section


def test_all_keeps_match_independent_ordered_dice_and_strict_opponent_cdf():
    result = field.comparison()
    saved = json.loads(field.OUT.read_text())
    # Matrix products can round differently. Keep every die and decision exact.
    for row in saved["keeps"]:
        row["mean_final_score"] = pytest.approx(row["mean_final_score"], rel=0, abs=1e-11)
        row["strict_win"] = pytest.approx(row["strict_win"], rel=0, abs=1e-13)
    assert result == saved
    distribution = optimal_distribution()
    legal = {k for n in range(6) for k in combinations(field.ROLL, n)}
    assert {tuple(row["keep"]) for row in result["keeps"]} == legal
    for row in result["keeps"]:
        keep = tuple(row["keep"])
        scores = Counter(
            field.TOTAL + score(keep + rest, "chance") + bonus(OFFICIAL, keep + rest, True)
            for rest in product(range(1, 7), repeat=5 - len(keep))
        )
        n = sum(scores.values())
        assert row["mean_final_score"] == pytest.approx(
            fsum(s * count / n for s, count in scores.items())
        )
        for opponents in (1, 3, 9):
            probability = fsum(
                count / n * fsum(distribution[:s]) ** opponents for s, count in scores.items()
            )
            assert row["strict_win"][str(opponents)] == pytest.approx(probability, abs=1e-13)
    assert result["best"] == {"1": [6], "3": [1, 1, 1, 1], "9": [1, 1, 1, 1]}
    for opponents in ("1", "3", "9"):
        ordered = sorted(
            result["keeps"], key=lambda row: row["strict_win"][opponents], reverse=True
        )
        assert ordered[0]["keep"] == result["best"][opponents]
        assert ordered[0]["strict_win"][opponents] - ordered[1]["strict_win"][opponents] > 0.02
    rows = {tuple(row["keep"]): row for row in result["keeps"]}
    assert rows[(1, 1, 1, 1)]["mean_final_score"] > rows[(6,)]["mean_final_score"]
    # A tie at 335 must not count. The other five outcomes are 236 through 240.
    expected = (
        fsum(distribution[:335]) ** 3 + sum(fsum(distribution[:s]) ** 3 for s in range(236, 241))
    ) / 6
    assert rows[(1, 1, 1, 1)]["strict_win"]["3"] == pytest.approx(expected)


def test_visible_score_changes_the_unique_best_keep_and_ties_change_it_back():
    rows = json.loads(field.OUT.read_text())["keeps"]
    outcomes = {}
    for row in rows:
        held = tuple(row["keep"])
        # Direct rolls, independent of the multiset weights and the scoring helpers.
        scores = Counter(
            230 + sum(held + rest) + 100 * (len(set(held + rest)) == 1)
            for rest in product(range(1, 7), repeat=5 - len(held))
        )
        counts = row["posted_score"]
        assert counts["outcomes"] == scores.total()
        assert counts["ties_at_253"] == scores[253]
        assert counts["wins"] == {
            str(t): sum(n for s, n in scores.items() if s > t) for t in (252, 253, 335)
        }
        outcomes[held] = scores
    assert len(outcomes) == 10
    assert outcomes[(6,)][253] == 104
    # Even full tie credit leaves each other keep below the four ones' floor.
    others = {
        keep: Fraction(sum(n for s, n in counts.items() if s >= 253), counts.total())
        for keep, counts in outcomes.items()
        if keep not in ((6,), (1, 1, 1, 1))
    }
    assert max(others.values()) == others[()] == Fraction(766, 7776) < Fraction(1, 6)
    six = outcomes[(6,)]
    wins = sum(n for s, n in six.items() if s > 253)
    assert (wins + Fraction(5, 52) * six[253]) / six.total() == Fraction(1, 6)
    readme = (field.OUT.parents[1] / "README.md").read_text()
    for t, credit, expected in [
        (252, 0, (6,)),
        (253, 0, (1,) * 4),
        (253, 0.5, (6,)),
        (335, 0, (6,)),
    ]:
        values = {
            keep: (sum(n for s, n in scores.items() if s > t) + credit * scores[t]) / scores.total()
            for keep, scores in outcomes.items()
        }
        assert [k for k, v in values.items() if v == max(values.values())] == [expected]
        if not credit:
            wins = round(values[(6,)] * 1296)
            ones = "1/6" if values[(1,) * 4] else "0"
            best = "Six" if expected == (6,) else "Four ones"
            assert f"| {t} | {wins}/1,296 | {ones} | {best} |" in readme
