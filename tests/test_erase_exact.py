"""Boundary cases where the playing rules or the strength of the evidence change."""

import gzip
import json
import random
import subprocess
import sys
from itertools import combinations
from math import comb
from pathlib import Path

import exact_play
import exact_variants
import report
import verify_certs

RESULTS = json.loads(report.RESULTS.read_text())


def test_brackets_can_change_the_score():
    hand = (0, 0, 0, 0, 1, 1, 1)
    center = (1, 2, 2, 4)
    bit = 1 << exact_play.CENTERS.index(center)
    masks = dict(zip(exact_play.RULES, exact_play.clearing(hand), strict=True))
    assert masks["unrestricted"] & bit
    assert not masks["running"] & bit
    assert not masks["at_most_3"] & bit
    # The four-card expression makes ten, but leaves all four zeros behind.
    assert exact_play.group((1, 1, 1, 4))[exact_play.RULES.index("at_most_4")]
    assert not masks["at_most_4"] & bit


def test_each_pair_requirement_can_lose_a_clear():
    cases = [
        # Taking 4+6 leaves only multiples of three, even in the center.
        ((3, 3, 3, 3, 4, 6, 9), (6, 6, 9, 9), (False, False, False)),
        # Take 1+9 and finish with 2+8+(1+1-2). Taking 2+8 separately loses.
        ((1, 1, 1, 2, 2, 8, 9), (0, 0, 0, 0), (True, False, False)),
        # The last center match strands a 3.
        ((3, 3, 4, 7, 8, 8, 8), (1, 2, 6, 6), (True, True, False)),
        # No hand pair to take. Reuse the center 5 for the unpaired 5.
        ((1, 1, 1, 1, 2, 2, 5), (5, 8, 9, 9), (True, True, True)),
    ]
    for hand, center, expected in cases:
        bit = 1 << exact_play.CENTERS.index(center)
        assert exact_play.clearing(hand)[-1] & bit
        assert tuple(bool(mask & bit) for mask in exact_play.pair_stages(hand)) == expected
        assert bool(exact_play.greedy(hand) & bit) == expected[-1]


def test_physical_deal_counts_agree_with_the_independent_counters():
    for name, n, full in (("zero", 44, "deals"), ("no_zero", 40, "no_zero")):
        row = RESULTS["exact_play"][name]
        assert row["total"] == comb(n, 7) * comb(n - 7, 4)
        assert row["pairs"] == RESULTS["pairs"][name]["stuck"]
        assert row["addition"] == RESULTS["addition"][name]["stuck"]
        assert row["unrestricted"] == RESULTS[full]["stuck"]
        assert row["brackets_only"] == row["running"] - row["unrestricted"]
        assert row["solvable"] == row["total"] - row["unrestricted"]
        assert 0 < row["first_pair_stranded"] < row["hand_pairs_stranded"]
        assert row["hand_pairs_stranded"] < row["greedy_stranded"] < row["solvable"]
    variants = RESULTS["variants"]
    assert variants["sizes"][5]["stuck"] == RESULTS["deals"]["stuck"]
    assert (
        sum(x["deals"] for x in variants["missed"])
        == variants["zero_hand"] - variants["caught_zero"]
    )
    assert variants["division"]["integer"] == variants["division"]["fraction"]


def test_appendix_center_alphabets_characterize_dead_deals():
    for row in RESULTS["variants"]["missed"]:
        hand = tuple(row["hand"])
        allowed = set(row["center"])
        clears = exact_play.clearing(hand)[-1]
        for i, weight in enumerate(exact_play.pattern_weights(hand)):
            if weight:
                assert bool(clears >> i & 1) == (not set(exact_play.CENTERS[i]) <= allowed)


def test_whole_deck_coverage_includes_every_legal_large_multiset():
    deck = RESULTS["whole_deck"]
    # Each of ten digits occurs zero to four times. Count multisets by hand size.
    sizes = [1]
    for _ in range(10):
        sizes = [sum(sizes[max(0, n - 4) : n + 1]) for n in range(len(sizes) + 4)]
    assert deck["max_cards"] == len(sizes) - 1
    for row in deck["coverage"]:
        assert row["multisets"] == sum(sizes[12:])
        assert row["made"] + row["blocked"] == row["multisets"] * (row["last"] - row["first"] + 1)
    assert set(deck["thresholds"]) == {str(t) for t in range(1, 132)}
    first = deck["first_above_nine"]
    assert first["target"] == 131 and first["threshold"] == 10 and first["below"] == 1
    assert max(deck["thresholds"][str(t)] for t in range(1, 131)) == 9
    assert not exact_play.whole(tuple(first["example"]), 131)


def test_optimized_certificate_checker_rejects_bad_archives(tmp_path):
    hand = [1, 6, 6, 7, 7, 7, 7]
    good = {"cards": hand, "expr": "1+7+7+7-6-6", "uses": "subset"}
    for records, expected in (
        ([], "missing certificate"),
        ([good, good], "duplicate case"),
        ([dict(good, expr="7")], "does not make ten"),
        ([dict(good, expr="10")], "wrong cards"),
        ([dict(good, uses="all")], "wrong cards"),
        ([dict(good, expr="5+True*5")], "illegal expression"),
        ([dict(good, expr="10//1")], "illegal expression"),
    ):
        path = tmp_path / "bad.jsonl.gz"
        with gzip.open(path, "wt") as f:
            for record in records:
                print(json.dumps(record), file=f)
        result = subprocess.run(
            [sys.executable, "-O", str(Path(verify_certs.__file__)), str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode != 0 and expected in result.stderr


def test_addition_with_any_number_of_center_cards_against_a_partition_search():
    def clears(hand, sums):
        """Split the hand into groups whose shortfall from ten some center cards make up."""
        if not hand:
            return True
        first, rest = hand[0], hand[1:]
        for k in range(len(rest) + 1):
            for pick in combinations(range(len(rest)), k):
                short = 10 - first - sum(rest[i] for i in pick)
                if (short in sums or (short == 0 and k)) and clears(
                    tuple(v for i, v in enumerate(rest) if i not in pick), sums
                ):
                    return True
        return False

    rng = random.Random(1010)
    deck = [v for v in range(11) for _ in range(4)]
    seen = set()
    for _ in range(1500):
        cards = rng.sample(deck, 11)
        hand, center = tuple(sorted(cards[:7])), tuple(sorted(cards[7:]))
        bit = next(i for i, c in enumerate(exact_variants.CENTERS) if c == center)
        for limit, sizes in ((True, (1,)), (False, (1, 2, 3, 4))):
            sums = {sum(part) for k in sizes for part in combinations(center, k)}
            found = clears(hand, sums)
            assert found == bool(exact_variants.adds(hand, limit) >> bit & 1)
            seen.add((limit, found))
    assert len(seen) == 4
