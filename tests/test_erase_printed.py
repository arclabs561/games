"""Printed-rule scores, physical deal weights, and the classroom counterexample."""

import json
import random
import re
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path

import hand_constructions
import make_certs
import printed_choices
import printed_match
import verify_certs
from printed_scores import exhaustive_best, optimal
from smt.statespace import finals
from verify_certs import value


@cache
def search(hand, center):
    following = []
    for i, card in enumerate(hand):
        if 10 - card in center:
            following.append(search(hand[:i] + hand[i + 1 :], center))
        for j in range(i + 1, len(hand)):
            if card + hand[j] == 10:
                following.append(
                    search(tuple(v for k, v in enumerate(hand) if k not in (i, j)), center)
                )
    return min(following) if following else len(hand)


def left(cards, center, policy, rng=None):
    live = set(range(7))
    own = [{i, j} for i, j in combinations(range(7), 2) if cards[i] + cards[j] == 10]
    table = [{i} for i in range(7) for c in center if cards[i] + c == 10]
    moves = table + own if policy == "center" else own + table
    if policy == "random":
        assert rng
        rng.shuffle(moves)
    # A shuffled list of all initial moves, skipping blocked moves, picks
    # uniformly among still legal pairs since no new pair can become legal.
    for m in moves:
        if m <= live:
            live -= m
    return len(live)


def test_classroom_deal_and_changed_arithmetic():
    hand = (1, 2, 3, 4, 7, 8, 9)
    center = (6, 7, 8, 9)
    assert left(hand, center, "hand") == search(hand, center) == 0
    assert left(hand, center, "center") == 3
    assert search(hand[1:], center) == 1  # Spending the 1 strands the hand 9.
    assert search(hand, (5, 5, 5, 5)) == 1
    leaves = []
    assert value("(1+9)+((2+8)-(3+7))*4", leaves) == 10
    assert sorted(leaves) == list(hand)


def test_four_cards_face_down():
    hand = (0, 2, 3, 3, 3, 3, 8)
    center = (6, 6, 6, 6)
    assert left(hand, center, "hand") == search(hand, center) == 5
    assert 10 in finals(hand)


def test_pair_rule_against_exhaustive_moves():
    for x, y, a, b in product(range(5), repeat=4):
        assert optimal(x, y, a, b) == exhaustive_best(x, y, a, b)
    for n in range(5):
        for hand in combinations_with_replacement((0, 4, 5, 6, 10), n):
            for k in range(4):
                for center in combinations((0, 4, 5, 6, 10), k):
                    score = optimal(hand.count(0), hand.count(10), 0 in center, 10 in center)
                    score += optimal(hand.count(4), hand.count(6), 4 in center, 6 in center)
                    score += 0 if 5 in center else hand.count(5) % 2
                    assert score == search(hand, center)


def test_saved_match_counts_regenerate():
    saved = json.loads(Path(printed_match.__file__).with_name("printed_match.json").read_text())
    assert saved == {p: printed_match.results("hand", p) for p in ("hand", "center")}
    assert saved["hand"][-1]["win"] == saved["hand"][-1]["loss"]
    # Independent one-player marginal calculation, before joint convolution.
    expected_gap = Fraction(575450978, 177232627) - Fraction(43589684, 16112057)
    assert saved["center"][-1]["mean_saved"] == float(5 * expected_gap)
    for rows in saved.values():
        for row in rows:
            assert sum(int(row[k + "_weight"]) for k in ("win", "tie", "loss")) == int(
                row["total_weight"]
            )


def test_changing_policy_on_the_same_deals_recovers_both_marginals():
    saved = json.loads((Path(printed_match.__file__).parent / "results.json").read_text())
    paired = printed_match.policy_change()
    assert saved["printed_policy_change"] == paired
    old = json.loads(Path(printed_match.__file__).with_name("printed_match.json").read_text())
    weights = {k: int(n) for k, n in paired["weights"].items()}
    assert sum(weights.values()) == int(paired["total_weight"])
    for outcome, reverse in (("win", "loss"), ("tie", "tie"), ("loss", "win")):
        before = sum(n for k, n in weights.items() if k.startswith(outcome + " to "))
        after = sum(n for k, n in weights.items() if k.endswith(" to " + outcome))
        assert before == int(old["center"][-1][reverse + "_weight"])
        assert after == int(old["hand"][-1][outcome + "_weight"])
    # The random player's losses are the same whichever way they are counted.
    casual = saved["printed_random_change"]["probabilities"]
    row = printed_match.results("hand", "random")[-1]
    for outcome, reverse in (("win", "loss"), ("tie", "tie"), ("loss", "win")):
        before = sum(p for k, p in casual.items() if k.startswith(outcome + " to "))
        assert abs(before - row[reverse]) < 1e-12
    passage = (Path(printed_match.__file__).parent / "classroom.md").read_text()
    for old_name, new_name in (("loss", "win"), ("loss", "tie"), ("tie", "win")):
        change = old_name + " to " + new_name
        rates = f"{100 * paired['probabilities'][change]:.2f}% | {100 * casual[change]:.2f}%"
        assert f"| {old_name.title()} | {new_name.title()} | {rates} |" in passage
    improved = [saved[k]["improved"] for k in ("printed_policy_change", "printed_random_change")]
    same = " | ".join(f"{100 * (1 - p):.2f}%" for p in improved)
    assert f"| Same result | Same result | {same} |" in passage
    assert all(f"{100 * p:.2f}%" in " ".join(passage.split()) for p in improved)
    means = saved["printed_cards_left"]
    assert all(f"{means[k]:.2f}" in passage for k in ("optimal", "random", "center"))
    assert f"{100 - saved['pairs']['zero']['percent']:.2f}%" in passage
    assert set(weights) == {
        "loss to loss",
        "loss to tie",
        "loss to win",
        "tie to tie",
        "tie to win",
        "win to win",
    }


def test_joint_gaps_against_every_small_physical_deal():
    # Two copies of 0, 4, 5, 6, 10, with two cards in each hand and center.
    deck = (0, 4, 5, 6, 10) * 2
    physical = set(range(len(deck)))
    observed = Counter()
    for a in combinations(physical, 2):
        for b in combinations(physical - set(a), 2):
            for c in combinations(physical - set(a) - set(b), 2):
                hand, other, center = (tuple(sorted(deck[i] for i in ids)) for ids in (a, b, c))
                # Play all center matches first, then exhaustively search the remainder.
                remainder = tuple(card for card in hand if 10 - card not in center)
                before = search(remainder, center)
                after = search(hand, center)
                opponent = search(other, center)
                observed[opponent - before, opponent - after] += 1
    assert observed == printed_match.paired_round(copies=2, hand=2, center=2, pairs=2)


@cache
def random_play(hand, center):
    """Final counts when any legal physical pair, from any value class, is equally likely."""
    following = [
        tuple(v for k, v in enumerate(hand) if k not in (i, j))
        for i, j in combinations(range(len(hand)), 2)
        if hand[i] + hand[j] == 10
    ]
    following += [
        hand[:i] + hand[i + 1 :] for i, card in enumerate(hand) for c in center if card + c == 10
    ]
    if not following:
        return {len(hand): Fraction(1)}
    result = Counter()
    for remaining in following:
        for score, p in random_play(remaining, center).items():
            result[score] += p / len(following)
    return result


def test_random_play_against_every_small_physical_deal():
    # Three cards each, so hand and center pairs from different classes can interleave.
    deck = (0, 4, 5, 6, 10) * 2
    physical = set(range(len(deck)))
    observed = Counter()
    for a in combinations(physical, 3):
        for b in combinations(physical - set(a), 3):
            for c in combinations(physical - set(a) - set(b), 2):
                hand, other, center = (tuple(sorted(deck[i] for i in ids)) for ids in (a, b, c))
                opponent = search(other, center)
                for before, p in random_play(hand, center).items():
                    observed[opponent - before, opponent - search(hand, center)] += p
    gap = printed_match.paired_round(copies=2, hand=3, center=2, pairs=2, policy="random")
    total, scale = sum(observed.values()), sum(gap.values())
    assert {k: p / total for k, p in observed.items()} == {
        k: Fraction(n, scale) for k, n in gap.items()
    }


@cache
def endings(x, y, a, b):
    """Every (x, y) left when no pair of the two values remains, over all orders of play."""
    following = [
        state
        for legal, state in (
            (x * y, (x - 1, y - 1, a, b)),
            (x * b, (x - 1, y, a, b)),
            (y * a, (x, y - 1, a, b)),
        )
        if legal
    ]
    if not following:
        return frozenset([(x, y)])
    return frozenset().union(*(endings(*state) for state in following))


def test_center_first_is_the_worst_order_and_no_center_leaves_no_choice():
    for x, y, a, b in product(range(5), repeat=4):
        final = endings(x, y, a, b)
        (center_first,) = printed_match.scores(x, y, a, b, "center")
        assert center_first == max(i + j for i, j in final)
        if not a and not b:
            assert len(final) == 1
        # Hand pairs first also leaves the smallest sum of card values.
        ours = (max(x - y, 0) if not b else 0, max(y - x, 0) if not a else 0)
        assert ours in final and sum(ours) == optimal(x, y, a, b)
        for v in range(5):
            assert v * ours[0] + (10 - v) * ours[1] == min(v * i + (10 - v) * j for i, j in final)
    # Fives have no choice of partner: every order leaves the same number.
    for x in range(5):
        assert random_play((5,) * x, ()) == {x % 2: 1}
        assert random_play((5,) * x, (5,)) == {0: 1}


def test_physical_dealing_agrees_with_exact_match():
    games, rng = 10000, random.Random(7321)
    deck = list(range(11)) * 4
    targets = json.loads(Path(printed_match.__file__).with_name("printed_match.json").read_text())
    wins, ties = Counter(), Counter()
    for _ in range(games):
        mine, theirs = 0, Counter()
        for _ in range(5):
            draw = rng.sample(deck, 18)
            center = draw[14:]
            mine += left(draw[:7], center, "hand")
            for strategy in targets:
                theirs[strategy] += left(draw[7:14], center, strategy, rng)
        for strategy in targets:
            wins[strategy] += mine < theirs[strategy]
            ties[strategy] += mine == theirs[strategy]
    for strategy, rows in targets.items():
        for observed, key in ((wins[strategy], "win"), (ties[strategy], "tie")):
            rate = rows[-1][key]
            assert abs(observed - games * rate) < 5 * (games * rate * (1 - rate)) ** 0.5


def test_both_base_constructions_pass_the_independent_checker(tmp_path, monkeypatch):
    hand_constructions.check_tables(verify_certs)
    counts = []
    for n in (7, 8):
        solved = blocked = exceptional = 0
        for hand in combinations_with_replacement(range(1, 11), n):
            if max(Counter(hand).values()) > 4:
                continue
            if verify_certs.in_families(hand):
                blocked += 1
                continue
            if hand == hand_constructions.EXCEPTION:
                exceptional += 1
                verify_certs.check(hand, {"uses": "subset", "expr": "1+7+7+7-6-6"})
                continue
            if n == 7:
                expression = hand_constructions.seven(hand)
            else:
                smaller, a, b = hand_constructions.reduce_hand(hand)
                assert max(Counter(smaller).values()) <= 4
                assert not verify_certs.in_families(smaller)
                assert smaller != hand_constructions.EXCEPTION
                expression = hand_constructions.seven(smaller)
                expression, replaced = re.subn(rf"\b{b - a}\b", f"({b}-{a})", expression, count=1)
                assert replaced == 1
            verify_certs.check(hand, {"uses": "all", "expr": expression})
            solved += 1
        counts.append((solved, blocked, exceptional))
    assert counts == [(10854, 35, 1), (22084, 26, 0)]
    # Keep the original solver's certificates as a genuinely separate route.
    archive = tmp_path / "original-certificates.jsonl.gz"
    monkeypatch.setattr(make_certs, "OUT", archive)
    make_certs.main()
    verify_certs.main(archive)


def test_exception_and_modular_obstructions_by_independent_moves():
    assert 10 not in finals(hand_constructions.EXCEPTION)
    assert 10 in finals((1, 6, 6, 7, 7, 7))
    # Exhaustively check short representatives, including odd-card positions
    # implicit in every expression tree and arbitrary intermediate negatives.
    for n in range(1, 5):
        for hand in combinations_with_replacement((3, 6, 9), n):
            assert all(v % 3 == 0 for v in finals(hand))
        for hand in combinations_with_replacement((1, 4, 8), n):
            if hand.count(1) <= 1:
                assert all(v % 2 or v % 4 == 0 for v in finals(hand))


def test_reduction_lifts_every_size_through_the_full_deck():
    rng = random.Random(1741)
    deck = [v for v in range(1, 11) for _ in range(4)]
    for size in range(8, 41):
        for _ in range(25):
            hand = tuple(sorted(rng.sample(deck, size)))
            if verify_certs.in_families(hand):
                continue
            remainder = hand
            while len(remainder) > 7:
                smaller, a, b = hand_constructions.reduce_hand(remainder)
                expected = Counter(remainder)
                expected.subtract((a, b))
                expected[b - a] += 1
                assert Counter(smaller) == +expected
                assert len(smaller) == len(remainder) - 1
                assert 1 <= min(smaller) <= max(smaller) <= 10
                assert max(Counter(smaller).values()) <= 4
                assert not verify_certs.in_families(smaller)
                assert smaller != hand_constructions.EXCEPTION
                remainder = smaller
            # The separate parser checks the expanded expression's value and every leaf.
            verify_certs.check(hand, {"uses": "all", "expr": hand_constructions.whole_hand(hand)})


def test_smallest_distinct_free_values_avoid_a_fifth_copy():
    hand = (1, 1, 1, 1, 2, 3, 4, 6)
    # The superficially harmless replacement 4-3 would introduce a fifth one.
    smaller, a, b = hand_constructions.reduce_hand(hand)
    assert (a, b) == (1, 3)
    assert smaller == (1, 1, 1, 2, 2, 4, 6)
    verify_certs.check(hand, {"uses": "all", "expr": hand_constructions.whole_hand(hand)})


@cache
def every_ending(hand, center):
    """Cards left at the end of every order of play."""
    ends = set()
    for i, card in enumerate(hand):
        if 10 - card in center:
            ends |= every_ending(hand[:i] + hand[i + 1 :], center)
        for j in range(i + 1, len(hand)):
            if card + hand[j] == 10:
                ends |= every_ending(hand[:i] + hand[i + 1 : j] + hand[j + 1 :], center)
    return frozenset(ends or {len(hand)})


def test_order_matters_exactly_when_the_center_shows_one_half_of_a_hand_pair():
    deck = [v for v in range(11) for _ in range(4)]
    rng = random.Random(4611)
    games = 20000
    matters = stake = pair = fives = 0
    showing = Counter()
    for _ in range(games):
        deal = rng.sample(deck, 11)
        hand, center = tuple(sorted(deal[:7])), tuple(sorted(set(deal[7:])))
        ends = every_ending(hand, center)
        sign = any(
            a + b == 10 and a != b and (a in center) != (b in center)
            for a, b in combinations(hand, 2)
        )
        assert sign == (len(ends) > 1), (hand, center)
        matters += sign
        stake += max(ends) - min(ends)
        for missed in ((3, 7), (5,)):
            seen = tuple(c for c in hand if c not in missed)
            extra = len(hand) - len(seen) + min(every_ending(seen, center)) - min(ends)
            assert extra >= 0
            # The missed cards never leave the hand, so look for a ten among them at the end.
            kept = [c for c in hand if c in missed]
            showing[missed] += any(10 - c in center for c in kept) or any(
                a + b == 10 for a, b in combinations(kept, 2)
            )
            if missed == (5,):
                fives += extra
            else:
                pair += extra
    saved = json.loads(Path(printed_match.__file__).with_name("results.json").read_text())
    exact = saved["printed_choices"]
    # No standard deviation here exceeds 1.1, so 0.04 is more than five standard errors.
    for total, name in (
        (matters, "matters_rate"),
        (stake, "worst_order_costs"),
        (pair, "forgotten_pair_costs"),
        (fives, "forgotten_fives_costs"),
        (showing[3, 7], "forgotten_pair_shows"),
        (showing[5,], "forgotten_fives_shows"),
    ):
        assert abs(total / games - exact[name]) < 0.04, name


def test_missed_pair_matches_agree_with_dealt_cards():
    deck = [v for v in range(11) for _ in range(4)]
    rng = random.Random(4612)
    matches = 6000
    improved = Counter()
    for _ in range(matches):
        gaps = Counter()
        for _ in range(5):
            deal = rng.sample(deck, 18)
            center = tuple(sorted(set(deal[14:])))
            mine, theirs = tuple(sorted(deal[:7])), tuple(sorted(deal[7:14]))
            other = min(every_ending(theirs, center))
            for missed in ((), (3, 7), (5,)):
                seen = tuple(c for c in mine if c not in missed)
                gaps[missed] += other - (7 - len(seen)) - min(every_ending(seen, center))
        for missed in ((3, 7), (5,)):
            before, after = gaps[missed], gaps[()]
            improved[missed] += (after > 0) - (after < 0) > (before > 0) - (before < 0)
    exact = printed_choices.report()
    for missed, name in (((3, 7), "forgotten_pair_match"), ((5,), "forgotten_fives_match")):
        rate = exact[name]["improved"]
        assert abs(improved[missed] / matches - rate) < 5 * (rate * (1 - rate) / matches) ** 0.5


def test_classroom_page_quotes_the_choice_results():
    saved = json.loads(Path(printed_match.__file__).with_name("results.json").read_text())
    r = saved["printed_choices"]
    page = " ".join(Path(printed_match.__file__).with_name("classroom.md").read_text().split())
    for text in (
        f"it turns up in {r['matters_rate']:.2%} of hands",
        f"{r['mean_stake_if_matters']:.2f} on average",
        f"Never spots 3 + 7 | {r['forgotten_pair_costs']:.2f} |",
        f"Takes every center match first | {r['worst_order_costs']:.2f} |",
        f"Never spots 5 + 5 | {r['forgotten_fives_costs']:.2f} |",
        f"Picks any legal pair | {r['random_order_costs']:.2f} |",
        f"leaves one showing in {r['forgotten_pair_shows']:.2%} of hands",
        f"five rounds {r['forgotten_pair_shows_in_five']:.2%} of the time",
        f"improves {r['forgotten_pair_match']['improved']:.2%} of five-round matches",
    ):
        assert text in page, text
    assert set(r["by_stake"]) == {"0", "1", "2", "3"}  # "between one and three cards"
    proof = saved["hand_proof"]
    notes = Path(printed_match.__file__).with_name("proof-notes.md").read_text()
    assert f"{proof['ten'] + proof['pair']:,} go" in notes and sum(proof.values()) == 10854
