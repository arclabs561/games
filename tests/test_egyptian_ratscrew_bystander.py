"""Check the finite escape and infinite continuation in the two separate rules engines."""

import json
import random
from collections import Counter
from fractions import Fraction

import pytest

from egyptian_ratscrew import bystander
from egyptian_ratscrew.game import play_game


class ChosenSlaps(random.Random):
    def __init__(self, winners):
        super().__init__(0)
        self.winners = iter(winners)
        self.used = 0

    def choices(self, population, weights=None, *, cum_weights=None, k=1):
        assert k == 1
        self.used += 1
        return [next(self.winners)]


def test_records_are_current():
    assert json.loads(bystander.RESULTS.read_text()) == json.loads(json.dumps(bystander.findings()))


def test_empty_seat_can_make_the_old_trap_end():
    result = bystander.trace(bystander.FINISH)
    assert len(result["cards"]) == 26 and result["winner"] == 1
    assert result["decisions"] == [{"card": 15, "winner": 3}, {"card": 24, "winner": 1}]
    assert result["fair_probability"] == "1/9"
    rng = ChosenSlaps(bystander.FINISH)
    game = play_game([1, 1, 1], rng, hands=bystander.HANDS)
    assert (game.cards, game.winner, rng.used) == (26, 0, 2)


def test_incomplete_certificate_is_rejected():
    with pytest.raises(ValueError, match="another slap winner"):
        bystander.trace((2,))


@pytest.mark.parametrize("winners,finish", [((1, 1), True), ((2,), False)])
def test_balanced_deal_has_both_outcomes(winners, finish):
    result = bystander.trace(winners, bystander.BALANCED)
    rng = ChosenSlaps(winners)
    game = play_game([1, 1, 1], rng, hands=bystander.BALANCED, max_cards=250)
    if finish:
        assert (game.cards, game.winner, rng.used) == (31, 1, 2)
        assert result["decisions"] == [
            {"card": 24, "winner": 2},
            {"card": 29, "winner": 2},
        ]
    else:
        # Replay beyond three full cycles. Any further slap exhausts the fixed schedule.
        assert (game.cards, game.winner, rng.used) == (250, None, 1)
        assert (result["loop_at"], result["loop_length"]) == (28, 54)
        assert result["decisions"] == [{"card": 24, "winner": 3}]


def test_player_two_taking_the_first_slap_makes_the_second_slap_decisive():
    # Every possible second winner. When there is a third slap, try all three
    # winners, using a schedule that raises if there is ever a fourth.
    for second, lengths in enumerate(((35, 46, 46), (31,), (49, 49, 36))):
        for third, length in enumerate(lengths):
            order = (1, second) if second == 1 else (1, second, third)
            path = bystander.trace(order, bystander.BALANCED)
            rng = ChosenSlaps(order)
            game = play_game([1, 1, 1], rng, hands=bystander.BALANCED)
            assert (game.cards, game.winner, rng.used) == (length, second, len(order))
            assert path["winner"] == second + 1 and len(path["cards"]) == length
            assert path["decisions"][1]["card"] == 29


def test_exact_chances_mix_all_three_first_winners():
    result = bystander.fair_shuffle()
    given = [Fraction(p) for p in result["given_first_winner"]]
    assert given == [Fraction(31217, 1583095), 0, 1]
    assert sum(given) / 3 == Fraction(result["displayed"]) == Fraction(538104, 1583095)
    assert Fraction(result["infinite"]) == Fraction(54219031, 2154275676)
    assert [result[k] for k in ("certain_loop", "certain_end", "mixed")] == [12, 462, 282]


def test_balanced_hand_is_one_uniform_shuffle_outcome():
    from egyptian_ratscrew.termination import deals, start

    deck = [card for hand in bystander.BALANCED for card in hand]
    # All physical orders are equally likely. Equal-rank cards may exchange labels.
    total = found = 0
    grouped = Counter()
    for state, weight in deals(deck, 3):
        total += weight
        grouped[bystander.normalize(state)] += weight
        if state == start(bystander.BALANCED):
            found += weight
    assert (found, total) == (4, 362880)
    assert len(grouped) == 756 and set(grouped.values()) == {480}
    assert set(grouped) == set(bystander.patterns())
    result = bystander.findings()["balanced"]
    assert result["deal_probability"] == "1/90720"
    assert result["shuffle_loop_bound"] == "1/272160"
