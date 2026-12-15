"""One interruption, with the defender's information kept fixed at the decision."""

from fractions import Fraction
from itertools import combinations
from pathlib import Path

from yugioh import rabbit


def test_physical_cards_with_cost_paid_before_the_response():
    cards = "RGGWWW..."
    deck = set(range(len(cards)))
    stop = save = revealed = direct = Fraction(0)
    rows = {}
    for h in combinations(deck, 2):
        opening = set(h)
        safe = any(cards[i] == "G" and cards[j] != "." for i, j in combinations(h, 2))
        # Check both summon orders. The physical index of G carries no meaning.
        safe |= any(cards[j] == "G" and cards[i] != "." for i, j in combinations(h, 2))
        stopped = allowed = outcomes = 0
        for b in combinations(deck - opening, 2):
            left = deck - opening - set(b)
            fetch = any(cards[i] == "R" for i in h) and sum(cards[i] == "W" for i in left) >= 2
            for drawn in left:
                final = opening | {drawn}
                goblin = any(
                    cards[i] == "G" and any(cards[j] != "." for j in final - {i}) for i in final
                )
                outcomes += 1
                stopped += safe or fetch
                allowed += goblin
        p_stop, p_save = Fraction(stopped, outcomes), Fraction(allowed, outcomes)
        direct += safe
        stop += 1 if safe else p_stop
        save += 1 if safe else p_save
        revealed += 1 if safe else min(p_stop, p_save)
        counts = tuple(sum(cards[i] == c for i in h) for c in "RGW.")
        rows[counts] = (safe, p_stop, p_save)
    total = len(list(combinations(deck, 2)))
    expected = {
        "direct": direct / total,
        "stop Pot": stop / total,
        "save for Rabbit": save / total,
        "revealed hand": revealed / total,
        "hidden hand": min(stop, save) / total,
    }
    assert rabbit.ash_rates((1, 2, 3, 3), 2, 2, 1) == expected
    for hand, _, safe, stopped, allowed in rabbit.ash_choices((1, 2, 3, 3), 2, 2, 1):
        assert rows[hand] == (safe, stopped, allowed)


def test_two_openings_need_opposite_replies_and_banish_cost_survives_negation():
    rows = {h: (stopped, allowed) for h, _, _, stopped, allowed in rabbit.ash_choices()}
    # Rabbit and one Warwolf need both other wolves to survive the ten-card cost.
    # Marginally, either of two Goblins among the two drawn cards also makes a pair.
    assert rows[1, 0, 1, 2] == (Fraction(60, 119), Fraction(67, 595))
    # Goblin alone needs to draw any of the other five monsters. A negated Pot draws none.
    assert rows[0, 1, 0, 3] == (0, Fraction(32, 119))


def test_full_deck_rates_and_written_table():
    rates = rabbit.ash_rates()
    assert rates["hidden hand"] == rates["stop Pot"] == Fraction(1250786, 9787869)
    assert rates["revealed hand"] == Fraction(724322, 9787869)
    assert rates["direct"] < rates["revealed hand"] < rates["hidden hand"]
    assert rates["hidden hand"] < rates["save for Rabbit"]
    assert (
        Path(rabbit.__file__).parent / "results/rabbit-ash.md"
    ).read_text() == rabbit.ash_report()
