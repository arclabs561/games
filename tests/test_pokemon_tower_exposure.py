import math
from fractions import Fraction

import pytest

from pokemon.tower_exposure import exposure


def brute(sets, tickets, target):
    q, r = divmod(65536, len(tickets))
    weights = [q + (i < r) for i in range(len(tickets))]

    def walk(chosen):
        if len(chosen) == 3:
            return Fraction(any(sets[tickets[i]]["species"] == target for i in chosen))
        available = [
            i
            for i, k in enumerate(tickets)
            if k <= 849
            and all(
                sets[k]["species"] != sets[tickets[j]]["species"]
                and (sets[k]["item"] == "NONE" or sets[k]["item"] != sets[tickets[j]]["item"])
                for j in chosen
            )
        ]
        total = sum(weights[i] for i in available)
        return sum(
            (Fraction(weights[i], total) * walk(chosen + [i]) for i in available), Fraction()
        )

    return walk([])


def test_exact_modulo_duplicate_tickets_and_rejection():
    sets = {
        i: dict(species=s, item=item)
        for i, (s, item) in enumerate(
            [("A", "X"), ("A", "Y"), ("B", "X"), ("C", "NONE"), ("D", "NONE"), ("E", "Y")]
        )
    }
    sets[850] = dict(species="A", item="NONE")
    tickets = [0, 1, 1, 2, 3, 4, 5, 850, 850]
    for target in "ABCDEF":
        actual = exposure(sets, tickets, lambda m, target=target: m["species"] == target)
        assert math.isclose(actual, float(brute(sets, tickets, target)), abs_tol=1e-14)


def test_none_items_can_repeat():
    sets = {i: dict(species=str(i), item="NONE") for i in range(4)}
    assert exposure(sets, list(sets), lambda m: m["species"] == "0") == 0.75


def test_impossible_party_is_rejected():
    sets = {i: dict(species=str(i), item="X") for i in range(4)}
    with pytest.raises(ValueError, match="second"):
        exposure(sets, list(sets), lambda m: True)
