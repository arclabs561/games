"""Check the grouped slap search against full per-card chains and physical deals."""

from collections import Counter
from itertools import permutations
from math import factorial, prod

import pytest

from egyptian_ratscrew import check_census as compact
from egyptian_ratscrew.game import CHANCES
from egyptian_ratscrew.termination import can_end, chain, moves, start
from egyptian_ratscrew.traps import components


@pytest.mark.parametrize("players", [2, 3])
@pytest.mark.parametrize(
    "deck",
    [(2, 3, "J", "Q"), (2, 2, 3, "J", "J"), (2, 2, 3, 3, "J", "J"), (2, 3, 4, "K", "A")],
)
def test_outcomes_against_full_card_chain(deck, players):
    c = chain(deck, players)
    good = can_end(c)
    # Repeatedly mark states that can lead into any state unable to finish.
    trap = {i for i, reaches_end in enumerate(good) if not reaches_end}
    while True:
        more = {i for i, out in enumerate(c.edges) if any(t in trap for _, t in out)}
        if more <= trap:
            break
        trap |= more
    ranks = Counter(deck)
    orbit = prod(
        factorial(n) for n in Counter(k for r, k in ranks.items() if r not in CHANCES).values()
    )
    raw = (
        sum(i not in trap for i in c.deals),
        sum(not good[i] for i in c.deals),
        sum(good[i] and i in trap for i in c.deals),
    )
    assert all(n % orbit == 0 for n in raw)
    slaps = any(
        any(len(c.edges[i]) > 1 for i in g) and all(t in set(g) for i in g for _, t in c.edges[i])
        for g in components(list(range(len(c.states))), c.edges)
    )
    assert compact.check(deck, players) == (*[n // orbit for n in raw], slaps)


def test_grouped_deals_have_equal_weights():
    deck = (2, 2, 3, 3, 4, 5, "J")
    counts = Counter(deck)
    grouped = Counter(
        compact.normalize(start([d[i::3] for i in range(3)]), counts)
        for d in set(permutations(deck))
    )
    generated = [
        compact.normalize(start([d[i::3] for i in range(3)]), counts)
        for d in compact.patterns(deck)
    ]
    assert len(generated) == len(set(generated)) == len(grouped) == 315
    assert set(generated) == set(grouped)
    assert set(grouped.values()) == {4}


def test_known_nine_card_deck_with_two_and_three_players():
    deck = (2, 2, 3, 4, 5, 6, 7, "J", "J")
    assert compact.check(deck) == (462, 12, 282, False)
    assert compact.check(deck, 2)[3] is True


def test_collection_boundary_is_required():
    state = start([(2,), ("J",), (3,)])
    with pytest.raises(ValueError, match="normalize only"):
        compact.normalize(state._replace(pile=(4,)), Counter((2, 3, 4, "J")))


def test_three_players_can_all_survive_in_a_slap_free_loop():
    state = start([("J", 4, 5), (2, "J", 6), (3, "J", 7)])
    path = [state]
    for _ in range(20):
        choices = moves(path[-1])
        assert len(choices) == 1
        path.append(choices[0][1])
    assert path[2] == path[20]
    assert all(all(s.hands) for s in path)
    # Nine cards swap three pairs of number ranks. Another nine undo the swap.
    swap = {2: 4, 4: 2, 3: 6, 6: 3, 5: 7, 7: 5, "J": "J"}
    renamed = tuple(tuple(swap[c] for c in h) for h in path[2].hands)
    assert path[11] == path[2]._replace(hands=renamed)


@pytest.fixture(scope="module")
def compiled_census(tmp_path_factory):
    from egyptian_ratscrew import census

    return census.build(tmp_path_factory.mktemp("deck-census"))


def test_compiled_census_uses_per_card_rules(compiled_census):
    from egyptian_ratscrew import census

    # The two engines compact positions differently, including the stopping
    # rule when one hand is left and the pile can still be slapped.
    decks = [
        (2, 2, 3, 3, "J", "J"),
        (2, 3, 4, 5, 6, "J", "J", "A"),
        (2, 2, 3, 4, 5, 6, 7, "J", "J"),
    ]
    for players in (2, 3):
        for require_all in (False, True):
            saved = census.count(compiled_census, decks, players, require_all)
            for d in decks:
                expected = compact.check(d, players, require_all=require_all)
                assert saved["by_deck"][" ".join(map(str, d))] == list(expected)


def test_record_matches_previous_census_and_fresh_decks(compiled_census):
    import json

    from egyptian_ratscrew import census, traps

    record = json.loads(census.RESULTS.read_text())
    previous = next(
        r for r in json.loads(traps.RESULTS.read_text()) if r["players"] == 2 and r["cards"] == 9
    )
    expected = {r["deck"] for r in previous["with_traps"]}
    assert set(record["9"]["two"]["by_deck"]) == set(record["9"]["three"]["by_deck"]) == expected
    for n in (9, 10):
        rows = record[str(n)]
        decks = traps.deck_types(n)
        for key in ("two", "three", "collect_all"):
            if key not in rows:
                continue
            saved = rows[key]
            assert saved["deck_types"] == len(decks)
            assert saved["patterns"] == sum(map(census.pattern_count, decks))
            by_deck = saved["by_deck"]
            assert saved["with_traps"] == len(by_deck)
            assert saved["with_trapped_deals"] == sum(v[1] > 0 for v in by_deck.values())
            assert saved["with_continuing_slaps"] == sum(v[3] for v in by_deck.values())
            # Include negative cases. Full rebuild: python -m egyptian_ratscrew.census
            selected = decks[::251]
            fresh = census.count(
                compiled_census, selected, 2 if key == "two" else 3, key == "collect_all"
            )
            for d in selected:
                name = " ".join(map(str, d))
                assert fresh["by_deck"].get(name) == by_deck.get(name)
        assert rows["both"] == len(rows["two"]["by_deck"].keys() & rows["three"]["by_deck"].keys())
    ten = record["10"]
    assert (ten["both"], ten["two"]["with_traps"], ten["three"]["with_traps"]) == (18, 18, 71)
    assert ten["three"]["with_trapped_deals"] == 18
    assert not ten["three"]["with_continuing_slaps"]


def test_only_one_ten_card_pattern_can_loop(compiled_census):
    import json
    from fractions import Fraction

    from egyptian_ratscrew import census

    deck = (2, 2, 3, 4, 5, 6, 7, "J", "J", "J")
    record = json.loads(census.RESULTS.read_text())
    assert compact.check(deck, 2) == (2520, 0, 0, False)
    assert compact.check(deck) == (2519, 0, 1, False)
    assert census.count(compiled_census, [deck], 2)["with_traps"] == 0
    witness = census.ten_card_witness(census.count(compiled_census, [deck], 3))
    assert json.loads(json.dumps(witness)) == record["ten_card_witness"]
    assert Fraction(witness["chance"]) == Fraction(1, 7560)
    s = start(census.TEN)
    assert len(moves(s)) == 1
    s = moves(s)[0][1]
    assert len(moves(s)) == 3
    s = moves(s)[2][1]
    path = [s]
    for _ in range(129):
        assert not all(not hand for hand in s.hands)
        options = moves(s)
        assert len(options) == 1
        s = options[0][1]
        path.append(s)
    assert path[9] == path[129]
    assert len(set(path[:129])) == 129


def test_coverage_rejects_missing_or_corrupt_rows():
    from egyptian_ratscrew import census

    deck = [(2, 3, 4, "J")]
    with pytest.raises(ValueError):
        census.summarize(deck, [])
    with pytest.raises(ValueError, match="coverage"):
        census.summarize(deck, ["0 0 0 0"])
