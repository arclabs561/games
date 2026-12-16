"""Coverage and attack/defense scores (pokemon/scoring.py, which pokemon.ipynb imports)."""

from fractions import Fraction
from itertools import combinations

import pytest
from scipy.stats import percentileofscore

from pokemon import figures
from pokemon.pokemon_types import gen6
from pokemon.scoring import (
    CHART,
    SUPER,
    TYPES,
    best_coverage_scores,
    by_typing,
    conflict,
    coverage_score,
    covers,
    hits,
    incoming,
    multiplier,
    outgoing,
    percentile,
    pokemon_scores,
    pokemon_table,
    random_teams,
    raw_scores,
    rescaled,
    starter,
    typing_scores,
)


def test_chart_is_the_generation_6_chart_with_neutral_entries_written_out():
    assert len(TYPES) == 18
    for a in TYPES:
        for d in TYPES:
            assert CHART[a][d] == gen6[a].get(d, 1.0)
    assert sum(CHART[a][d] != 1 for a in TYPES for d in TYPES) == 120


def test_multiplier_of_a_pair_is_the_product():
    assert multiplier("ice", ("dragon", "flying")) == 4
    assert multiplier("electric", ("ground", "water")) == 0
    assert multiplier("fire", ("fire", "water")) == Fraction(1, 4)


def test_single_type_cover_can_miss_a_dual_type():
    attacks = ("dark", "electric", "fighting", "flying", "ground", "ice", "poison")
    assert hits(attacks, SUPER) == set(TYPES)
    defender = ("water", "ground")
    assert multiplier("electric", defender) == 0
    assert CHART["ice"]["ground"] == 2 and CHART["ice"]["water"] == Fraction(1, 2)
    assert max(multiplier(a, defender) for a in attacks) == 1


def test_hits_unions_over_attackers():
    assert hits(["bug"], SUPER) == {"grass", "psychic", "dark"}
    assert hits(["normal", "fighting"], Fraction(0)) == {"ghost"}


def brute_covers(k):
    """Covers by the definition, without `hits`."""
    return [
        c
        for c in combinations(sorted(TYPES), k)
        if all(any(gen6[a].get(d, 1.0) == 2.0 for a in c) for d in TYPES)
    ]


def test_no_six_types_cover_and_ten_sets_of_seven_do():
    assert covers(6) == brute_covers(6) == []
    seven = covers(7)
    assert seven == brute_covers(7)
    assert len(seven) == 10
    assert all({"fighting", "ground"} <= set(s) for s in seven)


def test_coverage_score_by_hand_and_the_best_sets():
    # Ground: super-effective on 5 types, resisted by Grass and Bug, no effect on Flying.
    assert coverage_score(["ground"]) == 10 - 2 - 2
    top, best = best_coverage_scores(7)
    assert top == 18 and len(best) == 16
    assert [len(s) for s in best].count(6) == 4
    assert all(coverage_score(s) == 18 for s in best)


def test_outgoing_incoming_and_conflict():
    assert outgoing(("ghost", "ice"))["normal"] == 1
    assert min(outgoing(("ground", "ice")).values()) == 1
    assert incoming(("fairy", "ice"))["steel"] == 4
    assert sum(incoming(("fairy", "steel")).values()) == Fraction(53, 4)
    assert conflict(("fighting", "ice")) == Fraction(29, 2)
    assert conflict(("water",)) == 0
    assert raw_scores(("normal",)) == (
        sum(CHART["normal"].values()),
        -sum(incoming(("normal",)).values()),
    )


def test_rescaled_and_percentile_match_their_definitions():
    assert rescaled([Fraction(1), Fraction(3), Fraction(2)]) == [0, 1, Fraction(1, 2)]
    values = [1, 2, 2, 4, 7, 7, 7]
    for x in (0, 1, 2, 3, 7, 8):
        assert percentile(values, x) == pytest.approx(percentileofscore(values, x))


@pytest.fixture(scope="module")
def gen7():
    table = pokemon_table(7)
    groups = by_typing(table)
    scores = typing_scores(list(groups))
    return table, groups, scores, pokemon_scores(table, scores)


def test_the_notebook_numbers(gen7):
    table, groups, scores, poke = gen7
    assert (len(table), len(groups)) == (955, 146)
    best_defense = max(scores, key=lambda t: scores[t][1])
    assert best_defense == ("fairy", "steel") and scores[best_defense][1] == 1
    assert round(poke["blissey"][0], 1) == 83.2
    assert [round(p, 1) for p in poke["toxapex"]] == [66.9, 81.2]
    combined = {name: s + c for name, (s, c) in poke.items()}
    assert round(percentile(list(combined.values()), combined["toxapex"]), 1) == 90.2
    starters = [r for r in table if starter(r["ndex"], final=True) and not r["mega"]]
    assert max(starters, key=lambda r: combined[r["name"]])["name"] == "empoleon"


def test_starter_blocks():
    assert [n for n in range(1, 10) if starter(n)] == list(range(1, 10))
    assert [n for n in range(720, 735) if starter(n, final=True)] == [724, 727, 730]
    assert not starter(10) and not starter(151)


def test_random_teams_are_seeded_means(gen7):
    _, groups, _, _ = gen7
    teams = random_teams(list(groups), 5, seed=1)
    assert teams == random_teams(list(groups), 5, seed=1)
    lone = random_teams([("water",)], 1, seed=0, size=1)
    assert lone == [raw_scores(("water",))]


def test_committed_svgs_are_what_the_script_writes(tmp_path):
    figures.main(tmp_path)
    for name in figures.FIGURES:
        assert (tmp_path / name).read_bytes() == (figures.HERE / "figures" / name).read_bytes(), (
            name
        )


def test_seven_disjoint_weakness_lists_prove_the_cover_lower_bound():
    # A matching upper bound is checked on every defender, not only the witnesses.
    witnesses = {
        "normal": {"fighting"},
        "electric": {"ground"},
        "water": {"electric", "grass"},
        "psychic": {"bug", "ghost", "dark"},
        "bug": {"fire", "flying", "rock"},
        "dragon": {"ice", "dragon", "fairy"},
        "fairy": {"poison", "steel"},
    }
    for defender, attackers in witnesses.items():
        assert {a for a in TYPES if gen6[a].get(defender, 1) == 2} == attackers
    for left, right in combinations(witnesses.values(), 2):
        assert left.isdisjoint(right)
    cover = ("dark", "electric", "fighting", "flying", "ground", "ice", "poison")
    assert len(cover) == len(witnesses) == 7
    assert all(any(gen6[a].get(d, 1) == 2 for a in cover) for d in TYPES)


def test_historical_score_penalizes_an_unused_option():
    assert coverage_score(("ground",)) == 6
    assert coverage_score(("ground", "normal")) == 2
    before = outgoing(("ground",))
    after = outgoing(("ground", "normal"))
    assert before["flying"] == 0 and after["flying"] == 1
    assert before["rock"] == after["rock"] == 2
    assert all(after[d] >= before[d] for d in TYPES)


def test_best_available_attack_never_penalizes_an_added_option():
    # Every one- and two-move set, each possible added move, every defender.
    # For larger sets the same max(x, new_option) argument applies inductively.
    for size in (1, 2):
        for moves in combinations(TYPES, size):
            before = outgoing(moves)
            for extra in TYPES:
                after = outgoing((*moves, extra))
                for defender in TYPES:
                    assert after[defender] >= before[defender]
                    assert after[defender] == max(before[defender], CHART[extra][defender])


def test_one_more_ground_hit_reverses_the_defense_comparison():
    fairy = incoming(("fairy", "steel"))
    flying = incoming(("flying", "steel"))
    assert (sum(fairy.values()), sum(flying.values())) == (Fraction(53, 4), Fraction(27, 2))
    assert (fairy["ground"], flying["ground"]) == (2, 0)
    assert (sum(fairy.values()) + fairy["ground"], sum(flying.values()) + flying["ground"]) == (
        Fraction(61, 4),
        Fraction(27, 2),
    )


def test_starter_rank_reversal_changes_only_the_reference_population(gen7):
    from pokemon.score_sensitivity import OUT, comparisons, report

    table, groups, _, original = gen7
    starters = [r for r in table if starter(r["ndex"], final=True) and r["name"] == r["species"]]
    assert len(starters) == 21
    assert len([r for r in table if starter(r["ndex"], final=True) and not r["mega"]]) == 23

    def rank(values, value):
        # Average the one-based positions in the sorted tied block, exactly.
        positions = [i + 1 for i, x in enumerate(sorted(values)) if x == value]
        return Fraction(100 * sum(positions), len(positions) * len(values))

    exact = []
    for stats, types in ((table, groups), (starters, groups), (starters, by_typing(starters))):
        raw = {t: raw_scores(t) for t in types}
        spans = [max(s[i] for s in raw.values()) - min(s[i] for s in raw.values()) for i in (0, 1)]
        cover = {t: a / spans[0] + d / spans[1] for t, (a, d) in raw.items()}
        totals = [r["total"] for r in stats]
        exact.append(
            {
                r["name"]: (
                    rank(totals, r["total"]),
                    rank(list(cover.values()), cover[r["typing"]]),
                )
                for r in starters
            }
        )
    rows = comparisons()
    assert rows[0]["parts"] == {r["name"]: original[r["name"]] for r in starters}
    for values, row in zip(exact, (rows[0], rows[3], rows[5]), strict=True):
        for name, parts in values.items():
            assert row["parts"][name] == pytest.approx(tuple(map(float, parts)))
        assert row["reversals"] == sum(
            (sum(values[a]) - sum(values[b])) * (sum(exact[0][a]) - sum(exact[0][b])) < 0
            for a, b in combinations(values, 2)
        )
    assert rows[0]["ranked"][0] == "empoleon"
    assert rows[3]["ranked"][0] == rows[5]["ranked"][0] == "infernape"
    assert rows[3]["reversals"] == 35 and rows[5]["reversals"] == 32
    assert all(exact[0][name][1] == exact[1][name][1] for name in exact[0])
    assert exact[1]["infernape"][0] - exact[1]["empoleon"][0] == Fraction(100, 3)
    assert rows[1]["reversals"] == rows[2]["reversals"] == rows[4]["reversals"] == 0
    assert OUT.read_text() == report()
