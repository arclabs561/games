"""The hand proof that seven nonzero cards make ten, followed step by step.

    python3 -B erase/hand_constructions.py

`seven` takes the cases in the order of the paper's appendix and fails if a hand falls outside
them or a recipe does not leave what the proof says it leaves. It imports the independent
certificate checker and state enumerator, not the original expression solver.
"""

import argparse
import re
import sys
from collections import Counter
from itertools import combinations, combinations_with_replacement
from pathlib import Path

EXCEPTION = (1, 6, 6, 7, 7, 7, 7)
SINGLES = [x for x in range(1, 10) if x != 5]  # values that can repeat once 5 + 5 is gone
# Four different values, no two of them making ten. With a 5, use one of FIVE.
FIVE = ("1+4+5", "5+6-1", "5+9-4", "6+9-5", "5+8-3", "7+8-5")
FOUR = {
    "1234": "2*(1+4)",
    "1236": "1+3+6",
    "1247": "1+2+7",
    "1267": "1+2+7",
    "1348": "3+8-1",
    "1368": "1+3+6",
    "1478": "4+7-1",
    "1678": "1+7+8-6",
    "2349": "3+9-2",
    "2369": "3+9-2",
    "2479": "2*7-4",
    "2679": "7+9-6",
    "3489": "4+9-3",
    "3689": "3*6-8",
    "4789": "8+9-7",
    "6789": "8+9-7",
}
# Two copies of the first value and one of the second.
DOUBLE = {
    1: {5: "5*(1+1)", 8: "1+1+8"},
    2: {3: "2*(2+3)", 4: "2+2*4", 6: "2+2+6", 7: "2*(7-2)"},
    3: {1: "1+3*3", 4: "3+3+4"},
    4: {2: "2+4+4"},
    6: {2: "6+6-2"},
    7: {4: "7+7-4"},
    8: {6: "8+8-6"},
    9: {8: "9+9-8"},
}
# Two repeated values that no recipe in DOUBLE joins, then the third value. FAMILY marks hands
# that never make ten; HANDS lists the recipes for 1, 6, 7 and 6, 7, 8.
FAMILY, HANDS = "family", "hands"
THIRD = {
    "12": {},
    "14": {3: "3*4-1-1", 7: "4+7-1"},
    "16": {3: "1+3+6", 7: HANDS},
    "17": {2: "1+2+7", 6: HANDS},
    "29": {},
    "36": {5: "3*6-5-3", 8: "3*6-8", 9: FAMILY},
    "38": {5: "5+8-3", 9: "3*(9-3)-8"},
    "39": {2: "3+9-2", 5: "9+9-5-3", 6: FAMILY},
    "48": {1: FAMILY, 3: FAMILY, 5: FAMILY, 7: FAMILY, 9: FAMILY},
    "49": {3: "4+9-3", 5: "5+9-4", 7: "4*7-9-9"},
    "67": {1: HANDS, 5: "5+6+6-7", 8: HANDS, 9: "7+9-6"},
    "69": {3: FAMILY, 5: "6+9-5", 7: "7+9-6"},
    "78": {1: "1+8+8-7", 5: "7+8-5", 9: "8+9-7"},
    "79": {2: "2*(7+7-9)", 5: "5*(9-7)", 6: "7+9-6"},
}
SPECIAL = {
    "1111677": "(1+1)*(6-1)",
    "1116777": "(1+1)*(6-1)",
    "1167777": "1+1+7+7-6",
    "1666677": "6+6+6-7*(7-6)-1",
    "1666777": "6+6+6-7-1",
    "6666778": "6+6+6-8",
    "6667778": "6+6+6-8",
    "6677778": "7+7+8-6-6",
}
TWO = {
    "12": "2*(1+2+2)",
    "14": "1+1+4+4",
    "16": "6+6-1-1",
    "17": "1+1+1+7",
    "29": "2*(9-2-2)",
    "38": "8+8-3-3",
    "49": "9+9-4-4",
    "6666777": "6*7-7-7-6-6-6",
    "6667777": "7+7+7+7-6-6-6",
    "7777888": "8+8+8-7-7",
    "7778888": "8+8+8*(8-7)-7-7",
    "7777999": "7+7+7*(9-7)-9-9",
    "7779999": "(9-7)*(7+7-9)",
}


def key(cards):
    return "".join(map(str, sorted(cards)))


def leaves(expr):
    return tuple(sorted(map(int, re.findall(r"\d+", expr))))


def makes_ten(a, b):
    return a + b == 10 or a * b == 10


def check_tables(checker):
    """Every table entry equals ten, and the tables have exactly the rows the proof derives."""
    recipes = [*FIVE, *FOUR.values(), *SPECIAL.values(), *TWO.values()]
    recipes += [e for row in DOUBLE.values() for e in row.values()]
    recipes += [e for row in THIRD.values() for e in row.values() if e not in (FAMILY, HANDS)]
    for expr in recipes:
        assert checker.value(expr, []) == 10, expr
    for a, row in DOUBLE.items():
        assert all(leaves(e) == tuple(sorted((a, a, b))) for b, e in row.items())
    # The squares argument: five different cards below eleven always have two equal sums.
    assert sum(k * k for k in range(1, 32, 2)) == 16 * 341
    assert max(sum(x * x for x in c) for c in combinations(range(1, 11), 5)) == 330 < 341
    for four in combinations(range(1, 10), 4):
        if not any(makes_ten(a, b) for a, b in combinations(four, 2)):
            assert (
                any(set(leaves(e)) <= set(four) for e in FIVE) if 5 in four else key(four) in FOUR
            )
    unjoined = {
        a: {b for b in range(1, 10) if b != a and not makes_ten(a, b) and b not in DOUBLE[a]}
        for a in SINGLES
    }
    edges = [(a, b) for a, b in combinations(SINGLES, 2) if b in unjoined[a] and a in unjoined[b]]
    assert [key(e) for e in edges] == list(THIRD)
    for a, b in edges:
        third = THIRD[key((a, b))]
        assert unjoined[a] & unjoined[b] == set(third), (a, b)
        for c, expr in third.items():
            assert (expr == FAMILY) == checker.in_families((a, a, a, b, b, b, c)), (a, b, c)
            assert expr in (FAMILY, HANDS) or set(leaves(expr)) == {a, b, c}


def finish(hand, expr, repeat=True):
    """Add a zero made from the unused cards. The proof usually finds it in a repeated card."""
    rest = list(hand)
    for v in leaves(expr):
        rest.remove(v)
    if not rest:
        return expr
    assert not repeat or len(set(rest)) < len(rest), (hand, expr, rest)
    seen = {}
    for size in range(len(rest) + 1):
        for sub in combinations(range(len(rest)), size):
            total = sum(rest[j] for j in sub)
            if total in seen:
                first = set(seen[total]) - set(sub)
                second = set(sub) - set(seen[total])
                assert first and second
                pos = "+".join(str(rest[j]) for j in sorted(first))
                neg = "+".join(str(rest[j]) for j in sorted(second))
                extra = "".join(f"*{v}" for j, v in enumerate(rest) if j not in first | second)
                return f"{expr}+(({pos})-({neg})){extra}"
            seen[total] = sub
    raise ValueError((hand, expr, rest))


def four_values(values):
    if 5 in values:
        return next(e for e in FIVE if set(leaves(e)) <= set(values))
    return FOUR[key(values[:4])]


def seven(h, cases=None):
    """Make ten from an eligible seven-card hand. `cases` tallies the step that settled it."""
    copies = Counter(h)
    values = sorted(copies)

    def step(name, expr, repeat=True):
        if cases is not None:
            cases[name] += 1
        return finish(h, expr, repeat)

    if 10 in h:
        return step("ten", "10", repeat=False)
    for a, b in combinations(h, 2):
        if makes_ten(a, b):
            return step("pair", f"{a}+{b}" if a + b == 10 else f"{a}*{b}", repeat=False)
    if len(values) >= 4:
        for r in values:
            others = [v for v in values if v != r or copies[r] > 2]
            if copies[r] >= 2 and len(others) >= 4:
                return step("four values", four_values(others))
        # Otherwise three values appear twice and one appears once.
        (single,) = [v for v in values if copies[v] == 1]
        if key(values) == "1678" and copies[8] == 2:
            return step("four values", "8+8-6")
        if key(values) == "4789" and single == 4:
            return step("four values", "7+7-4")
        # Either the recipe uses the single card, or the four values have two equal sums.
        return step("four values", four_values(values), repeat=False)
    for a in values:
        for b, expr in DOUBLE.get(a, {}).items():
            if copies[a] >= 2 and b in values:
                return step("two and one", expr)
    if len(values) == 2:
        expr = TWO.get(key(values)) or TWO[key(h)]
        return step("two values", expr)
    repeated = [v for v in values if copies[v] >= 2]
    a, b = repeated[:2]
    (c,) = set(values) - {a, b}
    expr = THIRD[key((a, b))][c]
    if expr != HANDS:
        return step("three values", expr)
    if copies[1] >= 2 and copies[6] >= 2:
        return step("listed", "6+6-1-1", repeat=False)  # may leave 1, 6, 7, where 1+6=7
    return step("listed", SPECIAL[key(h)])


def base_hands(checker):
    """The seven-card hands the proof must settle: legal, in neither family, not the exception."""
    for h in combinations_with_replacement(range(1, 11), 7):
        if max(Counter(h).values()) <= 4 and not checker.in_families(h) and h != EXCEPTION:
            yield h


def case_counts():
    import verify_certs as checker

    cases = Counter()
    for h in base_hands(checker):
        checker.check(h, {"uses": "all", "expr": seven(h, cases)})
    return dict(cases)


def reduce_hand(h):
    """Reduce a legal nonzero hand of at least eight cards outside both families.

    Reserve witnesses against the two modular obstructions. Of the remaining
    cards, take the two smallest distinct values a < b and substitute b-a.
    Four existing copies of b-a would include an unreserved one. It cannot
    be smaller than a or lie strictly between a and b. If b-a equals a,
    removing a makes room. The classroom note gives the exception repair.
    """

    def replace(a, b):
        rest = list(h)
        rest.remove(a)
        rest.remove(b)
        rest.append(b - a)
        return tuple(sorted(rest))

    special = [i for i, x in enumerate(h) if x in (2, 6, 10)]
    odds = [i for i, x in enumerate(h) if x % 2]
    reserve = set(special[:1] if special else odds[:2])
    reserve.add(next(i for i, x in enumerate(h) if x % 3))
    free = sorted({x for i, x in enumerate(h) if i not in reserve})
    a, b = free[:2]
    if replace(a, b) == EXCEPTION:
        assert 7 in free
        a, b = sorted((7, next(x for x in free if x != 7)))
    return replace(a, b), a, b


def whole_hand(h):
    """Lift the seven-card construction through positive-difference reductions."""
    if len(h) == 7:
        return seven(h)
    smaller, a, b = reduce_hand(h)
    expression = whole_hand(smaller)
    expression, count = re.subn(rf"\b{b - a}\b", f"({b}-{a})", expression, count=1)
    assert count == 1
    return expression


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("erase", nargs="?", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so all proof checks execute.")
    sys.path.insert(0, str(args.erase.resolve(strict=True)))
    import verify_certs as checker
    from smt.statespace import finals

    check_tables(checker)
    assert 10 not in finals(EXCEPTION)
    assert checker.value("1+7+7+7-6-6", []) == 10
    for n in (7, 8):
        solved = blocked = exceptional = 0
        for h in combinations_with_replacement(range(1, 11), n):
            if max(Counter(h).values()) > 4:
                continue
            if checker.in_families(h):
                blocked += 1
                continue
            if h == EXCEPTION:
                exceptional += 1
                continue
            if n == 8:
                smaller, a, b = reduce_hand(h)
                assert (
                    max(Counter(smaller).values()) <= 4
                    and not checker.in_families(smaller)
                    and smaller != EXCEPTION
                )
                expr = seven(smaller)
                expr, count = re.subn(rf"\b{b - a}\b", f"({b}-{a})", expr, count=1)
                assert count == 1
            else:
                expr = seven(h)
            checker.check(h, {"uses": "all", "expr": expr})
            solved += 1
        print(
            f"{n} cards: {solved:,} verified whole-hand expressions, {blocked} modular obstructions, {exceptional} exceptions"
        )
        assert (solved, exceptional) == {7: (10854, 1), 8: (22084, 0)}[n]


if __name__ == "__main__":
    main()
