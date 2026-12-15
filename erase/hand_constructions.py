"""Check the proposed finite constructions against the independent certificate checker.

    python3 -B erase/hand_constructions.py

This preserves a second construction of the seven- and eight-card witnesses.
It imports the independent certificate checker and state enumerator, not the
original expression solver. It does not certify the exposition of a hand proof.
"""

import argparse
import re
import sys
from collections import Counter
from itertools import combinations, combinations_with_replacement
from pathlib import Path

EXCEPTION = (1, 6, 6, 7, 7, 7, 7)
DIGITS = range(1, 10)
PARTNERS = (
    "23467",
    "19",
    "25689",
    "135789",
    "",
    "135789",
    "125689",
    "134579",
    "234567",
)
EDGES = [
    "12",
    "14",
    "16",
    "17",
    "29",
    "36",
    "38",
    "39",
    "48",
    "49",
    "67",
    "69",
    "78",
    "79",
]
SPECIAL_FOUR = {"1234": "2*(1+4)", "1678": "1+7+8-6", "2479": "2*7-4", "3689": "3*6-8"}
PAIR_EXTRAS = ("5*(1+1)", "2*(2+3)", "2+2*4", "2*(7-2)", "1+3*3")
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
OUT = {
    "14": "7",
    "16": "3",
    "17": "2",
    "36": "8",
    "38": "5",
    "39": "2",
    "49": "35",
    "67": "9",
    "69": "57",
    "78": "59",
    "79": "56",
}
THREE = {
    "143": "3*4-1-1",
    "365": "3*6-5-3",
    "389": "3*(9-3)-8",
    "395": "9+9-5-3",
    "497": "4*7-9-9",
    "675": "5+6+6-7",
    "781": "1+8+8-7",
    "792": "2*(7+7-9)",
}
MIXED = (
    "1+3+6",
    "1+2+7",
    "4+7-1",
    "3*6-8",
    "5+8-3",
    "3+9-2",
    "4+9-3",
    "5+9-4",
    "7+9-6",
    "6+9-5",
    "7+8-5",
    "8+9-7",
    "5*(9-7)",
)
LAST = {
    "1166667": "6+6-1-1",
    "1116667": "1+1+1+7",
    "1111667": "1+1+1+7",
    "1167777": "1+1+7+7-6",
    "1116777": "(1+1)*(6-1)",
    "1111677": "(1+1)*(6-1)",
    "1666677": "6+6+6-7*(7-6)-1",
    "1666777": "6+6+6-7-1",
    "6677778": "7+7+8-6-6",
    "6667778": "6+6+6-8",
    "6666778": "6+6+6-8",
}


def key(cards):
    return "".join(map(str, sorted(cards)))


def leaves(expr):
    return tuple(sorted(map(int, re.findall(r"\d+", expr))))


def check_tables(checker):
    partners = {x: set(map(int, s)) for x, s in enumerate(PARTNERS, 1)}
    for a in DIGITS:
        permitted = set()
        for b in DIGITS:
            if a == b or a == 5 or a + b == 10 or a * b == 10:
                continue
            if (
                2 * a + b == 10
                or abs(2 * a - b) == 10
                or any(leaves(f) == tuple(sorted((a, a, b))) for f in PAIR_EXTRAS)
            ):
                continue
            permitted.add(b)
        assert permitted == partners[a], (a, permitted)
    edges = [(a, b) for a, b in combinations(DIGITS, 2) if b in partners[a] and a in partners[b]]
    assert [key(p) for p in edges] == EDGES
    triangles = [t for t in combinations(DIGITS, 3) if all(p in edges for p in combinations(t, 2))]
    assert [key(t) for t in triangles] == ["167", "369", "679"]
    assert [set.intersection(*(partners[x] for x in t)) for t in triangles] == [
        set(),
        {5},
        {5},
    ]
    for a, b in edges:
        common = partners[a] & partners[b]
        discarded = {z for z in common if any(leaves(f) == tuple(sorted((a, b, z))) for f in MIXED)}
        assert key(discarded) == OUT.get(key((a, b)), ""), (a, b, discarded)
        for z in common - discarded:
            hand = (a, a, a, b, b, b, z)
            if not checker.in_families(hand):
                assert key((a, b)) + str(z) in THREE or key((a, b, z)) in ("167", "678")
    residual = []
    for four in combinations(DIGITS, 4):
        if any(a + b == 10 or a * b == 10 for a, b in combinations(four, 2)):
            continue
        if not any(a + b + c == 10 or b + c - a == 10 for a, b, c in combinations(four, 3)):
            residual.append(key(four))
    assert residual == list(SPECIAL_FOUR)
    for group in (
        PAIR_EXTRAS,
        MIXED,
        TWO.values(),
        SPECIAL_FOUR.values(),
        THREE.values(),
        LAST.values(),
    ):
        for expr in group:
            assert checker.value(expr, []) == 10, expr


def finish(hand, expr):
    rest = list(hand)
    for v in leaves(expr):
        rest.remove(v)
    if not rest:
        return expr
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


def seven(h):
    if 10 in h:
        return finish(h, "10")
    for a, b in combinations(h, 2):
        if a + b == 10 or a * b == 10:
            return finish(h, f"{a}+{b}" if a + b == 10 else f"{a}*{b}")
    reps = sorted(x for x in set(h) if h.count(x) >= 2)
    if len(set(h)) >= 4:
        for r in reps:
            rest = list(h)
            rest.remove(r)
            rest.remove(r)
            d = sorted(set(rest))
            if len(d) >= 4:
                for a, b, c in combinations(d[:4], 3):
                    if a + b + c == 10:
                        return finish(h, f"{a}+{b}+{c}")
                    if b + c - a == 10:
                        return finish(h, f"{b}+{c}-{a}")
                return finish(h, SPECIAL_FOUR[key(d[:4])])
    for a in reps:
        for b in sorted(set(h) - {a}):
            if a + a + b == 10:
                return finish(h, f"{a}+{a}+{b}")
            if a + a - b == 10:
                return finish(h, f"{a}+{a}-{b}")
            for f in PAIR_EXTRAS:
                if leaves(f) == tuple(sorted((a, a, b))):
                    return finish(h, f)
    if len(set(h)) == 4:
        assert set(h) in ({3, 5, 6, 9}, {5, 6, 7, 9})
        return finish(h, "6+9-5")
    if len(set(h)) == 2:
        return finish(h, TWO[key(reps)] if key(reps) in TWO else TWO[key(h)])
    if len(reps) == 3:
        return finish(h, {"167": "6+6-1-1", "679": "7+9-6"}[key(reps)])
    for expr in MIXED:
        if set(leaves(expr)) == set(h):
            return finish(h, expr)
    (z,) = set(h) - set(reps)
    code = key(reps) + str(z)
    return finish(h, THREE[code] if code in THREE else LAST[key(h)])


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
