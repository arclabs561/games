"""Dealt hands played by a second method, against the exact counter in erase/exact_play.py."""

import random
from collections import Counter
from functools import cache

import exact_play

from erase import make, solve


def groups(hand, center, minus):
    """Bitmasks of hand cards that form a group, with or without one center card.

    With + only, a group is a set of cards that sums to 10. With + and -, brackets
    reach every choice of signs with at least one plus, so a set makes 10 exactly
    when some of its cards sum to (total + 10) / 2.
    """
    n = len(hand)
    total = [0] * (1 << n)
    for mask in range(1, 1 << n):
        low = mask & -mask
        total[mask] = total[mask ^ low] + hand[low.bit_length() - 1]
    out = []
    for mask in range(1, 1 << n):
        size = bin(mask).count("1")
        if not minus:
            ok = (size > 1 and total[mask] == 10) or any(total[mask] + c == 10 for c in center)
        else:
            parts = set()
            sub = mask
            while True:
                parts.add(total[sub])
                if sub == 0:
                    break
                sub = (sub - 1) & mask
            ok = False
            for c in [None] + sorted(set(center)):
                if size + (c is not None) < 2:
                    continue
                t = total[mask] + (c or 0) + 10
                if t % 2 == 0 and (t // 2 in parts or (c is not None and t // 2 - c in parts)):
                    ok = True
                    break
        if ok:
            out.append(mask)
    return out


def most_erased(n, gs):
    """The largest number of hand cards that disjoint groups can erase."""
    best = [0] * (1 << n)
    size = {g: bin(g).count("1") for g in gs}
    for mask in range(1, 1 << n):
        low = mask & -mask
        b = best[mask ^ low]
        for g in gs:
            if g & low and g & mask == g:
                b = max(b, size[g] + best[mask ^ g])
        best[mask] = b
    return best[-1]


@cache
def chain(ms):
    """Values of running totals: start with one card, then +c, -c or xc, one card at a time."""
    if len(ms) == 1:
        return frozenset(ms)
    out = set()
    for i in range(len(ms)):
        if i and ms[i] == ms[i - 1]:
            continue
        c = ms[i]
        for v in chain(ms[:i] + ms[i + 1 :]):
            out |= {v + c, v - c, v * c}
    return frozenset(out)


def full_groups(hand, center, makes10, largest=8):
    """Bitmasks of hand cards that form a group of at most `largest` cards under +, - and x."""
    out = []
    for mask in range(1, 1 << len(hand)):
        cards = [hand[i] for i in range(len(hand)) if mask >> i & 1]
        for c in [None] + sorted(set(center)):
            group = tuple(sorted(cards + ([c] if c is not None else [])))
            if 2 <= len(group) <= largest and makes10(group):
                out.append(mask)
                break
    return out


def left_after_pairs(hand, center):
    """Cards left after every hand pair and then every center match."""
    count = Counter(hand)
    rest = []
    for a in range(5):
        x, y = count[a], count[10 - a]
        if 10 - a not in center:
            rest += [a] * (x - min(x, y))
        if a not in center:
            rest += [10 - a] * (y - min(x, y))
    if count[5] % 2 and 5 not in center:
        rest.append(5)
    return tuple(sorted(rest))


def test_every_rule_agrees_on_dealt_hands():
    bits: dict[tuple[int, ...], int] = {
        center: 1 << i for i, center in enumerate(exact_play.CENTERS)
    }
    seen = Counter()
    for seed, low in ((1, 0), (2, 1)):
        rng = random.Random(seed)
        deck = [v for v in range(low, 11) for _ in range(4)]
        for _ in range(500):
            deal = rng.sample(deck, 11)
            hand, center = tuple(sorted(deal[:7])), tuple(sorted(deal[7:]))
            packings = {
                "addition": groups(hand, center, False),
                "plus_minus": groups(hand, center, True),
                "at_most_3": full_groups(hand, center, lambda g: make(g, 10), 3),
                "at_most_4": full_groups(hand, center, lambda g: make(g, 10), 4),
                "running": full_groups(hand, center, lambda g: 10 in chain(g)),
            }
            masks = dict(zip(exact_play.RULES, exact_play.clearing(hand), strict=True))
            for rule, packing in packings.items():
                clears = most_erased(7, packing) == 7
                assert clears == bool(masks[rule] & bits[center]), (rule, hand, center)
                seen[rule, clears] += 1
            rest = left_after_pairs(hand, center)
            clears = not rest or solve(rest, center) is not None
            assert clears == bool(exact_play.greedy(hand) & bits[center]), (hand, center)
            seen["greedy", clears] += 1
    # Both answers came up, so the agreement is not empty.
    for rule in ("addition", "plus_minus", "at_most_3", "greedy"):
        assert seen[rule, True] and seen[rule, False], rule


def test_grouping_helpers():
    # puzzle 3: with + and -, three odd hand cards and no odd center card leave one card
    assert most_erased(7, groups([1, 2, 3, 4, 6, 7, 8], [2, 4, 6, 8], True)) == 6
    # addition only: three pairs, and the 5 pairs with the center 5
    assert most_erased(7, groups([1, 2, 3, 5, 7, 8, 9], [0, 0, 0, 5], False)) == 7
    # a 10 can only be erased with 0s under addition
    assert most_erased(1, groups([10], [1, 2, 3, 4], False)) == 0
    assert most_erased(1, groups([10], [0, 2, 3, 4], False)) == 1
