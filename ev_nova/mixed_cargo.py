"""Mixed integer cargo, Naev only. Keep the spending cap fixed on each leg."""

import json
from fractions import Fraction
from functools import lru_cache

from ev_nova import naev
from ev_nova.routes import best_route, capital_trade, check_certificate, trade_graph


def upper(a, b, cargo, cap):
    """An integer upper bound from fractional tons, allowing unused space."""
    # Relax tons to reals. Extreme solutions use one commodity or two
    # bracketing cap/cargo, counting an empty slot as a free commodity.
    low = [(0, 0)]
    high = []
    for c in sorted(a.keys() & b.keys()):
        p = a[c]
        g = b[c] - p
        if g > 0:
            (low if p * cargo <= cap else high).append((p, g))
    value = max(g * cargo for p, g in low)
    for p, g in low:
        for q, h in high:
            if h > g:
                value = max(value, g * cargo + (cap - p * cargo) * (h - g) // (q - p))
    return value


def exact(a, b, cargo, cap):
    """Best integer load, with no obligation to spend the budget or fill the hold."""
    # Independent integer recursion over one unit at a time.
    choices = [(a[c], b[c] - a[c], c) for c in sorted(a.keys() & b.keys()) if b[c] > a[c]]

    @lru_cache(None)
    def fold(room, money):
        return max(
            [(0, "")]
            + [(g + fold(room - 1, money - p)[0], c) for p, g, c in choices if p <= money and room]
        )

    result = fold(cargo, cap)[0]
    load = {}
    while c := fold(cargo, cap)[1]:
        cap -= a[c]
        cargo -= 1
        load[c] = load.get(c, 0) + 1
    fold.cache_clear()
    return result, load


def run(cap):
    """Certify the best mixed-load cycle with 50 tons and a fresh budget each leg."""
    g = naev.galaxy(hidden=False)
    edges = trade_graph(g, Fraction(1), gain=lambda a, b: upper(a, b, 50, cap))
    old = trade_graph(g, Fraction(1), gain=lambda a, b: capital_trade(a, b, 50, cap)[0])
    prior = best_route(old)
    assert prior is not None
    assert check_certificate(old, prior)
    assert all(old[e][0] <= edges[e][0] for e in edges)
    refined = {}
    while True:
        r = best_route(edges)
        assert r is not None
        assert check_certificate(edges, r)
        tour = list(zip(r.route, r.route[1:] + r.route[:1], strict=True))
        witness = []
        for i, j in tour:
            a, b = g.prices[i], g.prices[j]
            if (i, j) not in refined:
                refined[i, j] = exact(a, b, 50, cap)
            value, load = refined[i, j]
            assert sum(load.values()) <= 50 and sum(a[k] * v for k, v in load.items()) <= cap
            assert sum((b[k] - a[k]) * v for k, v in load.items()) == value
            assert old[i, j][0] <= value <= edges[i, j][0]
            edges[i, j] = (value, edges[i, j][1])
            witness.append(
                [
                    i,
                    j,
                    load,
                    value,
                    old[i, j][0],
                    int(edges[i, j][1]),
                    {k: [a[k], b[k]] for k in load},
                ]
            )
        if sum(edges[e][0] for e in tour) == r.rate * sum(edges[e][1] for e in tour):
            assert check_certificate(edges, r)
            return {
                "budget": cap,
                "before": str(prior.rate),
                "after": str(r.rate),
                "edges": len(edges),
                "priced": len(refined),
                "legs": witness,
            }


if __name__ == "__main__":
    for cap in (2000, 10000, 100000):
        print(json.dumps(run(cap)), flush=True)
