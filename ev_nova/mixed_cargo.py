"""Whole-ton cargo with fixed spending caps or reinvested earnings, using Naev prices."""

import argparse
import json
from fractions import Fraction
from functools import lru_cache

from ev_nova import naev
from ev_nova.routes import (
    Galaxy,
    best_route,
    capital_trade,
    check_certificate,
    jump_table,
    trade_graph,
)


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
    if not choices or cargo == 0:
        return 0, {}
    p, gain, commodity = max(choices, key=lambda item: (item[1], item[2]))
    if p * cargo <= cap:
        return gain * cargo, {commodity: cargo}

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


def reinvest(g: Galaxy, start: str, cargo: int, credits: int, horizon: int, end: str | None = None):
    """Largest wallet within integer jumps-plus-landings, selling the whole load each stop.

    Landings cost one time unit. Prices stay fixed, every stop is accessible, fuel is
    unlimited, and no goods remain aboard after a leg. Waiting or stopping early is free.
    At the same stop and time, a richer arrival can copy every poorer one's purchases.
    Thus only its wallet and predecessor need survive, even when earnings are reinvested.
    """
    if min(cargo, credits, horizon) < 0:
        raise ValueError("cargo, credits and horizon must be nonnegative")
    if start not in g.prices or (end is not None and end not in g.prices):
        raise ValueError("start and end must be trading stops")
    distances = jump_table(g.links)
    legs = {
        a: [
            (b, distances[g.stop_system[a]][g.stop_system[b]] + 1)
            for b in g.stops()
            if a != b and g.stop_system[b] in distances[g.stop_system[a]]
        ]
        for a in g.stops()
    }
    wealth = [dict() for _ in range(horizon + 1)]
    wealth[0][start] = credits
    previous = {}
    best = (credits, 0, start) if end in (None, start) else None
    for time, arrivals in enumerate(wealth):
        for a, money in arrivals.items():
            if end is None or a == end:
                candidate = (money, -time, a)
                if best is None or candidate > best:
                    best = candidate
            for b, cost in legs[a]:
                t = time + cost
                if t > horizon:
                    continue
                gain, load = exact(g.prices[a], g.prices[b], cargo, money)
                if money + gain > wealth[t].get(b, -1):
                    wealth[t][b] = money + gain
                    previous[t, b] = (time, a, load)
    if best is None:
        return None
    money, negative_time, stop = best
    time = -negative_time
    route = []
    while (time, stop) in previous:
        earlier, origin, load = previous[time, stop]
        route.append(
            {"from": origin, "to": stop, "load": load, "time": time, "credits": wealth[time][stop]}
        )
        time, stop = earlier, origin
    return {"credits": money, "time": -negative_time, "legs": route[::-1]}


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


def horizons():
    """Reinvest from Burnan with two tons and 200 credits, returning by three deadlines."""
    g = naev.galaxy(hidden=False)
    rows = []
    for horizon in (4, 6, 8):
        money = 200
        for i in range(2 * (horizon // 4)):
            a, b = ("Burnan", "Lora-Mor") if i % 2 == 0 else ("Lora-Mor", "Burnan")
            money += exact(g.prices[a], g.prices[b], 2, money)[0]
        rows.append(
            {
                "horizon": horizon,
                "optimal_return": reinvest(g, "Burnan", 2, 200, horizon, end="Burnan"),
                "repeat_lora_mor": money,
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reinvest", action="store_true", help="optimize three return deadlines")
    args = parser.parse_args()
    for row in horizons() if args.reinvest else (run(cap) for cap in (2000, 10000, 100000)):
        print(json.dumps(row), flush=True)
