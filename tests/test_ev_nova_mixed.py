"""Mixed cargo checked against exhaustive integer loads and archived prices."""

import json
from itertools import product
from pathlib import Path

from ev_nova import naev
from ev_nova.mixed_cargo import exact, horizons, reinvest, run, upper
from ev_nova.routes import Galaxy, capital_trade, jump_table


def test_integer_loads_against_enumeration():
    a = {"a": 6, "b": 4, "c": 3, "unsold": 1}
    b = {"a": 13, "b": 8, "c": 2}
    for cargo in range(5):
        for cap in range(25):
            expected = max(
                7 * x + 4 * y - z
                for x, y, z in product(range(cargo + 1), repeat=3)
                if x + y + z <= cargo and 6 * x + 4 * y + 3 * z <= cap
            )
            gain, load = exact(a, b, cargo, cap)
            assert gain == expected <= upper(a, b, cargo, cap)
            assert sum(load.values()) <= cargo
            assert sum(a[c] * n for c, n in load.items()) <= cap
            assert sum((b[c] - a[c]) * n for c, n in load.items()) == gain


def test_fixed_spending_cap_is_not_reinvested_wealth():
    a, b = {"A": 6, "B": 4}, {"A": 13, "B": 8}
    assert capital_trade(a, b, cargo=2, credits=10) == (8, "B")
    gain, load = exact(a, b, cargo=2, cap=10)
    assert (gain, load) == (11, {"A": 1, "B": 1})
    assert exact(b, a, cargo=2, cap=21) == (0, {})
    # An empty return preserves wealth. Reinvestment changes this leg's gain.
    assert exact(a, b, cargo=2, cap=10 + gain) == (14, {"A": 2})


def test_archived_medicine_load():
    g = naev.galaxy(hidden=False)
    a, b = g.prices["Tankard Cloister"], g.prices["Modus"]
    assert capital_trade(a, b, 50, 10000) == (33012, "Medicine")
    assert exact(a, b, 50, 10000) == (34960, {"Water": 18, "Medicine": 32})


def test_committed_route_results():
    path = Path(__file__).parents[1] / "ev_nova" / "mixed-cargo.jsonl"
    for line in path.read_text().splitlines():
        row = json.loads(line)
        assert run(row["budget"]) == row


def test_reinvestment_against_all_loads_and_wallets():
    # a and b share a system; c needs a jump. Enumerate every load and keep
    # every reachable wallet, including losing trades and dominated arrivals.
    g = Galaxy(
        {"X": ("Y",), "Y": ("X",)},
        {"a": "X", "b": "X", "c": "Y"},
        {"a": {"ore": 3, "food": 5}, "b": {"ore": 7, "food": 2}, "c": {"ore": 1, "food": 8}},
    )

    def duration(a, b):
        return 1 if {a, b} == {"a", "b"} else 2

    for cargo in (0, 1, 2):
        for credits in (0, 2, 5, 9):
            states = {(0, "a", credits)}
            for time in range(5):
                for _, a, money in list(s for s in states if s[0] == time):
                    for b in g.stops():
                        arrival = time + duration(a, b)
                        if a == b or arrival > 4:
                            continue
                        for ore, food in product(range(cargo + 1), repeat=2):
                            spend = ore * g.prices[a]["ore"] + food * g.prices[a]["food"]
                            if ore + food <= cargo and spend <= money:
                                earned = ore * g.prices[b]["ore"] + food * g.prices[b]["food"]
                                states.add((arrival, b, money - spend + earned))
            for end in (None, "a", "c"):
                for horizon in range(5):
                    possible = [m for t, s, m in states if t <= horizon and end in (None, s)]
                    found = reinvest(g, "a", cargo, credits, horizon, end)
                    assert (None if found is None else found["credits"]) == (
                        max(possible) if possible else None
                    )


def test_naev_reinvestment_deadlines_and_loads():
    rows = horizons()
    saved = Path(__file__).parents[1] / "ev_nova" / "reinvest.jsonl"
    assert rows == [json.loads(line) for line in saved.read_text().splitlines()]
    assert [r["optimal_return"]["credits"] for r in rows] == [614, 1215, 2190]
    assert [r["optimal_return"]["legs"][0]["to"] for r in rows] == ["Samell", "Arch Arai", "Samell"]
    assert [r["repeat_lora_mor"] for r in rows] == [613, 613, 2189]
    g = naev.galaxy(hidden=False)
    distances = jump_table(g.links)
    for row in rows:
        money, time, stop = 200, 0, "Burnan"
        for leg in row["optimal_return"]["legs"]:
            assert leg["from"] == stop
            dest = leg["to"]
            load = leg["load"]
            assert sum(load.values()) <= 2
            spend = sum(g.prices[stop][k] * n for k, n in load.items())
            assert spend <= money
            money += sum((g.prices[dest][k] - g.prices[stop][k]) * n for k, n in load.items())
            time += distances[g.stop_system[stop]][g.stop_system[dest]] + 1
            assert (money, time) == (leg["credits"], leg["time"])
            stop = dest
        assert stop == "Burnan" and time <= row["horizon"]
