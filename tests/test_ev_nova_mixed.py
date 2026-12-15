"""Mixed cargo checked against exhaustive integer loads and archived prices."""

import json
from itertools import product
from pathlib import Path

from ev_nova import naev
from ev_nova.mixed_cargo import exact, run, upper
from ev_nova.routes import capital_trade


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
