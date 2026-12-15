"""Exact survival record used by the Ratscrew paper. Run as a module to rebuild."""

import json
from fractions import Fraction
from pathlib import Path

from egyptian_ratscrew.termination import chain, fair_positions


def results():
    """Keep unconditional masses: conditioning early would hide the factor of two."""
    c = chain((2, 2, 3, 3, "J", "Q"))
    live = list(fair_positions(c, 25))
    survival = [sum(row.values(), Fraction()) for row in live]
    assert live[25] == {i: p / 2 for i, p in live[19].items()}
    return {
        "deck": [2, 2, 3, 3, "J", "Q"],
        "labeled_orders": sum(c.deals.values()),
        "reachable_positions": len(c.ended),
        "live_positions_at_19": len(live[19]),
        "survival_at_19": str(survival[19]),
        "survival_at_25": str(survival[25]),
        "cards": list(range(20, 26)),
        "hazards": [str(1 - survival[t] / survival[t - 1]) for t in range(20, 26)],
    }


if __name__ == "__main__":
    Path(__file__).with_suffix(".json").write_text(json.dumps(results(), indent=2) + "\n")
