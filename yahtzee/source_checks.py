"""Compare Glenn's printed tails with both threshold conventions on the saved distribution.

The numerical facts are from Table IV, page 136, of the 2007 CIG paper.
The 50-point row prints a complement, so compare its small failure probability
directly. Subtracting it from one would lose digits before the comparison.
"""

import json
from math import fsum
from pathlib import Path

from yahtzee.target import optimal_distribution

SOURCE = (
    "https://vigir.missouri.edu/~gdesouza/Research/Conference_CDs/"
    "IEEE_SSCI_2007/CI%20and%20Games%20-%20CIG%202007/data/papers/CIG/S001P018.pdf"
)
ROWS = (
    (50, "6.661782e-12", "1e-18", True),
    (100, "0.999998", "1e-6", False),
    (150, "0.991230", "1e-6", False),
    (200, "0.863584", "1e-6", False),
    (250, "0.483683", "1e-6", False),
    (300, "0.143265", "1e-6", False),
    (400, "0.038351", "1e-6", False),
    (500, "0.007192", "1e-6", False),
    (750, "5.11603e-6", "1e-11", False),
    (1000, "5.57508e-9", "1e-14", False),
    (1250, "6.49213e-13", "1e-18", False),
    (1500, "3.93308e-19", "1e-24", False),
)
RESULTS = Path(__file__).parent / "results" / "glenn-tails.json"


def comparison() -> dict:
    """Allow one unit of the last printed digit, covering truncation and rounding."""
    p = optimal_distribution()
    rows = []
    for n, printed, unit, complement in ROWS:
        ge = fsum(p[:n]) if complement else fsum(p[n:])
        gt = fsum(p[: n + 1]) if complement else fsum(p[n + 1 :])
        rows.append(
            {
                "threshold": n,
                "printed": printed,
                "last_digit": unit,
                "complement": complement,
                "at_least": ge,
                "strictly_above": gt,
                "matches_at_least": abs(ge - float(printed)) <= float(unit),
                "matches_strictly_above": abs(gt - float(printed)) <= float(unit),
            }
        )
    return {"source": SOURCE, "table": "IV", "page": 136, "rows": rows}


if __name__ == "__main__":
    RESULTS.write_text(json.dumps(comparison(), indent=2) + "\n")
