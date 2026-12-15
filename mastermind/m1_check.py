"""Recheck archived M1 histograms without drawing screens or loading wordfreq.

Run ``python -m mastermind.m1_check`` to write results/m1-primary.json.
"""

import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

HERE = Path(__file__).with_name("results")


def findings() -> dict:
    """Recompute means, intervals and the primary bootstrap from screen counts."""
    evidence = json.loads((HERE / "m1-primary-evidence.json").read_text())
    arms = []
    for arm in evidence["arms"]:
        values = [int(k) * 5 for k, count in arm["histogram"].items() for _ in range(count)]
        assert len(values) == arm["screens"] == 5000
        arms.append(
            {
                "zipf": arm["zipf"],
                "percent": mean(values),
                "normal_half_width": 1.96 * stdev(values) / len(values) ** 0.5,
                "screens_without_guarantee": 5000 - arm["histogram"].get("20", 0),
            }
        )
    rng = np.random.default_rng(0)
    boot = []
    # Match the archived bootstrap's order: common first, then ENABLE.
    for arm in (evidence["arms"][1], evidence["arms"][0]):
        hist = arm["histogram"]
        weights = np.array(list(hist.values())) / 5000
        draws = rng.multinomial(5000, weights, size=10000)
        boot.append(draws @ np.array([int(k) * 5 for k in hist]) / 5000)
    return {
        "arms": arms,
        "difference_points": arms[1]["percent"] - arms[0]["percent"],
        "bootstrap_95": np.percentile(boot[0] - boot[1], [2.5, 97.5]).tolist(),
    }


if __name__ == "__main__":
    (HERE / "m1-primary.json").write_text(json.dumps(findings(), indent=2) + "\n")
