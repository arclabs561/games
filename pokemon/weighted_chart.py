"""Weight chart comparisons by archived Smogon team usage, with two attack policies.

Rebuild results/weighted-chart.json with python -m pokemon.weighted_chart.
Team inclusion does not measure attacks chosen during a battle.
"""

import json
from pathlib import Path

import numpy as np

from pokemon.scoring import by_typing, multiplier, pokemon_table

HERE = Path(__file__).parent
RESULTS = HERE / "results/weighted-chart.json"


def matchups(candidates, opponents):
    """Outgoing best, incoming best, incoming random native-type multipliers."""
    attack, defense, split = [], [], []
    for candidate in candidates:
        attack.append([max(multiplier(t, o) for t in candidate) for o in opponents])
        defense.append([max(multiplier(t, candidate) for t in o) for o in opponents])
        split.append([sum(multiplier(t, candidate) for t in o) / len(o) for o in opponents])
    return tuple(np.asarray(m, dtype=float) for m in (attack, defense, split))


def results():
    data = json.loads((HERE / "results/usage-typings.json").read_text())
    rows = [r for r in data["typings"] if r["format"] == "gen9ou"]
    candidates = sorted(by_typing(pokemon_table(9)))
    opponents = sorted({tuple(r["typing"].split("/")) for r in rows})
    matrices = matchups(candidates, opponents)
    keys = ("attack", "defense_best", "defense_random")
    labels = ["/".join(t) for t in candidates]
    groups = sorted({(r["cutoff"], r["month"]) for r in rows})
    records = []
    scores = {}
    for cutoff, month in groups:
        selected = {
            tuple(r["typing"].split("/")): r["share"]
            for r in rows
            if r["cutoff"] == cutoff and r["month"] == month
        }
        for policy in ("usage", "uniform") if (cutoff, month) == (1500, "pooled") else ("usage",):
            weights = np.array(
                [selected.get(t, 0) if policy == "usage" else int(t in selected) for t in opponents]
            )
            values = [matrix @ weights / weights.sum() for matrix in matrices]
            winners = [
                int(np.argmax(values[0])),
                int(np.argmin(values[1])),
                int(np.argmin(values[2])),
            ]
            records.append(
                {
                    "cutoff": cutoff,
                    "month": month,
                    "weights": policy,
                    "listed_mass": float(weights.sum()),
                    **{
                        k: {"typing": labels[i], "multiplier": float(v[i])}
                        for k, i, v in zip(keys, winners, values, strict=True)
                    },
                }
            )
            if (cutoff, month) == (1500, "pooled"):
                scores[policy] = {
                    label: {k: float(v[i]) for k, v in zip(keys, values, strict=True)}
                    for i, label in enumerate(labels)
                    if label in ("electric/flying", "fairy/steel", "flying/steel")
                }
    return {
        "format": "gen9ou",
        "candidates": len(candidates),
        "comparison_opponents": len(
            [r for r in rows if (r["cutoff"], r["month"]) == (1500, "pooled")]
        ),
        "source": "usage-typings.json",
        "results": records,
        "pooled_1500_scores": scores,
    }


if __name__ == "__main__":
    RESULTS.write_text(json.dumps(results(), indent=1) + "\n")
