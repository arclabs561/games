"""Evaluate the published-matrix challenger on archived P2 arms, without reselecting it.

python -m pokemon.p2_transfer
"""

import json
from fractions import Fraction

import numpy as np

from pokemon import p2, teams

OUT = p2.RESULTS / "p2-transfer.json"


def run():
    common = json.loads((p2.RESULTS / "teams.json").read_text())["common"]
    sigma = [Fraction(common["levels"]["5"]["support"].get(str(i), "0")) for i in range(p2.K)]
    published = [[Fraction(x) for x in row] for row in common["battles_matrix"]]
    selected_payoff, challenger = p2.exploitability(published, sigma)
    sig = np.array(list(map(float, sigma)))
    rng = np.random.default_rng(0)
    result = {
        "challenger": challenger,
        "pokemon": p2.team_names(json.loads(teams.BATTLES_JSON.read_text()))[challenger],
        "selection_payoff": float(selected_payoff),
        "selection_score": float((1 + selected_payoff) / 2),
        "arms": {},
    }
    draws = {}
    for arm in ("replicate", "switch"):
        summary = p2.load(f"p2-{arm}")
        assert summary is not None, arm
        matrix = teams.pair_matrix(summary, p2.K, "wins")
        payoff = sum(a * b for a, b in zip(matrix[challenger], sigma, strict=True))
        pairs, games, wlt = p2.pair_arrays(summary)
        weights = p2.against(pairs, sig)[challenger]
        boot = np.zeros(p2.RESAMPLES)
        for index in np.flatnonzero(weights):
            sample = rng.multinomial(games[index], wlt[index] / games[index], size=p2.RESAMPLES)
            boot += weights[index] * (sample[:, 0] - sample[:, 1]) / games[index]
        draws[arm] = boot
        result["arms"][arm] = {
            "payoff": float(payoff),
            "score": float((1 + payoff) / 2),
            "payoff_interval": np.percentile(boot, [2.5, 97.5]).tolist(),
        }
    result["switch_minus_replicate"] = {
        "payoff": result["arms"]["switch"]["payoff"] - result["arms"]["replicate"]["payoff"],
        "interval": np.percentile(draws["switch"] - draws["replicate"], [2.5, 97.5]).tolist(),
    }
    result["bootstrap"] = {
        "resamples": p2.RESAMPLES,
        "seed": 0,
        "unit": "battle within pair, independent arms",
    }
    return p2.rounded(result)


if __name__ == "__main__":
    result = run()
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))
