"""Exact one-turn win probabilities for the two-action P15 endgame."""

import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path

from sklearn.tree import DecisionTreeClassifier

from pokemon.dome import revision
from pokemon.sources import SHOWDOWN_COMMIT

HERE = Path(__file__).parent


def win(rolls, hp, accuracy):
    ordinary, critical = rolls
    hits = 15 * sum(d >= hp for d in ordinary) + sum(d >= hp for d in critical)
    return Fraction(accuracy * hits, 100 * 16 * 16)


def report(sim):
    if revision(sim) != SHOWDOWN_COMMIT:
        raise ValueError("Wrong Showdown revision")
    data = json.loads(
        subprocess.check_output(["node", str(HERE / "endgame.js"), str(sim.resolve())], timeout=30)
    )
    rolls = data["distributions"]
    hp = range(1, len(data["decisions"]) + 1)
    values = {h: [win(r, h, a) for r, a in zip(rolls, [100, 80], strict=True)] for h in hp}
    optimal = {h: int(v[1] > v[0]) for h, v in values.items()}
    teach = [h for h in hp if h % 2]
    test = [h for h in hp if h % 2 == 0]
    choices = {k: [data["decisions"][h - 1][k] for h in test] for k in data["decisions"][0]}
    choices["optimal"] = [optimal[h] for h in test]
    for seed in range(5):
        model = DecisionTreeClassifier(max_depth=2, random_state=seed)
        model.fit([[h] for h in teach], [optimal[h] for h in teach])
        choices[f"tree{seed}"] = model.predict([[h] for h in test]).tolist()

    def evaluate(acts):
        scores = [values[h][a] for h, a in zip(test, acts, strict=True)]
        loss = [max(values[h]) - v for h, v in zip(test, scores, strict=True)]
        return dict(
            mean_win=float(sum(scores) / len(test)),
            regret=float(sum(loss) / len(test)),
            mistakes=sum(v > 0 for v in loss),
            actions=acts,
        )

    return dict(
        revision=revision(HERE),
        sim=SHOWDOWN_COMMIT,
        rolls=rolls,
        reply=data["reply"],
        moves=["Surf", "Hydro Pump"],
        test_hp=test,
        probabilities={h: list(map(str, v)) for h, v in values.items()},
        results={k: evaluate(acts) for k, acts in choices.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, required=True)
    result = report(parser.parse_args().sim)
    (HERE / "results/p15.json").write_text(json.dumps(result, indent=2) + "\n")
