"""Reproduce the paired comparison of opposing programs in experiments/plans/P95.md."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp

from pokemon.practice import DEFAULT_DEPS, HERE, simulate

REQUEST: dict = dict(
    game="emerald",
    seed=950271,
    repeats=2048,
    window="late",
    against=["tower", "estimate", "plan"],
    entries=[dict(team=team, player="gen3") for team in ("p80:1", "p80:10")],
)


def analysis(rows):
    expected = [(a, b) for a in range(2) for b in range(2, 5)]
    if [(r["a"], r["b"]) for r in rows] != expected:
        raise ValueError("Expected two entrants and three opposing programs")
    n = REQUEST["repeats"]
    if any(len(r["results"]) != 2 * n or set(r["results"]) - set("wldc") for r in rows):
        raise ValueError("Incomplete match record")
    wins = np.array([[x == "w" for x in row["results"]] for row in rows]).reshape(2, 3, n, 2)
    gaps = (wins[0].mean(2) - wins[1].mean(2)) * 100
    delta = gaps[2] - gaps[0]
    rng = np.random.default_rng(950272)
    estimates = np.concatenate([delta[rng.integers(n, size=(100, n))].mean(1) for _ in range(100)])
    return dict(
        wins=wins.sum((2, 3)).tolist(),
        gap_points=gaps.mean(1).tolist(),
        interaction_points=float(delta.mean()),
        interval=np.quantile(estimates, [0.025, 0.975]).tolist(),
        p=float(ttest_1samp(delta, 0).pvalue),
        detectable_points=2.8 * float(delta.std(ddof=1)) / n**0.5,
        draws=sum(r["results"].count("d") for r in rows),
        caps=sum(r["results"].count("c") for r in rows),
        fallbacks=sum(sum(r["fallbacks"]) for r in rows),
    )


def run(deps, out):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    data = simulate(REQUEST, deps, workers=6)
    pairs = [{k: p[k] for k in ("a", "b", "results", "fallbacks")} for p in data["pairs"]]
    result = dict(
        revision=revision,
        request=REQUEST,
        code=data["code"],
        compiled=data["compiled"],
        opponents_sha256=hashlib.sha256(
            json.dumps(data["draws"], sort_keys=True).encode()
        ).hexdigest(),
        positions=[d["position"] for d in data["draws"]],
        pairs=pairs,
        analysis=analysis(pairs),
    )
    with out.open("x") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print(result["analysis"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, default=DEFAULT_DEPS)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)
