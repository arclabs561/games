"""Forecast nearby teams on independent trainer schedules."""

import argparse
import json
import random
import signal
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE
from pokemon.p25 import evaluate


def forecasts():
    def load(tag):
        return json.loads((HERE / f"results/p{tag}.json").read_bytes())

    ladder = load(23)["ladder"]["results"]["rows"]
    rng = random.Random("P30-edits")
    rows = []
    for tag, kind in [(25, "nature"), (27, "move")]:
        panel = load(tag)["rows"]
        for i, b in enumerate(panel[:6]):
            (prior,) = [
                r["lengths"] for r in ladder if r["policy"] == "original" and r["team"] == b["team"]
            ]
            anchor = sum(prior) / len(prior)
            for x in rng.sample([r for r in panel[6:] if r["base"] == i], 4):
                shift = x["difference"]
                predict = [
                    x["mean"],
                    b["mean"],
                    b["mean"] + shift / 2,
                    anchor,
                    anchor + shift / 2,
                    anchor + shift,
                ]
                rows.append(dict(team=x["team"], base=i, kind=kind, predict=predict))
    return rows


def errors(rows):
    result = {}
    for kind in ("nature", "move"):
        subset = [r for r in rows if r["kind"] == kind]
        x = np.asarray([r["lengths"] for r in subset])
        predictions = np.asarray([r["predict"] for r in subset])
        if x.shape != (24, 32) or predictions.shape != (24, 6):
            raise ValueError("Incomplete panel")

        def score(y):
            return np.sqrt(np.mean((y[..., None] - predictions) ** 2, axis=-2))

        ids = np.random.default_rng(0).integers(32, size=(5000, 32))
        boot = score(x[:, ids].mean(axis=2).T)
        result[kind] = dict(
            rmse=score(x.mean(axis=1)).tolist(),
            interval=np.quantile(boot[:, 2] - boot[:, 0], [0.025, 0.975]).tolist(),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "sim", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()

    def deadline(*_):
        raise TimeoutError("P30 deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(900)
    args.out.mkdir()
    evaluate(args.root, args.sim, args.out, forecasts(), "P30", 32, lambda rows: rows)
    data = json.loads((args.out / "results.json").read_bytes())
    print(json.dumps(errors(data["rows"])))
