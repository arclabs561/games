"""Retest a selected P32 edit and its immediate parent."""

import argparse
import json
import signal
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic
from pokemon.p25 import evaluate


def report(rows):
    old, parent, new = np.array([r["lengths"] for r in rows])
    if old.shape != (256,):
        raise ValueError("Incomplete comparison")
    delta = new - old
    draws = np.random.default_rng(0).choice(delta, (10000, 256)).mean(axis=1)
    return dict(
        means=[float(x.mean()) for x in [old, parent, new]],
        silver=[int((x >= 35).sum()) for x in [old, parent, new]],
        difference=float(delta.mean()),
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        detectable=float(2.8 * delta.std(ddof=1) / 16),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "sim", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    args = cli.parse_args()

    def stop(*_):
        raise TimeoutError("P34 deadline")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(600)
    prev = json.loads((HERE / "results/p32.json").read_bytes())["rows"]
    rows = [dict(team=prev[i]["team"]) for i in [60, prev[58]["parentIndex"], 58]]
    args.out.mkdir()
    evaluate(args.root, args.sim, args.out, rows, "P34", 256, lambda r: r)
    data = json.loads((args.out / "results.json").read_bytes())
    atomic(HERE / "results/p34.json", dict(data, **report(data["rows"])))
