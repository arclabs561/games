"""Repeat Tower predictions with independent starts and matched training limits."""

import argparse
import json
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from pokemon.overnight import HERE, atomic, revision
from pokemon.p35 import training, type_lookup
from pokemon.p35_model import MODES, Design
from pokemon.p36 import family
from pokemon.scale_audit import verify


def fit(data, y, mode, seed, out):
    start = time.monotonic()
    n = data.count("additive")
    scale = np.full(data.count(mode), 1 / np.sqrt(250.0))
    scale[:n] = 1 / np.sqrt(10.0)
    scale[:10] = 1 / np.sqrt(0.1)
    initial = np.random.default_rng(seed).normal(0, 0.008, len(scale))
    initial[:n] = 0

    def loss(x):
        if (out / "STOP").exists():
            raise RuntimeError("STOP")
        value, gradient = data.compute(x * scale, mode, y)
        return value, gradient * scale

    result = minimize(loss, initial / scale, method="L-BFGS-B", jac=True, options={"maxiter": 1200})
    verify(
        (result.success or result.status == 1) and np.isfinite(result.fun), "failed optimization"
    )
    w = result.x * scale
    np.save(out / f"{mode}-{seed}.npy", w)
    stats = dict(
        seed=seed,
        steps=int(result.nit),
        loss=float(result.fun),
        converged=bool(result.success),
        reason=str(result.message),
        seconds=time.monotonic() - start,
    )
    atomic(out / f"{mode}-{seed}.json", stats)
    print(mode, stats, flush=True)
    return mode, stats


def design(folder, sim):
    rows, foes, ids, y = training(folder)
    types = type_lookup(sim)
    data = Design([r["team"] for r in rows], foes, types, ids)
    used = {r["family"] for r in rows}
    used.update(
        family(r["team"]) for r in json.loads((HERE / "results/p35.json").read_bytes())["rows"]
    )
    used.update(
        family(t)
        for g in json.loads((HERE / "results/p36.json").read_bytes())["picks"]
        for t in g["teams"]
    )
    return data, y, types, used


def train(folder, sim, out):
    out.mkdir()
    data, y, _, _ = design(folder, sim)
    meta = dict(revision=revision(HERE), battles=len(y), features=data.size)
    atomic(out / "manifest.json", meta)
    atomic(out / "vocabulary.json", data.vec.get_feature_names_out().tolist())
    tasks = [("additive", 0)] + [(m, s) for s in range(11, 16) for m in MODES[1:]]
    stats = {m: [] for m in MODES}
    with ThreadPoolExecutor(15) as executor:
        futures = [executor.submit(fit, data, y, m, s, out) for m, s in tasks]
        for f in futures:
            m, row = f.result()
            stats[m].append(row)
    atomic(out / "fits.json", dict(meta, diagnostics=stats))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "root", "sim", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--train-only", action="store_true")
    args = cli.parse_args()

    def stop(*_):
        raise TimeoutError("P37 deadline")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(2400)
    train(args.folder, args.sim, args.out)
