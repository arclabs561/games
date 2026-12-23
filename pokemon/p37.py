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
from pokemon.p18 import spread
from pokemon.p18_builds import Builds
from pokemon.p20 import ladder
from pokemon.p20_tower import Tower
from pokemon.p25 import evaluate
from pokemon.p31_gp import pool
from pokemon.p35 import choose, expected, panel, report, training, type_lookup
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


def main_teams(box, used):
    buckets = [[], []]
    for s in range(1, 11):
        for i, t in enumerate(pool(box, f"P37-main-{s}")[::4]):
            k = family(t)
            if k not in used and len(buckets[i % 2]) < 128:
                used.add(k)
                buckets[i % 2].append(t)
        if min(map(len, buckets)) == 128:
            return [t for pair in zip(*buckets, strict=True) for t in pair]
    raise ValueError("insufficient main teams")


def screen(box, used, predict, out):
    picks = []
    pending = []
    groups = 0
    for seed in range(1, 65):
        if (out / "STOP").exists():
            raise RuntimeError("STOP")
        for t in pool(box, f"P37-extra-{seed}")[::8]:
            if family(t) not in used:
                pending.append(t)
                used.add(family(t))
        n = len(pending) // 4 * 4
        if not n:
            continue
        teams, pending = pending[:n], pending[n:]
        scores = {
            k: expected(p.mean(axis=0)) for k, p in predict(teams, ("additive", "both")).items()
        }
        for i in range(0, n, 4):
            groups += 1
            chosen = {m: int(np.argmax(v[i : i + 4])) for m, v in scores.items()}
            if chosen["both"] != chosen["additive"]:
                picks.append(
                    dict(
                        group=groups,
                        teams=teams[i : i + 4],
                        chosen=chosen,
                        scores={k: v[i : i + 4].tolist() for k, v in scores.items()},
                    )
                )
            if len(picks) == 64:
                return picks, groups
        print("screen", seed, groups, len(picks), flush=True)
    raise ValueError("insufficient disagreements")


def score(folder, root, sim, out):
    fit_meta = json.loads((out / "fits.json").read_bytes())
    data, _, types, used = design(folder, sim)
    verify(
        data.vec.get_feature_names_out().tolist()
        == json.loads((out / "vocabulary.json").read_bytes()),
        "feature mismatch",
    )
    models = {
        mode: [np.load(out / f"{mode}-{stats['seed']}.npy") for stats in results]
        for mode, results in fit_meta["diagnostics"].items()
    }
    tower = Tower(root, 100)
    practice = panel(tower, "P37-forecast")

    def predict(teams, modes=MODES, foes=practice):
        ids = [(i, j, j % 70 // 7) for i in range(len(teams)) for j in range(len(foes))]
        x = Design(teams, foes, types, ids, data.vec)
        return {
            mode: np.array([x.compute(w, mode).reshape(len(teams), -1, 70) for w in models[mode]])
            for mode in modes
        }

    frozen = {}
    with Builds(sim, 100) as box:
        teams = main_teams(box, used)
        for mode, p in predict(teams).items():
            values = expected(p.mean(axis=0))
            frozen[mode] = dict(
                predictions=values.tolist(),
                chosen=choose(values),
                individual=[choose(expected(x)) for x in p],
            )
        picks, groups = screen(box, used, predict, out)
    extra = [p["teams"][p["chosen"][m]] for p in picks for m in ("additive", "both")]
    atomic(out / "frozen.json", dict(teams=teams, frozen=frozen, picks=picks, groups=groups))
    print("frozen", groups, flush=True)
    foes = [g["rival"] for j in range(32) for g in ladder(tower, j, prefix="P37-test")]
    probs = predict(teams, foes=foes)
    path = out / "test"
    path.mkdir()
    evaluate(
        root,
        sim,
        path,
        [dict(team=t) for t in teams + extra],
        "P37-test",
        32,
        lambda r: r,
        workers=15,
    )
    result = json.loads((path / "results.json").read_bytes())
    verify(result["games"] <= 860160, "budget")
    rows = result["rows"]
    x = np.array([r["lengths"] for r in rows[256:]]).reshape(64, 2, 32)
    delta = x[:, 1] - x[:, 0]
    primary = spread(delta)
    primary["iqm"] = float(np.sort(delta.mean(axis=1))[16:48].mean())
    disagreement = dict(
        picks=picks,
        groups=groups,
        rows=rows[256:],
        primary=primary,
        means=x.mean(axis=(0, 2)).tolist(),
    )
    result.update(
        rows=rows[:256],
        frozen=frozen,
        training=fit_meta,
        disagreement=disagreement,
        **report(frozen, rows[:256], probs, shape=(256, 32)),
    )
    atomic(out / "results.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "root", "sim", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    stage = cli.add_mutually_exclusive_group()
    stage.add_argument("--train-only", action="store_true")
    stage.add_argument("--evaluate-only", action="store_true")
    args = cli.parse_args()

    def stop(*_):
        raise TimeoutError("P37 deadline")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(2400)
    if not args.evaluate_only:
        train(args.folder, args.sim, args.out)
    if not args.train_only:
        score(args.folder, args.root, args.sim, args.out)
