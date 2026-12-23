"""Compare two frozen models when they select different teams."""

import argparse
import json
import signal
from pathlib import Path

import numpy as np

from pokemon.overnight import atomic
from pokemon.p18 import spread
from pokemon.p18_builds import Builds
from pokemon.p20_tower import Tower
from pokemon.p25 import evaluate
from pokemon.p31_gp import pool
from pokemon.p35 import choose, expected, panel, training, type_lookup
from pokemon.p35_model import Design, fit
from pokemon.scale_audit import verify


def predictors(folder, source, sim):
    rows, foes, ids, y = training(folder)
    types = type_lookup(sim)
    design = Design([r["team"] for r in rows], foes, types, ids)
    verify(
        design.vec.get_feature_names_out().tolist()
        == json.loads((source / "vocabulary.json").read_bytes()),
        "feature drift",
    )
    base = np.load(source / "additive.npy")
    control, stats = fit(design, y, "additive", 0, base)
    models = {
        "additive": [base],
        "both": [np.load(source / f"both-{i}.npy") for i in range(1, 6)],
        "continued": [control],
    }

    def predict(teams, opponents):
        ids = [(i, j, (j % 70) // 7) for i in range(len(teams)) for j in range(len(opponents))]
        test = Design(teams, opponents, types, ids, design.vec)
        return {
            k: expected(
                np.mean(
                    [test.compute(w, "additive" if k == "continued" else k) for w in ws], axis=0
                ).reshape(len(teams), 24, 70)
            )
            for k, ws in models.items()
        }

    return predict, {r["family"] for r in rows}, stats, control


def family(t):
    return tuple(sorted(m["species"] for m in t))


def run(folder, source, root, sim, out):
    out.mkdir()
    predict, excluded, stats, control = predictors(folder, source, sim)
    np.save(out / "continued.npy", control)
    tower = Tower(root, 100)
    previous = json.loads((source / "frozen.json").read_bytes())
    old = previous["teams"]
    verify(
        not excluded.intersection(map(family, old)) and len(set(map(family, old))) == 128,
        "family overlap",
    )
    excluded.update(map(family, old))
    check = predict(old, panel(tower, "P35-forecast"))
    for mode in ("additive", "both"):
        np.testing.assert_allclose(check[mode], previous["frozen"][mode]["predictions"], atol=1e-10)
    stats.update(predictions=check["continued"].tolist(), chosen=choose(check["continued"]))
    opponents = panel(tower, "P36-forecast")
    pending = []
    picks = []
    groups = 0
    with Builds(sim, 100) as box:
        for seed in range(1, 33):
            if (out / "STOP").exists():
                raise RuntimeError("STOP")
            for t in pool(box, f"P36-{seed}")[::8]:
                if family(t) not in excluded:
                    pending.append(t)
                    excluded.add(family(t))
            n = len(pending) // 4 * 4
            if not n:
                continue
            teams, pending = pending[:n], pending[n:]
            scores = predict(teams, opponents)
            for i in range(0, n, 4):
                groups += 1
                choices = {k: int(np.argmax(v[i : i + 4])) for k, v in scores.items()}
                if choices["additive"] != choices["both"]:
                    picks.append(
                        dict(
                            group=groups,
                            teams=teams[i : i + 4],
                            chosen=choices,
                            scores={k: v[i : i + 4].tolist() for k, v in scores.items()},
                        )
                    )
                if len(picks) == 32:
                    break
            print(seed, groups, len(picks), flush=True)
            if len(picks) == 32:
                break
    verify(len(picks) == 32, "insufficient disagreements")
    frozen = dict(picks=picks, groups=groups, diagnostic=stats)
    atomic(out / "frozen.json", frozen)
    entrants = [
        dict(team=p["teams"][p["chosen"][mode]]) for p in picks for mode in ("additive", "both")
    ]
    path = out / "test"
    path.mkdir()
    evaluate(root, sim, path, entrants, "P36-test", 32, lambda rows: rows)
    result = json.loads((path / "results.json").read_bytes())
    verify(result["games"] <= 143360, "budget")
    x = np.array([r["lengths"] for r in result["rows"]]).reshape(32, 2, 32)
    delta = x[:, 1] - x[:, 0]
    primary = spread(delta)
    primary["iqm"] = float(np.sort(delta.mean(axis=1))[8:24].mean())
    atomic(
        out / "results.json",
        dict(result, **frozen, primary=primary, means=x.mean(axis=(0, 2)).tolist()),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "fit", "root", "sim", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()

    def deadline(*_):
        raise TimeoutError("P36 deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(900)
    run(args.folder, args.fit, args.root, args.sim, args.out)
