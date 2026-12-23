"""Compare pre-battle representation models on unseen Tower families."""

import argparse
import gzip
import json
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic, revision
from pokemon.p18 import spread
from pokemon.p18_builds import Builds
from pokemon.p20 import ladder, streak
from pokemon.p20_tower import Tower
from pokemon.p25 import evaluate
from pokemon.p31_gp import pool
from pokemon.p33 import load
from pokemon.p35_model import MODES, Design, fit
from pokemon.scale_audit import verify


def training(folder):
    rows = load(folder)
    panels = {}
    for seed in range(1, 21):
        with gzip.open(folder / f"panels-{seed}.gz") as f:
            panels[seed] = json.load(f)[:2]
    outcomes = {}
    for r in json.loads((HERE / "results/p31.json").read_bytes())["rows"][:-1]:
        with gzip.open(folder / f"{r['seed']}-{r['arm']}.jsonl.gz") as f:
            complete = set(r["seen"])
            for line in f:
                i, j, b = json.loads(line)
                if i in complete and j < 2:
                    k = (r["seed"], i, j)
                    wins = streak(b)
                    verify(outcomes.setdefault(k, wins) == wins, "inconsistent replay")
    foes = [g["rival"] for pair in panels.values() for games in pair for g in games]
    indices = []
    labels = []
    slots = {}
    for s in panels:
        for i, t in enumerate(json.loads((folder / f"pool-{s}.json").read_bytes())):
            slots[s, json.dumps(t, sort_keys=True)] = i
    for a, r in enumerate(rows):
        seed = r["seed"]
        i = slots[seed, json.dumps(r["team"], sort_keys=True)]
        scores = [outcomes[seed, i, j] for j in range(2)]
        verify(sum(scores) == 2 * r["score"], "label mismatch")
        for j, w in enumerate(scores):
            for k in range(min(w + 1, 70)):
                indices.append((a, ((seed - 1) * 2 + j) * 70 + k, k // 7))
                labels.append(int(k < w))
    return rows, foes, indices, np.array(labels)


def candidates(box, excluded):
    buckets = [[], []]
    used = set(excluded)
    for seed in range(1, 11):
        for i, t in enumerate(pool(box, f"P35-{seed}")[::4]):
            k = tuple(sorted(m["species"] for m in t))
            if k not in used and len(buckets[i % 2]) < 64:
                buckets[i % 2].append(t)
                used.add(k)
        if all(len(b) == 64 for b in buckets):
            return [t for pair in zip(*buckets, strict=True) for t in pair]
    raise ValueError("Insufficient unseen teams")


def panel(tower, prefix):
    return [g["rival"] for j in range(24) for g in ladder(tower, j, prefix=prefix)]


def choose(means):
    return (np.argmax(means.reshape(-1, 8), axis=1) + np.arange(len(means) // 8) * 8).tolist()


def forecast(data, models):
    return {
        mode: np.array([data.compute(w, mode).reshape(128, 24, 70) for w in ws])
        for mode, ws in models.items()
    }


def expected(p):
    return np.cumprod(p, axis=-1).sum(axis=-1).mean(axis=-1)


def report(frozen, rows, probs, *, shape=(128, 24)):
    lengths = np.array([r["lengths"] for r in rows])
    verify(lengths.shape == shape, "test panel")
    k = np.arange(70)
    played = k <= lengths[:, :, None]
    y = k < lengths[:, :, None]
    metrics = {}
    for mode, values in probs.items():
        p = values.mean(axis=0).clip(1e-12, 1 - 1e-12)
        r = frozen[mode]
        selected = lengths[r["chosen"]]
        metrics[mode] = dict(
            mean=float(selected.mean()),
            silver=int((selected >= 35).sum()),
            logLoss=float(-np.log(np.where(y, p, 1 - p))[played].mean()),
            rmse=float(np.mean((lengths.mean(axis=1) - r["predictions"]) ** 2) ** 0.5),
            initializations=[float(lengths[ids].mean()) for ids in r["individual"]],
        )
    delta = lengths[frozen["both"]["chosen"]] - lengths[frozen["additive"]["chosen"]]
    primary = spread(delta)
    q = len(delta) // 4
    primary["iqm"] = float(np.sort(delta.mean(axis=1))[q:-q].mean())
    return dict(metrics=metrics, primary=primary)


def type_lookup(sim):
    types = json.loads(
        subprocess.check_output(
            [
                "node",
                "-e",
                'const d=require(process.argv[1]).Dex.mod("gen3");console.log(JSON.stringify(Object.fromEntries(d.species.all().map(s=>[s.name,s.types]))))',
                str(sim.resolve()),
            ]
        )
    )
    types["Farfetch'd"] = types["Farfetch’d"]
    return types


def run(folder, root, sim, out):
    out.mkdir()
    start = time.monotonic()
    rows, foes, indices, y = training(folder)
    families = {r["family"] for r in rows}
    print("training", len(rows), len(y), flush=True)
    with Builds(sim, 100) as box:
        teams = candidates(box, families)
    types = type_lookup(sim)
    data = Design([r["team"] for r in rows], foes, types, indices)
    diagnostics = {}
    base, stats = fit(data, y, "additive", 0, np.zeros(data.count("additive")))
    models = {"additive": [base]}
    diagnostics["additive"] = [stats]
    print("additive", stats, flush=True)

    def train(task):
        mode, seed = task
        if (out / "STOP").exists():
            raise RuntimeError("STOP")
        w, stats = fit(data, y, mode, seed, base)
        np.save(out / f"{mode}-{seed}.npy", w)
        print(mode, seed, stats, flush=True)
        return mode, w, stats

    with ThreadPoolExecutor(5) as executor:
        for mode, w, stats in executor.map(train, [(m, s) for m in MODES[1:] for s in range(1, 6)]):
            models.setdefault(mode, []).append(w)
            diagnostics.setdefault(mode, []).append(stats)
    np.save(out / "additive.npy", base)
    atomic(out / "vocabulary.json", data.vec.get_feature_names_out().tolist())
    tower = Tower(root, 100)

    def predict(prefix):
        opponents = panel(tower, prefix)
        ids = [(i, j, (j % 70) // 7) for i in range(128) for j in range(len(opponents))]
        return forecast(Design(teams, opponents, types, ids, data.vec), models)

    frozen = {}
    for mode, p in predict("P35-forecast").items():
        scores = expected(p.mean(axis=0))
        frozen[mode] = dict(
            predictions=scores.tolist(),
            chosen=choose(scores),
            individual=[choose(expected(x)) for x in p],
        )
    atomic(out / "frozen.json", dict(teams=teams, frozen=frozen, diagnostics=diagnostics))
    print("frozen", time.monotonic() - start, flush=True)
    probs = predict("P35-test")
    path = out / "test"
    path.mkdir()
    evaluate(root, sim, path, [dict(team=t) for t in teams], "P35-test", 24, lambda r: r)
    result = json.loads((path / "results.json").read_bytes())
    verify(result["games"] <= 215040, "budget")
    result.update(
        frozen=frozen,
        diagnostics=diagnostics,
        trainBuilds=len(rows),
        trainFamilies=len(families),
        trainBattles=len(y),
        seconds=time.monotonic() - start,
        revision=revision(HERE),
        **report(frozen, result["rows"], probs),
    )
    atomic(out / "results.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "root", "sim", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()

    def deadline(*_):
        raise TimeoutError("P35 deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(1800)
    run(args.folder, args.root, args.sim, args.out)
