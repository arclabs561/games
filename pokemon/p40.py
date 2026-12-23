"""Out-of-sample comparison of the P39 threshold and lead ranking stability."""

import argparse
import gzip
import json
import random
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import WORKER, identity
from pokemon.overnight import HERE, ask, atomic, dump, revision, seed
from pokemon.p18_builds import Builds
from pokemon.p20_tower import Tower
from pokemon.p25 import evaluate
from pokemon.p36 import family
from pokemon.p38 import candidates, field, orders, paired, predictor
from pokemon.scale_audit import verify


def prior(k):
    return json.loads((HERE / f"results/p{k}.json").read_bytes())


def decisions(scores, practice):
    known = scores.argmax(axis=1)
    old = np.repeat(practice.argmax(axis=1), scores.shape[-1] // 4, axis=1)
    margin = scores.max(axis=1) - np.take_along_axis(scores, old[:, None, :], axis=1)[:, 0]
    return [
        [
            int(i),
            int(j),
            int(old[i, j]),
            int(known[i, j]),
            float(margin[i, j]),
            bool(margin[i, j] >= 0.05),
        ]
        for i, j in zip(*np.where(known != old), strict=True)
    ]


def freeze(folder, fit, root, sim):
    predict, used = predictor(folder, fit, sim)
    used.update(family(t) for t in prior(38)["teams"])
    with Builds(sim, 100) as box:
        teams = candidates(box, used, prefix="P40", groups=128)[::3]
    tower = Tower(root, 100)
    foes = field(tower, "P40-scout", 64)
    blind = field(tower, "P40-blind")

    def estimates(panel):
        n = len(panel)
        return (
            predict(teams, [e["rival"] for e in panel], [3 + 4 * i // n for i in range(n)])
            .mean(axis=0)
            .reshape(128, 4, n)
        )

    scores = estimates(foes)
    practice = estimates(blind).reshape(128, 4, 4, 32).mean(axis=-1)
    return dict(
        teams=teams,
        foes=foes,
        scores=scores.tolist(),
        practice=practice.tolist(),
        cases=decisions(scores, practice),
    )


def games(d, case):
    i, j, a, b, *_ = case
    for k in range(8):
        label = f"P40-{i}-{j}-{k}"
        r = dict(d["foes"][j], seed=seed(label), aiSeed=random.Random(label).getrandbits(32))
        for idx in (a, b):
            yield dict(r, team=d["teams"][4 * i + idx])


def scout(sim, out, d):
    def work(worker):
        count = caps = 0
        with subprocess.Popen(
            ["node", str(WORKER), str(sim.resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                with gzip.open(out / f"scout-{worker}.gz", "xt", compresslevel=1) as log:
                    for n in range(worker, len(d["cases"]), 15):
                        if (out / "STOP").exists():
                            raise RuntimeError("STOP")
                        replies = ask(proc, dict(games=list(games(d, d["cases"][n]))))
                        verify(
                            len(replies) == 16
                            and all(
                                b["commands"] and b["winner"] in ("p1", "p2", "") for b in replies
                            ),
                            "invalid result",
                        )
                        print(dump([n, replies]), file=log)
                        count += 16
                        caps += sum(b["capped"] for b in replies)
                        if count % 512 == 0:
                            atomic(out / f"progress-{worker}.json", dict(games=count, caps=caps))
            finally:
                proc.terminate()
        return count, caps

    with ThreadPoolExecutor(15) as workers:
        totals = list(workers.map(work, range(15)))
    return dict(games=sum(x for x, _ in totals), caps=sum(y for _, y in totals))


def leads(lengths):
    d = prior(38)
    stats = prior(39)
    rows = []
    for i, (a, b) in enumerate(zip(d["lengths"], lengths, strict=True)):
        old = np.mean(a, axis=1)
        new = np.mean(b, axis=1)
        pick = int(old.argmax())
        rows.append(
            dict(
                team=d["teams"][4 * i],
                old=old.tolist(),
                new=new.tolist(),
                pick=pick,
                support=stats["leads"][i]["shares"][pick],
                still=bool(new[pick] == new.max()),
                ties=int((new == new.max()).sum()),
                shortfall=float(new.max() - new[pick]),
            )
        )
    return rows


def analyze(cases, delta):
    verify(delta.shape == (len(cases), 8) and np.isin(delta, [-1, 0, 1]).all(), "shape")
    panel = np.zeros((128, 256))
    rule = np.zeros_like(panel)
    for (i, j, a, b, gap, keep), v in zip(cases, delta, strict=True):
        verify(a != b and keep == (gap >= 0.05), "threshold")
        panel[i, j] = v.mean()
        if keep:
            rule[i, j] = v.mean()
    summary = paired(rule - panel, 4)
    return dict(
        primary=summary,
        full=paired(panel, 4),
        rule=paired(rule, 4),
        n=panel.size,
        changes=len(cases),
        kept=sum(c[-1] for c in cases),
        rounds=[
            [float(x[:, 64 * r : 64 * (r + 1)].mean()) for x in (panel, rule)] for r in range(4)
        ],
    )


def run(folder, fit, root, sim, out):
    start = time.monotonic()
    out.mkdir()
    verify(identity(sim) == prior(38)["engine"], "engine")
    frozen = freeze(folder, fit, root, sim)
    atomic(out / "frozen.json", dict(frozen, revision=revision(HERE)))
    print("frozen", len(frozen["cases"]), sum(c[-1] for c in frozen["cases"]), flush=True)
    results = scout(sim, out, frozen)
    atomic(out / "scout.json", results)
    print("scout", results, flush=True)
    path = out / "leads"
    path.mkdir()
    entries = [dict(team=t) for team in prior(38)["teams"][::4] for t in orders(team)]
    evaluate(root, sim, path, entries, "P40-streak", 32, lambda r: r, workers=15)
    saved = json.loads((path / "results.json").read_bytes())
    verify(saved["games"] + results["games"] <= 954368, "budget")
    atomic(
        out / "finished.json",
        dict(seconds=time.monotonic() - start, games=saved["games"] + results["games"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "fit", "root", "sim", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    args = cli.parse_args()

    def stop(*_):
        raise TimeoutError("P40 deadline")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(1800)
    run(args.folder, args.fit, args.root, args.sim, args.out)
