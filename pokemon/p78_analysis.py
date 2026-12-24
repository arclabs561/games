"""Recount archived finalists on shared lists and quantify conditional uncertainty."""

import argparse
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from pokemon.overnight import HERE, atomic, dump
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.scale_audit import verify


def wilson(wins, n):
    p = wins / n
    z = 1.959963984540054
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return dict(
        wins=int(wins),
        n=n,
        rate=float(p),
        interval=[
            0.0 if wins == 0 else max(0, mid - half),
            1.0 if wins == n else min(1, mid + half),
        ],
    )


def paired(v):
    a = np.asarray(v)
    return dict(wins=int((a > 0).sum()), ties=int((a == 0).sum()), losses=int((a < 0).sum()))


def summarize(scores, finalists):
    a = np.asarray(scores, dtype=float)
    verify(a.shape == (200, 56) and np.isfinite(a).all(), "Score matrix")
    positions = {(r["seed"], r["arm"]): i for i, r in enumerate(finalists)}
    verify(
        set(positions) == {(s, arm) for s in range(28) for arm in ("mate", "clone")},
        "Finalist identities",
    )
    diff = np.stack([a[:, positions[s, "mate"]] - a[:, positions[s, "clone"]] for s in range(28)])
    lists = diff.mean(axis=0)
    runs = diff.mean(axis=1)
    means = a.mean(axis=0)
    order = np.argsort(-means, kind="stable")
    ranks = np.empty(56, dtype=int)
    ranks[order] = np.arange(1, 57)
    rng = np.random.default_rng(78)
    boot = np.empty((10000, 56))
    primary = np.empty(10000)
    for start in range(0, 10000, 100):
        draw = rng.integers(0, 200, (100, 200))
        boot[start : start + 100] = a[draw].mean(axis=1)
        primary[start : start + 100] = lists[draw].mean(axis=1)
    null_rng = np.random.default_rng(78)
    extreme = 0
    for _ in range(100):
        signs = null_rng.choice([-1, 1], (1000, 200))
        extreme += int((abs(signs @ lists) >= abs(lists.sum()) - 1e-10).sum())
    cross_rng = np.random.default_rng(78)
    crossed = np.empty(10000)
    for start in range(0, 10000, 100):
        rr = cross_rng.integers(0, 28, (100, 28))
        cc = cross_rng.integers(0, 200, (100, 200))
        crossed[start : start + 100] = diff[rr[:, :, None], cc[:, None, :]].mean(axis=(1, 2))
    rank_boot = np.argsort(np.argsort(-boot, axis=1, kind="stable"), axis=1) + 1
    lo, hi = np.quantile(primary, [0.025, 0.975]).tolist()
    p = (extreme + 1) / 100001
    old = np.asarray([r["mean"] for r in finalists])
    leader = int(np.argmax(old))
    correlation = float(spearmanr(old, means).statistic) if np.ptp(old) and np.ptp(means) else None
    return dict(
        primary=dict(
            mean=float(lists.mean()),
            interval=[lo, hi],
            p=p,
            advance=bool(lists.mean() > 1 and lo > 0 and p < 0.05),
        ),
        crossed_interval=np.quantile(crossed, [0.025, 0.975]).tolist(),
        central14=float(np.sort(runs)[7:21].mean()),
        paired=dict(runs=paired(runs), lists=paired(lists), attempts=paired(diff)),
        blocks=[
            dict(first=i + 1, last=i + 40, mean=float(lists[i : i + 40].mean()))
            for i in range(0, 200, 40)
        ],
        rank_correlation=correlation,
        old_leader=dict(index=leader, rank=int(ranks[leader]), retained=bool(ranks[leader] == 1)),
        teams=[
            dict(
                index=i,
                seed=r["seed"],
                arm=r["arm"],
                mean=float(means[i]),
                mean_interval=np.quantile(boot[:, i], [0.025, 0.975]).tolist(),
                rank=int(ranks[i]),
                rank_interval=np.quantile(rank_boot[:, i], [0.025, 0.975]).tolist(),
                silver=wilson(int((a[:, i] >= 35).sum()), 200),
                gold=wilson(int((a[:, i] >= 70).sum()), 200),
            )
            for i, r in enumerate(finalists)
        ],
    )


def report(folder, deps=None):
    raw = read(folder / "raw.json")
    status = read(folder / "status.json")
    verify(status.get("stage") == "complete", "Incomplete run")
    verify(digest(HERE / "results/p76.json") == raw["files"]["results/p76.json"], "Archive hash")
    prior = read(HERE / "results/p76.json")
    verify(raw["compiled"] == prior["compiled"], "Engine mismatch")
    manifest = read(folder / "manifest.json")
    verify(all(raw[k] == v for k, v in manifest.items()), "Manifest drift")
    rows = raw["rows"]
    verify(len(rows) == 200, "List count")
    teams = [dump([r["team"], None]) for r in prior["finalists"]]
    unique = list(dict.fromkeys(teams))
    first = [teams.index(k) for k in unique]
    tower = None
    if deps is not None:
        from pokemon.emerald_streak import Streak
        from pokemon.frontier_setup import verified_inputs

        root, _, engine = verified_inputs(deps)
        verify(engine == raw["compiled"], "Local engine mismatch")
        tower = Streak(root)
    for i, r in enumerate(rows):
        verify(r["i"] == i and r == read(folder / f"scores-{i}.json"), "Per-list scores")
        v = r["scores"]
        verify(len(v) == 56 and all(type(x) is int and 0 <= x <= 70 for x in v), "Streak bounds")
        verify(
            all(v[j] == v[teams.index(teams[j])] for j in range(56)), "Duplicate outcome mismatch"
        )
        verify(
            r["requested"] == 56
            and r["starts"] == len(first)
            and r["games"] == sum(min(v[j] + 1, 70) for j in first),
            "First-loss accounting",
        )
        verify(
            type(r["caps"]) is int and 0 <= r["caps"] <= sum(v[j] < 70 for j in first),
            "Timeout bounds",
        )
        panel = read(folder / f"list-{i}.json")
        verify(
            len(panel) == 70
            and all(
                set(("trainer", "rival", "seed", "aiSeed")) <= g.keys() and len(g["rival"]) == 3
                for g in panel
            ),
            "List definition",
        )
        if tower is not None:
            from pokemon.emerald_probe import schedule

            verify(panel == schedule(tower, f"P78-test-{i}", 70, True), "List regeneration")
    for k, v in raw["totals"].items():
        verify(sum(r[k] for r in rows) == v == status[k], "Run totals")
    return dict(**raw, summary=summarize([r["scores"] for r in rows], prior["finalists"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--deps", type=Path)
    args = p.parse_args()
    atomic(args.out, report(args.folder, args.deps))
