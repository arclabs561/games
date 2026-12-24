"""Paired comparison of inherited settings, fresh variation and fixed settings."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon.adaptive_edits import KINDS, Strategy
from pokemon.overnight import atomic
from pokemon.p53_report import read
from pokemon.p74_counts import summarize
from pokemon.p76_analysis import account, contrast, validate
from pokemon.p77 import ARMS, SEEDS, WIDTH
from pokemon.scale_audit import verify


def check_group(group, seed):
    verify(
        [r["arm"] for r in group] == list(ARMS) and all(r["seed"] == seed for r in group),
        "Arm pairing",
    )
    fixed, redraw, inherit = group
    for row in group:
        validate(row, width=WIDTH, keep=2)
        verify(row["candidates"][:WIDTH] == fixed["candidates"][:WIDTH], "Founder drift")
        for b in row["candidates"][WIDTH:]:
            strategy = Strategy(**b["strategy"])
            if row["arm"] == "fixed":
                verify(
                    tuple(strategy.weights) == Strategy().weights
                    and strategy.ev_step == strategy.neighbors == 16,
                    "Fixed settings changed",
                )
    verify(
        redraw["candidates"][:30] == inherit["candidates"][:30]
        and redraw["rounds"][:2] == inherit["rounds"][:2],
        "Premature divergence",
    )


def report(folder):
    raw = read(folder / "raw.json")
    groups = raw["rows"]
    verify(
        len(groups) == SEEDS and read(folder / "status.json")["stage"] == "complete",
        "Incomplete trial",
    )
    verify(
        [[{k: v for k, v in r.items() if k != "test"} for r in group] for group in groups]
        == read(folder / "frozen.json"),
        "Changed choices",
    )
    for seed, group in enumerate(groups):
        check_group(group, seed)
    account(groups, raw["counts"])
    for k, v in raw["totals"].items():
        verify(sum(c[k] for c in raw["counts"].values()) == v, "Accounting drift")
    rows = [r for group in groups for r in group]
    scores = {k: np.array([r["test"] for r in rows if r["arm"] == k]) for k in ARMS}
    coverage = summarize(rows)
    pooled = summarize([dict(r, arm="all") for r in rows])["all"]

    def compact(d):
        return {k: v for k, v in d.items() if k != "builds_by_ordered_lineup"}

    finalists = []
    for r in rows:
        j = r["selection"]["winner"]
        b = r["candidates"][j]
        finalists.append(
            dict(
                seed=r["seed"],
                arm=r["arm"],
                test=r["test"],
                team=b["team"],
                stats=b["stats"],
                id=j,
                strategy=b.get("strategy"),
            )
        )
    return dict(
        **{k: v for k, v in raw.items() if k != "rows"},
        means={k: float(v.mean()) for k, v in scores.items()},
        primary=contrast(scores["inherit"] - scores["fixed"], seed=77),
        redraw_minus_fixed=contrast(scores["redraw"] - scores["fixed"], seed=77),
        inherit_minus_redraw=contrast(scores["inherit"] - scores["redraw"], seed=77),
        coverage={k: compact(v) for k, v in coverage.items()},
        pooled=pooled,
        edits={
            k: dict(
                Counter(b["op"] for r in rows if r["arm"] == k for b in r["candidates"][WIDTH:])
            )
            for k in ARMS
        },
        kinds=KINDS,
        finalists=finalists,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    atomic(args.out, report(args.folder))
