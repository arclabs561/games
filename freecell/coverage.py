"""Recover explicit survey coverage from the three retained compute commits.

    uv run python -m freecell.coverage --repo .

Reads local Git objects only. Fetch the compute branches named in the README first
if these commits are unavailable. No solver is rerun and Git state is unchanged.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from freecell.report import HERE, by_level, least, load, loss_coverage

SOURCES = {
    "F1-a-44619109023": "e1c43d41cf8961e6c21fdf7f5fdc35c01cae131b",
    "F1-b-44619090164": "6d3e6ac0b0cdad41da62752b6bba75ceb1802fbe",
    "F1-b2-44643061114": "e1e53e25bbcee8ddeac08e95a6d5bba76f7e37b3",
}


def recover(repo: Path) -> dict:
    """Reconcile the original records with the committed summary and per-deal table."""

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True)

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for source, commit in SOURCES.items():
            for path in git("ls-tree", "-r", "--name-only", commit).splitlines():
                if Path(path).name.startswith("survey-") and path.endswith(".jsonl"):
                    target = folder / source / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(git("show", f"{commit}:{path}"))
        a = load([folder, HERE / "results/runs"], "a")
        b = load([folder, HERE / "results/runs"], "b")
    summary = json.loads((HERE / "results/f1.json").read_text())
    # The cohort must match the original survey, before open-level followups.
    if {str(k): v for k, v in by_level(a + b).items()} != summary["either solver"]:
        raise ValueError("recovered records differ from the original survey cohort")
    la, lb = least(a), least(b)
    for row in (HERE / "results/least_cells.tsv").read_text().splitlines()[1:]:
        deal, ca, cb, _ = row.split("\t")
        expected = tuple(None if c == "?" else int(c) for c in (ca, cb))
        if (la.get(int(deal)), lb.get(int(deal))) != expected:
            raise ValueError(f"recovered minima differ for deal {deal}")
    coverage = loss_coverage(a, b)
    aa = {(r["deal"], r["cells"]): r for r in a}
    bb = {(r["deal"], r["cells"]): r for r in b}
    coverage["unshared records"] = [
        {"deal": d, "cells": c, "A": aa.get((d, c)), "B": bb[(d, c)]} for d, c in coverage["B only"]
    ]
    return {"sources": SOURCES, "coverage": coverage}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()
    result = recover(args.repo)
    target = HERE / "results/loss-coverage.json"
    target.write_text(json.dumps(result, indent=1) + "\n")
    print(
        f"{result['coverage']['both']:,} shared losses; {len(result['coverage']['B only'])} B-only pairs"
    )


if __name__ == "__main__":
    main()
