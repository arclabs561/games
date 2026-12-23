"""Verify P21 checkpoint comparisons and splits from raw simulator responses."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from pokemon.p21 import CAP, SEEDS, rosters
from pokemon.scale_audit import verify


def audit(out):
    report = json.loads((out / "report.json").read_bytes())
    verify(report["status"] == "completed" and len(report["checkpoints"]) == 6, "Not complete")
    teams, labels = rosters()
    verify(labels == report["teams"], "Team definitions changed")
    seen = set()
    totals = Counter()
    hashes = {}

    def read(name):
        with gzip.open(out / (name + ".jsonl.gz")) as f:
            for line in f:
                s, q, b = json.loads(line)
                totals["games"] += b["games"]
                totals["caps"] += b["caps"]
                yield s, q, b

    for step in range(5):
        path = out / f"models-{step}.json"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        models = json.loads(path.read_bytes())
        verify(len(models) == SEEDS, "Missing model")
        jobs = Counter()
        for s, q, b in read(f"train-{step}"):
            i = teams.index(q["team"])
            verify(not labels[i]["heldout"] and q["seed"] not in seen, "Training leak")
            seen.add(q["seed"])
            jobs[s, i] += 1
            totals["training"] += b["games"]
            for r in b["examples"]:
                ids = [o["index"] for o in r["options"]]
                verify(ids == sorted(set(ids)) and min(ids) >= 0 and max(ids) < 9, "Action mapping")
                if not step:
                    totals["demonstrations"] += 1
                    continue
                w = r["outcomes"]
                verify(
                    w[r["k"]] == b["win"] and len(w) == len(ids) == b["games"], "Branch coverage"
                )
                totals["positions"] += 1
                totals["decisive"] += int(min(w) != max(w))
        verify(len(jobs) == 30 and set(jobs.values()) == {48 if step else 64}, "Practice counts")
        verify(report["checkpoints"][step]["samples"] == totals["training"], "Training budget")
    for split, size in [("monitor", 32), ("test", 128)]:
        baseline = list(read(split + "-base"))
        verify(len(baseline) == 15 * size, "Baseline count")
        seeds = {q["seed"] for _, q, _ in baseline}
        verify(len(seeds) == size and seen.isdisjoint(seeds), "Encounter leakage")
        seen.update(seeds)
        for j, (_, q, _) in enumerate(baseline):
            verify(
                q["team"] == teams[j // size]
                and {**q, "team": None} == {**baseline[j % size][1], "team": None},
                "Opponent mismatch",
            )
        for c in report["checkpoints"]:
            if c["split"] != split:
                continue
            scores = [Counter() for _ in teams]
            changes = 0
            for j, (s, q, b) in enumerate(read(f"{split}-{c['step']}")):
                _, original, a = baseline[j % len(baseline)]
                verify(q == original and s == j // len(baseline), "Unpaired encounter")
                changes += int(a["opening"] != b["opening"])
                scores[j // size % 15].update(
                    n=1,
                    base=a["win"],
                    learned=b["win"],
                    gains=int(b["win"] > a["win"]),
                    losses=int(b["win"] < a["win"]),
                )
            verify(scores == c["rows"] and changes == c["opening_changes"], "Score mismatch")
            verify(all(r["n"] == size * SEEDS for r in scores), "Missing comparison")
    verify(
        totals["games"] == report["games"] <= CAP and totals["caps"] == report["caps"],
        "Budget mismatch",
    )
    return dict(counts=dict(totals), weights=hashes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    print(json.dumps(audit(cli.parse_args().folder), indent=2))
