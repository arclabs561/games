"""Check all raw battle charges, finalist scores and identical replay opportunities."""

import argparse
import gzip
import json
from pathlib import Path

from pokemon.overnight import atomic
from pokemon.p20 import streak
from pokemon.p31 import ARMS, SEEDS, summarize
from pokemon.scale_audit import verify


def audit(folder):
    data = json.loads((folder / "results.json").read_bytes())
    rows = data["rows"]
    frozen = json.loads((folder / "frozen.json").read_bytes())
    verify(len(rows) == 61 and summarize(rows) == data["primary"], "summary")
    verify([r["arm"] for r in rows] == list(ARMS) * 20 + ["incumbent"], "arm order")
    saved = 0
    games = 0
    for seed in SEEDS:
        cache = {}
        pool = json.loads((folder / f"pool-{seed}.json").read_bytes())
        entrants = rows[(seed - 1) * 3 : seed * 3]
        verify(len({tuple(r["initial"]) for r in entrants}) == 1, "warm start")
        for r in entrants:
            used = 0
            observed = {}
            rounds = {}
            with gzip.open(folder / f"{seed}-{r['arm']}.jsonl.gz") as f:
                for line in f:
                    i, j, path = json.loads(line)
                    limit = 5000 if j < 2 else 6500
                    budget = limit - used
                    verify(0 < len(path) <= budget, "charge")
                    used += len(path)
                    if budget >= 70:
                        if (i, j) in cache:
                            verify(cache[i, j] == path, "different commands")
                            saved += len(path)
                        cache[i, j] = path
                    if len(path) < 70 and path[-1]["winner"] == "p1" and not path[-1]["capped"]:
                        verify(used == limit, "partial attempt")
                        continue
                    target = observed if j < 2 else rounds
                    target.setdefault(i if j < 2 else j, []).append(
                        (j if j < 2 else i, streak(path))
                    )
            scores = {i: sum(w for _, w in v) / 2 for i, v in observed.items() if len(v) == 2}
            verify(list(scores) == r["seen"] and list(scores.values()) == r["scores"], "discovery")
            chosen = sorted(scores, key=lambda i: -scores[i])[:4]
            complete = [v for v in rounds.values() if len(v) == 4]
            verify(all([i for i, _ in v] == chosen for v in complete), "shortlist")
            best = max(chosen, key=lambda i: sum(dict(v)[i] for v in complete))
            verify(used == 6500 and pool[best] == r["team"] and best == r["winner"], "selection")
            games += used
    for i, (a, b) in enumerate(zip(frozen, rows, strict=True)):
        verify(all(b[k] == v for k, v in a.items()), "changed finalist")
        with gzip.open(folder / f"test-{i}.gz") as f:
            paths = [json.loads(line) for line in f]
        verify(len(paths) == 64 and list(map(streak, paths)) == b["lengths"], "test streaks")
        games += sum(map(len, paths))
    verify(games == data["games"], "total")
    return dict(games=games, reusable=saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--profile", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    checks = audit(args.folder)
    if args.output:
        result = json.loads((args.folder / "results.json").read_bytes())
        result.update(audit=checks, profile=json.loads(args.profile.read_bytes()))
        atomic(args.output, result)
    print(json.dumps(checks))
