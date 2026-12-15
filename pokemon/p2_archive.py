"""Verify archived P2 summaries against immutable raw battle shards; no battles run.

python -m pokemon.p2_archive /path/to/games --out pokemon/results/p2-provenance.json
"""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from pokemon import p2

RUNS = {"replicate": "44824691419", "switch": "44824695539", "strength": "44824699683"}


def counts(shards):
    """Count outcomes in team order, rejecting missing or repeated battle identities."""
    pairs = {}
    seen = set()
    diagnostics = Counter()
    flagged = []
    for shard in shards:
        for b in shard["battles"]:
            if b["key"] in seen:
                raise ValueError("duplicate battle key")
            seen.add(b["key"])
            _, i, j, g = b["key"].rsplit("-", 3)
            side = "p1" if int(g) % 2 == 0 else "p2"
            row = pairs.setdefault(f"{i}-{j}", Counter())
            row["games"] += 1
            outcome = (
                "wins"
                if b["winner"] == side
                else "losses"
                if b["winner"] in ("p1", "p2")
                else "ties"
            )
            row[outcome] += 1
            row["turn_limit"] += int(b["limited"])
            row["turns"] += b["turns"]
            row["switches_i"] += b["switches"][side]
            row["switches_j"] += b["switches"]["p2" if side == "p1" else "p1"]
            diagnostics["choice_errors"] += b["errors"]
            diagnostics["stat_problems"] += len(b["stat_problems"])
            diagnostics.update(b["checks"])
            if b["checks"].get("differ", 0):
                flagged.append({"key": b["key"], "winner": b["winner"], "checks": b["checks"]})
    return pairs, dict(diagnostics), flagged


def verify(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    out = {"analysis_commit": git("rev-parse", "github/runs/p2").decode().strip(), "arms": {}}
    for arm, run in RUNS.items():
        commit = git("rev-parse", f"github/compute/P2-{arm}-{run}").decode().strip()
        shards, sources = [], []
        summary = p2.load(f"p2-{arm}")
        assert summary is not None, arm
        paths = (
            [f"runs/P2-{arm}/{run}/battles-1.json"]
            if arm == "strength"
            else [f"runs/P2-{arm}/{run}/seed-{index}/battles-{index}.json" for index in range(1, 5)]
        )
        for path in paths:
            raw = git("show", f"{commit}:{path}")
            shard = json.loads(raw)
            assert shard["teams"] == summary["teams"]
            assert shard["seed"] == summary["seed"]
            assert shard["policies"] == summary["policies"]
            assert shard["showdown_commit"] == summary["showdown_commit"]
            assert shard["games"] == summary["games"] == 40
            assert shard["turn_limit"] == summary["turn_limit"] == 300
            shards.append(shard)
            sources.append(
                {"path": path, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
            )
        expected_keys = {
            f"p2-{arm}-{pair}-{game}" for pair in summary["pairs"] for game in range(40)
        }
        assert {b["key"] for shard in shards for b in shard["battles"]} == expected_keys
        rows, checks, flagged = counts(shards)
        assert rows.keys() == summary["pairs"].keys()
        for key, row in rows.items():
            assert row["games"] == 40
            for field in (
                "games",
                "wins",
                "losses",
                "ties",
                "turns",
                "switches_i",
                "switches_j",
                "turn_limit",
            ):
                assert row[field] == summary["pairs"][key][field], (arm, key, field)
        assert checks.get("choice_errors", 0) == summary["choice_errors"] == 0
        assert checks.get("stat_problems", 0) == len(summary["stat_problems"]) == 0
        assert checks.get("differ", 0) == summary["damage_checks"].get("differ", 0)
        assert checks["agree"] == summary["damage_checks"]["agree"]
        out["arms"][arm] = {
            "commit": commit,
            "sources": sources,
            "battles": sum(r["games"] for r in rows.values()),
            "pairs": len(rows),
            "checks": checks,
            "flagged_battles": flagged,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(verify(args.repo), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
