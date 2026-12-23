"""Retrospective ranking sensitivity to either player in the frozen P56 panel."""

import json
from itertools import combinations
from pathlib import Path

from pokemon.p55_analysis import panel

HERE = Path(__file__).parent / "results"
CONTRASTS = (("GG", "VG"), ("GV", "VV"), ("GG", "GV"), ("VG", "VV"))


def change(a, b):
    """Distinguish strict order reversals from creating or breaking a tie."""
    return "reversal" if a * b < 0 else "tie_change" if (a == 0) != (b == 0) else "same"


def analyze(results, finalists):
    rows, teams = results["rows"], finalists["rows"]
    if (
        len(rows) != 64
        or [r["i"] for r in rows] != list(range(64))
        or [r["i"] for r in teams] != list(range(64))
    ):
        raise ValueError("Expected matching 64-run panels")
    outputs = []
    duplicates = 0
    unique_total = 0
    parsed = []
    for row, source in zip(rows, teams, strict=True):
        specimens = source["teams"]
        if len(specimens) != 4:
            raise ValueError("Expected four finalists")
        keys = [json.dumps(t, sort_keys=True) for t in specimens]
        unique = list(dict.fromkeys(keys))
        indices = [keys.index(k) for k in unique]
        duplicates += 4 - len(indices)
        unique_total += len(indices)
        values = {k: (panel(v, 32, 4) * 2).astype(int) for k, v in row["outcomes"].items()}
        if set(values) != {"GG", "VG", "GV", "VV"}:
            raise ValueError("Expected all policy pairings")
        for a, b in combinations(range(4), 2):
            if keys[a] == keys[b] and any((v[a] != v[b]).any() for v in values.values()):
                raise ValueError("Duplicate finalist replay mismatch")
        parsed.append((row["i"], specimens, indices, values))
    for before, after in CONTRASTS:
        counts = dict(
            comparisons=0,
            reversal=0,
            tie_change=0,
            same=0,
            replicated_reversals=0,
            runs_with_reversal=0,
            changed_leader_sets=0,
            disjoint_leaders=0,
        )
        examples: list[dict] = []
        per_run = []
        for run, specimens, indices, values in parsed:
            a, b = values[before], values[after]
            scores = [v.sum(axis=(1, 2)) for v in (a, b)]
            leader_sets = [
                [i for i in indices if s[i] == max(s[j] for j in indices)] for s in scores
            ]
            counts["changed_leader_sets"] += leader_sets[0] != leader_sets[1]
            counts["disjoint_leaders"] += not set(leader_sets[0]) & set(leader_sets[1])
            reversals = []
            for left, right in combinations(indices, 2):
                margins = [int(s[left] - s[right]) for s in scores]
                state = change(*margins)
                counts["comparisons"] += 1
                counts[state] += 1
                if state != "reversal":
                    continue
                halves = [
                    [int((v[left, :, sl] - v[right, :, sl]).sum()) for v in (a, b)]
                    for sl in (slice(0, 2), slice(2, 4))
                ]
                stable = all(
                    change(*h) == "reversal"
                    and all(x * y > 0 for x, y in zip(h, margins, strict=True))
                    for h in halves
                )
                counts["replicated_reversals"] += stable
                detail = dict(
                    run=run,
                    indices=[left, right],
                    margins=margins,
                    halves=halves,
                    stable=stable,
                    scores=[[int(s[left]), int(s[right])] for s in scores],
                    teams=[specimens[left], specimens[right]],
                )
                reversals.append([left, right])
                examples.append(detail)
            counts["runs_with_reversal"] += bool(reversals)
            per_run.append(
                dict(run=run, distinct=len(indices), leaders=leader_sets, reversals=reversals)
            )
        example = (
            max(examples, key=lambda e: (e["stable"], min(map(abs, e["margins"])), -e["run"]))
            if examples
            else None
        )
        outputs.append(dict(before=before, after=after, **counts, example=example, runs=per_run))
    return dict(
        runs=64,
        finalist_instances=256,
        distinct_instances=unique_total,
        duplicate_instances=duplicates,
        comparisons=outputs,
        units="Scores are integer half-points out of 256; halves are out of 128.",
        notes=[
            "Retrospective comparisons among four preselected finalists per run. No new battles or policy selection.",
            "Exact duplicate finalist builds collapse within each run; distinct repeats across runs remain separate observations.",
            "Each half contains one side-swapped pair against every opponent. Both halves share the same 32 opponents.",
            "Strict reversals require opposite nonzero margins. Tie changes are reported separately. Leader sets retain every tie.",
            "The worked example maximizes the smaller absolute margin among stable reversals, when any exist. It was selected after seeing outcomes.",
            "These counts do not establish population rank changes, and repeated comparisons are dependent.",
        ],
    )


def report():
    return analyze(
        json.loads((HERE / "p56.json").read_bytes()), json.loads((HERE / "p54.json").read_bytes())
    )


if __name__ == "__main__":
    (HERE / "p56-ranks.json").write_text(json.dumps(report(), indent=2) + "\n")
