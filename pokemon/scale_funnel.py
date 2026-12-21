"""Describe selection stages using recorded battles from three complete P11 seeds."""

import argparse
import json
from pathlib import Path

from pokemon.scale_audit import ARMS, SIZES, audit_step, read_step, verify


def stages(race, batches):
    entrants = race["entrants"]
    first = [sum(b[0] for b in row) for row in batches[0]["results"]]
    totals = [0] * 64
    ties = []
    tied_counts = []
    for r, batch in enumerate(batches):
        indices = [entrants.index(t) for t in batch["teams"]]
        for i, row in zip(indices, batch["results"], strict=True):
            totals[i] += sum(b[0] for b in row)
        order = sorted(indices, key=lambda i: (-totals[i], i))
        k = len(order) // 2 if r < 3 else 1
        tied = totals[order[k - 1]] == totals[order[k]]
        ties.append(tied)
        tied_counts.append(sum(totals[j] == totals[order[k - 1]] for j in order) if tied else 0)
    champion = entrants.index(race["champion"])
    rounds = []
    caps = []
    for batch in batches:
        row = batch["results"][batch["teams"].index(race["champion"])]
        rounds.append(sum(b[0] for b in row))
        caps.append(sum(b[1] for b in row))
    return dict(
        tied_cutoffs=ties,
        tied_group_sizes=tied_counts,
        all_entrant_first_wins=sum(first),
        champion_first_wins=first[champion],
        champion_first_rank=sorted(range(64), key=lambda i: (-first[i], i)).index(champion) + 1,
        champion_round_wins=rounds,
        champion_round_caps=caps,
        champion_total=sum(rounds),
    )


def aggregate(rows):
    result = {}
    for arm in ARMS:
        values = [r[arm] for r in rows]
        n = len(values)
        result[arm] = dict(
            generations=n,
            tied_cutoffs_by_round=[sum(v["tied_cutoffs"][j] for v in values) for j in range(4)],
            champion_was_first_round_leader=sum(v["champion_first_rank"] == 1 for v in values),
            all_entrant_first_rate=sum(v["all_entrant_first_wins"] for v in values) / (n * 64 * 15),
            champion_first_rate=sum(v["champion_first_wins"] for v in values) / (n * 15),
            champion_later_rate=sum(sum(v["champion_round_wins"][1:]) for v in values) / (n * 218),
            champion_caps_by_round=[
                sum(v["champion_round_caps"][j] for v in values) for j in range(4)
            ],
            champion_mean_first_rank=sum(v["champion_first_rank"] for v in values) / n,
        )
    first = [
        r["evolution"]["champion_first_wins"] - r["control"]["champion_first_wins"] for r in rows
    ]
    final = [r["evolution"]["champion_total"] - r["control"]["champion_total"] for r in rows]
    result["paired_champions"] = dict(
        strict_reversal=sum(a * b < 0 for a, b in zip(first, final, strict=True)),
        first_ties=sum(a == 0 for a in first),
        final_ties=sum(a == 0 for a in final),
        same_strict_direction=sum(a * b > 0 for a, b in zip(first, final, strict=True)),
    )
    return result


def audit(run, steps=3000):
    verify(steps == 3000, "This report requires three complete seeds")
    root = run / "checkpoints"
    verify(json.loads((root / "latest.json").read_bytes())["step"] >= steps, "Incomplete run")
    verify(
        json.loads((run / "manifest.json").read_bytes())["config"]["prefix"] == "P11", "Wrong study"
    )
    rows = []
    for step in range(1, steps + 1):
        payload = read_step(root, step)
        audit_step(payload, step)
        rows.append(
            {
                arm: stages(payload["races"][i], payload["batches"][4 * i : 4 * i + 4])
                for i, arm in enumerate(ARMS)
            }
        )
    return dict(
        steps=steps,
        battles=steps * 7888,
        rounds=list(SIZES),
        entrants_by_round=[64, 32, 16, 8],
        potential_round_slots=64 * 233,
        actual_round_slots=3944,
        note="Every statistic uses selection data. Later rounds also selected the final winner and cannot estimate generalization.",
        aggregate=aggregate(rows),
        seeds=[dict(seed=s + 1, **aggregate(rows[1000 * s : 1000 * (s + 1)])) for s in range(3)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = audit(args.run)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result["aggregate"]))
