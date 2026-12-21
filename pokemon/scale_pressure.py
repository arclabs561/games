"""Challenge the interpretation of the Gallery 01 metrics on four completed seeds."""

import argparse
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import median

from pokemon.scale_audit import ARMS, read_step, verify


def cut(scores, k):
    threshold = sorted(scores, reverse=True)[k - 1]
    tied = scores.count(threshold)
    slots = k - sum(v > threshold for v in scores)
    return (tied, slots) if slots < tied else (0, 0)


def trio(team):
    return tuple(sorted(g[0] for g in team[:3]))


def describe(race, first):
    verify(first["teams"] == race["entrants"] and len(first["results"]) == 64, "entrant mismatch")
    retained = [trio(row[0]) for row in race["traits"]]
    kept = {str(row[0]) for row in race["traits"]}
    verify(
        len(kept) == 32 and all((str(t) in kept) == flag for t, _, _, flag in race["births"]),
        "birth survival",
    )
    verify(len(race["births"]) == 32, "child count")
    immigrants = [row for row in race["births"] if row[1]["op"] == "immigrant"]
    fresh = {str(row[0]) for row in immigrants}
    other = {trio(team) for team in race["entrants"] if str(team) not in fresh}
    profiles = [tuple(b[0] for b in row) for row in first["results"]]
    verify(len(retained) == 32 and all(len(v) == 15 for v in profiles), "incomplete race")
    group, slots = cut(list(map(sum, profiles)), 32)
    return dict(
        entered=len(set(map(trio, race["entrants"]))),
        kept=len(set(retained)),
        nonimmigrant_trios=len(other),
        dominant=Counter(retained).most_common(1)[0][1],
        immigrants=len(immigrants),
        immigrants_kept=sum(row[3] for row in immigrants),
        profiles=len(set(profiles)),
        perfect=sum(sum(v) == 15 for v in profiles),
        tied=group,
        tie_slots=slots,
        won=race["wins"],
    )


def aggregate(rows):
    return dict(
        generations=len(rows),
        medians={k: median(row[k] for row in rows) for k in rows[0]},
        one_trio=sum(r["kept"] == 1 for r in rows),
        immigrants=sum(r["immigrants"] for r in rows),
        immigrants_kept=sum(r["immigrants_kept"] for r in rows),
        perfect_overflow=sum(r["perfect"] > 32 for r in rows),
        all_by_shuffle=sum(r["tie_slots"] == 32 for r in rows),
        tied_slots=sum(r["tie_slots"] for r in rows),
    )


def audit(run):
    manifest = json.loads((run / "manifest.json").read_bytes())
    cfg = manifest["config"]
    verify(
        cfg["prefix"] == "P11"
        and json.loads((run / "checkpoints/latest.json").read_bytes())["step"] >= 4000,
        "requires first four seeds",
    )
    bank = Counter(trio(t) for t in cfg["pool"]["test"])
    rows = defaultdict(list)
    for step in range(1, 4001):
        data = read_step(run / "checkpoints", step)
        for i, arm in enumerate(ARMS):
            race = data["races"][i]
            verify(
                race["arm"] == arm and (race["seed"] - 1) * 1000 + race["generation"] == step,
                "order",
            )
            rows[arm].append(describe(race, data["batches"][4 * i]))
    report: dict = dict(
        producer=manifest["revision"],
        window=[1, 4000],
        test_trios=len(bank),
        inverse_concentration=sum(bank.values()) ** 2 / sum(v * v for v in bank.values()),
        seed_reports=[],
    )
    for seed in range(4):
        start = seed * 1000
        sub = {a: v[start : start + 1000] for a, v in rows.items()}
        gaps = [x["won"] - y["won"] for x, y in zip(*sub.values(), strict=True)]
        report["seed_reports"].append(
            dict(
                seed=seed + 1,
                enhanced_ahead=sum(d > 0 for d in gaps),
                tied=gaps.count(0),
                final_gap=gaps[-1],
                median_gap=median(gaps),
                arms={a: aggregate(v) for a, v in sub.items()},
            )
        )
    report["overall"] = {a: aggregate(v) for a, v in rows.items()}
    swaps = json.loads((run.parent / "plot-review/alternates.json").read_bytes())
    verify(swaps["steps"] == 3000 and swaps["producer"] == manifest["revision"], "swap scope")
    lead = [r for r in swaps["rows"] if r["slot"] == "lead"]
    report["lead_contrasts_seeds_1_to_3"] = dict(
        pairs=len({(r["a"], r["b"]) for r in lead}),
        possible=comb(209, 2),
        arm_pairs=len(lead),
        one_panel=sum(r["panels"] == 1 for r in lead),
        all_seeds=sum(all(r["seeds"]) for r in lead),
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
