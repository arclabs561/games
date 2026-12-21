"""Measure observed same-build policy comparisons in completed P11 selection seeds."""

import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from pokemon.overnight import Box
from pokemon.scale_audit import ARMS, read_step, verify
from pokemon.stat_goals import STATS


def summarize(race, batch, member):
    verify(batch["teams"] == race["entrants"] and len(batch["results"]) == 64, "entrants")
    policies = defaultdict(dict)
    for t, row in zip(batch["teams"], batch["results"], strict=True):
        key = tuple(member(tuple(g)) for g in t[:3])
        verify(t[3] not in policies[key] and len(row) == 15, "duplicate or incomplete")
        policies[key][t[3]] = row
    champion = race["champion"]
    pool = policies[tuple(member(tuple(g)) for g in champion[:3])]
    verify(champion[3] in pool, "champion")
    counts = Counter(
        races=1,
        entries=64,
        distinct_rosters=len(policies),
        multi_entries=sum(len(v) for v in policies.values() if len(v) > 1),
        winner_other=int(len(pool) > 1),
        winner_all=int(len(pool) == 5),
        winner_damage=int(champion[3] == "damage"),
        winner_other_with_damage=int(champion[3] != "damage" and "damage" in pool),
    )
    pairs = defaultdict(Counter)
    for key, group in policies.items():
        for a, b in combinations(sorted(group), 2):
            c = pairs[a + " vs " + b]
            c["contrasts"] += 1
            c["identical_outcomes"] += int(
                all(x[:2] == y[:2] for x, y in zip(group[a], group[b], strict=True))
            )
            c["identical_actions"] += int(
                all(x[3] == y[3] for x, y in zip(group[a], group[b], strict=True))
            )
            for j, (x, y) in enumerate(zip(group[a], group[b], strict=True)):
                c["games"] += 1
                c["all_first_wins"] += x[0]
                c["all_second_wins"] += y[0]
                c["first_caps"] += x[1]
                c["second_caps"] += y[1]

                def opening(trace, side):
                    token = trace.split(",", 1)[0]
                    return token[:2] if side == 0 else token[-2:]

                diff = opening(x[3], (j // 2) % 2) != opening(y[3], (j // 2) % 2)
                c["opening_disagreement"] += int(diff)
                if key[0][0] in ("Wobbuffet", "Wynaut"):
                    c["counter_leads"] += 1
                    c["counter_opening_disagreement"] += int(diff)
                if x[1] or y[1]:
                    c["either_capped"] += 1
                else:
                    c[("neither", "second_only", "first_only", "both")[2 * x[0] + y[0]]] += 1
    return counts, pairs


def audit(run, root):
    box = Box(root, True)

    @lru_cache(maxsize=40000)
    def member(gene):
        mon, _ = box.materialize(gene)
        return gene[0], mon["item"], tuple(mon["moves"]), tuple(mon["evs"][s] for s in STATS)

    manifest = json.loads((run / "manifest.json").read_bytes())
    verify(manifest["config"]["prefix"] == "P11", "wrong study")
    by_seed = []
    totals = {a: Counter() for a in ARMS}
    paired = {a: defaultdict(Counter) for a in ARMS}
    for s in range(1, 6):
        summary = {a: Counter() for a in ARMS}
        for g in range(1, 1001):
            p = read_step(run / "checkpoints", (s - 1) * 1000 + g)
            for i, arm in enumerate(ARMS):
                r = p["races"][i]
                batch = p["batches"][4 * i]
                verify(
                    (r["seed"], r["generation"], r["arm"]) == (s, g, arm)
                    and batch["label"] == f"P11-{s}-{g}-0"
                    and batch["block"] == -1,
                    "race",
                )
                counts, pairs = summarize(r, batch, member)
                summary[arm].update(counts)
                totals[arm].update(counts)
                for key, v in pairs.items():
                    paired[arm][key].update(v)
        by_seed.append(dict(seed=s, arms=summary))
    return dict(
        producer=manifest["revision"],
        steps=5000,
        totals=totals,
        seeds=by_seed,
        first_round_contrasts=paired,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "run", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    result = audit(args.run, args.root)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(result["totals"])
