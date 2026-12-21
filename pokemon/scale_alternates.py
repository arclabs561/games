"""Describe natural substitutions within the same first-round P11 panel."""

import argparse
import json
import random
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from pokemon.overnight import Box
from pokemon.scale_audit import ARMS, read_step, verify
from pokemon.stat_goals import STATS


def compare(batch, build):
    """Hold the other two compiled sets, order, slot, player and battle draws fixed."""
    by_context = defaultdict(list)
    for team, row in zip(batch["teams"], batch["results"], strict=True):
        members = tuple(build(tuple(g)) for g in team[:3])
        verify(len(row) == 15 and len({m[0] for m in members}) == 3, "Invalid entry")
        win = cap = switched = 0
        for j, (won, capped, winner, trace, _) in enumerate(row):
            side = (j // 2) % 2
            verify(
                won == int(winner == ("p2" if side else "p1")) and not (capped and winner), "side"
            )
            win |= won << j
            cap |= int(capped) << j
            if "s" in trace:
                # A switch command does not prove the changed member entered.
                if any((a[0] if side == 0 else a[-2]) == "s" for a in trace.split(",")):
                    switched |= 1 << j
        for i, member in enumerate(members):
            by_context[i, team[3], members[:i] + members[i + 1 :]].append(
                (member, win, cap, switched)
            )
    for context, options in by_context.items():
        for a, b in combinations(sorted(options), 2):
            if a[0][0] == b[0][0]:
                continue
            resolved = 32767 ^ (a[2] | b[2])
            no_switch = 0 if context[0] == 0 else resolved & ~(a[3] | b[3])
            yield (
                (a[0][0], b[0][0]),
                context,
                (
                    (a[1] & b[1] & resolved).bit_count(),
                    (a[1] & ~b[1] & resolved).bit_count(),
                    (b[1] & ~a[1] & resolved).bit_count(),
                    (resolved & ~(a[1] | b[1])).bit_count(),
                    (a[2] | b[2]).bit_count(),
                    no_switch.bit_count(),
                ),
            )


def audit(run, root):
    box = Box(root, True)

    @lru_cache(maxsize=30000)
    def build(gene):
        mon = box.materialize(gene)[0]
        return mon["species"], mon["item"], tuple(mon["moves"]), tuple(mon["evs"][s] for s in STATS)

    meta = json.loads((run / "manifest.json").read_bytes())
    verify(meta["config"]["prefix"] == "P11", "Wrong run")
    groups = {}
    for step in range(1, 3001):
        seed, g = divmod(step - 1, 1000)
        payload = read_step(run / "checkpoints", step)
        label = f"P11-{seed + 1}-{g + 1}"
        panel = random.Random(label).sample(range(64), 64)[:15]
        for i, arm in enumerate(ARMS):
            batch = payload["batches"][4 * i]
            verify(
                batch["label"] == label + "-0"
                and batch["opponents"] == panel
                and batch["block"] == -1
                and len(batch["teams"]) == 64,
                "Panel",
            )
            for pair, context, counts in compare(batch, build):
                key = (arm, *pair, "lead" if context[0] == 0 else "bench")
                if key not in groups:
                    groups[key] = ([0] * 6, set(), [0] * 3, set())
                totals, contexts, seeds, steps = groups[key]
                for k, v in enumerate(counts):
                    totals[k] += v
                contexts.add(context)
                seeds[seed] += 1
                steps.add(step)
    rows = []
    for (arm, a, b, slot), (counts, contexts, seeds, steps) in sorted(groups.items()):
        rows.append(
            dict(
                arm=arm.capitalize(),
                a=a,
                b=b,
                slot=slot,
                counts=counts,
                contexts=len(contexts),
                seeds=seeds,
                panels=len(steps),
            )
        )
    return dict(
        steps=3000,
        producer=meta["revision"],
        fields=["both", "a_only", "b_only", "neither", "capped", "bench_no_switch"],
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "root", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    result = audit(args.run, args.root)
    with args.out.open("x") as f:
        json.dump(result, f, separators=(",", ":"))
    print(len(result["rows"]))
