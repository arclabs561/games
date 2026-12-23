"""Interactive, replayable evolution of tactical rules from training traces."""

import argparse
import hashlib
import itertools
import json
import random
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p46 import trio
from pokemon.p49 import lineup
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.scale_audit import verify
from pokemon.teams_showdown import seed
from pokemon.universal_net import REWARD

GENES = [
    "immune",
    "finish",
    "preserve",
    "switch",
    "repeat",
    "heal",
    "setup",
    "status",
    "accuracy",
    "waste",
]
SOURCE = [
    "p61.py",
    "p61_worker.js",
    "p46.js",
    "universal_worker.js",
    "universal_obs.js",
    "generation_policy.js",
    "generation_policy_v2.js",
    "results/p58-player.json",
]
BUDGET = 24576
ARMS = ["random", "guided"]


def draws(proc, i, phase, n):
    bank = ask(proc, dict(pool=True, gen=3, seed=61000 + i, phase=phase))
    rng = random.Random(f"P61-draw-{i}-{phase}")
    unique = {}
    while len(unique) < n:
        t = lineup(bank, trio(rng, bank))
        unique.setdefault(tuple(m["species"] for m in t), t)
    return list(unique.values())


def jobs(proc, i, stage):
    n = 256 if stage == 4 else 128
    a, b = (draws(proc, i, stage * 2 + j, n) for j in [1, 2])
    return [
        dict(gen=3, team=t, rival=u, seed=seed(f"P61-game-{i}-{stage}-{j}"), reverse=r)
        for j, (t, u) in enumerate(zip(a, b, strict=True))
        for r in (False, True)
    ]


def score(s):
    verify(isinstance(s, str) and len(s) in (256, 512) and set(s) <= REWARD.keys(), "Score")
    return sum(REWARD[c] for c in s) / len(s)


def best(pop):
    return sorted(range(len(pop)), key=lambda j: -score(pop[j]["s"]))[:2]


def offspring(i, stage, previous, patch):
    if not stage:
        rng = random.Random(f"P61-founders-{i}")
        pop = [dict(genes=[0] * 10)]
        for _ in range(5):
            genes = [0] * 10
            for j in rng.sample(range(10), 3):
                genes[j] = rng.randint(1, 4)
            pop.append(dict(genes=genes))
        return pop
    parents = best(previous)
    pop = [dict(genes=previous[p]["genes"], parents=[p]) for p in parents]
    rng = random.Random(f"P61-cross-{stage}-{i}")
    mutation = random.Random(f"P61-mutate-{stage}-{i}")
    for k in range(4):
        mask = rng.choices([0, 1], k=10)
        genes = [pop[p]["genes"][j] for j, p in enumerate(mask)]
        if patch is None:
            edits = {GENES[j]: mutation.randrange(5) for j in mutation.sample(range(10), 2)}
        else:
            edits = patch[k]
        verify(
            len(edits) == 2
            and set(edits) <= set(GENES)
            and all(type(x) is int and 0 <= x <= 4 for x in edits.values()),
            "Invalid assignment",
        )
        same = 0
        for key, v in edits.items():
            j = GENES.index(key)
            same += genes[j] == v
            genes[j] = v
        pop.append(dict(genes=genes, parents=parents, mask=mask, edits=edits, same=same))
    return pop


def measure(proc, bank, genes, opp="V"):
    rows = ask(proc, dict(games=bank, policy=genes, opponent=opp))
    verify(len(rows) == len(bank), "Missing games")
    s = "".join(r["outcome"] for r in rows)
    score(s)
    stats = {k: Counter() for k in set(s)}
    for r in rows:
        stats[r["outcome"]].update(r["stats"])
    return dict(s=s, stats=stats)


def feedback(rows):
    stats = Counter()
    lost = Counter()
    scores = []
    leaders = []
    for r in rows:
        pop = r["guided"]
        top = best(pop)
        leaders.append([dict(genes=pop[k]["genes"], score=score(pop[k]["s"])) for k in top])
        for k in top:
            for result, c in pop[k]["stats"].items():
                stats.update(c)
                if result == "L":
                    lost.update(c)
        scores.append(score(pop[top[0]]["s"]))
    return dict(leaders=leaders, mean=float(np.mean(scores)), counts=stats, losses=lost)


def summarize(rows):
    verify([x["i"] for x in rows] == list(range(8)), "Run order")
    keys = [k + o for o in "GV" for k in [*ARMS, "base"]] + ["networkG"]
    verify(
        all(
            set(r["test"]) == set(keys) and all(len(t) == 512 for t in r["test"].values())
            for r in rows
        ),
        "Test cells",
    )
    data = {k: np.array([score(r["test"][k]) for r in rows]) for k in keys}
    effects = np.array([data["guided" + o] - data["random" + o] for o in "GV"])
    change = effects.mean(axis=0)
    draws = np.random.default_rng(61).integers(8, size=(10000, 8))
    interval = np.quantile(change[draws].mean(axis=1), [0.025, 0.975]).tolist()
    signs = np.array(list(itertools.product([-1, 1], repeat=8)))
    p = float(np.mean(abs(signs @ change) >= abs(change.sum())))
    return dict(
        scores={k: float(v.mean()) for k, v in data.items()},
        per_seed=change.tolist(),
        mean=float(change.mean()),
        middle=float(np.sort(change)[2:6].mean()),
        by_opponent=effects.mean(axis=1).tolist(),
        interval=interval,
        p=p,
        advance=bool(change.mean() >= 0.02 and interval[0] > 0 and p < 0.05),
    )


def feedback_digest(report):
    canonical = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def run(deps, out, stage):
    start = time.monotonic()
    out.mkdir(exist_ok=True)
    receipt = out / f"stage-{stage}.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    _, sim, compiled = verified_inputs(deps)
    hashes = {k: digest(HERE / k) for k in SOURCE}
    history = [read(out / f"stage-{x}.json") for x in range(stage)]
    edits = read(HERE / "p61_proposals.json")
    for j, h in enumerate(history):
        verify(
            h["stage"] == j
            and h["files"] == hashes
            and h["compiled"] == compiled
            and h["proposal"] == (edits[j - 1] if j else None),
            "History drift",
        )
    proposal = edits[stage - 1] if 0 < stage < 4 else None
    if proposal:
        verify(
            proposal["canonical_input"] == feedback_digest(read(out / f"feedback-{stage - 1}.json"))
            and len(proposal["children"]) == 4,
            "Wrong parent report",
        )
    verify(
        not stage or read(out / f"feedback-{stage - 1}.json") == feedback(history[-1]["rows"]),
        "Feedback drift",
    )
    manifest = dict(
        stage=stage, files=hashes, compiled=compiled, revision=revision(HERE), proposal=proposal
    )
    with ExitStack() as stack:

        def start_node(name):
            return stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / name), str(sim)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )

        gen = start_node("universal_worker.js")
        procs = [start_node("p61_worker.js") for _ in range(4)]
        neural = [start_node("universal_worker.js") for _ in range(4)] if stage == 4 else []
        pool = stack.enter_context(ThreadPoolExecutor(4))
        guard = Guard([gen, *procs, *neural], out, max(1, 360 - (time.monotonic() - start)))
        stack.callback(guard.close)
        banks = [jobs(gen, i, stage) for i in range(8)]
        target = out / f"bank-{stage}.json"
        atomic(target, banks)
        model = read(HERE / "results/p58-player.json")

        def batch(k):
            for i in [k, k + 4]:
                guard.check()
                bank = banks[i]
                row = dict(i=i)
                previous = history[-1]["rows"][i] if stage else {}
                if stage == 4:
                    winners = {a: previous[a][best(previous[a])[0]]["genes"] for a in ARMS}
                    row["winners"] = winners
                    test = {
                        a + o: measure(procs[k], bank, genes, o)["s"]
                        for o in "GV"
                        for a, genes in {**winners, "base": [0] * 10}.items()
                    }
                    network = ask(
                        neural[k], dict(games=[dict(q, mode="greedy") for q in bank], model=model)
                    )
                    test["networkG"] = "".join(r["outcome"] for r in network)
                    row["test"] = test
                else:
                    cache = {}
                    for arm in ARMS:
                        pop = offspring(
                            i,
                            stage,
                            previous.get(arm),
                            proposal["children"] if proposal and arm == "guided" else None,
                        )
                        for player in pop:
                            guard.check()
                            result = measure(procs[k], bank, player["genes"])
                            key = tuple(player["genes"])
                            verify(cache.setdefault(key, result) == result, "Duplicate diverged")
                            player.update(result)
                        row[arm] = pop
                atomic(out / f"{stage}-{i}.json", row)

        list(pool.map(batch, range(4)))
        guard.check()
    rows = [read(out / f"{stage}-{i}.json") for i in range(8)]
    verify(all(digest(HERE / k) == v for k, v in hashes.items()), "Source drift")
    if stage < 4:
        atomic(out / f"feedback-{stage}.json", feedback(rows))
    else:
        manifest["summary"] = summarize(rows)
    stage_data = dict(**manifest, bank=digest(target), rows=rows, seconds=time.monotonic() - start)
    atomic(receipt, stage_data)
    if stage == 4:
        atomic(out / "p61.json", dict(history=history, **stage_data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=range(5), required=True)
    args = parser.parse_args()
    run(args.deps, args.out, args.stage)
