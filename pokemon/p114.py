"""P114: compare relaxed categorical proposals with uniform legal-edit draws."""

import argparse
import random
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import numpy as np

from pokemon import p101, p114_model
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, Box, atomic, revision
from pokemon.p41 import Guard
from pokemon.p55 import digest
from pokemon.p69_builds import ITEMS
from pokemon.p71_builds import friendship
from pokemon.p74_builds import OpenRefinement
from pokemon.p76_pool import prepare
from pokemon.p98 import draw, restrict_routes
from pokemon.p101_play import Judge
from pokemon.team_genome import identity

ARMS = ("uniform", "relaxed")


def options(sampler, base, seed):
    rng = random.Random(seed)
    result, seen = [], {identity(base)}
    for kind in ("move", "item", "species"):
        count = 0
        for attempt in range(2000):
            team = deepcopy(base)
            slot = rng.randrange(3)
            mon = team[slot]
            if kind == "move":
                choices = sorted(set(sampler.pool.moves[mon["species"]]) - set(mon["moves"]))
                if not choices:
                    continue
                move = rng.choice(choices)
                if len(mon["moves"]) < 4:
                    mon["moves"].append(move)
                else:
                    mon["moves"][rng.randrange(4)] = move
            elif kind == "item":
                choices = [
                    v
                    for v in ITEMS
                    if v != mon["item"] and (not v or v not in [m["item"] for m in team])
                ]
                mon["item"] = rng.choice(choices)
            else:
                choices = sorted(set(sampler.presets) - {m["species"] for m in team})
                replacement, _ = sampler.member(rng, rng.choice(choices))
                replacement["item"] = mon["item"]
                team[slot] = replacement
            team[slot]["happiness"] = friendship(team[slot]["moves"])
            key = identity(team)
            if key in seen or not sampler.accepted(team):
                continue
            seen.add(key)
            result.append(dict(team=team, kind=kind, slot=slot, attempt=attempt + 1))
            count += 1
            if count == 8:
                break
        if count != 8:
            raise ValueError(f"Could not fill {kind} legal pool: {count}/8")
    return result


def run(deps, archive, out):
    start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise ValueError("Use a fresh run directory")
    (out / "matches").mkdir()
    root, sim, engine = verified_inputs(deps)
    files = {
        f: digest(HERE / f) for f in (*p101.SCRIPTS, "p114.py", "p114_model.py", "team_genome.py")
    }
    manifest = dict(
        revision=revision(HERE),
        files=files,
        engine=engine,
        plan_sha256=digest(HERE.parent / "experiments/plans/P114.md"),
        workers=3,
        dollars=0,
        started=start,
        stop="Create STOP in this run directory.",
    )
    atomic(out / "manifest.json", manifest)
    try:
        vocabulary, weights, center, training = p114_model.fit(archive, HERE / "results/p101.json")
        tower = Streak(root)
        prior = [m for spot in schedule(tower, "P114-prior", 70, True) for m in spot["rival"]]
        with ExitStack() as stack:
            validator = stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / "p18_validate.js"), str(sim), str(root)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            judges = [Judge(deps, prior) for _ in range(3)]
            for judge in judges:
                stack.callback(judge.close)
            executor = stack.enter_context(ThreadPoolExecutor(3))
            guard = Guard(
                [validator, *[j.process for j in judges]], out, 1200 - (time.time() - start)
            )
            stack.callback(guard.close)
            matches = p101.Matches(
                out / "matches", guard, judges, executor, p101.fingerprint([files, engine])
            )
            sampler = OpenRefinement(root, validator, Box(root).names)
            sampler.presets = prepare(sampler, root)
            restrict_routes(sampler.pool)
            pools: list[dict] = []
            for group in range(12):
                guard.check()
                base = draw(sampler, random.Random(f"P114-founder-{group}"), set())["team"]
                pool = options(sampler, base, f"P114-options-{group}")
                utilities = (
                    p114_model.matrix([v["team"] for v in pool], vocabulary) @ weights + center
                )
                pools.append(
                    dict(
                        group=group,
                        base=base,
                        options=pool,
                        utilities=utilities.tolist(),
                        direct_ranking=np.argsort(-utilities).tolist(),
                    )
                )
            atomic(out / "options.json", pools)
            rows = []
            for pool in pools:
                group = pool["group"]
                for seed in range(5):
                    tag = f"P114-{group}-{seed}"
                    panels = [
                        schedule(tower, tag + suffix, 70, True)
                        for suffix in ("-practice", "-heldout-0", "-heldout-1")
                    ]
                    atomic(out / f"schedules-{group}-{seed}.json", panels)
                    row: dict = dict(group=group, seed=seed, arms={})
                    for arm in ARMS:
                        picks, probabilities = p114_model.propose(
                            pool["utilities"], 11400 + 100 * group + seed, arm
                        )
                        teams = [pool["options"][i]["team"] for i in picks]
                        values = [
                            p101.streak(v)
                            for v in matches.batch([(t, panels[0], "p70") for t in teams])
                        ]
                        top = max(values)
                        winner = random.Random(tag + "-tie").choice(
                            [i for i, v in enumerate(values) if v == top]
                        )
                        test = [
                            p101.streak(v)
                            for v in matches.batch([(teams[winner], p, "p70") for p in panels[1:]])
                        ]
                        row["arms"][arm] = dict(
                            picks=picks,
                            probabilities=probabilities,
                            practice=values,
                            winner=picks[winner],
                            kind=pool["options"][picks[winner]]["kind"],
                            test=test,
                        )
                    rows.append(row)
                    atomic(
                        out / "status.json",
                        dict(
                            completed=len(rows),
                            requested=matches.requested,
                            unique=len(matches.jobs),
                            seconds=time.time() - start,
                        ),
                    )
                    atomic(out / "rows.json", rows)
            raw = dict(
                **manifest,
                training=training,
                rows=rows,
                requested=matches.requested,
                unique=len(matches.jobs),
                wall=time.time() - start,
                pool_count=12,
                candidate_count=288,
                model_weights=weights.tolist(),
                vocabulary=vocabulary,
                center=center,
            )
            atomic(out / "raw.json", raw)
            result = report(raw)
            atomic(HERE / "results/p114.json", result)
            (HERE / "results/p114.md").write_text(markdown(result))
            return result
    except (ValueError, RuntimeError, OSError, InterruptedError) as error:
        atomic(out / "failure.json", dict(error=str(error), seconds=time.time() - start))
        raise


def report(raw):
    rows = raw["rows"]
    if len(rows) != 60 or {(r["group"], r["seed"]) for r in rows} != {
        (g, s) for g in range(12) for s in range(5)
    }:
        raise ValueError("Incomplete paired groups")
    deltas = [[0.0] * 5 for _ in range(12)]
    for row in rows:
        deltas[row["group"]][row["seed"]] = float(
            np.mean(row["arms"]["relaxed"]["test"]) - np.mean(row["arms"]["uniform"]["test"])
        )
    arms = {
        a: dict(
            mean=float(np.mean([r["arms"][a]["test"] for r in rows])),
            selected_categories=dict(Counter(r["arms"][a]["kind"] for r in rows)),
        )
        for a in ARMS
    }
    return dict(
        plan="P114",
        status="exploratory fresh-panel pilot",
        arms=arms,
        primary=p114_model.interval(deltas),
        training=raw["training"],
        groups=12,
        optimization_seeds=5,
        test_streaks_per_selected=2,
        requested=raw["requested"],
        unique=raw["unique"],
        candidates=288,
        eligibility="24 unique legal single edits per group: 8 moves, 8 items, 8 species; joint teaching resources and p18 simulator validation.",
        wall=raw["wall"],
        dollars=0,
        workers=3,
        revision=raw["revision"],
        files=raw["files"],
        engine=raw["engine"],
        plan_sha256=raw["plan_sha256"],
        rows=rows,
    )


def markdown(r):
    p = r["primary"]
    return f"""# Can differentiable categorical proposals find better edits?

Relaxed minus uniform held-out wins: {p["mean"]:+.2f}, 95% paired group
bootstrap interval [{p["interval"][0]:+.2f}, {p["interval"][1]:+.2f}]. This is an
exploratory fresh-panel pilot, not an established improvement or equivalence.

| Arm | Held-out mean wins | Selected move / item / species edits |
|---|---:|---|
| Uniform | {r["arms"]["uniform"]["mean"]:.2f} | {r["arms"]["uniform"]["selected_categories"]} |
| Gumbel-Softmax | {r["arms"]["relaxed"]["mean"]:.2f} | {r["arms"]["relaxed"]["selected_categories"]} |

Twelve independent groups, five paired optimization seeds each, four candidates
per arm and two held-out streaks per selected team. Both arms use the same legal
pool and fresh paired schedules. {r["requested"]} requested streaks,
{r["unique"]} unique; {r["wall"]:.1f} seconds, three CPU workers, $0.
Observed MDE: {p["mde"]:.2f} wins; paired group SD {p["sd"]:.2f}.

The ridge utility model used {r["training"]["examples"]} historical P101 practice
records ({r["training"]["features"]} categorical features), never its final tests.
These historical records are reused training data. New practice picks the winner;
new held-out opponents and luck provide the reported outcomes. Both arms share
the fixed model, but only the relaxed sampler uses its predictions to propose.

The gradient is through a soft categorical utility approximation, never through
Showdown. The discrete choice is among legal single move, item or species edits;
this does not establish independent multi-locus differentiable team optimization.
Species changes redraw the whole member while retaining its item. Every option
passes the shared teaching-resource pool and simulator validator. The surrogate
is linear and omits interactions, stats and move order. Differentiation does not
supply new information beyond its learned utility estimates; this pilot does not
compare against direct greedy ranking of those estimates.

[Jang, Gu and Poole](https://arxiv.org/abs/1611.01144) and
[Maddison, Mnih and Teh](https://arxiv.org/abs/1611.00712) describe the categorical
relaxation. [Plan](../../experiments/plans/P114.md), [counts and paired rows](p114.json).
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.deps, args.archive, args.out)
