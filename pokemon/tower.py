"""P5. Select an ordered Tower trio and a player, then cross both on fresh games."""

import argparse
import hashlib
import json
import random
import signal
import subprocess
import time
from collections import Counter
from itertools import combinations, groupby
from pathlib import Path

import numpy as np

from pokemon.dome import POOL, SHOWDOWN_COMMIT, box, panels, revision, seed

HERE = Path(__file__).parent
POLICIES = ("power", "damage", "tactical")
LEVELS = (50, 60)


def tower_box(level):
    sets = box()
    for s in sets.values():
        s["level"] = level
    for name, move in zip(
        ("Gyarados", "Torkoal", "Walrein", "Flygon"),
        ("RainDance", "SunnyDay", "Hail", "Sandstorm"),
        strict=True,
    ):
        sets[name]["moves"][-1] = move
    return sets


def opponents():
    rng = random.Random("tower-P5")
    used = {frozenset(t) for group in panels() for t in group}
    available = [t for t in combinations(POOL, 3) if frozenset(t) not in used]
    teams = [rng.sample(t, 3) for t in rng.sample(available, 70)]
    return {"selection": teams[:14], "test": teams[14:]}


def optimize(s, evaluate):
    rng = random.Random(s)
    candidates = []
    seen = set()
    history = []
    for generation in range(4):
        parents = sorted(candidates, key=lambda r: -r["wins"])[:2]
        for child in range(4):
            parent = parents[child // 2] if parents else None
            while True:
                if parent:
                    team = parent["team"].copy()
                    op = rng.choice(("single", "pair", "swap"))
                    if op == "swap":
                        a, b = rng.sample(range(3), 2)
                        team[a], team[b] = team[b], team[a]
                    else:
                        absent = [n for n in POOL if n not in team]
                        k = 1 if op == "single" else 2
                        for i, name in zip(
                            rng.sample(range(3), k), rng.sample(absent, k), strict=True
                        ):
                            team[i] = name
                else:
                    op = "draw"
                    team = rng.sample(list(POOL), 3)
                if tuple(team) not in seen:
                    break
            seen.add(tuple(team))
            scores = {p: sum(evaluate(team, p, "selection")) for p in POLICIES}
            player = max(POLICIES, key=lambda p: scores[p])
            candidates.append(
                dict(
                    team=team,
                    player=player,
                    wins=scores[player],
                    scores=scores,
                    op=op,
                    parent=parent["team"] if parent else None,
                    generation=generation,
                )
            )
        history.append(max(candidates, key=lambda c: c["wins"]))
    baseline = max(candidates[:4], key=lambda r: r["scores"]["power"])
    return dict(
        seed=s,
        baseline=baseline["team"],
        winner=history[-1],
        history=history,
        candidates=candidates,
    )


def streaks(values):
    blocks = [sum(values[i : i + 7]) for i in range(0, len(values), 7)]
    return dict(
        wins=sum(values),
        blocks=blocks,
        clears=blocks.count(7),
        longest=max((len(list(g)) for win, g in groupby(values) if win), default=0),
    )


def cross(row, evaluate):
    winner = row["winner"]
    test = {}
    for label, team in (("founder", row["baseline"]), ("selected", winner["team"])):
        for role, player in (("base", "power"), ("chosen", winner["player"])):
            test[label + "_" + role] = streaks(evaluate(team, player, "test"))
    return test


def interval(rows):
    delta = np.array(
        [[r["test"][k]["blocks"] for k in ("selected_chosen", "founder_base")] for r in rows]
    )
    delta = delta[:, 0] - delta[:, 1]
    rng = np.random.default_rng(0)
    seeds = rng.integers(0, len(rows), (10000, len(rows), 1))
    blocks = rng.integers(0, 8, (10000, 1, 8))
    samples = delta[seeds, blocks].mean(axis=(1, 2)) / 7
    return np.percentile(samples, [2.5, 97.5]).tolist()


def run(sim, out, resume=None):
    if revision(sim) != SHOWDOWN_COMMIT:
        raise ValueError("Wrong simulator")
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    panel = opponents()
    levels: dict[int, dict] = {}
    result = dict(revision=revision(HERE), sim=SHOWDOWN_COMMIT, panels=panel, levels=levels)
    cache = {}
    weather = Counter()
    games = 0
    prefix = []
    if resume:
        raw = resume.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != "de81860a2d29d49f283290e62e54fbe8dedd21e8a0406864d0732c2f53a4a85c":
            raise ValueError("Not the P5 amendment trace")
        result["prefix_sha256"] = digest
        prefix = [json.loads(line) for line in raw.splitlines()]
    with (
        (out / "trace.jsonl").open("x") as trace,
        subprocess.Popen(
            ["node", str(HERE / "dome.js"), str(sim.resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc,
    ):

        def query(msg):
            assert proc.stdin and proc.stdout
            print(json.dumps(msg), file=proc.stdin, flush=True)
            return json.loads(proc.stdout.readline())

        def evaluate(team, player, split):
            nonlocal games
            key = (level, tuple(team), player, split)
            if key not in cache:
                jobs = [
                    dict(
                        team=team,
                        foe=t,
                        seed=seed(f"tower-P5-{level}-{split}-{i}"),
                        flip=i % 2,
                        policy=player,
                    )
                    for i, t in enumerate(panel[split])
                ]
                if games + len(jobs) > 8960:
                    raise ValueError("Exceeded battle budget")
                if games < len(prefix):
                    batch = prefix[games : games + len(jobs)]
                    if any(
                        r["level"] != level or r["split"] != split or r["job"] != j
                        for r, j in zip(batch, jobs, strict=True)
                    ):
                        raise ValueError("Attempted to change the selection prefix")
                    data = [r["battle"] for r in batch]
                else:
                    data = query(jobs)
                for job, b in zip(jobs, data, strict=True):
                    games += 1
                    weather.update(b["weather"])
                    print(
                        json.dumps(
                            dict(level=level, split=split, job=job, battle=b), separators=(",", ":")
                        ),
                        file=trace,
                    )
                cache[key] = [b["win"] for b in data]
            return cache[key]

        for level in LEVELS:
            sets = tower_box(level)
            details = query({"sets": sets})
            levels[level] = dict(
                sets=sets, details=details, searches=[optimize(s, evaluate) for s in range(1, 6)]
            )
            print("Selection complete", level, games, flush=True)
        for level in LEVELS:
            query({"sets": tower_box(level)})
            config = levels[level]
            for r in config["searches"]:
                r["test"] = cross(r, evaluate)
            config["interval"] = interval(config["searches"])
        assert proc.stdin
        proc.stdin.close()
    if proc.returncode:
        raise RuntimeError("Simulator exited abnormally")
    result.update(battles=games, weather=dict(weather))
    (out / "tower.json").write_text(json.dumps(result, indent=2) + "\n")
    print(games, weather, time.perf_counter() - start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    signal.alarm(180)
    run(args.sim, args.out, args.resume)
