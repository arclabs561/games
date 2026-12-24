"""Split Tower losses into opponent matchups and decisions that could be better."""

import argparse
import random
import time
from pathlib import Path

import numpy as np

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p90 import close, pool, spread
from pokemon.scale_audit import verify

LISTS = 32
SEEDS = 32
FILES = ("p91.py", "p91_worker.js", "emerald_player.js", "emerald_script.js")


def names(team):
    return [m["species"] for m in team]


def pick(sets):
    """Best new mean from three sets, skipping repeats, then the median random team."""
    teams, seen = [], set()
    for label in ("model", "finalists", "anchor"):
        for e in sorted(sets[label], key=lambda e: -np.mean(e["test"])):
            key = tuple(sorted(names(e["team"])))
            if key not in seen:
                seen.add(key)
                teams.append(dict(set=label, team=e["team"], p90=float(np.mean(e["test"]))))
                break
    middle = sorted(sets["random"], key=lambda e: np.mean(e["test"]))[len(sets["random"]) // 2]
    teams.append(dict(set="random", team=middle["team"], p90=float(np.mean(middle["test"]))))
    return teams


def sample(wins, label):
    """Draw 60 battles with chance proportional to first-half loss rate plus 0.02."""
    loss = 1 - wins[..., : SEEDS // 2].mean(-1).ravel() + 0.02
    chance = loss / loss.sum()
    picks = random.Random(label).choices(range(len(chance)), weights=chance.tolist(), k=60)
    return [dict(battle=i, chance=float(chance[i])) for i in picks]


def run(deps, source, out):
    out.mkdir()
    root, sim, engine = verified_inputs(deps)
    p90 = read(source)
    verify(p90["compiled"] == engine, "Engine drift")
    files = {f: digest(HERE / f) for f in FILES}
    teams = pick(p90["sets"])
    lists = [schedule(Streak(root), f"P91-{i}", 70, True) for i in range(LISTS)]
    flat = [g for games in lists for g in games]
    stack: list = []
    try:
        available = pool("p91_worker.js", sim, root, stack)
        start = time.monotonic()
        jobs = [
            dict(
                repeat=[
                    dict(
                        game=dict(g, team=t["team"]),
                        stream=910_000_000 + len(flat) * k + i,
                        n=SEEDS,
                    )
                ]
            )
            for k, t in enumerate(teams)
            for i, g in enumerate(flat)
        ]
        rows = [r[0] for r in spread(available, jobs, start + 1800, "A")]
        wins = np.array([r["wins"] for r in rows]).reshape(len(teams), LISTS, 70, SEEDS)
        base = dict(
            revision=revision(HERE),
            compiled=engine,
            files=files,
            teams=teams,
            opponents=[[g["trainer"], names(g["rival"])] for g in flat],
            wins=["".join(map(str, r["wins"])) for r in rows],
            faints=[r["faints"] for r in rows],
            caps=sum(r["caps"] for r in rows),
            seconds_a=round(time.monotonic() - start),
        )
        atomic(out / "a.json", base)
        start = time.monotonic()
        plays, jobs = [], []
        for k in (0, 1):
            for s in sample(wins[k], f"P91-sample-{k}"):
                g = flat[s["battle"]]
                for _ in range(3):
                    stream = 920_000_000 + 1000 * len(plays)
                    rng = random.Random(f"P91-roll-{len(plays)}")
                    fresh = dict(
                        g,
                        team=teams[k]["team"],
                        seed=[rng.getrandbits(16) for _ in range(4)],
                        aiSeed=rng.getrandbits(32),
                    )
                    jobs.append(
                        dict(
                            rollout=dict(game=fresh, stream=stream, tries=16, check=48, margin=0.05)
                        )
                    )
                    plays.append(dict(team=k, **s))
        rows = spread(available, jobs, start + 1800, "B")
    finally:
        close(stack)
    verify(all(digest(HERE / f) == v for f, v in files.items()), "Code drift")
    for p, r in zip(plays, rows, strict=True):
        p.update(r)
    atomic(out / "raw.json", dict(**base, plays=plays, seconds_b=round(time.monotonic() - start)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--p90", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.deps, args.p90, args.out)
