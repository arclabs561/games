"""Look for teams that do well whoever plays them.

Teams are chosen with two very different players, `estimate` (hits as hard as it can) and
`plan` (sets up, then sweeps). The look-ahead player takes no part, so it can test the choice.
Each round uses fresh climbs. Candidates come from the public random-battle sets.
"""

import argparse
import json
import random
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from pokemon import tournament
from pokemon.tournament_run import ENTRIES, Worker, enter

JUDGES = ("estimate", "plan")


def candidates(spec, deps, seed):
    """One set per species, at the entry level, from the public generator."""
    rng = random.Random(f"tournament-sets-{spec['game']}-{seed}")
    worker, sets = Worker(deps), {}
    try:
        for _ in range(500):
            words = [rng.getrandbits(16) for _ in range(4)]
            for m in worker.ask(
                job="generated",
                rules=spec["rules"]["simulator"],
                banned=spec["teams"]["banned"],
                seed=words,
                level=spec["rules"]["level"],
            ):
                m.pop("plainPP")
                sets.setdefault(m["species"], m)
        return {
            k: m
            for k, m in sorted(sets.items())
            if not worker.ask(job="legal", rules=spec["rules"]["simulator"], team=[m])
        }
    finally:
        worker.close()


def score(table):
    """Mean wins by (team, judge). Teams are rows and judges are columns."""
    wins = [np.mean([tournament.streak(r) for r in runs]) for runs in table]
    return np.array(wins).reshape(-1, len(JUDGES))


def shared(scores):
    """Rank for any player: the worse of a team's two results, each against that judge's mean."""
    return (scores - scores.mean(axis=0)).min(axis=1)


def search(spec, deps, seed, workers, first=240):
    sets = candidates(spec, deps, seed)
    names = list(sets)
    rng = random.Random(f"tournament-teams-{spec['game']}-{seed}")
    trios = list({tuple(rng.sample(names, 3)) for _ in range(first)})

    def judge(rows, label, runs):
        entrants = [([sets[s] for s in row], p) for row in rows for p in JUDGES]
        labels = [f"{label}-{seed}-{i}" for i in range(runs)]
        return score(enter(spec, deps, entrants, labels, workers=workers))

    screened = judge(trios, "screen", 3)
    # Members appear in many trios, so their average contribution is steadier than one trio's score.
    lead = np.array([[(t[0] == s) for s in names] for t in trios], float)
    member = np.array([[(s in t) for s in names] for t in trios], float)
    fits = [Ridge(alpha=3).fit(np.hstack([member, lead]), screened[:, j]) for j in range(2)]
    value = np.array([f.coef_ for f in fits])
    worst = (value[:, : len(names)] - value[:, : len(names)].mean(axis=1, keepdims=True)).min(
        axis=0
    )
    best = [names[i] for i in np.argsort(-worst)[:12]]
    built = []
    for trio in combinations(best, 3):
        order = max(range(3), key=lambda i: value[:, len(names) + names.index(trio[i])].min())
        built.append((trio[order], *(t for i, t in enumerate(trio) if i != order)))
    rng.shuffle(built)
    observed = [trios[i] for i in np.argsort(-shared(screened))[:20]]
    second = list(dict.fromkeys(observed + built[:60]))
    scores = judge(second, "second", 8)
    third = [second[i] for i in np.argsort(-shared(scores))[:10]]
    scores = judge(third, "third", 24)
    order = np.argsort(-shared(scores))
    return dict(
        species=len(names),
        screened=len(trios),
        second=len(second),
        top=[
            dict(team=third[i], **dict(zip(JUDGES, map(float, scores[i]), strict=True)))
            for i in order
        ],
    ), [sets[s] for s in third[order[0]]]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("game", choices=tournament.GAMES)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report, team = search(tournament.load(f"{args.game}-climb"), args.deps, args.seed, args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.game}-teams.json").write_text(json.dumps(report, indent=1) + "\n")
    data = dict(
        team=team, source="Found by tournament_teams.py from Pokémon Showdown's random-battle sets"
    )
    (ENTRIES / f"{args.game}-found.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(report["top"][:4]))
