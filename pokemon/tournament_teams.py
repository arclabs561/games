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
from pokemon.tournament_run import ENTRIES, PLAYERS, Worker, enter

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


QUESTION = dict(
    include=list,  # species that must be on the team
    exclude=list,  # species that may not
    types=list,  # every member needs at least one of these types
    distinct_types=bool,  # no two members share a type
    legendaries=int,  # most legendary or mythical members allowed
    most_stats=int,  # highest base stat total allowed for one member
    judges=list,  # players whose results count
)
DEFAULT = dict(
    include=[],
    exclude=[],
    types=[],
    distinct_types=False,
    legendaries=3,
    most_stats=9999,
    judges=list(JUDGES),
)


def ask(question):
    """Fill in a question about teams and reject anything it does not understand."""
    unknown = set(question) - set(QUESTION)
    if unknown:
        raise ValueError(f"Unknown constraint {sorted(unknown)}")
    full: dict = {**DEFAULT, **question}
    for key, kind in QUESTION.items():
        if type(full[key]) is not kind:
            raise ValueError(f"{key} must be {kind.__name__}")
    if set(full["include"]) & set(full["exclude"]) or len(full["include"]) > 3:
        raise ValueError("Impossible species constraint")
    if not full["judges"] or set(full["judges"]) - set(PLAYERS):
        raise ValueError("Unknown judge")
    return full


def member(question, name, fact):
    return (
        name not in question["exclude"]
        and (not question["types"] or bool(set(question["types"]) & set(fact["types"])))
        and fact["stats"] <= question["most_stats"]
        and (question["legendaries"] > 0 or not fact["legendary"])
    )


def allowed(question, trio, facts):
    """Whether a whole team answers the question."""
    types = [t for s in trio for t in facts[s]["types"]]
    return (
        set(question["include"]) <= set(trio)
        and all(member(question, s, facts[s]) for s in trio)
        and sum(facts[s]["legendary"] for s in trio) <= question["legendaries"]
        and not (question["distinct_types"] and len(types) != len(set(types)))
    )


def score(table, judges=JUDGES):
    """Mean wins by (team, judge). Teams are rows and judges are columns."""
    wins = [np.mean([tournament.streak(r) for r in runs]) for runs in table]
    return np.array(wins).reshape(-1, len(judges))


def shared(scores):
    """Rank for any player: the worse of a team's two results, each against that judge's mean."""
    return (scores - scores.mean(axis=0)).min(axis=1)


def search(spec, deps, seed, workers, question=None, first=240):
    question = ask(question or {})
    judges = question["judges"]
    sets = candidates(spec, deps, seed)
    worker = Worker(deps)
    try:
        facts = worker.ask(job="facts", rules=spec["rules"]["simulator"], species=list(sets))
    finally:
        worker.close()
    names = [s for s in sets if member(question, s, facts[s])]
    missing = set(question["include"]) - set(names)
    if missing:
        raise ValueError(f"No set for {sorted(missing)} under this question")
    rng = random.Random(f"tournament-teams-{spec['game']}-{seed}")
    free = [s for s in names if s not in question["include"]]
    trios = []
    for _ in range(200 * first):
        trio = [
            *question["include"],
            *rng.sample(free, min(len(free), 3 - len(question["include"]))),
        ]
        rng.shuffle(trio)
        if len(trio) == 3 and tuple(trio) not in trios and allowed(question, trio, facts):
            trios.append(tuple(trio))
        if len(trios) == first:
            break
    if not trios:
        raise ValueError("No team answers this question")

    def judge(rows, label, runs):
        entrants = [([sets[s] for s in row], p) for row in rows for p in judges]
        labels = [f"{label}-{seed}-{i}" for i in range(runs)]
        return score(enter(spec, deps, entrants, labels, workers=workers), judges)

    screened = judge(trios, "screen", 3)
    # Members appear in many trios, so their average contribution is steadier than one trio's score.
    lead = np.array([[(t[0] == s) for s in names] for t in trios], float)
    present = np.array([[(s in t) for s in names] for t in trios], float)
    fits = [
        Ridge(alpha=3).fit(np.hstack([present, lead]), screened[:, j]) for j in range(len(judges))
    ]
    value = np.array([f.coef_ for f in fits])
    worst = (value[:, : len(names)] - value[:, : len(names)].mean(axis=1, keepdims=True)).min(
        axis=0
    )
    best = [names[i] for i in np.argsort(-worst)[:12]]
    built = []
    for trio in combinations(best, 3):
        if not allowed(question, trio, facts):
            continue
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
        question=question,
        species=len(names),
        screened=len(trios),
        second=len(second),
        top=[
            dict(team=third[i], **dict(zip(judges, map(float, scores[i]), strict=True)))
            for i in order
        ],
    ), [sets[s] for s in third[order[0]]]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("game", choices=tournament.GAMES)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument(
        "--question", type=json.loads, default={}, help='JSON, e.g. {"types":["Water"]}'
    )
    cli.add_argument(
        "--name", default="found", help="Entry name, so a question keeps its own answer"
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report, team = search(
        tournament.load(f"{args.game}-climb"), args.deps, args.seed, args.workers, args.question
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.game}-{args.name}.json").write_text(json.dumps(report, indent=1) + "\n")
    data = dict(
        team=team, source="Found by tournament_teams.py from Pokémon Showdown's random-battle sets"
    )
    (ENTRIES / f"{args.game}-{args.name}.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(report["top"][:4]))
