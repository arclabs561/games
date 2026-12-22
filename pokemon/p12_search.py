"""P12 proposal ledger and selection with independent, arm-local learning."""

import random
from collections import deque
from dataclasses import dataclass, field

from pokemon.mating import predictor
from pokemon.overnight import features

ARMS = ("random", "evolution", "guided")
ROUNDS = (16, 32, 64, 128)


@dataclass
class Population:
    parents: list = field(default_factory=list)
    profiles: dict = field(default_factory=dict)
    history: deque = field(default_factory=lambda: deque(maxlen=1024))


def propose(box, pop, arm, label):
    if arm not in ARMS:
        raise ValueError("Unknown search")
    log = []
    rng = random.Random(label + "-variation")

    def record(team, origin, reason="", **meta):
        row = dict(
            team=team,
            origin=origin,
            reason=reason,
            survived=False,
            status="rejected" if reason else "evaluated",
            admission=0.0 if reason else 1.0,
            **meta,
        )
        log.append(row)
        return row

    def independent(stream, origin):
        team = box.draw(stream)
        return record(team, origin, draw_probability=box.probability(team))

    if not pop.parents or arm == "random":
        stream = random.Random(label + "-independent")
        for _ in range(64):
            independent(stream, "independent")
        return log

    for team in pop.parents:
        record(team, "parent")
    stream = random.Random(label + "-protected")
    for _ in range(8):
        independent(stream, "protected")
    seen = {row["team"] for row in log}
    pool = []
    for _ in range(384):
        if len(pool) == 96:
            break
        parent = rng.choice(pop.parents)
        donor = None
        if rng.random() < 0.5:
            origin = "mutation"
            child = box.change(parent, rng)
        else:
            origin = rng.choice(("near", "far", "cover", "random"))
            result = box.cross(parent, pop.parents, rng, pop.profiles, origin)
            if result is None:
                record(None, origin, "no compatible donor", parent=parent)
                continue
            child, donor = result
        row = record(
            child, origin, "duplicate" if child in seen else "", parent=parent, donor=donor
        )
        if child not in seen:
            pool.append(row)
            seen.add(child)
    while len(pool) < 96:
        row = independent(stream, "fallback")
        if row["team"] in seen:
            row.update(status="rejected", reason="duplicate", admission=0.0)
        else:
            seen.add(row["team"])
            pool.append(row)

    screen = random.Random(label + "-admission")
    screen.shuffle(pool)
    top = 0
    if arm == "guided":
        scores = predictor(pop.history)([r["team"] for r in pool])
        for row, value in zip(pool, scores, strict=True):
            row["prediction"] = float(value)
        pool.sort(key=lambda r: -r["prediction"])
        top = 16
    # Conditional on the proposed pool and the randomized ordering of ties.
    lottery = set(screen.sample(range(top, 96), 24 - top))
    for i, row in enumerate(pool):
        row.update(rank=i + 1, admission=1.0 if i < top else (24 - top) / (96 - top))
        if i >= top and i not in lottery:
            row.update(status="screened", reason="outside admission draw")
    return log


def race(box, pops, label, play):
    # Pair variation streams across arms. Only the guided arm can inspect its own scores.
    ledgers = {arm: propose(box, pop, arm, label) for arm, pop in pops.items()}
    active = {}
    for arm, rows in ledgers.items():
        ids = [i for i, r in enumerate(rows) if r["status"] == "evaluated"]
        if len(ids) != 64:
            raise ValueError("Incomplete field")
        # Tie order is independent of proposal order and shared for identical founders.
        random.Random(label + "-tie").shuffle(ids)
        for rank, i in enumerate(ids):
            rows[i].update(tie=rank, wins=0, caps=0, games=0)
        active[arm] = ids
    first = {}
    survivors = {}
    start = 0
    for n in ROUNDS:
        requests = [(a, i) for a in active for i in active[a]]
        results = play([ledgers[a][i]["team"] for a, i in requests], start, n)
        for (a, i), games in zip(requests, results, strict=True):
            row = ledgers[a][i]
            wins = [b[0] for b in games]
            if len(wins) != n:
                raise ValueError("Incomplete race")
            if not start:
                first[a, i] = wins
            row["wins"] += sum(wins)
            row["caps"] += sum(b[1] for b in games)
            row["games"] += n
        for arm, ids in active.items():
            rows = ledgers[arm]
            ids.sort(key=lambda i: (-rows[i]["wins"], rows[i]["tie"]))
            if not start:
                mean = sum(rows[i]["wins"] for i in ids) / 64
                if arm == "guided":
                    pops[arm].history.extend(
                        (features(rows[i]["team"]), rows[i]["wins"] - mean) for i in ids
                    )
                survivors[arm] = ids[:32]
            if n != ROUNDS[-1]:
                active[arm] = ids[: len(ids) // 2]
        start += n
    output = {}
    for arm, rows in ledgers.items():
        keep = survivors[arm]
        for i in keep:
            rows[i]["survived"] = True
        pop = pops[arm]
        pop.parents = [rows[i]["team"] for i in keep]
        pop.profiles = {rows[i]["team"]: first[arm, i] for i in keep}
        winner = active[arm][0]
        output[arm] = dict(proposals=rows, winner=winner, champion=rows[winner]["team"])
    return output
