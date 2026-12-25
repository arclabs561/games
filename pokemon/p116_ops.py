"""Fixed strategy cells and equal-capacity P116 archives."""

import random

from pokemon import p98_ops, p101_ops
from pokemon.p69_analysis import verify_team
from pokemon.p74_builds import NoCrossError
from pokemon.p98 import draw
from pokemon.team_genome import contributions, identity

RECOVERY = frozenset(
    (
        "Recover",
        "Soft-Boiled",
        "Milk Drink",
        "Slack Off",
        "Synthesis",
        "Moonlight",
        "Morning Sun",
        "Rest",
        "Wish",
    )
)
BOOST = frozenset(
    (
        "Swords Dance",
        "Dragon Dance",
        "Calm Mind",
        "Bulk Up",
        "Curse",
        "Belly Drum",
        "Agility",
        "Amnesia",
        "Iron Defense",
        "Acid Armor",
        "Barrier",
        "Double Team",
        "Minimize",
        "Growth",
        "Meditate",
        "Howl",
    )
)


def cell(candidate):
    moves = {move for mon in candidate["team"] for move in mon["moves"]}
    return 2 * bool(moves & RECOVERY) + bool(moves & BOOST)


def ordered(ids, candidates, scores, tag):
    return sorted(
        ids,
        key=lambda i: (
            -sum(scores[str(i)]),
            random.Random(tag + repr(identity(candidates[i]["team"]))).random(),
            i,
        ),
    )


def retain(ids, candidates, scores, arm, tag):
    ranked = ordered(ids, candidates, scores, tag)
    if arm == "global":
        return ranked[:4]
    if arm != "map_elites":
        raise ValueError("Unknown archive policy")
    cells = {}
    for i in ranked:
        cells.setdefault(cell(candidates[i]), i)
    return list(cells.values())


def freeze(row):
    ids = ordered(row["archive"], row["candidates"], row["scores"], row["run"])
    representatives = {}
    for i in ids:
        representatives.setdefault(str(cell(row["candidates"][i])), i)
    return dict(
        ids=ids,
        best=ids[0],
        representatives=representatives,
        padded=ids + [ids[0]] * (4 - len(ids)),
    )


def metrics(frozen, scores):
    means = {str(i): sum(scores[str(i)]) / len(scores[str(i)]) for i in frozen["ids"]}
    values = [means[str(i)] for i in frozen["representatives"].values()]
    return dict(
        qd=sum(values) / 4,
        coverage=len(values),
        occupied_quality=sum(values) / len(values),
        repertoire_quality=sum(means.values()) / len(means),
        best=means[str(frozen["best"])],
    )


def offspring(sampler, row, generation):
    builds = row["candidates"]
    seen = {identity(b["team"]) for b in builds}
    children = []
    for slot in range(8):
        rng = random.Random(f"P116-{row['run']}-{generation}-{slot}")
        child = None
        for attempt in range(32):
            sources = rng.choices(row["archive"], k=2)
            a, b = (builds[i] for i in sources)
            try:
                candidate = p98_ops.child(
                    sampler, rng, a, b, seen.copy(), key_for=identity, donors=contributions
                )
            except NoCrossError:
                continue
            if not p101_ops.protect_edit(sampler, rng, candidate, a, b):
                continue
            if identity(candidate["team"]) in seen or not sampler.accepted(candidate["team"]):
                continue
            candidate["stats"] = sampler.stats(candidate["team"])
            verify_team(candidate["team"], candidate["stats"])
            candidate.update(parents=sources, retries=attempt, fallback=False)
            child = candidate
            break
        if child is None:
            for _attempt in range(1000):
                candidate = draw(sampler, rng, set())
                if identity(candidate["team"]) not in seen:
                    child = candidate
                    child.update(fallback=True, retries=32)
                    break
            if child is None:
                raise NoCrossError("Fresh fallback exhausted")
        seen.add(identity(child["team"]))
        children.append(child)
    ids = list(range(len(builds), len(builds) + 8))
    builds.extend(children)
    return ids
