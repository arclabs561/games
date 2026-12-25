"""Inherited second-parent rules; search traits never enter team identity."""

import random
from collections import Counter

from pokemon import p98_ops, p101_ops
from pokemon.evolution_trace import Admission, lineup
from pokemon.p69_analysis import identity
from pokemon.p74_builds import NoCrossError
from pokemon.p98 import choose

RULES = ("near", "far", "cover", "fitness")


def initial(tag):
    labels = list(RULES) * 2
    random.Random(tag + "-labels").shuffle(labels)
    return dict(enumerate(labels))


def mate(chooser, pool, scores, preference, rng):
    """Use one random ordering to resolve both preference and fitness ties."""
    order = list(pool)
    rng.shuffle(order)
    own = scores[str(chooser)]
    fitness = {i: sum(scores[str(i)]) for i in pool}
    distance = {i: sum(abs(a - b) for a, b in zip(own, scores[str(i)], strict=True)) for i in pool}
    cover = {i: sum(max(0, b - a) for a, b in zip(own, scores[str(i)], strict=True)) for i in pool}
    values = {
        "near": {i: -d for i, d in distance.items()},
        "far": distance,
        "cover": cover,
        "fitness": fitness,
    }[preference]
    best = [i for i in order if values[i] == max(values.values())]
    fit = [i for i in order if fitness[i] == max(fitness.values())]
    return dict(
        chooser=chooser,
        pool=list(pool),
        preference=preference,
        selected=best[0],
        fitness=fit[0],
        preference_ties=sorted(best),
        fitness_ties=sorted(fit),
    )


def inherit(labels, sources, rng):
    donor = rng.choice(sources)
    before = labels[donor]
    mutated = rng.random() < 0.05
    after = rng.choice([x for x in RULES if x != before]) if mutated else before
    return dict(donor=donor, before=before, after=after, mutated=mutated)


def assign(row, generation):
    ids = row["rounds"][-1]["ids"]
    before = [row["preferences"][i] for i in ids]
    after = before.copy()
    if row["arm"] == "shuffled":
        random.Random(f"{row['run']}-{generation}-shuffle").shuffle(after)
    row["preferences"].update(zip(ids, after, strict=True))
    row.setdefault("preference_rounds", []).append(
        dict(
            generation=generation, ids=ids, before=before, after=after, counts=dict(Counter(after))
        )
    )


def advance(sampler, row, generation):
    assign(row, generation)
    builds, last = row["candidates"], row["rounds"][-1]
    winner = last["winner"]
    gate = Admission(builds, builds[winner], max_variants=p101_ops.MAX_VARIANTS)
    seen = {identity(b["team"]) for b in builds}
    lineups = {lineup(b) for b in builds}
    added = []
    before = sampler.rejected.copy()
    for slot in range(1, 8):
        tag = f"P104-{row['run']}-{generation}-{slot}"
        parents, edits = random.Random(tag + "-parents"), random.Random(tag + "-edits")
        genes = random.Random(tag + "-genes")
        candidate = None
        inheritance = None
        if slot > 1:
            for attempt in range(p101_ops.PAIR_ATTEMPTS):
                first = choose(parents.sample(last["ids"], 3), last["scores"], parents)
                pool = [i for i in last["ids"] if i != first]
                event = mate(first, pool, last["scores"], row["preferences"][first], parents)
                event.update(generation=generation, slot=slot, attempt=attempt, accepted=False)
                row.setdefault("choices", []).append(event)
                sources = [first, event["selected"]]
                a, b = (builds[i] for i in sources)
                try:
                    proposal = p98_ops.child(sampler, edits, a, b, seen.copy())
                except NoCrossError:
                    continue
                if not p101_ops.protect_edit(sampler, edits, proposal, a, b):
                    continue
                proposal.update(
                    parents=sources,
                    retries=attempt,
                    program=None,
                    origin="evolved",
                    p101_origin="offspring",
                    fallback=False,
                )
                if p101_ops._admit(sampler, gate, seen, proposal):
                    candidate = proposal
                    lineups.add(lineup(candidate))
                    inheritance = inherit(row["preferences"], sources, genes)
                    event.update(
                        accepted=True, child=len(builds) + len(added), inheritance=inheritance
                    )
                    break
        if candidate is None:
            candidate = p101_ops._fresh(sampler, edits, seen, lineups, gate, fallback=slot > 1)
        label = inheritance["after"] if inheritance else genes.choice(RULES)
        row["preferences"][len(builds) + len(added)] = label
        added.append(candidate)
    ids = [winner, *range(len(builds), len(builds) + len(added))]
    builds.extend(added)
    row["preference_rounds"][-1]["survivors"] = {str(i): row["preferences"][i] for i in ids}
    row.setdefault("proposals", []).append(
        dict(round=generation, rejected=dict(sampler.rejected - before))
    )
    return ids
