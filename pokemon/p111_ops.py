"""Budget-matched local probes and ordinary offspring with paired acceptance."""

import random
from copy import deepcopy

from pokemon import p98_ops, p101_ops
from pokemon.ev_neighbors import next_stats
from pokemon.p69_analysis import verify_team
from pokemon.p74_builds import NoCrossError
from pokemon.p98 import choose, draw
from pokemon.p101_selection import rank
from pokemon.team_genome import contributions, identity


def neighbors(sampler, parent, source):
    """Enumerate immediate lead swaps and exact nondecreasing EV thresholds."""
    result = []
    for other in (1, 2):
        child = dict(team=deepcopy(parent["team"]), states=deepcopy(parent["states"]))
        order = [0, 1, 2]
        order[0], order[other] = other, 0
        child["team"] = [deepcopy(parent["team"][i]) for i in order]
        child["states"] = [parent["states"][i] for i in order]
        child.update(op="lead", slot=other, order=order)
        result.append(child)
    for slot, member in enumerate(parent["team"]):
        choices = next_stats(member, sampler.info[member["species"]]["base"])["choices"]
        for stat, choice in sorted(choices.items()):
            child = dict(team=deepcopy(parent["team"]), states=deepcopy(parent["states"]))
            child["team"][slot]["evs"] = choice["evs"].copy()
            child.update(op="ev_threshold", slot=slot, order=None, threshold_stat=stat)
            result.append(child)
    for child in result:
        child.update(
            parents=[source],
            inherited=[[0] * 4 for _ in range(3)],
            second_slots=[0, 1, 2],
            copied_first=True,
            shuffled_moves=None,
            program=None,
            p111_origin="local",
            origin="evolved",
        )
    return result


def accept(sampler, child, seen):
    key = identity(child["team"])
    if key in seen or not sampler.accepted(child["team"]):
        return False
    child["stats"] = sampler.stats(child["team"])
    verify_team(child["team"], child["stats"])
    seen.add(key)
    return True


def ordinary(sampler, row, source, rng, seen, origin):
    last, builds = row["rounds"][-1], row["candidates"]
    for attempt in range(32):
        options = [i for i in last["ids"] if i != source]
        draws = rng.sample(options, 3)
        mate = choose(draws, last["scores"], rng)
        a, b = builds[source], builds[mate]
        try:
            child = p98_ops.child(
                sampler, rng, a, b, seen.copy(), key_for=identity, donors=contributions
            )
        except NoCrossError:
            continue
        if not p101_ops.protect_edit(sampler, rng, child, a, b):
            continue
        child.update(
            parents=[source, mate],
            draws=draws,
            retries=attempt,
            program=None,
            p111_origin=origin,
            origin="evolved",
        )
        if accept(sampler, child, seen):
            child["contributions"] = contributions(child, builds)
            return child
    for attempt in range(64):
        child = draw(sampler, rng, set())
        child.update(
            p111_origin="fresh_fallback",
            fallback_for=origin,
            program=None,
            parents=[],
            retries=attempt,
        )
        if accept(sampler, child, seen):
            return child
    raise NoCrossError("P111 fresh fallback exhausted")


def advance(sampler, row, g):
    builds, last = row["candidates"], row["rounds"][-1]
    retained = last["survivors"]
    seen = {identity(b["team"]) for b in builds}
    added = []
    for slot, source in enumerate([retained[2], retained[0], retained[1]]):
        rng = random.Random(f"P111-{row['run']}-{g}-{slot}")
        child = None
        available = 0
        if slot and row["arm"] == "memetic":
            options = [
                c
                for c in neighbors(sampler, builds[source], source)
                if identity(c["team"]) not in seen and sampler.accepted(c["team"])
            ]
            available = len(options)
            if options:
                child = rng.choice(options)
                assert accept(sampler, child, seen)
        if child is None:
            kind = (
                "ordinary"
                if not slot
                else "ordinary_probe"
                if row["arm"] == "ordinary"
                else "local_fallback"
            )
            child = ordinary(sampler, row, source, rng, seen, kind)
        child.update(anchor=source, generation=g, local_options=available)
        row.setdefault("choices", []).append(
            dict(
                generation=g,
                slot=slot,
                anchor=source,
                child=len(builds) + len(added),
                origin=child["p111_origin"],
                local_options=available,
            )
        )
        added.append(child)
    ids = [*retained, *range(len(builds), len(builds) + 3)]
    builds.extend(added)
    assert len(set(ids)) == 6 and len({identity(builds[i]["team"]) for i in ids}) == 6
    return ids


def select(row, ids, scores, g):
    duels = []
    if g:
        winners = []
        for parent, probe in zip(ids[:2], ids[4:], strict=True):
            improved = sum(scores[str(probe)]) > sum(scores[str(parent)])
            winner = probe if improved else parent
            winners.append(winner)
            duels.append(
                dict(
                    parent=parent,
                    probe=probe,
                    improved=improved,
                    winner=winner,
                    difference=sum(scores[str(probe)]) - sum(scores[str(parent)]),
                )
            )
        eligible = [*winners, ids[2], ids[3]]
    else:
        eligible = ids.copy()
    ranked = rank(eligible, scores, f"P111-{row['run']}-{g}-rank")
    return dict(
        ids=ids, scores=scores, winner=ranked[0], ranked=ranked, survivors=ranked[:3], duels=duels
    )
