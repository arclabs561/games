"""Opt-in expanded whole-member slots alongside P98 variation and local edits."""

import itertools
import random
from copy import deepcopy

from pokemon import p98_ops, p101_ops, p105
from pokemon.evolution_trace import Admission, lineup
from pokemon.p69_analysis import identity as legacy_identity
from pokemon.p69_analysis import verify_team
from pokemon.p74_builds import NoCrossError
from pokemon.p98 import choose
from pokemon.team_genome import contributions, identity


def whole(a, b, compatible, expanded):
    unique = {}
    parents = {identity(a["team"]), identity(b["team"])}
    for mapping in p105.mappings(a, b, expanded=expanded):
        for mask in itertools.product((0, 1), repeat=3):
            team = [deepcopy((a, b)[s]["team"][mapping[i] if s else i]) for i, s in enumerate(mask)]
            held = [m["item"] for m in team if m["item"]]
            key = identity(team)
            if (
                len({m["species"] for m in team}) != 3
                or len(held) != len(set(held))
                or key in parents
                or key in unique
            ):
                continue
            child = dict(
                team=team,
                parents=[0, 1],
                op="crossover",
                slot=None,
                inherited=[[v] * 4 for v in mask],
                second_slots=mapping.copy(),
                order=None,
                copied_first=False,
                shuffled_moves=None,
                proposal_attempts=1,
            )
            if "states" in a:
                child["states"] = [
                    (a, b)[s]["states"][mapping[i] if s else i] for i, s in enumerate(mask)
                ]
            if contributions(child, [a, b]) == [0, 1] and compatible(team):
                unique[key] = child
    return list(unique.values())


def admit(sampler, gate, seen, child):
    if identity(child["team"]) in seen or not sampler.accepted(child["team"]):
        return False
    child["stats"] = sampler.stats(child["team"])
    verify_team(child["team"], child["stats"])
    if gate.consider(child) != "accepted":
        return False
    seen.add(identity(child["team"]))
    return True


def advance(sampler, row, g, *, legacy_proposals=False):
    """Use ordered moves throughout unless reproducing the original P108 proposals."""
    builds, last = row["candidates"], row["rounds"][-1]
    winner = last["winner"]
    gate = Admission(builds, builds[winner], max_variants=3)
    seen = {identity(b["team"]) for b in builds}
    legacy_seen = {legacy_identity(b["team"]) for b in builds}
    lineups = {lineup(b) for b in builds}
    added = []
    for slot in range(1, 8):
        tag = f"P108-{row['run']}-{g}-{slot}"
        parents, edits = random.Random(tag + "-parents"), random.Random(tag + "-edits")
        child = None
        kind = "whole" if slot in (2, 3) else "single" if slot == 7 else "varied"
        if slot > 1:
            for attempt in range(32):
                available = last["ids"].copy()
                sources = []
                draws = []
                for _ in range(2):
                    draw = parents.sample(available, 3)
                    source = choose(draw, last["scores"], parents)
                    draws.append(draw)
                    sources.append(source)
                    available.remove(source)
                a, b = (builds[i] for i in sources)
                event = dict(
                    generation=g,
                    slot=slot,
                    kind=kind,
                    attempt=attempt,
                    parents=sources,
                    draws=draws,
                    accepted=False,
                )
                row.setdefault("choices", []).append(event)
                try:
                    if kind == "whole":
                        options = whole(a, b, sampler.accepted, row["arm"] == "expanded")
                        event["options"] = len(options)
                        if not options:
                            continue
                        candidate = edits.choice(options)
                    else:
                        if legacy_proposals:
                            candidate = p98_ops.child(sampler, edits, a, b, legacy_seen.copy())
                        else:
                            candidate = p98_ops.child(
                                sampler,
                                edits,
                                a,
                                b,
                                seen.copy(),
                                key_for=identity,
                                donors=contributions,
                            )
                        if kind == "single" and not candidate["copied_first"]:
                            continue
                        if not p101_ops.protect_edit(sampler, edits, candidate, a, b):
                            continue
                except NoCrossError:
                    continue
                candidate.update(
                    parents=sources,
                    draws=draws,
                    retries=attempt,
                    program=None,
                    origin="evolved",
                    p108_origin=kind,
                )
                if admit(sampler, gate, seen, candidate):
                    child = candidate
                    child["contributions"] = contributions(child, builds)
                    event.update(accepted=True, child=len(builds) + len(added))
                    break
        if child is None:
            child = p101_ops._fresh(sampler, edits, legacy_seen, lineups, gate, fallback=slot > 1)
            child["p108_origin"] = "immigrant" if slot == 1 else "fallback_" + kind
            child["contributions"] = []
            seen.add(identity(child["team"]))
        lineups.add(lineup(child))
        legacy_seen.add(legacy_identity(child["team"]))
        added.append(child)
    ids = [winner, *range(len(builds), len(builds) + len(added))]
    builds.extend(added)
    assert len(set(ids)) == 8 and len({identity(builds[i]["team"]) for i in ids}) == 8
    return ids
