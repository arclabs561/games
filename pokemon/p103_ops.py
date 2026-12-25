"""Opt-in P101 population update requiring surviving dual inheritance.

Derived from p101_ops; its repair and admission primitives are shared unchanged.
"""

import random

from pokemon import p98_ops
from pokemon.evolution_trace import Admission, lineup
from pokemon.p69_analysis import identity
from pokemon.p74_builds import NoCrossError
from pokemon.p76_analysis import contributions
from pokemon.p98 import WIDTH, choose
from pokemon.p101_ops import IMMIGRANTS, MAX_VARIANTS, PAIR_ATTEMPTS, _admit, _fresh, protect_edit


def eligible(candidate):
    """Explicit copies retain their dedicated local-edit path."""
    return candidate["copied_first"] or candidate["p103_sources"] == [0, 1]


def _offspring(sampler, row, g, slot, seen, lineups, gate):
    builds, last = row["candidates"], row["rounds"][-1]
    tag = f"P101-{row['run']}-{g}-{slot}"
    parents, edits = random.Random(tag + "-parents"), random.Random(tag + "-edits")
    for attempt in range(PAIR_ATTEMPTS):
        available = last["ids"].copy()
        draws, sources = [], []
        for _ in range(2):
            draws.append(parents.sample(available, 3))
            sources.append(choose(draws[-1], last["scores"], parents))
            available.remove(sources[-1])
        a, b = (builds[i] for i in sources)
        try:
            candidate = p98_ops.child(sampler, edits, a, b, seen.copy())
        except NoCrossError:
            sampler.rejected["p101_pair_exhausted"] += 1
            continue
        before_sources = contributions(candidate, [a, b])
        sampler.rejected["diagnostic_pre_repair_dual"] += before_sources == [0, 1]
        if not protect_edit(sampler, edits, candidate, a, b):
            continue
        after_sources = contributions(candidate, [a, b])
        sampler.rejected["diagnostic_post_repair_dual"] += after_sources == [0, 1]
        sampler.rejected["diagnostic_repair_lost_dual"] += before_sources == [
            0,
            1,
        ] and after_sources != [0, 1]
        candidate["p103_sources"] = after_sources
        if not eligible(candidate):
            sampler.rejected["p103_single_source"] += 1
            continue
        candidate.update(
            parents=sources,
            draws=draws,
            retries=attempt,
            program=None,
            origin="evolved",
            p101_origin="offspring",
            fallback=False,
        )
        if _admit(sampler, gate, seen, candidate):
            lineups.add(lineup(candidate))
            return candidate
    sampler.rejected["p101_fallback"] += 1
    return _fresh(sampler, edits, seen, lineups, gate, fallback=True)


def advance(sampler, row, g):
    """Keep one champion, draw four new lineups, then fill eleven offspring slots.

    Seed each slot independently. Keep rejected-proposal counts on sampler.rejected
    and a delta for the update on row.proposals. The stored round has equal-length
    practice scores for its sixteen entries. Failure leaves this update unapplied.
    """
    if g not in (1, 2, 3) or len(row["rounds"]) != g:
        raise ValueError("Expected one to three completed P101 rounds")
    last, builds = row["rounds"][-1], row["candidates"]
    if (
        len(last["ids"]) != WIDTH
        or len(set(last["ids"])) != WIDTH
        or last["winner"] not in last["ids"]
        or set(last["scores"]) != set(map(str, last["ids"]))
        or len({len(v) for v in last["scores"].values()}) != 1
        or not next(iter(last["scores"].values()))
    ):
        raise ValueError("Expected a complete scored P101 population")
    winner = last["winner"]
    gate = Admission(builds, builds[winner], max_variants=MAX_VARIANTS)
    seen = {identity(b["team"]) for b in builds}
    lineups = {lineup(b) for b in builds}
    before = sampler.rejected.copy()
    added = []
    for slot in range(1, WIDTH):
        if slot <= IMMIGRANTS:
            rng = random.Random(f"P101-{row['run']}-{g}-{slot}-fresh")
            candidate = _fresh(sampler, rng, seen, lineups, gate, fallback=False)
        else:
            candidate = _offspring(sampler, row, g, slot, seen, lineups, gate)
        added.append(candidate)
    ids = [winner, *range(len(builds), len(builds) + len(added))]
    builds.extend(added)
    row.setdefault("proposals", []).append(
        dict(round=g + 1, rejected=dict(sampler.rejected - before))
    )
    return ids
