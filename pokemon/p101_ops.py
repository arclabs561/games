"""P101 population updates that preserve lineups and useful parts of a build.

The P98 operator first returns a proposal that passed its legality and genome
checks. We repair that proposal, validate resources again, then apply the
population admission rules. Proposal weights do not describe accepted frequencies.
"""

import random
from copy import deepcopy

from pokemon import p98_ops
from pokemon.ev_neighbors import next_stats
from pokemon.evolution_trace import Admission, lineup
from pokemon.p69_analysis import identity, verify_team
from pokemon.p69_builds import BLOCKS
from pokemon.p71_builds import friendship
from pokemon.p74_builds import NoCrossError
from pokemon.p98 import WIDTH, choose, draw

IMMIGRANTS = 4
PAIR_ATTEMPTS = 32
FRESH_ATTEMPTS = 64
MAX_VARIANTS = 3
# These attacks require a transient condition or a prior action to deal damage.
CONDITIONAL_ATTACKS = frozenset(
    {"Bide", "Counter", "Mirror Coat", "Dream Eater", "Snore", "Spit Up", "Fake Out", "Endeavor"}
)


def attacks(sampler, mon):
    """Moves eligible for preservation, without assuming an opponent or battle state."""
    return [
        m
        for m in mon["moves"]
        if sampler.p98_moves[m]["category"] != "Status"
        and sampler.p98_moves[m]["power"] > 0
        and m not in CONDITIONAL_ATTACKS
    ]


def before_edit(candidate, a, b):
    """Reconstruct the member after crossing and before the recorded mutation."""
    slot = candidate["slot"]
    mask = candidate["inherited"][slot]
    parents = (a["team"][slot], b["team"][candidate["second_slots"][slot]])
    mon = deepcopy(parents[mask[0]])
    for k, fields in enumerate(BLOCKS):
        for field in fields:
            mon[field] = deepcopy(parents[mask[k]][field])
    mon["happiness"] = friendship(mon["moves"])
    return mon


def protect_edit(sampler, rng, candidate, a, b):
    """Repair a proposed edit in place and return False if no valid repair exists.

    Preserve the highest P98-weight eligible attack on a complete moveset redraw.
    A single-move edit may replace the last attack only with another attack.
    A neutral EV shift can use an exact next-stat threshold without lowering
    any other displayed stat. Other proposals keep P98's behavior.
    """
    op = candidate["op"]
    candidate["repair"] = None
    if op not in ("move", "moveset", "ev_local"):
        return True
    original = before_edit(candidate, a, b)
    mon = candidate["team"][candidate["slot"]]
    if op == "ev_local":
        if sampler.stats([original])[0] != sampler.stats([mon])[0]:
            return True
        choices = next_stats(original, sampler.info[original["species"]]["base"])["choices"]
        if not choices:
            sampler.rejected["p101_ev_no_threshold"] += 1
            return False
        stat = rng.choice(sorted(choices))
        mon["evs"] = choices[stat]["evs"].copy()
        candidate["repair"] = dict(kind="ev_threshold", stat=stat)
        return True
    damage = attacks(sampler, original)
    if not damage:
        return True
    if op == "move":
        if attacks(sampler, mon):
            return True
        sampler.rejected["p101_last_attack"] += 1
        return False
    weights = p98_ops.move_weights(sampler, original, damage)
    anchor = max(zip(damage, weights, strict=True), key=lambda pair: pair[1])[0]
    if anchor not in mon["moves"]:
        if len(mon["moves"]) < 4:
            mon["moves"].append(anchor)
        else:
            mon["moves"][rng.randrange(len(mon["moves"]))] = anchor
        mon["happiness"] = friendship(mon["moves"])
        candidate["repair"] = dict(kind="preserve_attack", move=anchor)
    candidate["preserved_attack"] = anchor
    return True


def _admit(sampler, gate, seen, candidate):
    # Repairs may undo a proposal or consume a different teaching resource.
    if identity(candidate["team"]) in seen:
        sampler.rejected["p101_duplicate_genome"] += 1
        return False
    if not sampler.accepted(candidate["team"]):
        return False
    candidate["stats"] = sampler.stats(candidate["team"])
    verify_team(candidate["team"], candidate["stats"])
    reason = gate.consider(candidate)
    if reason != "accepted":
        sampler.rejected["p101_" + reason] += 1
        return False
    seen.add(identity(candidate["team"]))
    return True


def _fresh(sampler, rng, seen, lineups, gate, *, fallback):
    for attempt in range(FRESH_ATTEMPTS):
        candidate = draw(sampler, rng, seen.copy())
        if lineup(candidate) in lineups:
            sampler.rejected["p101_known_lineup"] += 1
            continue
        candidate.update(
            p101_origin="fallback" if fallback else "immigrant",
            fresh_attempts=attempt + 1,
            fallback=fallback,
        )
        if _admit(sampler, gate, seen, candidate):
            lineups.add(lineup(candidate))
            return candidate
    raise NoCrossError("P101 fresh lineup budget exhausted")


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
        if not protect_edit(sampler, edits, candidate, a, b):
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
