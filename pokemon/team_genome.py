"""Ordered battle genomes and separately identifiable inherited move traits."""

from pokemon.evolution_trace import battle_key as battle_key
from pokemon.p69_analysis import identifier
from pokemon.p69_analysis import identity as unordered_moves_key
from pokemon.p69_builds import BLOCKS


def identity(team):
    """Preserve both member order and move slots in the raw genome."""
    return tuple(
        (*key[:7], tuple(identifier(m) for m in mon["moves"]), *key[8:])
        for key, mon in zip(unordered_moves_key(team), team, strict=True)
    )


def contributions(child, candidates):
    """Count surviving donor-specific loci, separating move membership and order.

    A recorded shuffle cannot establish inherited order, even if it happens to
    restore a donor's order. Membership may still survive that shuffle.
    """
    if len(child["parents"]) != 2:
        return []
    a, b = [candidates[i]["team"] for i in child["parents"]]
    mapping = child.get("second_slots", list(range(3)))
    order = child.get("order") or list(range(3))
    sources = set()
    for dest, slot in enumerate(order):
        if child["op"] == "species" and slot == child["slot"]:
            continue
        actual = child["team"][dest]
        left, right = a[slot], b[mapping[slot]]
        mask = child["inherited"][slot]
        if left["species"] != right["species"]:
            source = mask[0]
            if actual["species"] == (left, right)[source]["species"]:
                sources.add(source)
            continue
        for k, fields in enumerate(BLOCKS):
            source = mask[k]
            if fields == ("moves",):
                lv, rv, av = [
                    tuple(identifier(m) for m in x["moves"]) for x in (left, right, actual)
                ]
                membership = [frozenset(v) for v in (lv, rv, av)]
                if membership[0] != membership[1] and membership[2] == membership[source]:
                    sources.add(source)
                elif (
                    membership[0] == membership[1] == membership[2]
                    and lv != rv
                    and av == (lv, rv)[source]
                    and child.get("shuffled_moves") != dest
                ):
                    sources.add(source)
            else:
                lv = tuple(left[f] for f in fields)
                rv = tuple(right[f] for f in fields)
                if lv != rv and tuple(actual[f] for f in fields) == (lv, rv)[source]:
                    sources.add(source)
    return sorted(sources)
