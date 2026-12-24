"""Count species sets separately from orders and battle configurations."""

from math import comb

from pokemon.p69_analysis import identifier
from pokemon.scale_audit import verify


def space(names, trios):
    pool = {identifier(n) for n in names}
    seen = {frozenset(identifier(n) for n in t) for t in trios}
    verify(all(len(t) == 3 and t <= pool for t in seen), "Trio outside species pool")
    size = comb(len(pool), 3)
    verify(size > 0, "Invalid species pool")
    return dict(
        species=len(pool),
        possible=size,
        ordered=6 * size,
        seen=len(seen),
        percent=100 * len(seen) / size,
    )


def coverage(screen, mating, catalog, adaptive):
    narrow = screen["presets"]
    full = catalog["sets"]
    verify({identifier(n) for n in narrow} <= {identifier(n) for n in full}, "Incompatible pools")
    first = [r["names"] for r in screen["screen"]]
    summary = mating["summary"]["pooled"]
    second = [r["species"] for r in summary["builds_by_ordered_lineup"]]
    a, b = space(narrow, first), space(full, second)
    verify(
        a["seen"] == len(first) and b["seen"] == summary["unordered_species_trios"],
        "Coverage drift",
    )
    together = space(full, first + second)
    third = [r["species"] for r in adaptive["pooled"]["builds_by_ordered_lineup"]]
    c = space(full, third)
    verify(c["seen"] == adaptive["pooled"]["unordered_species_trios"], "Adaptive coverage drift")
    return dict(
        screen=a,
        mating=b,
        adaptive=c,
        combined=together,
        shared=a["seen"] + b["seen"] - together["seen"],
        total=space(full, first + second + third),
    )
