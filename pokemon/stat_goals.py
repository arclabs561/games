"""Compile ordered stat targets while keeping the specimen's IVs and nature fixed."""

from collections.abc import Callable

STATS = ("hp", "atk", "def", "spa", "spd", "spe")
# Rows raise Attack, Defense, Speed, Special Attack, Special Defense.
NATURES = [
    ["Hardy", "Lonely", "Brave", "Adamant", "Naughty"],
    ["Bold", "Docile", "Relaxed", "Impish", "Lax"],
    ["Timid", "Hasty", "Serious", "Jolly", "Naive"],
    ["Modest", "Mild", "Quiet", "Bashful", "Rash"],
    ["Calm", "Gentle", "Sassy", "Careful", "Quirky"],
]
ORDER = ("atk", "def", "spe", "spa", "spd")


def stat_value(stat, base, iv, ev, level, nature):
    """Gen III integer stat formula. A base HP of one denotes Shedinja."""
    if stat not in STATS or not 1 <= level <= 100 or not 0 <= iv <= 31:
        raise ValueError("Invalid stat, level or IV")
    if not 0 <= ev <= 255 or not 1 <= base <= 255:
        raise ValueError("Invalid base stat or EV")
    matches = [(i, j) for i, row in enumerate(NATURES) for j, n in enumerate(row) if n == nature]
    if not matches:
        raise ValueError("Unknown nature")
    i, j = matches[0]
    core = ((2 * base + iv + ev // 4) * level) // 100
    if stat == "hp":
        return 1 if base == 1 else core + level + 10
    mult = 100 if i == j else 110 if stat == ORDER[i] else 90 if stat == ORDER[j] else 100
    return (core + 5) * mult // 100


def compile_goals(
    base: dict, ivs: dict, level: int, nature: str, goals: list[tuple[str, int | None]]
) -> tuple[dict, dict, list]:
    """Meet targets in order, skipping infeasible goals and minimizing spent EVs.

    None maximizes that stat with the remaining budget. An infeasible threshold
    spends nothing, is recorded in missed, and leaves room for lower priorities.
    """
    evs = dict.fromkeys(STATS, 0)
    tables = {
        s: [stat_value(s, base[s], ivs[s], e, level, nature) for e in range(0, 253, 4)]
        for s in STATS
    }
    missed = []
    for stat, target in goals:
        if stat not in STATS or (
            target is not None and (not isinstance(target, int) or target < 1)
        ):
            raise ValueError("Invalid goal")
        ceiling = min(252, evs[stat] + 508 - sum(evs.values())) // 4
        wanted = tables[stat][ceiling] if target is None else target
        feasible = next(
            (i for i in range(evs[stat] // 4, ceiling + 1) if tables[stat][i] >= wanted), None
        )
        if feasible is None:
            missed.append((stat, target))
        else:
            evs[stat] = feasible * 4
    stats = {s: tables[s][evs[s] // 4] for s in STATS}
    return evs, stats, missed


def cheapest_survival(
    base, ivs, level, nature, defense: str, damage: Callable[[dict], int], existing=None
):
    """Return the cheapest HP/defense extension surviving the callback's damage.

    The caller supplies the chosen damage quantile with all move and battle
    effects. Existing EV allocations are lower bounds. None means infeasible.
    """
    if defense not in ("def", "spd"):
        raise ValueError("Defense must be def or spd")
    lower = dict.fromkeys(STATS, 0) if existing is None else dict(existing)
    if (
        set(lower) != set(STATS)
        or any(e < 0 or e > 252 or e % 4 for e in lower.values())
        or sum(lower.values()) > 508
    ):
        raise ValueError("Existing allocation must use effective EV units")
    best = None
    for hp in range(lower["hp"], 253, 4):
        for de in range(lower[defense], 253, 4):
            evs = {**lower, "hp": hp, defense: de}
            cost = sum(evs.values())
            if cost > 508 or (best is not None and cost >= sum(best[0].values())):
                continue
            stats = {s: stat_value(s, base[s], ivs[s], evs[s], level, nature) for s in STATS}
            if stats["hp"] > damage(stats):
                best = evs, stats
    return best
