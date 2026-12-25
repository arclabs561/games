"""Exactly locate training edits that cross a stat threshold at the current level."""

from functools import lru_cache

from pokemon.stat_goals import STATS, stat_value


@lru_cache(maxsize=8192)
def thresholds(stat, base, iv, level, nature):
    """First EV cost of each attainable stat. The formula only reads EV // 4."""
    costs = {}
    for ev in range(0, 256, 4):
        value = stat_value(stat, base, iv, ev, level, nature)
        costs.setdefault(value, ev)
    return tuple(costs.items())


def next_stats(member, base):
    """Find all single-stat increases possible without reducing any other displayed stat.

    For each stat choose the cheapest allocation that reproduces its current value.
    These independent minima give a lower bound on the total. Substituting the next
    threshold for one stat attains that bound for the proposed increase. Alternatives
    share spare points, so they cannot necessarily be combined.
    """
    evs = member["evs"]
    if (
        set(evs) != set(STATS)
        or any(type(v) is not int or not 0 <= v <= 255 for v in evs.values())
        or sum(evs.values()) > 510
    ):
        raise ValueError("Expected a legal Gen III EV spread")
    minimum = {}
    options = {}
    for stat in STATS:
        steps = thresholds(stat, base[stat], member["ivs"][stat], member["level"], member["nature"])
        index = max(i for i, (_, cost) in enumerate(steps) if cost <= evs[stat])
        value, minimum[stat] = steps[index]
        if index + 1 < len(steps):
            new_value, cost = steps[index + 1]
            options[stat] = dict(value=new_value, gain=new_value - value, cost=cost)
    total = sum(minimum.values())
    choices = {
        s: dict(**o, evs={**minimum, s: o["cost"]})
        for s, o in options.items()
        if total - minimum[s] + o["cost"] <= 510
    }
    return dict(
        unused=510 - sum(evs.values()),
        recoverable=sum(evs.values()) - total,
        minimum=minimum,
        choices=choices,
    )
