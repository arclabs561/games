"""Time spent looking for a switch and races on fixed and variable clocks."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from math import factorial, prod

from tenzi import tenzi


def after_inspection(k: int) -> tenzi.Dist:
    """Largest group after counting k matches. The other dice each have five possible faces."""
    n, faces = tenzi.DICE - k, tenzi.FACES - 1
    dist: defaultdict[int, Fraction] = defaultdict(Fraction)
    for counts in tenzi.compositions(n, faces):
        ways = factorial(n) // prod(factorial(x) for x in counts)
        dist[max(k, *counts)] += Fraction(ways, faces**n)
    return dict(dist)


def inspection_values() -> dict[int, Fraction]:
    """Rolls saved by looking once at k matches, then sticking with the chosen face."""
    left = tenzi.turns_left()
    return {
        k: sum((p * (left[k] - left[j]) for j, p in after_inspection(k).items()), Fraction(0))
        for k in range(min(tenzi.first_roll()), (tenzi.DICE + 1) // 2)
    }


def inspection_means() -> dict[tuple[int, ...], tuple[Fraction, Fraction]]:
    """Mean rolls and paid inspections for each rule based on the updated match count.

    Picking the first face is free. On each reroll we see the matches for free,
    then decide whether to pay to look for a larger group among the misses.
    """
    first = tenzi.first_roll()
    possible = range(min(first), (tenzi.DICE + 1) // 2)
    scanned = {k: after_inspection(k) for k in possible}
    out = {}
    for size in range(len(possible) + 1):
        for rule in combinations(possible, size):
            rolls = {tenzi.DICE: Fraction(0)}
            scans = {tenzi.DICE: Fraction(0)}
            for m in range(tenzi.DICE - 1, min(first) - 1, -1):
                step: defaultdict[int, Fraction] = defaultdict(Fraction)
                pay = Fraction(0)
                for k, p in tenzi.reroll(m).items():
                    if k in rule:
                        pay += p
                        for j, q in scanned[k].items():
                            step[j] += p * q
                    else:
                        step[k] += p
                # A return to m restarts the same experiment, including its cost.
                for v, cost in ((rolls, Fraction(1)), (scans, pay)):
                    later = sum(p * v[j] for j, p in step.items() if j > m)
                    v[m] = (cost + later) / (1 - step[m])
            out[rule] = (
                sum((p * rolls[m] for m, p in first.items()), Fraction(1)),
                sum((p * scans[m] for m, p in first.items()), Fraction(0)),
            )
    return out


def inspection_finishes(rule: tuple[int, ...], turns: int, *, varying: bool) -> tenzi.Dist:
    """Finish times in tenths of a second, through the given number of rolls.

    Count complete sequences of rolls with equal weight. Fill in unused dice,
    and pad an early finish with all possible remaining rolls. On the variable
    clock each roll also gets an independent fair coin, even the first.
    """
    if turns < 1:
        return {}
    ticks = (9, 11) if varying else (10,)
    sides = tenzi.FACES**tenzi.DICE
    base = sides * len(ticks)
    first = tenzi.first_roll()
    transitions: defaultdict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for m in range(min(first), tenzi.DICE):
        for k, p in tenzi.reroll(m).items():
            choices = after_inspection(k) if k in rule else {k: Fraction(1)}
            for j, q in choices.items():
                count = p * q * sides
                assert count.denominator == 1
                for t in ticks:
                    transitions[m].append((j, t + int(k in rule), count.numerator))

    live = {(m, t): int(p * sides) for t in ticks for m, p in first.items()}
    done: defaultdict[int, int] = defaultdict(int)
    pad = base ** (turns - 1)
    for n in range(1, turns + 1):
        following: defaultdict[tuple[int, int], int] = defaultdict(int)
        for (m, t), paths in live.items():
            if m == tenzi.DICE:
                done[t] += paths * pad
            elif n < turns:
                for j, delay, count in transitions[m]:
                    following[j, t + delay] += paths * count
        live = following
        pad //= base
    total = base**turns
    return {t: Fraction(n, total) for t, n in done.items()}


def race(first: dict[int, Fraction], second: dict[int, Fraction], rate: Fraction) -> dict:
    """Outcome masses in the supplied distributions, without renormalizing their tails."""
    if rate <= 0:
        raise ValueError("relative rate must be positive")
    limit = max(second, default=0)
    cumulative = [Fraction(0)]
    for t in range(1, limit + 1):
        cumulative.append(cumulative[-1] + second.get(t, 0))
    win = tie = Fraction(0)
    for t, mass in first.items():
        q, remainder = divmod(t * rate.denominator, rate.numerator)
        win += mass * (cumulative[-1] - cumulative[min(q, limit)])
        if remainder == 0:
            tie += mass * second.get(q, 0)
    retained = sum(first.values()) * cumulative[-1]
    return {
        "win": win,
        "tie": tie,
        "loss": retained - win - tie,
        "half_credit": win + tie / 2,
        "omitted": 1 - retained,
    }


def inspection_races(turns: int = 110) -> dict:
    """Race each rule against an independent player who never checks the misses."""
    scores = {}
    for clock, varying in (("fixed", False), ("varying", True)):
        opponent = inspection_finishes((), turns, varying=varying)
        rows = {}
        for rule in inspection_means():
            mine = inspection_finishes(rule, turns, varying=varying) if rule else opponent
            result = race(mine, opponent, Fraction(1))
            rows["".join(map(str, rule)) or "never"] = {
                "score": float(result["half_credit"]),
                "omitted": float(result["omitted"]),
                **{outcome: float(result[outcome]) for outcome in ("win", "tie", "loss")},
            }
        scores[clock] = rows
    return {"turns": turns, **scores}


def results(turns: int = 200) -> dict:
    """Exact rational sums, converted to floats for the paper with an explicit tail bound."""
    rates = (Fraction(1), Fraction(1001, 1000), Fraction(101, 100), Fraction(11, 10))
    out = {}
    for name in ("target first", "switching"):
        first, step = tenzi.STRATEGIES[name]
        d = tenzi.turn_distribution(turns, step, first)
        rows = {str(r): {k: float(v) for k, v in race(d, d, r).items()} for r in rates}
        tie = rows["1"]["tie"]
        out[name] = {
            "rates": rows,
            "left_limit": (1 - tie) / 2,
            "right_limit": (1 + tie) / 2,
            "half_jump": tie / 2,
        }
    inspections = {
        "".join(map(str, rule)) or "never": {
            "rolls": float(rolls),
            "scans": float(scans),
            "seconds": float(rolls + scans / 10),
        }
        for rule, (rolls, scans) in inspection_means().items()
    }
    return {
        "turns": turns,
        "strategies": out,
        "inspections": inspections,
        "inspection_races": inspection_races(),
        "break_even_ms": {str(k): float(1000 * v) for k, v in inspection_values().items()},
    }
