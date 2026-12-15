"""Two independent players rolling at constant rates from the same starting time.

At rate a/b relative to the opponent, t rolls take bt/a time units.
Finish times include the first roll. Comparisons use integers, including ties.
"""

from fractions import Fraction

from tenzi import tenzi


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
    return {"turns": turns, "strategies": out}
