"""When keeping two faces helps finish by a deadline.

These are fair dice with an extension of Tenzi's rules allowing any keep.
One reroll means one further throw after seeing the displayed ten dice.
Every calculation is exact. Run `uv run python -m tenzi.mixed`.
"""

from fractions import Fraction

from tenzi.optimal import check_convex_certificate, outcomes, partitions

DICE = 10
ROLL = (2, 2, 1, 1, 1, 1, 1, 1)


def dot(row, values):
    return sum(w * v for w, v in zip(row, values, strict=True))


def transitions(faces: int) -> dict[tuple[int, ...], tuple[int, ...]]:
    """Counts of equally likely outcomes, collapsed to the largest group.

    All rows have denominator faces**10, including keeps that reroll fewer
    dice. The completed state is included as an absorbing row.
    """
    rows = {}
    for keep in [*(a for n in range(DICE) for a in partitions(n, faces)), (DICE,)]:
        weights = [0] * (DICE + 1)
        for roll, probability in outcomes(keep, DICE, faces).items():
            weight = probability * faces**DICE
            if weight.denominator != 1:
                raise ArithmeticError("The common denominator must clear every probability")
            weights[roll[0]] += weight.numerator
        rows[keep] = tuple(weights)
    return rows


def deadline_example(faces: int, first_exception: int) -> dict:
    """Check all earlier deadlines, then compare one pair with two pairs.

    Until the first exception, the pure continuation is optimal for every
    roll. We compare every keep with its own largest group, which covers
    every feasible action by monotonicity of pure keeps. The exceptional
    keep (2, 2) is feasible in ROLL and improves on its largest group.
    """
    rows = transitions(faces)
    pure = [rows[()] if k == 0 else rows[(k,)] for k in range(DICE + 1)]
    value = [int(k == DICE) for k in range(DICE + 1)]
    result = {}
    for t in range(1, first_exception + 1):
        better = sorted(
            keep
            for keep, row in rows.items()
            if dot(row, value) > dot(pure[max(keep, default=0)], value)
        )
        expected = [(2, 2)] if t == first_exception else []
        if better != expected:
            raise ArithmeticError(f"Unexpected improving keeps at {t} rerolls: {better}")
        if t >= first_exception - 1:
            one, two = (
                Fraction(dot(rows[keep], value), faces ** (DICE * t)) for keep in [(2,), (2, 2)]
            )
            result[str(t)] = {
                "one_pair": float(one),
                "two_pairs": float(two),
                "one_pair_exact": str(one),
                "two_pairs_exact": str(two),
                "gain_points": float(100 * (two - one)),
            }
        value = [dot(row, value) for row in pure]
    return {"first_exception": first_exception, "roll": list(ROLL), "chances": result}


def results() -> dict:
    """Finite certificate, next-roll tradeoff and exact deadline reversals."""
    rows = transitions(8)
    next_roll = {}
    for name, keep in [("one_pair", (2,)), ("two_pairs", (2, 2))]:
        row = rows[keep]
        next_roll[name] = {
            "mean_largest": float(Fraction(dot(row, range(DICE + 1)), 8**DICE)),
            "three_or_more": float(Fraction(sum(row[3:]), 8**DICE)),
            "five_or_more": float(Fraction(sum(row[5:]), 8**DICE)),
        }
    return {
        "eight_sided": {
            "certificate": check_convex_certificate(DICE, 8, two_step=True),
            "next_roll": next_roll,
        },
        "nine_sided": deadline_example(9, 15),
        "ten_sided": deadline_example(10, 10),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(results(), indent=2))
