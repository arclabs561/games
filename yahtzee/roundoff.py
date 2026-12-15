"""A conservative binary64 error bound for the official mean-score recursion.

This bounds rounding in the implemented recurrence, assuming round-to-nearest
binary64 arithmetic without underflow or overflow. It does not validate its rules.
See results/method.md for the induction and the dot-product bound.
"""

from fractions import Fraction


def mean_error_bound() -> Fraction:
    """Allow 512 rounding factors per average or reward addition, for 13 turns."""
    unit = Fraction(1, 2**53)
    factors = 13 * (3 + 1) * 512
    # Even 150 points on every turn plus the upper bonus is below this bound.
    magnitude = 2048
    return magnitude * factors * unit / (1 - factors * unit)


if __name__ == "__main__":
    print(f"mean-score rounding bound: {float(mean_error_bound()):.12g} points")
