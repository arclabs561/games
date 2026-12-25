"""Compare saved results with a fresh calculation on another computer."""

import math


def same(a, b):
    """Counts, text and structure match exactly; floats may differ in their last digits.

    Linear algebra and distribution functions round differently from one CPU to another.
    """
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b
