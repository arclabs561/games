"""Automatic epsilon lexicase for a three-candidate, four-case contest."""

from statistics import median


def trace(draw, scores, order):
    """Return each filtering step, stopping when one candidate remains."""
    if len(draw) != 3 or any(type(i) is not int for i in draw) or len(set(draw)) != 3:
        raise ValueError("Expected three distinct integer candidate IDs")
    if len(order) != 4 or any(type(i) is not int for i in order) or set(order) != set(range(4)):
        raise ValueError("Expected a permutation of four case indices")
    for i in draw:
        values = scores.get(str(i))
        if (
            not isinstance(values, list)
            or len(values) != 4
            or any(type(v) is not int for v in values)
        ):
            raise ValueError("Expected four integer scores per candidate")
    survivors = list(draw)
    steps = []
    for case in order:
        values = [scores[str(i)][case] for i in survivors]
        best = max(values)
        center = median(values)
        mad = median([abs(v - center) for v in values])
        survivors = [i for i in survivors if scores[str(i)][case] >= best - mad]
        steps.append(dict(case=case, best=best, mad=mad, survivors=survivors.copy()))
        if len(survivors) == 1:
            break
    return steps


def choose(draw, scores, order):
    """Choose the smallest candidate ID if all four cases leave a tie."""
    return min(trace(draw, scores, order)[-1]["survivors"])
