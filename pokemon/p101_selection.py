"""Give close P101 contenders more shared attempts before choosing a survivor."""

import random
from collections.abc import Callable, Mapping, Sequence

WIDTH = 16


def _checked(ids, scores, count=None, *, exact=False):
    if not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected distinct nonnegative candidate IDs")
    if not isinstance(scores, Mapping):
        raise ValueError("Expected a score mapping")
    keys = {str(i) for i in ids}
    if not keys <= scores.keys() or exact and keys != scores.keys():
        raise ValueError("Scores do not match candidate IDs")
    result = {}
    for i in ids:
        values = scores[str(i)]
        if (
            not isinstance(values, (list, tuple))
            or not values
            or count is not None
            and len(values) != count
            or any(type(x) is not int or not 0 <= x <= 70 for x in values)
        ):
            raise ValueError("Expected complete integer streaks between zero and 70")
        result[str(i)] = list(values)
    if len({len(v) for v in result.values()}) != 1:
        raise ValueError("Candidates must have equally many scores")
    return result


def rank(ids: Sequence[int], scores: Mapping[str, list[int]], tag: str) -> list[int]:
    """Sort equal-length scores by total wins, breaking ties by a seeded shuffle."""
    values = _checked(ids, scores)
    order = list(ids)
    random.Random(tag).shuffle(order)
    return sorted(order, key=lambda i: -sum(values[str(i)]))


def race(
    ids: Sequence[int],
    scores: Mapping[str, list[int]],
    tag: str,
    adaptive: bool,
    evaluate: Callable[[list[int], int, int], Mapping[str, list[int]]],
) -> dict:
    """Spend eight extra attempts on four contenders, retaining initial parent scores.

    evaluate receives IDs, the first new panel offset, and a panel count. Every
    contender in a call uses those same new panels. Fixed allocation gives all
    four two attempts. Adaptive allocation gives four one attempt each, then the
    two leaders two more. Only contenders with equal score counts are ranked.

    The returned scores and ranked describe the original two-list evaluation.
    Each stage records only its new scores, plus the ranking after pooling all
    scores seen for its entrants. Tags end in -initial and -retest-{offset}.
    """
    if len(ids) != WIDTH or type(adaptive) is not bool:
        raise ValueError("Expected sixteen entrants and a boolean allocation rule")
    original = _checked(ids, scores, 2, exact=True)
    ordered = rank(ids, original, tag + "-initial")
    cumulative = {key: values.copy() for key, values in original.items()}
    stages = []

    def retest(entrants, offset, count):
        values = _checked(entrants, evaluate(entrants.copy(), offset, count), count, exact=True)
        for i in entrants:
            cumulative[str(i)].extend(values[str(i)])
        ranked = rank(entrants, cumulative, f"{tag}-retest-{offset}")
        stages.append(
            dict(ids=entrants.copy(), scores=values, ranked=ranked, offset=offset, count=count)
        )
        return ranked

    final = retest(ordered[:4], 0, 1 if adaptive else 2)
    if adaptive:
        final = retest(final[:2], 1, 2)
    return dict(ids=list(ids), scores=original, winner=final[0], ranked=ordered, stages=stages)


def nominees(rounds: Sequence[dict]) -> list[int]:
    """Keep distinct round winners, then fill four places from original rankings.

    Winners keep chronological order. To fill a place, inspect rank one in the
    latest round first, then earlier rounds, followed by rank two and so on.
    Candidate IDs identify builds across rounds, so repeated IDs get one place.
    """
    if not 1 <= len(rounds) <= 4:
        raise ValueError("Expected one to four rounds")
    for r in rounds:
        _checked(r["ids"], r["scores"], 2, exact=True)
        if (
            len(r["ids"]) != WIDTH
            or len(r["ranked"]) != WIDTH
            or any(type(i) is not int for i in r["ranked"])
            or set(r["ranked"]) != set(r["ids"])
            or type(r["winner"]) is not int
            or r["winner"] not in r["ids"]
        ):
            raise ValueError("Round winner or ranking does not match its entrants")
    selected = list(dict.fromkeys(r["winner"] for r in rounds))
    if len(selected) == 4:
        return selected
    for place in range(WIDTH):
        for r in reversed(rounds):
            i = r["ranked"][place]
            if i not in selected:
                selected.append(i)
            if len(selected) == 4:
                return selected
    raise ValueError("Fewer than four distinct nominees")
