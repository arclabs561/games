"""Exploratory matched sign tests and family-wide cycle screening for P48."""

from itertools import combinations
from math import comb

from pokemon.p48 import point


def sign_test(positive, negative):
    """Two-sided exact binomial test conditional on nonzero paired signs."""
    if any(type(n) is not int or n < 0 for n in (positive, negative)):
        raise ValueError("Expected nonnegative sign counts")
    n = positive + negative
    return min(1.0, 2 * sum(comb(n, j) for j in range(min(positive, negative) + 1)) / 2**n)


def summary(generations):
    """Require all four generations and all 420 pairs before Holm correction.

    Each independent seed contributes one side-balanced difference. Under the
    conditional sign null, positive and negative differences have equal chance.
    Tied differences carry no sign. Capped repetitions are excluded from the
    inferential calculation, with their count reported. Draws receive half credit.
    Holm controls family-wise errors under valid marginal tests without assuming
    independent pairs. Selection, misspecified opponents and simulator errors
    remain outside this post-hoc diagnostic.
    """
    if sorted(g["generation"] for g in generations) != [1, 2, 3, 4]:
        raise ValueError("Expected four generations")
    edges: list[dict] = []
    raw = {}
    for g in generations:
        gen = g["generation"]
        expected = set(combinations(range(15), 2))
        seen = set()
        raw[gen] = set()
        for pair in g["pairs"]:
            a, b = pair["a"], pair["b"]
            if (a, b) not in expected or (a, b) in seen:
                raise ValueError("Missing or repeated pair")
            seen.add((a, b))
            if len(pair["first"]) != 16 or len(pair["second"]) != 16:
                raise ValueError("Expected sixteen paired seeds")
            signs = []
            scores = []
            excluded = 0
            for left, right in zip(pair["first"], pair["second"], strict=True):
                if any(
                    r["winner"] not in ("p1", "p2", "") or r["cap"] not in (0, 1)
                    for r in (left, right)
                ):
                    raise ValueError("Invalid battle outcome")
                difference = point(left) - point(right)
                scores.append(difference)
                if left["cap"] or right["cap"]:
                    excluded += 1
                else:
                    signs.append((difference > 0) - (difference < 0))
            positive, negative = signs.count(1), signs.count(-1)
            direction = (a, b) if sum(scores) > 0 else (b, a) if sum(scores) < 0 else None
            if direction:
                raw[gen].add(direction)
            edges.append(
                dict(
                    generation=gen,
                    a=a,
                    b=b,
                    positive=positive,
                    negative=negative,
                    tied=signs.count(0),
                    excluded_caps=excluded,
                    p=sign_test(positive, negative),
                    direction=list(direction) if direction else None,
                )
            )
        if seen != expected:
            raise ValueError("Incomplete pair family")
    previous = 0.0
    accepted = {g: set() for g in range(1, 5)}
    for rank, edge in enumerate(sorted(edges, key=lambda r: r["p"])):
        previous = min(1.0, max(previous, (420 - rank) * edge["p"]))
        edge["holm"] = previous
        edge["supported"] = previous < 0.05 and edge["direction"] is not None
        if edge["supported"]:
            # Require agreement between the mean-score and sign directions.
            sign_direction = (
                [edge["a"], edge["b"]]
                if edge["positive"] > edge["negative"]
                else [edge["b"], edge["a"]]
            )
            edge["supported"] = sign_direction == edge["direction"]
            if edge["supported"]:
                accepted[edge["generation"]].add(tuple(sign_direction))

    def cycles(edge_set):
        return [
            list(t)
            for a, b, c in combinations(range(15), 3)
            for t in ((a, b, c), (a, c, b))
            if all(e in edge_set for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])))
        ]

    return dict(
        family=420,
        edges=edges,
        generations=[
            dict(
                generation=g,
                raw_cycles=cycles(raw[g]),
                corrected_cycles=cycles(accepted[g]),
                supported_edges=len(accepted[g]),
            )
            for g in range(1, 5)
        ],
        interpretation="Post-hoc conditional sign tests across 420 pairs. Caps excluded from tests. A cycle requires three supported edges. Absence of supported cycles does not establish transitivity.",
    )
