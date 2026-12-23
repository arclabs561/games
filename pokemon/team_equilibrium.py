"""Exact guarantees on the finite side-balanced P48 matrices, conditional on observations."""

from fractions import Fraction

from pokemon.cycle_uncertainty import summary
from pokemon.equilibrium import exact_equilibrium, is_equilibrium, payoffs_against_columns
from pokemon.frontier_examples import read
from pokemon.overnight import HERE, atomic
from pokemon.p48 import point


def certificate(matrix):
    half = Fraction(1, 2)
    n = len(matrix)
    if n < 2 or any(len(row) != n for row in matrix):
        raise ValueError("Expected square tournament")
    g = [[Fraction(p) - half for p in row] for row in matrix]
    if any(abs(g[i][j]) > half or g[i][j] != -g[j][i] for i in range(n) for j in range(n)):
        raise ValueError("Check swapped sides and draw scoring")
    x, _, v = exact_equilibrium(g)
    if v != 0 or not is_equilibrium(g, x, x, Fraction(0)):
        raise ValueError("Invalid saddle point")
    average = [sum(row, Fraction(0)) / (n - 1) for row in g]
    leader = average.index(max(average))
    counter = min((j for j in range(n) if j != leader), key=lambda j: g[leader][j])
    # Orthogonal projection onto a scalar difference model on the complete graph.
    strength = [sum(row, Fraction(0)) / n for row in g]
    residual = [[g[i][j] - strength[i] + strength[j] for j in range(n)] for i in range(n)]
    if any(sum(row) != 0 for row in residual):
        raise ValueError("Unbalanced residual")
    total = sum(x * x for row in g for x in row)
    unexplained = sum(x * x for row in residual for x in row)
    return dict(
        leader=leader,
        counter=counter,
        average=float(half + average[leader]),
        worst=float(half + g[leader][counter]),
        weights=[str(weight) for weight in x],
        minimum=str(half + min(payoffs_against_columns(g, x))),
        residual_fraction=float(unexplained / total) if total else None,
    )


def crosscheck(game):
    """Fit on eight paired seeds and score against every column on the other eight."""
    halves = [[[0.5] * 15 for _ in range(15)] for _ in range(2)]
    for pair in game["pairs"]:
        a, b = pair["a"], pair["b"]
        draws = [
            (point(x) + 1 - point(y)) / 2
            for x, y in zip(pair["first"], pair["second"], strict=True)
        ]
        if len(draws) != 16:
            raise ValueError("Missing paired seeds")
        for matrix, values in zip(halves, [draws[:8], draws[8:]], strict=True):
            matrix[a][b] = sum(values) / 8
            matrix[b][a] = 1 - matrix[a][b]
    checks = []
    for train, test in (halves, halves[::-1]):
        c = certificate(train)
        weights = [Fraction(x) for x in c["weights"]]
        held = [[Fraction(p) for p in row] for row in test]
        values = payoffs_against_columns(held, weights)
        checks.append(
            dict(
                mixture=float(min(values)),
                leader=float(min(held[c["leader"]])),
                counter=values.index(min(values)),
                weights=c["weights"],
            )
        )
    return checks


def results():
    games = read("p48")["generations"]
    checks = summary(games)["generations"]
    return [
        dict(**certificate(g["matrix"]), **c, halves=crosscheck(g))
        for g, c in zip(games, checks, strict=True)
    ]


if __name__ == "__main__":
    atomic(HERE / "results/team-equilibrium.json", results())
