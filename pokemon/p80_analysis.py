"""Analyze the frozen P80 candidate against its independently fixed reference."""

import numpy as np

from pokemon.p78_analysis import wilson

TEAMS = 129
LISTS = 1024


def summarize(teams, scores):
    """Return descriptive ranks and the single preregistered paired comparison.

    Rows retain frozen selection order, with the reference in the last row.
    Columns must be the same trainer sequences for every row.
    """
    if not isinstance(teams, list) or len(teams) != TEAMS:
        raise ValueError("Expected 129 frozen teams")
    for team in teams:
        if (
            not isinstance(team, list)
            or len(team) != 3
            or any(
                not isinstance(mon, dict)
                or not isinstance(mon.get("species"), str)
                or not mon["species"]
                for mon in team
            )
            or len({mon["species"] for mon in team}) != 3
        ):
            raise ValueError("Expected three distinct named species per team")
    if (
        not isinstance(scores, list)
        or len(scores) != TEAMS
        or any(
            not isinstance(row, list)
            or len(row) != LISTS
            or any(type(x) is not int or not 0 <= x <= 70 for x in row)
            for row in scores
        )
    ):
        raise ValueError("Expected 129 by 1024 integer streaks in 0–70")
    matrix = np.asarray(scores, dtype=np.int64)
    difference = matrix[0] - matrix[-1]
    mean = float(difference.mean())
    rng = np.random.default_rng(80)
    draws = np.empty(10000)
    for start in range(0, len(draws), 100):
        indices = rng.integers(0, LISTS, (100, LISTS))
        draws[start : start + 100] = difference[indices].mean(axis=1)
    interval = np.quantile(draws, [0.025, 0.975]).tolist()
    null_rng = np.random.default_rng(80)
    extreme = 0
    observed = abs(int(difference.sum()))
    for _ in range(100):
        signs = null_rng.choice([-1, 1], (1000, LISTS))
        extreme += int((abs(signs @ difference) >= observed).sum())
    p = (extreme + 1) / 100001
    means = matrix.mean(axis=1)
    ranked = []
    for index in sorted(range(TEAMS), key=lambda i: (-means[i], i)):
        row = matrix[index]
        ranked.append(
            dict(
                index=index,
                reference=index == TEAMS - 1,
                primary_candidate=index == 0,
                rank=1 + int((means > means[index]).sum()),
                names=[mon["species"] for mon in teams[index]],
                mean=float(means[index]),
                silver=wilson(int((row >= 35).sum()), LISTS),
                gold=wilson(int((row >= 70).sum()), LISTS),
            )
        )
    return dict(
        primary=dict(
            candidate_index=0,
            reference_index=TEAMS - 1,
            mean=mean,
            interval=interval,
            p=p,
            middle=float(np.sort(difference)[LISTS // 4 : 3 * LISTS // 4].mean()),
            advance=bool(mean > 1 and interval[0] > 0 and p < 0.05),
            longer=int((difference > 0).sum()),
            equal=int((difference == 0).sum()),
            shorter=int((difference < 0).sum()),
        ),
        ranked=ranked,
        teams=TEAMS,
        lists=LISTS,
    )
