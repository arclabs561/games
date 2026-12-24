"""Analyze the effect of choosing an order for the frozen P81 finalists."""

import numpy as np

TEAMS = 129
LISTS = 1024


def summarize(scores, picks):
    """Compare frozen orders with order zero, averaging trios within each sequence.

    Rows are 6 * trio + permutation, with identity permutation zero.
    The last trio is a reference and is excluded from the primary contrast.
    """
    if (
        not isinstance(picks, list)
        or len(picks) != TEAMS - 1
        or any(type(k) is not int or not 0 <= k < 6 for k in picks)
    ):
        raise ValueError("Expected 128 frozen permutation indices in 0–5")
    if (
        not isinstance(scores, list)
        or len(scores) != TEAMS * 6
        or any(
            not isinstance(row, list)
            or len(row) != LISTS
            or any(type(x) is not int or not 0 <= x <= 70 for x in row)
            for row in scores
        )
    ):
        raise ValueError("Expected 774 by 1024 integer streaks in 0–70")
    matrix = np.asarray(scores, dtype=np.int64).reshape(TEAMS, 6, LISTS)
    selected = matrix[np.arange(TEAMS - 1), picks]
    differences = selected - matrix[:-1, 0]
    # Integer sequence totals avoid rounding in the sign test.
    totals = differences.sum(axis=0)
    sequence_means = totals / (TEAMS - 1)
    mean = float(sequence_means.mean())
    rng = np.random.default_rng(81)
    draws = np.empty(10000)
    for start in range(0, len(draws), 100):
        indices = rng.integers(0, LISTS, (100, LISTS))
        draws[start : start + 100] = sequence_means[indices].mean(axis=1)
    interval = np.quantile(draws, [0.025, 0.975]).tolist()
    null_rng = np.random.default_rng(81)
    extreme = 0
    observed = abs(int(totals.sum()))
    for _ in range(100):
        signs = null_rng.choice([-1, 1], (1000, LISTS))
        extreme += int((abs(signs @ totals) >= observed).sum())
    p = (extreme + 1) / 100001
    return dict(
        primary=dict(
            mean=mean,
            interval=interval,
            p=p,
            middle=float(np.sort(sequence_means)[LISTS // 4 : 3 * LISTS // 4].mean()),
            advance=bool(mean > 1 and interval[0] > 0 and p < 0.05),
            longer=int((sequence_means > 0).sum()),
            equal=int((sequence_means == 0).sum()),
            shorter=int((sequence_means < 0).sum()),
        ),
        trios=TEAMS - 1,
        reference_trios=1,
        orders=6,
        lists=LISTS,
        changed_orders=sum(k != 0 for k in picks),
        selected_mean=float(selected.mean()),
        original_mean=float(matrix[:-1, 0].mean()),
        per_trio=[
            dict(
                index=i,
                selected_order=picks[i] if i < TEAMS - 1 else None,
                orders=[
                    dict(
                        order=k,
                        mean=float(matrix[i, k].mean()),
                        silver=int((matrix[i, k] >= 35).sum()),
                        gold=int((matrix[i, k] >= 70).sum()),
                    )
                    for k in range(6)
                ],
            )
            for i in range(TEAMS)
        ],
    )
