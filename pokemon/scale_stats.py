"""P11 game-weighted paired statistics with opponent-trio cluster resampling."""

import numpy as np

CONDITIONS = ("selected", "damage", "iv0", "iv1", "iv2", "iv3", "iv4")


def _trio(team):
    if len(team) != 4 or len({gene[0] for gene in team[:3]}) != 3:
        raise ValueError("Expected three distinct opponent species and a player")
    return tuple(sorted(gene[0] for gene in team[:3]))


def paired_interval(wins, groups, resamples=10000, seed=0):
    """Resample paired search seeds and whole opponent trios, retaining game weights.

    wins has shape (seeds, arms, games). Each sampled trio contributes all its
    observed games each time it is drawn. The ratio denominator is recomputed
    for every draw, so unequal opponent counts retain their original weights.
    """
    wins = np.asarray(wins)
    groups = np.asarray(groups)
    if wins.ndim != 3 or wins.shape[1] != 2 or wins.shape[2] != len(groups):
        raise ValueError("Expected paired seed-by-arm game observations")
    if not wins.shape[0] or not len(groups) or resamples < 1:
        raise ValueError("Empty bootstrap")
    _, inverse = np.unique(groups, return_inverse=True)
    clusters = int(inverse.max()) + 1
    counts = np.bincount(inverse, minlength=clusters)
    differences = wins[:, 0, :] - wins[:, 1, :]
    totals = np.array(
        [np.bincount(inverse, weights=row, minlength=clusters) for row in differences]
    )
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(resamples):
        selected_seeds = rng.integers(0, len(wins), len(wins))
        selected_groups = rng.integers(0, clusters, clusters)
        numerator = totals[selected_seeds][:, selected_groups].sum()
        denominator = len(wins) * counts[selected_groups].sum()
        samples.append(float(numerator / denominator))
    return np.percentile(samples, [2.5, 97.5]).tolist()


def summarize(rows, opponents):
    """Summarize a complete evaluation, including five crossed specimen draws."""
    if len(opponents) != 64:
        raise ValueError("P11 requires 64 held-out opponent builds")
    if not rows:
        raise ValueError("No evaluation rows")
    panel = rows[0]["panel"]
    if not panel or any(type(i) is not int or not 0 <= i < 64 for i in panel):
        raise ValueError("Invalid opponent panel")
    if len(panel) % 7:
        raise ValueError("Panel must contain complete seven-game blocks")
    species = [_trio(team) for team in opponents]
    ids = {key: i for i, key in enumerate(sorted(set(species)))}
    groups = [ids[species[i]] for i in panel]
    observed = {}
    for row in rows:
        key = row["seed"], row["condition"]
        if type(key[0]) is not int or key[0] < 1 or key[1] not in CONDITIONS:
            raise ValueError("Unknown seed or condition")
        if key in observed:
            raise ValueError("Duplicate evaluation row")
        if row["panel"] != panel:
            raise ValueError("Conditions must share the ordered panel")
        values = row["wins"]
        if len(values) != 2 or any(len(v) != len(panel) for v in values):
            raise ValueError("Incomplete paired wins")
        if any(type(v) not in (int, bool) or v not in (0, 1) for a in values for v in a):
            raise ValueError("Wins must be binary")
        observed[key] = values
    seeds = sorted({s for s, _ in observed})
    if seeds != list(range(1, len(seeds) + 1)):
        raise ValueError("Search seeds must start at one without gaps")
    if set(observed) != {(s, c) for s in seeds for c in CONDITIONS}:
        raise ValueError("Missing seed-condition evaluations")
    conditions = {}
    tensors = {}
    for condition in CONDITIONS:
        values = np.array([observed[s, condition] for s in seeds], dtype=np.int64)
        tensors[condition] = values
        rates = values.mean(axis=2)
        per_seed = values.sum(axis=2)
        blocks = values.reshape(len(seeds), 2, -1, 7).sum(axis=3)
        differences = rates[:, 0] - rates[:, 1]
        conditions[condition] = dict(
            wins=per_seed.sum(axis=0).tolist(),
            rates=rates.mean(axis=0).tolist(),
            per_seed_wins=per_seed.tolist(),
            per_seed_rates=rates.tolist(),
            per_seed_difference=differences.tolist(),
            range_by_arm=np.stack((rates.min(axis=0), rates.max(axis=0))).T.tolist(),
            perfect_blocks=(blocks == 7).sum(axis=(0, 2)).tolist(),
            perfect_blocks_per_seed=(blocks == 7).sum(axis=2).tolist(),
            difference=float(differences.mean()),
        )
    independent = np.stack([tensors[c] for c in CONDITIONS[2:]])
    iv_rates = independent.mean(axis=3)
    baseline = tensors["selected"].mean(axis=2)
    return dict(
        seeds=seeds,
        games_per_row=len(panel),
        total_evaluation_games=len(rows) * 2 * len(panel),
        distinct_opponent_builds=len(set(panel)),
        distinct_opponent_trios=len(set(groups)),
        conditions=conditions,
        primary=dict(
            comparison="selected evolution minus control",
            difference=conditions["selected"]["difference"],
            interval=paired_interval(tensors["selected"], groups),
            resamples=10000,
            bootstrap_seed=0,
            units="win fraction",
            weighting="equal games",
            clusters="paired search seeds and unordered opponent species trios",
        ),
        iv_sensitivity=dict(
            draws=5,
            rates_by_draw=iv_rates.mean(axis=1).tolist(),
            mean_rates=iv_rates.mean(axis=(0, 1)).tolist(),
            per_seed_ranges=np.stack((iv_rates.min(axis=0), iv_rates.max(axis=0)), axis=2).tolist(),
            paired_change_from_original=(iv_rates - baseline).mean(axis=(0, 1)).tolist(),
            limitation="Five IV draws hold nature, ability, opponents and battle seeds fixed.",
        ),
    )
