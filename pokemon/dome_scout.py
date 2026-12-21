"""Screen untested trios with grouped predictions on the selection archive."""

import argparse
import json
import signal
from itertools import permutations
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from pokemon.dome import revision
from pokemon.dome_ea import recorded

HERE = Path(__file__).parent


def observations(d):
    n = len(d["train"])
    rows = {}
    for row, batch in zip(d["candidates"], d["records"][: len(d["candidates"])], strict=True):
        for i in (0, 1):
            key = (i, tuple(row["team"][3 * i : 3 * i + 3]))
            wins = tuple(x["win"] for x in batch[i * n : (i + 1) * n])
            if len(wins) != n or rows.setdefault(key, wins) != wins:
                raise ValueError("Missing or inconsistent observations")
    return rows


def features(d, keys):
    names = list(d["sets"])
    coverage = {
        n: np.mean(
            [
                max(m["scores"][foe] for m in d["details"][n]["moves"])
                for opponents in d["train"]
                for foe in opponents
            ]
        )
        / 100
        for n in names
    }
    return np.array(
        [
            [slot]
            + [int(n in trio) for n in names]
            + [int(n == s) for s in trio for n in names]
            + [coverage[n] for n in trio]
            for slot, trio in keys
        ]
    )


def forest(seed):
    return ExtraTreesRegressor(n_estimators=128, min_samples_leaf=2, n_jobs=1, random_state=seed)


def evaluate(d):
    rows = observations(d)
    x = features(d, rows)
    y = np.array([sum(w) for w in rows.values()])
    groups = ["/".join(sorted(t)) for _, t in rows]
    folds = list(GroupKFold(5).split(x, y, groups))
    errors = {}
    for name, model in [("mean", None), ("ridge", Ridge(alpha=1))] + [
        (f"trees-{i}", forest(i)) for i in range(1, 6)
    ]:
        residuals = np.zeros(len(y))
        by_fold = []
        for train, valid in folds:
            pred = (
                y[train].mean()
                if model is None
                else model.fit(x[train], y[train]).predict(x[valid])
            )
            residuals[valid] = abs(pred - y[valid])
            by_fold.append(float(residuals[valid].mean()))
        errors[name] = dict(mae=float(residuals.mean()), folds=by_fold)
    pair = recorded(d)["ties"][0]
    suggestions = []
    for slot in (0, 1):
        # Hold the other entry fixed. Require an unseen species triple and one replacement.
        options = [
            (slot, t)
            for t in permutations(d["sets"], 3)
            if set(t).isdisjoint(pair[1 - slot])
            and "/".join(sorted(t)) not in groups
            and sum(a != b for a, b in zip(t, pair[slot], strict=True)) == 1
        ]
        if not options:
            continue
        xf = features(d, options)
        preds = np.array(
            [tree.predict(xf) for i in range(1, 6) for tree in forest(i).fit(x, y).estimators_]
        )
        means, spread = preds.mean(axis=0), preds.std(axis=0)
        first = int(means.argmax())
        for goal, index in [
            ("predicted", first),
            (
                "disagreement",
                max(
                    (k for k in range(len(options)) if k != first),
                    key=lambda k: spread[k],
                    default=None,
                ),
            ),
        ]:
            if index is not None:
                suggestions.append(
                    dict(
                        slot=slot,
                        goal=goal,
                        trio=options[index][1],
                        prediction=float(means[index]),
                        tree_sd=float(spread[index]),
                    )
                )
    return dict(
        rows=len(y),
        groups=len(set(groups)),
        errors=errors,
        fold_indices=[v.tolist() for _, v in folds],
        suggestions=suggestions,
        source=d["revision"],
        revision=revision(HERE),
        sklearn=sklearn.__version__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    signal.alarm(120)
    result = evaluate(json.loads((HERE / "results/dome.json").read_text()))
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
