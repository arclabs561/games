"""Predict unseen-bank confirmation scores using ranking-only labels."""

import hashlib
import json
import signal
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from pokemon.overnight import revision
from pokemon.p33 import features

HERE = Path(__file__).parent
POINTS = {"W": 1.0, "L": 0.0, "D": 0.5, "C": 0.5}
NAMES = ("constant", "ridge", "forest")


def score(s):
    if not isinstance(s, str) or len(s) != 64 or not set(s) <= POINTS.keys():
        raise ValueError("Expected64 valid battle outcomes")
    return sum(POINTS[x] for x in s) / 64


def family(row):
    return tuple(sorted(m["species"] for m in row["team"]))


def partition(rows, bank):
    test = [i for i, r in enumerate(rows) if r["bank"] == bank]
    excluded = {family(rows[i]) for i in test}
    train = [i for i, r in enumerate(rows) if r["bank"] != bank and family(r) not in excluded]
    if not train or len(test) != 30:
        raise ValueError("Insufficient training or test rows")
    return train, test


def metrics(predicted, observed):
    p = np.asarray(predicted, dtype=float)
    y = np.asarray(observed, dtype=float)
    diff = p - y
    spread = float(np.std(y, ddof=1))
    return dict(
        mae=float(np.abs(diff).mean()),
        rmse=float(np.sqrt(np.mean(diff**2))),
        bias=float(diff.mean()),
        predicted_sd=float(np.std(p, ddof=1)),
        observed_sd=spread,
        spread_ratio=float(np.std(p, ddof=1) / spread) if spread else None,
    )


def analyze(data):
    rows = data["rows"]
    if (
        len(rows) != 240
        or len({r["i"] for r in rows}) != 240
        or len({r["bank"] for r in rows}) != 8
    ):
        raise ValueError("Expected240 teams across8 banks")
    banks = sorted({r["bank"] for r in rows})
    records = [
        features([dict(m, nature=m.get("nature") or "Hardy") for m in r["team"]]) for r in rows
    ]
    train_scores = np.array([score(r["scores"]["guided"]["rank"]) for r in rows])
    test_scores = np.array([score(r["scores"]["guided"]["test"]) for r in rows])
    predictions = {k: np.zeros(240) for k in NAMES}
    reports = {k: [] for k in NAMES}
    thirds = {k: [[], [], []] for k in NAMES}
    for bank in banks:
        train, test = partition(rows, bank)
        vectorizer = DictVectorizer()
        x = vectorizer.fit_transform([records[i] for i in train])
        z = vectorizer.transform([records[i] for i in test])
        y = train_scores[train]
        models = {
            "ridge": Ridge(alpha=10, solver="lsqr"),
            "forest": RandomForestRegressor(
                n_estimators=200, min_samples_leaf=8, random_state=68, n_jobs=1
            ),
        }
        raw = {"constant": np.full(len(test), y.mean())}
        raw.update({k: model.fit(x, y).predict(z) for k, model in models.items()})
        for name, values in raw.items():
            pred = np.clip(values, 0, 1)
            predictions[name][test] = pred
            reports[name].append(
                dict(
                    bank=bank,
                    ntrain=len(train),
                    excluded=210 - len(train),
                    features=len(vectorizer.feature_names_),
                    clipped=int(((values < 0) | (values > 1)).sum()),
                    **metrics(pred, test_scores[test]),
                )
            )
            ordered = sorted(test, key=lambda i: (predictions[name][i], rows[i]["i"]))
            for j in range(3):
                thirds[name][j].extend(ordered[j * 10 : j * 10 + 10])
    result = {}
    for name, values in predictions.items():
        result[name] = dict(
            **metrics(values, test_scores),
            folds=reports[name],
            thirds=[
                dict(
                    n=len(ids),
                    predicted=float(values[ids].mean()),
                    observed=float(test_scores[ids].mean()),
                )
                for ids in thirds[name]
            ],
        )
    return dict(
        rows=[
            dict(
                i=r["i"],
                bank=r["bank"],
                rank=float(train_scores[i]),
                test=float(test_scores[i]),
                predictions={k: float(v[i]) for k, v in predictions.items()},
            )
            for i, r in enumerate(rows)
        ],
        models=result,
        notes=[
            "Models fit only ranking outcomes from other banks, excluding any overlapping unordered species trios.",
            "Confirmation outcomes assess predictions; they never enter fitting, vocabulary construction or ordering into thirds.",
            "Eight folds share training rows and opponents. No independence-based significance or calibration guarantee.",
            "Ridge and forest parameters were fixed before fitting. All models share the same sparse feature encoding.",
            "The constant predicts the training mean for each bank. Its thirds are arbitrary identifier order.",
            "Observed spread includes battle noise. A small predicted/observed spread ratio alone does not prove underfitting.",
        ],
    )


def report():
    source = HERE / "results/p66.json"
    result = analyze(json.loads(source.read_bytes()))
    return dict(
        revision=revision(HERE),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        **result,
    )


if __name__ == "__main__":
    signal.alarm(120)
    (HERE / "results/p68.json").write_text(json.dumps(report(), indent=2) + "\n")
