"""Learn eight-dimensional performance representations with held-out families."""

import argparse
import json
import signal
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from pokemon.overnight import HERE, atomic, revision
from pokemon.p24 import key


def features(team):
    out = Counter()
    for slot, m in enumerate(team):
        out["species=" + m["species"]] += 1
        out[f"slot{slot}=" + m["species"]] += 1
        for name in ("nature", "ability", "item"):
            out[f"{slot}:{name}=" + m[name]] += 1
        for move in m["moves"]:
            out[f"{slot}:move=" + move] += 1
        for kind, div in [("ivs", 8), ("evs", 64)]:
            for stat, value in m[kind].items():
                out[f"{slot}:{kind}:{stat}={value // div}"] += 1
    return dict(out)


def load(folder):
    data = json.loads((HERE / "results/p31.json").read_bytes())
    records = {}
    for r in data["rows"][:-1]:
        teams = json.loads((folder / f"pool-{r['seed']}.json").read_bytes())
        for i, score in zip(r["seen"], r["scores"], strict=True):
            t = teams[i]
            identity = (r["seed"], key(t))
            row = dict(
                seed=r["seed"], team=t, score=score, family=tuple(sorted(m["species"] for m in t))
            )
            if identity in records and records[identity] != row:
                raise ValueError("Disagreeing repeated scores")
            records[identity] = row
    return list(records.values())


def fit(x, y):
    ridge = Ridge(alpha=10, solver="lsqr").fit(x, y)
    target = (y[:, None] >= np.arange(0, 64, 4)).astype(float)
    mapper = Ridge(alpha=10, solver="lsqr").fit(x, target)
    _, _, right = np.linalg.svd(mapper.coef_, full_matrices=False)
    projection = right[:8].T
    regressor = Ridge(alpha=10, solver="lsqr").fit(x @ projection, y)
    return ridge, projection, regressor


def nearest(names, values):
    values = np.array(values)
    norms = np.linalg.norm(values, axis=1)
    cosine = (values @ values.T) / np.maximum(norms[:, None] * norms[None, :], 1e-12)
    np.fill_diagonal(cosine, -np.inf)
    return [
        dict(
            name=n,
            neighbors=[
                dict(name=names[j], cosine=float(cosine[i, j]))
                for j in np.argsort(-cosine[i])[: min(5, len(names) - 1)]
            ],
        )
        for i, n in enumerate(names)
    ]


def run(folder):
    rows = load(folder)
    folds = []
    errors = {k: [] for k in ("mean", "ridge", "embedding")}
    for fold in range(5):
        test = [r for r in rows if r["seed"] % 5 == fold]
        families = {r["family"] for r in test}
        train = [r for r in rows if r["seed"] % 5 != fold and r["family"] not in families]
        vec = DictVectorizer()
        x = vec.fit_transform([features(r["team"]) for r in train])
        xt = vec.transform([features(r["team"]) for r in test])
        y = np.array([r["score"] for r in train])
        yt = np.array([r["score"] for r in test])
        ridge, projection, regressor = fit(x, y)
        predictions = [
            np.full(len(test), y.mean()),
            ridge.predict(xt),
            regressor.predict(xt @ projection),
        ]
        scores = {}
        for name, prediction in zip(errors, predictions, strict=True):
            residual = prediction - yt
            errors[name].extend(residual.tolist())
            scores[name] = float(np.sqrt(np.mean(residual**2)))
        folds.append(dict(fold=fold, train=len(train), test=len(test), rmse=scores))
    vec = DictVectorizer()
    x = vec.fit_transform([features(r["team"]) for r in rows])
    y = np.array([r["score"] for r in rows])
    _, projection, regressor = fit(x, y)
    names = vec.get_feature_names_out().tolist()
    species = [(i, n.split("=", 1)[1]) for i, n in enumerate(names) if n.startswith("species=")]
    representatives = {key(r["team"]): r["team"] for r in rows}
    teams = list(representatives.values())
    builds = {key([m]): m for t in teams for m in t}
    members = list(builds.values())
    z = vec.transform([features(t) for t in teams]) @ projection
    bz = vec.transform([features([m]) for m in members]) @ projection
    result = dict(
        revision=revision(HERE),
        records=len(rows),
        families=len({r["family"] for r in rows}),
        folds=folds,
        errors={
            k: dict(rmse=float(np.sqrt(np.mean(np.square(v)))), mae=float(np.mean(np.abs(v))))
            for k, v in errors.items()
        },
        species=nearest([n for _, n in species], [projection[i] for i, _ in species]),
        vocabulary=names,
        projection=projection.tolist(),
        coefficients=regressor.coef_.tolist(),
        intercept=float(regressor.intercept_),
        trios=[dict(team=t, vector=v.tolist()) for t, v in zip(teams, z, strict=True)],
        builds=[dict(pokemon=m, vector=v.tolist()) for m, v in zip(members, bz, strict=True)],
    )
    atomic(HERE / "results/p33.json", result)
    print(json.dumps({k: result[k] for k in ("records", "families", "errors")}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)

    def stop(*_):
        raise TimeoutError("P33 deadline")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(180)
    run(cli.parse_args().folder)
