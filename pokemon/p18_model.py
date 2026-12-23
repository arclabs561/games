"""Sparse interaction screening with a diagonal Gaussian posterior approximation.

Win targets use a Gaussian working likelihood of variance one. The uncertainty
is epistemic under a diagonal precision approximation, not a calibrated win
probability interval. Pair coefficients are conditional associations.
"""

import json
from collections import defaultdict
from itertools import combinations

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge


def token(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def features(team, program=(), opponent=()):
    result = {"bias": 1.0}
    names = [m["species"] for m in team]
    for i, mon in enumerate(team):
        n = mon["species"]
        for field in ("species", "item", "nature", "ability", "level"):
            result["add/" + token([n, field, mon.get(field)])] = 1.0
        for move in mon.get("moves", []):
            result["add/" + token([n, "move", move])] = 1.0
        for stat, value in mon.get("evs", {}).items():
            result["add/" + token([n, "ev", stat])] = value / 252
        for stat, value in mon.get("ivs", {}).items():
            result["add/" + token([n, "iv", stat])] = value / 31
        result["order/" + token([i, n])] = 1.0
    for a, b in combinations(names, 2):
        result["pair/" + token(sorted([a, b]))] = 1.0
    result["triple/" + token(sorted(names))] = 1.0
    result["player/" + token(program)] = 1.0
    for foe in opponent:
        n = foe["species"]
        result["opponent/" + n] = 1.0
        for own in names:
            result["match/" + token([own, n])] = 1.0
    return result


class Model:
    def __init__(self):
        self.coefficients = {}
        self.variances = {}
        self.prior_precision = 4.0

    def fit(self, observations):
        self.coefficients = {}
        self.variances = {}
        if not observations:
            return self
        rows = [features(t, p, o) for t, p, o, _ in observations]
        y = np.asarray([w for _, _, _, w in observations], dtype=float)
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Expected binary first-panel outcomes")
        vectorizer = DictVectorizer()
        x = vectorizer.fit_transform(rows)
        model = Ridge(alpha=self.prior_precision, fit_intercept=False, solver="lsqr")
        # A fixed 0.5 prior mean remains defined for unseen features.
        model.fit(x, y - 0.5)
        diagonal = np.asarray(x.multiply(x).sum(axis=0)).ravel()
        keys = vectorizer.get_feature_names_out()
        self.coefficients = dict(zip(keys, model.coef_, strict=True))
        self.variances = dict(zip(keys, 1 / (self.prior_precision + diagonal), strict=True))
        return self

    def _average(self, team, program, opponents):
        rows = [features(team, program, o) for o in opponents] or [features(team, program)]
        result = defaultdict(float)
        for row in rows:
            for key, value in row.items():
                result[key] += value / len(rows)
        return result

    def score(self, candidates, opponents):
        result = []
        for team, program in candidates:
            row = self._average(team, program, opponents)
            mean = 0.5 + sum(v * self.coefficients.get(k, 0) for k, v in row.items())
            variance = sum(
                v * v * self.variances.get(k, 1 / self.prior_precision) for k, v in row.items()
            )
            result.append((float(np.clip(mean, 0, 1)), float(variance**0.5)))
        return result

    def links(self, team):
        pairs = list(combinations(range(len(team)), 2))
        if not pairs:
            raise ValueError("Linkage needs at least two members")
        return max(
            pairs,
            key=lambda ij: self.coefficients.get(
                "pair/" + token(sorted(team[i]["species"] for i in ij)), 0
            ),
        )

    def explain(self, team, program, opponents):
        parts = defaultdict(float)
        row = self._average(team, program, opponents)
        for key, value in row.items():
            group = {"add": "additive"}.get(key.split("/")[0], key.split("/")[0])
            parts[group] += value * self.coefficients.get(key, 0)
        for key in ("additive", "pair", "triple"):
            parts.setdefault(key, 0.0)
        mean, uncertainty = self.score([(team, program)], opponents)[0]
        return dict(
            parts=dict(parts),
            additive=parts["additive"],
            pair=parts["pair"],
            triple=parts["triple"],
            prior_mean=0.5,
            raw_mean=0.5 + sum(parts.values()),
            mean=mean,
            uncertainty=uncertainty,
            uncertainty_method="diagonal Gaussian precision, variance-one working likelihood",
            linkage=list(self.links(team)),
        )
