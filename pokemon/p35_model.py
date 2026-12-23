"""Conditional win odds with separate low-rank teammate and matchup terms."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer

from pokemon.p33 import features

MODES = ("additive", "partners", "opponents", "both")


def member(mon, slot, types):
    values = features([mon])
    for t in types[mon["species"]]:
        values["type=" + t] = 1
    return {("lead/" if slot == 0 else "reserve/") + k: v for k, v in values.items()}


class Design:
    """Index unique teams once. Observations index both sides and the current round."""

    def __init__(self, own, foes, types, indices, vectorizer=None):
        records = [member(m, j, types) for t in [*own, *foes] for j, m in enumerate(t)]
        self.vec = vectorizer or DictVectorizer()
        x = (
            self.vec.transform(records)
            if vectorizer is not None
            else self.vec.fit_transform(records)
        )
        n = len(own)
        self.parts = [x[j : 3 * n : 3] for j in range(3)]
        self.a = sum(self.parts[1:], self.parts[0])
        self.b = x[3 * n :: 3] + x[3 * n + 1 :: 3] + x[3 * n + 2 :: 3]
        self.i, self.j, self.round = np.asarray(indices, dtype=int).T
        self.size = x.shape[1]

    def count(self, mode):
        return (
            10
            + 2 * self.size
            + 16 * self.size * ((mode in ("partners", "both")) + (mode in ("opponents", "both")))
        )

    def compute(self, w, mode, y=None):
        n = self.size
        left, right = w[10 : 10 + 2 * n].reshape(2, n)
        z = w[self.round] + (self.a @ left)[self.i] + (self.b @ right)[self.j]
        slots = iter(w[10 + 2 * n :].reshape(-1, 2, n, 8))
        partners = mode in ("partners", "both")
        opponents = mode in ("opponents", "both")
        if partners:
            u, v = next(slots)
            lead, first, last = self.parts
            # Lead with either reserve and a symmetric interaction between reserves.
            pairs = [(lead, first + last, 1.0), (first, last, 0.5), (last, first, 0.5)]
            terms = [(a, b, a @ u, b @ v, scale) for a, b, scale in pairs]
            z += sum(scale * (p * q).sum(axis=1) for _, _, p, q, scale in terms)[self.i]
        if opponents:
            c, d = next(slots)
            attack = self.a @ c
            defense = self.b @ d
            z += np.einsum("ij,ij->i", attack[self.i], defense[self.j])
        if y is None:
            return expit(z)
        e = expit(z) - y

        def collect(ids, weights, size):
            return np.bincount(ids, weights, minlength=size)

        own = collect(self.i, e, self.a.shape[0])
        other = collect(self.j, e, self.b.shape[0])
        grad = [collect(self.round, e, 10), self.a.T @ own, self.b.T @ other]
        if partners:
            grad.extend(
                [
                    sum(a.T @ (q * (scale * own[:, None])) for a, _, _, q, scale in terms),
                    sum(b.T @ (p * (scale * own[:, None])) for _, b, p, _, scale in terms),
                ]
            )
        if opponents:
            for x, ids, h in [(self.a, self.i, defense[self.j]), (self.b, self.j, attack[self.i])]:
                grad.append(
                    x.T @ np.column_stack([collect(ids, e * col, x.shape[0]) for col in h.T])
                )
        penalty = np.full_like(w, 10.0)
        penalty[:10] = 0.1
        penalty[10 + 2 * n :] = 250.0
        return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * np.dot(penalty * w, w), np.concatenate(
            [g.ravel() for g in grad]
        ) + penalty * w


def fit(data, y, mode, seed, base):
    w = np.random.default_rng(seed).normal(0, 0.008, data.count(mode))
    w[: len(base)] = base
    result = minimize(
        data.compute, w, args=(mode, y), method="L-BFGS-B", jac=True, options={"maxiter": 70}
    )
    if not (result.success or result.status == 1) or not np.isfinite(result.fun):
        raise ValueError(result.message)
    return result.x, dict(
        steps=int(result.nit), loss=float(result.fun), converged=bool(result.success)
    )
