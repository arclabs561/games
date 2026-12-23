"""Pairwise neural action ranking with demonstration replay and sampled returns."""

import numpy as np


def pairs(examples):
    """Compare decisions only within one state. Each state has unit weight."""
    x, y, w = [], [], []
    for row in examples:
        options = row["options"]
        rewards = row.get("outcomes", [int(i == row["k"]) for i in range(len(options))])
        better = [a["x"] for a, r in zip(options, rewards, strict=True) if r]
        worse = [a["x"] for a, r in zip(options, rewards, strict=True) if not r]
        for a in better:
            for b in worse:
                x.append(a)
                y.append(b)
                w.append(1 / (len(better) * len(worse)))
    return np.asarray(x), np.asarray(y), np.asarray(w)


class Policy:
    def __init__(self, names, seed):
        self.names = names
        self.rng = np.random.default_rng(seed)
        self.hidden = self.rng.normal(0, 0.22, (32, len(names)))
        self.out = self.rng.normal(0, 0.15, 32)

    def weights(self):
        return dict(names=self.names, hidden=self.hidden.tolist(), out=self.out.tolist())

    def fit(self, demos, practice, steps):
        sets = [pairs(demos), pairs(practice)]
        m = [np.zeros_like(v) for v in (self.hidden, self.out)]
        v = [np.zeros_like(a) for a in m]
        for step in range(1, steps + 1):
            use_returns = bool(len(sets[1][2]) and step % 3)
            good, bad, w = sets[int(use_returns)]
            idx = self.rng.integers(len(w), size=128)
            left, right = good[idx], bad[idx]
            a, b = np.tanh(left @ self.hidden.T), np.tanh(right @ self.hidden.T)
            margin = (a - b) @ self.out
            grad = -w[idx] / (w[idx].sum() * (1 + np.exp(np.clip(margin, -60, 60))))
            dh = grad[:, None] * self.out
            d_hidden = (dh * (1 - a * a)).T @ left - (dh * (1 - b * b)).T @ right
            d_out = (a - b).T @ grad
            for i, (param, g) in enumerate(((self.hidden, d_hidden), (self.out, d_out))):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                lr = 0.006 if not practice else 0.002
                param -= lr * (m[i] / (1 - 0.9**step)) / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-8)
        return dict(
            demo_positions=len(demos),
            practice_positions=len(practice),
            decisive=sum(len(set(row["outcomes"])) > 1 for row in practice),
            preference_pairs=len(sets[1][2]),
        )
