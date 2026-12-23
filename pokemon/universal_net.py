"""On-policy terminal-return gradients over the legal actions of each decision."""

import numpy as np

REWARD = {"W": 1.0, "L": 0.0, "D": 0.5, "C": 0.5}


def gradient(model, episodes, baseline):
    """Average trajectories, preserving the sum of log-probability gradients per game."""
    w, b, v = model
    inputs = []
    starts = []
    chosen = []
    advantages = []
    for episode in episodes:
        reward = REWARD[episode["outcome"]]
        for step in episode["steps"]:
            options = step["actions"]
            pick = step["pick"]
            if not 0 <= pick < len(options):
                raise ValueError("Invalid choice")
            if len(options) == 1:
                continue
            starts.append(len(inputs))
            chosen.append(len(inputs) + pick)
            advantages.append(reward - baseline)
            inputs.extend(step["state"] + a for a in options)
    if not inputs:
        return [np.zeros_like(x) for x in model]
    x = np.asarray(inputs, dtype=float)
    h = np.tanh(x @ w.T + b)
    z = h @ v
    sizes = np.diff([*starts, len(x)])
    mass = np.exp(z - np.repeat(np.maximum.reduceat(z, starts), sizes))
    coef = -mass / np.repeat(np.add.reduceat(mass, starts), sizes)
    coef[chosen] += 1
    coef *= np.repeat(advantages, sizes) / len(episodes)
    hidden = (coef[:, None] * v) * (1 - h * h)
    return [hidden.T @ x, hidden.sum(axis=0), h.T @ coef]


class Player:
    def __init__(self, dim, seed):
        rng = np.random.default_rng(seed)
        self.model = [rng.normal(0, 0.1, (32, dim)), np.zeros(32), rng.normal(0, 0.15, 32)]
        self.m = [np.zeros_like(x) for x in self.model]
        self.v = [np.zeros_like(x) for x in self.model]
        self.baseline = 0.25
        self.step = 0

    def weights(self):
        return {k: x.tolist() for k, x in zip(("w", "b", "v"), self.model, strict=True)}

    def update(self, episodes):
        gradients = gradient(self.model, episodes, self.baseline)
        self.step += 1
        for x, g, m, v in zip(self.model, gradients, self.m, self.v, strict=True):
            if not np.isfinite(g).all():
                raise ValueError("Nonfinite gradient")
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            x += 0.01 * (m / (1 - 0.9**self.step)) / (np.sqrt(v / (1 - 0.999**self.step)) + 1e-8)
        self.baseline = 0.9 * self.baseline + 0.1 * sum(
            REWARD[r["outcome"]] for r in episodes
        ) / len(episodes)
