"""Small positive-weight CMA and separable NES implementations for P112."""

import numpy as np

from pokemon.stat_goals import STATS


def decode(logits):
    """Allocate exactly 127 quanta with a per-stat cap of 63."""
    x = np.asarray(logits, dtype=float)
    if x.shape != (6,) or not np.isfinite(x).all():
        raise ValueError("Expected six finite logits")
    weights = np.exp(np.clip(x - x.max(), -700, 0))
    allocation = np.zeros(6)
    active = np.ones(6, dtype=bool)
    remaining = 127.0
    while active.any():
        share = remaining * weights[active] / weights[active].sum()
        ids = np.flatnonzero(active)
        capped = share >= 63
        if not capped.any():
            allocation[ids] = share
            break
        allocation[ids[capped]] = 63
        active[ids[capped]] = False
        remaining -= 63 * int(capped.sum())
    rounded = np.floor(allocation).astype(int)
    order = np.argsort(-(allocation - rounded), kind="stable")
    for j in order[: 127 - int(rounded.sum())]:
        rounded[j] += 1
    if rounded.sum() != 127 or rounded.max() > 63:
        raise ValueError("Invalid allocation")
    return dict(zip(STATS, (4 * rounded).tolist(), strict=True))


class Search:
    """Gaussian proposals with one declared update rule; no restart mechanism."""

    def __init__(self, arm):
        if arm not in ("cma", "snes", "iid"):
            raise ValueError("Unknown search arm")
        self.arm = arm
        self.mean = np.zeros(6)
        self.sigma = 1.0
        self.scales = np.ones(6)
        self.cov = np.eye(6)
        self.pc = np.zeros(6)
        self.ps = np.zeros(6)
        self.generation = 0

    def propose(self, noise):
        z = np.asarray(noise, dtype=float)
        if self.arm == "cma":
            eig, vec = np.linalg.eigh(self.cov)
            root = (vec * np.sqrt(eig)) @ vec.T
            return self.mean + self.sigma * (z @ root.T)
        return self.mean + z * self.scales

    def update(self, points, noise, order):
        if self.arm == "iid":
            return
        weights = np.log(3.5) - np.log(np.arange(1, 4))
        weights /= weights.sum()
        if self.arm == "snes":
            utilities = np.concatenate((weights, np.zeros(3))) - 1 / 6
            ranked = np.asarray(noise)[order]
            self.mean += self.scales * (utilities @ ranked)
            eta = (3 + np.log(6)) / (5 * np.sqrt(6))
            self.scales *= np.exp(0.5 * eta * (utilities @ (ranked**2 - 1)))
        else:
            n = 6
            mu = 1 / (weights @ weights)
            cc = (4 + mu / n) / (n + 4 + 2 * mu / n)
            cs = (mu + 2) / (n + mu + 5)
            c1 = 2 / ((n + 1.3) ** 2 + mu)
            cmu = min(1 - c1, 2 * (mu - 2 + 1 / mu) / ((n + 2) ** 2 + mu))
            damping = 1 + 2 * max(0, np.sqrt((mu - 1) / (n + 1)) - 1) + cs
            chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
            steps = (np.asarray(points)[order[:3]] - self.mean) / self.sigma
            step = weights @ steps
            eig, vec = np.linalg.eigh(self.cov)
            inv = (vec / np.sqrt(eig)) @ vec.T
            self.ps = (1 - cs) * self.ps + np.sqrt(cs * (2 - cs) * mu) * (inv @ step)
            self.generation += 1
            h = float(
                np.linalg.norm(self.ps) / np.sqrt(1 - (1 - cs) ** (2 * self.generation)) / chi
                < 1.4 + 2 / (n + 1)
            )
            self.pc = (1 - cc) * self.pc + h * np.sqrt(cc * (2 - cc) * mu) * step
            self.cov = (
                (1 - c1 - cmu) * self.cov
                + c1 * (np.outer(self.pc, self.pc) + (1 - h) * cc * (2 - cc) * self.cov)
                + cmu * np.einsum("i,ij,ik->jk", weights, steps, steps)
            )
            self.mean += self.sigma * step
            self.sigma *= np.exp((cs / damping) * (np.linalg.norm(self.ps) / chi - 1))
        if not np.isfinite(self.mean).all() or np.linalg.eigvalsh(self.cov).min() <= 0:
            raise ValueError("Invalid search state")

    def state(self):
        return dict(
            mean=self.mean.tolist(),
            sigma=float(self.sigma),
            scales=self.scales.tolist(),
            covariance=self.cov.tolist(),
            pc=self.pc.tolist(),
            ps=self.ps.tolist(),
            generation=self.generation,
        )
