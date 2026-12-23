"""Categorical graph diffusion and adaptive acquisition for P31."""

import random

import numpy as np

from pokemon.p18 import strip
from pokemon.p24 import key
from pokemon.p25 import NATURES


def pool(box, seed):
    rng = random.Random(f"P31-pool-{seed}")
    strong = sorted(box.names, key=lambda n: -sum(box.info[n]["base"].values()))[:60]
    teams = []
    seen = set()
    for i in range(128):
        for _ in range(500):
            names = rng.sample(strong if i % 2 == 0 else box.names, 3)
            family = tuple(sorted(names))
            if family in seen:
                continue
            team = strip([box.draw(rng, n) for n in names])
            swap = team.copy()
            j = rng.choice([1, 2])
            swap[0], swap[j] = swap[j], swap[0]
            nature = team.copy()
            j = rng.randrange(3)
            nature[j] = dict(
                team[j], nature=rng.choice([n for n in NATURES if n != team[j]["nature"]])
            )
            if not all(box.valid([team, swap, nature])):
                continue
            edits = []
            for _ in range(36):
                t = team.copy()
                j = rng.randrange(3)
                m = box.mutate(t[j], rng)
                if m["_prep"]["mutation"] in ("moves", "item", "training"):
                    t[j] = m
                    if key(t) != key(team):
                        edits.append(strip(t))
            if edits and any(ok := box.valid(edits)):
                teams.extend([team, swap, nature, edits[ok.index(True)]])
                seen.add(family)
                break
        else:
            raise ValueError("Panel generation failed")
    return teams


def kernels(teams):
    # exp(-weight * mismatch) is the unit-diagonal heat kernel of a
    # complete categorical graph. Products diffuse on its Cartesian product.
    def mismatch(slot, fn):
        vals = [fn(t[slot]) for t in teams]
        codes = {v: i for i, v in enumerate(dict.fromkeys(vals))}
        a = np.array([codes[v] for v in vals])
        return (a[:, None] != a).astype(float)

    terms = []
    for j in range(3):
        species = mismatch(j, lambda m: m["species"])
        nature = mismatch(j, lambda m: m["nature"])
        edit = sum(mismatch(j, lambda m, k=k: str(m.get(k))) for k in ("item", "ability"))
        edit += mismatch(j, lambda m: tuple(sorted(m["evs"].items())))
        edit += mismatch(j, lambda m: tuple(sorted(m["ivs"].items())))
        for k in range(4):
            edit += mismatch(j, lambda m, k=k: m["moves"][k] if len(m["moves"]) > k else None)
        terms.append((species, nature, edit))
    out = []
    for n, e in [(0.03, 0.15), (0.15, 0.65), (0.65, 0.15), (0.65, 0.65)]:
        slots = [np.exp(-2 * s - n * a - e * b) for s, a, b in terms]
        additive = (2 * slots[0] + slots[1] + slots[2]) / 4
        out.append(0.65 * additive + 0.35 * np.prod(slots, axis=0))
    return out


def posterior(graphs, seen, scores):
    y = np.array(scores, dtype=float)
    center = y.mean()
    scale = max(1.0, float(y.std()))
    y = (y - center) / scale
    best = None
    for h, k in enumerate(graphs):
        cross = k[:, seen]
        chol = np.linalg.cholesky(cross[seen] + 0.5 * np.eye(len(seen)))
        z = np.linalg.solve(chol, y)
        loss = float(z @ z + 2 * np.log(chol.diagonal()).sum())
        if best is None or loss < best[0]:
            best = (loss, h, chol, z, cross)
    assert best is not None
    _, h, chol, z, cross = best
    v = np.linalg.solve(chol, cross.T)
    return center + scale * (z @ v), scale * np.sqrt(np.maximum(0, 1 - (v * v).sum(axis=0))), h


def propose(arm, rng, graphs, seen, scores, size):
    available = sorted(set(range(size)) - set(seen))
    rng.shuffle(available)
    if arm == "gp":
        mu, sd, h = posterior(graphs, seen, scores)
        order = sorted(available, key=lambda i: -(mu[i] + 1.5 * sd[i]))
        first = {}
        for i in order:
            first.setdefault(i // 4, i)
        ids = list(first.values())[:4]
        if len(ids) < 4:
            ids.extend([i for i in order if i not in ids][: 4 - len(ids)])
        return ids, dict(kernel=h, mean=mu[ids].tolist(), sd=sd[ids].tolist())
    if arm == "random":
        return available[:4], {}
    if arm != "local":
        raise ValueError(arm)
    parents = sorted(zip(seen, scores, strict=True), key=lambda pair: -pair[1])[:8]
    ids = []
    for _ in range(min(4, len(available))):
        neighbors = [i for i in available if any(i // 4 == p // 4 for p, _ in parents)]
        i = rng.choice(neighbors if neighbors and rng.random() >= 0.25 else available)
        ids.append(i)
        available.remove(i)
    return ids, {}
