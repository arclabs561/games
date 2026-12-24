"""Rules for whom to copy when searching Tower trios with one noisy attempt each.

Every rule sees only its own past attempts. A search keeps the trios it tried
as (lead, second, third) species indices, their streaks and their generation.
"""

import numpy as np

WIDTH = 40
GENERATIONS = 15
PENALTY = 10.0
NOISE = 5.0


class History:
    def __init__(self, species):
        self.n = species
        self.trios: list[tuple[int, int, int]] = []
        self.scores: list[float] = []
        self.generation: list[int] = []

    def add(self, trios, scores, generation):
        self.trios += trios
        self.scores += [float(s) for s in scores]
        self.generation += [generation] * len(trios)

    def last(self):
        g = self.generation[-1]
        k = [i for i, x in enumerate(self.generation) if x == g]
        return [self.trios[i] for i in k], np.array([self.scores[i] for i in k])

    def fit(self):
        """Member and lead scores, with a free level for each generation's list."""
        rows, n = len(self.trios), self.n
        g = np.array(self.generation)
        x = np.zeros((rows, 2 * n + g.max() + 1))
        t = np.array(self.trios)
        for s in range(3):
            x[np.arange(rows), t[:, s]] = 1
        x[np.arange(rows), n + t[:, 0]] = 1
        x[np.arange(rows), 2 * n + g] = 1
        penalty = np.full(x.shape[1], PENALTY)
        penalty[2 * n :] = 1e-3
        a = x.T @ x + np.diag(penalty)
        return np.linalg.solve(a, x.T @ np.array(self.scores)), a


def distinct(rng, n, make, count=WIDTH):
    """Collect different trios, falling back to random ones if a rule stalls."""
    out: dict[tuple[int, ...], tuple[int, int, int]] = {}
    for tries in range(100 * count):
        t = make() if tries < 50 * count else rng.choice(n, 3, replace=False)
        a, b, c = (int(i) for i in t)
        if len({a, b, c}) == 3:
            out.setdefault(tuple(sorted((a, b, c))), (a, b, c))
        if len(out) == count:
            return list(out.values())
    raise ValueError("Too few distinct trios")


def swap(rng, n, trio):
    t = list(trio)
    t[rng.integers(3)] = int(rng.integers(n))
    return t


def contest(rng, scores, size=3):
    k = rng.choice(len(scores), size, replace=False)
    return int(k[np.argmax(scores[k])])


def mate(rng, a, b):
    """Each position comes from either parent."""
    return [x if rng.random() < 0.5 else y for x, y in zip(a, b, strict=True)]


def nobody(h, rng):
    return distinct(rng, h.n, lambda: rng.choice(h.n, 3, replace=False))


def prestige(h, rng):
    """Copy a winner whole, passengers included, then change one member."""
    trios, s = h.last()
    return distinct(rng, h.n, lambda: swap(rng, h.n, trios[contest(rng, s)]))


def success(h, rng, scores=None):
    """Mate two winners, then change one member a third of the time."""
    trios, s = h.last()
    s = s if scores is None else scores

    def child():
        t = mate(rng, trios[contest(rng, s)], trios[contest(rng, s)])
        return swap(rng, h.n, t) if rng.random() < 1 / 3 else t

    return distinct(rng, h.n, child)


def novelty(h, rng):
    """Mate winners after rewarding members that are rare in the population."""
    trios, s = h.last()
    count = np.bincount(np.array(trios).ravel(), minlength=h.n)
    rare = np.array([np.mean([1 / count[i] for i in t]) for t in trios])
    return success(h, rng, s + s.std() * rare)


def islands(h, rng):
    """Four groups of ten mate apart. Every third generation one winner moves on."""
    trios, s = h.last()
    size = WIDTH // 4
    out: list[tuple[int, int, int]] = []
    move = (h.generation[-1] + 1) % 3 == 0
    for k in range(4):
        own = trios[k * size : (k + 1) * size]
        points = s[k * size : (k + 1) * size]
        if move:
            j = (k + 1) % 4
            other = s[j * size : (j + 1) * size]
            own = [*own, trios[j * size + int(np.argmax(other))]]
            points = np.append(points, other.max())
        taken = {tuple(sorted(t)) for t in out}

        def child(own=own, points=points, taken=taken):
            t = mate(rng, own[contest(rng, points)], own[contest(rng, points)])
            t = swap(rng, h.n, t) if rng.random() < 1 / 3 else t
            return (0, 0, 0) if tuple(sorted(int(i) for i in t)) in taken else t

        out += distinct(rng, h.n, child, size)
    return out


def conformist(h, rng, strength=0.5):
    """Copy members by how common they are among the better half, favoring the majority.

    With two variants the bundle's rule is p + D p (1 - p)(2p - 1). Raising
    shares to a power above one extends that pull to many variants.
    """
    trios, s = h.last()
    top = np.array(trios)[np.argsort(-s, kind="stable")[: len(trios) // 2]]
    share = np.bincount(top.ravel(), minlength=h.n) + 0.1
    share = (share / share.sum()) ** (1 + strength)
    share /= share.sum()
    return distinct(rng, h.n, lambda: rng.choice(h.n, 3, replace=False, p=share))


def content(h, rng):
    """Copy members on their own merit, drawing scores from their uncertainty."""
    w, a = h.fit()
    root = np.linalg.inv(np.linalg.cholesky(a)).T

    def child():
        v = w + NOISE * root @ rng.standard_normal(len(w))
        member, lead = v[: h.n], v[h.n : 2 * h.n]
        top = np.argsort(-member)[:12]
        best = max(
            ((member[[i, *top[top != i][:2]]].sum() + lead[i], i) for i in range(h.n)),
        )
        return [best[1], *top[top != best[1]][:2]]

    return distinct(rng, h.n, child)


RULES = dict(
    nobody=nobody,
    prestige=prestige,
    success=success,
    novelty=novelty,
    islands=islands,
    conformist=conformist,
    content=content,
)


def learners(attempt, n, rng, write):
    """Each newborn also tries one changed member. It is judged by the better streak.

    Lamarck writes the better trio back. Baldwin keeps the one it was born with.
    Half as many newborns keep the number of attempts equal.
    """
    h = History(n)
    trios = nobody(h, rng)[: WIDTH // 2]
    for g in range(GENERATIONS):
        other = neighbors(rng, n, trios)
        s = np.asarray(attempt([*trios, *other], g), float)
        h.add([*trios, *other], s, g)
        a, b = s[: len(trios)], s[len(trios) :]
        kept = [y if write and v > u else x for x, y, u, v in zip(trios, other, a, b, strict=True)]
        merit = np.maximum(a, b)

        def child(kept=kept, merit=merit):
            t = mate(rng, kept[contest(rng, merit)], kept[contest(rng, merit)])
            return swap(rng, n, t) if rng.random() < 1 / 3 else t

        trios = distinct(rng, n, child, WIDTH // 2)
    return h


def neighbors(rng, n, trios):
    """One changed copy of each trio, in the same order."""
    out = []
    for t in trios:
        c = swap(rng, n, t)
        while len(set(c)) < 3 or c == list(t):
            c = swap(rng, n, t)
        out.append((c[0], c[1], c[2]))
    return out


def search(rule, attempt, n, rng):
    """Run one rule. `attempt(trios, generation)` returns one streak per trio."""
    if rule in ("baldwin", "lamarck"):
        return learners(attempt, n, rng, rule == "lamarck")
    h = History(n)
    trios = nobody(h, rng)
    for g in range(GENERATIONS):
        h.add(trios, attempt(trios, g), g)
        if g + 1 < GENERATIONS:
            trios = RULES[rule](h, rng)
    return h


ARMS = (*RULES, "baldwin", "lamarck")


def shortlist(h, size=8, own=False):
    """Best tried trios by fitted member scores, or by each trio's own mean streak."""
    tried: dict[tuple[int, int, int], list[float]] = {}
    for t, s in zip(h.trios, h.scores, strict=True):
        tried.setdefault(t, []).append(s)
    if own:
        value = {t: float(np.mean(s)) for t, s in tried.items()}
    else:
        w, _ = h.fit()
        value = {t: float(w[list(t)].sum() + w[h.n + t[0]]) for t in tried}
    out: list[tuple[int, int, int]] = []
    seen: set[tuple[int, ...]] = set()
    for t in sorted(value, key=lambda t: (-value[t], t)):
        if tuple(sorted(t)) not in seen:
            seen.add(tuple(sorted(t)))
            out.append(t)
        if len(out) == size:
            break
    return out
