"""How good players and teams are likely to be, also those that have never played.

As in `arena.strengths`, the log-odds of a win are player + team - rival - its team. Here two players are expected to be about as good if they choose alike in the recorded
positions, where what to do and whom to send in after a faint count alike, and two teams if they share Pokémon or are alike in numbers: stats and the strength of attacks. So every battle also tells something about all who are like those that played it. Of children that had not played yet,
the forecast agreed with their later strength at 0.87 for players and 0.70 for teams, and the mean of their parents at 0.36 and 0.50 (three runs, 45 entities).
"""

import numpy as np

# The spread of strengths in log-odds, squared. How many choices have to differ until two players have little to do with each other. The part of a team that is
# about species alone, the rest is about what they have: each move, item, ability and nature of a species. What is left of a strength that likeness cannot tell.
SPREAD, SCALE, SPECIES, REST = 1.5, 0.3, 0.5, 0.05
# The part of the numbers of a team. Strength is taken to rise or fall evenly with each, so that a forecast reaches beyond the teams that have played. Without them human teams
# seemed no better than random ones after a run. With them they did, and less so with random moves, inborn values, training or natures.
NUMBERS = 0.5


def fit(places: np.ndarray, won: np.ndarray, played: np.ndarray, prior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The strengths that explain some battles best, and how sharply those and the prior tell them (the precision).

    Each row of `places` says where the player, its team, the rival and its team are in `prior`, the precision of the strengths before any battle.
    """
    signs, n = np.array([1, 1, -1, -1]), len(prior)
    # Where each pair of the four of a row goes in the precision. A row has only four of thousands of strengths, so a whole matrix of rows would be mostly zeros.
    cells = (places[:, :, None] * n + places[:, None, :]).ravel()
    b = np.zeros(n)
    for _ in range(20):
        chance = 1 / (1 + np.exp(-(b[places] @ signs)))
        weights = (played * chance * (1 - chance))[:, None, None] * np.outer(signs, signs)
        bend = np.bincount(cells, weights.ravel(), n * n).reshape(n, n) + prior
        pull = np.bincount(places.ravel(), ((won - played * chance)[:, None] * signs).ravel(), n)
        step = np.linalg.solve(bend, pull - prior @ b)
        b += step
        if abs(step).max() < 1e-6:
            break
    return b, bend


def members(teams: dict) -> tuple[set, set]:
    """The species of a team, and each with every single thing that it has. A change is mostly one of these, so a battle says something about all who have it."""
    some = [(game, m["species"], m) for game, team in teams.items() for m in team]
    had = {(g, s, x) for g, s, m in some for x in (*m.get("moves", ()), *(m.get(k) for k in ("item", "ability", "nature")))}  # fmt: skip
    return {(g, s) for g, s, _ in some}, had


def shared(some: list[tuple], others: list[tuple]) -> np.ndarray:
    alike = lambda a, b: sum(w * len(x & y) / (len(x) * len(y)) ** 0.5 for w, x, y in zip((SPECIES, 1 - SPECIES), a, b, strict=True))  # noqa: E731  # fmt: skip
    return SPREAD * np.array([[alike(a, b) for b in others] for a in some])


def chosen_alike(some: np.ndarray, others: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return SPREAD * np.exp(-np.array([(others != x) @ weights for x in some]) / SCALE)


class Forecast:
    def __init__(self, rows: list[tuple], choices: dict[int, list[int]], teams: dict[int, dict], forced: np.ndarray | None = None, numbers=None):  # fmt: skip
        """`rows` as for `strengths`, with what each player chooses in the recorded positions, and each team. `forced` says in which positions somebody is sent in.
        `numbers` gives those of a team."""
        ids = sorted({x for r in rows for x in r[:4]})
        at, n = {x: k for k, x in enumerate(ids)}, len(ids)
        self.half = n
        # Whoever only lends its team chooses like nobody.
        nobody = [-1] * len(next(iter(choices.values())))
        self.choices, self.teams = np.array([choices.get(i, nobody) for i in ids]), [members(teams[i]) for i in ids]  # fmt: skip
        self.numbers = numbers or (lambda _: [0.0])
        some = [self.numbers(teams[i]) for i in ids]
        # A team of which nothing is known is like the mean.
        mean = np.mean([y for y in some if y is not None], 0)
        x = np.array([mean if y is None else y for y in some])
        self.middle, self.width = x.mean(0), x.std(0) + 1e-9
        self.count = self.scaled(x)
        places = np.array([(at[p], n + at[x], at[q], n + at[y]) for p, x, q, y, _, _ in rows])
        won, played = np.array([r[4:] for r in rows], float).T
        prior = np.zeros((2 * n, 2 * n))
        # The share of the first question that is answered otherwise, and that of the second. Few positions ask the second, though it decides as many battles.
        asked = np.zeros(self.choices.shape[1], bool) if forced is None else forced
        self.weights = sum(x / max(x.sum(), 1) for x in (asked, ~asked))
        near = chosen_alike(self.choices, self.choices, self.weights), shared(self.teams, self.teams)  # fmt: skip
        prior[:n, :n], prior[n:, n:] = near[0], near[1] + self.count @ self.count.T
        self.prior = np.linalg.inv(prior + REST * np.eye(2 * n))
        b, bend = fit(places, won, played, self.prior)
        self.pull = self.prior @ b
        # How much the battles say about each, for the doubt that is left.
        self.known = self.prior - self.prior @ np.linalg.solve(bend, self.prior)

    def alike(self, choices: list[list[int]], teams: list[dict]) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """How alike each two of these are, players and teams, from 0 to 1."""
        x, y = np.array(choices), [members(t) for t in teams]
        return chosen_alike(x, x, self.weights) / SPREAD, shared(y, y) / SPREAD

    def players(self, choices: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        """The strengths to expect, and their covariance."""
        x = np.array(choices)
        return self._expect(chosen_alike(x, self.choices, self.weights), chosen_alike(x, x, self.weights), slice(self.half))  # fmt: skip

    def parties(self, teams: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        """The same for teams."""
        x, count = [members(t) for t in teams], self.scaled(np.array([self.numbers(t) for t in teams]))  # fmt: skip
        return self._expect(shared(x, self.teams) + count @ self.count.T, shared(x, x) + count @ count.T, slice(self.half, None))  # fmt: skip

    def scaled(self, x: np.ndarray) -> np.ndarray:
        x = (x - self.middle) / self.width
        return x * (NUMBERS / x.shape[1]) ** 0.5

    def _expect(self, near: np.ndarray, own: np.ndarray, part: slice) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        return near @ self.pull[part], own + REST * np.eye(len(own)) - near @ self.known[part, part] @ near.T  # fmt: skip


def draw(rng, expected: np.ndarray, doubt: np.ndarray) -> np.ndarray:
    """One guess that fits what is known. Taking the best of a guess tries what is likely good, and now and then what might be."""
    return rng.multivariate_normal(expected, doubt, method="eigh")
