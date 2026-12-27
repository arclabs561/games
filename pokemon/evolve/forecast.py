"""How good players and teams are likely to be, also those that have never played.

As in `arena.strengths`, the log-odds of a win are player + team - rival - its team. Here two players are expected to be about as good if they choose alike in the recorded
positions, where what to do and whom to send in after a faint count alike, and two teams if they share Pokémon or are alike in numbers: stats and the strength of attacks. So every battle also tells something about all who are like those that played it. Of children that had not played yet,
the forecast agreed with their later strength at 0.87 for players and 0.70 for teams, and the mean of their parents at 0.36 and 0.50 (three runs, 45 entities).
"""

import json

import numpy as np

# The spread of strengths in log-odds, squared. How many choices have to differ until two players have little to do with each other. The part of a team that is
# about species alone, the rest is about the whole set. What is left of a strength that likeness cannot tell.
SPREAD, SCALE, SPECIES, REST = 1.5, 0.3, 0.75, 0.05
# The part of the numbers of a team. Strength is taken to rise or fall evenly with each, so that a forecast reaches beyond the teams that have played. Without them human teams
# seemed no better than random ones after a run. With them they did, and less so with random moves, inborn values, training or natures.
NUMBERS = 0.5


def members(teams: dict) -> tuple[set, set]:
    some = [(game, m) for game, team in teams.items() for m in team]
    return {(g, m["species"]) for g, m in some}, {(g, json.dumps(m | dict(moves=sorted(m.get("moves", []))), sort_keys=True)) for g, m in some}  # fmt: skip


def shared(some: list[tuple], others: list[tuple]) -> np.ndarray:
    alike = lambda a, b: SPECIES * len(a[0] & b[0]) / len(a[0]) + (1 - SPECIES) * len(a[1] & b[1]) / len(a[1])  # noqa: E731  # fmt: skip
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
        x = np.array([self.numbers(teams[i]) for i in ids])
        self.middle, self.width = x.mean(0), x.std(0) + 1e-9
        self.count = self.scaled([teams[i] for i in ids])
        signs = np.zeros((len(rows), 2 * n))
        for row, (p, x, q, y, _, _) in zip(signs, rows, strict=True):
            for k, sign in ((at[p], 1), (n + at[x], 1), (at[q], -1), (n + at[y], -1)):
                row[k] += sign
        won, played = np.array([r[4:] for r in rows], float).T
        prior = np.zeros((2 * n, 2 * n))
        # The share of the first question that is answered otherwise, and that of the second. Few positions ask the second, though it decides as many battles.
        asked = np.zeros(self.choices.shape[1], bool) if forced is None else forced
        self.weights = sum(x / max(x.sum(), 1) for x in (asked, ~asked))
        near = chosen_alike(self.choices, self.choices, self.weights), shared(self.teams, self.teams)  # fmt: skip
        prior[:n, :n], prior[n:, n:] = near[0], near[1] + self.count @ self.count.T
        # How alike each two players and each two teams are, from 0 to 1, by the places in `at`.
        self.at, self.near = at, (near[0] / SPREAD, near[1] / SPREAD)
        self.prior = np.linalg.inv(prior + REST * np.eye(2 * n))
        b = np.zeros(2 * n)
        for _ in range(10):
            chance = 1 / (1 + np.exp(-signs @ b))
            bend = (signs.T * (played * chance * (1 - chance))) @ signs + self.prior
            b += np.linalg.solve(bend, signs.T @ (won - played * chance) - self.prior @ b)
        self.pull = self.prior @ b
        # How much the battles say about each, for the doubt that is left.
        self.known = self.prior - self.prior @ np.linalg.solve(bend, self.prior)

    def alike(self, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """How alike these are, players and teams, from 0 to 1."""
        some = np.ix_([self.at[i] for i in ids], [self.at[i] for i in ids])
        return self.near[0][some], self.near[1][some]

    def players(self, choices: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        """The strengths to expect, and their covariance."""
        x = np.array(choices)
        return self._expect(chosen_alike(x, self.choices, self.weights), chosen_alike(x, x, self.weights), slice(self.half))  # fmt: skip

    def parties(self, teams: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        """The same for teams."""
        x, count = [members(t) for t in teams], self.scaled(teams)
        return self._expect(shared(x, self.teams) + count @ self.count.T, shared(x, x) + count @ count.T, slice(self.half, None))  # fmt: skip

    def scaled(self, teams: list[dict]) -> np.ndarray:
        x = (np.array([self.numbers(t) for t in teams]) - self.middle) / self.width
        return x * (NUMBERS / x.shape[1]) ** 0.5

    def _expect(self, near: np.ndarray, own: np.ndarray, part: slice) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        return near @ self.pull[part], own + REST * np.eye(len(own)) - near @ self.known[part, part] @ near.T  # fmt: skip


def draw(rng, expected: np.ndarray, doubt: np.ndarray) -> np.ndarray:
    """One guess that fits what is known. Taking the best of a guess tries what is likely good, and now and then what might be."""
    return rng.multivariate_normal(expected, doubt, method="eigh")
