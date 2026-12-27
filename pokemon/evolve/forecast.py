"""How good players and teams are likely to be, also those that have never played.

As in `arena.strengths`, the log-odds of a win are player + team - rival - its team. Here two players are expected to be about as good if they choose alike in the recorded
positions, where what to do and whom to send in after a faint count alike, and two teams if they share Pokémon. So every battle also tells something about all who are like those that played it. Of children that had not played yet,
the forecast agreed with their later strength at 0.87 for players and 0.70 for teams, and the mean of their parents at 0.36 and 0.50 (three runs, 45 entities).
"""

import json

import numpy as np

# The spread of strengths in log-odds, squared. How many choices have to differ until two players have little to do with each other. The part of a team that is
# about species alone, the rest is about the whole set. What is left of a strength that likeness cannot tell.
SPREAD, SCALE, SPECIES, REST = 1.5, 0.3, 0.75, 0.05


def members(teams: dict) -> tuple[set, set]:
    some = [(game, m) for game, team in teams.items() for m in team]
    return {(g, m["species"]) for g, m in some}, {(g, json.dumps(m | dict(moves=sorted(m.get("moves", []))), sort_keys=True)) for g, m in some}  # fmt: skip


def shared(some: list[tuple], others: list[tuple]) -> np.ndarray:
    alike = lambda a, b: SPECIES * len(a[0] & b[0]) / len(a[0]) + (1 - SPECIES) * len(a[1] & b[1]) / len(a[1])  # noqa: E731  # fmt: skip
    return SPREAD * np.array([[alike(a, b) for b in others] for a in some])


def chosen_alike(some: np.ndarray, others: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return SPREAD * np.exp(-np.array([(others != x) @ weights for x in some]) / SCALE)


class Forecast:
    def __init__(self, rows: list[tuple], choices: dict[int, list[int]], teams: dict[int, dict], forced: np.ndarray | None = None):  # fmt: skip
        """`rows` as for `strengths`, with what each player chooses in the recorded positions, and each team. `forced` says in which positions somebody is sent in."""
        ids = sorted({x for r in rows for x in r[:4]})
        at, n = {x: k for k, x in enumerate(ids)}, len(ids)
        self.half = n
        self.choices, self.teams = np.array([choices[i] for i in ids]), [members(teams[i]) for i in ids]  # fmt: skip
        signs = np.zeros((len(rows), 2 * n))
        for row, (p, x, q, y, _, _) in zip(signs, rows, strict=True):
            for k, sign in ((at[p], 1), (n + at[x], 1), (at[q], -1), (n + at[y], -1)):
                row[k] += sign
        won, played = np.array([r[4:] for r in rows], float).T
        prior = np.zeros((2 * n, 2 * n))
        # The share of the first question that is answered otherwise, and that of the second. Few positions ask the second, though it decides as many battles.
        asked = np.zeros(self.choices.shape[1], bool) if forced is None else forced
        self.weights = sum(x / max(x.sum(), 1) for x in (asked, ~asked))
        prior[:n, :n] = chosen_alike(self.choices, self.choices, self.weights)
        prior[n:, n:] = shared(self.teams, self.teams)
        self.prior = np.linalg.inv(prior + REST * np.eye(2 * n))
        b = np.zeros(2 * n)
        for _ in range(10):
            chance = 1 / (1 + np.exp(-signs @ b))
            bend = (signs.T * (played * chance * (1 - chance))) @ signs + self.prior
            b += np.linalg.solve(bend, signs.T @ (won - played * chance) - self.prior @ b)
        self.pull = self.prior @ b
        # How much the battles say about each, for the doubt that is left.
        self.known = self.prior - self.prior @ np.linalg.solve(bend, self.prior)

    def players(self, choices: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        """The strengths to expect, and their covariance."""
        x = np.array(choices)
        return self._expect(chosen_alike(x, self.choices, self.weights), chosen_alike(x, x, self.weights), slice(self.half))  # fmt: skip

    def parties(self, teams: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        """The same for teams."""
        x = [members(t) for t in teams]
        return self._expect(shared(x, self.teams), shared(x, x), slice(self.half, None))

    def _expect(self, near: np.ndarray, own: np.ndarray, part: slice) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        return near @ self.pull[part], own + REST * np.eye(len(own)) - near @ self.known[part, part] @ near.T  # fmt: skip


def draw(rng, expected: np.ndarray, doubt: np.ndarray) -> np.ndarray:
    """One guess that fits what is known. Taking the best of a guess tries what is likely good, and now and then what might be."""
    return rng.multivariate_normal(expected, doubt, method="eigh")
