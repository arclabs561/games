"""Small-budget information-set search and a linear afterstate value model."""

from dataclasses import dataclass
from math import log, sqrt, tanh
from random import Random

from .agent import Policy, greedy
from .game import Game, Move, View
from .rules import VALUE, best
from .strategy import candidates, housekeeping, sample

type Vector = tuple[float, ...]


def features(g: Game, p: int) -> Vector:
    """Public, antisymmetric features in the same units before and after a move."""

    def side(q: int) -> Vector:
        flags = [f.owner == q for f in g.flags]
        pairs = sum(
            sum(flags[i : i + 3]) == 2 and all(f.owner in (-1, q) for f in g.flags[i : i + 3])
            for i in range(7)
        )
        complete = quality = links = mass = 0.0
        for f in g.flags:
            cards = f.sides[q]
            if f.owner != -1 or not cards:
                continue
            mass += len(cards) / f.size
            if len(cards) == f.size:
                complete += 1
                r, s = best(cards, (), f.size, f.fog)
                quality += r / 4 + s / 40
            elif len(cards) == 2:
                a, b = cards
                links += int(
                    a not in VALUE or b not in VALUE or VALUE[a] == VALUE[b] or a[0] == b[0]
                )
        return (
            sum(flags) / 5,
            pairs / 4,
            complete / 4,
            quality / 6,
            links / 4,
            mass / 9,
            g.played[q] / 5,
        )

    return tuple(x - y for x, y in zip(side(p), side(1 - p), strict=True))


def dot(w: Vector, x: Vector) -> float:
    return sum(a * b for a, b in zip(w, x, strict=True))


def train(seed: int, games: int = 24) -> Vector:
    """Monte Carlo regression on outcomes of exploratory greedy self-play."""
    from .sim import play

    rng = Random(8000 + seed)
    examples = []
    for deal in range(5000 + 24 * seed, 5000 + 24 * seed + games):
        positions = []

        def explore(v: View, moves: tuple[Move, ...], positions=positions) -> Move:
            if v.phase == "play":
                positions.append(features(Game.public_position(v), 0))
                if rng.random() < 0.18:
                    return rng.choice(moves)
            return greedy(v, moves)

        result = play(explore, explore, seed=deal)
        if result.winner is not None:
            examples.extend((x, 1 - 2 * result.winner) for x in positions)
    w = [0.0] * 7
    for _ in range(8):
        rng.shuffle(examples)
        for x, y in examples:
            err = y - tanh(dot(tuple(w), x))
            for i, z in enumerate(x):
                w[i] += 0.04 * (err * z - 0.002 * w[i])
    return tuple(w)


def learned(w: Vector) -> Policy:
    def choose(v: View, moves: tuple[Move, ...]) -> Move:
        if v.phase != "play" or len(moves) == 1:
            return housekeeping(v, moves)
        return max(
            candidates(v, moves), key=lambda x: x.score + 60 * dot(w, features(x.game, v.player))
        ).move

    return choose


@dataclass
class Edge:
    visits: int = 0
    total: float = 0

    def ucb(self, n: int) -> float:
        return (
            (self.total / self.visits + sqrt(2 * log(n) / self.visits))
            if self.visits
            else float("inf")
        )


def finish_turn(g: Game, m: Move) -> None:
    turn = g.turn
    g._apply(m)
    while g.winner is None and g.turn == turn:
        options = g.legal()
        g._apply(housekeeping(g.view(), options))


def search(seed: int = 0, simulations: int = 8) -> Policy:
    """Root sampling. UCT at our information sets, greedy opponent, two own plays."""
    if simulations < 1:
        raise ValueError("Need a positive simulation budget")
    rng = Random(seed)

    def choose(v: View, moves: tuple[Move, ...]) -> Move:
        if len(moves) == 1 or v.phase != "play":
            return housekeeping(v, moves)
        options = candidates(v, moves)[: min(4, simulations)]
        if len(options) == 1:
            return options[0].move
        tree = {v: {x.move: Edge() for x in options}}
        for _ in range(simulations):
            g = sample(v, rng)
            path = []
            for _ply in range(3):
                if g.winner is not None:
                    break
                if g.phase == "claim":
                    while g.phase == "claim" and g.winner is None:
                        g._apply(g.legal()[0])
                    if g.winner is not None:
                        break
                obs = g.view()
                if obs.player != v.player:
                    move = greedy(obs, g.legal())
                else:
                    if obs not in tree:
                        legal = g.legal()
                        prior = greedy(obs, legal)
                        tree[obs] = {
                            prior: Edge(),
                            **{
                                m: Edge()
                                for m in rng.sample(legal, min(2, len(legal)))
                                if m != prior
                            },
                        }
                    edges = tree[obs]
                    n = sum(e.visits for e in edges.values())
                    move = max(edges, key=lambda a: edges[a].ucb(n))
                    path.append(edges[move])
                finish_turn(g, move)
            if g.winner is None:
                reward = tanh(dot((3.0, 1.0, 0.6, 0.7, 0.35, 0.2, -0.15), features(g, v.player)))
            else:
                reward = 1.0 if g.winner == v.player else -1.0
            for edge in path:
                edge.visits += 1
                edge.total += reward

        def value(m: Move) -> float:
            edge = tree[v][m]
            return edge.total / edge.visits

        return max(tree[v], key=value)

    return choose
