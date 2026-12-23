"""Score the whole line after a play. Proofs never use the private hand."""

from dataclasses import dataclass
from functools import cache
from random import Random

from .agent import Policy, greedy
from .game import Flag, Game, Move, View
from .rules import LEADERS, TACTICS, VALUE, best, won


def sample(v: View, rng: Random) -> Game:
    """Uniform unseen assignment conditional on counts, private hand and Scout."""
    g = Game.public_position(v)
    hidden = set(v.hand + v.known)
    visible = set(v.discards)
    for f in v.flags:
        visible.update(f.cards())
    opponent = list(v.known)
    for k, cards in enumerate((v.unseen(), TACTICS if v.tactics else ())):
        top = v.tops[k]
        free = [c for c in cards if c not in hidden and c not in visible and c not in top]
        n = v.counts[k] - len(top)
        if not 0 <= n <= len(free):
            raise ValueError("Inconsistent pile size")
        rng.shuffle(free)
        g.decks[k] = free[:n] + list(reversed(top))
        opponent.extend(free[n:])
    if len(opponent) != v.opponent_size:
        raise ValueError("Inconsistent hand size")
    rng.shuffle(opponent)
    g.hands[1 - v.player] = opponent
    return g


def priorities(owners: tuple[int, ...], p: int) -> tuple[float, ...]:
    weights = []
    for i in range(9):

        def completes(q: int, i: int = i) -> bool:
            return won((*owners[:i], q, *owners[i + 1 :]), q)

        w = 1 + 2 * completes(p) + 1.8 * completes(1 - p)
        for start in range(max(0, i - 2), min(7, i + 1)):
            window = owners[start : start + 3]
            if 1 - p not in window:
                w += 0.14 + 0.28 * window.count(p)
            if p not in window:
                w += 0.12 * window.count(1 - p)
        weights.append(w)
    return tuple(weights)


def utility(c: str, v: View) -> float:
    """Private keep value for Scout or a known draw."""
    if c in LEADERS and v.leaders[v.player]:
        return -1
    if c not in VALUE:
        return 13 if c in (*LEADERS, "Traitor", "Deserter") else 6
    value = float(VALUE[c])
    for f in v.flags:
        side = f.sides[v.player]
        if f.owner == -1 and len(side) == f.size - 1:
            r = best((*side, c), (), f.size, f.fog)
            value = max(value, 5 * r[0] + r[1] / 4)
    return value


def housekeeping(v: View, moves: tuple[Move, ...]) -> Move:
    if len(moves) == 1 or v.phase == "claim":
        return moves[0]
    if v.phase == "return":
        return min(moves, key=lambda m: utility(m.card, v))
    tactics = sum(c in TACTICS for c in v.hand)
    want = v.played[v.player] <= v.played[1 - v.player] and tactics == 0
    scores = [7.0, 9.0 if want else 4.0]
    for k, top in enumerate(v.tops):
        if top:
            scores[k] = utility(top[0], v) - k * 3 * tactics
    return max(moves, key=lambda m: scores[int(m.card == "tactic")])


@dataclass(frozen=True)
class Forecast:
    claims: tuple[int, ...]
    replies: tuple[int, ...]
    win: bool
    danger: bool


def forecast_play(root: Game, m: Move) -> tuple[Game, Forecast]:
    """Public consequences of a legal play. Advanced claims must wait a turn."""
    p = root.player
    g = root.project(m)
    g.player = p
    mine = tuple(x.target for x in g.claims())
    g.player = 1 - p
    theirs = tuple(x.target for x in g.claims())
    g.player = p
    owners = tuple(
        p if i in mine else 1 - p if i in theirs else f.owner for i, f in enumerate(g.flags)
    )
    return g, Forecast(mine, theirs, not root.advanced and won(owners, p), won(owners, 1 - p))


@dataclass
class Candidate:
    move: Move
    game: Game
    score: float
    win: bool
    danger: bool


def candidates(v: View, moves: tuple[Move, ...]) -> list[Candidate]:
    """Exact standard win screen, then a conservative public threat screen."""
    p = v.player
    root = Game.public_position(v)
    owners = tuple(f.owner for f in v.flags)
    weights = priorities(owners, p)
    preferred = greedy(v, moves)

    @cache
    def potential(f: Flag, hand: tuple[str, ...]) -> float:
        side = f.sides[p]
        if not side:
            return 0
        rank, total = best(side, hand, f.size, f.fog)
        return (rank * 7 + total * 0.45 + 4 * len(side)) if rank >= 0 else 2 * len(side)

    troops = tuple(c for c in v.hand if c in VALUE)
    original = [potential(f, troops) if f.owner == -1 else 0 for f in v.flags]
    choices = []
    for m in moves:
        g, forecast = forecast_play(root, m)
        mine, theirs = forecast.claims, forecast.replies
        victory, danger = forecast.win, forecast.danger
        if victory:
            return [Candidate(m, g, 0, True, False)]
        hand = tuple(c for c in troops if c != m.card)
        score = 14 * (m == preferred) - 12 * (m.card == "pass")
        for i, f in enumerate(g.flags):
            if f.owner != -1:
                continue
            if i in mine:
                score += (26 if v.advanced else 45) * weights[i]
            elif i in theirs:
                score -= 35 * weights[i]
            else:
                change = potential(f, hand) - original[i]
                score += weights[i] * change * (0.26 if f == v.flags[i] else 1.0)
                score += weights[i] * 7 * (len(v.flags[i].sides[1 - p]) - len(f.sides[1 - p]))
        if m.card in TACTICS:
            score -= 4 + 3 * (v.played[p] == v.played[1 - p])
        choices.append(Candidate(m, g, score, False, danger))
    safe = [x for x in choices if not x.danger]
    return sorted(safe or choices, key=lambda x: -x.score)


def tactical(v: View, moves: tuple[Move, ...]) -> Move:
    if len(moves) == 1 or v.phase != "play":
        return housekeeping(v, moves)
    return candidates(v, moves)[0].move


def margin(g: Game, p: int, hand: list[str]) -> float:
    """Compare attainable formations with this sampled opposing Troop hand."""
    total = 0.0
    weights = priorities(tuple(f.owner for f in g.flags), p)
    for i, f in enumerate(g.flags):
        a, b = f.sides[p], f.sides[1 - p]
        if f.owner != -1 or not (a or b):
            continue
        ours = best(a, (c for c in g.hands[p] if c in VALUE), f.size, f.fog)
        other = best(b, (c for c in hand if c in VALUE), f.size, f.fog)
        left, right = f.size - len(a), f.size - len(b)
        favored = ours > other or (ours == other and left < right)
        total += weights[i] * (1 if favored else -1) / (1 + max(left, right))
    return total


def probabilistic(seed: int = 0, samples: int = 8) -> Policy:
    rng = Random(seed)
    if samples < 1:
        raise ValueError("Need a positive sample count")

    def choose(v: View, moves: tuple[Move, ...]) -> Move:
        if len(moves) == 1 or v.phase != "play":
            return housekeeping(v, moves)
        options = candidates(v, moves)[:5]
        if len(options) == 1:
            return options[0].move
        hands = [sample(v, rng).hands[1 - v.player] for _ in range(samples)]
        return max(
            options,
            key=lambda x: x.score + 16 * sum(margin(x.game, v.player, h) for h in hands) / samples,
        ).move

    return choose
