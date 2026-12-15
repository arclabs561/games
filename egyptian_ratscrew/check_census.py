"""Check small-deck outcomes with the Python rules engine, jumping between slaps.

Ordinary ranks of the same multiplicity may exchange names. Their orbits on
starting deals all have the same size. At later collections, rotate the seats
so the leader comes first. This preserves which outcomes are reachable when
every player has a positive chance at every slap.
"""

from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence

from egyptian_ratscrew.game import CHANCES, Card
from egyptian_ratscrew.termination import State, ended, moves, start
from egyptian_ratscrew.traps import components


def patterns(deck: Sequence[Card]) -> Iterator[tuple[Card, ...]]:
    """Generate one deal order per permitted renaming, without listing duplicates."""
    total = Counter(deck)
    ranks = sorted(total, key=str)
    remaining = dict(total)
    earlier: dict[Card, Card] = {}
    last: dict[int, Card] = {}
    for rank in ranks:
        if rank not in CHANCES:
            if total[rank] in last:
                earlier[rank] = last[total[rank]]
            last[total[rank]] = rank
    order: list[Card] = []

    def visit():
        if len(order) == len(deck):
            yield tuple(order)
        else:
            for rank in ranks:
                if not remaining[rank]:
                    continue
                if remaining[rank] == total[rank] and rank in earlier:
                    before = earlier[rank]
                    if remaining[before] == total[before]:
                        continue
                remaining[rank] -= 1
                order.append(rank)
                yield from visit()
                order.pop()
                remaining[rank] += 1

    yield from visit()


def normalize(state: State, counts: Counter[Card]) -> State:
    """Canonicalize a collected pile by rotation and ordinary-rank renaming."""
    if state.pile or state.challenger is not None or state.owed:
        raise ValueError("normalize only after collection or before the first card")
    names: dict[int, list[Card]] = defaultdict(list)
    for rank in sorted(counts, key=str):
        if rank not in CHANCES:
            names[counts[rank]].append(rank)
    assigned: dict[Card, Card] = {}

    def rename(rank: Card) -> Card:
        if rank in CHANCES:
            return rank
        if rank not in assigned:
            assigned[rank] = names[counts[rank]].pop(0)
        return assigned[rank]

    hands = state.hands[state.player :] + state.hands[: state.player]
    return start([tuple(map(rename, hand)) for hand in hands])


def classify(
    initial: Sequence[State], counts: Counter[Card], *, require_all: bool = False
) -> tuple[list[tuple[bool, bool]], bool]:
    """Which starts can finish, which can reach a trap, and can slaps persist in one?"""
    states = [normalize(s, counts) for s in initial]
    starts = len(initial)
    index = {s: i for i, s in enumerate(states)}
    edges: list[list[tuple[int | None, int]]] = []
    finishes, loops = set(), set()
    for number, state in enumerate(states):
        seen = set()
        edges.append([])
        while state not in seen:
            if ended(state) and (not require_all or not state.pile):
                finishes.add(number)
                break
            seen.add(state)
            options = moves(state)
            if len(options) > 1:
                for seat, child in options:
                    child = normalize(child, counts)
                    if child not in index:
                        index[child] = len(states)
                        states.append(child)
                    edges[number].append((seat, index[child]))
                break
            state = options[0][1]
        else:
            loops.add(number)

    with_slaps = False
    for group in components(list(range(len(states))), edges):
        members = set(group)
        if edges[group[0]] and all(t in members for i in group for _, t in edges[i]):
            loops.update(group)
            with_slaps = True
    reverse: list[list[int]] = [[] for _ in states]
    for i, out in enumerate(edges):
        for _, t in out:
            reverse[t].append(i)

    def reaches(targets: set[int]) -> set[int]:
        reached = set(targets)
        todo = list(targets)
        for t in todo:
            for i in reverse[t]:
                if i not in reached:
                    reached.add(i)
                    todo.append(i)
        return reached

    ends, infinite = reaches(finishes), reaches(loops)
    return [(i in ends, i in infinite) for i in range(starts)], with_slaps


def check(
    deck: Sequence[Card], players: int = 3, *, require_all: bool = False
) -> tuple[int, int, int, bool]:
    """Count certain endings, certain infinite games, mixed deals, and slap traps."""
    states = [start([d[i::players] for i in range(players)]) for d in patterns(deck)]
    outcomes, with_slaps = classify(states, Counter(deck), require_all=require_all)
    return (
        outcomes.count((True, False)),
        outcomes.count((False, True)),
        outcomes.count((True, True)),
        with_slaps,
    )
