"""Formation bounds using public evidence only. Troops are R1 through P10."""

from collections.abc import Iterable
from functools import cache, lru_cache
from itertools import permutations

COLORS = "RBGYOP"
TROOPS = tuple(f"{c}{v}" for v in range(10, 0, -1) for c in COLORS)
VALUE = {c: int(c[1:]) for c in TROOPS}
LEADERS = ("Alexander", "Darius")
WILD = {**dict.fromkeys(LEADERS, 10), "Cavalry": 8, "Shields": 3}
ENV = ("Fog", "Mud")
TACTICS = (*WILD, *ENV, "Scout", "Redeploy", "Deserter", "Traitor")
type Rank = tuple[int, int]


@cache
def fits(wild: tuple[str, ...], slots: tuple[int, ...], missing: tuple[int, ...]) -> bool:
    """Match wild cards to distinct positions in a straight."""
    return any(
        set(missing) <= set(assignment)
        and all(allowed(c, v) for c, v in zip(wild, assignment, strict=True))
        for assignment in permutations(slots, len(wild))
    )


def allowed(c: str, v: int) -> bool:
    return v <= WILD[c] and (c != "Cavalry" or v == 8)


def best(
    cards: tuple[str, ...], pool: Iterable[str] = (), size: int = 3, fog: bool = False
) -> Rank:
    """Strongest completion from distinct pool troops. Empty pool scores a full side."""
    return _rank(cards, tuple(pool) if len(cards) < size else (), size, fog)


@lru_cache(maxsize=16384)
def _rank(cards: tuple[str, ...], pool: tuple[str, ...], size: int, fog: bool) -> Rank:
    need = size - len(cards)
    if need < 0:
        raise ValueError("Overfull side")
    available = sorted(pool, key=VALUE.__getitem__, reverse=True) if need else []
    if len(available) < need:
        return (-1, 0)
    wild = tuple(c for c in cards if c in WILD)
    values = [VALUE[c] for c in cards if c in VALUE]
    total = sum(values) + sum(WILD[c] for c in wild)
    high = total + sum(VALUE[c] for c in available[:need])
    if fog:
        return (0, high)
    colors = {c[0] for c in cards if c in VALUE}

    def straight(options: list[str]) -> int:
        if len(set(values)) != len(values):
            return 0
        have = {VALUE[c] for c in options}
        for top in range(10, size - 1, -1):
            run = range(top - size + 1, top + 1)
            if not all(v in run for v in values):
                continue
            empty = tuple(v for v in run if v not in values)
            # Match wilds first to ranks absent from the pool.
            missing = tuple(v for v in empty if v not in have)
            if len(missing) > len(wild):
                continue
            if fits(wild, empty, missing):
                return sum(run)
        return 0

    flush = 0
    wedge = 0
    if len(colors) <= 1:
        for color in colors or COLORS:
            suited = [c for c in available if c[0] == color]
            if len(suited) >= need:
                wedge = max(wedge, straight(suited))
                flush = max(flush, total + sum(VALUE[c] for c in suited[:need]))
    if wedge:
        return (4, wedge)
    if len(set(values)) <= 1:
        for v in values[:1] or range(10, 0, -1):
            if all(allowed(c, v) for c in wild) and sum(VALUE[c] == v for c in available) >= need:
                return (3, v * size)
    if flush:
        return (2, flush)
    run = straight(available)
    return (1, run) if run else (0, high)


def won(flags: tuple[int, ...], player: int) -> bool:
    return flags.count(player) >= 5 or any(flags[i : i + 3] == (player,) * 3 for i in range(7))
