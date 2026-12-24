"""Small strategies described relative to a fixed set of table instructions."""

from collections import Counter
from functools import lru_cache

from .agent import Policy
from .game import Flag, Move, View
from .rules import VALUE, best

# The prefix code includes the terminating zero, even for the empty list.
BOOK = {
    "high": ("1000", "Play the highest number."),
    "center": ("1001", "Play closest to the center."),
    "build": ("1010", "Prefer the flag where you have the most cards."),
    "contest": ("1011", "Prefer the flag where your opponent has the most cards."),
    "pair": ("11000", "Match a number already on your side."),
    "color": ("11001", "Match a color already on your side."),
    "neighbor": ("11010", "Play next to a flag you own."),
    "run": ("11011", "Extend a same-color run on your side, with no gaps."),
    "formation": (
        "11100000",
        "Aim for the strongest formation you can make from your hand, breaking ties by total.",
    ),
}
type Program = tuple[str, ...]


def encode(program: Program) -> str:
    return "".join(BOOK[k][0] for k in program) + "0"


def decode(code: str) -> Program:
    result = []
    while code != "0":
        for name, (prefix, _) in BOOK.items():
            if code.startswith(prefix):
                result.append(name)
                code = code[len(prefix) :]
                break
        else:
            raise ValueError("Unknown or incomplete policy")
    return tuple(result)


@lru_cache(maxsize=32768)
def attainable(side: tuple[str, ...], card: str, hand: tuple[str, ...], size: int, fog: bool):
    return best(side + (card,), (c for c in hand if c != card), size, fog)


def narrow(
    key: str, options: list[Move], flags: tuple[Flag, ...], p: int, hand: tuple[str, ...]
) -> list[Move]:
    """Keep all ties. Each instruction sees only the remaining choices."""

    def rank(m: Move):
        f = flags[m.target]
        side = f.sides[p]
        c = m.card
        if key == "high":
            return VALUE[c]
        if key == "center":
            return -abs(m.target - 4)
        if key == "build":
            return len(side)
        if key == "contest":
            return len(f.sides[1 - p])
        if key == "pair":
            return any(VALUE[x] == VALUE[c] for x in side)
        if key == "color":
            return any(x[0] == c[0] for x in side)
        if key == "neighbor":
            return any(flags[j].owner == p for j in (m.target - 1, m.target + 1) if 0 <= j < 9)
        if key == "run":
            if not side or any(x[0] != c[0] for x in side):
                return False
            vals = [VALUE[x] for x in side + (c,)]
            return max(vals) - min(vals) == len(side)
        if key == "formation":
            return attainable(side, c, hand, f.size, f.fog)
        raise ValueError(key)

    scores = list(map(rank, options))
    top = max(scores)
    return [m for m, s in zip(options, scores, strict=True) if s == top]


def short(program: Program, stats: Counter[str] | None = None) -> Policy:
    encode(program)

    def choose(v: View, moves: tuple[Move, ...]) -> Move:
        if v.phase == "claim":
            return moves[0]
        if v.phase == "draw":
            return next((m for m in moves if m.card == "troop"), moves[0])
        if v.phase != "play":
            raise ValueError("This player never uses Scout")
        options = [m for m in moves if m.card in VALUE]
        if not options:
            return Move("pass")
        hand = tuple(c for c in v.hand if c in VALUE)
        if stats is not None:
            stats["plays"] += 1
        for key in program:
            if len(options) == 1:
                break
            kept = narrow(key, options, v.flags, v.player, hand)
            if stats is not None:
                stats[key + ".used"] += 1
                stats[key + ".placements"] += len(options)
                stats[key + ".narrowed"] += int(len(kept) < len(options))
                stats[key + ".changed"] += int(kept[0] != options[0])
            options = kept
        if stats is not None:
            stats["ties"] += int(len(options) > 1)
        return options[0]

    return choose
