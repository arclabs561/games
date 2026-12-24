"""BL6. A reveal must break every winning completion, so start with one."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

from .attention import base, grouped
from .game import Move, View
from .rules import COLORS, VALUE, Rank, best
from .sim import play
from .strategy import tactical
from .sweep import first_win


def recover(side: tuple[str, ...], pool: tuple[str, ...], size: int, rank: Rank):
    """Recover a strongest completion from its category and sum, ordinary Troops only."""
    need = size - len(side)
    kind, total = rank
    values = {VALUE[c] for c in side}
    if kind == 3:
        return tuple(c for c in pool if VALUE[c] == total // size)[:need]
    if kind in (4, 1):
        start = (total - size * (size - 1) // 2) // size
        missing = set(range(start, start + size)) - values
        for color in (side[0][0] if side else COLORS) if kind == 4 else ("",):
            choices = {VALUE[c]: c for c in pool if c.startswith(color)}
            if missing <= choices.keys():
                return tuple(choices[n] for n in sorted(missing))
    elif kind == 2:
        for color in side[0][0] if side else COLORS:
            add = tuple(
                sorted((c for c in pool if c[0] == color), key=VALUE.__getitem__, reverse=True)[
                    :need
                ]
            )
            if len(add) == need and sum(VALUE[c] for c in side + add) == total:
                return add
    elif kind == 0:
        return tuple(sorted(pool, key=VALUE.__getitem__, reverse=True)[:need])
    raise AssertionError((side, pool, size, rank))


def prepare(v: View, full: set[int], stats: Counter[str]):
    fixed = set()
    needed = {}
    p = v.player
    pool = v.unseen()
    times = {c: t for c, _, t in v.placements}
    for i in sorted(full):
        f = v.flags[i]
        mine, other = f.sides[p], f.sides[1 - p]
        a = best(mine, (), f.size, f.fog)
        b = best(other, pool, f.size, f.fog)
        if a > b or (
            a == b
            and (len(other) < f.size or max(times[c] for c in mine) < max(times[c] for c in other))
        ):
            fixed.add(i)
        elif len(other) < f.size:
            if not all(c in VALUE for c in other):
                stats["fallback"] += 1
                continue
            cards = recover(other, pool, f.size, b)
            stats["recovered"] += 1
            stats["witness_cards"] += len(cards)
            needed[i] = tuple(c for c in cards if c in v.hand)
            stats["kept"] += len(needed[i])
    stats["peak"] = max(stats["peak"], sum(map(len, needed.values())))
    return fixed, needed


def witness(v: View, moves: tuple[Move, ...]):
    troops = tuple(m for m in moves if m.card in VALUE) if v.phase == "play" else ()
    if not troops or v.advanced:
        return base(v, moves)
    stats = Counter()
    return first_win(v, troops, stats, prepare=prepare) or grouped(v, troops, stats)


def deal(seed: int):
    old = Counter()
    new = Counter()

    def observe(v: View, moves: tuple[Move, ...]):
        troops = tuple(m for m in moves if m.card in VALUE) if v.phase == "play" else ()
        if troops:
            new["turns"] += 1
            before = old["remote"] - new["remote"]
            expected = first_win(v, troops, old)
            if first_win(v, troops, new, prepare=prepare) != expected:
                raise AssertionError((seed, v.turn, expected))
            new["wins"] += expected is not None
            if old["remote"] - new["remote"] > before and not new["example_turn"]:
                new["example_turn"] = v.turn
        return base(v, moves)

    for players in ((observe, tactical), (tactical, observe)):
        play(*players, seed=seed)
    for k in ("local", "current", "skipped"):
        if old[k] != new[k]:
            raise AssertionError(k)
    new["original"] = old["remote"]
    return dict(new)


def summarize(rows):
    counts = Counter()
    for row in rows:
        counts.update(row)
    counts.pop("example_turn", None)
    counts["peak"] = max(r.get("peak", 0) for r in rows)
    rng = Random(526)
    ratios = []
    for _ in range(10000):
        sample = rng.choices(rows, k=len(rows))
        den = sum(r.get("original", 0) for r in sample)
        if den:
            ratios.append(1 - sum(r.get("remote", 0) for r in sample) / den)
    ratios.sort()
    n = len(ratios)
    return dict(
        counts=dict(counts),
        saved=1 - counts["remote"] / counts["original"] if counts["original"] else None,
        ci=[ratios[int(n * 0.025)], ratios[int(n * 0.975)]] if n else [],
        excluded=10000 - n,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", required=True)
    rev = parser.parse_args().commit
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(deal, range(52000, 52096)))
    summary = summarize(rows)
    print(summary)
    (Path(__file__).with_name("results") / "witness.json").write_text(
        json.dumps(dict(commit=rev, start=52000, rows=rows, summary=summary), separators=(",", ":"))
        + "\n"
    )
