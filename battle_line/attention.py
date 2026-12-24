"""BL5. How much public evidence does a winning Troop play require?"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

from .agent import greedy
from .benchmark import score
from .game import Game, Move, View
from .rules import VALUE, best, won
from .short import attainable, short
from .sim import play
from .strategy import tactical

base = short(("formation", "contest"))
ARMS = ("short", "one", "all", "hold")


def grouped(v: View, moves: tuple[Move, ...], stats: Counter[str]):
    """Same ordering as short, scoring identical formation problems just once."""
    p = v.player
    h = tuple(c for c in v.hand if c in VALUE)
    reps = {}
    for m in moves:
        f = v.flags[m.target]
        key = (m.card, f.sides[p], f.size, f.fog)
        priority = (len(f.sides[1 - p]), -h.index(m.card), -m.target)
        if key not in reps or priority > reps[key][0]:
            reps[key] = (priority, m)
    stats["placements"] += len(moves)
    stats["grouped"] += len(reps)
    return max(
        (attainable(side, c, h, size, fog), priority, m)
        for (c, side, size, fog), (priority, m) in reps.items()
    )[2]


def scan(v: View, moves: tuple[Move, ...], stats: Counter[str]):
    """Enumerate provable wins for nested remote link budgets on this public view."""
    if v.advanced or v.phase != "play":
        raise ValueError("Standard play phase required")
    p = v.player
    public = Game.public_position(v)
    owners = tuple(f.owner for f in v.flags)
    fixed = {m.target for m in public.claims()}
    complete = [
        i
        for i, f in enumerate(v.flags)
        if f.owner < 0
        and len(f.sides[p]) == f.size
        and i not in fixed
        and len(f.sides[1 - p]) < f.size
    ]
    hand = tuple(c for c in v.hand if c in VALUE)
    pool = v.unseen()
    links = []
    tests = 0
    first = None
    for i in complete:
        f = v.flags[i]
        mine = best(f.sides[p], (), f.size, f.fog)
        for c in hand:
            tests += 1
            if mine >= best(f.sides[1 - p], (x for x in pool if x != c), f.size, f.fog):
                links.append((c, i))
                if first is None:
                    first = tests
    stats["remote_tests"] += tests
    stats["first_tests"] += first or tests
    stats["links"] += len(links)
    stats["linked_turns"] += bool(links)
    stats["multi"] += len(links) > 1
    wins = {k: [] for k in (0, 1, 2, 99)}
    previous = None
    remote = set()

    for m in moves:
        f = v.flags[m.target]
        local = f.size == len(f.sides[p]) + 1
        if local:
            stats["local_tests"] += 1
            a = best(f.sides[p] + (m.card,), (), f.size, f.fog)
            b = best(f.sides[1 - p], (x for x in pool if x != m.card), f.size, f.fog)
            local = a > b or (a == b and len(f.sides[1 - p]) < f.size)
        # A card-major rescan needs no cross-card links. Compare remote
        # flags once per card, then reuse the resulting mask for its targets.
        if previous != m.card:
            previous = m.card
            remote = {x.target for x in public.project(m).claims() if x.target != m.target}
            stats["rescan_flags"] += len(complete)
            stats["multi_remote_cards"] += len(remote - fixed) > 1
        if remote != fixed | {i for c, i in links if c == m.card}:
            raise AssertionError("Public replay disagrees with remote proof")
        for k, choices in wins.items():
            extra = fixed | {i for c, i in links[:k] if c == m.card}
            if local:
                extra.add(m.target)
            if won(tuple(p if i in extra else x for i, x in enumerate(owners)), p):
                choices.append(m)
    return wins, links


def player(arm: str, stats: Counter[str]):
    def decide(v: View, moves: tuple[Move, ...]):
        troops = tuple(m for m in moves if m.card in VALUE) if v.phase == "play" else ()
        if not troops:
            return base(v, moves)
        wins, links = scan(v, troops, stats)
        if arm == "short":
            m = base(v, moves)
            if grouped(v, troops, stats) != m:
                raise AssertionError("Grouping changed action")
            stats["turns"] += 1
            if wins[99]:
                stats["opportunities"] += 1
                stats["base_miss"] += m not in wins[99]
                for k in (0, 1, 2):
                    stats[f"miss{k}"] += not wins[k]
            return m
        options = wins[1 if arm == "one" else 99]
        if options:
            return options[0]
        if arm == "hold":
            revealing = {c for c, _ in links}
            safe = tuple(m for m in troops if m.card not in revealing)
            if safe and base(v, moves).card in revealing:
                stats["held"] += 1
                return base(v, safe)
        return base(v, moves)

    return decide


def deal(job: tuple[int, bool]):
    seed, strong = job
    other = tactical if strong else greedy
    outcomes = {}
    totals = Counter()
    for arm in ARMS:
        stats = Counter()
        agent = player(arm, stats)
        result = ""
        for seat in range(2):
            game = play(*((other, agent) if seat else (agent, other)), seed=seed)
            result += (
                ("S" if game.stalled else "T")
                if game.winner is None
                else ("W" if game.winner == seat else "L")
            )
        outcomes[arm] = result
        if arm == "short":
            totals.update(stats)
        if arm == "hold":
            totals["held"] = stats["held"]
    return [list(outcomes.values()), dict(totals)]


def interval(nums, dens):
    rng = Random(514)
    vals = []
    for _ in range(10000):
        ids = rng.choices(range(len(nums)), k=len(nums))
        den = sum(dens[i] for i in ids)
        if den:
            vals.append(sum(nums[i] for i in ids) / den)
    vals.sort()
    return dict(
        estimate=sum(nums) / sum(dens) if sum(dens) else None,
        ci=[vals[int(len(vals) * 0.025)], vals[int(len(vals) * 0.975)]] if vals else [],
        excluded=10000 - len(vals),
    )


def summarize(rows):
    counts = Counter()
    for _, stats in rows:
        counts.update(stats)
    primary = interval(
        [s.get("miss1", 0) for _, s in rows], [s.get("opportunities", 0) for _, s in rows]
    )
    pairs = [list(p) for p in zip(*(r[0] for r in rows), strict=True)]
    outcomes = {}
    for arm, series in zip(ARMS, pairs, strict=True):
        outcomes[arm] = dict(
            seats=[dict(Counter(s)) for s in zip(*series, strict=True)],
            score=sum(map(score, series)) / len(rows),
            delta=interval(
                [score(x) - score(y) for x, y in zip(series, pairs[0], strict=True)],
                [1] * len(rows),
            ),
        )
    return dict(counts=dict(counts), primary=primary, outcomes=outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", required=True)
    result: dict = dict(commit=parser.parse_args().commit, arms=ARMS, start=51000)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name, n in (("greedy", 128), ("tactical", 32)):
            rows = list(pool.map(deal, [(51000 + i, name == "tactical") for i in range(n)]))
            result[name] = dict(rows=rows, summary=summarize(rows))
            print(name, result[name]["summary"], flush=True)
    (Path(__file__).with_name("results") / "attention.json").write_text(
        json.dumps(result, separators=(",", ":")) + "\n"
    )
