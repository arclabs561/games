"""BL4. Find short priority lists and evaluate the frozen choice on new deals."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path
from statistics import fmean

from .agent import greedy
from .benchmark import primary, score
from .short import BOOK, Program, encode, short
from .sim import play
from .strategy import tactical


def block(job: tuple[Program, int, int, bool]):
    program, start, n, strong = job
    stats: Counter[str] = Counter()
    player = short(program, stats)
    other = tactical if strong else greedy
    pairs = []
    for seed in range(start, start + n):
        outcomes = ""
        for seat in (0, 1):
            g = play(*((other, player) if seat else (player, other)), seed=seed)
            if g.winner is None:
                outcomes += "S" if g.stalled else "T"
            else:
                outcomes += "W" if g.winner == seat else "L"
        pairs.append(outcomes)
    return program, pairs, stats


def evaluate(
    pool: ProcessPoolExecutor, programs: list[Program], start: int, n: int, strong: bool = False
):
    jobs = [
        (p, i, min(4, start + n - i), strong) for i in range(start, start + n, 4) for p in programs
    ]
    results = {p: [] for p in programs}
    metrics = {p: Counter() for p in programs}
    for p, batch, stats in pool.map(block, jobs):
        results[p].extend(batch)
        metrics[p].update(stats)
    return [
        dict(
            program=p,
            bits=len(encode(p)),
            code=encode(p),
            start=start,
            pairs=pairs,
            score=fmean(map(score, pairs)),
            usage=dict(metrics[p]),
        )
        for p, pairs in results.items()
    ]


def winners(rows):
    result = {}
    for row in sorted(rows, key=lambda r: (r["bits"], -r["score"], r["program"])):
        result.setdefault(row["bits"], row)
    return list(result.values())


def frontier(rows):
    record = -1.0
    for row in winners(rows):
        if row["score"] > record:
            record = row["score"]
            yield row


def select(rows, tolerance: float = 0.05):
    if not 0 <= tolerance <= 1:
        raise ValueError("Expected a fraction")
    threshold = max(r["score"] for r in rows) - tolerance
    return next(r for r in frontier(rows) if r["score"] >= threshold)


def run(commit: str):
    with ProcessPoolExecutor(max_workers=4) as pool:
        initial = [p for n in range(3) for p in permutations(BOOK, n)]
        train = evaluate(pool, initial, 38100, 12)
        parents = winners([r for r in train if len(r["program"]) == 2])
        children: list[Program] = [
            (*r["program"], k) for r in parents for k in BOOK if k not in r["program"]
        ]
        train += evaluate(pool, children, 38100, 12)
        finalists = [r["program"] for r in winners(train)]
        print("Search", len(train), finalists, flush=True)
        valid = evaluate(pool, finalists, 38200, 32)
        picked = select(valid)["program"]
        print("Frozen", picked, [(r["bits"], r["score"]) for r in valid], flush=True)
        test = evaluate(pool, finalists, 38300, 96)
        chosen = next(r for r in test if r["program"] == picked)
        transfer = evaluate(pool, [picked], 38400, 32, True)[0]
        return dict(
            commit=commit,
            book=BOOK,
            train=train,
            validation=valid,
            selected=picked,
            test=test,
            primary=primary(chosen["pairs"]),
            tactical=transfer,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    output = Path(__file__).with_name("results") / "compression.json"
    output.write_text(json.dumps(run(parser.parse_args().commit), indent=1) + "\n")
