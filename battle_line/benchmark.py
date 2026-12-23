"""BL1 paired-deal experiment. See experiments/plans/BL1.md."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from statistics import fmean, pstdev

from .search import train
from .sim import play, policy


def pair(job: tuple[str, str, int, tuple[float, ...]]) -> str:
    name, other, deal, weights = job
    scores = ""
    for seat in (0, 1):
        players = [policy(other, deal + 70000, 8, ()), policy(other, deal + 70001, 8, ())]
        players[seat] = policy(name, deal + 70000 + seat, 8, weights)
        g = play(*players, seed=deal)
        if g.winner is None:
            scores += "S" if g.stalled else "T"
        else:
            scores += "W" if g.winner == seat else "L"
    return scores


def score(pair: str) -> float:
    return (2 + pair.count("W") - pair.count("L")) / 4


def primary(pairs: list[str]):
    diffs = [score(x) - 0.5 for x in pairs]
    effect = fmean(diffs)
    flips = Random(812)
    hits = sum(
        abs(sum(x * flips.choice((-1, 1)) for x in diffs)) >= abs(sum(diffs)) for _ in range(10000)
    )
    rng = Random(813)
    boot = sorted(fmean(rng.choices(diffs, k=len(diffs))) for _ in range(10000))
    return {"difference": effect, "p": (hits + 1) / 10001, "interval": [boot[249], boot[9749]]}


def run(commit: str):
    with ProcessPoolExecutor(max_workers=4) as pool:

        def series(name: str, other: str, start: int, count: int, w: tuple[float, ...] = ()):
            pairs = list(pool.map(pair, [(name, other, i, w) for i in range(start, start + count)]))
            return {
                "start": start,
                "opponent": other,
                "pairs": pairs,
                "score": fmean(map(score, pairs)),
            }

        main = series("tactical", "greedy", 4100, 64)
        reference = series("greedy", "greedy", 4100, 64)
        assert reference["score"] == 0.5
        result = {
            "commit": commit,
            "tactical": main,
            "reference": reference,
            "primary": primary(main["pairs"]),
        }
        for name in ("probabilistic", "search"):
            result[name] = series(name, "tactical", 4300, 8)
        models = []
        values: list[float] = []
        for seed, w in enumerate(pool.map(train, range(5))):
            stats = series("learned", "tactical", 4300, 8, w)
            values.append(stats["score"])
            models.append(dict(seed=seed, weights=w, **stats))
        values.sort()
        result["learned"] = {
            "runs": models,
            "mean": fmean(values),
            "sd": pstdev(values),
            "iqm": fmean(values[1:-1]),
        }
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    path = Path(__file__).with_name("results") / "benchmark.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(run(parser.parse_args().commit), indent=2) + "\n")
