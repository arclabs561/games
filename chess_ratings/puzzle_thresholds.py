"""Does a puzzle have a unique half-probability rating? Use only R1 validation curves.

uv run python -m chess_ratings.puzzle_thresholds --repo .
"""

import argparse
import gzip
import json
import subprocess
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np

SOURCE = "f30cb230e24ab967968cf0a772d32e4c9f4b1450"
GRID = tuple(range(400, 3001, 100))
OUT = Path(__file__).parent / "results/puzzle-thresholds.json"


def validation(repo: Path):
    """Read only the selected puzzles' move probabilities from each archived shard."""
    seen = set()
    for i in range(1, 21):

        def read(name: str, i=i) -> bytes:
            path = f"runs/R1-curves/44824743172/seed-{i}/{name}"
            return subprocess.check_output(["git", "-C", str(repo), "show", f"{SOURCE}:{path}"])

        meta = json.loads(read(f"curves-{i}.json"))
        assert meta["plan"] == "experiments/plans/R1.md"
        assert (
            meta["checkpoint_sha256"]
            == "ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f"
        )
        assert meta["split"]["revision"] == "461725966ea46898ec6481372a6326de3281bfbd"
        rows = [
            json.loads(line) for line in gzip.decompress(read(f"rows-{i}.jsonl.gz")).splitlines()
        ]
        with np.load(BytesIO(read(f"curves-{i}.npz")), allow_pickle=False) as data:
            assert tuple(data["grid"]) == GRID
            curves = data["logp"]
            indices = {str(pid): j for j, pid in enumerate(data["ids"])}
            starts = np.r_[0, np.cumsum(data["lengths"])]
            assert curves.shape == (starts[-1], len(GRID))
            assert len(indices) == len(rows) == meta["puzzles"]
            for row in rows:
                if row["set"] != "val":
                    continue
                pid = row["PuzzleId"]
                assert pid not in seen
                seen.add(pid)
                j = indices[pid]
                logp = curves[starts[j] : starts[j + 1]].astype(float)
                assert len(logp) == min(len(row["Moves"].split()) // 2, 8)
                assert np.isfinite(logp).all() and (logp <= 0).all()
                yield pid, logp
    assert len(seen) == 10000


def classify(prob):
    """Count changes of side at 1/2, treating an exact hit as reaching the threshold."""
    above = np.asarray(prob) >= 0.5
    changes = np.count_nonzero(above[1:] != above[:-1])
    if not changes:
        return "always at or above" if above[0] else "always below"
    if changes == 1:
        return "down once" if above[0] else "up once"
    return "multiple"


def analyze(rows):
    counts = Counter()
    middle = Counter()
    by_length = defaultdict(Counter)
    examples = {}
    starts_high_and_crosses = 0
    ends_low_after_rising = 0
    for pid, logp in rows:
        p = np.exp(logp.sum(axis=0))
        kind = classify(p)
        counts[kind] += 1
        middle[classify(p[GRID.index(600) : GRID.index(2600) + 1])] += 1
        by_length[str(min(len(logp), 4))][kind] += 1
        starts_high_and_crosses += int(p[0] >= 0.5 and p.min() < 0.5)
        ends_low_after_rising += int(p[0] < 0.5 and p.max() >= 0.5 and p[-1] < 0.5)
        if kind in ("down once", "multiple"):
            # Pick the clearest illustration by distance on both sides of one half.
            margin = min(0.5 - p.min(), p.max() - 0.5)
            if kind not in examples or margin > examples[kind]["margin"]:
                examples[kind] = {
                    "id": pid,
                    "margin": float(margin),
                    "moves": len(logp),
                    "probabilities": p.round(6).tolist(),
                    "conditional_by_move": np.exp(logp).round(6).tolist(),
                }
    return {
        "source": SOURCE,
        "split": "val",
        "grid": list(GRID),
        "curves": sum(counts.values()),
        "counts": dict(counts),
        "ratings_600_to_2600": dict(middle),
        "by_moves_4_or_more_pooled": dict(by_length),
        "starts_high_and_crosses": starts_high_and_crosses,
        "ends_low_after_rising": ends_low_after_rising,
        "examples": examples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    result = analyze(validation(parser.parse_args().repo))
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
