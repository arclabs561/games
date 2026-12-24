"""Play the BL2 design through the public TypeScript plugin API."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

from .benchmark import primary, score

ROOT = Path(__file__).resolve().parent
DESIGN = (
    ("tactical", "standard", 18100, 64),
    ("tactical", "advanced", 18200, 16),
    ("search", "standard", 18300, 16),
)


def batch(opponent: str, mode: str, start: int, script: str = "ts/pair.ts") -> list[str]:
    seeds = list(range(start, start + 4))
    out = subprocess.run(
        ["node", script, opponent, mode, *map(str, seeds)],
        cwd=ROOT,
        env={**os.environ, "PYTHON": sys.executable},
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    pairs = []
    for seed, line in zip(seeds, out.stdout.splitlines(), strict=True):
        code, result = line.split()
        if int(code) != seed or len(result) != 2 or set(result) - set("WLST"):
            raise ValueError(f"Malformed result {line!r}")
        pairs.append(result)
    return pairs


def run(commit: str, design=DESIGN, script: str = "ts/pair.ts"):
    series = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for opponent, mode, start, count in design:
            tasks = [
                pool.submit(batch, opponent, mode, i, script)
                for i in range(start, start + count, 4)
            ]
            pairs = [pair for task in tasks for pair in task.result()]
            games = "".join(pairs)
            series.append(
                dict(
                    opponent=opponent,
                    mode=mode,
                    start=start,
                    pairs=pairs,
                    counts={c: games.count(c) for c in "WLST"},
                    score=fmean(map(score, pairs)),
                )
            )
            print(opponent, mode, series[-1]["counts"], flush=True)
    first = series[0]["pairs"]
    assert isinstance(first, list)
    return dict(commit=commit, series=series, primary=primary(first))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    output = ROOT / "results" / "planner.json"
    output.write_text(json.dumps(run(parser.parse_args().commit), indent=2) + "\n")
