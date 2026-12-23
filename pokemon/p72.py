"""Compare sixteen-member evolution with equal-budget independent local edits."""

import argparse
from pathlib import Path

from pokemon.p71 import run as run_refinement
from pokemon.p72_builds import WideRefinement


def run(deps, out, workers=14):
    run_refinement(
        deps,
        out,
        sampler_type=WideRefinement,
        study="P72",
        workers_count=workers,
        timeout=2400,
        max_starts=55230,
        extra_files=("p72.py", "p72_builds.py"),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=14)
    args = cli.parse_args()
    run(args.deps, args.out, args.workers)
