"""Reproducible hypothetical three-on-three singles under generations one to nine."""

import argparse
import json
import subprocess
from pathlib import Path

from pokemon.frontier_setup import checkout, verify_engine
from pokemon.sources import SHOWDOWN_COMMIT


def run(deps, generation, seed):
    if type(generation) is not int or not 1 <= generation <= 9:
        raise ValueError("Generation must be 1 through 9")
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("Seed must be uint32")
    engine = Path(deps).resolve() / "showdown"
    checkout(engine, "", SHOWDOWN_COMMIT)
    compiled = verify_engine(engine / "dist/sim")
    result = json.loads(
        subprocess.check_output(
            [
                "node",
                str(Path(__file__).with_suffix(".js")),
                str(engine / "dist/sim"),
                str(generation),
                str(seed),
            ],
            text=True,
            timeout=30,
        )
    )
    return dict(result, engine=SHOWDOWN_COMMIT, compiled=compiled)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--generation", choices=["all", *map(str, range(1, 10))], default="all")
    cli.add_argument("--seed", type=int, default=0)
    args = cli.parse_args()
    generations = range(1, 10) if args.generation == "all" else [int(args.generation)]
    print(json.dumps([run(args.deps, g, args.seed) for g in generations]))
