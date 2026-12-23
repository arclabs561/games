"""P54. Rotate practice teams with the P53 search budget."""

import argparse
from pathlib import Path

from pokemon.p53 import run


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out, study=54)
