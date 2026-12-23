"""Render actual unboosted stats and readable move names for recorded P46 teams."""

import argparse
import json
import subprocess
from pathlib import Path

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic


def build(deps):
    _, sim, compiled = verified_inputs(deps)
    rows = json.loads((HERE / "results/p46.json").read_bytes())["rows"]
    output = subprocess.check_output(
        ["node", str(HERE / "stat_card.js"), str(sim)],
        input=json.dumps(rows) + "\n",
        text=True,
        timeout=30,
    )
    return dict(
        rows=json.loads(output),
        compiled=compiled,
        notes=[
            "Stats are read before battle starts, so enemy abilities, stages and weather have not changed them.",
            "Generation I has one Special stat. Generation II has Special Attack and Special Defense but shares their DV.",
            "Generations I and II use DVs from 0 to 15. Showdown represents each as twice its DV in the IV input.",
            "Early-generation EV inputs are Showdown training contributions. They are not cartridge stat-experience totals or modern EV allocations. An input of 255 produces the maximum 63-point contribution at level 100. Every stat can receive this contribution independently.",
            "Modern IV and EV inputs apply from generation III. Actual stats also depend on base stats, nature and level.",
        ],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    atomic(args.out, build(args.deps))
