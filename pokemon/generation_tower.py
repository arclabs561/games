"""Reproducible hypothetical three-on-three singles under generations one to nine."""

import argparse
import json
import subprocess
from pathlib import Path

from pokemon.frontier_setup import checkout, verify_engine
from pokemon.sources import SHOWDOWN_COMMIT


def run(deps, generation, seed, *, opponent=None):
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
                *([json.dumps(opponent)] if opponent is not None else []),
            ],
            text=True,
            timeout=30,
        )
    )
    return dict(result, engine=SHOWDOWN_COMMIT, compiled=compiled)


def tower(deps, generation, seed, rounds):
    """Heal a fixed party between seeded opponents and stop on the first non-win."""
    if type(rounds) is not int or not 1 <= rounds <= 10:
        raise ValueError("Rounds must be 1 through 10")
    # The ordinary fixture defines the fixed player party without scored practice.
    initial = run(deps, generation, seed)
    team = initial["teams"][0]
    battles = []
    for index in range(7 * rounds):
        battle_seed = (seed + 0x9E3779B9 * (index + 1)) & 0xFFFFFFFF
        battle = run(deps, generation, battle_seed, opponent=dict(team=team, round=index // 7))
        battles.append(battle)
        if battle["capped"] or battle["winner"] != "p1":
            break
    wins = sum(b["winner"] == "p1" and not b["capped"] for b in battles)
    return dict(
        generation=generation,
        seed=seed,
        rounds=rounds,
        wins=wins,
        completed=wins == rounds * 7,
        team=team,
        battles=battles,
        limits=[
            "Hypothetical seven-match rounds, maximum ten rounds",
            "Player party is healed and PP restored after each win",
            "Opponents use the same three species with seeded order and imperfect IVs",
            "Opponent IV lower bounds rise from zero to 27 across rounds; early-generation DVs remain coupled",
            "Higher IV bounds do not guarantee every successive opponent is harder",
            "No cartridge opponent pool, rewards, special bosses or acquisition model",
        ],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--generation", choices=["all", *map(str, range(1, 10))], default="all")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--rounds", type=int, help="Seven matches per round, from 1 to 10")
    args = cli.parse_args()
    generations = range(1, 10) if args.generation == "all" else [int(args.generation)]
    print(
        json.dumps(
            [
                run(args.deps, g, args.seed)
                if args.rounds is None
                else tower(args.deps, g, args.seed, args.rounds)
                for g in generations
            ]
        )
    )
