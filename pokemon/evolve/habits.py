"""What general players do on the same positions: python -m pokemon.evolve.habits BATTLES PROGRAM.js...

Shares that show a player with a hole in it: one that never switches, never heals, or spends turns on moves
that do nothing. The positions come from `race.js` against `plan`, in Generations 2 to 4.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from pokemon.evolve import battles

RULES = ("gen2", "gen3", "gen4")


def table(states: list, picks: list) -> dict:
    """Shares over the turns on which the player was free to act."""
    free = [(s, s["actions"][k]) for s, k in zip(states, picks, strict=True) if not s["forced"]]
    can_leave = [(s, a) for s, a in free if any(x["kind"] == "switch" for x in s["actions"])]
    hurt = [
        (s, a)
        for s, a in free
        if s["mine"][s["active"]]["hp"] < 0.5 and any(x.get("heal", 0) > 0 for x in s["actions"])
    ]
    # Only turns with a useful move count, since a Pokémon can be left with none.
    useful = [(s, a) for s, a in free if any(x.get("works") for x in s["actions"])]
    return dict(
        switches=np.mean([a["kind"] == "switch" for _, a in can_leave]),
        wasted=np.mean([a["kind"] == "move" and not a["works"] for _, a in useful]),
        heals=np.mean([a.get("heal", 0) > 0 for _, a in hurt]) if hurt else np.nan,
        turns=len(free),
        hurt=len(hurt),
    )


def main() -> None:
    os.nice(19)
    count, programs = int(sys.argv[1]), sys.argv[2:]
    rng = np.random.default_rng(127)
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder).resolve()
        for i, p in enumerate(programs):
            (out / f"{i}.js").write_text(Path(p).read_text())
        workers = battles.Workers(out, 2)
        race = str(battles.HERE / "general/race.js")
        for rules in RULES:
            seeds = rng.integers(0, 65536, (2 * count, 4)).tolist()
            trios = workers.ask([dict(job="generated", rules=rules, seeds=seeds)])[0]["ok"]
            games = [
                dict(team=x, rival=y, seed=rng.integers(0, 65536, 4).tolist())
                for x, y in zip(trios[::2], trios[1::2], strict=True)
            ]
            ask = dict(job="states", rules=rules, turns=300, player=race, against="plan")
            met = workers.ask([ask | dict(games=games)])[0]["ok"]
            (out / "states.json").write_text(json.dumps(met))
            states = [s for battle in met for s in battle]
            players = [str(out / f"{i}.js") for i in range(len(programs))]
            asked = [
                dict(job="choices", states=str(out / "states.json"), players=[p]) for p in players
            ]
            for name, r in zip(programs, workers.ask(asked), strict=True):
                picks = r["ok"][0]
                if isinstance(picks, str):
                    print(rules, name, "failed:", picks)
                    continue
                t = table(states, picks)
                print(
                    f"{rules} {'/'.join(Path(name).parts[-3:]):28} switches {t['switches']:4.0%}  "
                    f"wasted {t['wasted']:5.1%}  heals when hurt {t['heals']:4.0%}  "
                    f"({t['turns']} turns, {t['hurt']} hurt)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
