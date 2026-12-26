"""A table of what each choice is worth in positions of a leader's battles, to score many edits without battles.

At each position every legal option is played to the end of the battle from the true state, with the leader
playing on. The option's advantage is what it ends with over what the leader's own choice ends with. To first order,
an edited program gains per battle the sum over the leader's positions of the advantage of the option it picks there.
So an edit is scored by asking what it would choose, which needs no battle. The table judges and does not play, so it
may see everything. Its luck goes into every score, so what it ranks high must still win new battles.
"""

import json
from pathlib import Path

import numpy as np


def make(world, player: Path, slots: list[dict], positions: int, repeats: int, seed: int) -> dict:
    """The table of `player` over both sides of each slot, at up to `positions` of its choices per battle."""
    asked = [
        dict(job="table", rules=x["rules"], turns=300, player=str(player), against=world.path(x["rival"]),
             positions=positions, repeats=repeats, seed=seed,
             games=[dict(team=a, rival=b, seed=x["seed"], pick=seed * 1_000_003 + 2 * k + side)
                    for side, (a, b) in enumerate(((x["x"], x["y"]), (x["y"], x["x"])))])
        for k, x in enumerate(slots)
    ]  # fmt: skip
    met, rows, start = [], [], 0
    for x, r in zip(slots, world.workers.ask(asked, 600), strict=True):
        if "ok" not in r:
            raise RuntimeError(f"{player} failed against {world.path(x['rival'])}: {r['error']}")
        for game in r["ok"]:
            for row in game["rows"]:
                rows.append(row | dict(at=start + row["at"], advantage=np.array(row["advantage"])))
            met.append(game["met"])
            start += len(game["met"])
    states = world.out / "table.json"
    states.write_text(json.dumps(met))
    return dict(states=states, rows=rows, battles=len(met))


def choices(world, table: dict, files: list[Path]) -> list:
    """What each program picks in the positions of the table, or its error."""
    # A worker reads the positions once per request, so each gets many programs.
    size = max(1, min(50, -(-len(files) // world.workers.count)))
    parts = [files[i : i + size] for i in range(0, len(files), size)]
    asked = [
        dict(job="choices", states=str(table["states"]), players=list(map(str, p))) for p in parts
    ]
    return [
        x
        for part, r in zip(parts, world.workers.ask(asked, 600), strict=True)
        for x in r.get("ok", ["stopped"] * len(part))
    ]


def score(table: dict, picks: list) -> float:
    """What a program that makes these `picks` is expected to add per battle, in points of health."""
    total = sum(x["weight"] * x["advantage"][picks[x["at"]]].mean() for x in table["rows"])
    return float(100 * total / table["battles"])


def scores(world, table: dict, files: list[Path]) -> np.ndarray:
    """The score of each program, or NaN for one that failed."""
    got = choices(world, table, files)
    return np.array([score(table, p) if isinstance(p, list) else np.nan for p in got])
