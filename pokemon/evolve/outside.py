"""Today's leaders against a trained network from outside.

Leaders are bred to beat each other, so their own contests cannot tell whether they get better at Pokémon.
Kakuna never breeds and no edit is judged by it. The teams, seeds and Kakuna's luck are the same each time, so two leaders
can be compared battle by battle. It needs KAKUNA_HOME, see `outside_player.js`.
"""

import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

from pokemon.evolve import battles, inside


def jobs(
    out: Path, teams: dict, players: dict, contests: int, think: dict | None = None
) -> list[dict]:
    """Every player on both sides of the same contests, in random teams that no search has touched."""
    rows = []
    for g, t in teams.items():
        rng = np.random.default_rng([137, *g.encode()])
        for k in range(contests):
            a, b = ([t.pool.sets[i] for i in trio] for trio in t.draw(rng, 2))
            seed = rng.integers(2**16, size=4).tolist()
            luck, other = rng.integers(2**32, size=2).tolist()
            for i, file in players.items():
                # Battles are kept by name, so other settings need another name.
                name = str(i) if think is None else f"{i}-ahead-{sha256(json.dumps(think, sort_keys=True).encode()).hexdigest()[:8]}"  # fmt: skip
                local = out / f"{name}-{g}.js"
                more = None if think is None else think | dict(sets=t.pool.sets)
                local.write_text(f"module.exports = require({json.dumps(str(battles.HERE / 'local'))})({json.dumps(str(file))}, {json.dumps(more)});\n")  # fmt: skip
                for seat, (mine, foe) in enumerate(((a, b), (b, a))):
                    request = dict(job="play", rules=t.pool.spec["rules"]["simulator"], turns=1000, choices="entrant", team=mine, rival=foe, seed=seed,
                                   player=f"local:{name}", localPlayers={f"local:{name}": str(local)}, aiSeed=luck, rivalPlayer="kakuna", rivalAiSeed=other)  # fmt: skip
                    rows.append(dict(job=[name, g, k, seat], request=request))
    return sorted(rows, key=lambda x: x["job"][2])


def check(out: Path, teams: dict, players: dict, contests: int, count: int, think=None) -> dict:
    """The share of battles each player wins against Kakuna, its error and the battles behind it. Finished battles are kept."""
    if not contests:
        return {}
    if not os.environ.get("KAKUNA_HOME"):
        print("No contests against Kakuna: KAKUNA_HOME is not set", flush=True)
        return {}
    out.mkdir(exist_ok=True)
    players = {i: Path(f).resolve() for i, f in players.items()}
    if not (out / "code").exists():
        inside.build(next(iter(players.values())), out / "code")
    asked, rows = out / "jobs.jsonl", out / "rows.jsonl"
    asked.write_text("".join(json.dumps(x) + "\n" for x in jobs(out.resolve(), teams, players, contests, think)))  # fmt: skip
    inside.play(out / "code", asked, rows, count)
    wins: dict = {}
    wanted = {tuple(json.loads(x)["job"]) for x in asked.open()}
    for x in map(json.loads, rows.open()) if rows.exists() else ():
        name, g, k, _ = x["job"]
        if tuple(x["job"]) in wanted:
            wins.setdefault(name, {}).setdefault((g, k), []).append(100 * x["won"])
    result = {}
    for name, some in wins.items():
        # Both sides of a contest share their teams, so a contest is one observation.
        w = np.array([np.mean(x) for x in some.values() if len(x) == 2])
        if len(w) > 1:
            result[name] = dict(won=round(float(w.mean()), 1), error=round(float(w.std(ddof=1)) / len(w) ** 0.5, 1), contests=len(w))  # fmt: skip
    return result
