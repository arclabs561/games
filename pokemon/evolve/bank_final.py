"""The final test of a run of `bank.py`, in contests that no choice of the run has seen.

python -m pokemon.evolve.bank_final OUT SEED LABEL [CONTESTS] [WORKERS]

LABEL is the number the run began with, so that its first teams can be made again. Every leader a line has had meets the
line's first program in the same contests: random teams, and only the old players and the starting programs as opponents,
since those stayed the same all along. Then the last teams meet the first ones, both played by the same leaders.
"""

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from pokemon.evolve import battles
from pokemon.evolve.coevolve import Teams


def ancestors(world, name: str) -> list[int]:
    """A line's leaders in the order they came, the starting program first."""
    return [i for i, x in enumerate(world.players) if x.get("line") == name]


def summary(gap: np.ndarray) -> dict:
    return dict(gain=round(float(gap.mean()), 2), error=round(float(gap.std(ddof=1) / len(gap) ** 0.5), 2))  # fmt: skip


def programs(world, rng, teams: dict, leaders: dict, contests: int) -> list[dict]:
    """How much more often each later leader wins than its line's first program, in points."""
    fixed = [i for i, x in enumerate(world.players) if x["how"] in ("anchor", "start")]
    weights = np.isin(np.arange(len(world.players)), fixed) / len(fixed)
    slots = world.slots(rng, teams, weights, contests, chosen=False)
    out = []
    for name in leaders:
        first, *later = ancestors(world, name)
        if not later:
            continue
        won = world.scores([Path(world.path(i)) for i in (first, *later)], slots)
        if np.isnan(won).any():
            raise RuntimeError(f"A leader of {name} failed in {int(np.isnan(won).sum())} contests")
        for i, w in zip(later, won[1:], strict=True):
            row = dict(line=name, leader=i, last=i == leaders[name], **summary(w - won[0]))
            for game, t in teams.items():
                here = [x["rules"] == t.pool.spec["rules"]["simulator"] for x in slots]
                row[game] = summary((w - won[0])[here])
            out.append(row)
    return out


def last_teams(world, rng, first: Teams, last: Teams, leaders: dict, contests: int) -> dict:
    """The share of contests that the last teams win against the first, beyond half, in points."""
    players = [world.path(i) for i in leaders.values()]
    asked = []
    for k in range(contests):
        new, old = (t.pool.team(t.now[rng.integers(len(t.now))]) for t in (last, first))
        seed, who = rng.integers(65536, size=4).tolist(), players[k % len(players)]
        games = [dict(team=a, rival=b, seed=seed) for a, b in ((new, old), (old, new))]
        asked.append(dict(job="match", rules=last.pool.spec["rules"]["simulator"], turns=300, player=who, against=who, games=games))  # fmt: skip
    rows = [r["ok"] for r in world.workers.ask(asked)]
    return summary(np.array([50 * (a[0] - b[0]) for a, b in rows]))


def main(out: Path, seed: int, label: int, contests: int = 5000, count: int = 6) -> dict:
    s = pickle.loads((out / "state.pkl").read_bytes())
    world, rng, begun = s["world"], np.random.default_rng(seed), np.random.default_rng(label)
    world.out, world.workers = out, battles.Workers(out, count)
    found: dict = dict(programs=programs(world, rng, s["teams"], s["leaders"], contests))
    # The teams were the first thing drawn from the run's random numbers. A game that joined later began with other
    # random teams than these, which is as good.
    firsts = {g: Teams(g, begun) for g in s["teams"]}
    found["teams"] = {g: last_teams(world, rng, firsts[g], t, s["leaders"], contests // 5) for g, t in s["teams"].items()}  # fmt: skip
    (out / f"final-{seed}.json").write_text(json.dumps(found, indent=1))
    return found


if __name__ == "__main__":
    os.nice(19)
    print(json.dumps(main(Path(sys.argv[1]), *map(int, sys.argv[2:])), indent=1))
