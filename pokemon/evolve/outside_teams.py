"""Finished teams against teams that people built, with a trained network from outside on both sides.

    KAKUNA_HOME=... python -m pokemon.evolve.outside_teams TEAMS.json OUT

TEAMS.json holds groups of eight teams by name, such as the best eight of each run. A rerun goes on where it stopped.
All groups meet the same foes with the same luck, so two groups can be compared battle by battle.
Nothing that evolves may be chosen by these battles, or Kakuna no longer judges from outside.

One network decides for all workers at once. Its last digits depend on which battles share a batch, so a rerun now and then
gives another battle: of 588 that were played one at a time before, 582 came out the same. The splits that were traced were ties to within 0.3%.
"""  # fmt: skip

import argparse
import json
from pathlib import Path

import numpy as np

from pokemon.evolve import arena, outside
from pokemon.evolve.universe import Universe

RULES = "gen3ou"


def jobs(groups: dict[str, list], foes: list, rules) -> list[dict]:
    """Two battles of every group with every foe, of different teams of the group.

    Both are from the same seat, and half of the foes are met from each. The numbers of the generators are those of all earlier results, which these battles repeat exactly.
    """
    assert all(len(teams) == 8 for teams in groups.values()), "Every group needs eight teams"
    rng, mix = np.random.default_rng(2028), np.random.default_rng(9)
    n = len(foes)

    # Nobody may learn from the order in which a team lists its moves.
    def mixed(team):
        return [m | dict(moves=mix.permutation(m["moves"]).tolist()) for m in team]

    foes = [mixed(foes[k]) for k in rng.permutation(n)]
    seeds = [rng.integers(2**16, size=4).tolist() for _ in range(2 * n)]
    luck = rng.integers(2**32, size=(2 * n, 2)).tolist()
    groups = {name: [mixed(t) for t in teams] for name, teams in groups.items()}
    rows = []
    for k in range(2 * n):
        foe, again = k % n, k // n
        slot = (foe + 4 * again) % 8
        for name, teams in groups.items():
            pair = [teams[slot], foes[foe]][:: 1 if k % 2 == 0 else -1]
            request = dict(job="play", rules=rules, turns=300, choices="entrant", audit=True, team=pair[0], rival=pair[1], seed=seeds[k],
                           player="kakuna", rivalPlayer="kakuna", aiSeed=luck[k][0], rivalAiSeed=luck[k][1])  # fmt: skip
            rows.append(dict(job=[name, foe, slot, k], request=request))
    return rows


def wins(rows: list[dict]) -> dict[str, np.ndarray]:
    """For each group the percentage it won against each foe. Unfinished groups are an error."""
    found: dict = {}
    for x in rows:
        name, _, _, k = x["job"]
        # A row tells how the first seat did, and the group sits there in the even battles.
        found.setdefault(name, {})[k] = 100 * (x["won"] if k % 2 == 0 else 1 - x["won"])
    size = max(k for some in found.values() for k in some) + 1
    short = {name: len(some) for name, some in found.items() if len(some) < size}
    assert size % 2 == 0 and not short, f"Unfinished of {size} battles: {short}"
    return {name: np.array([some[k] for k in range(size)]).reshape(2, -1).mean(0) for name, some in found.items()}  # fmt: skip


def gain(share: dict[str, np.ndarray], old: list[str], new: list[str], paired: bool) -> dict:
    """What the new groups win more than the old ones, in points, with its error.

    A group is one run. `paired` says that old and new groups of the same place began alike. The error joins the spread over runs
    with that over foes, because other runs and other foes would both have given another number. The luck of single battles is in both,
    so one of the two is taken out again. Until 2026-12-31 it was not, and errors were too large by a fifth to a third.
    """
    a, b = np.array([share[x] for x in old]), np.array([share[x] for x in new])
    if paired:
        runs = (b.mean(1) - a.mean(1)).var(ddof=1) / len(a)
    else:
        runs = a.mean(1).var(ddof=1) / len(a) + b.mean(1).var(ddof=1) / len(b)
    foes = (b.mean(0) - a.mean(0)).var(ddof=1) / a.shape[1]
    luck = sum(alone(x) for x in ((b - a,) if paired else (a, b)))
    return dict(gain=float(b.mean() - a.mean()), runs=float(runs**0.5), foes=float(foes**0.5), error=float(max(runs, foes, runs + foes - luck) ** 0.5))  # fmt: skip


def alone(x: np.ndarray) -> float:
    """What the luck of single battles adds to the squared error of the mean of `x`, runs by foes: the spread that neither run nor foe explains."""
    n, m = x.shape
    rest = x - x.mean(1, keepdims=True) - x.mean(0) + x.mean()
    return float((rest**2).sum() / ((n - 1) * (m - 1)) / (n * m))


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("teams", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    # Every other exam team: the rest stays unseen by these checks.
    foes = arena.human_teams("exam", rules=RULES)[1::2]
    asked, rows = a.out / "jobs.jsonl", a.out / "rows.jsonl"
    text = "".join(json.dumps(x) + "\n" for x in jobs(json.loads(a.teams.read_text()), foes, Universe("emerald", 6, RULES).rules))  # fmt: skip
    assert not asked.exists() or asked.read_text() == text, "This folder holds other battles"
    asked.write_text(text)
    if not (a.out / "code").exists():
        outside.build(a.out / "code")
    outside.play(a.out / "code", asked, rows, a.workers, shared=True)
    done = [json.loads(x) for x in rows.open()]
    for name, w in wins(done).items():
        print(f"{name}: {w.mean():.1f}%")
    print("stopped at the turn limit:", sum(x["capped"] for x in done))


if __name__ == "__main__":
    main()
