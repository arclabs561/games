"""Does the player play an unfamiliar team better after practising with it for a few minutes?

PYTHONPATH=. TORCH_PYTHON -m pokemon.ou.rehearse NET.pt JUDGE.pt POOL.json TEAMS.json OUT [ROUNDS]

TEAMS.json is a list of [name, team] the network never trained on. For each, a copy of NET practises
that team against NET itself, which stays as it was and draws its teams from POOL's "train" list. One
more copy, the control, practises as long with teams drawn from the same list. Then NET, the control
and the practised copy each play every team in the same battles, against foes with POOL's "test"
teams: once against NET and once against JUDGE, a network that no copy practised against.

The rule, fixed on 2026-12-30 before the first run: practice helps if, against JUDGE, the practised
copies beat the control by at least 3 points on average over the teams, with a 95% interval above 0.

That comparison leans on one control copy, whose luck in practice moves every difference together. So,
decided the same evening and also before any result, `--cross` afterwards plays every practised copy
with every team against JUDGE. A copy's gain is its score with its own team, above what is usual for
that team and for that copy. The same rule holds for the average gain, and it is the one to trust.
"""

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from pokemon.ou.engine import Engine
from pokemon.ou.evaluate import load, play
from pokemon.ou.net import torch
from pokemon.ou.train import SETTINGS, Actor, answer, learn

# Smaller steps than in training, and a pull toward the old choices in place of the reward for variety.
PRACTICE: dict[str, Any] = SETTINGS | dict(
    battles=512, threads=4, minibatch=1024, lr=1e-4, entropy=0.0, anchor=0.05, average=0.99
)
GAMES = 1000


class Rehearsal(Actor):
    """The learner sits first in every other battle and second in the rest, and `old` opposite it."""

    def __init__(self, engine, net, old, team: int | None, teams: int, s: dict, device, seed: int):
        self.old, self.team = old, team
        self.mine = (np.arange(2 * engine.n) // 2 % 2) == (np.arange(2 * engine.n) % 2)
        super().__init__(engine, net, teams, s, device, seed)

    def stage(self, i: np.ndarray) -> None:
        who = self.rng.integers(self.teams, size=(len(i), 2))
        if self.team is not None:
            who[np.arange(len(i)), i % 2] = self.team
        self.engine.stage(i, who, self.rng.integers(65536, size=(len(i), 4)))

    def ask(self, need, x, mask):
        mine = self.mine[need]
        out = [np.zeros(len(x), t) for t in (np.int32, np.float32, np.float32)]
        for net, some in ((self.net, mine), (self.old, ~mine)):
            if some.any():
                for to, part in zip(
                    out, answer(net, x[some], mask[some], self.device), strict=True
                ):
                    to[some] = part
        return out

    def collect(self) -> tuple[dict, dict]:
        data, seen = super().collect()
        mine = self.mine[data["seat"]]
        return {k: v[mine] for k, v in data.items()}, seen


def practise(old, team: str | None, pool: list[str], rounds: int, device, seed: int, log):
    """A copy of `old` after `rounds` of practice with `team`, or with the pool's teams if None."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    s, net = PRACTICE, copy.deepcopy(old).requires_grad_(True)
    average = copy.deepcopy(old)
    optimizer = torch.optim.Adam(net.parameters(), lr=s["lr"], eps=1e-5)
    engine = Engine(s["battles"], s["threads"], pool + ([team] if team else []))
    place = len(pool) if team else None
    actor = Rehearsal(engine, net, old, place, len(pool), s, device, seed)
    for _ in range(rounds):
        t0 = time.perf_counter()
        data, seen = actor.collect()
        out = learn(net, average, optimizer, data, s, device, old)
        if not all(np.isfinite(list(out.values()))):
            raise RuntimeError(f"a loss is not finite: {out}")
        out |= dict(games=seen["games"], choices=len(data["act"]), seconds=time.perf_counter() - t0)
        log({k: round(float(v), 4) for k, v in out.items()})
    engine.close()
    return average


def judged(net, rival, team: str, foes: list[str], device, seed: int) -> float:
    """How often `net` wins with `team`. The same seed gives every network the same battles."""
    rng = np.random.default_rng(seed)
    other = 1 + rng.integers(len(foes), size=GAMES)
    who = np.stack([np.zeros(GAMES, int), other], 1)
    torch.manual_seed(seed)
    plan = (who, rng.integers(65536, size=(GAMES, 4)))
    return float(play(net, rival, [team, *foes], 0, device, plan=plan).mean())


def own_gains(scores: np.ndarray) -> np.ndarray:
    """For scores[copy, team], each copy's gain with its own team over the other copies and teams."""
    n = len(scores)
    own = np.diag(scores)
    others = (scores.sum(0) - own) / (n - 1)  # the other copies with this team
    away = (scores.sum(1) - own) / (n - 1)  # this copy with the other teams
    # Other copies with other teams, less those with a team of their own.
    rest = scores.sum() - scores.sum(0) - scores.sum(1) + own - (own.sum() - own)
    rest /= (n - 1) * (n - 2)
    return own - others - away + rest


def cross(first: str, judge: str, pool: str, chosen: str, out: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"  # fmt: skip
    other, net = load(judge, device), load(first, device)
    foes, teams = json.loads(Path(pool).read_text())["test"], json.loads(Path(chosen).read_text())
    kept = Path(out, "cross.jsonl")
    kept.touch()
    done = {(r["copy"], r["team"]): r["score"] for r in map(json.loads, kept.open())}
    for name, _ in teams:
        net.load_state_dict(
            torch.load(Path(out, f"{name}.pt"), weights_only=True, map_location=device)
        )
        for k, (against, team) in enumerate(teams):
            if (name, against) not in done:
                score = judged(net, other, team, foes, device, 100 + k)
                done[name, against] = score
                with kept.open("a") as f:
                    f.write(json.dumps(dict(copy=name, team=against, score=score)) + "\n")
    names = [n for n, _ in teams]
    scores = np.array([[done[a, b] for b in names] for a in names])
    gain = own_gains(scores)
    print(json.dumps(dict(zip(names, (100 * gain).round(1).tolist(), strict=True))))
    error = 2.36 * gain.std(ddof=1) / len(gain) ** 0.5  # Student's t for eight teams
    print(f"own team: {100 * gain.mean():+.1f} points, +- {100 * error:.1f}")


def main() -> None:
    if "--cross" in sys.argv:
        sys.argv.remove("--cross")
        return cross(*sys.argv[1:6])
    first, judge, pool, chosen, out = sys.argv[1:6]
    rounds, out = int(sys.argv[6]) if len(sys.argv) > 6 else 20, Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"  # fmt: skip
    old, other = load(first, device), load(judge, device)
    teams, chosen = json.loads(Path(pool).read_text()), json.loads(Path(chosen).read_text())

    def ready(name: str, team: str | None, seed: int):
        at = out / f"{name}.pt"
        if at.exists():  # a rerun goes on from what is there
            net = copy.deepcopy(old)
            net.load_state_dict(torch.load(at, weights_only=True, map_location=device))
            return net

        def log(row: dict) -> None:
            with open(out / "practice.jsonl", "a") as f:
                f.write(json.dumps(dict(name=name) | row) + "\n")

        net = practise(old, team, teams["train"], rounds, device, seed, log)
        torch.save(net.state_dict(), at)
        return net

    control, gaps = ready("control", None, 1), []
    for k, (name, team) in enumerate(chosen):
        practised, row = ready(name, team, 2 + k), dict(team=name)
        for rival, foe in (("old", old), ("judge", other)):
            for label, net in (("before", old), ("control", control), ("practised", practised)):
                row[f"{rival}_{label}"] = judged(net, foe, team, teams["test"], device, 100 + k)
        print(
            json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}),
            flush=True,
        )
        gaps.append([row[f"{r}_practised"] - row[f"{r}_control"] for r in ("old", "judge")])
    for name, d in zip(("old", "judge"), np.array(gaps).T, strict=True):
        # Student's t for a few teams: 2.36 for eight.
        error = 2.36 * d.std(ddof=1) / len(d) ** 0.5
        print(
            f"against {name}: practised minus control {100 * d.mean():+.1f} points, +- {100 * error:.1f}"
        )


if __name__ == "__main__":
    main()
