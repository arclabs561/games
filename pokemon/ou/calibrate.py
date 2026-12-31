"""When the network says it will win 70% of the time, does it?

PYTHONPATH=. TORCH_PYTHON -m pokemon.ou.calibrate TEAMS.json BATTLES NET.pt

The network plays itself on the test teams, always taking its likeliest move. Every estimate of its
chance of winning is compared with how that battle ended. This says how good the estimates are between
equal players: against a stronger or weaker one they would be off. The interval of each line comes from
drawing whole battles again, because the estimates within a battle rise and fall together.
"""

import json
import sys
from pathlib import Path

import numpy as np

from pokemon.ou.engine import ACTIONS, Engine
from pokemon.ou.evaluate import load, schedule
from pokemon.ou.net import COLUMNS, torch
from pokemon.ou.train import answer

BINS = 10


def watch(net, teams: list[str], who: np.ndarray, seeds: np.ndarray, device, threads: int = 4):
    """For every choice: its battle and seat, how many its side made before, the estimate, the result.

    `who` holds the teams of each battle, first seat first, as `schedule` gives them.
    """
    n = len(who)  # all at once, so that short battles are not counted more often than long ones
    engine = Engine(n, threads, teams)
    engine.stage(np.arange(n), who, seeds)
    engine.reset()
    engine.stage(np.arange(n), who, seeds)
    results, made, rows = np.full(n, np.nan), np.zeros((n, 2), int), []
    while np.isnan(results).any():
        actions = np.full((n, 2), -1, np.int32)
        battle, seat = np.nonzero(engine.need == 1)
        x = engine.obs[battle, seat][:, COLUMNS].astype(np.float16)
        mask = engine.mask[battle, seat].reshape(-1, ACTIONS)
        act, _, win = answer(net, x, mask, device, greedy=True)
        actions[battle, seat] = act
        first = np.isnan(results[battle])  # not a battle that began after this one's ended
        rows.append(np.stack([battle, seat, made[battle, seat], win], 1)[first])
        made[battle, seat] += 1
        done, result = engine.step(actions)
        new = (done == 1) & np.isnan(results)
        results[new] = result[new]
    engine.close()
    battle, seat, turn, win = np.concatenate(rows).T
    won = results[battle.astype(int)]
    return (
        battle.astype(int),
        seat.astype(int),
        turn.astype(int),
        win,
        np.where(seat == 0, won, 1 - won),
    )


def table(battle, win, won, draws: int = 1000) -> list[dict]:
    """Predicted and actual wins for each tenth of the scale."""
    rng, out = np.random.default_rng(0), []
    battles = battle.max() + 1
    counts = rng.multinomial(battles, np.full(battles, 1 / battles), size=draws)
    where = np.minimum((win * BINS).astype(int), BINS - 1)
    for k in range(BINS):
        here = where == k
        if here.any():
            size = np.bincount(battle[here], minlength=battles)
            total = np.bincount(battle[here], won[here], minlength=battles)
            again = (counts @ total) / np.maximum(counts @ size, 1)
            low, high = np.quantile(again, [0.025, 0.975])
            row = [win[here].mean(), won[here].mean(), low, high]
            out.append(dict(zip(("said", "won", "low", "high"), np.round(row, 3).tolist(), strict=True))
                       | dict(choices=int(here.sum())))  # fmt: skip
    return out


def loss(win, won) -> float:
    win = np.clip(win, 1e-4, 1 - 1e-4)
    return float(-(won * np.log(win) + (1 - won) * np.log(1 - win)).mean())


def main() -> None:
    teams = json.loads(Path(sys.argv[1]).read_text())["test"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    who, seeds = schedule(-(-int(sys.argv[2]) // 2), len(teams), 20261230)
    net = load(sys.argv[3], device).eval()
    battle, _, turn, win, won = watch(net, teams, who, seeds, device)
    for row in table(battle, win, won):
        print(json.dumps(row))
    # An estimate stretched away from or toward 50% by one factor, chosen on half the battles.
    odds, half = np.log(np.clip(win, 1e-4, 1 - 1e-4) / np.clip(1 - win, 1e-4, 1)), battle % 4 < 2
    sizes = np.linspace(0.3, 2, 69)
    best = sizes[np.argmin([loss(1 / (1 + np.exp(-s * odds[half])), won[half]) for s in sizes])]
    rest = ~half
    out = dict(battles=int(battle.max() + 1), choices=len(win), loss=loss(win[rest], won[rest]),
               stretch=best, stretched_loss=loss(1 / (1 + np.exp(-best * odds[rest])), won[rest]),
               always_half=float(np.log(2)))  # fmt: skip
    for name, some in (("first_choice", turn == 0), ("after_20", turn >= 20)):
        out[name] = loss(win[some], won[some])
    print(json.dumps({k: round(float(v), 4) for k, v in out.items()}))


if __name__ == "__main__":
    main()
