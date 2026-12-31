"""Play saved networks against the engine's rule-based players or against each other.

PYTHONPATH=. TORCH_PYTHON -m pokemon.ou.evaluate [--decide] TEAMS.json PAIRS NET.pt RIVAL [RIVAL ...]

A rival is another NET.pt or one of BOTS. Each pair of battles uses the same two test teams and the
same seed, with the teams exchanged, so a strong team helps both sides equally. Intervals resample
pairs. The network samples its moves, as it does in training.

With --decide, play stops as soon as one side is shown to be better, or after PAIRS. Looking at an
ordinary interval again and again finds differences that are not there; this rule allows it.
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from pokemon.ou.engine import ACTIONS, Engine
from pokemon.ou.net import Net, cut, torch
from pokemon.ou.train import answer

BOTS = ("random", "heuristic", "heuristic2", "staller_v2", "aggressive_v2", "setup_sweep_v2")


def load(path: str, device):
    saved = torch.load(path, weights_only=True, map_location=device)
    s = saved["settings"]
    net = Net(s["width"], s["heads"], s["layers"], s.get("sums", 0))
    net = net.to(device).requires_grad_(False)
    net.load_state_dict(saved["average"])
    return net


def schedule(pairs: int, teams: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Teams and seeds for 2 * pairs battles. Battles 2k and 2k + 1 exchange teams."""
    rng = np.random.default_rng(seed)
    first = rng.integers(teams, size=pairs)
    second = (first + rng.integers(1, teams, size=pairs)) % teams
    both = np.stack([first, second, second, first], 1).reshape(-1, 2)
    return both, np.repeat(rng.integers(65536, size=(pairs, 4)), 2, axis=0)


def play(
    net,
    rival,
    teams: list[str],
    pairs: int,
    device,
    seed: int = 20261230,
    threads: int = 4,
    plan=None,
):
    """Each battle's result for `net`, which sits first. A battle past the turn limit is 0.5.

    `plan` gives the teams and seeds of the battles in place of `schedule`.
    """
    bot = isinstance(rival, str)
    who, seeds = plan or schedule(pairs, len(teams), seed)
    games, n = len(who), min(256, len(who))
    engine = Engine(n, threads, teams, (rival,) if bot else ())
    route = 1 if bot else 0
    results, playing, following = np.full(games, np.nan), np.arange(n), n
    engine.stage(np.arange(n), who[:n], seeds[:n], route)
    engine.reset()
    staged = np.full(n, -1)

    def stage(i: int) -> None:
        nonlocal following
        game = following if following < games else -1
        following += 1
        staged[i] = game
        engine.stage(i, who[max(game, 0)], seeds[max(game, 0)], route)

    for i in range(n):
        stage(i)
    while np.isnan(results).any():
        actions = np.full((n, 2), -1, np.int32)
        for seat, player in enumerate((net,) if bot else (net, rival)):
            need = engine.need[:, seat] == 1
            if need.any():
                x = cut(engine.obs[need, seat])
                actions[need, seat] = answer(
                    player, x, engine.mask[need, seat].reshape(-1, ACTIONS), device
                )[0]
        done, result = engine.step(actions)
        for i in np.flatnonzero(done).tolist():
            if playing[i] >= 0:
                results[playing[i]] = result[i]
            playing[i] = staged[i]
            stage(i)
    engine.close()
    return results


def interval(results: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    pairs = results.reshape(-1, 2).mean(1)
    rng = np.random.default_rng(seed)
    means = pairs[rng.integers(len(pairs), size=(10_000, len(pairs)))].mean(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(pairs.mean()), float(low), float(high)


PROOF = 20  # equal players reach this at most once in 20 tests, however often one looks


def evidence(pairs: np.ndarray) -> np.ndarray:
    """After each pair, how much a gambler betting against "the players are equal" has made of 1.

    Half the money backs each side, spread over cautious and bold bets. A fair game makes no money on
    average, so by Ville's inequality the chance of ever holding PROOF is at most 1 / PROOF.
    """
    bets = np.linspace(-0.9, 0.9, 18)
    grown = np.cumsum(np.log1p(bets[None] * (2 * pairs[:, None] - 1)), 0)
    return np.exp(grown).mean(1)


def decide(net, rival, teams, limit: int, device, block: int = 100) -> tuple[np.ndarray, float]:
    """Results in blocks of pairs until the evidence is enough, and that evidence.

    It looks only at finished blocks, because short battles end first and may favor one side.
    """
    results = np.empty(0)
    while len(results) < 2 * limit:
        more = play(net, rival, teams, block, device, seed=20261231 + len(results))
        results = np.concatenate([results, more])
        proof = evidence(results.reshape(-1, 2).mean(1))[-1]
        if proof >= PROOF:
            break
    return results, float(proof)


if __name__ == "__main__":
    stopping = "--decide" in sys.argv
    if stopping:
        sys.argv.remove("--decide")
    teams = json.loads(Path(sys.argv[1]).read_text())["test"]
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    net = load(sys.argv[3], device)
    for name in sys.argv[4:]:
        torch.manual_seed(0)
        rival, pairs = name if name in BOTS else load(name, device), int(sys.argv[2])
        if stopping:
            results, proof = decide(net, rival, teams, pairs, device)
        else:
            results = play(net, rival, teams, pairs, device)
        mean, low, high = interval(results)
        row: dict[str, Any] = dict(
            net=Path(sys.argv[3]).name, rival=Path(name).name, games=len(results)
        )
        row |= dict(score=round(mean, 4), low=round(low, 4), high=round(high, 4))
        if stopping:
            row |= dict(evidence=round(proof, 2), decided=proof >= PROOF)
        print(json.dumps(row | dict(draws=float((results == 0.5).mean().round(4)))), flush=True)
