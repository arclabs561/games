"""Run seeded matches with independent deal and policy randomness."""

import argparse

from .agent import Policy, baseline, greedy
from .game import Game
from .search import learned, search, train
from .strategy import probabilistic, tactical


def policy(name: str, seed: int, budget: int, weights: tuple[float, ...]) -> Policy:
    if name == "witness":
        from .witness import witness

        return witness
    if name == "sweep":
        from .sweep import sweep

        return sweep
    if name == "short":
        from .short import short

        return short(("formation", "contest"))
    if name == "random":
        return baseline(seed)
    if name == "greedy":
        return greedy
    if name == "tactical":
        return tactical
    if name == "probabilistic":
        return probabilistic(seed, budget)
    if name == "search":
        return search(seed, budget)
    if name == "learned":
        return learned(weights)
    raise ValueError(name)


def play(
    first: Policy,
    second: Policy,
    *,
    seed: int = 0,
    advanced: bool = False,
    tactics: bool = True,
    trace: bool = False,
    limit: int = 200,
) -> Game:
    game = Game(seed, advanced=advanced, tactics=tactics)
    while game.winner is None and not game.stalled and game.turn <= limit:
        v = game.view()
        moves = game.legal()
        move = (first, second)[v.player](v, moves)
        if trace and move.card != "done":
            print(f"{v.turn:3} P{v.player} {v.phase:6} {move}")
        game.step(move)
    return game


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--advanced", action="store_true")
    parser.add_argument("--no-tactics", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--budget", type=int, default=8, help="samples or simulations per play")
    parser.add_argument("--training-seed", type=int, default=0)
    for name, default in (("first", "tactical"), ("second", "greedy")):
        parser.add_argument(
            "--" + name,
            choices=(
                "sweep",
                "witness",
                "short",
                "greedy",
                "random",
                "tactical",
                "probabilistic",
                "search",
                "learned",
            ),
            default=default,
        )
    args = parser.parse_args()
    if args.games < 1:
        parser.error("Choose at least one game")
    if args.budget < 1:
        parser.error("Budget must be positive")
    weights = train(args.training_seed) if "learned" in (args.first, args.second) else ()
    results = [0, 0, 0, 0]
    for seed in range(args.seed, args.seed + args.games):
        first = policy(args.first, 2 * seed, args.budget, weights)
        second = policy(args.second, 2 * seed + 1, args.budget, weights)
        game = play(
            first,
            second,
            seed=seed,
            advanced=args.advanced,
            tactics=not args.no_tactics,
            trace=args.trace,
        )
        results[game.winner if game.winner is not None else (2 if game.stalled else 3)] += 1
        if args.trace or args.games == 1:
            print(f"seed={seed} flags=" + "".join(".01"[f.owner + 1] for f in game.flags))
    print(
        f"P0 ({args.first}) {results[0]}   P1 ({args.second}) {results[1]}   stalled {results[2]}   limit {results[3]}"
    )


if __name__ == "__main__":
    main()
