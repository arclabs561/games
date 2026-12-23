"""Run seeded matches with independent deal and policy randomness."""

import argparse

from .agent import Policy, baseline, greedy
from .game import Game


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
    forced_turns = 0
    forced = True
    while game.winner is None and game.turn <= limit:
        v = game.view()
        moves = game.legal()
        move = (first, second)[v.player](v, moves)
        forced = forced and len(moves) == 1 and move.card in ("pass", "done")
        if trace and move.card != "done":
            print(f"{v.turn:3} P{v.player} {v.phase:6} {move}")
        game.step(move)
        if game.turn != v.turn:
            forced_turns = forced_turns + 1 if forced else 0
            forced = True
            if forced_turns == 2:
                game.stalled = True
                break
    return game


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--advanced", action="store_true")
    parser.add_argument("--no-tactics", action="store_true")
    parser.add_argument("--trace", action="store_true")
    for name, default in (("first", "greedy"), ("second", "random")):
        parser.add_argument("--" + name, choices=("greedy", "random"), default=default)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("Choose at least one game")
    results = [0, 0, 0, 0]
    for seed in range(args.seed, args.seed + args.games):
        first = greedy if args.first == "greedy" else baseline(2 * seed)
        second = greedy if args.second == "greedy" else baseline(2 * seed + 1)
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
