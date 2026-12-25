"""Play Mastermind in the terminal, as either player.

    uv run python -m mastermind.play          # crack the computer's code
    uv run python -m mastermind.play --hints  # also say how many codes still fit
    uv run python -m mastermind.play --swap   # the computer cracks yours, in five guesses at most

With `--swap` the computer follows the five-guess tree in `results/optimal.json`, so it only
looks up its next guess.
"""

import argparse
import itertools
import json
import random
import re
from collections.abc import Sequence
from pathlib import Path

from mastermind.mastermind import score

COLORS, HOLES, GUESSES = 6, 4, 10
WIN = (HOLES, 0)
TREES = Path(__file__).parent / "results" / "optimal.json"

type Reply = tuple[int, int]


def parse_code(text: str) -> tuple[int, ...] | None:
    """Four digits from 1 to 6, spaces allowed, or None."""
    digits = "".join(text.split())
    if not re.fullmatch(f"[1-{COLORS}]{{{HOLES}}}", digits):
        return None
    return tuple(int(d) for d in digits)


def parse_reply(text: str) -> Reply | None:
    """Two counts such as `1 2`, or None if no pair of codes can give them."""
    match = re.fullmatch(r"\s*([0-4])[\s,]*([0-4])\s*", text)
    if not match:
        return None
    exact, near = int(match[1]), int(match[2])
    if exact + near > HOLES or (exact, near) == (HOLES - 1, 1):
        return None
    return exact, near


def describe(reply: Reply) -> str:
    return f"{reply[0]} in the right place, {reply[1]} right color but wrong place"


def crack(secret: Sequence[int], hints: bool = False) -> bool:
    """You guess `secret`. True if you find it."""
    print(f"I have hidden {HOLES} pegs. Each is a color from 1 to {COLORS}, and colors can repeat.")
    print(f"You have {GUESSES} guesses. Type one like 1123.\n")
    left = list(itertools.product(range(1, COLORS + 1), repeat=HOLES))
    for turn in range(1, GUESSES + 1):
        while (guess := parse_code(input(f"Guess {turn}: "))) is None:
            print(f"  Type {HOLES} digits from 1 to {COLORS}, like 1123.")
        reply = score(secret, guess)
        if reply == WIN:
            print(f"You cracked it in {turn} guess{'es' if turn > 1 else ''}.")
            return True
        print(f"  {describe(reply)}")
        left = [code for code in left if score(code, guess) == reply]
        if hints:
            print(f"  {len(left)} codes still fit" if len(left) > 1 else "  1 code still fits")
    print(f"Out of guesses. The code was {''.join(map(str, secret))}.")
    return False


def five_guess_tree() -> dict:
    """The stored strategy with the fewest guesses among those that never need a sixth."""
    trees = json.loads(TREES.read_text())["trees"]
    return next(row["tree"] for row in trees if row["worst"] == 5)


def be_cracked() -> bool:
    """The computer guesses your code. True if it finds it, False if the replies conflict."""
    print(f"Write down a secret code: {HOLES} digits from 1 to {COLORS}. Repeats are fine.")
    print("After each guess, type two numbers: how many digits are right and in the right place,")
    print("then how many others are right but in the wrong place. For example: 1 2\n")
    node = five_guess_tree()
    for turn in itertools.count(1):
        prompt = f"Guess {turn}: {node['guess']}   Reply? "
        while (reply := parse_reply(input(prompt))) is None:
            print(
                "  Type two numbers that add to 4 or less, like 1 2. A reply of 3 1 can't happen."
            )
        if reply == WIN:
            print(f"Cracked in {turn} guess{'es' if turn > 1 else ''}.")
            return True
        following = node.get("replies", {}).get(f"{reply[0]},{reply[1]}")
        if following is None:
            print("No code fits all of those replies. Check them against your code and try again.")
            return False
        node = following
    raise AssertionError("unreachable")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Play Mastermind in the terminal.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hints", action="store_true", help="say how many codes still fit")
    mode.add_argument("--swap", action="store_true", help="you hide the code, the computer guesses")
    args = parser.parse_args(argv)
    try:
        if args.swap:
            be_cracked()
        else:
            crack([random.randint(1, COLORS) for _ in range(HOLES)], args.hints)
    except (EOFError, KeyboardInterrupt):
        print("\nBye.")


if __name__ == "__main__":
    main()
