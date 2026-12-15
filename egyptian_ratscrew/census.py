"""Compare two and three players over all nine- and ten-card deck types.

Run python -m egyptian_ratscrew.census to recompute and compare, or add --write
to replace the record. The C++ program branches at collections. The separate
Python checker branches only at slaps and uses the per-card game rules.
"""

import argparse
import json
import subprocess
from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
from math import factorial, prod
from pathlib import Path
from tempfile import TemporaryDirectory

from egyptian_ratscrew.bystander import trace
from egyptian_ratscrew.check_census import classify
from egyptian_ratscrew.game import CHANCES, Card
from egyptian_ratscrew.termination import moves, start
from egyptian_ratscrew.traps import deck_types

RESULTS = Path(__file__).with_suffix(".json")
TEN = ((2, "J", 6, 7), (2, 4, "J"), (3, 5, "J"))
THREE_JACKS = (("J", 4, 5), (2, "J", 6), (3, "J", 7))


def pattern_count(deck: Sequence[Card]) -> int:
    """Divide labeled shuffles by copy swaps and ordinary names of equal frequency."""
    copies = Counter(deck)
    names = Counter(n for c, n in copies.items() if c not in CHANCES)
    return factorial(len(deck)) // prod(factorial(n) for n in (*copies.values(), *names.values()))


def build(directory: Path) -> Path:
    program = directory / "census"
    subprocess.run(
        ["c++", "-std=c++17", "-O3", str(RESULTS.with_suffix(".cpp")), "-o", str(program)],
        check=True,
    )
    return program


def count(program: Path, decks: Sequence[Sequence[Card]], players: int, all_cards: bool = False):
    rows = []
    for deck in decks:
        ranks = "".join("T" if c == 10 else str(c) for c in deck)
        rows.append(f"{players} {int(all_cards)} {ranks}\n")
    output = subprocess.check_output([str(program)], input="".join(rows), text=True)
    return summarize(decks, output.splitlines())


def summarize(decks: Sequence[Sequence[Card]], rows: list[str]) -> dict:
    """Store only the exceptional decks. The others have only almost-sure finishes."""
    traps = {}
    total = 0
    for deck, row in zip(decks, rows, strict=True):
        end, stuck, mixed, slaps = map(int, row.split())
        patterns = pattern_count(deck)
        if end + stuck + mixed != patterns or min(end, stuck, mixed) < 0:
            raise ValueError(f"invalid coverage for {deck}")
        if slaps not in (0, 1) or (slaps and not stuck + mixed):
            raise ValueError(f"invalid slap classification for {deck}")
        total += patterns
        if stuck + mixed:
            traps[" ".join(map(str, deck))] = [end, stuck, mixed, bool(slaps)]
    return {
        "deck_types": len(decks),
        "patterns": total,
        "with_traps": len(traps),
        "with_trapped_deals": sum(row[1] > 0 for row in traps.values()),
        "with_continuing_slaps": sum(row[3] for row in traps.values()),
        "by_deck": traps,
    }


def ten_card_witness(three: dict) -> dict:
    """Compute the exact shuffle probability without solving for every state."""
    row = three["by_deck"]["2 2 3 4 5 6 7 J J J"]
    # The first two cards are a pair. Classify every continuation separately
    # for each slap winner, even the two who can still encounter further slaps.
    pair = moves(moves(start(TEN))[0][1])
    outcomes, continuing = classify([s for _, s in pair], Counter(sum(TEN, ())))
    if continuing or outcomes != [(True, False), (True, False), (False, True)]:
        raise ValueError("expected only player three to force an infinite game")
    if row[1:] != [0, 1, False]:
        raise ValueError("the displayed mixed pattern must be unique")
    loop = trace((2,), TEN)
    return {
        "hands": TEN,
        "repeat_after": loop["loop_at"],
        "period": loop["loop_length"],
        "chance": str(Fraction(1, (row[0] + 1) * len(pair))),
    }


def findings(run) -> dict:
    report: dict[str, dict] = {}
    for n in (9, 10):
        two = run(n, 2, False)
        three = run(n, 3, False)
        shared = two["by_deck"].keys() & three["by_deck"].keys()
        report[str(n)] = {"two": two, "three": three, "both": len(shared)}
    report["9"]["collect_all"] = run(9, 3, True)
    report["ten_card_witness"] = ten_card_witness(report["10"]["three"])
    report["three_jacks"] = {"hands": THREE_JACKS, "period": trace((), THREE_JACKS)["loop_length"]}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        exe = build(Path(tmp))
        result = findings(
            lambda n, players, all_cards: count(exe, deck_types(n), players, all_cards)
        )
    encoded = json.dumps(result, indent=1) + "\n"
    if args.write:
        RESULTS.write_text(encoded)
    elif RESULTS.read_text() != encoded:
        raise SystemExit("census differs from the saved record")
    print(
        "Deck counts checked. Infinite play on the ten-card example:",
        result["ten_card_witness"]["chance"],
    )
