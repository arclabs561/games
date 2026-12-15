"""Check the published Dobble scan labels against the visual transcription of deck 03.

Run python -m spot_it.box DIR on the extracted Dobble Card Images dataset.
The digest uses the 55 cards in scan order and sorted, one-based symbol IDs per card.
"""

import csv
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from spot_it.extend import complete
from spot_it.missing import cards_meeting_once, missing_by_counting
from spot_it.plane import Deck, has_spot_it_property, is_projective_plane, shared_counts

SCAN_DIGEST = "bd14cb759da8de7310ea47b26c38dcb6b75ca2daba0601dc5a5f89eea030642c"
NAMES_DIGEST = "7c4c42e2d2f7ce0c1d6717136e48a6687af7410fbae58fc39cec04b96741463b"


def repair(deck: Deck, *, max_errors: int = 3) -> Deck:
    """Repair surviving rows in order, allowing at most max_errors substitutions.

    The guarantee covers 0 to 3 errors and 48 + 2 * max_errors through 55 rows.
    Symbols keep their IDs 0 to 56. Missing rows are not returned, since their
    membership in the original box is not determined. See observed.md.
    """
    if not 0 <= max_errors <= 3:
        raise ValueError("max_errors must be between zero and three")
    minimum = 48 + 2 * max_errors
    if not minimum <= len(deck) <= 55:
        raise ValueError(f"expected {minimum} to 55 surviving rows for this error budget")
    if any(len(c) != 8 or not c <= set(range(57)) for c in deck):
        raise ValueError("expected eight distinct symbol IDs from 0 to 56 per row")

    # An intact card conflicts with at most max_errors damaged cards.
    # A damaged card has more conflicts within the bound above (observed.md).
    conflicts = [0] * len(deck)
    for i, j in combinations(range(len(deck)), 2):
        if len(deck[i] & deck[j]) != 1:
            conflicts[i] += 1
            conflicts[j] += 1
    intact = [card for card, count in zip(deck, conflicts, strict=True) if count <= max_errors]
    if len(intact) < len(deck) - max_errors or not has_spot_it_property(intact):
        raise ValueError(f"no box within {max_errors} substitutions")

    # The intact cards force the plane. Different lines share just one symbol,
    # so at most one line can keep five or more of an observed card's eight.
    plane = complete(intact, 7)
    result = []
    changes = 0
    for card in deck:
        closest = max(plane, key=lambda line: len(line & card))
        changes += len(closest - card)
        result.append(closest)
    if changes > max_errors or len(set(result)) != len(deck):
        raise ValueError(f"no box within {max_errors} substitutions")
    return result


def read_mapping(path: Path) -> Deck:
    """The first field is the card ID, the following 57 fields are symbol flags."""
    deck = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        for i, (number, *flags) in enumerate(csv.reader(source), 1):
            if int(number) != i or len(flags) != 57 or set(flags) != {"", "1"}:
                raise ValueError(f"unexpected mapping at card {i}")
            deck.append(frozenset(k for k, flag in enumerate(flags) if flag))
    return deck


def check(root: Path) -> None:
    deck = read_mapping(root / "dobble_card_symbol_mapping.txt")
    with (root / "dobble_symbols.txt").open(encoding="utf-8-sig", newline="") as source:
        names = {int(k) - 1: name for k, name in csv.reader(source)}
    if sha256("\n".join(names[k] for k in range(57)).encode()).hexdigest() != NAMES_DIGEST:
        raise ValueError("symbol names differ from the checked edition")
    box = deck[:55]
    labels = bytes(k + 1 for card in box for k in sorted(card))
    if sha256(labels).hexdigest() != SCAN_DIGEST or not has_spot_it_property(box):
        raise ValueError("the first 55 rows differ from the checked scan")
    recovered = missing_by_counting(box, 7)
    if recovered != cards_meeting_once(box, 57, 8) or set(recovered) != set(deck[55:]):
        raise ValueError("completions disagree")
    if not is_projective_plane(deck, 7):
        raise ValueError("the completed deck is not a plane of order seven")
    for card in recovered:
        print(", ".join(names[k] for k in sorted(card)))

    # Reproduce the first reading of the small, pale symbol on card 50.
    draft = box.copy()
    draft[49] = (draft[49] - {56}) | {48}
    fixed = repair(draft)
    if fixed != box:
        raise ValueError("failed to recover the scanned deck")
    (i,) = [k for k, card in enumerate(fixed) if card != draft[k]]
    (extra,) = draft[i] - fixed[i]
    (lost,) = fixed[i] - draft[i]
    print(shared_counts(draft))
    print(f"Card {i + 1}: replace {names[extra]} with {names[lost]}")


if __name__ == "__main__":
    import sys

    check(Path(sys.argv[1]))
