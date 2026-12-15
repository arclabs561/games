"""Seeded held-out evaluation of unseen appearances and missing vocabulary.

Run with python -m boggle.unseen. Boards, not word tokens, are sampling units.
The vocabulary freezes at each cutoff; held-out words never update the training set.
"""

import json
import random
import statistics
from collections import Counter
from pathlib import Path

from boggle.board import get_words, load_words, make_trie, possible, rand_board

HERE = Path(__file__).parent


def estimates(counts, boards):
    """Incidence Good–Turing rate and bias-corrected Chao2 missing-count estimate.

    These are estimators, not confidence bounds. Chao2 targets a lower bound on
    richness under heterogeneous occurrence rates, not an exact missing count.
    """
    q1 = sum(c == 1 for c in counts.values())
    q2 = sum(c == 2 for c in counts.values())
    return q1 / boards, (boards - 1) / boards * q1 * (q1 - 1) / (2 * (q2 + 1))


def report(seeds=(7, 31, 101), cutoffs=(100, 500), heldout=100):
    words = {w for w in load_words(HERE / "enable1.txt") if len(w) >= 3}
    vocabulary = Counter(len(w) for w in words if possible(w))
    trie = make_trie(words)
    rows = []
    for seed in seeds:
        rng = random.Random(seed)
        training = [set(get_words(rand_board(rng), trie)) for _ in range(max(cutoffs))]
        test = [set(get_words(rand_board(rng), trie)) for _ in range(heldout)]
        for cutoff in cutoffs:
            counts = Counter(w for board in training[:cutoff] for w in board)
            for length in (None, 3, 4, 5, 6, 7, 8):
                # Last group pools words of at least eight letters.
                def selected(w, length=length):
                    return length is None or (len(w) >= 8 if length == 8 else len(w) == length)

                subset = Counter({w: c for w, c in counts.items() if selected(w)})
                predicted, chao = estimates(subset, cutoff)
                observed = [sum(selected(w) and w not in counts for w in board) for board in test]
                total = sum(
                    n
                    for k, n in vocabulary.items()
                    if length is None or (k >= 8 if length == 8 else k == length)
                )
                rows.append(
                    dict(
                        seed=seed,
                        boards=cutoff,
                        letters=length or "all",
                        predicted_new_per_board=predicted,
                        observed_new_per_board=statistics.mean(observed),
                        heldout_standard_error=statistics.stdev(observed) / heldout**0.5,
                        chao2_missing_estimate=chao,
                        actual_missing=total - len(subset),
                    )
                )
    return dict(
        seeds=list(seeds),
        cutoffs=list(cutoffs),
        heldout_boards=heldout,
        note="Exploratory calibration; no human recognition or cancellation measured.",
        rows=rows,
    )


if __name__ == "__main__":
    (HERE / "results" / "unseen.json").write_text(json.dumps(report(), indent=2) + "\n")
