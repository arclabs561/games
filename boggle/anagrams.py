"""Which other anagrams occur on boards that contain TEA?

Run with python -m boggle.anagrams. The boards and seed match the notebook.
"""

import json
from pathlib import Path

from boggle.board import get_words, make_trie, sample_boards, wilson

OUT = Path(__file__).with_name("results") / "anagrams.json"
WORDS = ("tea", "eat", "ate")


def report(n=15_000, seed=20161126):
    trie = make_trie(WORDS)
    eligible = eat = ate = both = 0
    for board in sample_boards(n, seed):
        found = set(get_words(board, trie))
        if "tea" in found:
            eligible += 1
            eat += "eat" in found
            ate += "ate" in found
            both += len(found) == 3
    return {
        "boards": n,
        "seed": seed,
        "tea_boards": eligible,
        "given_tea": {
            name: {
                "boards": count,
                "fraction": count / eligible,
                "wilson_95": wilson(count, eligible),
            }
            for name, count in (("eat", eat), ("ate", ate), ("both", both))
        },
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(report(), indent=2) + "\n")
    print(OUT)
