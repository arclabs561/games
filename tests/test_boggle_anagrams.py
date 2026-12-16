"""A related word supplies a search cue, but may have no path on the board."""

import json
from itertools import pairwise, permutations

from boggle import anagrams
from boggle.board import get_words, make_trie


def test_report_reproduces_the_notebook_boards():
    assert json.loads(json.dumps(anagrams.report())) == json.loads(anagrams.OUT.read_text())


def test_a_chain_and_a_triangle_offer_different_anagrams():
    trie = make_trie(anagrams.WORDS)
    chain = [list("teax"), list("xxxx"), list("xxxx"), list("xxxx")]
    triangle = [list("texx"), list("axxx"), list("xxxx"), list("xxxx")]
    assert set(get_words(chain, trie)) == {"tea"}
    assert set(get_words(triangle, trie)) == set(anagrams.WORDS)
    # Check paths independently of the trie traversal.
    for board in (chain, triangle):
        cells = [(r, c) for r in range(4) for c in range(4)]
        words = {
            "".join(board[r][c] for r, c in path)
            for path in permutations(cells, 3)
            if all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1 for a, b in pairwise(path))
        }
        assert set(get_words(board, trie)) == words.intersection(anagrams.WORDS)
