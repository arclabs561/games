"""A related word supplies a search cue, but may have no path on the board."""

import json
from collections import Counter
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


def test_spare_e_doubles_paths_but_only_on_boards_that_already_score():
    # Three corners can reach only the center. Check all 12 layouts against
    # the real solver and count the possible corner-to-corner paths separately.
    trie = make_trie(["tea", "eat"])
    scores, paths = Counter(), Counter()
    layouts = set(permutations("teea"))
    assert len(layouts) == 12
    for a, b, c, center in layouts:
        board = [[a, "x", b], ["x", center, "x"], [c, "x", "x"]]
        scores.update(get_words(board, trie))
        paths.update(x + center + y for x, y in permutations([a, b, c], 2))
    assert paths["tea"] == paths["eat"] == 6
    assert scores == {"tea": 6, "eat": 3}
