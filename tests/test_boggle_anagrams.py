"""A related word supplies a search cue, but may have no path on the board."""

import json
from collections import Counter
from itertools import pairwise, permutations

from boggle import anagrams
from boggle.board import CUBES, get_words, make_trie, points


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


def test_every_tea_path_needs_its_endpoints_to_touch_for_both_anagrams():
    cells = [(r, c) for r in range(4) for c in range(4)]
    trie = make_trie(anagrams.WORDS)

    def adjacent(a, b):
        return max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1

    for t, e, a in permutations(cells, 3):
        if adjacent(t, e) and adjacent(e, a):
            board = [["x"] * 4 for _ in range(4)]
            for letter, (r, c) in zip("tea", (t, e, a), strict=True):
                board[r][c] = letter
            expected = set(anagrams.WORDS) if adjacent(t, a) else {"tea"}
            assert set(get_words(board, trie)) == expected


def test_legal_board_has_all_three_words_without_a_triangle():
    assets = anagrams.OUT.parents[2] / "book/assets/boggle.json"
    example = json.loads(assets.read_text())["separate"]
    letters = example["roll"].lower()
    board = [list(letters[i : i + 4]) for i in range(0, 16, 4)]
    order = (11, 14, 1, 10, 4, 9, 3, 7, 0, 12, 13, 5, 8, 2, 6, 15)
    faces = sum(board, [])
    assert sorted(order) == list(range(16))
    assert all(face in CUBES[cube] for cube, face in zip(order, faces, strict=True))
    assert set(get_words(board, make_trie(anagrams.WORDS))) == set(anagrams.WORDS)
    lists = ({"tea", "eat", "ate"}, {"sea", "set"}, {"tea", "eat"})
    copies = Counter(w for words in lists for w in words)
    assert set(get_words(board, make_trie(copies))) == set(copies)
    assert [sum(map(points, words)) for words in lists] == [3, 2, 2]
    assert [sum(points(w) for w in words if copies[w] == 1) for words in lists] == [1, 2, 0]
    paths = {w.lower(): p for w, p in example["paths"].items()}
    assert set(paths) == set(anagrams.WORDS)
    assert {p[w.index("e")] for w, p in paths.items()} == {5}
    for word, path in paths.items():
        assert "".join(faces[i] for i in path) == word
        assert all(max(abs(i // 4 - j // 4), abs(i % 4 - j % 4)) == 1 for i, j in pairwise(path))
    for t, e, a in permutations(range(16), 3):
        if "".join(faces[i] for i in (t, e, a)) == "tea":
            assert any(
                max(abs(i // 4 - j // 4), abs(i % 4 - j % 4)) > 1
                for i, j in ((t, e), (e, a), (a, t))
            )
