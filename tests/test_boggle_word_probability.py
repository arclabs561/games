"""Exact word chances checked by actual word search and every small physical roll."""

import itertools
import json
import unittest
from collections import Counter
from fractions import Fraction

from boggle import word_probability
from boggle.board import get_words, make_trie
from boggle.word_probability import distinct_geometry, pattern_for, pattern_geometries, probability


def test_distinct_geometry_against_every_small_board():
    expected = Counter()
    trie = make_trie(["abc"])
    for flat in itertools.product("abcx", repeat=9):
        board = [list(flat[i : i + 3]) for i in range(0, 9, 3)]
        if "abc" in get_words(board, trie):
            expected[tuple(flat.count(letter) for letter in "abc")] += 1
    assert +distinct_geometry(3, 3, chunk=211) == +expected


def test_repeated_geometry_against_every_small_board():
    expected = {pattern: Counter() for pattern in ("ab", "aab", "aba", "aaa")}
    trie = make_trie(expected)
    for flat in itertools.product("abx", repeat=9):
        board = [list(flat[i : i + 3]) for i in range(0, 9, 3)]
        for pattern in get_words(board, trie, min_len=2):
            # The one-category AAA count leaves every non-A square as one category.
            if pattern != "aaa" or "b" not in flat:
                counts = (
                    (flat.count("a"),) if pattern == "aaa" else (flat.count("a"), flat.count("b"))
                )
                expected[pattern][counts] += 1
    for pattern, counts in pattern_geometries(3, 3).items():
        assert +counts == +expected[pattern]


def test_every_physical_roll_with_face_multiplicities():
    # 4! permutations and 2^4 face choices, checked through the actual word finder.
    cubes = ["ax", "ab", "bc", "ca"]
    words = ("abc", "aab", "aba", "aaa", "ab")
    successes = Counter()
    trie = make_trie(words)
    for order in itertools.permutations(range(4)):
        for roll in itertools.product(range(2), repeat=4):
            flat = [cubes[die][roll[die]] for die in order]
            successes.update(get_words([flat[:2], flat[2:]], trie, min_len=2))
    geometry = pattern_geometries(2, 2)
    geometry["abc"] = distinct_geometry(2, 2)
    for word in words:
        pattern, labels = pattern_for(word)
        assert probability(cubes, labels, geometry[pattern]) == Fraction(successes[word], 384)


def test_committed_report_is_recomputed():
    actual = word_probability.report()
    expected = json.loads(word_probability.RESULTS.read_text())
    # JSON turns the immutable face tuples into lists.
    assert json.loads(json.dumps(actual)) == expected
    assert actual["top_five"][0]["probability"] == "3932205375797791/20591163668275200"
    assert actual["unique_most_probable_word_certified"]
    assert actual["top_five_for_entire_dictionary_certified"]


class ExactWordsTests(unittest.TestCase):
    def test_one_die_cannot_supply_two_faces(self):
        geometry = pattern_geometries(1, 2)["ab"]
        self.assertEqual(probability(["ab", "xx"], ("a", "b"), geometry), 0)

    def test_forced_adjacent_faces(self):
        geometry = pattern_geometries(1, 2)["ab"]
        self.assertEqual(probability(["aa", "bb"], ("a", "b"), geometry), 1)

    def test_repeated_letters_on_line(self):
        geometry = pattern_geometries(1, 3)
        cubes = ["aa", "bb", "aa"]
        self.assertEqual(probability(cubes, ("a", "b"), geometry["aba"]), Fraction(1, 3))
        self.assertEqual(probability(cubes, ("a", "b"), geometry["aab"]), Fraction(2, 3))
        self.assertEqual(probability(["aa"] * 3, ("a",), geometry["aaa"]), 1)
        self.assertEqual(probability(cubes, ("a",), geometry["aaa"]), 0)

    def test_distinct_letters_on_line(self):
        self.assertEqual(
            probability(["aa", "bb", "cc"], ("a", "b", "c"), distinct_geometry(1, 3)),
            Fraction(1, 3),
        )

    def test_multiple_paths_count_board_once(self):
        geometry = pattern_geometries(2, 2)
        self.assertEqual(probability(["aa"] * 3 + ["bb"], ("a", "b"), geometry["aab"]), 1)
        self.assertEqual(probability(["aa"] * 3 + ["bb"], ("a", "b"), geometry["aba"]), 1)

    def test_qu_is_one_face(self):
        geometry = pattern_geometries(1, 2)["ab"]
        self.assertEqual(probability([("qu", "qu"), ("a", "a")], ("qu", "a"), geometry), 1)

    def test_pattern_routing(self):
        self.assertEqual(pattern_for(["t", "o", "e"]), ("abc", ("t", "o", "e")))
        self.assertEqual(pattern_for(["t", "e", "e"]), ("aab", ("e", "t")))
        self.assertEqual(pattern_for(["e", "t", "e"]), ("aba", ("e", "t")))
        self.assertEqual(pattern_for(["qu", "a"]), ("ab", ("qu", "a")))


if __name__ == "__main__":
    unittest.main()
