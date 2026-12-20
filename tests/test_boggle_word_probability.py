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


def test_path_expectation_against_all_physical_rolls():
    from boggle.word_probability import expected_three_face_paths

    cubes = ["aa", "ab", "bc", "ca"]
    total = Counter()
    # Every pair of different squares touches on a 2 by 2 board. Count paths,
    # independently of the category geometry and of the board-once finder.
    for order in itertools.permutations(range(4)):
        for roll in itertools.product(range(2), repeat=4):
            flat = [cubes[d][roll[d]] for d in order]
            total.update(
                "".join(flat[i] for i in path) for path in itertools.permutations(range(4), 3)
            )
    for word in ("abc", "bac", "cab", "aab", "aba", "aaa"):
        assert expected_three_face_paths(cubes, word, 2, 2) == Fraction(total[word], 384)


def test_anagrams_share_expectation_not_board_probability():
    from boggle.board import CUBES
    from boggle.word_probability import expected_three_face_paths, neighbors

    assert sum(m.bit_count() * (m.bit_count() - 1) for m in neighbors(4, 4)) == 408
    record = json.loads(word_probability.RESULTS.read_text())["anagrams"]
    expectations = {expected_three_face_paths(CUBES, word) for word in record}
    assert len(expectations) == 1
    for word, row in record.items():
        assert Fraction(row["expected_paths"]) == expected_three_face_paths(CUBES, word)
    assert Fraction(record["tea"]["probability"]) > Fraction(record["ate"]["probability"])
    assert Fraction(record["ate"]["probability"]) > Fraction(record["eat"]["probability"])


def test_cupcake_hall_obstruction_and_classic_witness():
    from boggle.board import CLASSIC_CUBES, CUBES, cube_matching, possible, witness_board

    assert possible("cup") and possible("cake") and not possible("cupcake")
    demands = "ccpk"
    eligible = {i for i, die in enumerate(CUBES) if set(demands).intersection(die)}
    assert len(eligible) == 3
    assert cube_matching(demands) is None
    for i in range(4):
        match = cube_matching(demands[:i] + demands[i + 1 :])
        assert match is not None and len(set(match)) == 3
    board = witness_board("cupcake", CLASSIC_CUBES)
    assert set(get_words(board, make_trie(["cupcake"]))) == {"cupcake"}
    examples = json.loads((word_probability.HERE.parent / "book/assets/boggle.json").read_text())
    dice = [tuple(d.lower()) for d in examples["classic"]]
    assert len(set(dice)) == 7 and set(dice) <= set(CLASSIC_CUBES)
    assert all(c in die for c, die in zip("cupcake", dice, strict=True))


def test_cup_and_cake_share_a_cube_on_the_printed_board():
    from boggle.board import CUBES, parse_board, roll_ways

    folder = word_probability.HERE
    examples = json.loads((folder.parent / "book/assets/boggle.json").read_text())
    letters = examples["roll"]
    board = parse_board(letters)
    assert roll_ways(board) > 0
    assert "\n".join(" ".join(row).upper() for row in board) in (folder / "README.md").read_text()
    dice = (6, 14, 2, 7, 0, 5, 8, 10, 15, 1, 3, 9, 11, 13, 4, 12)
    assert sorted(dice) == list(range(16))
    for die, letter in zip(dice, letters.lower(), strict=True):
        assert letter in CUBES[die]
    words = {"cup", "cake", "tea", "eat", "ate"}
    assert set(get_words(board, make_trie(words | {"cupcake"}))) == words
    assert examples["cup"] == [5, 1, 2]
    assert examples["cake"] == [5, 9, 10, 11]
    walk = examples["cup"] + examples["cake"]
    assert "".join(letters[i] for i in walk) == "CUPCAKE"
    assert all(
        max(abs(i // 4 - j // 4), abs(i % 4 - j % 4)) == 1 for i, j in itertools.pairwise(walk)
    )
    assert [i for i, n in Counter(walk).items() if n > 1] == [5]
    # In the chapter's last diagram the A above the E completes the triangle.
    assert letters[8:11] + letters[12:15] == "LAKTEA"
    assert all(
        max(abs(i // 4 - j // 4), abs(i % 4 - j % 4)) == 1
        for i, j in itertools.combinations((9, 12, 13), 2)
    )
    for word, path in {"TEA": (12, 13, 9), "EAT": (13, 9, 12), "ATE": (9, 12, 13)}.items():
        assert "".join(letters[i] for i in path) == word


def test_boyan_is_already_beaten_under_identical_rules():
    from boggle.board import load_words, parse_board, points

    trie = make_trie(load_words(word_probability.HERE / "enable1.txt"))
    for letters, expected in [
        ("RSTCSDEIAEGNLRPEAT ESMSSID".replace(" ", ""), (10112, 2290)),
        ("ligdrmanesietildsracsepes", (10397, 2338)),
    ]:
        found = set(get_words(parse_board(letters), trie, min_len=3))
        assert (sum(map(points, found)), len(found)) == expected


def test_unseen_uses_board_incidence_not_token_count():
    from boggle.unseen import estimates

    # A frequent word changes the number of tokens but not the predicted number
    # of unseen words per next board. Two singleton words in four boards => 1/2.
    assert estimates(Counter({"tea": 4, "ate": 1, "eat": 1}), 4) == (0.5, 0.75)
    assert estimates(Counter({"tea": 400, "ate": 1, "eat": 1}), 4) == (0.5, 0.75)


def test_unseen_record_reproduces_frozen_vocabulary_evaluation():
    from boggle.unseen import HERE, report

    record = json.loads((HERE / "results" / "unseen.json").read_text())
    assert report() == record
    for seed in record["seeds"]:
        rows = [r for r in record["rows"] if r["seed"] == seed]
        for cutoff in record["cutoffs"]:
            total = next(r for r in rows if r["boards"] == cutoff and r["letters"] == "all")
            groups = [r for r in rows if r["boards"] == cutoff and r["letters"] != "all"]
            assert total["actual_missing"] == sum(r["actual_missing"] for r in groups)
            assert (
                abs(
                    total["observed_new_per_board"]
                    - sum(r["observed_new_per_board"] for r in groups)
                )
                < 1e-10
            )
