"""Exact short-word chances and a bound certifying the dictionary's most likely words.

    uv run --group boggle python -m boggle.word_probability

Roll each die, then place the dice uniformly. Conditional on the counts of each letter,
every placement of those categories is equally likely. Count placements once, then
combine them with the polynomial whose integer coefficients count the dice's rolls.
"""

import hashlib
import json
import math
from collections import Counter
from fractions import Fraction
from itertools import permutations
from pathlib import Path

import numpy as np

from boggle.board import CUBES, load_words, word_faces

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "word-probabilities.json"


def neighbors(rows, cols):
    return [
        sum(
            1 << j
            for j in range(rows * cols)
            if max(abs(i // cols - j // cols), abs(i % cols - j % cols)) == 1
        )
        for i in range(rows * cols)
    ]


def distinct_geometry(rows, cols, chunk=131_072):
    """Placements spelling ABC, indexed by the counts of A, B and C.

    A ternary digit assigns each square to A, B or neither. For fixed A/B squares,
    collect the free squares beside a B that neighbors A. At least one C must land
    there. Binomial subtraction counts that event without counting paths twice.
    NumPy batches the finite enumeration; all counters and arithmetic are integers.
    """
    n = rows * cols
    if not 1 <= n <= 16 or chunk < 1:
        raise ValueError("use 1 to 16 squares and a positive chunk size")
    adjacent = neighbors(rows, cols)
    width = n + 1
    hist = np.zeros(width**3, dtype=np.int64)
    for begin in range(0, 3**n, chunk):
        codes = np.arange(begin, min(begin + chunk, 3**n), dtype=np.uint32)
        a = np.zeros(len(codes), dtype=np.uint32)
        b = a.copy()
        for cell in range(n):
            digit = codes % 3
            a |= (digit == 1).astype(np.uint32) << cell
            b |= (digit == 2).astype(np.uint32) << cell
            codes //= 3
        completing = np.zeros(len(codes), dtype=np.uint32)
        for cell, nearby in enumerate(adjacent):
            active = ((b & (1 << cell)) != 0) & ((a & nearby) != 0)
            completing |= active.astype(np.uint32) * nearby
        completing &= ~(a | b)
        # Cast before multiplication, since bitwise_count returns uint8.
        na = np.bitwise_count(a).astype(np.int64)
        nb = np.bitwise_count(b).astype(np.int64)
        nc = np.bitwise_count(completing).astype(np.int64)
        hist += np.bincount((na * width + nb) * width + nc, minlength=width**3)
    assert int(hist.sum()) == 3**n
    hist = hist.reshape((width, width, width))
    good = Counter()
    for na in range(width):
        for nb in range(width - na):
            assert int(hist[na, nb].sum()) == math.comb(n, na) * math.comb(n - na, nb)
            free = n - na - nb
            for available in range(free + 1):
                count = int(hist[na, nb, available])
                if count:
                    for nc in range(free + 1):
                        good[na, nb, nc] += count * (
                            math.comb(free, nc)
                            - (math.comb(free - available, nc) if nc <= free - available else 0)
                        )
    return good


def pattern_geometries(rows, cols):
    """Count category placements for AB, AAB, ABA and AAA."""
    n = rows * cols
    adjacent = neighbors(rows, cols)
    all_bits = (1 << n) - 1
    good = {pattern: Counter() for pattern in ("ab", "aab", "aba", "aaa")}
    for a_mask in range(1 << n):
        na = a_mask.bit_count()
        free = n - na
        pair_targets = any_targets = sandwich_targets = 0
        triple = False
        for cell, nearby in enumerate(adjacent):
            adjacent_a = (nearby & a_mask).bit_count()
            if a_mask & (1 << cell):
                any_targets |= nearby
                if adjacent_a:
                    pair_targets |= nearby
                if adjacent_a >= 2:
                    triple = True
            elif adjacent_a >= 2:
                sandwich_targets |= 1 << cell
        good["aaa"][na,] += triple
        for pattern, targets in (
            ("ab", any_targets),
            ("aab", pair_targets),
            ("aba", sandwich_targets),
        ):
            available = (targets & (all_bits ^ a_mask)).bit_count()
            for nb in range(free + 1):
                good[pattern][na, nb] += math.comb(free, nb) - (
                    math.comb(free - available, nb) if nb <= free - available else 0
                )
    return good


def distribution(cubes, labels):
    """Coefficients for the counts of distinct labels among the rolled faces."""
    counts = {(0,) * len(labels): 1}
    for cube in cubes:
        weights = [cube.count(letter) for letter in labels]
        weights.append(len(cube) - sum(weights))
        updated = Counter()
        for key, value in counts.items():
            for category, weight in enumerate(weights):
                if weight:
                    target = tuple(v + (category == i) for i, v in enumerate(key))
                    updated[target] += value * weight
        counts = updated
    assert sum(counts.values()) == math.prod(map(len, cubes))
    return counts


def probability(cubes, labels, geometry):
    """Weight successful category placements by labeled dice and face multiplicity."""
    n = len(cubes)
    numerator = 0
    for counts, weight in distribution(cubes, labels).items():
        numerator += (
            weight
            * geometry[counts]
            * math.prod(math.factorial(k) for k in (*counts, n - sum(counts)))
        )
    return Fraction(numerator, math.factorial(n) * math.prod(map(len, cubes)))


def expected_three_face_paths(cubes, faces, rows=4, cols=4):
    """Expected directed paths for three faces, not probability of finding the word.

    Sum over distinct dice on one path, then multiply by the number of paths.
    Uniform placement makes each ordered triple of dice equally likely.
    """
    n = rows * cols
    if len(cubes) != n or len(faces) != 3 or n < 3:
        raise ValueError("need three faces and one die per square")
    adjacent = neighbors(rows, cols)
    paths = sum(mask.bit_count() * (mask.bit_count() - 1) for mask in adjacent)
    chance = sum(
        (
            math.prod(
                Fraction(cubes[d].count(f), len(cubes[d])) for d, f in zip(ds, faces, strict=True)
            )
            for ds in permutations(range(n), 3)
        ),
        Fraction(0),
    ) / (n * (n - 1) * (n - 2))
    return paths * chance


def pattern_for(faces):
    """Choose the category pattern for two or three faces, including repeated letters."""
    unique = set(faces)
    if len(faces) == 2:
        return "ab", tuple(faces)
    if len(unique) == 3:
        return "abc", tuple(faces)
    if len(unique) == 1:
        return "aaa", (faces[0],)
    repeated = next(letter for letter in unique if faces.count(letter) == 2)
    other = next(letter for letter in unique if letter != repeated)
    pattern = "aba" if faces[0] == faces[2] else "aab"
    return pattern, (repeated, other)


def certify_longer(cubes, geometries, words, threshold):
    """A word's chance cannot exceed any of its consecutive three-face windows."""
    cache = {}
    longest = []
    exclusions = Counter()
    max_bound = Fraction(0)
    max_words = []
    for word in sorted(words):
        if len(word) <= 3:
            continue
        faces = word_faces(word)
        if faces is None or len(faces) > 16:
            exclusions["invalid_q_or_more_than_16_faces"] += 1
            continue
        if len(faces) < 3:
            # A four-letter word can be QuQu, but there is only one Qu die.
            assert faces == ["qu", "qu"]
            exclusions["two_qu_faces"] += 1
            continue
        windows = [tuple(faces[i : i + 3]) for i in range(len(faces) - 2)]
        bounds = []
        for window in windows:
            key = min(window, window[::-1])
            if key not in cache:
                pattern, labels = pattern_for(key)
                cache[key] = probability(cubes, labels, geometries[pattern])
            bounds.append(cache[key])
        bound = min(bounds)
        if bound > max_bound:
            max_bound, max_words = bound, [word]
        elif bound == max_bound:
            max_words.append(word)
        if bound >= threshold:
            longest.append({"word": word, "bound": str(bound), "faces": faces})
        exclusions["bounded_by_three_consecutive_faces"] += 1
    return {
        "longer_words": sum(exclusions.values()),
        "method_counts": dict(exclusions),
        "distinct_triplets_up_to_reversal": len(cache),
        "maximum_longer_word_bound": str(max_bound),
        "maximum_longer_word_bound_percent": float(100 * max_bound),
        "words_attaining_maximum_bound": max_words,
        "unresolved": longest,
    }


def report():
    """Recompute the compact record from the dice, dictionary and all placements."""
    words = set(load_words(HERE / "enable1.txt"))
    geometries = pattern_geometries(4, 4)
    geometries["abc"] = distinct_geometry(4, 4)
    chances = {}
    for word in sorted(w for w in words if len(w) == 3):
        faces = word_faces(word)
        if faces is None:
            chances[word] = Fraction(0)
        else:
            pattern, labels = pattern_for(faces)
            chances[word] = probability(CUBES, labels, geometries[pattern])
    ranking = sorted(chances, key=lambda word: (-chances[word], word))
    longer = certify_longer(CUBES, geometries, words, chances[ranking[0]])
    return {
        "anagrams": {
            word: {
                "probability": str(chances[word]),
                "expected_paths": str(expected_three_face_paths(CUBES, word)),
            }
            for word in ("tea", "ate", "eat")
        },
        "model": "New Boggle, independent uniform faces and uniform placement of all 16 dice",
        "dictionary_sha256": hashlib.sha256((HERE / "enable1.txt").read_bytes()).hexdigest(),
        "cube_faces": CUBES,
        "dictionary_words_at_least_three_letters": len(chances) + longer["longer_words"],
        "three_letter_words": len(chances),
        "three_letter_positive_probability": sum(p > 0 for p in chances.values()),
        "top_five": [
            {"word": w, "probability": str(chances[w]), "percent": float(100 * chances[w])}
            for w in ranking[:5]
        ],
        "longer_word_certificate": longer,
        "unique_most_probable_word_certified": (
            chances[ranking[0]] > chances[ranking[1]] and not longer["unresolved"]
        ),
        "top_five_for_entire_dictionary_certified": (
            Fraction(longer["maximum_longer_word_bound"]) < chances[ranking[4]]
        ),
    }


def main():
    RESULTS.write_text(json.dumps(report(), indent=2) + "\n")
    print("wrote", RESULTS)


if __name__ == "__main__":
    main()
