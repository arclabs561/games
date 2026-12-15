"""Compare the first move with independent exhaustive continuations and saved counts."""

import json
from functools import cache

import pytest

from mastermind import fallout3 as fo
from mastermind.first_guess import RESULTS, balanced_parts, compare


def exhaustive_after(screen, guess):
    """Try every screen word after each reply, without solver bounds or partitions."""

    @cache
    def best(words, left):
        if left == 0 or not words:
            return 0
        return max(after(g, words, left) for g in screen)

    def after(g, words, left):
        groups = {}
        for word in words:
            if word != g:
                reply = sum(a == b for a, b in zip(word, g, strict=True))
                groups.setdefault(reply, []).append(word)
        return int(g in words) + sum(best(tuple(part), left - 1) for part in groups.values())

    return after(guess, tuple(screen), 4)


def test_more_balanced_can_lose_despite_optimal_continuations():
    example = json.loads(RESULTS.read_text())["examples"]["loss"]
    screen = example["screen"]
    table = fo.likeness_table(screen)
    candidates = list(range(len(screen)))
    assert screen[fo.minimax(table, candidates)] == "agas"
    assert screen[balanced_parts(table, candidates)] == "weep"
    assert exhaustive_after(screen, "agas") == 16
    assert exhaustive_after(screen, "weep") == 15
    assert max(fo.most_cracked(table)) == 16
    for word, counts in (("agas", [9, 6, 1]), ("weep", [7, 5, 2, 1])):
        groups = sorted(
            fo.partition(table, screen.index(word), candidates).values(), key=len, reverse=True
        )
        assert [max(fo.most_cracked(table, 3, p)) for p in groups] == counts


def test_all_saved_examples_have_independently_checked_first_moves():
    for example in json.loads(RESULTS.read_text())["examples"].values():
        for g in example["guesses"]:
            assert exhaustive_after(example["screen"], example["screen"][g]) == example["values"][g]


def test_histograms_reproduce_paired_comparison():
    record = json.loads(RESULTS.read_text())
    assert record["dictionary_sha256"] == fo.ENABLE_SHA256
    all_gains = []
    all_shares = [[], []]
    for level in record["levels"].values():
        gains, shares = [], [[], []]
        outcomes = dict(win=0, loss=0, tie=0)
        for old, new, top, count in level["counts"]:
            assert 0 < old <= top <= level["words"] and 0 < new <= top
            gains.extend([(new - old) / level["words"]] * count)
            for arm, value in enumerate((old, new)):
                shares[arm].extend([value / top] * count)
            outcomes["win" if new > old else "loss" if new < old else "tie"] += count
        assert len(gains) == record["screens_per_level"]
        assert outcomes == {k: level["outcomes"].get(k, 0) for k in outcomes}
        assert fo.mean_interval(gains) == pytest.approx(level["paired_success_gain"])
        all_gains.extend(gains)
        for arm in (0, 1):
            assert fo.mean_interval(shares[arm]) == pytest.approx(level["share_of_optimum"][arm])
            all_shares[arm].extend(shares[arm])
    assert fo.mean_interval(all_gains) == pytest.approx(record["overall_paired_success_gain"])
    for arm in (0, 1):
        assert fo.mean_interval(all_shares[arm]) == pytest.approx(
            record["overall_share_of_optimum"][arm]
        )


def test_small_comparison_is_reproducible():
    assert compare(2, 11) == compare(2, 11)
