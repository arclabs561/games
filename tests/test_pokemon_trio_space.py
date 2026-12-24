import pytest

from pokemon.trio_space import space


def test_permutations_do_not_inflate_coverage():
    assert space("ABCD", ["ABC", "CBA", "ABC", "BCD"]) == dict(
        species=4, possible=4, ordered=24, seen=2, percent=50
    )
    with pytest.raises(ValueError, match="outside"):
        space("ABCD", ["ABA"])
    with pytest.raises(ValueError, match="outside"):
        space("ABCD", ["ABX"])


def test_archives_deduplicate_without_changing_the_denominator():
    from pokemon.overnight import HERE
    from pokemon.p53_report import read
    from pokemon.trio_space import coverage

    study = [read(HERE / "results" / (k + ".json")) for k in ("p75", "p76", "width", "p77")]
    totals = coverage(*study)
    assert totals["screen"]["possible"] == 204156
    assert totals["total"]["possible"] == 1499784
    assert totals["total"]["ordered"] == 8998704
    assert totals["shared"] == 385
    assert totals["combined"]["seen"] == 30747
    assert (
        totals["combined"]["seen"] <= totals["total"]["seen"] <= 30747 + totals["adaptive"]["seen"]
    )
