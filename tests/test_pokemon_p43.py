import random

import pytest

from pokemon.p43 import summarize, trio


def test_unique_species_even_with_repeated_builds():
    pool = [dict(species=s) for s in ["A", "A", "B", "C"]]
    for seed in range(100):
        result = trio(random.Random(seed), pool)
        assert len({pool[i]["species"] for i in result}) == 3


def test_all_search_seeds_required():
    with pytest.raises(ValueError, match="Missing"):
        summarize([])
