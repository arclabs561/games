import random
from pathlib import Path
from threading import Lock

import pytest

from pokemon.p24 import starting_teams
from pokemon.p32 import Builds, edits, generation, key

SIM = Path("/tmp/p3-dome/pokemon-showdown/dist/sim")


@pytest.mark.skipif(not SIM.exists(), reason="local simulator")
def test_actual_distance_after_legal_mutation():
    ref = starting_teams()[0]
    assert edits(ref, ref[::-1]) == ["order"]
    radii = [1, 2, 3, 3, 2, 1, 3, 2]
    with Builds(SIM, 100) as box:
        rows = generation(box, Lock(), random.Random(21), ref, {key(ref)}, radii)
        assert all(box.valid(rows))
        assert len(set(map(key, rows))) == 8
        assert [len(edits(ref, r)) for r in rows] == radii
