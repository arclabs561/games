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


def test_held_out_teams_and_embedding_neighbors():
    from pokemon.p32_review import gallery
    from pokemon.p34 import report

    data = gallery()
    assert len(data["matches"]) == 61
    for r, s in zip(data["rows"][:61], data["matches"], strict=True):
        names = {m["species"] for m in r["team"]}
        assert names.isdisjoint(m["species"] for m in s["team"])
        assert -1.00001 <= s["cosine"] <= 1.00001
    fresh = data["confirmation"]
    assert [r["team"] for r in fresh["rows"]] == [
        data["rows"][i]["team"] for i in [60, data["rows"][58]["parentIndex"], 58]
    ]
    assert all(fresh[k] == v for k, v in report(fresh["rows"]).items())
