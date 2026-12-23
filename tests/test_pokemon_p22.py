import numpy as np
import pytest

from pokemon.p22 import summarize


def test_shared_starts_and_boss_boundaries():
    d = np.full((6, 15, 16), 34)
    d[1:] += 1
    report = summarize(d)
    assert report["learned"]["silver"] == 1200
    assert report["base"]["silver"] == 0 and report["base"]["starts"] == 240
    assert report["change"]["interval"] == [1, 1]
    d[0, 0, 0] = -1
    with pytest.raises(ValueError):
        summarize(d)


def test_frozen_checkpoints_and_streaks():
    import hashlib
    import json

    from pokemon.overnight import HERE
    from pokemon.p21 import rosters

    folder = HERE / "results"
    d = json.loads((folder / "p21.json").read_bytes())
    t = json.loads((folder / "p22.json").read_bytes())
    assert d["tower"] == t
    assert t["teams"] == d["teams"] == rosters()[1]
    assert (
        hashlib.sha256((folder / "p21-models.json").read_bytes()).hexdigest()
        == t["weights"]
        == d["audit"]["weights"]["models-4.json"]
    )
    assert [c["split"] for c in d["checkpoints"]] == ["monitor"] * 5 + ["test"]
    for c in d["checkpoints"]:
        assert len(c["rows"]) == 15
        for row in c["rows"]:
            assert row["learned"] - row["base"] == row["gains"] - row["losses"]
    scores = summarize(np.array(t["paths"]))
    assert all(scores[k] == t[k] for k in ("learned", "base", "rows"))
    assert np.allclose(t["change"]["interval"], scores["change"]["interval"])
