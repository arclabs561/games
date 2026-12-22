import base64
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pytest

from pokemon.scale_choices import dataset
from pokemon.scale_pick_plot import counts

BASE = Path(os.environ.get("P11_ARCHIVE", "."))


@pytest.mark.skipif(not (BASE / "plot-review/radar.json").exists(), reason="Requires archived P11")
def test_real_evaluated_rosters_and_canonical_builds():
    step = json.loads((BASE / "plot-review/radar.json").read_bytes())["step"]
    result = dataset(BASE, step)
    rows = np.frombuffer(gzip.decompress(base64.b64decode(result["packed"])), dtype="<u2").reshape(
        -1, 4
    )
    assert rows.shape == (step * 128, 4)
    winners = (rows[:, 3] & 32768) != 0
    assert np.all(winners.reshape(-1, 64).sum(axis=1) == 1)
    assert int(rows[:, :3].max()) < len(result["builds"])
    keys = [(b["name"], b["item"], tuple(b["moves"]), tuple(b["evs"])) for b in result["builds"]]
    assert len(keys) == len(set(keys))
    assert np.all((rows[:, 3] & 32767) < len(result["players"]))
    assert len(result["portraits"]) == 209
    entries, won = counts(result)
    assert entries.sum() == 128 * step and won.sum() == 2 * step
    assert np.all(won <= entries)
    assert len(result["scores"]) == 2 * step
    assert all(0 <= n <= 233 for n in result["scores"])


def test_invalid_steps(tmp_path):
    for step in (0, -1, True, 20001):
        with pytest.raises(ValueError, match="Invalid"):
            dataset(tmp_path, step)
