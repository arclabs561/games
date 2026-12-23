import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from pokemon.tower_results import HERE, matchup_rows, report, validate_row
from tests.frontier_paths import EMERALD_ROOT


def test_complete_plot_keys():
    data = json.loads((HERE / "plot_keys.json").read_bytes())
    ids = re.findall(r"^\['([A-Z]\d+)'", (HERE / "review_gallery.html").read_text(), re.M)
    assert len(ids) == 28 and set(ids) == set(data)
    for guide in data.values():
        assert set(guide) == {"axes", "marks", "sample", "method"} and all(guide.values())


def test_paired_counts_group_by_unordered_trio():
    opponents = [[[n] for n in s] + ["power"] for s in ["ABC", "BAC", "DEF"]]
    w = np.array([[[1, 1, 0, 0, 0], [1, 0, 1, 0, 1]]])
    a, b = matchup_rows([0, 0, 1, 1, 2], opponents, w, np.zeros_like(w))
    assert a["draws"] == 4 and a["builds"] == 2
    assert a["split"] == [1, 1, 1, 1] and a["wins"] == [[2, 2]]
    assert b["split"] == [0, 1, 0, 0]


def test_mismatched_frozen_team_rejected():
    row = dict(seed=1, condition="selected")
    payload = dict(test=row, batches=[dict(label="P11-fresh", teams=[])])
    with pytest.raises(ValueError, match="finalist"):
        validate_row(payload, ["X", "Y"], "selected", 1)


@pytest.mark.skipif(not os.getenv("P11_ARCHIVE"), reason="Local completed P11 required")
def test_all_validation_points_and_panel_weights():
    base = Path(os.environ["P11_ARCHIVE"])
    if not (base / "scale-run/results.json").exists():
        pytest.skip("P11 incomplete")
    d = report(base, EMERALD_ROOT)
    assert sum(n for _, n, _ in d["trios"]) == 40000
    assert sum(f for _, _, f in d["trios"]) == 40
    assert len(d["catalog"]) == 209
    assert d["trios"][0] == (("Latios", "Metagross", "Shedinja"), 15845, 17)
    assert len(d["matchups"]) == 28
    assert sum(r["draws"] for r in d["matchups"]) == 4900
    totals = np.sum([r["split"] for r in d["matchups"]], axis=0)
    assert totals.sum() == 98000
    assert totals[2] - totals[1] == -84
    assert len(d["builds"]) == 6
    assert len(d["growth"]["generations"]) == 1000
