import json
from pathlib import Path

import pytest

from pokemon import dome, dome_figures, dome_scout, tower


def test_overlap_and_score_budget():
    earlier = {frozenset(t) for group in dome.panels() for t in group}
    panel = tower.opponents()
    ids = [frozenset(t) for ts in panel.values() for t in ts]
    assert len(set(ids)) == len(ids) == 70
    assert not earlier.intersection(ids)

    def evaluate(team, player, split):
        return [int(player == "tactical")] * len(panel[split])

    row = tower.optimize(1, evaluate)
    assert len({tuple(r["team"]) for r in row["candidates"]}) == 16
    assert all(len(set(r["team"])) == 3 for r in row["candidates"])
    assert tower.cross(row, evaluate)["selected_chosen"] == dict(
        wins=56, clears=8, longest=56, blocks=[7] * 8
    )
    for level in tower.LEVELS:
        box = tower.tower_box(level)
        assert {s["level"] for s in box.values()} == {level}
        assert {"Hail", "Sandstorm", "RainDance", "SunnyDay"} <= {
            s["moves"][-1] for s in box.values()
        }


def test_audit_and_screening_split():
    root = Path(dome.__file__).parent / "results"
    d = json.loads((root / "dome.json").read_text())
    diag = dome_figures.diagnostics(d)
    assert diag["paired"] == [51, 23, 13, 9]
    assert sum(diag["turns"].values()) == 2784
    assert sum(diag["picks"].values()) == 192
    keys = list(dome_scout.observations(d))
    folds = json.loads((root / "dome-scout.json").read_text())["fold_indices"]
    assert sorted(i for f in folds for i in f) == list(range(len(keys)))
    for fold in folds:
        groups = {frozenset(keys[i][1]) for i in fold}
        assert all(frozenset(t) not in groups for i, (_, t) in enumerate(keys) if i not in fold)
    d["records"][0][0]["win"] ^= 1
    with pytest.raises(ValueError, match="Side mismatch"):
        dome_figures.audit(d)
