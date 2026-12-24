"""Validate the paired result directly from saved scores."""

import numpy as np

from pokemon.overnight import HERE
from pokemon.p53_report import read
from pokemon.p76_analysis import contrast


def test_held_out_scores_and_mutations():
    study = read(HERE / "results/p77.json")
    outcomes = {k: {} for k in study["means"]}
    for r in study["finalists"]:
        assert len(r["test"]) == 24 and r["seed"] not in outcomes[r["arm"]]
        outcomes[r["arm"]][r["seed"]] = r["test"]
    for arm, values in outcomes.items():
        assert set(values) == set(range(28))
        assert np.mean(list(values.values())) == study["means"][arm]
        assert sum(study["edits"][arm].values()) == 28 * 5 * 14

    def paired(a, b):
        return contrast([np.subtract(outcomes[a][i], outcomes[b][i]) for i in range(28)], seed=77)

    assert paired("inherit", "fixed") == study["primary"]
    assert paired("redraw", "fixed") == study["redraw_minus_fixed"]
    assert paired("inherit", "redraw") == study["inherit_minus_redraw"]
