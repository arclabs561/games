import numpy as np

from pokemon.p24 import starting_teams
from pokemon.p35 import choose, report
from pokemon.p35_model import Design
from pokemon.p37 import fit


def test_matched_fit_starts_without_an_existing_model(tmp_path):
    ref, others = starting_teams()
    teams = [ref, *others]
    types = {m["species"]: ["Normal"] for t in teams for m in t}
    design = Design(teams, teams, types, [(i, i, 0) for i in range(6)])
    y = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    mode, stats = fit(design, y, "both", 11, tmp_path)
    w = np.load(tmp_path / "both-11.npy")
    assert mode == "both" and stats["converged"]
    assert np.isclose(design.compute(w, "both", y)[0], stats["loss"])
    assert stats["loss"] < 6 * np.log(2)


def test_larger_panel_and_early_loss():
    assert choose(np.arange(256)) == list(range(7, 256, 8))
    rows = [dict(lengths=[i % 8] * 32) for i in range(256)]
    frozen = {}
    probs = {}
    for mode, order in [("additive", -1), ("both", 1)]:
        chosen = choose(order * np.arange(256))
        frozen[mode] = dict(chosen=chosen, individual=[chosen], predictions=np.arange(256) % 8)
        probs[mode] = np.full((1, 256, 32, 70), 0.5)
    result = report(frozen, rows, probs, shape=(256, 32))
    assert result["primary"]["interval"] == [7.0, 7.0]
    assert result["primary"]["iqm"] == 7
    assert np.isclose(result["metrics"]["both"]["logLoss"], np.log(2))


def test_recorded_choices_and_fresh_trios():
    import json

    from pokemon.overnight import HERE
    from pokemon.p37_audit import check_scores

    data = json.loads((HERE / "results/p37.json").read_bytes())
    assert len(check_scores(data)) == 512
    assert len(data["training"]["diagnostics"]["both"]) == 5
    assert all(
        0 < fit["steps"] <= 1200
        for fits in data["training"]["diagnostics"].values()
        for fit in fits
    )
