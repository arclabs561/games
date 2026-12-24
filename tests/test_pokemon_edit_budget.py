from pokemon.edit_budget import choices, curve
from pokemon.overnight import HERE
from pokemon.p53_report import read


def test_choices_favor_earliest_available_tied_build():
    assert choices([3, 3, 2, 3], 2).tolist() == [3, 0, 0, 0]
    assert choices([1, 2, 2, 3], 2).tolist() == [0, 1, 0, 2]


def test_budget_endpoints_use_the_original_and_actual_frozen_choices():
    study = read(HERE / "results/p75.json")
    rows = curve(study)
    assert sum(r["subsets"] for r in rows) == 4096
    assert rows[0]["fresh"] == rows[0]["selection"] == 0
    assert rows[-1]["fresh"] == study["summary"]["primary"]["mean"]
    assert all(a["selection"] <= b["selection"] for a, b in zip(rows, rows[1:], strict=False))
