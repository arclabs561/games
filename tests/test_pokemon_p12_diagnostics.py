import pytest

from pokemon.p12_diagnostics import diversity, render, summarize


def payload():
    team = [["A", 0, "", ""], ["B", 0, "Berry", ""], ["C", 0, "", ""], "damage"]
    proposals = [
        dict(team=team, origin="uniform", status="evaluated", reason="", survived=True),
        dict(team=team, origin="uniform", status="screened", reason="", survived=False),
        dict(team=None, origin="cross", status="rejected", reason="conflict", survived=False),
    ]
    return dict(
        phase="selection",
        panel=[[3, [{"species": "A"}, {"species": "B"}, {"species": "C"}]]],
        arms={"random": {"proposals": proposals}},
    )


def test_counts_preserve_repeated_attempts_and_shared_opponents(tmp_path):
    result = summarize([payload(), {"phase": "validation"}])
    arm = result["arms"]["random"]
    assert arm["all_teams"] == 2
    assert arm["evaluated_teams"] == 1
    assert arm["all_empty"] == [2, 0, 2]
    assert arm["reasons"] == {"conflict": 1}
    assert arm["effective_species"] == {"all": 3, "evaluated": 3}
    assert result["opponent_species"] == {"A": 1, "B": 1, "C": 1}
    render(result, tmp_path / "plot.png")
    assert (tmp_path / "plot.png").read_bytes().startswith(b"\x89PNG")


def test_concentration_and_invalid_survival():
    assert diversity({"A": 9, "B": 1}) == pytest.approx(100 / 82)
    data = payload()
    data["arms"]["random"]["proposals"][1]["survived"] = True
    with pytest.raises(ValueError, match="Unevaluated survivor"):
        summarize([data])
