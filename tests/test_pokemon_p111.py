"""Local neighbors, strict paired acceptance, matched budget and identity checks."""

from copy import deepcopy

from pokemon import p111_ops
from pokemon.p111 import interval
from pokemon.team_genome import identity
from tests.test_pokemon_p101_ops import configured, starting


def test_neighbors_are_local_and_threshold_changes_preserve_other_stats():
    sampler = configured()
    parent = starting(sampler)["candidates"][0]
    before = deepcopy(parent)
    options = p111_ops.neighbors(sampler, parent, 0)
    assert len(options) >= 2 and parent == before
    assert [c["op"] for c in options[:2]] == ["lead", "lead"]
    for child in options:
        assert child["parents"] == [0] and child["copied_first"]
        assert identity(child["team"]) != identity(parent["team"])
        if child["op"] == "ev_threshold":
            old = sampler.stats(parent["team"])[child["slot"]]
            new = sampler.stats(child["team"])[child["slot"]]
            assert any(new[k] > old[k] for k in old)
            assert all(new[k] >= old[k] for k in old)


def test_duel_ties_retain_parent_and_survivors_never_duplicate():
    row = dict(run="test")
    ids = list(range(6))
    scores = {str(i): [5, 5] for i in ids}
    scores["5"] = [6, 5]
    r = p111_ops.select(row, ids, scores, 1)
    assert r["duels"][0]["winner"] == 0
    assert r["duels"][1]["winner"] == 5
    assert len(set(r["survivors"])) == 3
    assert 4 not in r["ranked"] and 1 not in r["ranked"]


def test_real_operator_budget_local_probes_and_ordinary_recombination():
    for arm in ("ordinary", "memetic"):
        sampler = configured()
        row = starting(sampler)
        row["candidates"] = row["candidates"][:6]
        row["arm"] = arm
        scores = {str(i): [6 - i, 6 - i] for i in range(6)}
        row["rounds"] = [p111_ops.select(row, list(range(6)), scores, 0)]
        before = deepcopy(row["candidates"])
        ids = p111_ops.advance(sampler, row, 1)
        assert row["candidates"][:6] == before
        assert len(ids) == len(set(ids)) == 6
        assert len(row["candidates"]) == 9
        assert len({identity(row["candidates"][i]["team"]) for i in ids}) == 6
        assert row["candidates"][6]["p111_origin"] == "ordinary"
        for c in row["candidates"][7:]:
            assert c["p111_origin"] == ("local" if arm == "memetic" else "ordinary_probe")
        assert row["candidates"][7]["anchor"] == 0 and row["candidates"][8]["anchor"] == 1


def test_run_bootstrap_has_no_second_resampling_stage():
    assert interval([[0, 4] * 4] * 12)["interval"] == [2, 2]


def test_published_report_rebuilds_from_recorded_run_results(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from pokemon import p111

    root = Path(p111.__file__).parent
    recorded = json.loads((root / "results/p111.json").read_text())
    text = (root / "results/p111.md").read_text()
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(p111, "HERE", tmp_path)
    p111.report(recorded)
    assert json.loads((tmp_path / "results/p111.json").read_text()) == recorded
    assert (tmp_path / "results/p111.md").read_text() == text
