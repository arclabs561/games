import subprocess

import pytest

from pokemon.overnight import HERE, ask
from pokemon.p53_report import read
from pokemon.p55 import archived_panels, digest
from pokemon.p57 import summarize as recount
from pokemon.p58 import summarize
from tests.frontier_paths import SHOWDOWN_ROOT


def test_recorded_training_recounts_and_matches_frozen_model():
    results = HERE / "results"
    d = read(results / "p58.json")
    assert summarize(d["rows"]) == d["summary"]
    assert d["model"] == digest(results / "p58-player.json")
    counts = read(results / "p58-audit.json")
    assert sum(counts["training"].values()) == 20480
    assert sum(counts["test"].values()) == 53760
    assert [x["paired"] for x in counts["coverage"]] == [1280] * 4
    old = read(results / "p57.json")
    assert recount(old["rows"]) == old["summary"]
    assert len(archived_panels()) == 64


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Pinned Showdown required")
def test_skarmory_validator_does_not_change_pool_after_battle():
    q = dict(pool=True, gen=3, seed=53027, phase=1)
    with subprocess.Popen(
        ["node", str(HERE / "p49.js"), str(SHOWDOWN_ROOT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        before = ask(proc, q)
        assert before[3]["species"] == "Sneasel"
        teams = read(HERE / "results/p54.json")["rows"][0]["teams"]
        assert (
            len(
                ask(
                    proc,
                    dict(games=[dict(team=teams[0], rival=teams[1], gen=3, seed=[1, 2, 3, 4])]),
                )
            )
            == 1
        )
        assert ask(proc, q) == before


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Pinned Showdown required")
def test_checkpoint_plays_both_sides_of_recorded_test():
    from pokemon.p58 import pairs

    data = read(HERE / "results/p58.json")
    with subprocess.Popen(
        ["node", str(HERE / "universal_worker.js"), str(SHOWDOWN_ROOT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        batch = pairs(proc, 0, 1, True)[:2]
        jobs = [dict(q, mode="greedy") for q in batch]
        result = ask(proc, dict(model=read(HERE / "results/p58-player.json"), games=jobs))
        assert "".join(r["outcome"] for r in result) == data["rows"][0]["games"][0]["final"][:2]
