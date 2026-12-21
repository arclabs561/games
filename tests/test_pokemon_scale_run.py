import random
from types import SimpleNamespace

import pytest

from pokemon.scale_run import ArchiveBox, Scale, team


def test_cycles_are_paired_and_use_only_training():
    box = ArchiveBox.__new__(ArchiveBox)
    panel = list(box.sample(random.Random("P11-1-1"), 233))
    assert panel == list(box.sample(random.Random("P11-1-1"), 233))
    assert len(panel) == 233
    assert all(set(panel[i : i + 64]) == set(range(64)) for i in (0, 64, 128))
    assert len(set(panel[192:])) == 41
    assert panel != list(box.sample(random.Random("P11-1-2"), 233))


def test_resume_finalists():
    assert team([["a"], ["b"], ["c"], "damage"]) == (("a",), ("b",), ("c",), "damage")


def test_final_panel_and_policy_crossover(tmp_path, monkeypatch):
    run = Scale.__new__(Scale)
    run.out = tmp_path
    run.step = run.selection = 1
    run.prefix = "fixture"
    run.args = SimpleNamespace(smoke=False, schedule="16")
    run.seeds = 1
    run.panel_size = 140
    run.state = dict(games=0, capped=0, cap=1960)
    run.box = ArchiveBox.__new__(ArchiveBox)
    run.pool = {"test": [((str(i),), ("a",), ("b",), "damage") for i in range(64)]}
    run.frozen = [[(*t[:3], "tactical") for t in run.pool["test"][:2]]]
    run.siblings = {}
    run.batches = []
    records = []

    def play(teams, opps, label, schedule, block):
        records.append((teams, opps, label, block))
        return [[[0, True]] * len(opps) for _ in teams], [280]

    monkeypatch.setattr(run, "fleet", SimpleNamespace(play=play), raising=False)
    saved = {}

    def save(**payload):
        run.step += 1
        saved[run.step] = payload

    monkeypatch.setattr(
        run, "store", SimpleNamespace(read=lambda i: (None, saved[i])), raising=False
    )
    monkeypatch.setattr(run, "save", save)
    monkeypatch.setattr(run, "guard", lambda: None)
    monkeypatch.setattr(run, "update", lambda: None)
    run.run()
    assert len(records) == 7
    assert {tuple(r[1]) for r in records} == {tuple(records[0][1])}
    assert set(records[0][1]) == set(range(64, 128))
    assert {r[2] for r in records} == {"fixture-fresh"}
    assert [r[3] for r in records] == [-1, -1, 100, 101, 102, 103, 104]
    assert [r[0][0][3] for r in records] == ["tactical", "damage"] + ["tactical"] * 5
    assert run.state["games"] == run.state["capped"] == 1960
    with pytest.raises(ValueError, match="cap"):
        run.play(run.frozen[0], [64], "extra")
