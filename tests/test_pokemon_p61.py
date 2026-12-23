import copy

import pytest

from pokemon.p61 import BUDGET, GENES, jobs, offspring, score, summarize


def previous():
    return [dict(genes=[i % 5] * 10, s=("W" * (i * 32) + "L" * (256 - i * 32))) for i in range(6)]


def test_founders_are_matched_and_seeds_are_distinct():
    a = offspring(0, 0, None, None)
    assert a == offspring(0, 0, None, [{"finish": 4}])
    assert a != offspring(1, 0, None, None)
    assert a[0]["genes"] == [0] * 10
    assert all(sum(v != 0 for v in r["genes"]) == 3 for r in a[1:])
    assert 8 * 2 * len(a) * 256 == BUDGET


def test_crossover_masks_match_across_mutation_methods():
    parents = previous()
    saved = copy.deepcopy(parents)
    patch = [{"finish": 4, "heal": 2} for _ in range(4)]
    random = offspring(2, 1, parents, None)
    guided = offspring(2, 1, parents, patch)
    assert parents == saved
    assert guided[:2] == random[:2]
    assert [r["genes"] for r in guided[:2]] == [parents[5]["genes"], parents[4]["genes"]]
    for a, b in zip(random[2:], guided[2:], strict=True):
        assert a["mask"] == b["mask"]
        assert b["parents"] == [5, 4]
        for j, gene in enumerate(GENES):
            expected = patch[0].get(gene, parents[b["parents"][b["mask"][j]]]["genes"][j])
            assert b["genes"][j] == expected


@pytest.mark.parametrize(
    "bad",
    [
        {"finish": 5, "heal": 2},
        {"finish": -1, "heal": 2},
        {"finish": True, "heal": 2},
        {"unknown": 1, "heal": 2},
        {"finish": 1},
    ],
)
def test_invalid_guided_assignment_rejected(bad):
    with pytest.raises(ValueError):
        offspring(0, 1, previous(), [bad] * 4)


@pytest.mark.parametrize("bad", ["W" * 255, "X" * 256, ["W"] * 256, None])
def test_invalid_score_rejected(bad):
    with pytest.raises(ValueError):
        score(bad)


def test_score_gives_half_credit_to_draw_and_cap():
    assert score("WLDC" * 64) == 0.5


def test_jobs_pair_seats_and_separate_stages(monkeypatch):
    calls = []

    def draws(proc, i, phase, n):
        calls.append((i, phase, n))
        return [(phase, k) for k in range(n)]

    monkeypatch.setattr("pokemon.p61.draws", draws)
    train, test = jobs(None, 2, 0), jobs(None, 2, 4)
    assert len(train) == 256
    assert len(test) == 512
    assert calls == [(2, 1, 128), (2, 2, 128), (2, 9, 256), (2, 10, 256)]
    assert not {q["seed"] for q in train} & {q["seed"] for q in test}
    for a, b in zip(train[::2], train[1::2], strict=True):
        assert dict(a, reverse=True) == b
        assert a["reverse"] is False


def rows():
    return [
        dict(
            i=i,
            test={
                k + o: ("W" if k == "guided" else "L") * 512
                for o in "GV"
                for k in ("random", "guided", "base")
            }
            | {"networkG": "D" * 512},
        )
        for i in range(8)
    ]


def test_exact_paired_inference_and_ties():
    result = summarize(rows())
    assert result["mean"] == result["middle"] == 1
    assert result["by_opponent"] == [1, 1]
    assert result["interval"] == [1, 1]
    assert result["p"] == 2 / 256
    assert result["advance"]
    data = rows()
    for row in data:
        row["test"] = {key: "D" * 512 for key in row["test"]}
    tied = summarize(data)
    assert tied["mean"] == 0 and tied["p"] == 1
    assert not tied["advance"]


@pytest.mark.parametrize("fault", ["run", "cell", "budget"])
def test_inference_rejects_incomplete_pairs(fault):
    data = rows()
    if fault == "run":
        data[-1]["i"] = 0
    elif fault == "cell":
        del data[0]["test"]["guidedG"]
    else:
        data[0]["test"]["guidedG"] = "W" * 256
    with pytest.raises(ValueError):
        summarize(data)


def test_frozen_history_matches_offspring_and_feedback_without_key_order():
    from pokemon.p61 import HERE, feedback, feedback_digest, read

    d = read(HERE / "results/p61.json")
    edits = read(HERE / "p61_proposals.json")
    for i, h in enumerate(d["history"]):
        if i:
            report = feedback(d["history"][i - 1]["rows"])
            expected = edits[i - 1]["canonical_input"]
            assert feedback_digest(dict(reversed(report.items()))) == expected
            original = h["proposal"]
            assert original == {k: v for k, v in edits[i - 1].items() if k != "canonical_input"}
            report["mean"] += 0.01
            assert feedback_digest(report) != expected
        for row in h["rows"]:
            for a in ("guided", "random"):
                prev = d["history"][i - 1]["rows"][row["i"]][a] if i else None
                patch = edits[i - 1]["children"] if i and a == "guided" else None
                assert offspring(row["i"], i, prev, patch) == [
                    {k: v for k, v in p.items() if k not in ("stats", "s")} for p in row[a]
                ]
    assert summarize(d["rows"]) == d["summary"]
