"""Check Thompson edit choices against the original binary outcomes."""

import json
from statistics import mean

import pytest

from pokemon import p118

RESULTS = p118.HERE / "results"


def test_credit_is_oriented_up_even_when_lowering_and_neutral_votes_count():
    counts = [[0.0] * 3 for _ in range(6)]
    p118.credit(counts, 4, 0, [1, 0], [0, 0])
    assert counts[2] == [0.5, 0.5, 0]
    p118.credit(counts, 0, 4, [1, 0], [0, 0])
    assert counts[2] == [0.5, 1, 0.5]
    with pytest.raises(ValueError):
        p118.credit(counts, 0, 3, [0, 0], [0, 0])
    source = {"result": "01" * 128}
    assert p118.library([source]) == [[1, 0, 0]] + [[0, 1, 0]] * 5


def test_same_practice_means_same_choices_even_if_test_inverted(monkeypatch):
    monkeypatch.setattr(p118, "STARTS", 2)
    empty = [[0.0] * 3 for _ in range(6)]
    a = p118.replay(dict(i=4, run=4, result="0" * 256), empty)
    b = p118.replay(dict(i=4, run=4, result="0" * 128 + "1" * 128), empty)
    assert a["scores"] != b["scores"]
    for x, y in zip(a["trials"], b["trials"], strict=True):
        assert x["shared"] == x["local"]
        for arm in p118.ARMS:
            for key in ("edges", "practice", "selected"):
                assert x[arm][key] == y[arm][key]
    assert empty == [[0.0] * 3 for _ in range(6)]
    strong = [[100.0, 2.0, 1.0]] * 6

    def score(mask):
        return (mask % 2, 0)

    assert p118.search(score, strong, "local", "a") == p118.search(score, empty, "local", "a")


def test_complete_rebuild_and_each_edit():
    d = json.loads((RESULTS / "p118.json").read_bytes())
    assert p118.build() == d
    assert p118.article(d) == (RESULTS / "p118.md").read_text()
    raw = {c["i"]: c for c in json.loads((RESULTS / "p106.json").read_bytes())["cases"]}
    assert set(d["training"]) == {i for i, c in raw.items() if c["run"] <= 2}
    assert {r["case"] for r in d["rows"]} == set(raw) - set(d["training"])
    assert [sum(x) for x in d["prior"]] == [20] * 6
    for r in d["rows"]:
        outcomes = raw[r["case"]]["result"]
        assert len(r["trials"]) == 32
        for t in r["trials"]:
            assert len({p["start"] for p in t.values()}) == 1
            for path in t.values():
                seen = [path["start"]]
                for a, b in path["edges"]:
                    assert a in seen and b not in seen and (a ^ b).bit_count() == 1
                    seen.append(b)
                assert len(seen) == 8
                practice = [sum(outcomes[i + k] == "1" for k in (0, 64)) for i in seen]
                assert path["practice"] == practice
                m = path["selected"]
                assert practice[seen.index(m)] == max(practice)
                assert path["test"] == [int(outcomes[k + m] == "1") for k in (128, 192)]
    diffs = [
        mean((sum(t["shared"]["test"]) - sum(t["local"]["test"])) / 2 for t in r["trials"])
        for r in d["rows"]
    ]
    assert d["primary"]["groups"] == diffs
    assert d["primary"]["mean"] == mean(diffs)
