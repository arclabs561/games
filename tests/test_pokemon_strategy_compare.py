"""Verify each displayed effect from the held-out scores rather than practice ranks."""

from statistics import mean

import pytest

from pokemon.overnight import HERE
from pokemon.p53_report import read
from pokemon.p116_ops import metrics
from pokemon.strategy_compare import FILES, panel

ROOT = HERE / "results"


def test_all_six_studies_and_secondary_outcomes():
    charts = panel(ROOT)
    assert [(x["study"], x["unit"]) for x in charts][:8] == [
        (111, "wins"),
        (112, "wins"),
        (112, "wins"),
        (113, "points"),
        (114, "wins"),
        (115, "points"),
        (116, "cells"),
        (116, "wins"),
    ]
    rows = {i: read(ROOT / f"p{i}.json")["rows"] for i in range(111, 117)}
    assert len(FILES) == 8

    def streak(i, arm, field):
        return mean(mean(r[field]) for r in rows[i] if r["arm"] == arm)

    def iv(arm):
        return 100 * mean(mean(f[arm]["heldout"] for f in r["folds"]) for r in rows[113])

    def chosen(arm):
        return mean(mean(r["arms"][arm]["test"]) for r in rows[114])

    def rate(arm):
        return 100 * mean(mean(r[arm]) for r in rows[115])

    def archive(arm, k):
        return mean(metrics(r["frozen"], r["test"])[k] for r in rows[116] if r["arm"] == arm)

    expected = [
        (streak(111, "memetic", "streaks"), streak(111, "ordinary", "streaks")),
        (streak(112, "cma", "heldout"), streak(112, "iid", "heldout")),
        (streak(112, "snes", "heldout"), streak(112, "iid", "heldout")),
        (iv("gp"), iv("uniform")),
        (chosen("relaxed"), chosen("uniform")),
        (rate("evolved"), rate("fixed")),
        (archive("map_elites", "qd"), archive("global", "qd")),
        (archive("map_elites", "best"), archive("global", "best")),
    ]
    for point, (score, base) in zip(charts[:8], expected, strict=True):
        assert point["n"] == (96 if point["study"] == 113 else 12)
        assert point["value"] == pytest.approx(score)
        assert point["baseline"] == pytest.approx(base)
        assert point["change"] == pytest.approx(score - base)
        assert point["interval"][0] <= point["interval"][1]
        assert point["ahead"] + point["behind"] <= point["n"]
        assert point["omitted"][0] - 1e-9 <= point["change"] <= point["omitted"][1] + 1e-9
    trial = read(ROOT / "p117.json")
    primary = charts[8]
    assert primary["study"] == 117
    for name, key in [("direct", "baseline"), ("relaxed", "value")]:
        assert primary[key] == pytest.approx(
            mean(mean(r["arms"][name]["test"]) for r in trial["rows"])
        )
    shared = read(ROOT / "p118.json")
    assert charts[9]["study"] == 118
    counts = charts[9]["decisions"]
    assert counts["better"] + counts["worse"] <= counts["different"] <= counts["starts"]
    assert counts["net"] * 100 / (2 * counts["starts"]) == pytest.approx(charts[9]["change"])
    assert counts["flat"] == sum(
        all(
            len(set(x["result"][k : k + 64].translate(str.maketrans("CD", "00")))) == 1
            for k in (128, 192)
        )
        for x in read(ROOT / "p106.json")["cases"]
        if x["run"] > 2
    )
    for name, key in [("shared", "value"), ("local", "baseline")]:
        assert charts[9][key] == pytest.approx(
            100 * mean(mean(t[name]["test"]) for r in shared["rows"] for t in r["trials"])
        )


def test_every_inspected_edit_was_actually_offered():
    import hashlib

    path = ROOT / "p114-options.json"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        in (HERE.parent / "experiments/plans/P117.md").read_text()
    )
    pools = read(path)
    for row in read(ROOT / "p117.json")["rows"]:
        pool = pools[row["group"]]
        assert len(pool["options"]) == len(set(pool["direct_ranking"])) == 24
        assert row["arms"]["direct"]["picks"] == pool["direct_ranking"][:4]
        for arm in row["arms"].values():
            assert len(set(arm["picks"])) == len(arm["practice"]) == 4
            assert arm["practice"][arm["picks"].index(arm["winner"])] == max(arm["practice"])
            assert arm["kind"] == pool["options"][arm["winner"]]["kind"]
