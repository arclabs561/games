from pokemon import dome


def test_generation_budget_and_replacements():
    steps = []
    rows, history = dome.search(
        lambda team: int("Flygon" in team), lambda r, h: steps.append(len(r))
    )
    assert steps == [4, 12, 20, 28, 36, 44, 52]
    by_id = {r["id"]: r for r in rows}
    for row in rows:
        assert len(set(row["team"])) == 6
        if row["parent"]:
            parent = by_id[row["parent"]]
            assert sum(a != b for a, b in zip(parent["team"], row["team"], strict=True)) == 1
    for arm in ("evo", "random"):
        pool = [r for r in rows if r["arm"] in ("initial", arm)]
        assert len({tuple(r["team"]) for r in pool}) == 28
        for step in history:
            assert by_id[step[arm]] == max(
                (r for r in pool if r["generation"] <= step["generation"]), key=lambda r: r["wins"]
            )


def test_adaptive_training_and_test_split():
    train, test = dome.panels()
    assert len({frozenset(t) for t in train + test}) == 72
    assert len(dome.jobs(list(dome.POOL)[:6], train, "train")) == 48
    for s in dome.box().values():
        assert s["level"] == 50
        assert sum(s["evs"].values()) == 509
        assert max(s["evs"].values()) <= 252
        assert s["ivs"]["spe"] + s["evs"]["spe"] // 4 == 63
        assert min(s["ivs"].values()) < 31


def test_recount_actions_and_scores():
    import json
    from pathlib import Path

    from pokemon.dome_summary import summary

    root = Path(dome.__file__).parent / "results"
    d = json.loads((root / "dome.json").read_text())
    assert d["sets"] == dome.box()
    assert (d["train"], d["held"]) == dome.panels()
    batches = iter(d["records"])

    def recount(n):
        records = next(batches)
        assert len(records) == 2 * n
        wins = [int(r["winner"] == ("p2" if i % 2 else "p1")) for i, r in enumerate(records)]
        assert wins == [r["win"] for r in records]
        return wins

    assert dome.search(lambda team: sum(recount(24))) == (d["candidates"], d["history"])
    assert all(recount(48) == v for v in d["test"].values())
    assert next(batches, None) is None
    assert summary(d) == json.loads((root / "dome-summary.json").read_text())
