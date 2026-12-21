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
