from pokemon.tower_width import BUDGETS, POLICIES, WIDTHS, plan


def test_same_founders_and_equal_query_budget():
    names = [str(i) for i in range(201)]
    founders = []
    for width in WIDTHS:
        steps = plan(names, width, 1)
        batch = next(steps)
        founders.append(batch[:16])
        seen = set()
        while True:
            for k in batch:
                assert len(set(k[:3])) == 3 and k[3] in POLICIES
                assert k not in seen
                seen.add(k)
            try:
                batch = steps.send([int(k[0]) % 15 for k in batch])
            except StopIteration:
                break
        assert len(seen) == max(BUDGETS)
    assert all(x == founders[0] for x in founders)


def test_finalists_and_fresh_scores():
    import json

    from pokemon.width_report import HERE, report

    root = HERE / "results"
    d = json.loads((root / "width.json").read_text())
    assert report(d) == json.loads((root / "width-summary.json").read_text())
    assert len(d["sets"]) == len(d["routes"]) == 209 and not d["excluded"]
    assert all(set(s["moves"]) == set(d["provenance"][n]) for n, s in d["sets"].items())
    assert len(d["trials"]) == 25
    choices = {}
    for row in d["trials"]:
        a, b, c, e = row["checkpoints"]
        assert [a["size"], b["size"], c["size"], e["size"]] == list(BUDGETS)
        assert b["wins"] == 14 and b["team"] == c["team"] == e["team"]
        assert b["player"] == c["player"] == e["player"]
        choices[row["width"], row["seed"]] = e
    for s in range(1, 6):
        assert choices[1024, s] == choices[0, s]
