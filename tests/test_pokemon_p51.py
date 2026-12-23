from pokemon.p51 import rank, summarize


def test_ties_and_local_rank():
    assert rank(20, [20, 21, 19, 0]) == 2
    rows: list[dict] = [
        dict(generation=1, seed=i, base_wins=10 + i, variants=[dict(slot=0, kind="ivs", wins=15)])
        for i in range(5)
    ]
    summarize(rows)
    assert rows[0]["base_rank"] == 5
    assert rows[0]["variants"][0]["rank"] == 1
    assert rows[0]["summary"][0]["rank_changes"] == 1


def test_recorded_variants_recount():
    import json
    from pathlib import Path

    data = json.loads(Path("pokemon/results/p51.json").read_bytes())
    assert len(data["rows"]) == 20
    assert data["games"] == 32 * sum(1 + len(r["variants"]) for r in data["rows"])
    for r in data["rows"]:
        assert r["base_wins"] == sum(o["win"] for o in r["base_outcomes"])
        for v in r["variants"]:
            assert v["wins"] == sum(o["win"] for o in v["outcomes"])
            assert all(
                a == b
                for i, (a, b) in enumerate(zip(r["team"], v["team"], strict=True))
                if i != v["slot"]
            )
            if v["kind"] == "move":
                a, b = r["team"][v["slot"]], v["team"][v["slot"]]
                assert dict(a, moves=b["moves"]) == b
                assert sum(x != y for x, y in zip(a["moves"], b["moves"], strict=True)) == 1
    assert summarize(json.loads(json.dumps(data["rows"]))) == data["rows"]
