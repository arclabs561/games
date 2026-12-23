from pokemon.p18_results import combined
from pokemon.program_search import breed


def test_receipts_and_trajectories():
    d = combined()
    assert len(d["runs"]) == 15
    assert len(d["flow"]) == 15
    assert sum(len(f["lineage"]) for f in d["flow"]) > 15
    assert all(
        f["firstAppearance"]["program"] == r["program"]
        for f, r in zip(d["flow"], d["runs"], strict=True)
    )
    for r in d["tower"]["rows"]:
        assert len(r["lengths"]) == 64 and all(0 <= v <= 70 for v in r["lengths"])
    for r in d["oracle"]["runs"]:
        assert set(r["probe"]["actions"]) == set(r["outcomes"])
        assert r["hindsight"] == max(v["win"] for v in r["outcomes"].values())


def test_recording_edits_does_not_change_rng():
    import random

    p = [(("hurt", "damage"),), (("finish", "reliable"),)]
    a, b = random.Random(7), random.Random(7)
    operations = set()
    for _ in range(100):
        trace = {}
        assert breed(p, a) == breed(p, b, trace=trace)
        operations.add(trace["action"])
    assert operations == {"delete", "insert", "replace"}


def test_matched_comparisons():
    data = combined()
    for condition, contrasts in data["pairs"].items():
        for key, c in contrasts.items():
            a, b = key.split("-")

            def wins(arm, condition=condition):
                return [r[condition] for r in data["runs"] if r["arm"] == arm]

            assert c["games"] == c["extra"] + c["lost"] + c["same"] == 1280
            assert c["extra"] - c["lost"] == sum(wins(a)) - sum(wins(b))
            assert c["paired"] == [(x - y) / 256 for x, y in zip(wins(a), wins(b), strict=True)]
