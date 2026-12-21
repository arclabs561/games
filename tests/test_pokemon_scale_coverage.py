import json
from itertools import permutations
from pathlib import Path

import pytest

from pokemon import scale_coverage
from pokemon.race_store import Store
from pokemon.scale_coverage import digest, entrants, extract, measure


def test_exhaustive_small_box():
    trios = list(permutations(range(4), 3))
    data = b"".join(bytes(t) for t in trios) + bytes([0, 1, 2]) * 104
    denoms, histories, counts = measure(data, 4)
    assert denoms == (24, 4, 6, 4, 4)
    assert histories[0] == [denoms]
    assert histories[2] == [(1, 1, 3, 3, 1)]
    assert sum(counts[0][0].values()) == 3 * 128
    assert counts[0][0][3] == 18
    assert counts[0][1][3] == 6


def test_unique_union_and_repeated_entries():
    data = bytes([0, 1, 2]) * 64 + bytes([1, 0, 2]) * 64
    _, histories, counts = measure(data * 2, 209)
    assert histories[0] == [(2, 1, 3, 3, 2)] * 2
    assert counts[0][1][0] == 128
    assert counts[0][0][0] == counts[0][2] == 256
    with pytest.raises(ValueError):
        measure(data[:-1], 209)


def test_requires_evaluated_entrants_in_both_arms():
    teams = [[["A"], ["B"], ["C"], "damage"]] * 64
    races = [dict(seed=2, generation=1, arm=a, entrants=teams) for a in ("evolution", "control")]
    batch = dict(teams=teams, results=[[0] * 15] * 64)
    payload = dict(races=races, batches=[batch] * 8)
    ids = dict(A=0, B=1, C=2)
    assert extract(payload, ids, 1001) == bytes([0, 1, 2]) * 128
    with pytest.raises(ValueError, match="order"):
        extract(payload, ids, 1)
    batch["results"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        extract(payload, ids, 1001)


def test_cached_coverage_checks_latest_receipt(tmp_path):
    run = tmp_path / "run"
    out = tmp_path / "coverage"
    run.mkdir()
    out.mkdir()
    box = (Path(scale_coverage.__file__).parent / "results/width.json").read_bytes()
    names = sorted(json.loads(box)["sets"])
    (run / "manifest.json").write_text(
        json.dumps(dict(config=dict(prefix="P11", source={"results/width.json": digest(box)})))
    )
    teams = [[*[[n] for n in names[:3]], "damage"]] * 64
    races = [dict(seed=1, generation=1, arm=a, entrants=teams) for a in ("evolution", "control")]
    batch = dict(teams=teams, results=[[0] * 15] * 64)
    store = Store(run / "checkpoints")
    store.commit(1, {}, dict(races=races, batches=[batch] * 8))
    original = entrants(run, out)
    assert entrants(run, out) == original
    pointer_path = run / "checkpoints/latest.json"
    pointer = json.loads(pointer_path.read_text())
    pointer["receipt_sha256"] = "0" * 64
    pointer_path.write_text(json.dumps(pointer))
    with pytest.raises(ValueError, match="Checkpoint pointer mismatch"):
        entrants(run, out)
