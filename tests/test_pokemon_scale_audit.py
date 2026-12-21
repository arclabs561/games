import gzip
import hashlib
import json
from itertools import product

import pytest

from pokemon.scale_audit import read_step, recount, sensitive


def test_cutoff_bound_matches_exhaustive_outcomes():
    for wins in product(range(3), repeat=3):
        for caps in product(range(3), repeat=3):
            ranked = sorted(range(3), key=lambda i: (-wins[i], i))
            for k in (1, 2):
                actual = set(ranked[:k])
                possible = False
                for resolved in product(*(range(c + 1) for c in caps)):
                    order = sorted(range(3), key=lambda i: (-wins[i] - resolved[i], i))
                    possible |= set(order[:k]) != actual
                assert sensitive(ranked, wins, caps, k) == possible


def test_recount_and_side_assignment():
    entrants = list(range(64))
    race = dict(
        arm="control", seed=1, generation=1, entrants=entrants, totals=[0] * 64, wins=0, champion=0
    )
    batches: list[dict] = []
    for i, n in enumerate((15, 31, 62, 125)):
        m = 64 >> i
        row = [[0, False, "p2" if j % 4 < 2 else "p1", "m1m2", []] for j in range(n)]
        batches.append(
            dict(
                label=f"P11-1-1-{i}",
                block=-1,
                teams=entrants[:m],
                results=[row] * m,
                opponents=[2] * n,
                loads=[m * n],
            )
        )
    assert recount(race, batches, 1, "control", [2] * 233)["decisions"] == 3944
    batches[0]["results"][0][1][2] = "p1"
    with pytest.raises(ValueError, match="side"):
        recount(race, batches, 1, "control", [2] * 233)


def test_verify_both_compressed_files(tmp_path):
    folder = tmp_path / "000000000001"
    folder.mkdir()
    data = gzip.compress(b'{"x":1}')
    sha = hashlib.sha256(data).hexdigest()
    (folder / "receipt.json").write_text(
        json.dumps(dict(state=sha, payload=sha, step=1, version=1))
    )
    for kind in ("state", "payload"):
        (folder / f"{kind}.json.gz").write_bytes(data)
    assert read_step(tmp_path, 1) == {"x": 1}
    for kind in ("state", "payload"):
        path = folder / f"{kind}.json.gz"
        path.write_bytes(data + b"!")
        with pytest.raises(ValueError, match=kind):
            read_step(tmp_path, 1)
        path.write_bytes(data)


def test_window_rates_use_elapsed_time():
    from pokemon.scale_audit_plot import series

    arm = dict(games=3944, decisions=7888, caps=0)
    window = dict(start=1, end=1, arms=dict(evolution=arm, control=dict(arm, caps=986)))
    log = "2026-12-21T12:00:00-05:00 pid 10 P11\n2026-12-21T12:00:04-05:00 1 7888 1972"
    assert series(dict(steps=1, windows=[window]), log) == [(1, 1972, 2, 0, 25)]
