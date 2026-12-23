import json

from pokemon.p30 import HERE, errors, forecasts, weight


def test_frozen_forecasts_and_bootstrap():
    rows = json.loads((HERE / "results/p30.json").read_bytes())["rows"]
    assert [{k: v for k, v in r.items() if k != "lengths"} for r in rows] == forecasts()
    out = errors(rows)
    assert out["move"]["interval"][0] > 0
    assert all(r["vsAnchor"][0] < 0 < r["vsAnchor"][1] for r in out.values())


def test_independent_weights_and_no_signal():
    panel = [dict(base=i, lengths=[10, 10]) for i in range(6)]
    panel.extend([dict(base=0, lengths=[70, 70]), dict(base=1, lengths=[9, 11])])
    assert weight(panel, 0) == 0
    assert weight(panel, 1) == 1
