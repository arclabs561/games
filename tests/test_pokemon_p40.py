import numpy as np

from pokemon.p40 import decisions, games


def test_hurdle_compares_old_pick_not_runner_up():
    p = np.tile(np.array([0.25, 0.299, 0.301, 0.35])[None, :, None], (1, 1, 4))
    prior = np.eye(4)[None, :, :]
    cases = decisions(p, prior)
    assert [r[2] for r in cases] == [0, 1, 2]
    assert [r[-1] for r in cases] == [True, True, False]
    p[0, 3, :] = 0.375
    p[0, 2, :] = 0.326
    assert not decisions(p, prior)[-1][-1]
    jobs = list(games(dict(teams=list(range(4)), foes=[{}] * 4), cases[0]))
    assert len(jobs) == 16 and len({r["seed"] for r in jobs}) == 8
    for a, b in zip(jobs[::2], jobs[1::2], strict=True):
        assert a.pop("team") != b.pop("team") and a == b
