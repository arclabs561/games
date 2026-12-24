import json
import subprocess
from pathlib import Path

import numpy as np

from pokemon import critic

HERE = Path(__file__).parents[1] / "pokemon"


def made_up(n, seed=0):
    """Positions whose winner depends only on which side has the larger first number."""
    rng = np.random.default_rng(seed)
    a, z = rng.random((n, 5)), rng.random((n, 5))
    return dict(mine=a, theirs=z, won=(a[:, 0] > z[:, 0]).astype(float))


def test_critic_learns_a_simple_rule_and_grades_new_positions():
    p = critic.fit(made_up(4000), width=8, epochs=20)
    assert critic.grade(critic.predict(p, new := made_up(1000, 1)), new)["right"] > 0.95


def test_swapping_sides_swaps_the_odds():
    p, d = critic.fit(made_up(500), width=4, epochs=2), made_up(50, 2)
    turned = dict(d, mine=d["theirs"], theirs=d["mine"])
    np.testing.assert_allclose(critic.predict(p, d) + critic.predict(p, turned), 1)


def test_simulator_and_trainer_compute_the_same_odds():
    net = json.loads((HERE / "critic.json").read_text())
    p = [np.array(net[k]) for k in ("w1", "b1", "w2")]
    rng = np.random.default_rng(3)
    a, z = rng.random((2, 20, len(p[0]) // 2))
    code = (
        "const {odds} = require(process.argv[1]), net = require(process.argv[2]);"
        "console.log(JSON.stringify(JSON.parse(process.argv[3]).map(([a, z]) => odds(net, a, z))))"
    )
    pairs = json.dumps([[x.tolist(), y.tolist()] for x, y in zip(a, z, strict=True)])
    out = subprocess.run(
        ["node", "-e", code, str(HERE / "critic.js"), str(HERE / "critic.json"), pairs],
        capture_output=True,
        check=True,
    )
    np.testing.assert_allclose(json.loads(out.stdout), critic.predict(p, dict(mine=a, theirs=z)))
