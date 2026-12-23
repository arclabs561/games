import numpy as np
import pytest

from pokemon.universal_net import REWARD, Player, gradient


def objective(model, episodes, baseline):
    w, b, v = model
    total = 0
    for episode in episodes:
        for step in episode["steps"]:
            x = np.array([step["state"] + action for action in step["actions"]])
            logits = np.tanh(x @ w.T + b) @ v
            logits -= logits.max()
            total += (REWARD[episode["outcome"]] - baseline) * (
                logits[step["pick"]] - np.log(np.exp(logits).sum())
            )
    return total / len(episodes)


def episodes():
    return [
        dict(
            outcome="W",
            steps=[
                dict(state=[0.2], actions=[[0.1, 0.8], [-0.4, 0.3]], pick=1),
                dict(state=[-0.7], actions=[[0.9, 0.1]], pick=0),
            ],
        ),
        dict(
            outcome="L",
            steps=[
                dict(state=[0.6], actions=[[0.5, -0.1], [0.3, 0.9], [0.8, 0.2]], pick=0),
            ],
        ),
        dict(outcome="D", steps=[]),
    ]


def test_reinforce_matches_finite_differences_with_variable_legal_actions():
    rng = np.random.default_rng(7)
    model = [rng.normal(size=(2, 3)) * 0.2, np.array([0.1, -0.2]), np.array([0.3, -0.4])]
    data = episodes()
    actual = gradient(model, data, 0.25)
    epsilon = 1e-6
    for values, expected in zip(model, actual, strict=True):
        numeric = np.zeros_like(values)
        for index in np.ndindex(values.shape):
            original = values[index]
            values[index] = original + epsilon
            plus = objective(model, data, 0.25)
            values[index] = original - epsilon
            minus = objective(model, data, 0.25)
            values[index] = original
            numeric[index] = (plus - minus) / (2 * epsilon)
        np.testing.assert_allclose(expected, numeric, atol=1e-9, rtol=1e-6)


def test_forced_choices_have_zero_gradient_and_episodes_keep_equal_weight():
    model = Player(3, 1).model
    forced = dict(outcome="W", steps=[dict(state=[1], actions=[[1, 2]], pick=0)])
    assert all(np.count_nonzero(g) == 0 for g in gradient(model, [forced], 0.25))
    data = episodes()
    base = gradient(model, data, 0.25)
    diluted = gradient(model, data + [forced], 0.25)
    for a, b in zip(base, diluted, strict=True):
        np.testing.assert_allclose(b, a * 3 / 4)


def test_first_adam_step_increases_sampled_return_objective():
    player = Player(3, 8)
    data = episodes()
    baseline = player.baseline
    before = objective(player.model, data, baseline)
    player.update(data)
    assert objective(player.model, data, baseline) > before
    assert player.step == 1
    assert player.baseline == pytest.approx(0.275)


@pytest.mark.parametrize("pick", [-1, 2])
def test_invalid_action_index_rejected(pick):
    data = episodes()
    data[0]["steps"][0]["pick"] = pick
    with pytest.raises(ValueError):
        gradient(Player(3, 0).model, data, 0.25)
