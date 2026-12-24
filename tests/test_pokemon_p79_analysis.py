"""Independent cases with exact automatic epsilon decisions."""

from pokemon.p79_analysis import choose, diagnostics


def test_specialist_can_win_while_mean_prefers_generalist():
    scores = {"0": [10, 0, 0, 0], "1": [4, 9, 9, 9], "2": [3, 8, 8, 8]}
    assert choose([0, 1, 2], scores, [0, 1, 2, 3], "mean") == 1
    assert choose([0, 1, 2], scores, [0, 1, 2, 3], "cases") == 0
    assert choose([0, 1, 2], scores, [1, 0, 2, 3], "cases") == 1


def test_epsilon_recomputed_on_surviving_candidates():
    scores = {"0": [10, 0, 0, 0], "1": [9, 1, 0, 0], "2": [0, 20, 0, 0]}
    # List zero retains IDs 0 and 1. Their MAD on list one is .5,
    # so ID 1 wins. Keeping the original three would produce a different MAD.
    assert choose([0, 1, 2], scores, [0, 1, 2, 3], "cases") == 1


def test_equal_scores_tie_by_earliest_id_and_diagnostics_count_pairs():
    scores = {"0": [1] * 4, "1": [1] * 4, "2": [1] * 4}
    assert choose([2, 1, 0], scores, [3, 2, 1, 0], "cases") == 0
    row = dict(
        arm="cases",
        candidates=[
            {},
            {},
            {},
            dict(parents=[2, 1], draws=[[0, 1, 2], [1, 2, 3]], orders=[[0, 1, 2, 3], [3, 2, 1, 0]]),
        ],
        rounds=[dict(scores={**scores, "3": [1] * 4}), dict(ids=[0, 1, 3])],
    )
    result = diagnostics([row])["cases"]
    assert result == dict(
        contests=2, agreements=2, disagreements=0, agreement_distribution={"0": 0, "1": 0, "2": 1}
    )


def test_mean_arm_also_compares_its_draws_against_case_filtering():
    scores = {"0": [10, 0, 0, 0], "1": [4, 9, 9, 9], "2": [3, 8, 8, 8], "3": [1, 1, 1, 1]}
    row = dict(
        arm="mean",
        candidates=[
            {},
            {},
            {},
            {},
            dict(parents=[1, 2], draws=[[0, 1, 2], [0, 2, 3]], orders=[[0, 1, 2, 3], [1, 2, 3, 0]]),
        ],
        rounds=[dict(scores=scores), dict(ids=[1, 2, 4])],
    )
    result = diagnostics([row])["mean"]
    assert result["contests"] == 2 and result["disagreements"] == 1


def test_stale_scores_can_flip_survival_and_list_order_can_flip_selection():
    from pokemon.p79_analysis import sensitivity

    prev = {"0": [10, 0, 0, 0], "1": [4, 9, 9, 9], "2": [3, 8, 8, 8]}
    row = dict(
        candidates=[{}, {}, {}, dict(draws=[[0, 1, 2], [1, 2, 0]])],
        rounds=[
            dict(scores=prev),
            dict(ids=[1, 2, 3], scores={"1": [1] * 4, "2": [2] * 4, "3": [4] * 4}, winner=3),
        ],
    )
    result = sensitivity([row])
    assert result == dict(
        order_winners={"2": 2}, survivors=2, changed=2, rounds=1, changed_winner=1
    )
