from pokemon.p64 import contrast


def test_transfer_pairs_policy_seeds():
    teams = [
        dict(
            modes=dict(
                guided=dict(lengths=[i % 8 + 2 for i in range(200)]),
                random=dict(lengths=[i % 8 for i in range(200)]),
            )
        )
        for _ in range(4)
    ]
    r = contrast(teams)
    assert r["difference"] == 2 and r["interval"] == [2, 2]
    assert r["by_policy"] == [2] * 8
