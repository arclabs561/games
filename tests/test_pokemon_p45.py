from pokemon.p45 import summarize


def test_alternatives_keep_game_denominator():
    rows = [
        dict(
            seed=0,
            game=0,
            win=0,
            nodes=2,
            caps=0,
            branches=[dict(chosen="move Psychic", alternative="move Reflect", forced=False, win=1)],
        ),
        dict(
            seed=0,
            game=1,
            win=1,
            nodes=1,
            caps=0,
            branches=[dict(chosen="move Psychic", alternative="move Reflect", forced=False, win=0)],
        ),
    ]
    result = summarize(rows)
    assert result["games"] == 2 and result["alternatives"] == 2
    assert result["changed_games"] == 2
    assert result["groups"][0]["improved"] == 1 and result["groups"][0]["worsened"] == 1
