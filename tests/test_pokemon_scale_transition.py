import pytest

from pokemon.scale_transition import Replay


def test_replay_preserves_recorded_nonwins_and_order():
    teams = [(("Latios", 1, "", ""), ("Regice", 0, "", ""), ("Shedinja", 0, "", ""), "damage")]
    raw = [[list(g) for g in teams[0][:3]] + ["damage"]]
    batch = dict(
        teams=raw, opponents=[4, 2], label="P11-1-1-0", results=[[[1, False, "p1"], [0, True, ""]]]
    )
    replay = Replay(None, [batch])
    assert replay.play(teams, [4, 2], "1-1-0") == [[1, 0]]
    assert next(replay.batches, None) is None
    for changed, opponents, label in (
        (teams[::-1] + teams, [4, 2], "1-1-0"),
        (teams, [2, 4], "1-1-0"),
        (teams, [4, 2], "1-1-1"),
    ):
        with pytest.raises(ValueError):
            Replay(None, [batch]).play(changed, opponents, label)
