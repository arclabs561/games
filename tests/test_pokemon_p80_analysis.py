import copy
import json

import pytest

from pokemon.p80_analysis import summarize


def fixture(candidate=2):
    teams = [[dict(species=n) for n in ["Abra", "Gloom", "Dodrio"]] for _ in range(129)]
    scores = [[0] * 1024 for _ in teams]
    scores[0] = [candidate] * 1024
    scores[1] = [70] * 1024
    return teams, scores


def test_primary_is_frozen_first_candidate_even_if_another_team_wins():
    teams, scores = fixture()
    result = summarize(teams, scores)
    primary = result["primary"]
    assert primary["mean"] == primary["middle"] == 2
    assert primary["interval"] == [2, 2]
    assert primary["advance"] and primary["longer"] == 1024
    assert primary["p"] == pytest.approx(1 / 100001)
    assert result["ranked"][0]["index"] == 1
    assert result["ranked"][0]["gold"]["wins"] == 1024
    assert result["ranked"][1]["index"] == 0
    assert result["ranked"][2]["rank"] == 3
    json.dumps(result, allow_nan=False)


def test_identical_pair_has_zero_difference_and_never_advances():
    teams, scores = fixture(0)
    result = summarize(teams, scores)["primary"]
    assert result["p"] == 1
    assert result["interval"] == [0, 0]
    assert result["equal"] == 1024 and not result["advance"]


@pytest.mark.parametrize("bad", [True, 1.5, -1, 71, float("nan")])
def test_invalid_streak_rejected(bad):
    teams, scores = fixture()
    scores[0][0] = bad
    with pytest.raises(ValueError, match="integer streaks"):
        summarize(teams, scores)


def test_incomplete_or_duplicate_species_rejected():
    teams, scores = fixture()
    with pytest.raises(ValueError, match="129"):
        summarize(teams[:-1], scores)
    with pytest.raises(ValueError, match="integer streaks"):
        summarize(teams, [r[:-1] for r in scores])
    broken = copy.deepcopy(teams)
    broken[0][1] = broken[0][0]
    with pytest.raises(ValueError, match="distinct"):
        summarize(broken, scores)
