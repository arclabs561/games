"""Check full streak semantics, player streams and compatibility with the real engine."""

import json
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from pokemon import p101_play
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.overnight import HERE, ask
from pokemon.tournament_run import Worker
from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT


def recorded():
    return json.loads((HERE / "results/p76.json").read_bytes())["finalists"][0]["team"]


class RecordingWorker:
    def __init__(self, outcomes):
        self.process = object()
        self.outcomes = iter(outcomes)
        self.requests = []
        self.closed = 0

    def ask(self, **request):
        self.requests.append(deepcopy(request))
        return next(self.outcomes)

    def close(self):
        self.closed += 1


def outcome(winner="p1", *, turns=7, capped=False):
    return dict(winner=winner, turns=turns, capped=capped, fallbacks=[0, 0])


def setup(monkeypatch, outcomes):
    worker = RecordingWorker(outcomes)
    monkeypatch.setattr(p101_play, "Worker", lambda _: worker)
    team = recorded()
    spot = dict(rival=deepcopy(team), seed=[1, 2, 3, 4], aiSeed=198, trainer=5)
    return p101_play.Judge(Path("unused"), team), worker, team, spot


@pytest.mark.parametrize(
    "failure",
    [outcome("p2"), outcome(""), outcome(capped=True), outcome(turns=1001)],
)
def test_first_failure_ends_the_streak_even_after_a_reported_win(monkeypatch, failure):
    judge, worker, team, spot = setup(monkeypatch, [outcome(), failure, outcome()])
    result = judge.streak(team, [spot] * 3)
    assert len(result) == len(worker.requests) == 2
    assert result[0] == outcome()
    assert result[-1]["capped"] == (failure["capped"] or failure["turns"] > 1000)
    assert result[-1]["winner"] == failure["winner"]
    judge.close()
    judge.close()
    assert worker.closed == 1
    with pytest.raises(RuntimeError, match="closed"):
        judge.battle(team, spot)


def test_prior_is_stable_loaded_only_for_search_and_player_seed_is_separate(monkeypatch):
    judge, worker, team, spot = setup(monkeypatch, [outcome()] * 4)
    original = deepcopy(team)
    # A caller's subsequent modifications cannot change the fixed public pool.
    team[0]["ivs"]["atk"] ^= 1
    judge.battle(team, spot, "local:p70")
    judge.battle(team, spot)
    judge.battle(team, spot)
    judge.battle(original, spot)
    first, search, again, other_team = worker.requests
    assert "pool" not in first and search["pool"] == original and "pool" not in again
    assert "pool" not in other_team
    assert len({r["poolName"] for r in worker.requests}) == 1
    assert all(r["samples"] == 8 and r["turns"] == 1000 for r in worker.requests)
    assert all(r["rivalPlayer"] == "tower" and r["audit"] for r in worker.requests)
    assert all(r["rivalAiSeed"] == spot["aiSeed"] for r in worker.requests)
    assert first["aiSeed"] == search["aiSeed"] == other_team["aiSeed"]
    assert first["aiSeed"] != spot["aiSeed"]
    assert first["seed"] == spot["seed"]
    assert all(m["plainPP"] for r in worker.requests for m in r["team"] + r["rival"])
    assert "plainPP" not in team[0] and spot["rival"] == original
    assert p101_play.player_seed(spot["seed"]) != p101_play.player_seed([1, 2, 3, 5])
    other = p101_play.Judge(Path("unused"), team)
    assert other.prior_sha256 != judge.prior_sha256
    with pytest.raises(ValueError, match="program"):
        judge.battle(team, spot, "unknown")
    assert judge.streak(team, []) == []
    judge.close()
    other.close()


@pytest.mark.skipif(
    not EMERALD_ROOT.exists() or not SHOWDOWN_ROOT.exists(), reason="Pinned battle dependencies"
)
def test_p70_full_streak_matches_original_worker_and_never_changes_the_party():
    deps = SHOWDOWN_ROOT.parents[2]
    team = recorded()
    original = deepcopy(team)
    tower = Streak(EMERALD_ROOT)
    panel = schedule(tower, "p101-play-streak-fixture", 70, True)
    prior = [m for s in schedule(tower, "p101-play-independent-prior", 7, True) for m in s["rival"]]
    judge = p101_play.Judge(deps, prior)
    try:
        with subprocess.Popen(
            ["node", str(HERE / "emerald_worker.js"), str(SHOWDOWN_ROOT), str(EMERALD_ROOT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as old:
            expected = ask(old, dict(streak=panel, team=team, buildAware=True))
            assert old.stdin
            old.stdin.close()
            old.wait(timeout=10)
        actual = judge.streak(team, panel, "local:p70")
        assert [
            dict(winner=r["winner"], turns=r["turn"], capped=r["capped"]) for r in expected
        ] == [{k: r[k] for k in ("winner", "turns", "capped")} for r in actual]
        assert all(r["fallbacks"] == [0, 0] for r in actual)
        assert len(actual) > 1 and (actual[-1]["winner"] != "p1" or actual[-1]["capped"])
        assert team == original
        assert judge.streak(team, panel[:1], "local:p70") == actual[:1]
    finally:
        judge.close()
    assert judge.process.poll() is not None


@pytest.mark.skipif(
    not EMERALD_ROOT.exists() or not SHOWDOWN_ROOT.exists(), reason="Pinned battle dependencies"
)
def test_search_is_reproducible_and_uses_the_same_eight_world_controller():
    deps = SHOWDOWN_ROOT.parents[2]
    tower = Streak(EMERALD_ROOT)
    spot = schedule(tower, "p101-search-fixture", 7, True)[0]
    prior = [m for s in schedule(tower, "p101-search-prior", 7, True) for m in s["rival"]]
    team = recorded()
    judge = p101_play.Judge(deps, prior)
    control = Worker(deps)
    try:
        expected = control.ask(
            job="play",
            rules="gen3",
            turns=1000,
            player="search",
            samples=8,
            choices="entrant",
            rivalPlayer="tower",
            trainer=spot["trainer"],
            team=[dict(m, plainPP=True) for m in team],
            rival=[dict(m, plainPP=True) for m in spot["rival"]],
            seed=spot["seed"],
            aiSeed=p101_play.player_seed(spot["seed"]),
            rivalAiSeed=spot["aiSeed"],
            pool=prior,
            poolName="p101-test-independent",
            audit=True,
        )
        actual = judge.battle(team, spot)
        assert actual == {k: expected[k] for k in ("winner", "turns", "capped", "fallbacks")}
        assert actual == judge.battle(team, spot)
        assert actual["winner"] == "p1" and actual["fallbacks"] == [0, 0]
    finally:
        judge.close()
        control.close()


@pytest.mark.skipif(
    not EMERALD_ROOT.exists() or not SHOWDOWN_ROOT.exists(), reason="Pinned battle dependencies"
)
def test_lookahead_can_resolve_future_sight_without_a_previous_log_line():
    from pokemon.p101 import panel

    tower = Streak(EMERALD_ROOT)
    prior = [m for p in panel(tower, "prior", 4) for game in p for m in game["rival"]]
    spot = panel(tower, "3-test", 2)[0][6]
    data = json.loads((HERE / "results/p101.json").read_bytes())
    row = next(r for r in data["rows"] if r["run"] == 3 and r["arm"] == "random")
    assert any("Future Sight" in m["moves"] for m in spot["rival"])
    judge = p101_play.Judge(SHOWDOWN_ROOT.parents[2], prior)
    try:
        game = judge.battle(row["team"], spot)
        assert game == row["final"]["search"][0][6] == outcome(turns=13)
    finally:
        judge.close()
