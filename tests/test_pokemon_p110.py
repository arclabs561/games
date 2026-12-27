import json

import numpy as np
import pytest

from pokemon import p110, tournament
from pokemon.evolve import battles
from pokemon.tournament_run import Worker

needs_simulator = pytest.mark.skipif(
    not (battles.DEPS / "showdown/dist/sim").exists(), reason="needs the local simulator"
)


def test_unstated_values_get_the_usual_best_ones():
    m = p110.filled("emerald", dict(species="Latios", moves=["Recover"], evs=dict(spe=252)))
    assert m["evs"]["spe"] == 252 and m["evs"]["atk"] == 0
    assert m["ivs"]["atk"] == 31 and m["item"] == "" and m["level"] == 50


@needs_simulator
def test_hidden_power_values_are_legal_for_every_type():
    worker = Worker(battles.DEPS)
    try:
        for kind in p110.HIDDEN:
            m = p110.filled("gold", dict(species="Zapdos", moves=[f"Hidden Power {kind}"]))
            team = worker.ask(job="complete", rules="gen2", team=[m])
            assert worker.ask(job="legal", rules="gen2", team=team) == [], kind
        # The check can fail: Ice values do not give Fire.
        ice = p110.filled("gold", dict(species="Zapdos", moves=["Hidden Power Ice"]))
        ice["moves"] = ["Hidden Power Fire"]
        assert worker.ask(job="legal", rules="gen2", team=[ice])
    finally:
        worker.close()


@needs_simulator
def test_unfinished_teams_and_sets_above_level_50_stay_out(tmp_path, monkeypatch):
    def mon(species, moves=("Rest", "Sleep Talk", "Body Slam", "Curse"), **extra):
        return dict(species=species, moves=list(moves), item="", evs=dict(hp=4), **extra)

    six = [mon(s) for s in ("Snorlax", "Tyranitar", "Miltank", "Tauros", "Marowak", "Steelix")]
    whole = [mon(s) for s in ("Snorlax", "Slaking", "Milotic")]
    whole[1]["moves"] = whole[2]["moves"] = ["Rest"] * 1 + ["Sleep Talk", "Return", "Toxic"]
    part = [dict(m, evs=None) for m in whole]
    emerald = [
        dict(id="whole", streak_wins=70, team=whole),
        dict(id="part", streak_wins=70, team=part),
        dict(id="unstated", streak_wins=None, team=whole),
    ]
    for name, data in (
        ("Battle-Facility-Teams/gen3-emerald-teams.json", emerald),
        ("Historia-Cup/gen2-pick3-finalists.json", [dict(id="cup", team=six)]),
    ):
        (tmp_path / name).parent.mkdir()
        (tmp_path / name).write_text(json.dumps(data))
    monkeypatch.setattr(p110, "ONLINE", tmp_path)

    class Game:
        def __init__(self, game):
            self.game, self.spec = game, tournament.load(f"{game}-climb")

    worker = Worker(battles.DEPS)
    try:
        assert [n for n, _ in p110.human(Game("emerald"), worker)] == ["whole"]
        cup = p110.human(Game("gold"), worker)
    finally:
        worker.close()
    assert len(cup) == 4
    assert "Tyranitar" not in {m["species"] for _, team in cup for m in team}


@needs_simulator
@pytest.mark.parametrize("game", battles.TWO_GAMES)
def test_a_new_build_is_legal_and_differs_in_one_way(game):
    pool, rng, worker = p110.Pool(game), np.random.default_rng(0), Worker(battles.DEPS)
    first, changed = len(pool.sets), set()
    before = json.dumps(pool.sets)
    np.testing.assert_array_equal(pool.kin, np.arange(first))
    try:
        for _ in range(60):
            i = int(rng.integers(len(pool.sets)))
            j = pool.vary(rng, i, worker)
            old, new = pool.sets[i], pool.sets[j]
            assert pool.kin[i] == pool.kin[j]
            assert worker.ask(job="legal", rules=pool.spec["rules"]["simulator"], team=[new]) == []
            fields = {k for k in new if new[k] != old.get(k)}
            changed |= {frozenset(fields)}
            assert fields <= {"nature", "evs"} or fields <= {"moves", "ivs"} or fields == {"item"}
            if "moves" in fields:
                assert sum(a != b for a, b in zip(old["moves"], new["moves"], strict=True)) == 1
    finally:
        worker.close()
    # Building new sets leaves the old ones alone, and every kind of change happens.
    assert json.dumps(pool.sets[:first]) == before and len(pool.sets) > first + 40
    want = {"moves", "item"} | ({"evs"} if game == "emerald" else set())
    assert want <= set().union(*changed)
