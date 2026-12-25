import json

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
