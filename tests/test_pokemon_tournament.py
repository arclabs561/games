import copy
import json
import os
from pathlib import Path

import pytest

from pokemon import tournament
from pokemon.p94 import crossed
from pokemon.tournament_opponents import early_ivs, native, reader
from pokemon.tournament_run import ENTRIES, Worker, entry

DEPS = Path(os.environ.get("POKEMON_DEPS", Path.home() / "Data/Pokemon/Simulator"))
needs_sources = pytest.mark.skipif(
    not all((DEPS / g["source"]).exists() for g in tournament.GAMES.values())
    or not (DEPS / "showdown/dist/sim").exists(),
    reason="Set POKEMON_DEPS to a folder with the five game sources and Showdown",
)


@pytest.fixture
def worker():
    w = Worker(DEPS)
    yield w
    w.close()


def test_every_definition_loads_and_only_climbs_rise():
    for name in tournament.names():
        spec = tournament.load(name)
        levels = [tournament.opponent_level(spec, i) for i in (0, 69, 500)]
        assert levels == ([30, 99, 530] if name.endswith("climb") else [None] * 3)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.pop("score"),
        lambda s: s.update(player="plan"),
        lambda s: s["rules"].update(simulator="gen9"),
        lambda s: s["schedule"].update(rise=0),
        lambda s: s["schedule"].update(battles=70),
        lambda s: s.update(information="everything"),
    ],
    ids=["missing", "extra", "rules", "level", "capped", "peeking"],
)
def test_bad_definitions_are_refused(change):
    spec = copy.deepcopy(tournament.load("emerald-climb"))
    change(spec)
    with pytest.raises(ValueError):
        tournament.check(spec)


def test_a_turn_limit_ends_a_streak():
    win, limit = dict(winner="p1", capped=False), dict(winner="", capped=True)
    assert tournament.streak([win, win, limit]) == 2
    assert tournament.streak([win, dict(winner="p1", capped=True)]) == 1


def test_early_hp_comes_from_the_other_values():
    # Blue's trainers have Attack 9 and 8 elsewhere, so only Attack's low bit sets HP: 8.
    assert early_ivs(9, 8, 8, 8) == dict(hp=16, atk=18, spa=16, spd=16, spe=16, **{"def": 16})


@needs_sources
def test_native_opponents_match_known_cartridge_teams():
    blue = native(None, reader("blue", DEPS), "t", 5)
    # Published Red/Blue sets: Lorelei's Lapras knows Blizzard, Lance's Dragonite Barrier.
    assert blue[0][4]["species"] == "Lapras" and "Blizzard" in blue[0][4]["moves"]
    assert blue[3][4]["species"] == "Dragonite" and "Barrier" in blue[3][4]["moves"]
    assert "Sky Attack" in blue[4][0]["moves"]
    gold = native(None, reader("gold", DEPS), "t", 5)
    assert [m["level"] for m in gold[4]] == [44, 47, 47, 46, 46, 50]
    # Palmer brings his Dragonite team to battle 21 and the legendary team to battle 49.
    platinum = native(None, reader("platinum", DEPS), "t", 49)
    assert {m["species"] for m in platinum[20]} == {"Rhyperior", "Milotic", "Dragonite"}
    assert {m["species"] for m in platinum[48]} == {"Heatran", "Cresselia", "Regigigas"}


@needs_sources
@pytest.mark.parametrize("game", ["sapphire", "platinum"])
def test_tower_parties_repeat_nothing(game):
    for party in native(None, reader(game, DEPS), "t", 140):
        items = [m["item"] for m in party if m["item"]]
        assert len({m["species"] for m in party}) == 3 and len(set(items)) == len(items)
        assert all(1 <= len(m["moves"]) <= 4 and sum(m["evs"].values()) <= 510 for m in party)


@needs_sources
@pytest.mark.parametrize("path", sorted(ENTRIES.glob("*.json")), ids=lambda p: p.stem)
def test_entries_are_legal(path, worker):
    game = path.stem.split("-")[0]
    spec = tournament.load(f"{game}-climb")
    assert not worker.ask(
        job="legal", rules=spec["rules"]["simulator"], team=entry(path.stem, spec)
    )
    if "league" in json.loads(path.read_text()):
        spec = tournament.load(f"{game}-native")
        assert not worker.ask(
            job="legal", rules=spec["rules"]["simulator"], team=entry(path.stem, spec)
        )


@needs_sources
@pytest.mark.parametrize("game", ["blue", "gold", "emerald", "platinum"])
@pytest.mark.parametrize("player", ["plan", "search"])
def test_players_cannot_see_hidden_sets(game, player, worker):
    """Swap everything unannounced about the opponent. The opening command must not change."""
    spec = tournament.load(f"{game}-climb")
    rules, banned = spec["rules"]["simulator"], spec["teams"]["banned"]
    team = entry(f"{game}-{'core' if game in ('emerald', 'platinum') else 'attack'}", spec)
    ask = dict(
        job="first",
        rules=rules,
        banned=banned,
        team=team,
        player=player,
        choices="estimate",
        turns=50,
    )
    changed = 0
    for k in range(4):
        a = worker.ask(job="generated", rules=rules, banned=banned, seed=[k, 2, 3, 4], level=50)
        b = worker.ask(job="generated", rules=rules, banned=banned, seed=[k, 9, 9, 9], level=50)
        twin: dict = dict(
            a[0],
            moves=["Splash"],
            ivs=dict.fromkeys(a[0]["ivs"], 0),
            evs=dict.fromkeys(a[0]["evs"], 0),
        )
        if game in ("emerald", "platinum"):
            twin["item"] = "Quick Claw"
        rest = [m for m in b if m["species"] != a[0]["species"]][:2]
        one = worker.ask(rival=a, seed=[1, 2, 3, k], aiSeed=5, **ask)
        two = worker.ask(rival=[twin, *rest], seed=[1, 2, 3, k], aiSeed=5, **ask)
        assert one == two
        changed += a[1:] != rest
    assert changed == 4


@needs_sources
def test_struggle_costs_what_each_game_says(worker):
    """Generation 3 charges a quarter of the damage dealt, Generation 4 a quarter of maximum HP."""
    for game, share in (("emerald", False), ("platinum", True)):
        out = worker.ask(job="struggle", rules=tournament.GAMES[game]["rules"])
        dealt, cost, most = out["dealt"], out["cost"], out["most"]
        assert dealt > 0 and abs(cost - (most / 4 if share else dealt / 4)) <= 1


def test_crossed_table_separates_team_player_and_pairing():
    """Three made-up tables with one known cause each."""
    lineup, crew = ["a", "b"], ("p", "q")

    def table(rows):
        # Two runs per cell with no spread, so noise is zero.
        return {
            (t, p): [v, v]
            for t, row in zip(lineup, rows, strict=True)
            for p, v in zip(crew, row, strict=True)
        }

    only_team = crossed(table([[20, 20], [10, 10]]), lineup, crew)
    assert only_team["shares"] == dict(team=1, player=0, pairing=0)
    assert only_team["pairs"][0]["every_player"] and only_team["pairs"][0]["reversal"] == 0
    only_player = crossed(table([[20, 10], [20, 10]]), lineup, crew)
    assert only_player["shares"] == dict(team=0, player=1, pairing=0)
    swap = crossed(table([[21, 10], [10, 20]]), lineup, crew)
    assert swap["shares"]["pairing"] == 1 and not swap["pairs"][0]["every_player"]
    assert swap["order"] == dict(p=["a", "b"], q=["b", "a"])
