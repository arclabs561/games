"""Exercise the same singles worker, league rules and seeds as gallery practice."""

import json
import os
import shutil
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from pokemon import practice
from pokemon.gallery_server import handler
from tests.numeric import same

DEPS = Path(os.environ.get("POKEMON_DEPS", practice.DEFAULT_DEPS))
requires_engine = pytest.mark.skipif(
    not (DEPS / "showdown/dist/sim").is_dir() or not (DEPS / "pokeemerald").is_dir(),
    reason="Requires frontier-setup",
)
FIELD: dict = dict(
    seed=1234,
    repeats=2,
    entries=[
        dict(player="plan", team="p80:1"),
        dict(player="gen3", team="p80:2"),
        dict(player="random", team="p80:1"),
    ],
)


def test_browser_budget_and_controller_allowlist():
    assert practice.settings(FIELD, web=True)["battles"] == 12
    for bad in (
        dict(repeats=True),
        dict(repeats=0),
        dict(seed=-1),
        dict(entries=[]),
        dict(localPlayers={}),
        dict(game="blue"),
        dict(repeats=100),
        dict(level=100),
        dict(size=6),
        dict(repeatItems="no"),
    ):
        with pytest.raises(ValueError):
            practice.settings(dict(FIELD, **bad), web=True)
    for player in ("local:mine", "constructor", "search"):
        with pytest.raises(ValueError):
            practice.settings(
                dict(FIELD, entries=[*FIELD["entries"], dict(player=player, team="p80:5")]),
                web=True,
            )


def test_seat_swaps_draws_and_turn_limits():
    class Match:
        def __init__(self):
            self.calls = []

        def ask(self, **kw):
            self.calls.append(kw)
            i = len(self.calls) - 1
            return dict(
                winner=["p1", "p2", "", ""][i], capped=i == 3, fallbacks=[1, 0], log=["start"]
            )

    w = Match()
    p = practice.match(w, FIELD["entries"], 0, 1, practice.schedule(3, 2), {}, {})
    assert p["results"] == "wwdc"
    assert p["fallbacks"] == [2, 2]
    x, y, z, _ = w.calls
    assert x["seed"] == y["seed"] != z["seed"]
    assert x["player"] == y["rivalPlayer"] and x["team"] == y["rival"]
    assert x["aiSeed"] != x["rivalAiSeed"]


@requires_engine
def test_real_battles_reproduce_across_workers():
    run = practice.simulate(FIELD, DEPS)
    assert run == practice.simulate(FIELD, DEPS, workers=2)
    assert run["entries"][0]["team"][0]["ivs"]["hp"] == 12
    assert all(m["plainPP"] for e in run["entries"] for m in e["team"])
    assert len(run["pairs"]) == 3 and run["battles"] == 12
    for row in run["pairs"]:
        assert any(line.startswith("|move|") for line in row["log"])
        assert len(row["results"]) == 4
        for key in ["wins", "losses", "draws", "caps"]:
            assert row[key] == row["results"].count(key[0])


@requires_engine
def test_prepare_catalog_legality_and_custom_formats():
    worker = practice.Worker(DEPS)
    try:
        options = practice.settings(FIELD)
        req = dict(FIELD, entries=[dict(player="plan", team=f"p80:{n}") for n in range(1, 130)])
        entries = practice.prepare(worker, req, options)
        assert len(entries) == 129

        def parse(raw):
            return worker.ask(job="prepare", team=raw, **options)

        party = entries[0]["team"]
        assert parse(party) == party
        for first in (
            dict(species="RAYQUAZA"),
            dict(item="Left-Overs"),
            dict(species="LATIOS"),
            dict(level=51),
            dict(ivs={}),
            dict(moves=["Splash"]),
            dict(plainPP=False),
        ):
            with pytest.raises(RuntimeError):
                parse([dict(party[0], **first), *party[1:]])
        one = worker.ask(
            job="prepare", rules="gen3", team="Pikachu\nIVs: 7 Atk\n- Thunderbolt", level=60, size=1
        )
        assert one[0]["level"] == 60 and one[0]["ivs"]["atk"] == 7
        for game in practice.tournament.GAMES:
            names = [p.stem for p in practice.ENTRIES.glob(game + "-*.json")]
            q = dict(
                FIELD,
                game=game,
                repeatItems=True,
                entries=[dict(player="estimate", team=k) for k in names],
            )
            config = practice.settings(q)
            teams = practice.prepare(worker, q, config)
            assert (
                len(
                    practice.match(worker, teams, 0, 1, practice.schedule(42, 1), config, {})[
                        "results"
                    ]
                )
                == 2
            )
    finally:
        worker.close()


@requires_engine
def test_search_in_both_seats_and_local_factory(tmp_path):
    plugin = tmp_path / "policy.cjs"
    plugin.write_text("exports.create = ({seed,rules}) => side => 'default';")
    request = dict(
        FIELD,
        repeats=1,
        entries=[dict(player="local:example", team="p80:1"), dict(player="search", team="p80:2")],
    )
    out = practice.simulate(request, DEPS, plugins={"local:example": str(plugin)})
    assert len(out["pairs"][0]["results"]) == 2
    assert "local:example" in out["code"]


@requires_engine
def test_practice_endpoint_uses_local_config_and_never_invokes_custom_code(tmp_path):
    origin = "https://gallery.invalid"
    (tmp_path / "practice.json").write_text(
        json.dumps(dict(deps=str(DEPS), node=shutil.which("node"), origin=origin))
    )
    gallery = SimpleNamespace(base=tmp_path, mirror=True)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler(gallery)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def post(data, site=origin):
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=30)
            try:
                client.request(
                    "POST",
                    "/pokemon/practice",
                    json.dumps(data),
                    headers={
                        "Origin": site,
                        "Content-Type": "application/json",
                        "X-Pokemon-Practice": "1",
                    },
                )
                res = client.getresponse()
                return res.status, json.loads(res.read())
            finally:
                client.close()

        try:
            assert post(FIELD, "https://other.invalid")[0] == 403
            assert post(dict(FIELD, plugins={"a": "path"}))[0] == 400
            status, result = post(FIELD)
            assert status == 200 and result["battles"] == 12
        finally:
            server.shutdown()
            thread.join()


@requires_engine
def test_shared_opponents_do_not_depend_on_the_entrant_list():
    q = dict(FIELD, against=["tower", "plan"], window="late", repeats=4)
    subset = practice.simulate(dict(q, entries=FIELD["entries"][:1]), DEPS)
    full = practice.simulate(q, DEPS, workers=3)
    assert full["draws"] == subset["draws"]
    assert all(43 <= s["position"] <= 70 and len(s["team"]) == 3 for s in full["draws"])
    assert full["battles"] == 48
    assert [p["results"] for p in full["pairs"][:2]] == [p["results"] for p in subset["pairs"]]
    assert full["summary"][0] == subset["summary"][0]
    assert full["summary"][0]["battles"] == 16
    lead = full["draws"][0]["team"][0]["species"]
    for pair in full["pairs"]:
        assert next(line for line in pair["log"] if line.startswith("|switch|p2a:")).startswith(
            f"|switch|p2a: {lead}|"
        )


def test_p95_recounts_matched_groups_and_signed_effect():
    from pokemon import p95

    data = json.loads((practice.HERE / "results/p95.json").read_bytes())
    assert data["request"] == p95.REQUEST
    assert same(data["analysis"], p95.analysis(data["pairs"]))
    wins = [p["results"].count("w") for p in data["pairs"]]
    assert sum(len(p["results"]) for p in data["pairs"]) == 24576
    assert data["positions"].count(70) == 75
    assert (
        data["analysis"]["interaction_points"]
        == 100 * ((wins[2] - wins[5]) - (wins[0] - wins[3])) / 4096
    )
