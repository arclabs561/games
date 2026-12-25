import pytest

from pokemon.tower_play import Sessions, rosters
from tests.frontier_paths import EMERALD_ROOT as ROOT
from tests.frontier_paths import SHOWDOWN_ROOT as SIM


def test_rosters_and_outcome_boundary():
    teams = rosters()
    assert len(teams) > 4 and len({r["id"] for r in teams}) == len(teams)
    s = object.__new__(Sessions)
    s.sessions = {"x": dict(index=0, state=dict(ended=True, winner="p1"))}
    assert s.envelope("x")["winStreak"] == 1 and s.envelope("x")["canNext"]
    s.sessions["x"]["index"] = 69
    assert s.envelope("x")["finished"] and not s.envelope("x")["canNext"]
    s.sessions["x"] = dict(index=69, state=dict(ended=True, winner="p2"))
    assert s.envelope("x")["winStreak"] == 69


@pytest.mark.skipif(not SIM.exists(), reason="Pinned local engine required")
def test_engine_session_and_illegal_choice():
    s = Sessions(ROOT, SIM)
    first = s.request("/api/start", dict(teamId="p62-0", lead=1, seed="pytest-tower"))
    key = first["session"]
    try:
        assert first["state"]["own"][0]["species"] == s.teams[-4]["team"][1]["species"]
        assert first["battleNumber"] == 1 and first["state"]["choices"]
        with pytest.raises(ValueError):
            s.request("/api/next", dict(session=key))
        with pytest.raises(ValueError):
            s.request("/api/action", dict(session=key, choice="arbitrary"))
        command = first["state"]["choices"][0]["command"]
        after = s.request("/api/action", dict(session=key, choice=command))
        assert after["session"] == key and after["state"]["log"]
    finally:
        s.close(key)
    assert not s.sessions


@pytest.mark.skipif(not ROOT.exists(), reason="Pinned Emerald graphics required")
def test_same_origin_and_path_allowlist(monkeypatch):
    import http.client
    import threading
    from http.server import ThreadingHTTPServer

    from pokemon import tower_play

    s = object.__new__(Sessions)
    s.root = ROOT
    s.teams = []
    monkeypatch.setattr(tower_play, "portraits", lambda _: {})
    with ThreadingHTTPServer(("127.0.0.1", 0), tower_play.handler(s, 8765)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for path, headers, expected in [
                ("/api/teams", {"Host": "evil.example"}, 403),
                ("/api/teams", {"Host": "127.0.0.1:8765", "Origin": "https://evil.example"}, 403),
                ("/../../etc/passwd", {"Host": "127.0.0.1:8765"}, 404),
                ("/api/teams", {"Host": "127.0.0.1:8765"}, 200),
            ]:
                c = http.client.HTTPConnection("127.0.0.1", server.server_port)
                c.request("GET", path, headers=headers)
                r = c.getresponse()
                assert r.status == expected
                assert r.getheader("Cache-Control") == "no-store"
                r.read()
                c.close()
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.skipif(not SIM.exists() or not ROOT.exists(), reason="Pinned Tower sources required")
def test_saved_build_and_schedule_replay():
    from pokemon.emerald_probe import schedule
    from pokemon.overnight import HERE
    from pokemon.p53_report import read

    sessions = Sessions(ROOT, SIM)
    data = read(HERE / "results/p71.json")
    assert len(sessions.variants) == 210
    assert all(len(v) == 22 for v in sessions.variants.values())
    for row in data["rows"]:
        roster = sessions.variants[f"p67-{row['i']}"]
        for index, b in enumerate(row["builds"]):
            assert roster[index]["team"] == b["team"]
            assert roster[index]["scores"] == row["test"].get(str(index))
    for params in [dict(build=-1), dict(build=22), dict(trial=12), dict(build=True)]:
        with pytest.raises(ValueError):
            sessions.request("/api/start", dict(teamId="p67-0", **params))
    state = sessions.request("/api/start", dict(teamId="p67-0", build=4, trial=2))
    key = state["session"]
    try:
        assert sessions.sessions[key]["panel"] == schedule(sessions.tower, "P71-test-2", 70, True)
        assert sessions.sessions[key]["team"] == data["rows"][0]["builds"][4]["team"]
        assert state["state"]["choices"]
    finally:
        sessions.close(key)


def test_banner_is_optional(tmp_path, monkeypatch):
    from pokemon import tower_play

    monkeypatch.setattr(tower_play, "BANNER", tmp_path / "missing.png")
    assert tower_play.banner() == ""
    (tmp_path / "art.png").write_bytes(b"art")
    monkeypatch.setattr(tower_play, "BANNER", tmp_path / "art.png")
    assert tower_play.banner() == "data:image/png;base64,YXJ0"
